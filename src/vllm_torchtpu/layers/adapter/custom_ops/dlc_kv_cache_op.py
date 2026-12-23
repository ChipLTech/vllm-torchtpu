# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DLC compact-ABI KV cache and paged attention custom ops for TorchTPU."""

from __future__ import annotations

import math

import torch


def _is_packed_cache(cache: torch.Tensor) -> bool:
    return (
        cache.dtype == torch.int32
        and cache.ndim == 4
        and cache.shape[1:] == (2, 256, 128)
    )


def _cache_spec(cache: torch.Tensor, spec_cls):
    if cache.dtype == torch.int32:
        return spec_cls(
            (*cache.shape[:-1], cache.shape[-1] * 2),
            torch.bfloat16,
            packed=True,
        )
    return spec_cls(tuple(cache.shape), cache.dtype)


def _head_spec(x: torch.Tensor, spec_cls):
    if x.dtype == torch.int32:
        return spec_cls(tuple(x.shape), torch.bfloat16, packed=True)
    return spec_cls(tuple(x.shape), x.dtype)


def _contract(
    key: torch.Tensor, value: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    if key.dtype not in (torch.bfloat16, torch.int32) or value.dtype != key.dtype:
        raise ValueError("DLC KV cache kernel requires BF16 or packed int32 K/V")
    if key.ndim != 3 or key.shape[1:] != (2, 128) or value.shape != key.shape:
        raise ValueError("DLC KV cache kernel expects K/V [tokens, 2, 128]")
    valid_bf16 = (
        cache.dtype == torch.bfloat16
        and cache.ndim == 4
        and cache.shape[1:] == (2, 256, 256)
    )
    if not (valid_bf16 or _is_packed_cache(cache)):
        raise ValueError(
            "DLC KV cache kernel expects BF16 [blocks, 2, 256, 256] or "
            "packed int32 [blocks, 2, 256, 128]"
        )
    if (
        slots.ndim != 1
        or slots.shape[0] != key.shape[0]
        or slots.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("DLC KV cache slots must match token count")


def _cpu_update(
    key: torch.Tensor, value: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    _contract(key, value, cache, slots)
    k_bf16 = unpack_bf16_cache(key)[..., :128] if key.dtype == torch.int32 else key
    v_bf16 = (
        unpack_bf16_cache(value)[..., :128] if value.dtype == torch.int32 else value
    )
    unpacked = unpack_bf16_cache(cache).clone() if cache.dtype == torch.int32 else cache
    for token, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, row = divmod(slot, 256)
        unpacked[block, :, row, :128] = k_bf16[token]
        unpacked[block, :, row, 128:] = v_bf16[token]
    if cache.dtype == torch.int32:
        cache.copy_(pack_bf16_cache(unpacked))


def _pad_slots(slots: torch.Tensor) -> torch.Tensor:
    slots = slots.reshape(-1).to(torch.int32)
    count = slots.shape[0]
    padded_count = (count + 127) // 128 * 128
    indices = torch.arange(padded_count, device=slots.device, dtype=torch.int32)
    gathered = slots.index_select(0, indices.clamp_max(max(count - 1, 0)).long())
    low = torch.where(indices < count, gathered, torch.full_like(gathered, -1))
    # The SDK consumes packed int64 slots: one 128-word low half followed
    # by its sign-extension half. A negative padding slot must be -1 in
    # both halves, including rows beyond the actual token count.
    low = low.reshape(-1, 128)
    high = torch.where(low < 0, torch.full_like(low, -1), torch.zeros_like(low))
    return torch.cat((low, high), dim=-1)


@torch.library.custom_op(
    "torchtpu::reshape_and_cache_kv_",
    mutates_args=("cache",),
    device_types="cpu",
)
def reshape_and_cache_kv_(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    _cpu_update(key, value, cache, slots)


@reshape_and_cache_kv_.register_fake
def _reshape_and_cache_fake(key, value, cache, slots):
    _contract(key, value, cache, slots)
    return None


def _device_update(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    _contract(key, value, cache, slots)
    from torch_tpu._internal.compile.dlc.compact_abi import (
        CompactKernelCall,
        PaddedTensorSpec,
        call_compact_kernel,
    )

    slot_words = _pad_slots(slots)
    inputs = (key, value, slot_words, cache)
    specs = (
        _head_spec(key, PaddedTensorSpec),
        _head_spec(value, PaddedTensorSpec),
        PaddedTensorSpec(tuple(slot_words.shape), slot_words.dtype),
        _cache_spec(cache, PaddedTensorSpec),
    )
    call = CompactKernelCall(
        "custom_precompiled_custom_reshape_and_cache_kv_bf16",
        specs,
        (specs[3],),
        skip_inputs=(3,),
        initialize_outputs=(3,),
    )
    result = call_compact_kernel(call, inputs, donate_argnums=(3,))[0]
    cache.copy_(result)


@reshape_and_cache_kv_.register_kernel("privateuseone")
def _reshape_and_cache_device(key, value, cache, slots):
    _device_update(key, value, cache, slots)


@torch.library.custom_op(
    "torchtpu::reshape_and_cache_kv_heads_",
    mutates_args=("cache",),
    device_types="cpu",
)
def reshape_and_cache_kv_heads_(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    for head_start in range(0, cache.shape[1], 2):
        _cpu_update(
            key[:, head_start : head_start + 2],
            value[:, head_start : head_start + 2],
            cache[:, head_start : head_start + 2],
            slots,
        )


@reshape_and_cache_kv_heads_.register_fake
def _reshape_and_cache_heads_fake(key, value, cache, slots):
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError("DLC KV cache K/V shapes must match")
    return None


@reshape_and_cache_kv_heads_.register_kernel("privateuseone")
def _reshape_and_cache_heads_device(key, value, cache, slots):
    for head_start in range(0, cache.shape[1], 2):
        _device_update(
            key[:, head_start : head_start + 2],
            value[:, head_start : head_start + 2],
            cache[:, head_start : head_start + 2],
            slots,
        )


def write_dlc_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
) -> torch.Tensor:
    """Write an even number of 128-wide KV heads through compact kernels."""
    valid_cache = (
        cache.ndim == 4
        and cache.shape[1] % 2 == 0
        and (
            (cache.dtype == torch.bfloat16 and cache.shape[2:] == (256, 256))
            or (cache.dtype == torch.int32 and cache.shape[2:] == (256, 128))
        )
    )
    if (
        key.dtype not in (torch.bfloat16, torch.int32)
        or key.ndim != 3
        or key.shape[-1] != 128
        or not valid_cache
    ):
        raise ValueError(
            "DLC compact KV cache requires BF16 or packed int32 head pairs"
        )
    if cache.shape[1] == 2:
        reshape_and_cache_kv_(key, value, cache, slots)
    elif cache.shape[1] == 8:
        # Keep the four opaque kernel calls explicit. A Python loop around
        # contiguous head groups is inlined by Dynamo and creates an IREE
        # operand-dominance failure in the compact ABI lowering.
        c0 = cache[:, 0:2].contiguous()
        c1 = cache[:, 2:4].contiguous()
        c2 = cache[:, 4:6].contiguous()
        c3 = cache[:, 6:8].contiguous()
        reshape_and_cache_kv_(key[:, 0:2], value[:, 0:2], c0, slots)
        reshape_and_cache_kv_(key[:, 2:4], value[:, 2:4], c1, slots)
        reshape_and_cache_kv_(key[:, 4:6], value[:, 4:6], c2, slots)
        reshape_and_cache_kv_(key[:, 6:8], value[:, 6:8], c3, slots)
        cache[:, 0:2].copy_(c0)
        cache[:, 2:4].copy_(c1)
        cache[:, 4:6].copy_(c2)
        cache[:, 6:8].copy_(c3)
    else:
        reshape_and_cache_kv_heads_(key, value, cache, slots)
    return cache


def _pad_i32_metadata(values: torch.Tensor, fill: int = 0) -> torch.Tensor:
    """Build 128-word SDK metadata blocks without IREE's partial-pad bug."""
    values = values.reshape(-1).to(torch.int32)
    count = values.shape[0]
    if count % 128 == 0:
        return values.clone()
    padded_count = (count + 127) // 128 * 128
    indices = torch.arange(padded_count, dtype=torch.int32, device=values.device)
    gathered = values.index_select(0, indices.clamp_max(max(count - 1, 0)).long())
    return torch.where(indices < count, gathered, torch.full_like(gathered, fill))


def _decode_contract(
    query: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
) -> None:
    if (
        query.dtype not in (torch.bfloat16, torch.int32)
        or query.ndim != 3
        or query.shape[1:] != (16, 128)
    ):
        raise ValueError(
            "DLC paged_attention_decode expects BF16/packed-i32 query [seqs, 16, 128]"
        )
    valid_bf16 = (
        cache.dtype == torch.bfloat16
        and cache.ndim == 4
        and cache.shape[1:] == (2, 256, 256)
    )
    if not (valid_bf16 or _is_packed_cache(cache)):
        raise ValueError(
            "DLC paged_attention_decode expects BF16 or packed-i32 cache"
        )
    if (
        table.ndim != 2
        or table.shape[0] != query.shape[0]
        or table.dtype != torch.int32
    ):
        raise ValueError(
            "DLC paged_attention_decode expects int32 table [seqs, pages]"
        )
    if lengths.shape != (query.shape[0],) or lengths.dtype != torch.int32:
        raise ValueError("DLC paged_attention_decode expects int32 lengths [seqs]")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("DLC paged_attention_decode scale must be finite and positive")


@torch.library.custom_op(
    "torchtpu::paged_attention_decode",
    mutates_args=(),
    device_types="cpu",
)
def paged_attention_decode(
    query: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    _decode_contract(query, cache, table, lengths, scale)
    q_bf16 = (
        unpack_bf16_cache(query)[..., :128] if query.dtype == torch.int32 else query
    )
    c_bf16 = unpack_bf16_cache(cache) if cache.dtype == torch.int32 else cache
    outputs = []
    for seq_id, length in enumerate(lengths.tolist()):
        if length <= 0:
            outputs.append(torch.zeros_like(q_bf16[seq_id]))
            continue
        blocks = table[seq_id, : (length + 255) // 256].long()
        gathered = c_bf16[blocks].permute(1, 0, 2, 3).reshape(2, -1, 256)[:, :length]
        k, v = gathered.split(128, dim=-1)
        k = k.repeat_interleave(8, 0).float()
        v = v.repeat_interleave(8, 0).float()
        scores = (q_bf16[seq_id, :, None].float() @ k.transpose(-1, -2)) * scale
        outputs.append((scores.softmax(-1) @ v).squeeze(1).bfloat16())
    out = torch.stack(outputs)
    if query.dtype == torch.int32:
        return pack_bf16_cache(torch.nn.functional.pad(out, (0, 128)))
    return out


@paged_attention_decode.register_fake
def _decode_fake(query, cache, table, lengths, scale):
    _decode_contract(query, cache, table, lengths, scale)
    return torch.empty_like(query)


@paged_attention_decode.register_kernel("privateuseone")
def _decode_device(query, cache, table, lengths, scale):
    _decode_contract(query, cache, table, lengths, scale)
    from torch_tpu._internal.compile.dlc.compact_abi import (
        CompactKernelCall,
        PaddedTensorSpec,
        ScalarSpec,
        call_compact_kernel,
    )

    inputs = (
        query,
        cache,
        _pad_i32_metadata(table),
        _pad_i32_metadata(lengths),
    )
    specs = (
        _head_spec(inputs[0], PaddedTensorSpec),
        _cache_spec(inputs[1], PaddedTensorSpec),
        PaddedTensorSpec(tuple(inputs[2].shape), inputs[2].dtype),
        PaddedTensorSpec(tuple(inputs[3].shape), inputs[3].dtype),
    )
    scalars = (
        ScalarSpec(2, torch.int32, 1),
        ScalarSpec(scale, torch.float32, 1),
        ScalarSpec(256, torch.int32, 1),
        ScalarSpec(table.shape[1] * 256, torch.int32, 1),
    )
    call = CompactKernelCall(
        "custom_precompiled_custom_paged_attention_kv_16_2_flash_bf16",
        specs,
        (specs[0],),
        scalars,
    )
    return call_compact_kernel(call, inputs)[0]


def _prefill_contract(
    query: torch.Tensor,
    cache: torch.Tensor,
    starts: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    max_query_len: int,
    causal: bool,
) -> None:
    if (
        query.dtype not in (torch.bfloat16, torch.int32)
        or query.ndim != 3
        or query.shape[1:] != (16, 128)
    ):
        raise ValueError(
            "DLC paged_attention_prefill expects BF16/i32 query [tokens, 16, 128]"
        )
    valid_bf16 = (
        cache.dtype == torch.bfloat16
        and cache.ndim == 4
        and cache.shape[1:] == (2, 256, 256)
    )
    if not (valid_bf16 or _is_packed_cache(cache)):
        raise ValueError(
            "DLC paged_attention_prefill expects BF16 or packed-i32 cache"
        )
    if lengths.ndim != 1 or table.ndim != 2 or table.shape[0] != lengths.shape[0]:
        raise ValueError(
            "DLC paged_attention_prefill expects matching table and lengths"
        )
    if starts.shape != (lengths.shape[0] + 1,):
        raise ValueError("DLC paged_attention_prefill expects starts [reqs + 1]")
    if any(x.dtype != torch.int32 for x in (starts, table, lengths)):
        raise ValueError("DLC paged_attention_prefill expects int32 metadata")
    if max_query_len <= 0 or not math.isfinite(scale) or scale <= 0:
        raise ValueError("DLC paged_attention_prefill invalid max_query_len or scale")
    del causal


@torch.library.custom_op(
    "torchtpu::paged_attention_prefill",
    mutates_args=(),
    device_types="cpu",
)
def paged_attention_prefill(
    query: torch.Tensor,
    cache: torch.Tensor,
    starts: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    max_query_len: int,
    causal: bool,
) -> torch.Tensor:
    _prefill_contract(
        query, cache, starts, table, lengths, scale, max_query_len, causal
    )
    q_bf16 = (
        unpack_bf16_cache(query)[..., :128] if query.dtype == torch.int32 else query
    )
    c_bf16 = unpack_bf16_cache(cache) if cache.dtype == torch.int32 else cache
    output = torch.zeros_like(q_bf16)
    offsets = starts.tolist()
    for b, length in enumerate(lengths.tolist()):
        begin, end = offsets[b], offsets[b + 1]
        count = end - begin
        if count <= 0 or length <= 0:
            continue
        pages = table[b, : (length + 255) // 256].long()
        kv = c_bf16[pages].permute(1, 0, 2, 3).reshape(2, -1, 256)[:, :length]
        k, v = kv.chunk(2, dim=-1)
        k = k.repeat_interleave(8, 0).float()
        v = v.repeat_interleave(8, 0).float()
        q = q_bf16[begin:end].transpose(0, 1).float()
        scores = (q @ k.transpose(-1, -2)) * scale
        if causal:
            mask = torch.arange(length)[None, :] <= (
                torch.arange(count)[:, None] + length - count
            )
            scores = scores.masked_fill(~mask, float("-inf"))
        output[begin:end] = (scores.softmax(-1) @ v).transpose(0, 1).bfloat16()
    if query.dtype == torch.int32:
        return pack_bf16_cache(torch.nn.functional.pad(output, (0, 128)))
    return output


@paged_attention_prefill.register_fake
def _prefill_fake(query, cache, starts, table, lengths, scale, max_query_len, causal):
    _prefill_contract(
        query, cache, starts, table, lengths, scale, max_query_len, causal
    )
    return torch.empty_like(query)


@paged_attention_prefill.register_kernel("privateuseone")
def _prefill_device(query, cache, starts, table, lengths, scale, max_query_len, causal):
    _prefill_contract(
        query, cache, starts, table, lengths, scale, max_query_len, causal
    )
    import os

    if (
        query.shape[0] == table.shape[0]
        and os.environ.get("DLC_PAGED_DECODE_KERNEL", "1") != "0"
    ):
        return _decode_device(query, cache, table, lengths, scale)
    from torch_tpu._internal.compile.dlc.compact_abi import (
        CompactKernelCall,
        PaddedTensorSpec,
        ScalarSpec,
        call_compact_kernel,
    )

    offset_indices = torch.arange(
        (starts.numel() + 127) // 128 * 128, device=starts.device
    ).clamp_max(starts.numel() - 1)
    padded_starts = starts.index_select(0, offset_indices)
    table_indices = torch.arange(
        (table.shape[1] + 127) // 128 * 128, device=table.device
    ).clamp_max(table.shape[1] - 1)
    padded_table = table.index_select(1, table_indices)
    if table.shape[0] == 1:
        padded_table = _pad_i32_metadata(table)
    inputs = (
        query,
        cache,
        padded_starts,
        _pad_i32_metadata(lengths),
        _pad_i32_metadata(lengths),
        padded_table,
        _pad_i32_metadata(starts),
    )
    specs = (
        _head_spec(inputs[0], PaddedTensorSpec),
        _cache_spec(inputs[1], PaddedTensorSpec),
        *(PaddedTensorSpec(tuple(x.shape), x.dtype) for x in inputs[2:]),
    )
    scalars = tuple(
        ScalarSpec(v, dtype, 1)
        for v, dtype in (
            (max_query_len, torch.int32),
            (table.shape[1] * 256, torch.int32),
            (scale, torch.float32),
            (int(causal), torch.int32),
            (1, torch.int32),
            (0, torch.int32),
            (0, torch.int32),
            (1, torch.int32),
        )
    )
    call = CompactKernelCall(
        "custom_precompiled_custom_flash_attention_varlen_kv_bf16",
        specs,
        (specs[0], PaddedTensorSpec((128,), torch.float32)),
        scalars,
        tensor_order=(0, 1, 2, 7, 8, 3, 4, 5, 6),
    )
    return call_compact_kernel(call, inputs)[0]


def pack_bf16_cache(cache: torch.Tensor) -> torch.Tensor:
    """Pack 256-lane BF16 rows into 128 int32 words (low half, high half)."""
    bits = cache.float().view(torch.int32)
    low, high = bits.chunk(2, dim=-1)
    return (low >> 16 & 65535) | (high & -65536)


def unpack_bf16_cache(cache: torch.Tensor) -> torch.Tensor:
    """Unpack 128 int32 words back into 256-lane BF16 rows."""
    if cache.dtype != torch.int32:
        return cache
    low = (cache << 16).view(torch.float32)
    high = (cache & -65536).view(torch.float32)
    return torch.cat((low, high), dim=-1).bfloat16()


def _qk_norm_rope_contract(
    positions: torch.Tensor,
    qkv: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
) -> None:
    if (
        qkv.dtype != torch.bfloat16
        or q_weight.dtype != torch.bfloat16
        or k_weight.dtype != torch.bfloat16
    ):
        raise ValueError("DLC qk_norm_rope requires BF16 qkv and Q/K norm weights")
    if cos_sin_cache.dtype not in (torch.bfloat16, torch.int32):
        raise ValueError("DLC qk_norm_rope cos_sin_cache must be BF16 or packed int32")
    if qkv.ndim != 2 or qkv.shape[1] != 2560:
        raise ValueError("DLC qk_norm_rope expects QKV [tokens, 2560] (16q/2kv/128d)")
    if positions.shape != (qkv.shape[0],) or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("DLC qk_norm_rope expects 1D integer positions")
    if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != 128:
        raise ValueError("DLC qk_norm_rope expects cos_sin_cache [positions, 128]")
    if q_weight.shape != (128,) or k_weight.shape != (128,):
        raise ValueError("DLC qk_norm_rope expects Q/K norm weights [128]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("DLC qk_norm_rope eps must be finite and positive")


@torch.library.custom_op(
    "torchtpu::qk_norm_rope",
    mutates_args=(),
    device_types="cpu",
)
def qk_norm_rope(
    positions: torch.Tensor,
    qkv: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QK-RMSNorm + NeoX RoPE for 16q/2kv/128d BF16 QKV."""
    _qk_norm_rope_contract(positions, qkv, cos_sin_cache, q_weight, k_weight, eps)
    q, k, v = qkv.split((2048, 256, 256), dim=-1)
    coeff = cos_sin_cache[positions.long()]
    if coeff.dtype == torch.int32:
        coeff = unpack_bf16_cache(coeff)[..., :128]
    c, s = coeff.float().chunk(2, dim=-1)

    def _apply(x: torch.Tensor, weight: torch.Tensor, heads: int) -> torch.Tensor:
        x_f = x.reshape(-1, heads, 128).float()
        x_f = x_f * torch.rsqrt(x_f.square().mean(-1, keepdim=True) + eps)
        x_f = x_f * weight.float()
        a, b = x_f.chunk(2, dim=-1)
        return torch.cat(
            (a * c[:, None] - b * s[:, None], b * c[:, None] + a * s[:, None]),
            dim=-1,
        ).bfloat16()

    return (
        _apply(q, q_weight, 16),
        _apply(k, k_weight, 2),
        v.reshape(-1, 2, 128).clone(),
    )


@qk_norm_rope.register_fake
def _qk_norm_rope_fake(positions, qkv, cos_sin_cache, q_weight, k_weight, eps):
    _qk_norm_rope_contract(positions, qkv, cos_sin_cache, q_weight, k_weight, eps)
    return (
        qkv.new_empty((qkv.shape[0], 16, 128)),
        qkv.new_empty((qkv.shape[0], 2, 128)),
        qkv.new_empty((qkv.shape[0], 2, 128)),
    )


@qk_norm_rope.register_kernel("privateuseone")
def _qk_norm_rope_device(positions, qkv, cos_sin_cache, q_weight, k_weight, eps):
    _qk_norm_rope_contract(positions, qkv, cos_sin_cache, q_weight, k_weight, eps)
    from torch_tpu._internal.compile.dlc.compact_abi import (
        CompactKernelCall,
        PaddedTensorSpec,
        ScalarSpec,
        call_compact_kernel,
    )

    inputs = (_pad_i32_metadata(positions), qkv, cos_sin_cache, q_weight, k_weight)
    specs = tuple(
        PaddedTensorSpec(tuple(x.shape), torch.bfloat16, packed=True)
        if i == 2 and x.dtype == torch.int32
        else PaddedTensorSpec(tuple(x.shape), x.dtype)
        for i, x in enumerate(inputs)
    )
    outputs = tuple(
        PaddedTensorSpec((qkv.shape[0], h, 128), torch.bfloat16) for h in (16, 2, 2)
    )
    scalars = tuple(ScalarSpec(v, torch.int32, 1) for v in (128, 16, 2, 1)) + (
        ScalarSpec(eps, torch.float32, 1),
    )
    call = CompactKernelCall(
        "custom_precompiled_custom_fused_rms_norm_qkv_rotary_emb_bf16",
        specs,
        outputs,
        scalars,
    )
    out = call_compact_kernel(call, inputs)
    return out[0], out[1], out[2]


@torch.library.custom_op(
    "torchtpu::qk_norm_rope_packed",
    mutates_args=(),
    device_types="cpu",
)
def qk_norm_rope_packed(
    positions: torch.Tensor,
    qkv: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QK-RMSNorm + NeoX RoPE returning packed int32 [T, h, 128] outputs."""
    q, k, v = qk_norm_rope(positions, qkv, cos_sin_cache, q_weight, k_weight, eps)
    return (
        pack_bf16_cache(torch.nn.functional.pad(q, (0, 128))),
        pack_bf16_cache(torch.nn.functional.pad(k, (0, 128))),
        pack_bf16_cache(torch.nn.functional.pad(v, (0, 128))),
    )


@qk_norm_rope_packed.register_fake
def _qk_norm_rope_packed_fake(positions, qkv, cos_sin_cache, q_weight, k_weight, eps):
    _qk_norm_rope_contract(positions, qkv, cos_sin_cache, q_weight, k_weight, eps)
    return (
        qkv.new_empty((qkv.shape[0], 16, 128), dtype=torch.int32),
        qkv.new_empty((qkv.shape[0], 2, 128), dtype=torch.int32),
        qkv.new_empty((qkv.shape[0], 2, 128), dtype=torch.int32),
    )


@qk_norm_rope_packed.register_kernel("privateuseone")
def _qk_norm_rope_packed_device(positions, qkv, cos_sin_cache, q_weight, k_weight, eps):
    _qk_norm_rope_contract(positions, qkv, cos_sin_cache, q_weight, k_weight, eps)
    from torch_tpu._internal.compile.dlc.compact_abi import (
        CompactKernelCall,
        PaddedTensorSpec,
        ScalarSpec,
        call_compact_kernel,
    )

    inputs = (_pad_i32_metadata(positions), qkv, cos_sin_cache, q_weight, k_weight)
    specs = tuple(
        PaddedTensorSpec(tuple(x.shape), torch.bfloat16, packed=True)
        if i == 2 and x.dtype == torch.int32
        else PaddedTensorSpec(tuple(x.shape), x.dtype)
        for i, x in enumerate(inputs)
    )
    outputs = tuple(
        PaddedTensorSpec((qkv.shape[0], h, 128), torch.bfloat16, packed=True)
        for h in (16, 2, 2)
    )
    scalars = tuple(ScalarSpec(v, torch.int32, 1) for v in (128, 16, 2, 1)) + (
        ScalarSpec(eps, torch.float32, 1),
    )
    call = CompactKernelCall(
        "custom_precompiled_custom_fused_rms_norm_qkv_rotary_emb_bf16",
        specs,
        outputs,
        scalars,
    )
    out = call_compact_kernel(call, inputs)
    return out[0], out[1], out[2]


@torch.library.custom_op(
    "torchtpu::dlc_masked_embedding",
    mutates_args=(),
    device_types="cpu",
)
def dlc_masked_embedding(
    indices: torch.Tensor,
    weight: torch.Tensor,
    keep_mask: torch.Tensor,
) -> torch.Tensor:
    out = torch.nn.functional.embedding(indices.long(), weight)
    return (out.float() * keep_mask.float()).to(out.dtype)


@dlc_masked_embedding.register_fake
def _dlc_masked_embedding_fake(indices, weight, keep_mask):
    del keep_mask
    return weight.new_empty((*indices.shape, weight.shape[-1]))


@dlc_masked_embedding.register_kernel("privateuseone")
def _dlc_masked_embedding_device(indices, weight, keep_mask):
    idx = indices.to(torch.int32)
    keep = keep_mask.to(torch.float32)
    idx, keep = torch.ops.tpu._optimization_barrier([idx, keep])
    out = torch.nn.functional.embedding(idx, weight)
    out, keep = torch.ops.tpu._optimization_barrier([out, keep])
    return (out.float() * keep).to(out.dtype)
