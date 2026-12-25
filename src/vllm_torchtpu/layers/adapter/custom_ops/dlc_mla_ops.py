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
"""TorchTPU compact-ABI custom operators for DLC Sparse MLA and Indexer.

Ported from the verified GLM-5.3 TorchTPU stack (``vllm-cl``
``dlc/torchtpu-glm53-tyd``) to wrap the precompiled DLC C kernels in
``libcustom_dlc_perf_lib.so`` using V3/V4 compact descriptors.
"""

from __future__ import annotations

from functools import partial
import os

import torch
import torch.nn.functional as F


def native_panels() -> bool:
    return os.getenv("KERNEL_LAYOUT") in ("ON", "on", "1")


def mla_kv_width() -> int:
    """Physical MLA KV cache row width (elements of BF16)."""
    return 768 if native_panels() else 576


def indexer_k_width() -> int:
    """Physical Indexer K cache row width (elements of BF16)."""
    return 256 if native_panels() else 128


def _bridge():
    from torch_tpu._internal.compile.dlc.compact_abi import (
        CompactKernelCall,
        PaddedTensorSpec,
        ScalarSpec,
        call_compact_kernel,
    )

    # Current IREE DLC runtime accepts compact ScalarLite groups in V3/V4.
    return (
        partial(CompactKernelCall, legacy_scalar_lite=True),
        PaddedTensorSpec,
        ScalarSpec,
        call_compact_kernel,
    )


def pad_join_512_64_to_576(a512: torch.Tensor, b64: torch.Tensor) -> torch.Tensor:
    """Concatenate ``[..., 512]`` and ``[..., 64]`` safely on IREE-DLC."""
    a512, b64 = torch.ops.tpu._optimization_barrier([a512, b64])
    return (F.pad(a512, (0, 256)) + F.pad(b64, (512, 192)))[..., :576]


def _panel(t: torch.Tensor, width: int, spec_cls):
    return spec_cls(
        (*t.shape[:-1], width),
        torch.bfloat16,
        packed=t.dtype == torch.int32,
        padded_bf16=t.dtype == torch.bfloat16 and t.shape[-1] != width,
    )


def _mla_kv_spec(cache: torch.Tensor, spec_cls):
    if native_panels() and cache.dtype == torch.bfloat16 and cache.shape[-1] == 768:
        return _panel(cache, 576, spec_cls)
    if cache.dtype == torch.int32:
        return spec_cls((*cache.shape[:-1], 576), torch.bfloat16, packed=True)
    return spec_cls(tuple(cache.shape), torch.bfloat16)


def _indexer_k_spec(cache: torch.Tensor, spec_cls):
    if native_panels() and cache.dtype == torch.bfloat16 and cache.shape[-1] == 256:
        return _panel(cache, 128, spec_cls)
    if cache.dtype == torch.int32:
        return spec_cls((*cache.shape[:-1], 128), torch.bfloat16, packed=True)
    return spec_cls(tuple(cache.shape), torch.bfloat16)


def _mla_slots(slot_mapping: torch.Tensor) -> torch.Tensor:
    """Format slot mapping words for ``custom_concat_and_cache_mla_bf16``."""
    slots = slot_mapping.flatten().to(torch.int32)
    if slots.numel() <= 128:
        return slots
    low = slots.reshape(-1, 128)
    return torch.cat((low, low >> 31), dim=1).reshape(2, -1)


# ---------------------------------------------------------------------------
# 1. concat_and_cache_mla_
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::concat_and_cache_mla_",
    mutates_args=("kv_cache",),
    device_types="cpu",
)
def concat_and_cache_mla_(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    flat = kv_cache.view(-1, kv_cache.shape[-1])
    valid = slot_mapping >= 0
    if valid.any():
        slots = slot_mapping[valid].long()
        flat[slots, : kv_c.shape[-1]] = kv_c[valid]
        flat[slots, kv_c.shape[-1] : kv_c.shape[-1] + k_pe.shape[-1]] = k_pe[valid]


@concat_and_cache_mla_.register_fake
def _concat_and_cache_mla_fake(kv_c, k_pe, kv_cache, slot_mapping):
    return None


@concat_and_cache_mla_.register_kernel("privateuseone")
def _concat_and_cache_mla_device(kv_c, k_pe, kv_cache, slot_mapping):
    call_cls, spec_cls, _, invoke = _bridge()
    kv_c_2d = kv_c.reshape(-1, kv_c.shape[-1])
    k_pe_2d = k_pe.reshape(-1, k_pe.shape[-1])
    slots = slot_mapping.flatten()
    kv_spec = _mla_kv_spec(kv_cache, spec_cls)

    def write(keys, rope, mapping, cache):
        words = _mla_slots(mapping)
        inputs = (keys, rope, words, cache)
        in_specs = (
            _panel(keys, 512, spec_cls),
            _panel(rope, 64, spec_cls),
            spec_cls(tuple(words.shape), torch.int32),
            kv_spec,
        )
        call = call_cls(
            "custom_precompiled_custom_concat_and_cache_mla_bf16",
            in_specs,
            (kv_spec,),
            skip_inputs=(3,),
            initialize_outputs=(3,),
            native_bf16=kv_spec.padded_bf16,
        )
        return invoke(call, inputs, donate_argnums=(3,))[0]

    aligned = slots.numel() // 128 * 128
    if 0 < aligned < slots.numel():
        updated = write(kv_c_2d[:aligned], k_pe_2d[:aligned], slots[:aligned], kv_cache)
        updated = write(kv_c_2d[aligned:], k_pe_2d[aligned:], slots[aligned:], updated)
    else:
        updated = write(kv_c_2d, k_pe_2d, slots, kv_cache)
    kv_cache.copy_(updated)


# ---------------------------------------------------------------------------
# 2. indexer_k_cache_update_
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::indexer_k_cache_update_",
    mutates_args=("kv_cache",),
    device_types="cpu",
)
def indexer_k_cache_update_(
    kv_cache: torch.Tensor,
    k: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    flat = kv_cache.view(-1, kv_cache.shape[-1])
    valid = slot_mapping >= 0
    if valid.any():
        flat[slot_mapping[valid].long(), : k.shape[-1]] = k[valid]


@indexer_k_cache_update_.register_fake
def _indexer_k_cache_update_fake(kv_cache, k, slot_mapping):
    return None


@indexer_k_cache_update_.register_kernel("privateuseone")
def _indexer_k_cache_update_device(kv_cache, k, slot_mapping):
    call_cls, spec_cls, _, invoke = _bridge()
    slots_i32 = slot_mapping.flatten().to(torch.int32)
    k_2d = k.reshape(-1, k.shape[-1])
    k_spec = _indexer_k_spec(kv_cache, spec_cls)
    inputs = (kv_cache, k_2d, slots_i32)
    in_specs = (
        k_spec,
        _panel(k_2d, k_spec.shape[-1], spec_cls),
        spec_cls((slots_i32.shape[0],), torch.int32),
    )
    call = call_cls(
        "custom_precompiled_custom_indexer_k_cache_update_bf16",
        in_specs,
        (k_spec,),
        tensor_order=(0, 3, 1, 2),
        skip_inputs=(0,),
        initialize_outputs=(0,),
        native_bf16=k_spec.padded_bf16,
    )
    updated = invoke(call, inputs, donate_argnums=(0,))[0]
    kv_cache.copy_(updated)


# ---------------------------------------------------------------------------
# 3. cp_gather_indexer_k_cache
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::cp_gather_indexer_k_cache",
    mutates_args=(),
    device_types="cpu",
)
def cp_gather_indexer_k_cache(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    total_tokens: int,
    num_reqs: int,
    packed: bool = False,
) -> torch.Tensor:
    head_dim = kv_cache.shape[-1]
    block_size = kv_cache.shape[1]
    dtype = torch.int32 if packed else torch.bfloat16
    out = torch.empty((total_tokens, head_dim), dtype=dtype, device=kv_cache.device)
    for r in range(num_reqs):
        start = int(cu_seq_lens[r].item())
        end = int(cu_seq_lens[r + 1].item())
        seq_len = end - start
        if seq_len <= 0:
            continue
        n_blocks = (seq_len + block_size - 1) // block_size
        blocks = block_table[r, :n_blocks].long()
        out[start:end] = kv_cache[blocks].reshape(-1, head_dim)[:seq_len]
    return out


@cp_gather_indexer_k_cache.register_fake
def _cp_gather_indexer_k_cache_fake(
    kv_cache, block_table, cu_seq_lens, total_tokens, num_reqs, packed=False
):
    head_dim = 128 if kv_cache.dtype == torch.int32 else kv_cache.shape[-1]
    dtype = torch.int32 if packed else torch.bfloat16
    return torch.empty((total_tokens, head_dim), dtype=dtype, device=kv_cache.device)


@cp_gather_indexer_k_cache.register_kernel("privateuseone")
def _cp_gather_indexer_k_cache_device(
    kv_cache, block_table, cu_seq_lens, total_tokens, num_reqs, packed=False
):
    call_cls, spec_cls, scalar_cls, invoke = _bridge()
    bt = block_table.to(torch.int32)
    cu = cu_seq_lens.to(torch.int32)
    k_spec = _indexer_k_spec(kv_cache, spec_cls)
    head_dim = k_spec.shape[-1]
    inputs = (kv_cache, bt, cu)
    in_specs = (
        k_spec,
        spec_cls(tuple(bt.shape), torch.int32),
        spec_cls(tuple(cu.shape), torch.int32),
    )
    out_specs = (
        spec_cls(
            (int(total_tokens), head_dim),
            torch.bfloat16,
            packed=packed,
            padded_bf16=k_spec.padded_bf16,
        ),
    )
    scalars = (scalar_cls(int(num_reqs), torch.int32, group=0, lite=True),)
    call = call_cls(
        "custom_precompiled_custom_cp_gather_indexer",
        in_specs,
        out_specs,
        scalars,
        native_bf16=k_spec.padded_bf16,
    )
    return invoke(call, inputs)[0]


# ---------------------------------------------------------------------------
# 4. multi_query_attention (prefill indexer logits)
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::multi_query_attention",
    mutates_args=(),
    device_types="cpu",
)
def multi_query_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    m, h, _ = q.shape
    n = k.shape[0]
    if native_panels() and q.shape[-1] == 256:
        q, k, weights = q[..., :128], k[..., :128], weights[..., :h]
    q_weighted = (q.float() * weights.float().unsqueeze(-1)).sum(dim=1)
    logits = q_weighted @ k.float().T
    pos = torch.arange(n, device=q.device, dtype=torch.int32)[None, :]
    valid = (pos >= cu_seqlen_ks[:, None]) & (pos < cu_seqlen_ke[:, None])
    return logits.masked_fill(~valid, float("-inf"))


@multi_query_attention.register_fake
def _multi_query_attention_fake(q, k, weights, cu_seqlen_ks, cu_seqlen_ke):
    return torch.empty((q.shape[0], k.shape[0]), dtype=torch.float32, device=q.device)


@multi_query_attention.register_kernel("privateuseone")
def _multi_query_attention_device(q, k, weights, cu_seqlen_ks, cu_seqlen_ke):
    call_cls, spec_cls, scalar_cls, invoke = _bridge()
    w_bf16 = weights if weights.dtype == torch.int32 else weights.to(torch.bfloat16)
    native = native_panels() and q.dtype == torch.bfloat16
    ks = cu_seqlen_ks.flatten().to(torch.int32)
    ke = cu_seqlen_ke.flatten().to(torch.int32)
    m = q.shape[0]
    n = k.shape[0]
    inputs = (q, k, w_bf16, ks, ke)
    in_specs = (
        _panel(q, 128 if native else q.shape[-1], spec_cls),
        _panel(k, 128 if native else k.shape[-1], spec_cls),
        _panel(w_bf16, q.shape[-2], spec_cls),
        spec_cls(tuple(ks.shape), torch.int32),
        spec_cls(tuple(ke.shape), torch.int32),
    )
    out_specs = (spec_cls((m, n), torch.float32),)
    scalars = (scalar_cls(0, torch.int32, group=1),)
    call = call_cls(
        "custom_precompiled_custom_multi_query_attention_bf16",
        in_specs,
        out_specs,
        scalars,
        native_bf16=native,
    )
    return invoke(call, inputs)[0]


# ---------------------------------------------------------------------------
# 5. paged_multi_query_attention (decode indexer logits)
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::paged_multi_query_attention",
    mutates_args=(),
    device_types="cpu",
)
def paged_multi_query_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    b, next_n, _, _ = q.shape
    block_size = kv_cache.shape[1]
    out = torch.full(
        (b * next_n, max_model_len), float("-inf"), dtype=torch.float32, device=q.device
    )
    for r in range(b):
        ctx = int(context_lens[r].item())
        if ctx <= 0:
            continue
        n_blocks = (ctx + block_size - 1) // block_size
        k_seq = kv_cache[block_table[r, :n_blocks].long()].reshape(
            -1, kv_cache.shape[-1]
        )[:ctx]
        for s in range(next_n):
            row = r * next_n + s
            qw = (q[r, s].float() * weights[row].float().unsqueeze(-1)).sum(dim=0)
            out[row, :ctx] = qw @ k_seq.float().T
    return out


@paged_multi_query_attention.register_fake
def _paged_multi_query_attention_fake(
    q, kv_cache, weights, context_lens, block_table, max_model_len
):
    b, next_n, _, _ = q.shape
    return torch.empty(
        (b * next_n, int(max_model_len)), dtype=torch.float32, device=q.device
    )


@paged_multi_query_attention.register_kernel("privateuseone")
def _paged_multi_query_attention_device(
    q, kv_cache, weights, context_lens, block_table, max_model_len
):
    call_cls, spec_cls, scalar_cls, invoke = _bridge()
    b, next_n, _, _ = q.shape
    w_bf16 = weights if weights.dtype == torch.int32 else weights.to(torch.bfloat16)
    cl = context_lens.flatten().to(torch.int32)
    bt = block_table.to(torch.int32)
    k_spec = _indexer_k_spec(kv_cache, spec_cls)
    native = k_spec.padded_bf16
    inputs = (q, kv_cache, w_bf16, cl, bt)
    in_specs = (
        _panel(q, 128 if native else q.shape[-1], spec_cls),
        k_spec,
        _panel(w_bf16, q.shape[-2], spec_cls),
        spec_cls(tuple(cl.shape), torch.int32),
        spec_cls(tuple(bt.shape), torch.int32),
    )
    out_specs = (spec_cls((b * next_n, int(max_model_len)), torch.float32),)
    scalars = (scalar_cls(int(max_model_len), torch.int32, group=1),)
    call = call_cls(
        "custom_precompiled_custom_paged_multi_query_attention_bf16",
        in_specs,
        out_specs,
        scalars,
        native_bf16=native,
    )
    return invoke(call, inputs)[0]


# ---------------------------------------------------------------------------
# 6. top_k_per_row_decode
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::top_k_per_row_decode",
    mutates_args=(),
    device_types="cpu",
)
def top_k_per_row_decode(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    next_n: int,
    topk: int,
) -> torch.Tensor:
    num_rows, cols = logits.shape
    out = torch.full((num_rows, topk), -1, dtype=torch.int32, device=logits.device)
    flat_lens = seq_lens.flatten()
    for r in range(num_rows):
        row_end = (
            int(flat_lens[r].item())
            if seq_lens.ndim == 2
            else int(flat_lens[r // next_n].item()) - next_n + (r % next_n) + 1
        )
        row_end = max(0, min(row_end, cols))
        if row_end == 0:
            continue
        k_eff = min(topk, row_end)
        out[r, :k_eff] = logits[r, :row_end].topk(k_eff, dim=-1).indices.to(torch.int32)
    return out


@top_k_per_row_decode.register_fake
def _top_k_per_row_decode_fake(logits, seq_lens, next_n, topk):
    return torch.empty(
        (logits.shape[0], int(topk)), dtype=torch.int32, device=logits.device
    )


@top_k_per_row_decode.register_kernel("privateuseone")
def _top_k_per_row_decode_device(logits, seq_lens, next_n, topk):
    call_cls, spec_cls, scalar_cls, invoke = _bridge()
    logits_f32 = logits.to(torch.float32)
    sl_i32 = seq_lens.to(torch.int32)
    num_rows, num_cols = logits_f32.shape
    inputs = (logits_f32, sl_i32)
    in_specs = (
        spec_cls((num_rows, num_cols), torch.float32),
        spec_cls(tuple(sl_i32.shape), torch.int32),
    )
    out_specs = (spec_cls((num_rows, int(topk)), torch.int32),)
    scalars = tuple(
        scalar_cls(int(v), torch.int32, group=0, lite=True)
        for v in (next_n, num_rows, num_cols, 1, topk)
    )
    call = call_cls(
        "custom_precompiled_custom_topk_per_row_decode", in_specs, out_specs, scalars
    )
    return invoke(call, inputs)[0]


# ---------------------------------------------------------------------------
# 7. convert_req_index_to_global_index
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::convert_req_index_to_global_index",
    mutates_args=(),
    device_types="cpu",
)
def convert_req_index_to_global_index(
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    token_indices: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    num_topk = token_indices.shape[1]
    max_blocks = block_table.shape[1]
    valid_mask = token_indices >= 0
    block_id = token_indices // block_size
    inblock_off = token_indices % block_size
    valid_block = (block_id < max_blocks) & valid_mask
    req_exp = req_id.unsqueeze(1).expand(-1, num_topk)
    base = block_table[req_exp.long(), block_id.clamp(0, max_blocks - 1).long()]
    global_idx = (base * block_size + inblock_off).to(torch.int32)
    return torch.where(valid_block, global_idx, torch.full_like(global_idx, -1))


@convert_req_index_to_global_index.register_fake
def _convert_req_index_to_global_index_fake(
    req_id, block_table, token_indices, block_size
):
    return torch.empty_like(token_indices, dtype=torch.int32)


@convert_req_index_to_global_index.register_kernel("privateuseone")
def _convert_req_index_to_global_index_device(
    req_id, block_table, token_indices, block_size
):
    call_cls, spec_cls, scalar_cls, invoke = _bridge()
    req_i32 = req_id.flatten().to(torch.int32)
    bt_i32 = block_table.to(torch.int32)
    ti_i32 = token_indices.to(torch.int32)
    inputs = (req_i32, bt_i32, ti_i32)
    in_specs = (
        spec_cls(tuple(req_i32.shape), torch.int32),
        spec_cls(tuple(bt_i32.shape), torch.int32),
        spec_cls(tuple(ti_i32.shape), torch.int32),
    )
    out_specs = (spec_cls(tuple(ti_i32.shape), torch.int32),)
    scalars = (scalar_cls(int(block_size), torch.int32, group=1),)
    call = call_cls(
        "custom_precompiled_custom_convert_req_index_to_global_index",
        in_specs,
        out_specs,
        scalars,
    )
    return invoke(call, inputs)[0]


# ---------------------------------------------------------------------------
# 8. deepseek_rope (interleaved 64-dim BF16 RoPE, preserving trailing lanes)
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "dlc_mla::deepseek_rope",
    mutates_args=(),
    device_types="cpu",
)
def deepseek_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    coeff = table[positions.long(), :64].float()
    cos, sin = coeff.repeat_interleave(2, -1).unsqueeze(1).chunk(2, -1)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        active = x[..., :64]
        pair = torch.stack((-active[..., 1::2], active[..., ::2]), -1).flatten(-2)
        rotated = (active.float() * cos + pair.float() * sin).to(x.dtype)
        return torch.cat((rotated, x[..., 64:]), dim=-1)

    return _rotate(query), _rotate(key)


@deepseek_rope.register_fake
def _deepseek_rope_fake(positions, query, key, table):
    return torch.empty_like(query), torch.empty_like(key)


@deepseek_rope.register_kernel("privateuseone")
def _deepseek_rope_device(positions, query, key, table):
    call_cls, spec_cls, _, invoke = _bridge()
    native = table.dtype == torch.bfloat16
    pos_i32 = positions.flatten().to(torch.int32)
    heads = (_panel(query, 64, spec_cls), _panel(key, 64, spec_cls))
    specs = (
        spec_cls(tuple(pos_i32.shape), torch.int32),
        *heads,
        _panel(table, 64, spec_cls),
    )
    call = call_cls(
        "custom_precompiled_custom_vllm_deepseek_nope_rope",
        specs,
        heads,
        native_bf16=native,
    )
    return tuple(invoke(call, (pos_i32, query, key, table)))


_SHARED_ROPE_TABLES: dict[tuple[str, int, int, float], torch.Tensor] = {}


def get_dlc_rope_table(
    rotary_emb: torch.nn.Module,
    device: torch.device,
    max_len: int | None = None,
) -> torch.Tensor:
    """Build or fetch shared ``[rows, 256]`` BF16 cos/sin table for DLC RoPE.

    GLM-5.3 declares ``max_position_embeddings=1048576``; capping rows to
    ``max_model_len`` and sharing one device buffer across identical layers
    prevents multiplying 512 MiB tables across 78 layers.
    """
    cached = getattr(rotary_emb, "_dlc_rope_table_256", None)
    if isinstance(cached, torch.Tensor) and cached.device == device:
        return cached
    raw = getattr(rotary_emb, "cos_sin_cache", None)
    if max_len is None:
        try:
            from vllm.config import get_current_vllm_config_or_none

            cfg = get_current_vllm_config_or_none()
            if cfg is not None and cfg.model_config is not None:
                max_len = int(cfg.model_config.max_model_len)
        except Exception:  # noqa: S110
            max_len = None
    if isinstance(raw, torch.Tensor) and raw.ndim == 2 and raw.shape[1] >= 64:
        rows = int(raw.shape[0])
        if max_len is not None and max_len > 0:
            rows = min(rows, max_len)
    else:
        rows = int(rotary_emb.max_position_embeddings)
        if max_len is not None and max_len > 0:
            rows = min(rows, max_len)
    base = float(getattr(rotary_emb, "base", 8000000.0))
    cache_key = (str(device), rows, int(getattr(rotary_emb, "rotary_dim", 64)), base)
    shared = _SHARED_ROPE_TABLES.get(cache_key)
    if shared is not None and shared.device == device:
        rotary_emb.register_buffer("_dlc_rope_table_256", shared, persistent=False)
        return shared
    if isinstance(raw, torch.Tensor) and raw.ndim == 2 and raw.shape[1] >= 64:
        coeff = raw[:rows].detach().to(device="cpu", dtype=torch.bfloat16)[:, :64]
    else:
        inv_freq = rotary_emb.inv_freq.detach().cpu().float()
        with torch.device("cpu"):
            phase = torch.arange(rows, dtype=torch.float32)[:, None] * inv_freq[None]
            coeff = torch.cat((phase.cos(), phase.sin()), dim=-1).to(torch.bfloat16)
    with torch.device("cpu"):
        table = F.pad(coeff, (0, 192)).contiguous()
    table = table.to(device)
    _SHARED_ROPE_TABLES[cache_key] = table
    rotary_emb.register_buffer("_dlc_rope_table_256", table, persistent=False)
    return table
