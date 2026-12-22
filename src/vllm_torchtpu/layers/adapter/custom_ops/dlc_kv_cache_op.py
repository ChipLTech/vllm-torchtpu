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
"""DLC compact-ABI KV cache update for TorchTPU."""

from __future__ import annotations

import torch


def _contract(
    key: torch.Tensor, value: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise ValueError("DLC KV cache kernel requires BF16 K/V")
    if key.ndim != 3 or key.shape[1:] != (2, 128) or value.shape != key.shape:
        raise ValueError("DLC KV cache kernel expects K/V [tokens, 2, 128]")
    if (
        cache.dtype != torch.bfloat16
        or cache.ndim != 4
        or cache.shape[1:] != (2, 256, 256)
    ):
        raise ValueError("DLC KV cache kernel expects cache [blocks, 2, 256, 256]")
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
    for token, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, row = divmod(slot, 256)
        cache[block, :, row, :128] = key[token]
        cache[block, :, row, 128:] = value[token]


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
        PaddedTensorSpec(tuple(key.shape), key.dtype),
        PaddedTensorSpec(tuple(value.shape), value.dtype),
        PaddedTensorSpec(tuple(slot_words.shape), slot_words.dtype),
        PaddedTensorSpec(tuple(cache.shape), cache.dtype),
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
    if (
        key.dtype != torch.bfloat16
        or key.ndim != 3
        or key.shape[-1] != 128
        or cache.ndim != 4
        or cache.shape[2:] != (256, 256)
        or cache.shape[1] % 2
    ):
        raise ValueError("DLC compact KV cache requires BF16 head pairs")
    if cache.shape[1] == 8:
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
