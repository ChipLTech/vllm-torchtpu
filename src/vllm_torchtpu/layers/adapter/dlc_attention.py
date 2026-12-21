# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0.
"""Torch-only paged GQA attention backend for the DLC runtime.

The DLC backend deliberately stays inside ordinary ATen operations.  That keeps
its forward compatible with vLLM's Dynamo/FX fullgraph path and avoids creating
an independent JAX/Pallas client for a device owned by TorchTPU.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch.nn import functional as F
from vllm.config import VllmConfig
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
)

# vLLM 0.34 stores the backend enum on each Attention layer for metadata and
# logging, even when the platform selector returns a direct class path. Keep
# the enum lookup compatible with the DLC class without replacing CUSTOM's
# registered implementation or relying on a process-local backend registry.
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilder as TpuAttentionMetadataBuilder,
)

if "DLC_ATTN" not in AttentionBackendEnum.__members__:
    AttentionBackendEnum._member_map_["DLC_ATTN"] = AttentionBackendEnum.CUSTOM


def _cache_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    normalized = dtype.lower().strip()
    if normalized in ("auto", "bfloat16", "bf16"):
        return torch.bfloat16
    if normalized in ("float16", "fp16", "half"):
        return torch.float16
    if normalized in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"DLC attention does not support KV cache dtype {dtype!r}")


def _tokens_heads(x: torch.Tensor, heads: int, head_size: int) -> torch.Tensor:
    if x.ndim == 3:
        return x
    return x.reshape(-1, heads, head_size)


def derive_dlc_slots(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_size: int,
    num_tokens: int,
) -> torch.Tensor:
    """Derive the physical cache slot for every flattened query token."""
    starts = query_start_loc.reshape(-1).to(dtype=torch.int32)
    lengths = seq_lens.reshape(-1).to(dtype=torch.int32)
    num_reqs = starts.shape[0] - 1
    table = block_tables.reshape(num_reqs, -1).to(dtype=torch.int32)
    tokens = torch.arange(num_tokens, device=starts.device, dtype=torch.int32)
    # DLC's packed layout can miscompile the broadcast/reduce and gather
    # combination used to find the owning request. Static request and page
    # loops keep the selection in scalar i32 arithmetic, with one contribution
    # per live token. Padded tokens retain the initial -1 sentinel.
    slots = torch.full_like(tokens, -1)
    for request_id in range(num_reqs):
        start = starts[request_id]
        end = starts[request_id + 1]
        position = lengths[request_id] - (end - start) + tokens - start
        belongs = (tokens >= start) & (tokens < end) & (position >= 0)
        page = torch.div(position, block_size, rounding_mode="floor")
        page = page.clamp(min=0, max=table.shape[1] - 1)
        block = torch.zeros_like(tokens)
        for page_id in range(table.shape[1]):
            block = block + (page == page_id).to(torch.int32) * table[
                request_id, page_id
            ]
        slot = block * block_size + torch.remainder(position, block_size)
        slots = slots + belongs.to(torch.int32) * (slot + 1)
    return slots


def update_dlc_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
) -> torch.Tensor:
    """Write K/V rows into a merged ``[B, H, T, 2D]`` cache."""
    num_blocks, num_heads, block_size, width = kv_cache.shape
    rows = num_blocks * block_size
    flat = kv_cache.permute(0, 2, 1, 3).reshape(rows, num_heads, width)
    sink = torch.zeros_like(flat[:1])
    padded = torch.cat((flat, sink), dim=0)
    # Retain an explicit index-vector dimension until the final select. This
    # avoids unresolved scatter index materializations in DLC compilation.
    slot_columns = slots.reshape(-1, 1)
    indices = torch.where(slot_columns >= 0, slot_columns, rows).select(1, 0).long()
    # Keep the concatenation and scatter in FP32. The packed BF16 path can
    # corrupt K/V values when both operations are fused by IREE.
    # Limit per-dispatch temporary sizes for the static token buckets.
    updated = padded.float()
    # Keep the chunk schedule independent of the Dynamo-marked token
    # dimension. The DLC runner uses a fixed 256-token bucket, and empty tail
    # slices become no-op index_copy updates for smaller buckets.
    for start in range(0, 256, 32):
        end = start + 32
        updates = torch.cat((key[start:end].float(), value[start:end].float()), dim=-1)
        updated = updated.index_copy(0, indices[start:end], updates)
    updated = updated[:rows].to(kv_cache.dtype)
    updated = updated.reshape(
        num_blocks, block_size, num_heads, width
    ).permute(0, 2, 1, 3)
    kv_cache.copy_(updated)
    return updated


class DlcAttentionBackend(AttentionBackend):
    """Single-card DLC backend using the merged BF16 KV layout."""

    uses_rpa_smem_page_table: ClassVar[bool] = False
    supported_kv_cache_dtypes = ["auto", "bfloat16", "float16"]

    @staticmethod
    def get_name() -> str:
        return "DLC_ATTN"

    @staticmethod
    def get_impl_cls() -> type[DlcAttentionBackendImpl]:
        return DlcAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return TpuAttentionMetadataBuilder

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[VllmKVCacheLayout, ...]:
        return (VllmKVCacheLayout.LBHNC,)

    @staticmethod
    def get_page_size(vllm_config: VllmConfig) -> int:
        cache_config = vllm_config.cache_config
        if getattr(cache_config, "user_specified_block_size", False):
            return cache_config.block_size
        return 256

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return default_block_size if default_block_size % 256 == 0 else 256

    @staticmethod
    def get_min_page_size(vllm_config: VllmConfig) -> int:
        del vllm_config
        return 1

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[int]:
        del kv_cache_spec
        return [256]

    @classmethod
    def supports_subpage_packing(cls) -> bool:
        return False

    @staticmethod
    def get_max_num_seqs_for_pages(_pages_per_req: int) -> int:
        return 1 << 30

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> tuple[int, ...]:
        del cache_dtype_str
        return (num_blocks, num_kv_heads, block_size, head_size * 2)

    @staticmethod
    def get_kv_cache_page_size_bytes(
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        kv_cache_dtype: str | torch.dtype = "auto",
        cache_dtype_str: str | torch.dtype | None = None,
    ) -> int:
        dtype = kv_cache_dtype if cache_dtype_str is None else cache_dtype_str
        return block_size * num_kv_heads * head_size * 2 * torch.empty(
            (), dtype=_cache_dtype(dtype)
        ).element_size()

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (1, 0, 2, 3, 4, 5)
        return (0, 1, 2, 3)

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: torch.Tensor,
    ) -> None:
        del src_kv_cache, dst_kv_cache, src_to_dst
        raise RuntimeError("swap_blocks is not used for the DLC backend")


class DlcAttentionBackendImpl(AttentionImpl):
    """Traceable merged-cache paged GQA implementation."""

    supported_pcp_sharding_plans: ClassVar[frozenset] = frozenset()

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.sliding_window = sliding_window
        self.logits_soft_cap = logits_soft_cap
        self.use_causal_mask = kwargs.get("use_causal_mask", True)
        if alibi_slopes is not None:
            raise NotImplementedError("DLC attention does not support ALiBi")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("DLC attention supports decoder attention only")

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        **_: Any,
    ) -> torch.Tensor:
        del layer, output_scale, output_block_scale
        query_3d = _tokens_heads(query, self.num_heads, self.head_size)
        if attn_metadata is None or kv_cache.numel() == 0:
            result = torch.zeros_like(query_3d)
            if output is not None:
                output.copy_(result.reshape_as(output))
                return output
            return result.reshape_as(query)

        key_3d = _tokens_heads(key, self.num_kv_heads, self.head_size)
        value_3d = _tokens_heads(value, self.num_kv_heads, self.head_size)
        block_tables = attn_metadata.block_tables
        seq_lens = attn_metadata.seq_lens
        query_start_loc = attn_metadata.query_start_loc
        if block_tables is None or seq_lens is None or query_start_loc is None:
            result = torch.zeros_like(query_3d)
            if output is not None:
                output.copy_(result.reshape_as(output))
                return output
            return result.reshape_as(query)

        block_size = kv_cache.shape[2]
        slots = derive_dlc_slots(
            block_tables,
            seq_lens,
            query_start_loc,
            block_size,
            query_3d.shape[0],
        ).reshape(-1)
        cache = update_dlc_cache(key_3d, value_3d, kv_cache, slots)
        table = block_tables.reshape(query_start_loc.shape[0] - 1, -1).to(torch.int32)
        starts = query_start_loc.reshape(-1).to(torch.int32)
        lengths = seq_lens.reshape(-1).to(torch.int32)
        num_reqs = table.shape[0]
        num_tokens = query_3d.shape[0]
        cache_capacity = table.shape[1] * block_size
        cache_positions = torch.arange(
            cache_capacity, device=query.device, dtype=torch.int32
        )
        if num_reqs == 1:
            pages = table[0].to(torch.int64)
            gathered = cache.index_select(0, pages).permute(1, 0, 2, 3)
            gathered = gathered.reshape(
                self.num_kv_heads, cache_capacity, 2 * self.head_size
            )
            key_cache = gathered[..., : self.head_size].unsqueeze(0).float()
            value_cache = gathered[..., self.head_size :].unsqueeze(0).float()
            query_positions = torch.arange(
                num_tokens, device=query.device, dtype=torch.int32
            )
            valid = cache_positions[None, :] < lengths[0]
            if self.use_causal_mask:
                query_offset = lengths[0] - (starts[1] - starts[0])
                absolute_query = query_offset + query_positions - starts[0]
                valid = valid & (
                    cache_positions[None, :] <= absolute_query[:, None]
                )
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                result = F.scaled_dot_product_attention(
                    query_3d.transpose(0, 1).unsqueeze(0).float(),
                    key_cache,
                    value_cache,
                    attn_mask=valid,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scale,
                    enable_gqa=True,
                ).squeeze(0).transpose(0, 1).to(query_3d.dtype)
            belongs = (query_positions >= starts[0]) & (
                query_positions < starts[1]
            )
            result = torch.where(
                belongs[:, None, None], result, torch.zeros_like(result)
            )
            if output is not None:
                output.copy_(result.reshape_as(output))
                return output
            return result.reshape_as(query)

        # The DLC runner captures one static 256-token bucket. Keep the loop
        # schedule independent of the symbolic bucket length, while allowing
        # the final query chunk to retain its dynamic tail size.
        bucket_tokens = 256 if block_size == 256 else num_tokens
        token_ids = torch.arange(bucket_tokens, device=query.device, dtype=torch.int32)
        # Each group of query heads shares one KV head. Bound intermediate
        # sizes by processing one GQA group and at most 32 tokens at a time.
        heads_per_kv = self.num_heads // self.num_kv_heads
        chunks = []
        for token_start in range(0, bucket_tokens, 32):
            token_end = token_start + 32
            query_chunk = query_3d[token_start:token_end]
            tokens = token_ids.narrow(0, token_start, query_chunk.shape[0])
            attended_heads = []
            for kv_head in range(self.num_kv_heads):
                head_start = kv_head * heads_per_kv
                head_end = head_start + heads_per_kv
                q = query_chunk[:, head_start:head_end].transpose(0, 1).float()
                result = torch.zeros_like(q)
                for request_id in range(num_reqs):
                    pages = table[request_id].to(torch.int64)
                    start = starts[request_id]
                    end = starts[request_id + 1]
                    seq_len = lengths[request_id]
                    belongs = (tokens >= start) & (tokens < end)
                    query_position = seq_len - (end - start) + tokens - start
                    valid = cache_positions[None, :] < seq_len
                    if self.use_causal_mask:
                        valid = valid & (
                            cache_positions[None, :] <= query_position[:, None]
                        )
                    safe_valid = valid | (~belongs[:, None])
                    gathered = cache[:, kv_head].float().index_select(0, pages).reshape(
                        cache_capacity, 2 * self.head_size
                    )
                    k = gathered[:, : self.head_size]
                    v = gathered[:, self.head_size :]
                    scores = (q @ k.transpose(0, 1)) * self.scale
                    # Arithmetic masks avoid the packed broadcast select
                    # lowering, which can corrupt a fused DLC boolean mask.
                    scores = scores - (~safe_valid).float()[None, :, :] * 1e9
                    attended = scores.softmax(dim=-1) @ v
                    result = result + attended * belongs[None, :, None].float()
                # Convert each group before concatenation to keep the cast
                # and request accumulation within the SMEM allocation budget.
                attended_heads.append(result.transpose(0, 1).to(query_3d.dtype))
            chunks.append(torch.cat(attended_heads, dim=1))
        result = torch.cat(chunks, dim=0).narrow(0, 0, num_tokens)
        if output is not None:
            output.copy_(result.reshape_as(output))
            return output
        return result.reshape_as(query)
