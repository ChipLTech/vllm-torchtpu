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
"""TorchTPU DLC Sparse MLA and Indexer attention backends for GLM-5.3."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, cast

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache, Indexer
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionMetadataBuilder,
    AttentionType,
    MLAAttentionImpl,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

from vllm_torchtpu.layers.adapter.custom_ops import dlc_mla_ops
from vllm_torchtpu.layers.adapter.dlc_attention import derive_dlc_slots
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadataBuilder as TpuAttentionMetadataBuilder,
)

if "DLC_MLA" not in AttentionBackendEnum.__members__:
    AttentionBackendEnum._member_map_["DLC_MLA"] = AttentionBackendEnum.FLASH_ATTN_MLA


def _ensure_dlc_mla_kernels_registered() -> None:
    import torch_tpu._internal.compile.dlc.kernels.sparse_attention  # noqa: F401
    import torch_tpu._internal.compile.dlc.kernels.topk_2048  # noqa: F401


def _req_id_per_token(query_start_loc: torch.Tensor, num_tokens: int) -> torch.Tensor:
    starts = query_start_loc.reshape(-1).to(torch.int32)
    num_reqs = starts.shape[0] - 1
    tokens = torch.arange(num_tokens, device=starts.device, dtype=torch.int32)
    req_ids = torch.zeros_like(tokens)
    for r in range(num_reqs):
        belongs = (tokens >= starts[r]) & (tokens < starts[r + 1])
        req_ids = req_ids + belongs.to(torch.int32) * r
    return req_ids


def _token_positions(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cu_seqlen_ks, cu_seqlen_ke)`` per query token."""
    starts = query_start_loc.reshape(-1).to(torch.int32)
    lengths = seq_lens.reshape(-1).to(torch.int32)
    num_reqs = starts.shape[0] - 1
    tokens = torch.arange(num_tokens, device=starts.device, dtype=torch.int32)
    ks = torch.zeros_like(tokens)
    ke = torch.zeros_like(tokens)
    cum = torch.zeros((), device=starts.device, dtype=torch.int32)
    for r in range(num_reqs):
        start = starts[r]
        end = starts[r + 1]
        seq_len = lengths[r]
        belongs = (tokens >= start) & (tokens < end)
        pos = seq_len - (end - start) + (tokens - start)
        ks = ks + belongs.to(torch.int32) * cum
        ke = ke + belongs.to(torch.int32) * (cum + pos + 1)
        cum = cum + seq_len
    return ks, ke


def _cu_seq_lens(seq_lens: torch.Tensor) -> torch.Tensor:
    """Inclusive prefix sum starting at 0, without ``torch.cumsum``.

    ``torch.cumsum`` on int32 lowers to a ``chlo.scan`` composite which the
    DLC IREE plugin's VHLO serializer rejects ("failed to legalize operation
    'vhlo.composite_v2'"). ``num_reqs`` is a static Python int inside the
    captured graph, so an unrolled prefix sum keeps the graph legal.
    """
    lengths = seq_lens.reshape(-1).to(torch.int32)
    n = int(lengths.shape[0])
    acc = torch.zeros((), device=lengths.device, dtype=torch.int32)
    parts = [torch.zeros((1,), device=lengths.device, dtype=torch.int32)]
    for i in range(n):
        acc = acc + lengths[i]
        parts.append(acc.reshape(1))
    return torch.cat(parts, dim=0)


class DlcMLAAttentionBackend(AttentionBackend):
    """DLC Sparse MLA backend with unified BF16 ``[B, T, 1, 768]`` cache."""

    uses_rpa_smem_page_table: ClassVar[bool] = False
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "DLC_MLA"

    @staticmethod
    def get_impl_cls() -> type[DlcMLAAttentionImpl]:
        return DlcMLAAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return TpuAttentionMetadataBuilder

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[VllmKVCacheLayout, ...]:
        return (VllmKVCacheLayout.LBNHC,)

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
        del num_kv_heads, head_size, cache_dtype_str
        return (num_blocks, block_size, 1, dlc_mla_ops.mla_kv_width())

    @staticmethod
    def get_kv_cache_page_size_bytes(
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        kv_cache_dtype: str | torch.dtype = "auto",
        cache_dtype_str: str | torch.dtype | None = None,
    ) -> int:
        del num_kv_heads, head_size, kv_cache_dtype, cache_dtype_str
        return block_size * dlc_mla_ops.mla_kv_width() * 2

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        page_bytes = cls.get_kv_cache_page_size_bytes(
            spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype
        )
        return dataclasses.replace(
            spec, num_head_slots=1, state_content_bytes=page_bytes // spec.block_size
        )

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (1, 0, 2, 3, 4)
        return (0, 1, 2, 3)

    @staticmethod
    def swap_blocks(
        src_kv_cache: torch.Tensor,
        dst_kv_cache: torch.Tensor,
        src_to_dst: torch.Tensor,
    ) -> None:
        del src_kv_cache, dst_kv_cache, src_to_dst
        raise RuntimeError("swap_blocks is not used for the DLC MLA backend.")


class DlcDeepseekV32IndexerBackend(DeepseekV32IndexerBackend):
    """DLC Indexer K cache backend using BF16 ``[B, T, 256]`` layout."""

    @staticmethod
    def get_name() -> str:
        return "DLC_INDEXER"

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[VllmKVCacheLayout, ...]:
        return (VllmKVCacheLayout.LBNHC,)

    @staticmethod
    def get_page_size(vllm_config: VllmConfig) -> int:
        return DlcMLAAttentionBackend.get_page_size(vllm_config)

    @staticmethod
    def get_min_page_size(vllm_config: VllmConfig) -> int:
        return DlcMLAAttentionBackend.get_min_page_size(vllm_config)

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> tuple[int, ...]:
        del num_kv_heads, head_size, cache_dtype_str
        return (num_blocks, block_size, dlc_mla_ops.indexer_k_width())

    @classmethod
    def get_kv_cache_page_size_bytes(
        cls,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str | torch.dtype = "auto",
    ) -> int:
        del num_kv_heads, head_size, cache_dtype_str
        return block_size * dlc_mla_ops.indexer_k_width() * 2

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        page_bytes = cls.get_kv_cache_page_size_bytes(
            spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype
        )
        return dataclasses.replace(
            spec, num_head_slots=1, state_content_bytes=page_bytes // spec.block_size
        )


class DlcIndexerCache(DeepseekV32IndexerCache):
    """Indexer K cache bound to ``DlcDeepseekV32IndexerBackend``."""

    def get_attn_backend(self) -> type[DeepseekV32IndexerBackend]:
        return DlcDeepseekV32IndexerBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        del vllm_config
        block_size = self.cache_config.block_size
        width = dlc_mla_ops.indexer_k_width()
        return MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=width,
            dtype=torch.bfloat16,
            page_size_padded=block_size * width * 2,
            num_head_slots=1,
            state_content_bytes=width * 2,
        )


class DlcIndexer(Indexer):
    """BF16 DLC Indexer rebound onto vLLM's ``Indexer`` in place."""

    @classmethod
    def rebind(cls, indexer: Indexer) -> DlcIndexer:
        if isinstance(indexer, cls):
            return indexer
        indexer.__class__ = cls
        indexer.k_cache.__class__ = DlcIndexerCache
        indexer.k_cache.head_dim = dlc_mla_ops.indexer_k_width()
        indexer.k_cache.dtype = torch.bfloat16
        return cast(DlcIndexer, indexer)

    def forward(
        self, hidden_states: torch.Tensor, qr: torch.Tensor, positions, rotary_emb
    ) -> torch.Tensor:
        _ensure_dlc_mla_kernels_registered()
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim).to(torch.bfloat16)
        kw, _ = self.wk_weights_proj(hidden_states)
        k = self.k_norm(kw[:, : self.head_dim]).to(torch.bfloat16)
        weights = kw[:, self.head_dim :]
        # Pad 128 -> 256 once so custom_vllm_deepseek_nope_rope rotates [0:64]
        # and preserves NoPE [64:128] without splitting non-aligned 64-wide rows.
        table = rotary_emb._dlc_rope_table_256
        q_256 = torch.nn.functional.pad(q, (0, 256 - self.head_dim))
        k_256 = torch.nn.functional.pad(k.unsqueeze(1), (0, 256 - self.head_dim))
        q_rot, k_rot = torch.ops.dlc_mla.deepseek_rope(
            positions.flatten().to(torch.int32), q_256, k_256, table
        )
        if dlc_mla_ops.native_panels():
            q = q_rot
            k = k_rot.squeeze(1)
        else:
            q = q_rot[..., : self.head_dim]
            k = k_rot.squeeze(1)[..., : self.head_dim]
        weights = (weights * self.softmax_scale * self.n_head_scale).to(torch.bfloat16)

        num_tokens = hidden_states.shape[0]
        attn_metadata, _, kv_cache, _ = get_attention_context(self.k_cache.prefix)
        if kv_cache is None or kv_cache.numel() == 0:
            return self.topk_indices_buffer[:num_tokens]

        cache_3d = kv_cache.reshape(kv_cache.shape[0], kv_cache.shape[1], -1)
        block_size = cache_3d.shape[1]
        slots = derive_dlc_slots(
            attn_metadata.block_tables,
            attn_metadata.seq_lens,
            attn_metadata.query_start_loc,
            block_size,
            num_tokens,
        )
        torch.ops.dlc_mla.indexer_k_cache_update_(cache_3d, k, slots)

        seq_lens = attn_metadata.seq_lens.reshape(-1).to(torch.int32)
        query_start_loc = attn_metadata.query_start_loc.reshape(-1).to(torch.int32)
        num_reqs = int(query_start_loc.shape[0]) - 1
        block_tables = attn_metadata.block_tables.reshape(num_reqs, -1).to(torch.int32)
        max_seq_cap = int(block_tables.shape[1]) * int(block_size)
        topk_tokens = int(self.topk_tokens)

        # Static-shape gather path: avoid branching on num_tokens vs num_reqs
        # so Dynamo does not specialize dynamic num_tokens during aot_compile.
        cu_seq_lens = _cu_seq_lens(seq_lens)
        static_total = min(int(self.max_total_seq_len), num_reqs * max_seq_cap)
        ks, ke = _token_positions(query_start_loc, seq_lens, num_tokens)
        k_gathered = torch.ops.dlc_mla.cp_gather_indexer_k_cache(
            cache_3d,
            block_tables,
            cu_seq_lens,
            static_total,
            num_reqs,
            packed=False,
        )
        logits = torch.ops.dlc_mla.multi_query_attention(
            q, k_gathered, weights, ks, ke
        )
        count = min(topk_tokens, logits.shape[-1])
        _, raw_idx = torch.ops.dlc.topk_2048(logits, count, True, False)
        local = raw_idx - ks[:, None].to(torch.int32)
        valid = (raw_idx >= ks[:, None]) & (raw_idx < ke[:, None])
        local = torch.where(valid, local, torch.full_like(local, -1))
        if count < topk_tokens:
            pad = torch.full(
                (num_tokens, topk_tokens - count),
                -1,
                device=q.device,
                dtype=torch.int32,
            )
            out_idx = torch.cat([local, pad], dim=-1)
        else:
            out_idx = local

        self.topk_indices_buffer[:num_tokens, :topk_tokens].copy_(out_idx)
        return out_idx


class DlcMLAAttentionImpl(MLAAttentionImpl):
    """DLC Sparse MLA attention implementation using compact-ABI C kernels."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        q_lora_rank: int | None = None,
        kv_lora_rank: int | None = None,
        qk_nope_head_dim: int | None = None,
        qk_rope_head_dim: int | None = None,
        qk_head_dim: int | None = None,
        v_head_dim: int | None = None,
        kv_b_proj: Any = None,
        indexer: Any = None,
        **kwargs: Any,
    ) -> None:
        del alibi_slopes, sliding_window, kv_cache_dtype, logits_soft_cap
        del kv_sharing_target_layer_name, q_lora_rank, qk_head_dim, kwargs
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.attn_type = attn_type
        self.kv_lora_rank = int(kv_lora_rank or 512)
        self.qk_nope_head_dim = int(qk_nope_head_dim or 192)
        self.qk_rope_head_dim = int(qk_rope_head_dim or 64)
        self.v_head_dim = int(v_head_dim or 256)
        self.kv_b_proj = kv_b_proj
        self.indexer = indexer

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        del act_dtype

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: Any,
        layer: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del q, kv_c_and_k_pe_cache, attn_metadata, layer
        raise NotImplementedError(
            "DlcMLAAttentionImpl uses forward() with DLC sparse MLA kernels."
        )

    def forward(
        self,
        layer: Any,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor | None = None,
        topk_indices: torch.Tensor | None = None,
        q_dcp_replicated: Any = None,
    ) -> torch.Tensor:
        del output, q_dcp_replicated
        _ensure_dlc_mla_kernels_registered()

        q_nope, q_pe = q
        num_tokens = q_nope.shape[0]
        if kv_cache is None or kv_cache.numel() == 0:
            return q_nope.new_empty((num_tokens, self.num_heads * self.v_head_dim))

        cache_3d = kv_cache.reshape(kv_cache.shape[0], kv_cache.shape[1], -1)
        block_size = cache_3d.shape[1]
        slots = derive_dlc_slots(
            attn_metadata.block_tables,
            attn_metadata.seq_lens,
            attn_metadata.query_start_loc,
            block_size,
            num_tokens,
        )
        torch.ops.dlc_mla.concat_and_cache_mla_(
            kv_c_normed, k_pe.squeeze(1), cache_3d, slots
        )

        # Absorb kv_b_proj key half into q_nope: [T, H, 192] @ [H, 192, 512] -> [T, H, 512].
        # Pad 192 -> 256 (512B aligned) before transpose so DLC hits fixed bmm
        # and chunk T > 128 to keep SMEM within budget.
        pad_k = layer.W_UK_T.shape[-2] - q_nope.shape[-1]

        def _absorb(q_chunk: torch.Tensor) -> torch.Tensor:
            if pad_k > 0:
                q_chunk = torch.nn.functional.pad(q_chunk, (0, pad_k))
            return torch.bmm(q_chunk.transpose(0, 1), layer.W_UK_T).transpose(0, 1)

        if q_nope.shape[0] > 128:
            ql_nope = torch.cat(
                [_absorb(qc) for qc in q_nope.split(128)], dim=0
            )
        else:
            ql_nope = _absorb(q_nope)
        q_full = dlc_mla_ops.pad_join_512_64_to_576(ql_nope, q_pe)

        query_start_loc = attn_metadata.query_start_loc.reshape(-1).to(torch.int32)
        num_reqs = int(query_start_loc.shape[0]) - 1
        block_tables = attn_metadata.block_tables.reshape(num_reqs, -1).to(torch.int32)
        if topk_indices is None:
            # Dense fallback when no indexer topk is attached (static bound).
            max_len = int(block_tables.shape[1]) * int(block_size)
            topk_indices = (
                torch.arange(max_len, device=q_full.device, dtype=torch.int32)
                .unsqueeze(0)
                .expand(num_tokens, -1)
                .contiguous()
            )
        req_ids = _req_id_per_token(query_start_loc, num_tokens)
        global_topk = torch.ops.dlc_mla.convert_req_index_to_global_index(
            req_ids,
            block_tables,
            topk_indices.to(torch.int32),
            int(block_size),
        )
        kv_flat = cache_3d.reshape(-1, cache_3d.shape[-1])
        padded_mla = kv_flat.dtype == torch.bfloat16 and kv_flat.shape[-1] == 768

        def _attend(query: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
            query, cache, indices = torch.ops.tpu._optimization_barrier(
                [query, kv_flat, indices]
            )
            return torch.ops.dlc.sparse_attention(
                query,
                cache,
                indices,
                float(self.scale),
                int(self.kv_lora_rank),
                False,
                padded_mla,
            )

        if q_full.shape[0] <= 256:
            attn_latent = _attend(q_full, global_topk)
        else:
            attn_latent = torch.cat(
                [
                    _attend(qc, ic)
                    for qc, ic in zip(q_full.split(256), global_topk.split(256))
                ]
            )

        attn_out = torch.bmm(attn_latent.transpose(0, 1), layer.W_UV).transpose(0, 1)
        return attn_out.reshape(num_tokens, self.num_heads * self.v_head_dim)
