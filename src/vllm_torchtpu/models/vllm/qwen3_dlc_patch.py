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
"""Fused QK-Norm + RoPE compact kernel patch for Qwen3Attention on DLC."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from vllm_torchtpu.layers.adapter.custom_ops.dlc_kv_cache_op import (
    pack_bf16_cache,
    qk_norm_rope_packed,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_vfio import is_dlc_backend

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)


def _build_packed_cos_sin_cache(rotary_emb: torch.nn.Module) -> torch.Tensor:
    """Build [max_pos, 128] int32 packed BF16 cos/sin table for DLC QK-RoPE."""
    raw = getattr(rotary_emb, "cos_sin_cache", None)
    if (
        isinstance(raw, torch.Tensor)
        and not raw.is_meta
        and raw.ndim == 2
        and raw.shape[0] > 0
        and raw.shape[1] >= 128
    ):
        coeff = raw.detach().to(device="cpu", dtype=torch.bfloat16)[:, :128]
    else:
        inv_freq = rotary_emb.inv_freq.detach().cpu().float()
        max_pos = int(rotary_emb.max_position_embeddings)
        with torch.device("cpu"):
            phase = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv_freq[None]
            coeff = torch.cat((phase.cos(), phase.sin()), dim=-1).bfloat16()
    with torch.device("cpu"):
        return pack_bf16_cache(F.pad(coeff, (0, 128))).contiguous()


def maybe_patch_qwen3_dlc(model_config: ModelConfig | None = None) -> bool | None:
    """Install compact-ABI fused QK-Norm + RoPE on ``Qwen3Attention`` for DLC."""
    if not is_dlc_backend():
        return False
    if model_config is not None:
        archs = getattr(model_config, "architectures", None) or []
        if "Qwen3ForCausalLM" not in archs:
            return False

    from vllm.model_executor.models.qwen3 import Qwen3Attention

    if getattr(Qwen3Attention, "_dlc_qk_norm_rope_patched", False):
        return False

    original_init = Qwen3Attention.__init__
    original_forward = Qwen3Attention.forward

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._dlc_qk_norm_rope_supported = (
            self.num_heads == 16
            and self.num_kv_heads == 2
            and self.head_dim == 128
            and getattr(self.rotary_emb, "rotary_dim", None) == 128
            and bool(getattr(self.rotary_emb, "is_neox_style", False))
            and not getattr(self, "dual_chunk_attention_config", None)
        )
        if not self._dlc_qk_norm_rope_supported:
            return
        if not hasattr(self.rotary_emb, "dlc_cos_sin_cache"):
            packed = _build_packed_cos_sin_cache(self.rotary_emb)
            target_dev = self.q_norm.weight.device
            if target_dev.type != "meta":
                packed = packed.to(target_dev)
            self.rotary_emb.register_buffer(
                "dlc_cos_sin_cache", packed, persistent=False
            )

    def patched_forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if not getattr(self, "_dlc_qk_norm_rope_supported", False):
            return original_forward(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        pos = positions if positions.ndim == 1 else positions.flatten()
        q, k, v = qk_norm_rope_packed(
            pos,
            qkv,
            self.rotary_emb.dlc_cos_sin_cache,
            self.q_norm.weight,
            self.k_norm.weight,
            float(self.q_norm.variance_epsilon),
        )
        attn_i32 = self.attn(
            q.reshape(q.shape[0], -1),
            k.reshape(k.shape[0], -1),
            v.reshape(v.shape[0], -1),
        )
        # Unpack 128-wide low-half BF16 words in 256-word vectorized tiles so
        # T>=64 avoids DLC's 3D scalar unpack SMEM overflow.
        attn_output = (
            (attn_i32.reshape(-1, 256) << 16)
            .view(torch.float32)
            .to(hidden_states.dtype)
            .reshape(qkv.shape[0], -1)
        )
        output, _ = self.o_proj(attn_output)
        return output

    Qwen3Attention.__init__ = patched_init
    Qwen3Attention.forward = patched_forward
    Qwen3Attention._dlc_qk_norm_rope_patched = True
    logger.info(
        "Applied DLC patch: fused QK-Norm + RoPE compact kernel on Qwen3Attention."
    )
    return None
