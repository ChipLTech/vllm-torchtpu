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
"""DLC MoERunner patch for GLM-5.3 fullgraph TorchTPU compilation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_vfio import is_dlc_backend

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# Keep the Library object alive; dropping it unregisters the Meta kernel.
_OPT_BARRIER_META_LIB = None


def _patch_optimization_barrier_meta() -> bool:
    """Register a SymInt-safe Meta kernel for ``torch.ops.tpu._optimization_barrier``.

    TorchTPU's C++ Meta kernel builds the outputs with
    ``at::empty_strided(t.sizes(), t.strides(), ...)``. ``t.sizes()`` converts
    SymInts to concrete ints, so Dynamo records an ``Eq(s, <hint>)`` guard and
    specializes the dynamic token dimension. vLLM's AOT compile (inputs marked
    with ``torch._dynamo.mark_dynamic``) then fails with
    ``ConstraintViolationError: ... specialized it to be a constant (N)``.
    """
    global _OPT_BARRIER_META_LIB
    if _OPT_BARRIER_META_LIB is not None:
        return True

    import torch

    if not hasattr(torch.ops, "tpu") or not hasattr(
        torch.ops.tpu, "_optimization_barrier"
    ):
        return False

    def _optimization_barrier_meta(inputs):
        return [
            torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)
            for t in inputs
        ]

    lib = torch.library.Library("tpu", "IMPL", "Meta")
    lib.impl("_optimization_barrier", _optimization_barrier_meta)
    _OPT_BARRIER_META_LIB = lib
    logger.info(
        "Applied DLC patch: SymInt-safe Meta kernel for tpu::_optimization_barrier."
    )
    return True


def maybe_patch_glm53_dlc(model_config: ModelConfig | None = None) -> bool | None:
    """Bypass vLLM's opaque ``moe_forward`` wrapper on DLC for ``fullgraph=True``."""
    if not is_dlc_backend():
        return False
    if model_config is not None:
        archs = getattr(model_config, "architectures", None) or []
        if "GlmMoeDsaForCausalLM" not in archs:
            return False

    if not _patch_optimization_barrier_meta():
        # torch_tpu is not imported yet; retry at the next lifecycle stage.
        return False

    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    if getattr(MoERunner, "_dlc_direct_forward_patched", False):
        return False

    def _select_forward_dlc(self):
        def _direct(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            layer_name,
            hidden_dim_unpadded,
        ):
            del layer_name, hidden_dim_unpadded
            return self._forward_impl(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
            )

        return _direct

    MoERunner._select_forward = _select_forward_dlc
    MoERunner._dlc_direct_forward_patched = True
    logger.info(
        "Applied DLC patch: bypass opaque moe_forward wrapper on MoERunner."
    )

    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    if not getattr(RotaryEmbedding, "_dlc_deepseek_rope_patched", False):
        orig_rotary_forward = RotaryEmbedding.forward

        def _rotary_forward_dlc(self, positions, query, key=None):
            if (
                key is not None
                and not getattr(self, "is_neox_style", True)
                and int(getattr(self, "rotary_dim", 0)) == 64
                and query.device.type == "tpu"
                and query.dtype == key.dtype
            ):
                import torch
                import torch.nn.functional as F

                table = self._dlc_rope_table_256
                q_orig, k_orig = query.shape, key.shape
                head_dim = q_orig[-1]
                pos_1d = positions.flatten().to(torch.int32)
                q3 = query.reshape(pos_1d.shape[0], -1, head_dim).to(torch.bfloat16)
                k3 = key.reshape(pos_1d.shape[0], -1, head_dim).to(torch.bfloat16)
                pad = 256 - head_dim
                if pad > 0:
                    q3 = F.pad(q3, (0, pad))
                    k3 = F.pad(k3, (0, pad))
                qr, kr = torch.ops.dlc_mla.deepseek_rope(pos_1d, q3, k3, table)
                if pad > 0:
                    qr = qr[..., :head_dim]
                    kr = kr[..., :head_dim]
                return qr.to(query.dtype).reshape(q_orig), kr.to(key.dtype).reshape(
                    k_orig
                )
            return orig_rotary_forward(self, positions, query, key)

        RotaryEmbedding.forward = _rotary_forward_dlc
        RotaryEmbedding._dlc_deepseek_rope_patched = True
        logger.info(
            "Applied DLC patch: use custom_vllm_deepseek_nope_rope for 64-dim interleaved RoPE."
        )
    return None
