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
"""DLC W4A16 ``awq_marlin`` quantization adapter for vllm-torchtpu.

Skips unquantized modules (``modules_to_not_convert``) via
``VllmUnquantizedConfig`` and routes W4A16 MoE experts to
``torch.ops.dlc.fused_moe_w4a16``. Raw AWQ weights stay on CPU during shard
loading, then pack once on CPU in ``process_weights_after_loading``.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import (
    QuantizationMethods,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.auto_awq import (
    AutoAWQConfig,
    AutoAWQMoEMethod,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import replace_parameter
from vllm.scalar_type import scalar_types

from vllm_torchtpu.layers.adapter.quantization.configs import VllmQuantConfig
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
)
from vllm_torchtpu.layers.core.quant_methods import get_tpu_quant_method
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

AWQ_MARLIN = "awq_marlin"


def _native_panels_enabled() -> bool:
    return os.getenv("KERNEL_LAYOUT") in ("ON", "on", "1")


class VllmDlcAwqMarlinMoEMethod(AutoAWQMoEMethod):
    """Monolithic DLC W4A16 MoE method backed by ``torch.ops.dlc.fused_moe_w4a16``."""

    def __init__(self, quant_config: AutoAWQConfig, moe: FusedMoEConfig) -> None:
        # Skip upstream CUDA WNA16 backend selection.
        FusedMoEMethodBase.__init__(self, moe)
        self.quant_config = quant_config
        if self.quant_config.weight_bits != 4:
            raise ValueError(
                f"DLC awq_marlin MoE currently supports 4-bit weights only, "
                f"got {self.quant_config.weight_bits}."
            )
        self.quant_type = scalar_types.uint4
        self.use_marlin = True
        self._is_monolithic = True
        self._tpu_target_device: torch.device | None = None

    @property
    def is_monolithic(self) -> bool:
        return self._is_monolithic

    def get_fused_moe_quant_config(self, layer: RoutedExperts):
        return None

    def create_weights(self, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
        # Keep raw AWQ tensors on CPU during shard loading so per-expert slice
        # copies stay on host RAM and avoid per-expert TPU compilations.
        self._tpu_target_device = torch.device(
            f"tpu:{torch.accelerator.current_device_index()}"
        )
        with torch.device("cpu"):
            super().create_weights(layer, *args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from torch_tpu._internal.compile.dlc.kernels.fused_moe_w4a16 import (
            pack_moe_w4a16_weights,
        )

        dev = self._tpu_target_device
        if dev is None:
            dev = (
                layer.w13_qweight.device
                if layer.w13_qweight.device.type == "tpu"
                else torch.device(f"tpu:{torch.accelerator.current_device_index()}")
            )
        pack_scales_i32 = not _native_panels_enabled()
        w1, w2, w1_s, w2_s, w1_z, w2_z = pack_moe_w4a16_weights(
            layer.w13_qweight.detach().cpu(),
            layer.w2_qweight.detach().cpu(),
            layer.w13_scales.detach().cpu(),
            layer.w2_scales.detach().cpu(),
            layer.w13_qzeros.detach().cpu(),
            layer.w2_qzeros.detach().cpu(),
            group_size=int(self.quant_config.group_size),
            pack_scales_i32=pack_scales_i32,
        )
        replace_parameter(
            layer, "w13_qweight", torch.nn.Parameter(w1.to(dev), requires_grad=False)
        )
        replace_parameter(
            layer, "w2_qweight", torch.nn.Parameter(w2.to(dev), requires_grad=False)
        )
        replace_parameter(
            layer, "w13_scales", torch.nn.Parameter(w1_s.to(dev), requires_grad=False)
        )
        replace_parameter(
            layer, "w2_scales", torch.nn.Parameter(w2_s.to(dev), requires_grad=False)
        )
        replace_parameter(
            layer, "w13_qzeros", torch.nn.Parameter(w1_z.to(dev), requires_grad=False)
        )
        replace_parameter(
            layer, "w2_qzeros", torch.nn.Parameter(w2_z.to(dev), requires_grad=False)
        )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import torch_tpu._internal.compile.dlc.kernels.fused_moe_w4a16  # noqa: F401

        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        num_tokens = orig_shape[:-1].numel()
        x_2d = x.reshape(num_tokens, hidden_size)
        gating_output = router_logits.reshape(num_tokens, layer.global_num_experts).to(
            torch.bfloat16
        )

        e_bias = (
            layer.e_score_correction_bias.float()
            if getattr(layer, "e_score_correction_bias", None) is not None
            else None
        )
        use_grouped_topk = bool(getattr(layer, "use_grouped_topk", False))
        topk_group = int(getattr(layer, "topk_group", 1) or 1)
        num_expert_group = int(getattr(layer, "num_expert_group", 1) or 1)
        if use_grouped_topk and num_expert_group == 1:
            use_grouped_topk = False
            topk_group = 1

        (x_2d,) = torch.ops.tpu._optimization_barrier([x_2d])
        score_func_mode = 1 if getattr(layer, "scoring_func", "") == "sigmoid" else 0
        bias = (
            e_bias
            if e_bias is not None
            else torch.zeros(
                (layer.global_num_experts,), dtype=torch.float32, device=x_2d.device
            )
        )
        expert_map = getattr(layer, "expert_map", None)
        if expert_map is not None:
            expert_map = expert_map.to(dtype=torch.int32, device=x_2d.device)

        out = torch.ops.dlc.fused_moe_w4a16(
            x_2d,
            layer.w13_qweight,
            layer.w2_qweight,
            layer.w13_scales,
            layer.w2_scales,
            layer.w13_qzeros,
            layer.w2_qzeros,
            gating_output,
            bias,
            topk=int(layer.top_k),
            renormalize=bool(layer.renormalize),
            enable_bias=bool(e_bias is not None),
            score_func_mode=score_func_mode,
            use_group_topk=use_grouped_topk,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            routed_scaling_factor=float(
                getattr(layer, "routed_scaling_factor", 1.0) or 1.0
            ),
            apply_router_weight_on_input=bool(
                getattr(layer, "apply_router_weight_on_input", False)
            ),
            activation_mode=0,
            swiglu_limit=-1.0,
            group_size=int(self.quant_config.group_size),
            expert_map=expert_map,
            interleaved_io=False,
        )
        return out.reshape(orig_shape)


@register_quantization_config(get_tpu_quant_method(AWQ_MARLIN))
class VllmDlcAwqMarlinConfig(AutoAWQConfig, VllmQuantConfig):
    """DLC TPU quantization config for ``awq_marlin`` checkpoints."""

    def __init__(
        self,
        weight_bits: int,
        group_size: int,
        zero_point: bool,
        lm_head_quantized: bool,
        modules_to_not_convert: list[str] | None,
        full_config: dict[str, Any],
    ) -> None:
        super().__init__(
            weight_bits=weight_bits,
            group_size=group_size,
            zero_point=zero_point,
            lm_head_quantized=lm_head_quantized,
            modules_to_not_convert=modules_to_not_convert,
            full_config=full_config,
        )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return AWQ_MARLIN  # type: ignore[return-value]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        quant_method = hf_quant_cfg.get("quant_method", "").lower()
        if quant_method == AWQ_MARLIN and user_quant in (None, AWQ_MARLIN):
            return AWQ_MARLIN  # type: ignore[return-value]
        return None

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase) or (
            isinstance(layer, ParallelLMHead) and self.lm_head_quantized
        ):
            if is_layer_skipped(
                prefix,
                self.modules_to_not_convert,
                self.packed_modules_mapping,
                match_mode="substring",
            ):
                return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
            raise NotImplementedError(
                f"DLC awq_marlin dense linear is not implemented yet for {prefix}."
            )
        if isinstance(layer, RoutedExperts):
            if is_layer_skipped(
                prefix,
                self.modules_to_not_convert,
                self.packed_modules_mapping,
                match_mode="substring",
            ):
                return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
            return VllmDlcAwqMarlinMoEMethod(self, self.get_moe_config(layer))
        return None
