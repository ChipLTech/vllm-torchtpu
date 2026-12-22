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
"""Greedy steps sampled from the vocabulary-parallel argmax.

With ``TPU_GREEDY_TOP_TOKENS``, a step whose requests are all greedy, ask for
no logprobs and carry no grammar takes vLLM's
``LogitsProcessor.get_top_tokens``: each rank argmaxes its slice of the LM
head and only the (value, index) pairs are exchanged, so the full logits are
never gathered. Ties resolve to the lowest token id, the same as
``torch.argmax`` over the full logits: the local max keeps the first index of
its slice and the cross-rank argmax keeps the first rank, which owns the
lower ids.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import torch
from vllm.lora.layers import LogitsProcessorWithLoRA

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import token_id_logprobs

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )

logger = init_logger(__name__)


class _LogitsProbe(torch.nn.Module):
    """Sentinel logits_processor used to verify passthrough ``compute_logits``."""

    def __init__(self, expected_head: torch.nn.Module) -> None:
        super().__init__()
        self.expected_head = expected_head
        self.sentinel_in = object()
        self.sentinel_out = object()
        self.calls = 0
        self.matched = False

    def forward(
        self,
        lm_head: torch.nn.Module,
        hidden_states: object,
        embedding_bias: torch.Tensor | None = None,
    ) -> object:
        expected_bias = getattr(self.expected_head, "bias", None)
        self.calls += 1
        self.matched = (
            lm_head is self.expected_head
            and hidden_states is self.sentinel_in
            and embedding_bias is expected_bias
        )
        return self.sentinel_out


def _verify_passthrough_compute_logits(
    model: torch.nn.Module, owner: torch.nn.Module
) -> bool:
    """True when ``model.compute_logits`` is absent or passes straight through
    ``owner.logits_processor(owner.lm_head, hidden_states, lm_head.bias)``."""
    compute_logits = getattr(model, "compute_logits", None)
    if not callable(compute_logits):
        return True
    probe = _LogitsProbe(cast(torch.nn.Module, owner.lm_head))
    orig_processor = owner.logits_processor
    owner.logits_processor = probe
    try:
        out = compute_logits(probe.sentinel_in)
    except Exception:
        # Non-passthrough compute_logits inspect tensor attrs/ops on the
        # object() sentinels and raise; fail closed to NotImplementedError.
        out = None
    finally:
        owner.logits_processor = orig_processor
    return probe.calls == 1 and probe.matched and out is probe.sentinel_out


def find_passthrough_head_owner(
    model: torch.nn.Module,
) -> tuple[torch.nn.Module | None, str | None]:
    """``(owner, None)`` for the module holding ``lm_head`` and its
    ``logits_processor``, or ``(None, reason)`` when the model cannot be
    served by the vocabulary-parallel argmax.

    Qwen3.5's wrapper keeps both on ``language_model``. A model is refused
    when ``compute_logits`` performs pre- or post-processing beyond
    ``logits_processor(lm_head, hidden_states, lm_head.bias)``. Also called
    from ``runner/distributed_sampling.py``, so ``TPU_GREEDY_TOP_TOKENS`` and
    ``tpu_vocab_parallel_sampling`` admit the same models.
    """
    for module in model.modules():
        processor = getattr(module, "logits_processor", None)
        head = getattr(module, "lm_head", None)
        # vLLM's LoRA wrappers forward attribute lookups to the layer they
        # wrap, so checking the instance would find the base layer's
        # get_top_tokens and drop the wrapper's change to the logits. Checking
        # the class makes such a wrapper fail here; top_tokens handles the
        # LoRA one.
        has_top_tokens = isinstance(processor, LogitsProcessorWithLoRA) or hasattr(
            type(processor), "get_top_tokens"
        )
        if has_top_tokens and hasattr(head, "shard_indices"):
            break
    else:
        return None, (
            f"{type(model).__name__} has no module with an lm_head and a "
            "logits_processor.get_top_tokens"
        )
    assert processor is not None and head is not None
    if processor.scale <= 0.0:
        return None, f"non-positive logit scale {processor.scale}"
    if not _verify_passthrough_compute_logits(model, module):
        return None, (
            f"{type(model).__name__}.compute_logits performs custom pre- or "
            "post-processing beyond "
            "logits_processor(lm_head, hidden_states, lm_head.bias)"
        )
    return module, None


def resolve_head_owner(model: torch.nn.Module, dp_lockstep: bool) -> torch.nn.Module:
    """The module holding ``lm_head`` and its ``logits_processor``.

    Raises when ``find_passthrough_head_owner`` refuses the model, or under
    expert-parallel data parallelism with a tensor-parallel LM head.
    """
    owner, reason = find_passthrough_head_owner(model)
    if owner is None:
        raise NotImplementedError(
            f"TPU_GREEDY_TOP_TOKENS: {reason}; unset TPU_GREEDY_TOP_TOKENS "
            "for this model."
        )
    head = cast("VocabParallelEmbedding", owner.lm_head)
    if dp_lockstep and head.tp_size > 1:
        # An idle engine issues the full-logits collective in lockstep with
        # its busy peers, which would be waiting in the pair exchange.
        raise NotImplementedError(
            "TPU_GREEDY_TOP_TOKENS with expert-parallel data parallelism and a "
            "tensor-parallel LM head is not supported; unset "
            "TPU_GREEDY_TOP_TOKENS or use tensor parallelism alone."
        )
    from vllm_torchtpu.tpu_vfio import is_dlc_backend

    if is_dlc_backend():
        _prepare_dlc_head_buffers(owner)
    return owner


def _prepare_dlc_head_buffers(owner: torch.nn.Module) -> None:
    """Prepare 256-aligned LM head weight & host-uploaded vocab ID buffers for DLC.

    DLC's packed BF16 layout interleaves columns on non-256-multiple widths when
    casting BF16->FP32. Padding the local LM head shard once to a multiple of
    256 and pre-uploading int32 global token IDs + float32 valid mask makes
    local amax/amin exact while staying within the 262114-word SMEM budget.
    """
    import torch.nn.functional as F

    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    weight = getattr(head, "weight", None)
    if weight is None or weight.ndim != 2:
        return
    shard_len = int(weight.shape[0])
    padded_len = (shard_len + 255) // 256 * 256
    shard = head.shard_indices
    vocab_start = int(shard.org_vocab_start_index)
    vocab_size = int(processor.org_vocab_size)
    valid_cols = min(shard_len, max(0, vocab_size - vocab_start))
    if shard.num_org_vocab_padding > 0:
        valid_cols = min(valid_cols, shard_len - int(shard.num_org_vocab_padding))

    dev = weight.device
    if padded_len != shard_len:
        w_cpu = weight.detach().cpu()
        w_pad = F.pad(w_cpu, (0, 0, 0, padded_len - shard_len)).contiguous()
        head._dlc_padded_weight = w_pad.to(dev)
        bias = getattr(head, "bias", None)
        if bias is not None:
            b_pad = F.pad(bias.detach().cpu(), (0, padded_len - shard_len)).contiguous()
            head._dlc_padded_bias = b_pad.to(dev)
        else:
            head._dlc_padded_bias = None
    else:
        head._dlc_padded_weight = None
        head._dlc_padded_bias = None

    vocab_ids = torch.arange(
        vocab_start, vocab_start + padded_len, dtype=torch.int32
    ).to(dev)
    mask_bias = torch.where(
        torch.arange(padded_len, dtype=torch.int32) < valid_cols,
        torch.zeros(padded_len, dtype=torch.float32),
        torch.full((padded_len,), float("-inf"), dtype=torch.float32),
    ).to(dev)
    head._dlc_vocab_ids = vocab_ids
    head._dlc_mask_bias = mask_bias
    head._dlc_padded_len = padded_len
    head._dlc_valid_cols = valid_cols


def _dlc_top_tokens(
    processor: LogitsProcessor,
    head: VocabParallelEmbedding,
    hidden_states: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """DLC-safe vocab-parallel argmax using 256-aligned LM head + float32 amax."""
    import torch.distributed._functional_collectives as fc
    import torch.nn.functional as F
    from vllm.distributed import get_tp_group

    padded_weight = getattr(head, "_dlc_padded_weight", None)
    if padded_weight is not None:
        padded_bias = getattr(head, "_dlc_padded_bias", None)
        logits = F.linear(hidden_states, padded_weight, padded_bias)
    else:
        logits = processor._apply_head(head, hidden_states, bias)
    if processor.soft_cap is not None:
        logits = torch.tanh(logits / processor.soft_cap) * processor.soft_cap
    if processor.scale != 1.0:
        logits = logits * processor.scale

    vocab_size = int(processor.org_vocab_size)
    vocab_ids = getattr(head, "_dlc_vocab_ids", None)
    mask_bias = getattr(head, "_dlc_mask_bias", None)
    if vocab_ids is None or mask_bias is None:
        shard_len = logits.shape[-1]
        vocab_start = int(head.shard_indices.org_vocab_start_index)
        vocab_ids = torch.arange(
            vocab_start,
            vocab_start + shard_len,
            device=logits.device,
            dtype=torch.int32,
        )
        mask_bias = None

    score_chunks = []
    local_chunks = []
    num_rows = logits.shape[0]
    for r0 in range(num_rows):
        chunk_f32 = logits[r0 : r0 + 1].float()
        if mask_bias is not None:
            chunk_f32 = chunk_f32 + mask_bias[None, :]
        chunk_scores = chunk_f32.amax(dim=-1, keepdim=True)
        chunk_local = torch.where(
            chunk_f32 == chunk_scores,
            vocab_ids[None, :],
            vocab_size,
        ).amin(dim=-1)
        score_chunks.append(chunk_scores.squeeze(-1))
        local_chunks.append(chunk_local)
    scores = torch.cat(score_chunks, dim=0)
    local = torch.cat(local_chunks, dim=0)

    if head.tp_size == 1:
        return local.to(torch.int32).view(-1, 1)

    batch = scores.shape[0]
    pad = (128 - (batch % 128)) % 128
    scores_p = F.pad(scores.reshape(-1), (0, pad), value=float("-inf"))
    local_p = F.pad(local.reshape(-1), (0, pad), value=vocab_size)
    tp_group = get_tp_group().device_group
    best = fc.all_reduce(scores_p, "max", tp_group)
    winners = -torch.where(
        scores_p == best,
        local_p,
        torch.full_like(local_p, vocab_size),
    ).float()
    result = -fc.all_reduce(winners, "max", tp_group)[:batch]
    return result.to(torch.int32).view(-1, 1)


def top_tokens(owner: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """The greedy token of each row, ``[rows, 1]`` int64 (or int32 on DLC) like
    ``torch.argmax(logits, dim=-1, keepdim=True)``."""
    from vllm_torchtpu.tpu_vfio import is_dlc_backend

    processor = cast(
        "LogitsProcessor | LogitsProcessorWithLoRA", owner.logits_processor
    )
    head = cast("VocabParallelEmbedding", owner.lm_head)
    bias = getattr(head, "bias", None)
    if isinstance(processor, LogitsProcessorWithLoRA):
        # The LoRA wrapper has no get_top_tokens, so the call would reach the
        # base layer and drop the lm_head LoRA delta. Take the argmax of the
        # wrapper's logits, which include the delta.
        return torch.argmax(processor(head, hidden_states, bias), dim=-1, keepdim=True)
    if is_dlc_backend():
        return _dlc_top_tokens(processor, head, hidden_states, bias)
    tokens = processor.get_top_tokens(head, hidden_states, bias)
    return tokens.to(torch.int64).view(-1, 1)


def log_step_path(is_spec_step: bool, req_ids: Sequence[str | None]) -> None:
    """Logs, once per path, that a step's tokens came from the top tokens.

    Steps holding only the runner's synthetic warmup requests (ids
    ``__..__``) are skipped, so the line marks served traffic.
    """
    if all(req_id is None or req_id.startswith("__") for req_id in req_ids):
        return
    if is_spec_step:
        logger.info_once(
            "TPU_GREEDY_TOP_TOKENS: a speculative verify step took the top tokens"
        )
    else:
        logger.info_once(
            "TPU_GREEDY_TOP_TOKENS: a non-speculative step took the top tokens"
        )


def step_eligible(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
) -> bool:
    """Whether the step's tokens are fully determined by the top tokens:
    every request greedy, no logprobs and no grammar, which needs the full
    logits to mask."""
    if (
        not input_batch.all_greedy
        or input_batch.max_num_logprobs is not None
        or token_id_logprobs.has_active(input_batch.logprob_token_ids)
    ):
        return False
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            logger.warning_once(
                "TPU_GREEDY_TOP_TOKENS: steps with a structured-output request "
                "gather the full logits"
            )
            return False
    return True
