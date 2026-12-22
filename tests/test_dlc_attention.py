from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from vllm_torchtpu.layers.adapter.custom_ops.dlc_kv_cache_op import _pad_slots
from vllm_torchtpu.layers.adapter.dlc_attention import (
    DlcAttentionBackend,
    DlcAttentionBackendImpl,
    derive_dlc_slots,
    update_dlc_cache,
)


def test_dlc_slot_words_preserve_signed_padding() -> None:
    slots = torch.arange(129, dtype=torch.int64)
    slots[7] = -1
    words = _pad_slots(slots)
    assert words.shape == (2, 256)
    torch.testing.assert_close(words[0, :128], slots[:128].int())
    assert words[0, 128:].tolist() == [-1 if i == 7 else 0 for i in range(128)]
    assert words[1, :128].tolist() == [128] + [-1] * 127
    assert words[1, 128:].tolist() == [0] + [-1] * 127


def test_dlc_cache_geometry() -> None:
    assert DlcAttentionBackend.get_kv_cache_shape(3, 256, 8, 128) == (
        3,
        8,
        256,
        256,
    )
    assert DlcAttentionBackend.get_kv_cache_page_size_bytes(256, 8, 128) == (
        256 * 8 * 128 * 2 * 2
    )
    assert DlcAttentionBackend.get_kv_cache_page_size_bytes(
        256, 8, 128, torch.float16
    ) == 256 * 8 * 128 * 2 * 2
    assert not DlcAttentionBackend.supports_subpage_packing()


def test_dlc_slots_prefill_decode_mixed_and_padded_tail() -> None:
    block_tables = torch.tensor([4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=torch.int32)
    seq_lens = torch.tensor([5, 2, 0], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 3, 4, 4], dtype=torch.int32)
    slots = derive_dlc_slots(
        block_tables,
        seq_lens,
        query_start_loc,
        block_size=2,
        num_tokens=6,
    )
    # Request 0 writes positions 2, 3, 4. Request 1 is a one-token decode
    # writing position 1. The last two tokens are padded and must be inert.
    assert slots.tolist() == [10, 11, 12, 15, -1, -1]


def test_dlc_slots_crosses_multiple_pages() -> None:
    block_tables = torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int32)
    seq_lens = torch.tensor([7, 6], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 4, 6], dtype=torch.int32)
    slots = derive_dlc_slots(
        block_tables,
        seq_lens,
        query_start_loc,
        block_size=2,
        num_tokens=6,
    )
    assert slots.tolist() == [23, 24, 25, 24, 44, 45]


def _reference_attention(query, cache, seq_lens, starts, table, scale):
    result = torch.zeros_like(query)
    num_reqs = starts.numel() - 1
    block_size = cache.shape[2]
    capacity = table.shape[1] * block_size
    for request_id in range(num_reqs):
        start = int(starts[request_id])
        end = int(starts[request_id + 1])
        seq_len = int(seq_lens[request_id])
        pages = table[request_id].long()
        gathered = cache.index_select(0, pages)
        gathered = gathered.permute(1, 0, 2, 3).reshape(
            cache.shape[1], capacity, cache.shape[3]
        )
        k = gathered[..., : query.shape[-1]].unsqueeze(0)
        v = gathered[..., query.shape[-1] :].unsqueeze(0)
        q = query.transpose(0, 1).unsqueeze(0).float()
        token_ids = torch.arange(query.shape[0])
        positions = torch.arange(capacity)
        query_position = seq_len - (end - start) + token_ids - start
        mask = positions[None, :] < seq_len
        mask = mask & (positions[None, :] <= query_position[:, None])
        belongs = (token_ids >= start) & (token_ids < end)
        safe_mask = mask | (~belongs[:, None])
        with sdpa_kernel(SDPBackend.MATH):
            attended = F.scaled_dot_product_attention(
                q,
                k.float(),
                v.float(),
                attn_mask=safe_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=scale,
                enable_gqa=True,
            ).squeeze(0).transpose(0, 1)
        result = torch.where(belongs[:, None, None], attended, result)
    return result


def test_dlc_forward_matches_gqa_reference_and_updates_cache() -> None:
    generator = torch.Generator(device="cpu").manual_seed(7)
    num_tokens, num_heads, num_kv_heads, head_size = 5, 4, 2, 3
    block_size = 2
    query = torch.randn(num_tokens, num_heads, head_size, generator=generator)
    key = torch.randn(num_tokens, num_kv_heads, head_size, generator=generator)
    value = torch.randn(num_tokens, num_kv_heads, head_size, generator=generator)
    cache = torch.zeros(6, num_kv_heads, block_size, 2 * head_size)
    metadata = SimpleNamespace(
        block_tables=torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32),
        seq_lens=torch.tensor([4, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
    )
    scale = head_size**-0.5
    impl = DlcAttentionBackendImpl(
        num_heads,
        head_size,
        scale,
        num_kv_heads,
        None,
        None,
        "float32",
    )
    actual = impl.forward(None, query, key, value, cache, metadata)

    slots = derive_dlc_slots(
        metadata.block_tables,
        metadata.seq_lens,
        metadata.query_start_loc,
        block_size,
        num_tokens,
    )
    expected_cache = torch.zeros_like(cache)
    flat = expected_cache.permute(0, 2, 1, 3).reshape(-1, num_kv_heads, 2 * head_size)
    updates = torch.cat((key, value), dim=-1)
    valid_slots = slots >= 0
    flat.index_copy_(0, slots[valid_slots].long(), updates[valid_slots])
    expected_cache = flat.reshape_as(
        expected_cache.permute(0, 2, 1, 3)
    ).permute(0, 2, 1, 3)
    expected = _reference_attention(
        query,
        expected_cache,
        metadata.seq_lens,
        metadata.query_start_loc,
        metadata.block_tables.reshape(2, 3),
        scale,
    )
    torch.testing.assert_close(cache, expected_cache)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_dlc_forward_single_request_uses_vectorized_path() -> None:
    generator = torch.Generator(device="cpu").manual_seed(19)
    num_tokens, num_heads, num_kv_heads, head_size = 5, 4, 2, 3
    block_size = 256
    query = torch.randn(num_tokens, num_heads, head_size, generator=generator)
    key = torch.randn(num_tokens, num_kv_heads, head_size, generator=generator)
    value = torch.randn(num_tokens, num_kv_heads, head_size, generator=generator)
    cache = torch.zeros(1, num_kv_heads, block_size, 2 * head_size)
    metadata = SimpleNamespace(
        block_tables=torch.tensor([0], dtype=torch.int32),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
    )
    scale = head_size**-0.5
    impl = DlcAttentionBackendImpl(
        num_heads, head_size, scale, num_kv_heads, None, None, "float32"
    )
    actual = impl.forward(None, query, key, value, cache, metadata)
    expected_cache = torch.zeros_like(cache)
    flat = expected_cache.permute(0, 2, 1, 3).reshape(
        -1, num_kv_heads, 2 * head_size
    )
    flat[:num_tokens].copy_(torch.cat((key, value), dim=-1))
    expected_cache = flat.reshape_as(
        expected_cache.permute(0, 2, 1, 3)
    ).permute(0, 2, 1, 3)
    expected = _reference_attention(
        query,
        expected_cache,
        metadata.seq_lens,
        metadata.query_start_loc,
        metadata.block_tables.reshape(1, 1),
        scale,
    )
    torch.testing.assert_close(cache, expected_cache)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_dlc_forward_handles_dummy_profile_run() -> None:
    impl = DlcAttentionBackendImpl(2, 4, 0.5, 1, None, None, "bfloat16")
    query = torch.randn(3, 2, 4)
    output = torch.full_like(query, 3)
    returned = impl.forward(
        None, query, query[:, :1], query[:, :1], torch.empty(0), None, output
    )
    assert returned is output
    torch.testing.assert_close(output, torch.zeros_like(output))


def test_dlc_cache_update_preserves_prefix_across_token_chunks() -> None:
    generator = torch.Generator(device="cpu").manual_seed(18)
    cache = torch.randn(4, 2, 64, 16, generator=generator).bfloat16()
    key = torch.randn(48, 2, 8, generator=generator).bfloat16()
    value = torch.randn(48, 2, 8, generator=generator).bfloat16()
    # Cross a physical block boundary and exercise padding in both chunks.
    slots = torch.arange(48, dtype=torch.int32) + 40
    slots[::7] = -1
    expected = cache.clone()
    for token, slot in enumerate(slots.tolist()):
        if slot >= 0:
            expected[slot // 64, :, slot % 64, :8] = key[token]
            expected[slot // 64, :, slot % 64, 8:] = value[token]
    returned = update_dlc_cache(key, value, cache, slots)
    torch.testing.assert_close(cache, expected, rtol=0, atol=0)
    torch.testing.assert_close(returned, expected, rtol=0, atol=0)


def test_dlc_attention_mixed_requests_across_token_chunks() -> None:
    generator = torch.Generator(device="cpu").manual_seed(19)
    query = torch.randn(64, 4, 8, generator=generator)
    key = torch.randn(64, 2, 8, generator=generator)
    value = torch.randn(64, 2, 8, generator=generator)
    cache = torch.randn(12, 2, 32, 16, generator=generator)
    metadata = SimpleNamespace(
        block_tables=torch.tensor([1, 4, 2, 5, 3, 6, 0, 0], dtype=torch.int32),
        seq_lens=torch.tensor([35, 37, 18, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 32, 50, 50], dtype=torch.int32),
    )
    initial = cache.clone()
    expected_cache = initial.clone()
    table = metadata.block_tables.reshape(4, 2)
    for req in range(4):
        start = int(metadata.query_start_loc[req])
        end = int(metadata.query_start_loc[req + 1])
        prefix = int(metadata.seq_lens[req]) - (end - start)
        for token in range(start, end):
            pos = prefix + token - start
            block = int(table[req, pos // 32])
            expected_cache[block, :, pos % 32, :8] = key[token]
            expected_cache[block, :, pos % 32, 8:] = value[token]
    scale = 8**-0.5
    impl = DlcAttentionBackendImpl(4, 8, scale, 2, None, None, "float32")
    actual = impl.forward(None, query, key, value, cache, metadata)
    expected = _reference_attention(
        query, expected_cache, metadata.seq_lens, metadata.query_start_loc,
        table, scale,
    )
    torch.testing.assert_close(cache, expected_cache, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
