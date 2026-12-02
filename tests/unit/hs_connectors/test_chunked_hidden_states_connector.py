"""Behavioral checks for adaptive file-backed hidden-state extraction."""

import torch

from hs_connectors import chunked_hidden_states_connector as chunked


def test_chunked_copy_preserves_order_and_retries_smaller_gathers(monkeypatch):
    cache = torch.arange(10 * 4 * 2).reshape(10, 4, 2)
    block_ids = torch.tensor([7, 2, 9, 1, 4, 0, 8, 6, 3, 5])
    num_tokens = 37
    host_buffer = torch.empty((num_tokens, 2), dtype=cache.dtype)
    original_extract = chunked._eh_mod.extract_from_kv_cache
    gather_sizes = []

    def limited_extract(kv_cache, slot_mapping, valid_tokens):
        gather_sizes.append(slot_mapping.numel())
        if slot_mapping.numel() > 8:
            raise torch.OutOfMemoryError("simulated gather limit")
        return original_extract(kv_cache, slot_mapping, valid_tokens)

    monkeypatch.setattr(chunked._eh_mod, "extract_from_kv_cache", limited_extract)
    chunked._copy_hidden_states_in_chunks(
        cache, block_ids, num_tokens, host_buffer, lambda: None
    )

    expected = cache[block_ids].reshape(-1, 2)[:num_tokens]
    torch.testing.assert_close(host_buffer, expected)
    assert gather_sizes[:3] == [20, 12, 8]
    assert max(gather_sizes[2:]) <= 8
