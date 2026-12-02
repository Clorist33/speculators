"""Extract file-backed hidden states without a full-request GPU gather."""

from __future__ import annotations

import fcntl
import os
from collections.abc import Callable
from functools import partial

import torch
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    example_hidden_states_connector as _eh_mod,
)


def _copy_hidden_states_in_chunks(
    kv_cache: torch.Tensor,
    block_ids: torch.Tensor,
    num_tokens: int,
    host_buffer: torch.Tensor,
    synchronize_copy: Callable[[], None],
) -> None:
    """Gather half the request at a time, halving again on device OOM."""
    block_size = kv_cache.shape[1]
    num_blocks = block_ids.numel()
    if num_tokens > num_blocks * block_size:
        raise ValueError("More tokens than hidden-state cache slots")
    if num_tokens == 0:
        return

    blocks_per_chunk = max(1, (num_blocks + 1) // 2)
    block_offsets = torch.arange(block_size, dtype=torch.long)
    start_block = 0
    while start_block < num_blocks:
        end_block = min(start_block + blocks_per_chunk, num_blocks)
        start_token = start_block * block_size
        valid_tokens = min(num_tokens - start_token, (end_block - start_block) * block_size)
        if valid_tokens <= 0:
            break

        slot_mapping_gpu = None
        hidden_states_gpu = None
        try:
            slot_mapping = (
                block_ids[start_block:end_block, None] * block_size
                + block_offsets[None, :]
            ).flatten()
            slot_mapping_gpu = slot_mapping.to(kv_cache.device, non_blocking=True)
            hidden_states_gpu = _eh_mod.extract_from_kv_cache(
                kv_cache, slot_mapping_gpu, valid_tokens
            )
            host_buffer[start_token : start_token + valid_tokens].copy_(
                hidden_states_gpu, non_blocking=True
            )
            synchronize_copy()
        except torch.OutOfMemoryError:
            if blocks_per_chunk == 1:
                raise
            next_chunk = max(1, (blocks_per_chunk + 1) // 2)
            _eh_mod.logger.warning(
                "Hidden-state extraction OOM with %d blocks; retrying with %d",
                blocks_per_chunk,
                next_chunk,
            )
            blocks_per_chunk = next_chunk
            continue
        finally:
            del hidden_states_gpu, slot_mapping_gpu

        start_block = end_block


class ChunkedHiddenStatesConnector(_eh_mod.ExampleHiddenStatesConnector):
    """Write the normal safetensors payload using bounded GPU gathers."""

    def _submit_async_write(self, pending: _eh_mod.PendingSave) -> None:
        if not self._is_tp_rank_zero:
            return
        assert self._kv_cache is not None

        num_tokens = pending.token_ids.shape[0]
        pinned_hs = torch.empty(
            (num_tokens, *self._kv_cache.shape[2:]),
            dtype=self._kv_cache.dtype,
            device="cpu",
            pin_memory=True,
        )
        block_ids = torch.tensor(pending.block_ids, dtype=torch.long)
        copy_stream = self._get_copy_stream()
        ready_event = torch.cuda.Event()
        ready_event.record()
        copy_stream.wait_event(ready_event)

        with torch.cuda.stream(copy_stream):
            _copy_hidden_states_in_chunks(
                self._kv_cache,
                block_ids,
                num_tokens,
                pinned_hs,
                copy_stream.synchronize,
            )

        copy_done = torch.cuda.Event()
        copy_done.record(copy_stream)
        assert not pending.token_ids.is_cuda
        tensors = {
            "hidden_states": pinned_hs,
            "token_ids": pending.token_ids.clone(),
        }

        prior = self._req_futures.get(pending.req_id)
        assert prior is None, "Found another KV transfer request with same req_id!"
        os.makedirs(os.path.dirname(pending.filename), exist_ok=True)
        lock_fd = self._lock_fds.pop(pending.req_id, None)
        if lock_fd is None and self.use_lock:
            lock_path = pending.filename + ".lock"
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)

        future = self._executor.submit(
            self._write_tensors, tensors, copy_done, pending.filename, lock_fd
        )
        self._req_copy_events[pending.req_id] = copy_done
        self._req_futures[pending.req_id] = future
        future.add_done_callback(partial(self._on_write_done, pending.req_id))
