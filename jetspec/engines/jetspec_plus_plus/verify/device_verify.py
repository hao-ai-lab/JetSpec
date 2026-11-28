"""Fixed-width N=1 JetSpec verify inputs built from device proposal tokens."""

import numpy as np
import torch


def prepare_single_verify_tensors(proposals, cached_tokens, block_table, block_size):
    """Match target prefill tensors for one cached sequence without host token lists."""
    width = proposals.shape[0]
    positions = torch.arange(width, dtype=torch.int64, device=proposals.device) + cached_tokens
    slots = block_table[positions.div(block_size, rounding_mode="floor")].to(torch.int32)
    slots = slots * block_size + positions.remainder(block_size).to(torch.int32)
    cu_q = torch.arange(2, dtype=torch.int32, device=proposals.device) * width
    cu_k = torch.arange(2, dtype=torch.int32, device=proposals.device) * (cached_tokens + width)
    return proposals, positions, cu_q, cu_k, width, cached_tokens + width, slots


class VerifyCandidateSlab:
    """Four immutable uploads, retired by host selection and ordered after consumers."""

    def __init__(self, words, *, device, first_id, storage=None, retire=None):
        from threading import Condition
        self.device = torch.device(device)
        self.condition = Condition()
        self.next_id = first_id
        self.retired = first_id - 1
        self.consumers = {}
        self.uploads = [None] * 4
        self.aborted = False
        self.peer_written = storage is not None
        self._retire = retire
        if storage is not None:
            if (storage.shape != (4 * words + 8,) or storage.dtype != torch.int64
                    or storage.device != self.device or not storage.is_contiguous()):
                raise ValueError('peer candidate slab requires contiguous int64 payload, versions and errors')
            self.wires = storage[:4 * words].view(4, words)
            self.versions = storage[4 * words:]
            self.errors = self.versions[4:]
        else:
            self.wires = torch.empty((4, words), dtype=torch.int64, device=self.device)
            self.versions = torch.zeros(4, dtype=torch.int64, device=self.device)
            self.errors = None
        self.abort_word = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.host = torch.empty((4, words), dtype=torch.int64, device='cpu',
                                pin_memory=self.device.type == 'cuda')
        self.host_versions = torch.empty(4, dtype=torch.int64, device='cpu',
                                         pin_memory=self.device.type == 'cuda')
        self.host_abort = torch.ones(1, dtype=torch.int64, device='cpu',
                                    pin_memory=self.device.type == 'cuda')
        self.stream = None
        if self.device.type == 'cuda':
            self.stream = torch.cuda.Stream(device=self.device)
            # Only initialization depends on the verify stream. Waiting on it
            # at upload time would deadlock behind the spinning selector.
            self.stream.wait_stream(torch.cuda.current_stream(self.device))

    @torch.inference_mode()
    def upload(self, wire):
        """Copy payload first and version last, without borrowing receiver storage."""
        from contextlib import nullcontext
        candidate_id = self.next_id
        if self.peer_written:
            # Host delivery still sequences the IDs and supplies the host selector.
            # Only the draft stream may write the symmetric payload and version.
            if self.aborted:
                with self.condition:
                    while self.aborted:
                        self.condition.wait()
            self.next_id += 1
            return candidate_id
        slot = candidate_id % 4
        with self.condition:
            while candidate_id - 4 > self.retired or self.aborted:
                self.condition.wait()
        uploaded = self.uploads[slot]
        if uploaded is not None:
            uploaded.synchronize()  # the pinned source may now be overwritten
        consumer = self.consumers.pop(candidate_id - 4, None)
        context = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        with context:
            if consumer is not None:
                if self.stream is None:
                    consumer.synchronize()
                else:
                    self.stream.wait_event(consumer)
            self.host[slot].copy_(wire)
            self.host_versions[slot] = candidate_id + 1
            self.wires[slot].copy_(self.host[slot], non_blocking=self.stream is not None)
            self.versions[slot:slot + 1].copy_(self.host_versions[slot:slot + 1],
                                              non_blocking=self.stream is not None)
            if self.stream is not None:
                event = torch.cuda.Event(enable_timing=False)
                event.record(self.stream)
                self.uploads[slot] = event
        self.next_id += 1
        return candidate_id

    def release_through(self, candidate_id):
        with self.condition:
            if candidate_id <= self.retired:
                return
            if self._retire is not None:
                for old_id in sorted(key for key in self.consumers if key <= candidate_id):
                    self.consumers.pop(old_id).synchronize()
                self._retire(candidate_id)
            self.retired = candidate_id
            self.condition.notify_all()

    @torch.inference_mode()
    def abort(self):
        """Stop the selector while keeping the ordered host reader alive."""
        with self.condition:
            self.aborted = True
        if self.stream is None:
            self.abort_word.copy_(self.host_abort)
        else:
            with torch.cuda.stream(self.stream):
                self.abort_word.copy_(self.host_abort, non_blocking=True)

    @torch.inference_mode()
    def resume(self):
        """After cancellation joins the selector, rearm the same wire and ID stream."""
        if not self.aborted:
            return
        if self.stream is None:
            self.abort_word.zero_()
        else:
            # Order the reset behind the abort copy even if the selector had
            # already returned before it could observe that copy.
            with torch.cuda.stream(self.stream):
                self.abort_word.zero_()
            self.stream.synchronize()
        self.release_through(self.next_id - 1)
        with self.condition:
            self.aborted = False
            self.condition.notify_all()


def stage_single_verify_inputs(buffers, proposals, cached_tokens, block_table, block_size, *,
                               input_staged=False, fused=False):
    """Build one verify row in the replay buffers and return the staging path."""
    if fused and (proposals.is_cuda or (buffers["input_ids"].is_cuda and proposals.is_pinned())):
        from jetspec.engines.jetspec_plus_plus.kernels.verify.stage_inputs import stage_inputs
        if not proposals.is_cuda:
            # A TP follower receives the next proposal after rank 0 has consumed
            # the gathered logits from this replay, so its pinned row is safe to reuse.
            device_row = buffers["input_ids"][:proposals.shape[0]]
            device_row.copy_(proposals, non_blocking=True)
            proposals, input_staged = device_row, True
        stage_inputs(buffers, proposals, cached_tokens, block_table, block_size,
                     input_staged=input_staged)
        return "fused"
    width = proposals.shape[0]
    if not input_staged:
        buffers["input_ids"][:width].copy_(proposals)
    positions = buffers["positions"][:width]
    offsets = buffers.get("position_offsets")
    if offsets is None:
        offsets = torch.arange(width, dtype=torch.int64, device=proposals.device)
    positions.copy_(offsets[:width]).add_(cached_tokens)
    pages = positions.div(block_size, rounding_mode="floor")
    slots = block_table[pages].to(torch.int32)
    slots.mul_(block_size).add_(positions.remainder(block_size).to(torch.int32))
    buffers["slot_mapping"][:width].copy_(slots)
    # fill_ launches a kernel; a Python-scalar __setitem__ is a blocking pageable H2D copy.
    buffers["cu_seqlens_q"][:1].fill_(0)
    buffers["cu_seqlens_q"][1:2].fill_(width)
    buffers["context_lens"][:1].fill_(cached_tokens + width)
    return "torch"


def stage_single_verify_inputs_host(buffers, proposal_host, cached_tokens,
                                    block_table, block_size, storage, *, query_width=None,
                                    input_staged=False):
    """Stage host-known N=1 graph inputs through one reusable pinned allocation."""
    width = proposal_host.shape[0] if proposal_host is not None else query_width
    positions = storage[:width].numpy()
    words = storage[width:].view(torch.int32).numpy()
    slots = words[:width]
    for index in range(width):
        position = cached_tokens + index
        positions[index] = position
        slots[index] = block_table[position // block_size] * block_size + position % block_size
    words[width:width + 2] = (0, width)
    words[width + 2] = cached_tokens + width
    async_copy = buffers["input_ids"].is_cuda
    if proposal_host is not None and not input_staged:
        buffers["input_ids"][:width].copy_(proposal_host, non_blocking=async_copy)
    buffers["positions"][:width].copy_(storage[:width], non_blocking=async_copy)
    buffers["slot_mapping"][:width].copy_(storage[width:].view(torch.int32)[:width],
                                           non_blocking=async_copy)
    buffers["cu_seqlens_q"][:2].copy_(storage[width:].view(torch.int32)[width:width + 2],
                                      non_blocking=async_copy)
    buffers["context_lens"][:1].copy_(storage[width:].view(torch.int32)[width + 2:width + 3],
                                      non_blocking=async_copy)



def verify_stage_blob_views(base, max_width):
    """Typed views of one aligned block used by N=1 graph inputs and the wrapper."""
    p = max_width * 8
    q = p + max_width * 4
    return dict(
        positions=base[:p].view(torch.int64),
        slot_mapping=base[p:q].view(torch.int32),
        cu_seqlens_q=base[q:q + 8].view(torch.int32),
        context_lens=base[q + 8:q + 12].view(torch.int32),
        last_page_len=base[q + 12:q + 16].view(torch.int32),
        kv_lens=base[q + 16:q + 20].view(torch.int32),
    )


def stage_single_verify_inputs_blob(buffers, proposal_host, cached_tokens,
                                    block_table, block_size, host_blob, *,
                                    query_width=None, input_staged=False):
    """Vectorize host preparation, then upload all N=1 metadata in one copy."""
    width = proposal_host.shape[0] if proposal_host is not None else query_width
    host = host_blob["views"]
    positions = host["positions"].numpy()
    positions[:width] = cached_tokens + np.arange(width, dtype=np.int64)
    page_ids = np.asarray(block_table, dtype=np.int64)
    slots = host["slot_mapping"].numpy()
    slots[:width] = (page_ids[positions[:width] // block_size] * block_size
                     + positions[:width] % block_size)
    host["cu_seqlens_q"].numpy()[:] = (0, width)
    host["context_lens"].numpy()[0] = cached_tokens + width
    host["last_page_len"].numpy()[0] = (cached_tokens + width - 1) % block_size + 1
    if host["kv_lens"].numel():
        host["kv_lens"].numpy()[0] = cached_tokens + width
    if proposal_host is not None and not input_staged:
        buffers["input_ids"][:width].copy_(proposal_host,
                                           non_blocking=buffers["input_ids"].is_cuda)
    host_blob["device"].copy_(host_blob["base"],
                              non_blocking=host_blob["device"].is_cuda)


def stage_single_verify_inputs_blob_fast(buffers, proposal_host, cached_tokens,
                                         block_table, block_size, host_blob, *,
                                         query_width=None, input_staged=False,
                                         check=False):
    """Fill the cached blob views from only the pages touched by this query."""
    width = proposal_host.shape[0] if proposal_host is not None else query_width
    host = host_blob["np"]
    positions = host["positions"]
    positions[:width] = cached_tokens + host_blob["offsets"][:width]
    page_numbers = positions[:width] // block_size
    first_page = int(page_numbers[0])
    page_ids = np.asarray(block_table[first_page:int(page_numbers[-1]) + 1],
                          dtype=np.int64)
    host["slot_mapping"][:width] = (page_ids[page_numbers - first_page] * block_size
                                     + positions[:width] % block_size)
    if host_blob.get("last_width") != width:
        host["cu_seqlens_q"][:] = (0, width)
        host_blob["last_width"] = width
    kv_len = cached_tokens + width
    host["context_lens"][0] = kv_len
    host["last_page_len"][0] = (kv_len - 1) % block_size + 1
    if host["kv_lens"].size:
        host["kv_lens"][0] = kv_len
    mismatches = 0
    if check:
        scratch = host_blob["check"]
        scratch["base"].copy_(host_blob["base"])
        stage_single_verify_inputs_blob(
            buffers, None, cached_tokens, block_table, block_size, scratch,
            query_width=width, input_staged=True)
        mismatches = int(not torch.equal(host_blob["base"], scratch["base"]))
    if proposal_host is not None and not input_staged:
        buffers["input_ids"][:width].copy_(proposal_host,
                                           non_blocking=buffers["input_ids"].is_cuda)
    host_blob["device"].copy_(host_blob["base"],
                              non_blocking=host_blob["device"].is_cuda)
    return mismatches


def stage_single_verify_pages(sequence, replay_table, pages):
    """Retain N=1 page IDs on device; upload only newly allocated or changed pages."""
    if pages <= 0 or pages > replay_table.numel() or len(sequence.block_table) < pages:
        raise ValueError("device mixed verify lacks a target KV page")
    storage = getattr(sequence, "_jetspec_verify_page_storage", None)
    if storage is None:
        storage = torch.empty_like(replay_table)
        sequence._jetspec_verify_page_storage = storage
        sequence._jetspec_verify_page_host = torch.empty(
            replay_table.numel(), dtype=torch.int32, device="cpu",
            pin_memory=replay_table.is_cuda)
        sequence._jetspec_verify_page_ids = ()
    previous = sequence._jetspec_verify_page_ids
    current = tuple(sequence.block_table[:pages])
    changed = next((i for i, (old, new) in enumerate(zip(previous, current))
                    if old != new), min(len(previous), pages))
    if changed < pages:
        host = sequence._jetspec_verify_page_host
        for index in range(changed, pages):
            host[index] = current[index]
        storage[changed:pages].copy_(host[changed:pages],
                                     non_blocking=replay_table.is_cuda)
    sequence._jetspec_verify_page_ids = current
    replay_table[:pages].copy_(storage[:pages])


def stage_committed_ids(sequence, proposals, capacity):
    """Keep the verify rank's committed prefix on device across N=1 rounds."""
    start = sequence.num_cached_tokens
    width = proposals.shape[0]
    # The last accepted proposal is tap-bearing; its recovery occupies one
    # further slot even when every proposal is accepted.
    if start + width + 1 > capacity:
        raise ValueError("committed ID capacity is too small for the recovery")
    storage = getattr(sequence, "_jetspec_token_storage", None)
    if storage is None:
        storage = torch.empty(capacity, dtype=torch.int64, device=proposals.device)
        prefix = torch.tensor(sequence.token_ids[:start], dtype=torch.int64,
                              pin_memory=proposals.is_cuda)
        storage[:start].copy_(prefix, non_blocking=proposals.is_cuda)
        sequence._jetspec_token_storage = storage
    elif getattr(sequence, "_jetspec_device_valid_length", None) != start:
        raise RuntimeError("verify device token length differs from host metadata")
    storage[start:start + width].copy_(proposals)
    sequence._jetspec_pending_tokens = (start, width)


def finish_committed_ids(sequence, committed_count):
    start, width = sequence._jetspec_pending_tokens
    if not 0 <= committed_count <= width:
        raise ValueError("committed ID count outside the staged verify block")
    sequence._jetspec_device_valid_length = start + committed_count
    del sequence._jetspec_pending_tokens


def stage_recovery_id(sequence, committed_length, recovery):
    """Extend the verifier's token mirror through the next recovery token.

    The target KV cache remains valid only through ``committed_length``; the
    next proposal overwrites this same slot with its anchor token.
    """
    storage = sequence._jetspec_token_storage
    # stage_committed_ids already checked this host-known upper bound. Avoid
    # testing the device count here, which would synchronize the verify stream.
    bound = (sum(sequence._jetspec_pending_tokens)
             if isinstance(committed_length, torch.Tensor) else committed_length)
    if bound >= storage.numel():
        raise ValueError("committed ID capacity has no recovery slot")
    if isinstance(committed_length, torch.Tensor):
        # Indexing with a tensor reads it back to the host (aten._local_scalar_dense), which stalls
        # the host until the verify finishes; write through a device index instead.
        storage.index_copy_(0, committed_length.reshape(1).to(torch.long),
                            recovery.reshape(1).to(storage.dtype))
    else:
        storage[committed_length].copy_(recovery)
