"""The sum of the target's tensor-parallel partial outputs over its TP group.

Under target TP (placement tp2), each row-parallel projection and the vocab-parallel embedding
sum one partial output per rank. NCCL sums them by default. With JETSPEC_TP_CUSTOM_ALLREDUCE=1,
a tensor of at most MAX_BYTES goes through FlashInfer's port of the vLLM custom all-reduce. Each
rank copies its part into a buffer that its peers map through CUDA IPC, and one kernel reads all
parts over NVLink. In a microbenchmark on an A100 NVLink pair, one sum of 16 rows of 4096
between two projections inside a CUDA graph took 7.3 us with this kernel and 12.2 us with NCCL.
The kernel adds the parts in rank order on every rank, so two ranks get the same rounded sum as
NCCL.

A CUDA graph that captures the kernel records a peer-pointer slot per call. Every TP rank calls
register_captured_graphs together after its captures and before the first replay.
"""
import ctypes

import torch
import torch.distributed as dist

_REDUCER = None


def all_reduce(tensor: torch.Tensor, group) -> torch.Tensor:
    """Return the sum of tensor over group: the custom kernel when it fits, else NCCL in place."""
    reducer = _REDUCER
    if reducer is not None and reducer.group is group and reducer.fits(tensor):
        return reducer(tensor)
    dist.all_reduce(tensor, group=group)
    return tensor


def install(group, device: torch.device) -> "CustomAllReduce":
    """Create this rank's custom all-reduce for its TP group. Every rank of the group calls it."""
    global _REDUCER
    if _REDUCER is not None:
        raise RuntimeError("the TP custom all-reduce is already installed")
    _REDUCER = CustomAllReduce(group, device)
    return _REDUCER


def register_captured_graphs() -> None:
    """Map the peer buffers that the captured custom all-reduces read. Every TP rank calls it."""
    if _REDUCER is not None:
        _REDUCER.register_captured()


class CustomAllReduce:
    # vLLM's default buffer for this kernel. The 16-row verify sum needs 128 KiB; NCCL sums
    # larger tensors, such as a prefill.
    MAX_BYTES = 8 * 1024 * 1024
    # The kernel's block limit.
    BLOCKS = 36

    def __init__(self, group, device: torch.device):
        from flashinfer import comm
        self.comm = comm
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if self.world_size != 2:
            # Two ranks always take the one-stage kernel, which needs no full-NVLink claim.
            raise ValueError("the custom all-reduce serves a two-rank target TP group")
        # The barrier counters live in a signal region that must start at zero on every rank.
        signal_bytes = comm.vllm_meta_size() + self.MAX_BYTES
        self.signal_ptrs = comm.create_shared_buffer(signal_bytes, group)
        # The FlashInfer wrapper returns None on success and raises on a nonzero CUDA status.
        try:
            comm.cuda_ipc.cudart.cudaMemset(
                ctypes.c_void_p(self.signal_ptrs[self.rank]), 0, signal_bytes)
            status = ""
        except RuntimeError as error:
            status = str(error)
        # Exchange startup errors on the host so a failed CUDA call cannot
        # leave the peer entering the next NCCL-backed IPC collective alone.
        host_group = dist.new_group(ranks=dist.get_process_group_ranks(group),
                                    backend="gloo", use_local_synchronization=True)
        statuses = [None] * self.world_size
        try:
            dist.all_gather_object(statuses, status, group=host_group)
        finally:
            dist.destroy_process_group(host_group)
        failures = [f"rank {rank}: {value}" for rank, value in enumerate(statuses) if value]
        if failures:
            raise RuntimeError("cudaMemset failed clearing TP IPC signals: " + ", ".join(failures))
        self.buffer_ptrs = comm.create_shared_buffer(self.MAX_BYTES, group)
        torch.cuda.synchronize(device)
        dist.barrier(group)
        # Peer-pointer slots: one per registered buffer and one per captured call.
        self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=device)
        self.handle = comm.vllm_init_custom_ar(self.signal_ptrs, self.rank_data, self.rank,
                                               full_nvlink=True)
        comm.vllm_register_buffer(self.handle, self.buffer_ptrs)

    def fits(self, tensor: torch.Tensor) -> bool:
        size = tensor.numel() * tensor.element_size()
        return (tensor.is_cuda and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and tensor.is_contiguous() and 0 < size <= self.MAX_BYTES and size % 16 == 0)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(tensor)
        # The call copies the input into this rank's IPC buffer, then the kernel reads every
        # rank's buffer.
        self.comm.vllm_all_reduce(self.handle, tensor, out, self.buffer_ptrs[self.rank],
                                  self.MAX_BYTES, self.BLOCKS)
        return out

    def register_captured(self) -> None:
        handle, offsets = self.comm.vllm_get_graph_buffer_ipc_meta(self.handle)
        handles = [None] * self.world_size
        all_offsets = [None] * self.world_size
        dist.all_gather_object(handles, handle, group=self.group)
        dist.all_gather_object(all_offsets, offsets, group=self.group)
        if len({len(rank_offsets) for rank_offsets in all_offsets}) != 1:
            raise RuntimeError("the TP ranks captured different numbers of custom all-reduces")
        self.comm.vllm_register_graph_buffers(self.handle, handles, all_offsets)
