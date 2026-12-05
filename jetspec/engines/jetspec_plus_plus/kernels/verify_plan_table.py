"""Select prebuilt fa2 plan bytes from the device committed length."""
import torch

from jetspec.engines.jetspec_plus_plus.wire.contract import OutcomeOffset

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def plan_buffers(wrapper, max_pages):
    """Views of the pinned 0.6.18 fa2 graph plan, excluding dynamic lengths.

    PrefillPlanInfo describes the integer workspace allocations. Float workspace
    holds attention scratch, not plan data. Unused workspace capacity is omitted.
    """
    info = wrapper._plan_info
    if len(info) != 15 or not info[13]:
        raise RuntimeError('VERIFY_PLAN_TABLE requires the fa2 graph PrefillPlanInfo layout')
    padded, rows = info[:2]
    end = max(info[2] + 4, info[4] + 4 * padded, info[5] + 4 * padded,
              info[6] + 4 * padded, info[8] + 8, info[9] + 4)
    if info[14]:
        end = max(end, info[7] + 4 * (rows + 1), info[12] + padded)
    return tuple(value.view(torch.uint8).reshape(-1) for value in (
        wrapper._int_workspace_buffer[:end], wrapper._qo_indptr_buf,
        wrapper._paged_kv_indptr_buf, wrapper._paged_kv_indices_buf[:max_pages]))


def stage_plan_reference(outcome, words, buffers, *, pages, block_size):
    """Torch oracle for the companion kernel; the selector writes the dynamic lengths."""
    actual_pages = (outcome[OutcomeOffset.L] + 16 + block_size - 1) // block_size
    choice = int(actual_pages) - pages
    if choice not in (0, 1):
        raise ValueError('device length is outside the prepared plan table')
    offset = 0
    for buffer in buffers:
        buffer.copy_(words[choice, offset:offset + buffer.numel()])
        offset += buffer.numel()
    return choice


if triton is not None:
    @triton.jit
    def _stage_plan(Outcome, Words, Workspace, Qo, Indptr, Indices,
                    PAGES: tl.constexpr, BS: tl.constexpr, LENGTH: tl.constexpr,
                    A: tl.constexpr, B: tl.constexpr, C: tl.constexpr,
                    D: tl.constexpr, BLOCK: tl.constexpr):
        length = tl.load(Outcome + LENGTH)
        choice = tl.cast((length + 15) // BS + 1 > PAGES, tl.int32)
        x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        data = tl.load(Words + choice * (A + B + C + D) + x,
                       mask=x < A + B + C + D, other=0)
        tl.store(Workspace + x, data, mask=x < A)
        tl.store(Qo + x - A, data, mask=(x >= A) & (x < A + B))
        tl.store(Indptr + x - A - B, data, mask=(x >= A + B) & (x < A + B + C))
        tl.store(Indices + x - A - B - C, data,
                 mask=(x >= A + B + C) & (x < A + B + C + D))


def launch_stage_plan(outcome, words, buffers, *, pages, block_size):
    if triton is None:
        raise RuntimeError('verify plan table requires Triton on CUDA')
    sizes = tuple(buffer.numel() for buffer in buffers)
    _stage_plan[(triton.cdiv(sum(sizes), 256),)](
        outcome, words, *buffers, pages, block_size, int(OutcomeOffset.L),
        *sizes, 256, num_warps=4)
