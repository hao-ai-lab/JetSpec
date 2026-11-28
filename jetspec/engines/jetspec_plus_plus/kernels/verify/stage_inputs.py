"""Write one device verify row to its existing CUDA graph inputs."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["cached_tokens"])
def _stage_inputs(proposals, input_ids, positions, slot_mapping, block_table,
                  cu_seqlens_q, context_lens, cached_tokens,
                  WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                  PROPOSAL_STRIDE: tl.constexpr, COPY_IDS: tl.constexpr,
                  TILE: tl.constexpr):
    offsets = tl.arange(0, TILE)
    valid = offsets < WIDTH
    position = cached_tokens + offsets
    page = tl.load(block_table + position // BLOCK_SIZE, mask=valid, other=0)
    if COPY_IDS:
        token = tl.load(proposals + offsets * PROPOSAL_STRIDE, mask=valid, other=0)
        tl.store(input_ids + offsets, token, mask=valid)
    tl.store(positions + offsets, position, mask=valid)
    tl.store(slot_mapping + offsets, page * BLOCK_SIZE + position % BLOCK_SIZE, mask=valid)
    tl.store(cu_seqlens_q, 0)
    tl.store(cu_seqlens_q + 1, WIDTH)
    tl.store(context_lens, cached_tokens + WIDTH)


def stage_inputs(buffers, proposals, cached_tokens, block_table, block_size, *, input_staged):
    width = proposals.shape[0]
    _stage_inputs[(1,)](
        proposals, buffers["input_ids"], buffers["positions"], buffers["slot_mapping"],
        block_table, buffers["cu_seqlens_q"], buffers["context_lens"], cached_tokens,
        width, block_size, proposals.stride(0), not input_staged,
        triton.next_power_of_2(width), num_warps=1,
    )
