"""One launch per draft position for the block head's order-1 Markov walk.

The stock walk runs four kernels per position: the W1 row gather, the cuBLAS GEMV
``W2 @ W1[prev]``, the BF16 add to the base logits and the argmax. Here one launch
does all four. Each CTA reads the previous token, gathers its W1 row, multiplies W2
tiles by it on the tensor cores, rounds the bias to BF16, adds the base logits,
stores the corrected logits and folds its best (value, lowest index) into a 64-bit
atomic key. The last CTA to finish writes the token that the next launch reads.

Bitwise parity with the stock walk:
- cuBLAS serves the ``[1, R] x [R, V]`` product on sm80 with a WMMA kernel that
  chains 16-deep tensor-core steps over k in order, from a zero fp32 accumulator,
  and rounds once to BF16. ``tl.dot`` chains the same 16-deep steps in the same
  order, so each fp32 sum and its BF16 rounding are the same. The A100 check covered
  every W1 row. On GB200 (sm 10.0), all 151936 W1 rows matched the stock walk bit for
  bit. Random BF16 and fp32 inputs and explicit ties also matched bit for bit.
- The add rounds ``float(logit) + float(bias)`` once, to the logits' dtype, as the
  BF16 (or fp32) add does.
- The key orders values as ``torch.argmax`` does: NaN above every number, -0 equal
  to +0, and ties to the lowest index.
``StaticBlockheadGraph`` checks the fused walk against the stock walk bit for bit
at graph build time and refuses to serve when they differ.
"""
from __future__ import annotations

import torch

from jetspec.engines.jetspec_plus_plus.runtime._optional import triton
from jetspec.engines.jetspec_plus_plus.runtime._optional import tl


# A key below every value: ordered value 0 and index part 0.
EMPTY_KEY = -(1 << 63)
# The MMA N width; the GEMV vector is broadcast to every column.
_COLUMNS = 16


@triton.jit
def _order_key(value, index):
    """A 64-bit key whose signed order is (value as torch.argmax orders it, then lower index)."""
    value = tl.where(value == 0.0, 0.0, value)
    bits = value.to(tl.int32, bitcast=True).to(tl.int64) & 4294967295
    ordered = tl.where(bits >= 2147483648, 4294967295 - bits, bits + 2147483648)
    ordered = tl.where(value != value, 4294967295, ordered)
    return (ordered - 2147483648) * 4294967296 + (4294967295 - index.to(tl.int64))


@triton.jit(do_not_specialize=['position'])
def _markov_position(LOGITS, W1, W2, ANCHOR, TOKENS, CORRECTED, KEYS, COUNTS, position,
                     V: tl.constexpr, R: tl.constexpr, TILES: tl.constexpr,
                     BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr,
                     LOGITS_BF16: tl.constexpr, COLUMNS: tl.constexpr):
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    if position == 0:
        previous = tl.load(ANCHOR)
    else:
        previous = tl.load(TOKENS + position - 1)
    depth = tl.arange(0, BLOCK_K)
    best = tl.full((), -9223372036854775808, tl.int64)
    for tile in range(program, TILES, programs):
        rows = tile * BLOCK_V + tl.arange(0, BLOCK_V)
        valid = rows < V
        acc = tl.zeros((BLOCK_V, COLUMNS), tl.float32)
        # The rank chunks chain in order, as cuBLAS's k loop does.
        for start in tl.static_range(0, R, BLOCK_K):
            weight = tl.load(W2 + rows[:, None] * R + (start + depth)[None, :],
                             mask=valid[:, None], other=0.)
            vector = tl.load(W1 + previous * R + start + depth)
            acc = tl.dot(weight, tl.broadcast_to(vector[:, None], (BLOCK_K, COLUMNS)), acc)
        # Every column holds the same sum; the max returns it unchanged.
        bias = tl.max(acc, axis=1).to(tl.bfloat16).to(tl.float32)
        logit = tl.load(LOGITS + position * V + rows, mask=valid, other=0.)
        if LOGITS_BF16:
            corrected = (logit.to(tl.float32) + bias).to(tl.bfloat16)
            value = corrected.to(tl.float32)
        else:
            corrected = logit + bias
            value = corrected
        tl.store(CORRECTED + position * V + rows, corrected, mask=valid)
        key = tl.where(valid, _order_key(value, rows), -9223372036854775808)
        best = tl.maximum(best, tl.max(key, axis=0))
    tl.atomic_max(KEYS + position, best, sem='relaxed', scope='gpu')
    # Every CTA folds its key before its ticket; the last ticket acquires them all.
    tl.debug_barrier()
    ticket = tl.atomic_add(COUNTS + position, 1, sem='acq_rel', scope='gpu')
    if ticket == programs - 1:
        final = tl.atomic_xchg(KEYS + position, -9223372036854775808, sem='acq_rel', scope='gpu')
        tl.store(TOKENS + position, 4294967295 - (final & 4294967295))
        tl.debug_barrier()
        tl.atomic_xchg(COUNTS + position, 0, sem='release', scope='gpu')


class MarkovStep:
    """The fused walk for one graph: its weights, launch shape and ticket scratch."""

    # (rows per tile, rank per dot, warps, CTAs per SM cap or 0 for one CTA per tile, stages).
    # The fastest swept shape on A100 (all bitwise equal): 0.81 ms per 15-position walk.
    CONFIG = (128, 128, 4, 0, 1)

    def __init__(self, w1: torch.Tensor, w2: torch.Tensor, *, block_size: int,
                 logits_dtype: torch.dtype, config=None):
        if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            raise ValueError("BLOCKHEAD MARKOV FUSED requires BF16 Markov weights")
        if logits_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("BLOCKHEAD MARKOV FUSED requires BF16 or fp32 base logits")
        if w1.ndim != 2 or w2.ndim != 2 or w1.shape != w2.shape:
            raise ValueError("BLOCKHEAD MARKOV FUSED requires W1 and W2 of one [vocab, rank] shape")
        if not (w1.is_cuda and w2.is_cuda and w1.is_contiguous() and w2.is_contiguous()):
            raise ValueError("BLOCKHEAD MARKOV FUSED requires contiguous CUDA weights")
        vocab, rank = (int(size) for size in w2.shape)
        if rank < 16 or rank > 1024 or rank & (rank - 1):
            raise ValueError("BLOCKHEAD MARKOV FUSED requires a power-of-two rank from 16 to 1024")
        if vocab * rank >= 2 ** 31 or int(block_size) * vocab >= 2 ** 31:
            raise ValueError("BLOCKHEAD MARKOV FUSED offsets exceed int32")
        self.w1, self.w2 = w1, w2
        self.vocab, self.rank = vocab, rank
        self.block_size = int(block_size)
        self.logits_dtype = logits_dtype
        rows, depth, warps, per_sm, stages = config or self.CONFIG
        self.rows, self.depth = rows, min(depth, rank)
        self.warps, self.stages = warps, stages
        self.tiles = triton.cdiv(vocab, rows)
        sms = torch.cuda.get_device_properties(w2.device).multi_processor_count
        self.programs = self.tiles if not per_sm else min(self.tiles, per_sm * sms)
        self.keys = torch.full((self.block_size,), EMPTY_KEY, device=w2.device, dtype=torch.int64)
        self.counts = torch.zeros(self.block_size, device=w2.device, dtype=torch.int32)

    def __call__(self, logits: torch.Tensor, anchor: torch.Tensor,
                 corrected: torch.Tensor, tokens: torch.Tensor) -> None:
        """Walk every position: ``corrected`` and ``tokens`` as the stock chain writes them."""
        shape = (1, self.block_size, self.vocab)
        if (tuple(logits.shape) != shape or tuple(corrected.shape) != shape
                or tuple(tokens.shape) != shape[:2] or anchor.numel() != 1):
            raise ValueError("BLOCKHEAD MARKOV FUSED buffer shape mismatch")
        if (logits.dtype != self.logits_dtype or corrected.dtype != self.logits_dtype
                or tokens.dtype != torch.int64 or anchor.dtype != torch.int64):
            raise ValueError("BLOCKHEAD MARKOV FUSED buffer dtype mismatch")
        if not (logits.is_contiguous() and corrected.is_contiguous() and tokens.is_contiguous()):
            raise ValueError("BLOCKHEAD MARKOV FUSED requires contiguous buffers")
        for position in range(self.block_size):
            _markov_position[(self.programs,)](
                logits, self.w1, self.w2, anchor, tokens, corrected, self.keys, self.counts,
                position, self.vocab, self.rank, self.tiles, self.rows, self.depth,
                self.logits_dtype == torch.bfloat16, _COLUMNS,
                num_warps=self.warps, num_stages=self.stages, enable_fp_fusion=False)
