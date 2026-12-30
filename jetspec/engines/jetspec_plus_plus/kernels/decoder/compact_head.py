"""Device kernels for draft/refresh_swap.py."""
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


SUPPORTED_CAPABILITIES = {(10, 0)}
WIDE_REFRESH_SHAPES = {(4, 16)}  # rows, lanes


if triton is not None:
    @triton.jit
    def _compact_head(H, W, IDS, PMAX, PSUM, PTOP, PALT, PALTID, PCURRENT,
                      M: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
                      WS0: tl.constexpr, WS1: tl.constexpr,
                      SLOTS: tl.constexpr, C: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      PERSISTENT: tl.constexpr = False,
                      FROM_LOGITS: tl.constexpr = False):
        depth = tl.arange(0, BK)
        if PERSISTENT:
            first = tl.program_id(0)
            end = tl.cdiv(M, BM) * C
            step = tl.num_programs(0)
        else:
            first = tl.program_id(0) * C + tl.program_id(1)
            end = first + 1
            step = 1
        for tile in range(first, end, step):
            row = tile // C * BM + tl.arange(0, BM)
            col = tile % C * BN + tl.arange(0, BN)
            current = tl.load(IDS + row // SLOTS * (SLOTS + 1) + row % SLOTS + 1,
                              row < M, other=0)
            if FROM_LOGITS:
                value = tl.load(H + row[:, None] * V + col[None, :],
                                (row[:, None] < M) & (col[None, :] < V),
                                other=-float('inf')).to(tl.float32)
            else:
                acc = tl.full((BM, BN), 0, tl.float32)
                for block in range(tl.cdiv(K, BK)):
                    k = block * BK + depth
                    h = tl.load(H + row[:, None] * K + k[None, :],
                                (row[:, None] < M) & (k[None, :] < K), other=0)
                    w = tl.load(W + col[:, None] * WS0 + k[None, :] * WS1,
                                (col[:, None] < V) & (k[None, :] < K), other=0)
                    acc = tl.dot(h, tl.trans(w), acc)
                value = acc.to(tl.bfloat16).to(tl.float32)
            value = tl.where(col[None, :] < V, value, -float('inf'))
            maximum = tl.max(value, 1)
            top = tl.min(tl.where(value == maximum[:, None], col[None, :], 2147483647), 1)
            excluded = tl.where(col[None, :] == current[:, None], -float('inf'), value)
            alternative = tl.max(excluded, 1)
            alternate_id = tl.min(tl.where(excluded == alternative[:, None],
                                           col[None, :], 2147483647), 1)
            draft = tl.max(tl.where(col[None, :] == current[:, None], value, -float('inf')), 1)
            safe_maximum = tl.where(maximum == -float('inf'), 0.0, maximum)
            total = tl.sum(tl.exp(value - safe_maximum[:, None]), 1)
            out = row * C + tile % C
            tl.store(PMAX + out, maximum, row < M)
            tl.store(PSUM + out, total, row < M)
            tl.store(PTOP + out, top, row < M)
            tl.store(PALT + out, alternative, row < M)
            tl.store(PALTID + out, alternate_id, row < M)
            tl.store(PCURRENT + out, draft, row < M)

    @triton.jit
    def _compact_merge(PMAX, PSUM, PTOP, PALT, PALTID, PCURRENT, TOP, ALT, MARGIN,
                       C: tl.constexpr, PC: tl.constexpr):
        row = tl.program_id(0)
        chunk = tl.arange(0, PC)
        maximum_part = tl.load(PMAX + row * C + chunk, chunk < C, other=-float('inf'))
        total_part = tl.load(PSUM + row * C + chunk, chunk < C, other=0)
        top_part = tl.load(PTOP + row * C + chunk, chunk < C, other=2147483647)
        alternative_part = tl.load(PALT + row * C + chunk, chunk < C, other=-float('inf'))
        alternate_id = tl.load(PALTID + row * C + chunk, chunk < C, other=2147483647)
        draft_part = tl.load(PCURRENT + row * C + chunk, chunk < C, other=-float('inf'))
        maximum = tl.max(maximum_part, 0)
        top = tl.min(tl.where(maximum_part == maximum, top_part, 2147483647), 0)
        alternative = tl.max(alternative_part, 0)
        alternate = tl.min(tl.where(alternative_part == alternative, alternate_id, 2147483647), 0)
        draft = tl.max(draft_part, 0)
        denominator = tl.sum(total_part * tl.exp(maximum_part - maximum), 0)
        # Compare rounded probabilities, preserving margin-zero ties and underflow.
        p_new = tl.exp(alternative - maximum) / denominator
        p_draft = tl.exp(draft - maximum) / denominator
        tl.store(TOP + row, top)
        tl.store(ALT + row, alternate)
        tl.store(MARGIN + row, p_new >= p_draft)


    @triton.jit
    def _refresh_best_other(LOGITS, IDS, KEYS, MAXIMA, SUMS, V: tl.constexpr,
                            SLOTS: tl.constexpr, C: tl.constexpr, TILE: tl.constexpr):
        from_chunk = tl.program_id(0)
        row = tl.program_id(1)
        offset = tl.arange(0, TILE)
        col = from_chunk * TILE + offset
        current = tl.load(IDS + row // SLOTS * (SLOTS + 1) + row % SLOTS + 1)
        raw = tl.load(LOGITS + row * V + col, col < V, other=-float('inf'))
        # Encode both signed zeros identically before comparing by (logit, -id).
        bits = raw.to(tl.int16, bitcast=True).to(tl.int32) & 65535
        bits = tl.where(bits == 32768, 0, bits)
        ordered = tl.where(bits >= 32768, (~bits) & 65535, bits ^ 32768)
        packed = ordered * TILE + TILE - 1 - offset
        best = tl.max(tl.where((col < V) & (col != current), packed, -1), 0)
        tl.store(KEYS + row * C + from_chunk, best)
        draft = tl.load(LOGITS + row * V + current).to(tl.float32)
        # Outside this interval distinct BF16 logits differ by at least 2^-18.
        # When current is the maximum, that gap survives FP32 softmax rounding.
        if tl.abs(draft) <= 0.001:
            values = tl.reshape(raw.to(tl.float32), (TILE // 128, 128))
            maxima = tl.max(values, 1)
            base = tl.where(maxima == -float('inf'), 0., maxima)
            sums = tl.sum(tl.exp(values - base[:, None]), 1)
            sub = from_chunk * (TILE // 128) + tl.arange(0, TILE // 128)
            addr = row * tl.cdiv(V, 128) + sub
            tl.store(MAXIMA + addr, maxima, sub < tl.cdiv(V, 128))
            tl.store(SUMS + addr, sums, sub < tl.cdiv(V, 128))

    @triton.jit
    def _refresh_merge_other(LOGITS, IDS, KEYS, MAXIMA, SUMS, TOP, ALT, MARGIN,
                             V: tl.constexpr, SLOTS: tl.constexpr, C: tl.constexpr,
                             BLOCK: tl.constexpr, TILE: tl.constexpr, PARTS: tl.constexpr):
        row = tl.program_id(0)
        chunk = tl.arange(0, BLOCK)
        packed = tl.load(KEYS + row * C + chunk, chunk < C, other=-1)
        code = tl.where(packed >= 0, packed // TILE, -1)
        token = chunk * TILE + TILE - 1 - (packed & (TILE - 1))
        best = tl.max(code, 0)
        alt = tl.min(tl.where(code == best, token, 2147483647), 0)
        current = tl.load(IDS + row // SLOTS * (SLOTS + 1) + row % SLOTS + 1)
        a = tl.load(LOGITS + row * V + alt).to(tl.float32)
        d = tl.load(LOGITS + row * V + current).to(tl.float32)
        top = tl.where((a > d) | ((a == d) & (alt < current)), alt, current)
        margin = a >= d
        if (a < d) & (tl.abs(d) <= 0.001) & (d - a < 1.e-5):
            idx = tl.arange(0, PARTS)
            addr = row * tl.cdiv(V, 128) + idx
            maxima = tl.load(MAXIMA + addr, idx < tl.cdiv(V, 128), other=-float('inf'))
            sums = tl.load(SUMS + addr, idx < tl.cdiv(V, 128), other=0.)
            denom = tl.sum(sums * tl.exp(maxima - d), 0)
            margin = tl.exp(a - d) / denom >= 1. / denom
        tl.store(TOP + row, top)
        tl.store(ALT + row, alt)
        tl.store(MARGIN + row, margin & (tl.abs(tl.maximum(a, d)) != float('inf')))


def compact_gemm(lm_head, hidden, _weight, ids, storage, *, wide_tiles=False):
    """Project dense BF16 logits and reduce them with the compact refresh epilogue."""
    logits = lm_head(hidden)
    rows, vocab = logits.shape
    slots = ids.shape[1] - 1
    partials, outputs = storage
    # Both reductions address the packed prefix of the capture's scratch.
    if wide_tiles:
        tile = 2048
        chunks = triton.cdiv(vocab, tile)
        maxima, sums, keys = partials[:3]
        _refresh_best_other[(chunks, rows)](logits, ids, keys, maxima, sums, vocab,
                                            slots, chunks, tile, num_warps=4)
        _refresh_merge_other[(rows,)](logits, ids, keys, maxima, sums, *outputs, vocab,
                                      slots, chunks, triton.next_power_of_2(chunks), tile,
                                      triton.next_power_of_2(triton.cdiv(vocab, 128)), num_warps=4)
        return outputs
    bm, bn = 16, 128
    chunks = triton.cdiv(vocab, bn)
    _compact_head[(triton.cdiv(rows, bm), chunks)](
        logits, logits, ids, *partials, rows, vocab, 0, 0, 0,
        slots, chunks, bm, bn, 64, FROM_LOGITS=True, num_warps=4, num_stages=4)
    _compact_merge[(rows,)](*partials, *outputs, chunks, triton.next_power_of_2(chunks), num_warps=4)
    return outputs
