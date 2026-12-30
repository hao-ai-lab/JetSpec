"""D128 head norm and rotary for the adapter cache writer and attention prologues."""

from jetspec.engines.jetspec_plus_plus.runtime._optional import tl, triton


@triton.jit
def norm_rotary(X, Weight, Cos, Sin, base, row, dim, valid, eps: tl.constexpr,
                FOLDED_APPEND: tl.constexpr = False):
    x = tl.load(X + base[:, None] + dim[None, :], valid[:, None], other=0).to(tl.float32)
    square = x * x
    if FOLDED_APPEND:
        square_sum = tl.sum(square, 1)
    else:
        # c1_head_norm128 first sums four columns per lane, then sums the lanes.
        lanes = tl.broadcast_to(tl.arange(0, 32)[None, :], (x.shape[0], 32))
        lane_sum = tl.gather(square, lanes, 1) + tl.gather(square, lanes + 32, 1)
        lane_sum += tl.gather(square, lanes + 64, 1)
        lane_sum += tl.gather(square, lanes + 96, 1)
        square_sum = tl.sum(lane_sum, 1)
    inv = tl.rsqrt(square_sum * (1.0 / 128) + eps)
    norm = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(Weight + dim).to(tl.float32)
    weighted = (norm * weight[None, :]).to(tl.bfloat16).to(tl.float32)
    paired = tl.gather(weighted, tl.broadcast_to((dim ^ 64)[None, :], x.shape), 1)
    rotated = tl.where(dim[None, :] < 64, 0.0 - paired, paired)
    lookup = row[:, None] * 128 + dim[None, :]
    cos = tl.load(Cos + lookup, valid[:, None], other=0).to(tl.float32)
    sin = tl.load(Sin + lookup, valid[:, None], other=0).to(tl.float32)
    second = (rotated * sin).to(tl.bfloat16).to(tl.float32)
    if FOLDED_APPEND:
        # The folded CUDA append contracts the first rotary product and the add.
        return tl.fma(weighted, cos, second).to(tl.bfloat16)
    first = (weighted * cos).to(tl.bfloat16).to(tl.float32)
    return (first + second).to(tl.bfloat16)
