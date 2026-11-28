"""Write all of a W5 stream's projected K/V rows in one launch."""

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    from jetspec.engines.jetspec_plus_plus.kernels.adapter.qk_prologue import norm_rotary

    @triton.jit
    def _write_tile(K, V, Weight, Cos, Sin, Key, Value, token, slot, position, write,
                    layer, head, dim, row_stride, LAYER_STRIDE: tl.constexpr,
                    CACHE_LAYER: tl.constexpr, CACHE_HEAD: tl.constexpr, GROUPS: tl.constexpr,
                    EPS: tl.constexpr, FOLDED_APPEND: tl.constexpr):
        base = layer * LAYER_STRIDE + token * row_stride + head * 128
        k = norm_rotary(K, Weight + layer * 128, Cos, Sin, base, position, dim, write, EPS,
                        FOLDED_APPEND)
        v = tl.load(V + base[:, None] + dim[None, :], write[:, None], other=0)
        target = layer * CACHE_LAYER + head * GROUPS * CACHE_HEAD + slot[:, None] * 128 + dim[None, :]
        for group in tl.static_range(GROUPS):
            tl.store(Key + target + group * CACHE_HEAD, k, write[:, None])
            tl.store(Value + target + group * CACHE_HEAD, v, write[:, None])

    @triton.jit(do_not_specialize=['layers', 'row_stride'])
    def _write(K, V, Weight, Cos, Sin, Key, Value, Start, Positions, AppendSlots, AppendPositions,
               layers, row_stride, ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
               LAYER_STRIDE: tl.constexpr, CACHE_LAYER: tl.constexpr,
               CACHE_HEAD: tl.constexpr, GROUPS: tl.constexpr, EPS: tl.constexpr,
               HAS_APPEND: tl.constexpr, TABLE: tl.constexpr):
        row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
        head = tl.program_id(1)
        tile = tl.program_id(2)
        dim = tl.arange(0, 128)
        start = tl.load(Start)
        if HAS_APPEND and tile >= layers:
            slot = tl.load(AppendSlots + row, row < ROWS, other=0)
            position = tl.load(AppendPositions + row, row < ROWS, other=0)
            # The old per-layer window writes run after append. Keep their rows when
            # padding slots overlap, with one writer per address in this launch.
            write = (row < ROWS) & ((slot < start) | (slot >= start + ROWS))
            _write_tile(K, V, Weight, Cos, Sin, Key, Value, row, slot, position, write,
                        tile - layers, head, dim, row_stride, LAYER_STRIDE,
                        CACHE_LAYER, CACHE_HEAD, GROUPS, EPS, True)
        else:
            position = row
            if TABLE:
                position = tl.load(Positions + row, row < ROWS, other=0)
            token = row + ROWS if HAS_APPEND else row
            _write_tile(K, V, Weight, Cos, Sin, Key, Value, token, start + row, position, row < ROWS,
                        tile, head, dim, row_stride, LAYER_STRIDE, CACHE_LAYER, CACHE_HEAD, GROUPS,
                        EPS, False)


def write(key, value, weights, cos, sin, cache_key, cache_value, start, *, rows, eps, positions=None,
          append_slots=None, append_positions=None):
    """Consume the strided first layer's projections and contiguous [layer,1,head,slot,128] caches."""
    layers = weights.shape[0]
    kv_heads = key.shape[-1] // 128
    tile = 4
    has_append = append_slots is not None
    table = positions is not None
    # Keep optional index operands typed even when the specialization omits their loads.
    _write[(triton.cdiv(rows, tile), kv_heads, layers * (2 if has_append else 1))](
        key, value, weights, cos, sin, cache_key, cache_value, start,
        positions if table else start, append_slots if has_append else start,
        append_positions if has_append else start, layers, key.stride(0), rows, tile, kv_heads * 256,
        cache_key.stride(0), cache_key.stride(2), cache_key.shape[2] // kv_heads, eps,
        HAS_APPEND=has_append, TABLE=table, num_warps=4, enable_fp_fusion=False)
