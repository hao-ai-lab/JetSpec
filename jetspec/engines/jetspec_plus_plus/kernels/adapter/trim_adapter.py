"""Opt-in SM100 trim of the adapter query and refresh small kernels (engine.engine_settings.draft_trim_adapter).

With draft_mlp_fused, each adapter layer's MLP block already runs as one CuTe DSL launch that ends in an
add+RMSNorm of its new residual (kernels/fused_mlp_block.py). The adapter loops take that launch's `deferred()`
pair, so the next layer runs one more launch that adds -0.0 to the residual and normalizes it again. Here the
block's own norm serves the next layer instead:

- next layer inside a stream: the block normalizes with the next layer's input-norm weight, which replaces the
  next layer's add+RMSNorm launch (query and refresh);
- next layer starts a W5 stream (draft_fuse_w5): the block normalizes with the unit gamma the folded W5 GEMM
  expects. In the refresh that replaces the stream's `ew_pre_norm` launch. In the query the folded input also
  holds the stream's prefix-tap rows (adapter_w5_append_norm), so one launch at the start of the query
  normalizes every stream's tap rows and the first stream's query rows (`append_pre_norms`), and each later
  block writes its query rows straight into its stream's packed input.

The residual stays bit-identical to the deferred pair's. The normalized rows round once from FP32, against twice
in the separate norm with a non-unit weight, and the reduction order differs: draft rounding is class B, and the
target's verification keeps the output tokens lossless. Every helper returns None off its qualified case
(capability (10, 0), BF16, width 4096, rows 16 or 64), so the caller keeps its existing launches.

Declines, never raises. `prepare` runs at load, before any capture, and checks every precondition the captured
calls rely on (the fused MLP marked, BF16 without W1, W5 spans, capability, shapes, the norm eps of every
boundary compiled and the owners' workspaces allocated); any failure leaves the head unmarked, so both loops keep
their existing launches, and prints one `TRIM_DECLINED` line. At run time each helper re-checks its operands and
that its launch was prepared, and returns None (one `TRIM_DECLINED` line per site and reason) rather than compile
or raise inside a round. `report` prints the one `TRIM_ENGAGED` record at the end of warmup.
"""
from __future__ import annotations

import torch

from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test environments have no Triton package.
    triton = tl = None

SETTING = 'engine.engine_settings.draft_trim_adapter'
WIDTH = 4096
ROWS = frozenset({16, 64})
MAX_SPANS = 5
OWNERS = ('adapter_query', 'adapter_refresh')
_LOOPS = {'adapter_query': 'query', 'adapter_refresh': 'refresh'}

# The engagement record: launches removed per site in each loop's latest call, and every decline seen.
_TALLY = {}
_DECLINED = {}
_REPORTED = []


def _loop(owner):
    return _LOOPS.get(owner, owner)


def _removed(owner, site, count=1):
    tally = _TALLY.setdefault(_loop(owner), {})
    tally[site] = tally.get(site, 0) + count


def decline(site, reason):
    """Note that `site` keeps its existing launches; the first time for each reason, print the decline line."""
    reasons = _DECLINED.setdefault(site, [])
    if reason not in reasons:
        reasons.append(reason)
        write_log_line(f'TRIM_DECLINED setting=draft_trim_adapter site={site} reason={reason}')


def record_line():
    """`TRIM_ENGAGED setting=draft_trim_adapter sites=<loop.site:removed,...> count=<removed per round>
    declined=<site:reason,...|none>`, from each loop's latest call (one query and one refresh per hit round)."""
    sites = [(f'{loop}.{site}', _TALLY[loop][site]) for loop in sorted(_TALLY) for site in sorted(_TALLY[loop])]
    declined = [f'{site}:{reason}' for site in sorted(_DECLINED) for reason in _DECLINED[site]]
    return ('TRIM_ENGAGED setting=draft_trim_adapter '
            f'sites={",".join(f"{name}:{count}" for name, count in sites) or "none"} '
            f'count={sum(count for _, count in sites)} declined={",".join(declined) or "none"}')


def report():
    """Print the engagement record once (the end of warmup); nothing when the setting never ran."""
    if _REPORTED or not (_TALLY or _DECLINED):
        return None
    line = record_line()
    _REPORTED.append(line)
    write_log_line(line)
    return line


def reset_record():
    _TALLY.clear()
    _DECLINED.clear()
    _REPORTED.clear()


def setting_enabled(run_config):
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
    return config_values(run_config).get(SETTING, '0') == '1'


def loop_enabled(run_config, head):
    """The setting is on, `prepare` qualified the head at load, the adapter's MLP blocks run fused, the projections
    are plain BF16, and no W1 producer owns the norms (its quantized activations would need the separate norm
    launch)."""
    if not (setting_enabled(run_config) and getattr(head, '_draft_trim_adapter', False)
            and getattr(head, '_draft_mlp_fused', False)):
        return False
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    return current_engine().precision_draft == 'bf16' and not kernel_enabled('draft_fuse_w1', '1')


def _sm100_device(device):
    return device.type == 'cuda' and torch.cuda.get_device_capability(device) == (10, 0)


def _on_sm100(x):
    return x.is_cuda and _sm100_device(x.device)


def supports(x, rows=None):
    """The rows the trim is qualified for: SM100 BF16 [16 or 64, 4096] on CUDA."""
    rows = x.shape[0] if rows is None else rows
    return (triton is not None and rows in ROWS and x.ndim == 2 and x.shape[-1] == WIDTH
            and x.dtype == torch.bfloat16 and _on_sm100(x))


def start(owner, run_config, head, x, rows=None):
    """This module for one loop call when the trim qualifies (its tally restarts), else None and the loop keeps
    every existing launch. Called only where the fused MLP and W5 run."""
    if not setting_enabled(run_config):
        return None
    _TALLY[_loop(owner)] = {}
    if not loop_enabled(run_config, head):
        decline(_loop(owner), 'not_prepared_at_load')
        return None
    if not supports(x, rows):
        rows = x.shape[0] if rows is None else rows
        decline(_loop(owner), f'rows_{rows}' if rows not in ROWS else 'operand')
        return None
    import sys
    return sys.modules[__name__]


def _prepared(rows, eps, device, owner, norm_weight, gate_w, up_w, down_w, pre=None):
    """The fused block's launch for these operands was compiled and its workspace allocated (prepare): the reason
    it would not run without compiling or packing, else None. pre (draft_trim_mlpnorm's prenorm form) needs its
    own launch and the gate/up copy with the post-attention norm weight folded in."""
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as block
    if ((rows, eps, device) if pre is None else (rows, eps, device, pre[1])) not in block._COMPILED:
        return f'uncompiled_eps_{eps:g}'
    if (block.tile_for(rows), device, owner) not in block._WORKSPACES:
        return 'workspace'
    if norm_weight is None and device not in block._ONES:
        return 'unit_weight'
    if ((gate_w.data_ptr(), up_w.data_ptr(), down_w.data_ptr(), gate_w.device)
            + (() if pre is None else (pre[0].data_ptr(),))) not in block._PACKED:
        return 'unpacked_weights'
    return None


def prepare(run_config, head):
    """At load, before any capture: check every precondition of the trim and prepare its launches.

    Marks head._draft_trim_adapter True only when all hold: the fused MLP marked on the head (draft_mlp_fused),
    BF16 draft projections, draft_fuse_w5 on with its spans and draft_fuse_w1 off, Triton present, the adapter on
    one capability (10, 0) device, every block's input norm a BF16 [4096] weight, every MLP qualified for the fused
    block at rows 16 and 64, and the block compiled at every boundary's norm eps with both owners' workspaces.
    Otherwise the head stays unmarked, both loops keep their launches, and one decline line names the reason."""
    head._draft_trim_adapter = False
    if not setting_enabled(run_config):
        return False
    try:
        reason = _prepare(head)
    except Exception as error:  # a failed probe or compile declines the setting; it never stops the load
        reason = f'prepare_{type(error).__name__}'
    if reason is not None:
        decline('load', reason)
        return False
    head._draft_trim_adapter = True
    return True


def _prepare(head):
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as block
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    if not getattr(head, '_draft_mlp_fused', False):
        return 'fused_mlp_absent'
    if current_engine().precision_draft != 'bf16':
        return 'precision'
    if kernel_enabled('draft_fuse_w1', '1'):
        return 'draft_fuse_w1'
    w5 = getattr(head, '_draft_w5', None) if kernel_enabled('draft_fuse_w5', '1') else None
    if not w5:
        return 'w5_absent'
    if triton is None:
        return 'triton_absent'
    plan = head._d1_lean_plan()
    device = plan[0][1].device
    if not _sm100_device(device):
        return 'capability'
    if not all(tuple(entry[1].shape) == (WIDTH,) and entry[1].dtype == torch.bfloat16 and entry[1].device == device
               for entry in plan):
        return 'norm_weight'
    spans = sorted(w5)
    if not (spans[0] == 0 and len(spans) <= MAX_SPANS and all(
            first < len(plan) and w5[first].eps == plan[first][2] and tuple(w5[first].unit.shape) == (WIDTH,)
            and w5[first].unit.dtype == torch.bfloat16 and w5[first].unit.device == device for first in spans)):
        return 'w5_spans'
    for rows in sorted(ROWS):
        probe = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=device)
        if not all(block.supports(probe, entry[15], entry[16], entry[17]) for entry in plan):
            return 'mlp_shape'
    # every boundary normalizes at the following block's input-norm eps (a stream start: its span's, the same)
    for rows in sorted(ROWS):
        for eps in sorted({entry[2] for entry in plan}):
            for owner in OWNERS:
                block.prepare(device, rows, eps, owner=owner)
                for entry in plan:
                    reason = _prepared(rows, eps, device, owner, None, *entry[15:18])
                    if reason is not None:
                        return reason
    return None


def _pre(pre):
    """The prenorm keyword only when given, so callers and stand-ins without it keep their signature."""
    return {} if pre is None else {'pre': pre}


def mlp_norm(post, state, gate_w, up_w, down_w, norm_weight, eps, *, owner, out=None, site='mlp', pre=None):
    """`(rmsnorm(state + mlp(post)) * norm_weight, state + mlp(post))` from the one fused MLP launch, or None.

    norm_weight None normalizes with unit weights. out, when given, is a contiguous [rows, 4096] BF16 view the
    normalized rows are written into (a slice of a packed W5 input). None (with the decline noted for `site`)
    when the rows are unqualified or the launch was not prepared, so a round never compiles or packs. pre
    (draft_trim_mlpnorm) is fused_mlp_block.mlp_block's prenorm form: post is then the raw residual state itself."""
    if not supports(post):
        decline(site, 'operand')
        return None
    reason = _prepared(post.shape[0], eps, post.device, owner, norm_weight, gate_w, up_w, down_w, pre)
    if reason is not None:
        decline(site, reason)
        return None
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block
    ready = fused_mlp_block.mlp_block(post, state, gate_w, up_w, down_w, norm_weight, eps, owner=owner, out=out,
                                      **_pre(pre))
    if ready is None:
        decline(site, 'mlp_block')
    return ready


def next_ready(post, state, gate_w, up_w, down_w, *, following, plan, w5, owner, packed=None, spans=(),
               append=False, pre=None):
    """The (normalized, residual) pair layer `following` starts from, out of this block's one fused MLP launch,
    or None to keep the deferred pair and the next layer's own norm launch.

    plan is the adapter's lean plan (entry [1] the input-norm weight, [2] its eps), w5 the W5 spans by first block.
    Inside a stream the block normalizes with the next input-norm weight. At a stream start it normalizes with
    unit gamma: into the stream's packed query input from `append_pre_norms` (packed, in the order of spans) when
    the query folds prefix taps, as the whole input when no taps are folded (append False), else not at all."""
    if following >= len(plan):
        return None
    loop = _loop(owner)
    if following not in w5:
        site = 'in_stream'
        ready = mlp_norm(post, state, gate_w, up_w, down_w, plan[following][1], plan[following][2], owner=owner,
                         site=f'{loop}.{site}', **_pre(pre))
    else:
        site = 'stream_start'
        eps = w5[following].eps
        if packed is not None:
            if following not in spans or spans.index(following) >= packed.shape[0]:
                decline(f'{loop}.{site}', 'packed_input')
                return None
            buffer = packed[spans.index(following)]
            ready = mlp_norm(post, state, gate_w, up_w, down_w, None, eps, owner=owner,
                             out=buffer[buffer.shape[0] - post.shape[0]:], site=f'{loop}.{site}', **_pre(pre))
            ready = None if ready is None else (buffer, ready[1])
        elif not append:
            ready = mlp_norm(post, state, gate_w, up_w, down_w, None, eps, owner=owner, site=f'{loop}.{site}',
                             **_pre(pre))
        else:
            decline(f'{loop}.{site}', 'taps_unpacked')
            return None
    if ready is not None:
        _removed(owner, site)
    return ready


def project_ready(span, ready, *, contiguous_query=True, owner=None):
    """The folded W5 GEMM on rows the MLP block already normalized: gamma_fold.project's and
    project_append_norm's tail. ready is (normalized, state). owner names the loop whose existing path makes the
    dense query copy this skips (contiguous_query False); the query loop's existing path skips it already."""
    from jetspec.engines.jetspec_plus_plus.models.target_linear import draft_linear
    normalized, state = ready
    query, *kv = draft_linear(normalized, span.weight).split(span.widths, dim=-1)
    if contiguous_query:
        query = query.contiguous()
    elif owner is not None:
        _removed(owner, 'query_copy')
    return state, (query, *kv)


def project_rows(span, fused, u, pending, *, contiguous_query=True, owner=None):
    """gamma_fold.project's BF16 path without tap rows (one unit-gamma `ew_pre_norm`, then the folded GEMM), with
    the query columns left as a strided view when its consumer reads rows by stride."""
    normalized, state, _ = fused.ew_pre_norm(u, u, span.unit, span.empty_kv, span.eps, span.eps, pending)
    return project_ready(span, (normalized, state), contiguous_query=contiguous_query, owner=owner)


def append_pre_norms(u, unit, eps, taps, indices):
    """One launch: every W5 stream's packed query input, prefix-tap rows first.

    taps is the [A, streams, 4096] view of the query's dirty prefix taps, indices the stream index of each W5
    span in block order, u the [Q, 4096] query rows entering the first span (no pending residual). Returns a
    [spans, A + Q, 4096] buffer: rows [:A] of span s hold the unit-gamma norm of taps[:, indices[s]], and rows
    [A:] of span 0 hold the unit-gamma norm of u, each bit for bit `folded_append_pre_norm`'s; rows [A:] of the
    later spans are left for their MLP blocks to write. None when unqualified."""
    spans = len(indices)
    if (not supports(u) or not 1 <= spans <= MAX_SPANS or taps.ndim != 3 or taps.shape[-1] != WIDTH
            or taps.stride(-1) != 1 or taps.dtype != u.dtype or taps.device != u.device
            or not u.is_contiguous() or not all(0 <= int(i) < taps.shape[1] for i in indices)):
        decline('query.tap_norm', 'operand')
        return None
    append_rows, rows = taps.shape[0], u.shape[0]
    output = u.new_empty((spans, append_rows + rows, WIDTH))
    padded = tuple(int(i) for i in indices) + (0,) * (MAX_SPANS - spans)
    from jetspec.engines.jetspec_plus_plus.kernels.fused_decoder import launch_cached
    launch_cached(_append_pre_norms, (rows + spans * append_rows,),
                  (u, unit, taps, output, rows, append_rows, taps.stride(0), taps.stride(1),
                   *padded, WIDTH, eps, triton.next_power_of_2(WIDTH)),
                  num_warps=8, enable_fp_fusion=False)
    _removed('adapter_query', 'tap_norm', 0)  # one launch for folded_append_pre_norm's first
    return output


if triton is not None:
    from jetspec.engines.jetspec_plus_plus.kernels.fused_decoder import _ew_pre_norm_kernel

    @triton.jit
    def _append_pre_norms(u, unit, taps, output,
                          ROWS: tl.constexpr, APPEND_ROWS: tl.constexpr,
                          TAP_ROW_STRIDE: tl.constexpr, TAP_STREAM_STRIDE: tl.constexpr,
                          I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr, I3: tl.constexpr,
                          I4: tl.constexpr,
                          WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
        # Programs [0, ROWS) are span 0's query rows, then APPEND_ROWS tap rows per span, in span order.
        program = tl.program_id(0)
        if program < ROWS:
            # _w5_append_pre_norm's query-row branch with no pending residual
            _ew_pre_norm_kernel(u, u, u, u, unit, unit,
                output + APPEND_ROWS * WIDTH, u, output, taps, unit,
                0, 1, 0, False, ROWS, WIDTH, EPS, EPS, False, False, BLOCK)
        else:
            span = (program - ROWS) // APPEND_ROWS
            row = (program - ROWS) % APPEND_ROWS
            index = tl.where(span == 0, I0, tl.where(span == 1, I1, tl.where(
                span == 2, I2, tl.where(span == 3, I3, I4))))
            col = tl.arange(0, BLOCK)
            # _w5_append_pre_norm's tap-row branch, the same operations in the same order
            values = tl.load(taps + row * TAP_ROW_STRIDE + index * TAP_STREAM_STRIDE + col,
                             col < WIDTH, other=0).to(tl.float32)
            scale = tl.rsqrt(tl.sum(values * values, 0) / WIDTH + EPS)
            normalized = (values * scale).to(tl.bfloat16)
            weight = tl.load(unit + col, col < WIDTH, other=0)
            tl.store(output + (span * (APPEND_ROWS + ROWS) + row) * WIDTH + col,
                     normalized * weight, col < WIDTH)
