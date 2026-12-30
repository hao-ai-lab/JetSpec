"""Opt-in SM100 programmatic dependent launch for the fused MLP blocks (engine.engine_settings.draft_mlp_pdl).

With draft_mlp_fused, each of the 38 MLP blocks of an 8B draft round (12 adapter query, 12 adapter refresh, 10 J-pass,
4 decoder) is one persistent CuTe launch (kernels/fused_mlp_block.py). The launch before it is always the
post-attention add+RMSNorm, the Triton `_fast_add_rms_norm_kernel` (kernels/fused_decoder.py) that produces the
block's input rows and residual. The block cannot start its weight stream until that norm has finished and the grid
boundary has passed, so the ~2-4 us of each norm and launch gap leave HBM idle 38 times a round.

With the setting on:

- eligible blocks use PDL, so the weight producer can stream before the activation producer and the
  epilogue wait for the predecessor grid;
- the post-attention norm before each block (`release`) runs `_add_norm_pdl_kernel`: the same Triton body with the
  same launch options, preceded by `griddepcontrol.launch_dependents` (the block may launch now) and
  `griddepcontrol.wait` (the norm itself, also launched with PDL, reads the O projection only once it is visible).

Both stay inside the existing CUDA graphs (stream capture records the programmatic edges). The norm is the existing
kernel's arithmetic, so its outputs are bit for bit the existing ones (class A). Each block sums its FP32 down-projection partials in slot order.
The base and K-major PDL variants use the base schedule. With draft_mlp_tail enabled the reduced-tail variant uses eight slots at tile 16
and six at tiles 64 and 128, with a vectorized row reduction. Prenorm blocks keep PDL off.

Declines, never raises. `configure` runs at load (from fused_mlp_block.prepare_layers, before any capture) and checks
every precondition: the setting, Triton, capability (10, 0) with 148 SMs, the CuTe DSL PDL ops, no W1 producer, and
both norm variants compiled. A failure prints one `TRIM_DECLINED setting=draft_mlp_pdl site=load reason=...` line and
every site keeps its existing launches. Each PDL block launch is compiled where the shipped one is (prepare); inside a
capture an uncompiled block or norm falls back to the existing launch with the decline recorded. `report` prints the
one `TRIM_ENGAGED` record at the end of warmup.

With draft_trim_mlpnorm on too, each fused MLP block runs exactly one engaged path (RULE): a block launched in the
prenorm form (fused_mlp_block.mlp_block with `pre`: that setting's folded layers, the 7 in-stream adapter query layers
and the decoder read's second layer) keeps draft_trim_mlpnorm's prenorm variant, and no norm runs before it
(the norm is folded into the block); this setting takes every other block and the norm before it. A layer whose fold
declines falls back to the existing norm and the plain block, which this setting then takes. Both TRIM lines print
`rule=` RULE when both settings engaged; this one also names the blocks per round it left to the fold (`yielded=`).
"""
from __future__ import annotations

from functools import partial

import torch

from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test environments have no Triton package.
    triton = tl = None

SETTING = 'engine.engine_settings.draft_mlp_pdl'
HIDDEN = 4096
SMS = 148
EPS = 1e-6
# Launches per hit round at each site: the MLP block owner and the post-attention norm site share one name.
SITES = {'adapter_query': 12, 'adapter_refresh': 12, 'rows': 10, 'decoder': 4}
# The norm's launch options at each site, as the existing call passes them: the adapter sites disable FP fusion
# (t1's add_norm, fused_decoder.refresh_post_norm); the J passes and the decoder take Triton's default
# (fused_decoder.fast_add_rms_norm). None means the option is not passed.
NORM_FUSION = {'adapter_query': False, 'adapter_refresh': False, 'rows': None, 'decoder': None}

_STATE = {'engaged': False, 'decided': False}
_COMPILED = {}
_FAILED = {}
# name -> {'engaged': n, 'declined': {reason: n}}; decisions are taken eagerly and at capture, never on replay.
_RECORD = {}
_LOAD_DECLINED = []
_REPORTED = []
# owner -> prenorm launches left to draft_trim_mlpnorm (yield_block); decisions are taken eagerly and at capture
_YIELDED = {}
_BLOCK_KERNELS = {}
# owner -> the layers (gate weight addresses) of those launches: the blocks per round left to the fold
_YIELDED_LAYERS = {}
RULE = 'one_path_per_block:prenorm_to_draft_trim_mlpnorm,other_to_draft_mlp_pdl'


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def setting_enabled(run_config):
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
    return config_values(run_config).get(SETTING, '0') == '1'


def engaged():
    return _STATE['engaged']


def reset():
    from . import fused_mlp_tail, mlp_tile_kn
    mlp_tile_kn.reset()
    fused_mlp_tail.reset()
    _STATE.update(engaged=False, decided=False)
    for cache in (_COMPILED, _FAILED, _RECORD, _BLOCK_KERNELS, _YIELDED, _YIELDED_LAYERS):
        cache.clear()
    _LOAD_DECLINED.clear()
    _REPORTED.clear()


def note(name, ok, reason=None):
    entry = _RECORD.setdefault(name, {'engaged': 0, 'declined': {}})
    if ok:
        entry['engaged'] += 1
    else:
        reason = str(reason or 'declined').replace(' ', '_')
        if _REPORTED and reason not in entry['declined']:
            write_log_line(f'TRIM_DECLINED setting=draft_mlp_pdl site={name} reason={reason}')
        entry['declined'][reason] = entry['declined'].get(reason, 0) + 1


def _decline_load(reason):
    if reason not in _LOAD_DECLINED:
        _LOAD_DECLINED.append(reason)
        write_log_line(f'TRIM_DECLINED setting=draft_mlp_pdl site=load reason={reason}')


def _sm100(device):
    device = torch.device(device)
    return (device.type == 'cuda' and torch.cuda.get_device_capability(device) == (10, 0)
            and torch.cuda.get_device_properties(device).multi_processor_count == SMS)


def _cute_pdl():
    try:
        import cutlass.cute as cute
    except ImportError:
        return False
    return hasattr(cute.arch, 'griddepcontrol_wait') and hasattr(cute.arch, 'griddepcontrol_launch_dependents')


def _w1():
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    return kernel_enabled('draft_fuse_w1', '1')


def configure(run_config, device):
    """At load, before any capture (fused_mlp_block.prepare_layers, once the fused block qualified): decide the
    setting for this process. True when engaged; the first decision holds for every later call."""
    if not setting_enabled(run_config):
        # A model loaded with the setting off never compiles or dispatches PDL, also after an engaged load in this
        # process: its configure clears that load's decision (prepare, launch_op and release read it).
        _STATE.update(engaged=False, decided=False)
        return False
    if _STATE['decided']:
        return _STATE['engaged']
    if _capturing():
        return False
    try:
        reason = _precondition(device)
    except Exception as error:  # a failed probe or compile declines the setting; it never stops the load
        reason = f'prepare_{type(error).__name__}'
    _STATE['decided'] = True
    if reason is not None:
        _decline_load(reason)
        return False
    _STATE['engaged'] = True
    return True


def _precondition(device):
    if triton is None:
        return 'triton_absent'
    if not _sm100(device):
        return 'capability'
    if not _cute_pdl():
        return 'cute_pdl_absent'
    if _w1():
        return 'draft_fuse_w1'
    # both norm variants, at the 8B's norm eps, before any capture
    probe = torch.zeros((16, HIDDEN), dtype=torch.bfloat16, device=device)
    weight = torch.ones(HIDDEN, dtype=torch.bfloat16, device=device)
    for fusion in sorted(set(NORM_FUSION.values()), key=str):
        _launch_norm(probe, probe, weight, EPS, fusion)
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    return None


# ---- the fused MLP block ---------------------------------------------------------------------------------------

def _compile(rows, device, eps, *, tile_kn=False):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream
    from . import fused_mlp_block as block
    from . import _fused_mlp_block_kernel as kernel
    assert (kernel.HIDDEN, kernel.INTER, kernel.PAIRS, kernel.SCHED_ROW) == (
        block.HIDDEN, block.INTER, block.PAIRS, block.SCHED_ROW)
    tile = block.tile_for(rows)
    occ, _ = block.TILES[tile]
    act, ybuf, sync = block._workspace(tile, device, '_compile')
    table = block._schedule(tile, device)
    op = kernel.FusedMlpBlock(tile, valid=rows, occ=occ, eps=eps, use_pdl=True, tile_kn=tile_kn,
                              slots=block.slots_for(tile), split=block.split_for(tile))
    bf = block._ptr(act)
    return cute.compile(op, bf, bf, bf, bf, bf, bf, bf, bf, block._ptr(ybuf, cutlass.Float32),
                        block._ptr(sync, cutlass.Int32), block._ptr(table, cutlass.Int32), make_fake_stream())


def prepare(device, rows, eps=EPS):
    """Compile the PDL launch for `rows` at `eps` beside the shipped one (fused_mlp_block.prepare). A compile
    failure is recorded and leaves that launch on the shipped kernel."""
    if not _STATE['engaged'] or _capturing():
        return
    key = (rows, eps, device)
    if key in _COMPILED or key in _FAILED:
        return
    try:
        _COMPILED[key] = _compile(rows, device, eps)
    except Exception as error:  # the shipped launch stays; the record names the failure
        _FAILED[key] = f'compile_{type(error).__name__}'


def launch_op(rows, device, eps, owner):
    """The compiled PDL block for one fused_mlp_block.mlp_block call, or None to launch the shipped block. The
    caller launches it and records the outcome (`launched`): a launch is engaged only once it went in."""
    if not _STATE['engaged']:
        return None
    key = (rows, eps, device)
    compiled = _COMPILED.get(key)
    if compiled is None and key not in _FAILED and not _capturing():
        prepare(device, rows, eps)
        compiled = _COMPILED.get(key)
    if compiled is None:
        note(owner, False, _FAILED.get(key, f'uncompiled_rows={rows}_eps={eps:g}'))
        return None
    return compiled


def record_block(owner, variant):
    _BLOCK_KERNELS.setdefault(owner, set()).add(variant)
    note(owner, True)


def launched(owner, rows, device, eps, error=None):
    """Record mlp_block's PDL launch from launch_op: engaged when it went in (error None). A launch that raised is
    recorded as a decline and its compiled launch is dropped, so this and every later call at these rows and eps
    launch the shipped block; the caller then launches the shipped block, never raising for this setting."""
    if error is None:
        record_block(owner, 'pdl')
        return
    key = (rows, eps, device)
    _COMPILED.pop(key, None)
    _FAILED[key] = f'launch_{type(error).__name__}'
    note(owner, False, _FAILED[key])


def yield_block(owner, layer=None):
    """fused_mlp_block.mlp_block's prenorm launch (draft_trim_mlpnorm's folded layer) went in: the block stays that
    setting's prenorm variant (RULE). Records the decision when this setting engaged (a prenorm call that declines or
    raises first is not recorded: its layer falls back to the norm and the plain block, which this setting takes).
    layer names the block's layer (its gate weight's address), so a partial fold counts only the layers it folded."""
    if _STATE['engaged']:
        _YIELDED[owner] = _YIELDED.get(owner, 0) + 1
        _YIELDED_LAYERS.setdefault(owner, set()).add(layer)
    return None


def _yielded_per_round():
    """Blocks per hit round each owner left to draft_trim_mlpnorm: the distinct layers whose prenorm launch went in
    (each folded layer launches its prenorm block once per hit round: the query's in-stream layers, the decoder
    read's second layer), so a partial fold counts the layers it folded and the PDL count the rest."""
    return {owner: min(len(_YIELDED_LAYERS[owner]), SITES[owner]) for owner in SITES if _YIELDED_LAYERS.get(owner)}


# ---- the post-attention add+RMSNorm before each block -------------------------------------------------------------

def release(add_norm, *, site, triton_path, rows=None):
    """The post-attention norm for `site`: `add_norm` itself, or, with the setting engaged, the same norm with the
    PDL early release whenever `add_norm` would run the Triton `_fast_add_rms_norm_kernel` on these operands.

    triton_path says that `add_norm` is that Triton norm for qualified operands (t1's add_norm, refresh_post_norm or
    fast_add_rms_norm); rows limits the row counts to the ones its Triton branch takes (t1: 16 and 64). Every other
    call runs `add_norm`."""
    if not (_STATE['engaged'] and triton_path) or _w1():
        return add_norm
    return partial(_add_norm, fallback=add_norm, site=site, rows=None if rows is None else frozenset(rows))


def _device_ok(tensor):
    return tensor.is_cuda and _sm100(tensor.device)


def _qualified(update, residual, weight, rows):
    """The operands the Triton branch of every wrapped norm takes: BF16 [..., 4096] rows, contiguous, on one
    SM100 device, with the residual's shape and a [4096] weight (and, for t1's add_norm, 16 or 64 rows)."""
    shape = update.shape
    return (triton is not None and update.dtype == torch.bfloat16 and shape[-1] == HIDDEN
            and tuple(residual.shape) == tuple(shape) and tuple(weight.shape) == (HIDDEN,)
            and all(t.device == update.device and t.dtype == update.dtype and t.is_contiguous()
                    for t in (update, residual, weight))
            and (rows is None or (update.ndim == 2 and shape[0] in rows)) and _device_ok(update))


# The norm itself launches with PDL behind the O projection (its wait then orders its loads). The B200 gate also
# measures it launched without the attribute (fully ordered behind the O projection, still releasing the block).
NORM_LAUNCH_PDL = True


def _options(fusion, pdl=None):
    return dict(num_warps=8, launch_pdl=NORM_LAUNCH_PDL if pdl is None else pdl,
                **({} if fusion is None else dict(enable_fp_fusion=fusion)))


def _launch_norm(update, residual, weight, eps, fusion, *, compiled_only=False, pdl=None):
    """`(normalized, state)` from one `_add_norm_pdl_kernel` launch, through fused_decoder.launch_cached with the
    existing norm's options plus launch_pdl (pdl None: NORM_LAUNCH_PDL). compiled_only (inside a capture): None
    instead of compiling."""
    from . import fused_decoder
    flat = update.reshape(-1, HIDDEN)
    normalized, state = torch.empty_like(flat), torch.empty_like(flat)
    args = (flat, residual.reshape(flat.shape), weight, normalized, state, flat.shape[0], HIDDEN, eps, HIDDEN)
    options = _options(fusion, pdl)
    if compiled_only and fused_decoder._launch_key(
            _add_norm_pdl_kernel, flat.device.index, args, options) not in fused_decoder._COMPILED_LAUNCHES:
        return None
    fused_decoder.launch_cached(_add_norm_pdl_kernel, (flat.shape[0],), args, **options)
    return normalized.view(update.shape), state.view(update.shape)


def _add_norm(update, residual, weight, eps, *, fallback, site, rows):
    if not _qualified(update, residual, weight, rows):
        note(f'norm.{site}', False, 'operand')
        return fallback(update, residual, weight, eps)
    try:
        result = _launch_norm(update, residual, weight, eps, NORM_FUSION[site], compiled_only=_capturing())
    except Exception as error:  # never raise from the release: keep the existing norm
        note(f'norm.{site}', False, f'launch_{type(error).__name__}')
        return fallback(update, residual, weight, eps)
    if result is None:
        note(f'norm.{site}', False, f'uncompiled_eps={eps:g}')
        return fallback(update, residual, weight, eps)
    note(f'norm.{site}', True)
    return result


# ---- the engagement record --------------------------------------------------------------------------------------

def record_line():
    """`TRIM_ENGAGED setting=draft_mlp_pdl sites=<engaged> count=<PDL blocks per round> norms=<engaged>
    declined=<name:reason+...|none>`. A site (its MLP blocks) or norm is engaged only when every recorded decision
    engaged; one with any decline, or never reached, is listed under declined with its reasons."""
    def verdict(name):
        entry = _RECORD.get(name)
        if entry is None:
            return 'not_reached'
        if entry['declined']:
            return '+'.join(f'{reason}x{n}' for reason, n in sorted(entry['declined'].items()))
        return None

    yielded = _yielded_per_round()
    sites, norms, declined = [], [], []
    for site in SITES:
        for name, engaged_list in ((site, sites), (f'norm.{site}', norms)):
            reason = verdict(name)
            (declined.append(f'{name}:{reason}') if reason else engaged_list.append(site))
    line = (f"TRIM_ENGAGED setting=draft_mlp_pdl sites={','.join(sites) or 'none'} "
            f"count={sum(SITES[site] - yielded.get(site, 0) for site in sites)} norms={','.join(norms) or 'none'} "
            f"declined={','.join(declined) or 'none'}")
    if _BLOCK_KERNELS:
        line += ' kernels=' + ','.join(f"{site}:{'+'.join(sorted(variants))}"
                                       for site, variants in sorted(_BLOCK_KERNELS.items()))
    if yielded:  # draft_trim_mlpnorm's prenorm blocks (RULE)
        line += f" yielded={','.join(f'{site}:{n}' for site, n in yielded.items())} rule={RULE}"
    return line


def report(run_config):
    """At the end of warmup: print the engagement record once when the setting engaged at load. With the setting on
    and no fused MLP block ever qualified (configure never ran), print that decline instead."""
    if not setting_enabled(run_config) or _REPORTED:
        return None
    if not _STATE['decided']:
        _decline_load('fused_mlp_absent')
        _REPORTED.append(None)
        return None
    if not _STATE['engaged']:
        return None
    try:
        line = record_line()
    except Exception as error:  # the record never stops a read
        line = f'TRIM_ENGAGED setting=draft_mlp_pdl record_failed={type(error).__name__}'
    _REPORTED.append(line)
    write_log_line(line)
    return line


if triton is not None:
    from jetspec.engines.jetspec_plus_plus.kernels.fused_decoder import _fast_add_rms_norm_kernel

    @triton.jit
    def _gdc_launch_dependents():
        # griddepcontrol.launch_dependents: the next PDL grid (the MLP block) may launch now
        tl.inline_asm_elementwise('griddepcontrol.launch_dependents; mov.b32 $0, $1;', '=r,r',
                                  [tl.full([1], 0, tl.int32)], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _gdc_wait():
        # griddepcontrol.wait: block until the preceding grid's memory is visible (Triton 3.4's extra.cuda.gdc_wait
        # does not compile under its own semantic, so inline PTX, as kernels/qwen3_8b/verify_layer8b.py does)
        return tl.inline_asm_elementwise('griddepcontrol.wait; mov.b32 $0, $1;', '=r,r',
                                         [tl.full([1], 0, tl.int32)], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit(do_not_specialize=["rows"])
    def _add_norm_pdl_kernel(update_ptr, residual_ptr, weight_ptr, normalized_ptr, state_ptr,
                             rows, width: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
        _gdc_launch_dependents()
        # Every load and store takes its address from the wait's result (a zero the compiler cannot see), so no
        # memory access can be scheduled before the wait; the multiple_of hint keeps the pointers' alignment.
        zero = tl.multiple_of(tl.sum(_gdc_wait(), axis=0), 16)
        # the existing norm's body, operation for operation
        _fast_add_rms_norm_kernel(update_ptr + zero, residual_ptr + zero, weight_ptr + zero, normalized_ptr + zero,
                                  state_ptr + zero, rows, width, eps, BLOCK)

    # fused_decoder.launch_cached omits the row count (argument 5) from its cache key, as for the existing norm
    _add_norm_pdl_kernel._jetspec_runtime_count_indices = (5,)
