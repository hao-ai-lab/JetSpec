"""Opt-in SM100 reduced-tail fused MLP block (engine.engine_settings.draft_mlp_tail).

Default off. When enabled on capability (10, 0) with 148 SMs, replaces both the PDL and prenorm fused MLP block
launches with FusedMlpBlock (kernels/_fused_mlp_block_kernel.py):
  * seg=12 (8 partial slots) at tile 16 and seg=16 (6 partial slots) at tiles 64/128, stored row-major;
  * 8-warp (256-thread) vectorized add-RMSNorm tail with Cluster DSM exchange for split=2 (tiles 16 and 64) and
    split=1 (tile 128);
  * parallel 96-thread NK_FLAGS reset on an idle CTA;
  * K-major 256x128 weight pages for both plain and prenorm-folded layers.

Declines cleanly on non-SM100 devices, missing CuTe DSL, W1 producers, or compile/launch failures, leaving the
existing fused_mlp_block / fused_mlp_pdl / mlp_tile_kn path intact.
"""
from __future__ import annotations

import torch

from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

from . import fused_mlp_block as fmb
from . import fused_mlp_pdl as pdl
from . import mlp_tile_kn

SETTING = 'engine.engine_settings.draft_mlp_tail'
SMS = 148

_STATE = {'engaged': False, 'decided': False, 'reason': None}
_WEIGHTS = {}
_KERNELS = {}
_SCHEDULES = {}
_WORKSPACES = {}
_FAILED = {}
_SITES = set()
_REPORTED = False


def requested(run_config):
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
    return config_values(run_config).get(SETTING, '0') == '1'


def engaged():
    return _STATE['engaged']


def _failure(key, reason):
    if _REPORTED and _FAILED.get(key) != reason:
        write_log_line(f'TRIM_DECLINED setting=draft_mlp_tail reason={reason}')
    _FAILED[key] = reason


def reset():
    global _REPORTED
    _STATE.update(engaged=False, decided=False, reason=None)
    _WEIGHTS.clear()
    _KERNELS.clear()
    _SCHEDULES.clear()
    _WORKSPACES.clear()
    _FAILED.clear()
    _SITES.clear()
    _REPORTED = False


def seg_for(tile):
    return 12 if tile == 16 else 16


def split_for(tile):
    return 1 if tile == 128 else 2


def slots_for(tile):
    occ, _ = fmb.TILES[tile]
    return len(fmb.spans(fmb.PAIRS * occ, seg=seg_for(tile)))


def _sm100(device):
    device = torch.device(device)
    return (device.type == 'cuda' and torch.cuda.get_device_capability(device) == (10, 0)
            and torch.cuda.get_device_properties(device).multi_processor_count == SMS)


def _w1():
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    return kernel_enabled('draft_fuse_w1', '1')


def _cute_ready():
    try:
        import cutlass.cute as cute
    except ImportError:
        return False
    return hasattr(cute.arch, 'store_async_dsmem') and hasattr(cute.arch, 'mbarrier_init')


def configure(run_config, device):
    global _REPORTED
    if not requested(run_config):
        _STATE.update(engaged=False, decided=False, reason=None)
        return False
    if _STATE['decided']:
        return _STATE['engaged']
    if fmb._capturing():
        return False
    reason = None
    if not _sm100(device):
        reason = 'capability'
    elif _w1():
        reason = 'draft_fuse_w1'
    elif not _cute_ready():
        reason = 'cute_dsm_absent'
    _STATE['decided'] = True
    _STATE['reason'] = reason
    _REPORTED = False
    if reason is not None:
        _STATE['engaged'] = False
        write_log_line(f'TRIM_DECLINED setting=draft_mlp_tail site=load reason={reason}')
        return False
    _STATE['engaged'] = True
    return True


def _schedule(tile, device):
    key = (tile, device)
    if key not in _SCHEDULES:
        occ, cap = fmb.TILES[tile]
        pairs = fmb.PAIRS * occ
        seg = seg_for(tile)
        sched = fmb.make_schedule(pairs, seg=seg, pair_cap=cap)
        starts = {lo: idx for idx, (lo, _) in enumerate(fmb.spans(pairs, seg=seg))}
        stbl = torch.zeros((len(sched), fmb.SCHED_ROW), dtype=torch.int32)
        for q, items in enumerate(sched):
            for i, (role, _, k0, _) in enumerate(items):
                stbl[q, 1 + i] = starts[k0] if role == 1 else 0
        _SCHEDULES[key] = torch.cat([fmb.schedule_table(sched), stbl]).to(device)
    return _SCHEDULES[key]


def _workspace(tile, device, owner):
    key = (tile, device, owner)
    if key not in _WORKSPACES:
        _WORKSPACES[key] = (
            torch.empty((tile, fmb.INTER), dtype=torch.bfloat16, device=device),
            torch.zeros((tile, slots_for(tile), fmb.HIDDEN), dtype=torch.float32, device=device),
            torch.zeros(fmb.SYNC_WORDS, dtype=torch.int32, device=device),
        )
    return _WORKSPACES[key]


def _resources(tile, device, owner):
    key = (tile, device, owner)
    if key in _FAILED:
        return None
    try:
        table = _schedule(tile, device)
        workspace = _workspace(tile, device, owner)
    except Exception as error:
        _failure(key, f'allocation_{type(error).__name__}')
        return None
    return workspace, table


def prepare_weights(packed):
    if not _STATE['engaged'] or packed is None or fmb._capturing():
        return
    key = id(packed[0])
    if key in _WEIGHTS or key in _FAILED:
        return
    try:
        pages = mlp_tile_kn.packed_pages(packed)
        if pages is None:
            pages = (mlp_tile_kn.pack(packed[0]), mlp_tile_kn.pack(packed[1]), packed)
        _WEIGHTS[key] = pages
    except (RuntimeError, ValueError) as error:
        _failure(key, f'pack_{type(error).__name__}')


def _compile(rows, eps, resources, pre_eps=None, use_pdl=True):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream
    from . import _fused_mlp_block_kernel as kernel

    assert (kernel.HIDDEN, kernel.INTER, kernel.PAIRS, kernel.SCHED_ROW) == (
        fmb.HIDDEN, fmb.INTER, fmb.PAIRS, fmb.SCHED_ROW)
    tile = fmb.tile_for(rows)
    occ, _ = fmb.TILES[tile]
    (act, ybuf, sync), table = resources
    op = kernel.FusedMlpBlock(
        tile, valid=rows, occ=occ, eps=eps, pre_eps=pre_eps, tile_kn=True,
        slots=slots_for(tile), split=split_for(tile), use_pdl=use_pdl, reduced_tail=True,
    )
    bf = fmb._ptr(act)
    return cute.compile(
        op, bf, bf, bf, bf, bf, bf, bf, bf,
        fmb._ptr(ybuf, cutlass.Float32), fmb._ptr(sync, cutlass.Int32),
        fmb._ptr(table, cutlass.Int32), make_fake_stream(),
    )


def prepare_kernel(rows, device, eps, *, owner='draft', pre_eps=None):
    if not _STATE['engaged'] or fmb._capturing():
        return
    use_pdl = (pre_eps is None) and pdl.engaged()
    key = (rows, device, eps, pre_eps, use_pdl)
    if key in _FAILED:
        return
    resources = _resources(fmb.tile_for(rows), device, owner)
    if resources is not None and key not in _KERNELS:
        try:
            _KERNELS[key] = _compile(rows, eps, resources, pre_eps=pre_eps, use_pdl=use_pdl)
        except Exception as error:
            _failure(key, f'compile_{type(error).__name__}')


def can_use_tail(residual, norm_weight, owner):
    if not engaged():
        return False
    # The epilogue loads four BF16 values per ld.global.v2.u32.
    if residual.data_ptr() % 8:
        reason = 'residual_alignment'
    elif norm_weight.data_ptr() % 8:
        reason = 'norm_weight_alignment'
    else:
        return True
    key = (owner, reason)
    if key not in _FAILED:
        _FAILED[key] = reason
        write_log_line(f'TRIM_DECLINED setting=draft_mlp_tail site={owner} reason={reason}')
    return False


def launch(packed, args, rows, device, eps, owner, *, pre_eps=None):
    if not _STATE['engaged']:
        return False
    use_pdl = (pre_eps is None) and pdl.engaged()
    key = (rows, device, eps, pre_eps, use_pdl)
    weights = _WEIGHTS.get(id(packed[0]))
    kernel = _KERNELS.get(key)
    tile = fmb.tile_for(rows)
    ws_key = (tile, device, owner)
    sch_key = (tile, device)
    if weights is None or kernel is None:
        _failure((owner, rows, pre_eps), 'weights_missing' if weights is None else 'kernel_missing')
        return False
    if fmb._capturing() and (ws_key not in _WORKSPACES or sch_key not in _SCHEDULES):
        _failure((owner, rows, pre_eps), 'capture_resources_missing')
        return False
    resources = _resources(tile, device, owner)
    if resources is None:
        return False
    (act, ybuf, sync), table = resources
    try:
        import cutlass
        kernel(
            fmb._ptr(weights[0]), fmb._ptr(weights[1]),
            args[2], args[3], args[4], args[5], args[6],
            fmb._ptr(act), fmb._ptr(ybuf, cutlass.Float32),
            fmb._ptr(sync, cutlass.Int32), fmb._ptr(table, cutlass.Int32),
            args[11],
        )
    except Exception as error:
        _KERNELS.pop(key, None)
        _failure(key, f'launch_{type(error).__name__}')
        return False
    if mlp_tile_kn.packed_pages(packed) is weights:
        mlp_tile_kn.used_by_tail(owner)
    _SITES.add(owner)
    return True


def report(run_config):
    global _REPORTED
    if not requested(run_config) or _REPORTED:
        return None
    if _SITES:
        line = 'TRIM_ENGAGED setting=draft_mlp_tail sites=' + ','.join(sorted(_SITES))
        if _FAILED:
            line += ' declines=' + ','.join(sorted(set(_FAILED.values())))
    else:
        reason = next(iter(_FAILED.values()), _STATE['reason'] or ('no_tail_launch' if _STATE['engaged'] else 'fused_mlp_absent'))
        line = 'TRIM_DECLINED setting=draft_mlp_tail site=load reason=' + reason
    write_log_line(line)
    _REPORTED = True
    return line
