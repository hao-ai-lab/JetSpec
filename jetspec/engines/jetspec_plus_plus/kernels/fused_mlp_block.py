"""Opt-in SM100 fused BF16 MLP block for the 8B draft (engine.engine_settings.draft_mlp_fused).

One persistent CuTe DSL launch replaces a draft layer's gate-up GEMM, SiLU-mul, down GEMM, residual add and the
following RMSNorm (kernels/_fused_mlp_block_kernel.py). It returns the same pair a caller's next add+norm would
produce, `(rmsnorm(residual + mlp(x)) * norm_weight, residual + mlp(x))`, with the down projection's FP32 split-K
partials stored one per slot and summed in slot order before the one BF16 rounding of the residual: the sum does not
depend on the order in which the partials are produced, so every launch on the same inputs gives the same bits (an
eager step and its CUDA graph replay included). Draft rounding can differ from the separate kernels; the target's verification keeps the
output tokens lossless.

Qualified only on capability (10, 0) with 148 SMs, BF16, hidden 4096, intermediate 12288 and the row counts in
ROWS. Every other case, and every call that would first need packing or compilation inside a CUDA graph capture,
returns None so the caller keeps its existing operations. The kernel holds the grid-wide ordering point inside one
launch, so it assumes its CTAs become resident without waiting on another spinning kernel.

Memory: the packed gate/up copy adds 2 * 12288 * 4096 * 2 bytes (201.3 MB) per distinct layer. The caller's
unpacked weights stay in place for the fallback paths.
"""
from __future__ import annotations

import os

import torch

HIDDEN = 4096
INTER = 12288
PAIR_M = 256
GU_K_TILES = HIDDEN // 128
D_K_TILES = INTER // 128
PAIRS = 74
SMS = 2 * PAIRS
MAX_ITEMS = 8
SCHED_ROW = 1 + 4 * MAX_ITEMS
SYNC_WORDS = 256
EPS = 1e-6
SETTING = 'engine.engine_settings.draft_mlp_fused'
# PDL and tail use the same resident grid. Tiled weights use PDL, and the
# three trims require the fused block to produce their next norm.
_GRID_SETTINGS = (
    'draft_mlp_fused', 'draft_mlp_pdl', 'draft_mlp_tail', 'draft_mlp_tile_kn',
    'draft_trim_adapter', 'draft_trim_jpass', 'draft_trim_mlpnorm',
)
# The served 8B J1-R1 draft's row counts, each measured on B200 in the public gate: 16 (tile 16, 2 CTAs/SM),
# 32, 60 and 64 (tile 64, 1 CTA/SM) and 80 (tile 128). Rows below the tile are zero-filled by the x TMA.
ROWS = frozenset({16, 32, 60, 64, 80})
# Per tile: CTAs per SM and the per-pair stream cap (MB/us) of the schedule model.
TILES = {16: (2, 0.09), 64: (1, 0.116), 128: (1, 0.116)}

_PACKED = {}
_COMPILED = {}
_SCHEDULES = {}
_WORKSPACES = {}
_ONES = {}
_ZEROS = {}
_LAUNCHES = set()


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def setting_enabled(run_config):
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
    return config_values(run_config).get(SETTING, '0') == '1'


def require_placement(run_config, *, engine):
    """The whole MLP grid must be able to run alongside pair transport."""
    if not setting_enabled(run_config):
        return
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import get_profile

    settings = run_config.engine.engine_settings
    hardware = run_config.hardware.hardware_settings
    if 'pair_outcome_push' not in get_profile(engine.profile).transport:
        raise ValueError('draft_mlp_fused=1 requires pair_outcome_push=1 to avoid a spinning NCCL receive')
    if settings.pair_outcome_push_check == '1':
        raise ValueError('draft_mlp_fused=1 requires pair_outcome_push_check=0 to avoid a shadow NCCL receive')
    if (hardware.rank_device_map != '0,1' or hardware.shared_gpu_dist or hardware.draft_split
            or hardware.mps_draft_active_thread_percentage or os.environ.get('CUDA_MPS_PIPE_DIRECTORY')
            or os.environ.get('CUDA_MPS_LOG_DIRECTORY')):
        raise ValueError('draft_mlp_fused=1 requires a dedicated draft GPU (SSD_RANK_DEVICE_MAP=0,1, no MPS)')


def site_enabled(run_config):
    """The setting is on and the draft projections are plain BF16 (no quantized draft precision)."""
    if not setting_enabled(run_config):
        return False
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    return current_engine().precision_draft == 'bf16'


def tile_for(rows):
    return 16 if rows <= 16 else 64 if rows <= 64 else 128


def _device_decline(device):
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (10, 0):
        return 'capability'
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return f'sm_count_{sms}_requires_{SMS}' if sms != SMS else None


def qualify_device(run_config, device):
    """Decline requested grid settings before the draft rank loads or captures kernels."""
    from jetspec.engines.jetspec_plus_plus.draft.config import with_settings
    from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

    settings = run_config.engine.engine_settings
    enabled = [name for name in _GRID_SETTINGS if settings.get(name) == '1']
    if not enabled or (reason := _device_decline(device)) is None:
        return run_config
    for name in enabled:
        write_log_line(f'TRIM_DECLINED setting={name} site=load reason={reason}')
    return with_settings(run_config, {f'engine.engine_settings.{name}': '0' for name in enabled})


def supports(x, gate_w, up_w, down_w, *, rows=None):
    """The shapes, dtype and device the fused block is qualified for."""
    rows = x.shape[0] if rows is None else rows
    tensors = (x, gate_w, up_w, down_w)
    if not (rows in ROWS and x.ndim == 2 and x.shape[1] == HIDDEN
            and tuple(gate_w.shape) == (INTER, HIDDEN) and tuple(up_w.shape) == (INTER, HIDDEN)
            and tuple(down_w.shape) == (HIDDEN, INTER)
            and all(t.is_cuda and t.dtype == torch.bfloat16 and t.device == x.device for t in tensors)):
        return False
    if _device_decline(x.device) is not None:
        return False
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False
    return True


def pack_gate_up(gate_w, up_w):
    """Rows 128g + 32q + 16h + j hold gate (h = 0) or up (h = 1) of I-column 64g + 16q + j."""
    inter, width = gate_w.shape
    gate = gate_w.reshape(inter // 64, 4, 16, width)
    up = up_w.reshape(inter // 64, 4, 16, width)
    return torch.stack([gate, up], dim=2).reshape(2 * inter, width).contiguous()


def packed_weights(gate_w, up_w, down_w, gamma=None):
    """One packed gate/up copy per distinct layer, shared by every call site that reads that layer.

    gamma (the layer's post-attention norm weight, prenorm callers only) is folded into a separate copy:
    gate and up rows times gamma along the hidden axis, each product rounded once from FP32 to BF16."""
    key = (gate_w.data_ptr(), up_w.data_ptr(), down_w.data_ptr(), gate_w.device)
    if gamma is not None:
        key += (gamma.data_ptr(),)
    entry = _PACKED.get(key)
    if entry is None:
        if _capturing():
            return None
        if gamma is None:
            packed = pack_gate_up(gate_w, up_w)
        else:
            scale = gamma.float()
            packed = pack_gate_up((gate_w.float() * scale).to(gate_w.dtype), (up_w.float() * scale).to(up_w.dtype))
        entry = (packed, down_w.contiguous(), (gate_w, up_w, down_w) if gamma is None else (gate_w, up_w, down_w, gamma))
        _PACKED[key] = entry
        from . import fused_mlp_tail
        if gamma is None and fused_mlp_tail.engaged():
            from . import mlp_tile_kn
            mlp_tile_kn.prepare_weights(entry)
        fused_mlp_tail.prepare_weights(entry)
    return entry


def prenorm_missing(u, gate_w, up_w, down_w, gamma, pre_eps, *, owner, norm_weight=None, eps=EPS):
    """Why the prenorm call on `u` would decline, checked before its caller writes s over u, or None.

    The caller (kernels/adapter/trim_mlpnorm.py) writes s = u + o over u in place and then launches
    `mlp_block(s, s, gate_w, up_w, down_w, norm_weight, eps, owner=owner, pre=(gamma, pre_eps))`, directly or
    through `deferred`. Every check either call makes on s is made here on u (the same tensor), so a call that
    passes cannot decline after the GEMM: the operands and their 16-byte alignment, the norm weight, the folded
    gate/up copy packed at load (draft_trim_mlpnorm's prepare) and, inside a capture, the prenorm launch for these
    rows, eps and pre_eps, the owner's workspace and the deferred pair's zero rows."""
    if not (isinstance(pre_eps, float) and pre_eps > 0) or tuple(gamma.shape) != (HIDDEN,) \
            or gamma.dtype != torch.bfloat16 or gamma.device != gate_w.device:
        return 'post_norm_weight_or_eps'
    reason = _decline(u, u, gate_w, up_w, down_w, norm_weight, eps, owner, None, (gamma, pre_eps))
    if reason is not None:
        return reason
    key = (gate_w.data_ptr(), up_w.data_ptr(), down_w.data_ptr(), gate_w.device, gamma.data_ptr())
    if key not in _PACKED:
        return 'folded_weights_not_packed'
    if norm_weight is None and (u.shape[0], u.device) not in _ZEROS and (_capturing() or not u.is_cuda):
        return 'deferred_zeros_missing'
    return None


def packed_bytes():
    return sum(entry[0].numel() * entry[0].element_size() for entry in _PACKED.values())


def make_schedule(pairs, *, seg=8, hbm=6.7, pair_cap=0.116, release_us=2.5, dt=0.05):
    """Per-pair work items (role, tile, k0, nk) from a fluid timing model.

    Every pair starts on a gate-up slab (256 packed Wgu rows over all 32 K tiles); the remaining slabs go second to
    the first pairs. Down work is cut into segments (one 256-column tile of y, at most `seg` contiguous act K tiles,
    never straddling the wave boundary) and handed, in readiness order, to whichever pair frees up first: rate per
    streaming pair = min(pair_cap, hbm / streaming pairs) in MB/us, and an act K tile is ready `release_us` after its
    gate-up slab finishes. The greedy result becomes the static table."""
    n_gu = 2 * INTER // PAIR_M
    gu_mb = 2 * GU_K_TILES * 32 / 1024.0
    unit_mb = 2 * 32 / 1024.0
    first = list(range(min(pairs, n_gu)))
    second = list(range(len(first), n_gu))
    lists = [[(0, q, 0, GU_K_TILES)] if q < len(first) else [] for q in range(pairs)]
    for j, p in enumerate(second):
        lists[j].append((0, p, 0, GU_K_TILES))

    segs = [(t, a, b - a) for (a, b) in spans(pairs, seg) for t in range(HIDDEN // PAIR_M)]
    queue = [list(items) for items in lists]
    remaining = [gu_mb] * pairs
    current = [queue[q].pop(0) if queue[q] else None for q in range(pairs)]
    done_gu = {}
    t = 0.0
    nxt = 0

    def ready_at(item):
        return max(done_gu.get(k, float('inf')) for k in range(item[2], item[2] + item[3])) + release_us
    finished = [False] * pairs
    while not all(finished):
        streaming = [q for q in range(pairs) if current[q] is not None
                     and (current[q][0] == 0 or ready_at(current[q]) <= t)]
        rate = min(pair_cap, hbm / max(1, len(streaming)))
        for q in streaming:
            remaining[q] -= rate * dt
        t += dt
        for q in range(pairs):
            if current[q] is not None and remaining[q] <= 0:
                if current[q][0] == 0:
                    done_gu[current[q][1]] = t
                current[q] = None
            if current[q] is None and not finished[q]:
                if queue[q]:
                    current[q] = queue[q].pop(0)
                    remaining[q] = gu_mb
                elif nxt < len(segs):
                    item = (1,) + segs[nxt]
                    nxt += 1
                    lists[q].append(item)
                    current[q] = item
                    remaining[q] = unit_mb * item[3]
                else:
                    finished[q] = True
        if t > 400:
            raise RuntimeError('fused MLP schedule model did not finish')
    if max(len(items) for items in lists) > MAX_ITEMS:
        raise RuntimeError('fused MLP schedule exceeds the table width')
    return lists


def spans(pairs, seg=8):
    """The K-segment spans of the down projection (make_schedule): at most `seg` contiguous act K tiles each, never
    straddling the gate-up wave boundary. Every y column tile is cut the same way, one partial slot per span."""
    n_gu = 2 * INTER // PAIR_M
    wave = min(pairs, n_gu)

    def blocks(lo, hi):
        n = max(1, round((hi - lo) / seg))
        return [(lo + (hi - lo) * i // n, lo + (hi - lo) * (i + 1) // n) for i in range(n)]
    return blocks(0, wave) + (blocks(wave, n_gu) if wave < n_gu else [])


def slot_table(schedule, pairs):
    """Per pair, the partial slot of each item (the index of its K span; 0 for gate-up items), as schedule_table's
    rows: entry 1 + i of row q is item i's slot."""
    starts = {lo: index for index, (lo, _) in enumerate(spans(pairs))}
    table = torch.zeros((len(schedule), SCHED_ROW), dtype=torch.int32)
    for q, items in enumerate(schedule):
        for i, (role, _, k0, _) in enumerate(items):
            table[q, 1 + i] = starts[k0] if role == 1 else 0
    return table


def slots_for(tile):
    return len(spans(PAIRS * TILES[tile][0]))


SPLIT_CAP = 4


def split_for(tile):
    """CTAs per row in the tail's slot reduction: the largest power of two that fits the grid, at most SPLIT_CAP.

    Measured on B200 (base block, added us per block): 16 rows split 1 / 4 / 16 cost 2.46 /
    1.15 / 2.11 (more CTAs per row spend more on the per-row exchange than they save in slot reads); 64 rows split 1 /
    2 cost 2.71 / 2.36 (the grid holds no more)."""
    split = 1
    while split < SPLIT_CAP and tile * split * 2 <= PAIRS * 2 * TILES[tile][0]:
        split *= 2
    return split


def schedule_table(schedule):
    table = torch.zeros((len(schedule), SCHED_ROW), dtype=torch.int32)
    for q, items in enumerate(schedule):
        table[q, 0] = len(items)
        for i, item in enumerate(items):
            table[q, 1 + 4 * i: 5 + 4 * i] = torch.tensor(item, dtype=torch.int32)
    return table


def _schedule(tile, device):
    """The launch table: schedule_table's rows (one per pair), then slot_table's rows."""
    key = (tile, device)
    if key not in _SCHEDULES:
        occ, cap = TILES[tile]
        schedule = make_schedule(PAIRS * occ, pair_cap=cap)
        _SCHEDULES[key] = torch.cat([schedule_table(schedule), slot_table(schedule, PAIRS * occ)]).to(device)
    return _SCHEDULES[key]


def _workspace(tile, device, owner):
    """act, y and the sync words are reused by consecutive launches on one stream; owners never share them. y is the
    kernel's split-K partials, one FP32 slot per K span plus a spare one for the tail (slots_for + 1), each written
    by every launch."""
    key = (tile, device, owner)
    if key not in _WORKSPACES:
        _WORKSPACES[key] = (torch.empty((tile, INTER), dtype=torch.bfloat16, device=device),
                            torch.zeros((slots_for(tile) + 1, tile, HIDDEN), dtype=torch.float32, device=device),
                            torch.zeros(SYNC_WORDS, dtype=torch.int32, device=device))
    return _WORKSPACES[key]


def _ptr(tensor, dtype=None):
    import cutlass
    from cutlass.cute.runtime import make_ptr
    return make_ptr(cutlass.BFloat16 if dtype is None else dtype, tensor.data_ptr(),
                    cutlass.AddressSpace.gmem, assumed_align=16)


def _compiled(rows, device, eps, pre_eps=None):
    tile = tile_for(rows)
    key = (rows, eps, device) if pre_eps is None else (rows, eps, device, pre_eps)
    if key not in _COMPILED:
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_fake_stream
        from . import _fused_mlp_block_kernel as kernel
        assert (kernel.HIDDEN, kernel.INTER, kernel.PAIRS, kernel.SCHED_ROW) == (HIDDEN, INTER, PAIRS, SCHED_ROW)
        occ, _ = TILES[tile]
        act, ybuf, sync = _workspace(tile, device, '_compile')
        table = _schedule(tile, device)
        op = kernel.FusedMlpBlock(tile, valid=rows, occ=occ, eps=eps, pre_eps=pre_eps, slots=slots_for(tile),
                                  split=split_for(tile))
        bf = _ptr(act)
        _COMPILED[key] = cute.compile(op, bf, bf, bf, bf, bf, bf, bf, bf, _ptr(ybuf, cutlass.Float32),
                                      _ptr(sync, cutlass.Int32), _ptr(table, cutlass.Int32), make_fake_stream())
    return _COMPILED[key]


def prepare(device, rows, eps=EPS, *, owner='draft', pre_eps=None):
    """Compile the launch for `rows` (the prenorm variant when pre_eps is given) and allocate the owner's
    workspace before capture."""
    if not _capturing():
        _compiled(rows, device, eps, pre_eps)
        if pre_eps is None:  # draft_mlp_pdl: its PDL launch beside this one (it has no prenorm variant)
            from . import fused_mlp_pdl
            fused_mlp_pdl.prepare(device, rows, eps)
            from . import mlp_tile_kn
            mlp_tile_kn.prepare_kernel(rows, device, eps)
        from . import fused_mlp_tail
        fused_mlp_tail.prepare_kernel(rows, device, eps, owner=owner, pre_eps=pre_eps)
        _workspace(tile_for(rows), device, owner)
        _ones(device)
        _zeros(rows, device)


def _report_decline(owner, reason):
    from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line
    write_log_line(f'TRIM_DECLINED setting=draft_mlp_fused site={owner} reason={reason}')


def report(run_config):
    from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line
    if setting_enabled(run_config):
        if _LAUNCHES:
            variants = ','.join(f'{owner}:{variant}' for owner, variant in sorted(_LAUNCHES))
            write_log_line(f'TRIM_ENGAGED setting=draft_mlp_fused kernels={variants}')
        else:
            _report_decline('load', 'no_launch')
    _LAUNCHES.clear()


def prepare_layers(run_config, mlps, rows, *, owner):
    """At load, before any capture: pack every layer's gate/up and compile the qualified launches of one site.

    mlps are modules with bias-free gate_proj, up_proj and down_proj. Returns True when the site runs the fused
    block (the setting is on and the layers and device qualify at one of `rows` at least); the caller then marks
    its modules. Otherwise nothing is packed or compiled."""
    if not setting_enabled(run_config):
        return False
    if not mlps or not site_enabled(run_config) or _capturing():
        _report_decline(owner, 'layers_precision_or_capture')
        return False
    names = ('gate_proj', 'up_proj', 'down_proj')
    if not all(isinstance(getattr(getattr(m, name, None), 'weight', None), torch.Tensor)
               and getattr(getattr(m, name), 'bias', None) is None for m in mlps for name in names):
        _report_decline(owner, 'projections')
        return False
    first = mlps[0]
    weights = (first.gate_proj.weight, first.up_proj.weight, first.down_proj.weight)
    qualified = [m for m in sorted(set(rows))
                 if supports(torch.empty((m, HIDDEN), dtype=weights[0].dtype, device=weights[0].device), *weights)]
    if not qualified or not all(
            supports(torch.empty((qualified[0], HIDDEN), dtype=m.gate_proj.weight.dtype,
                                 device=weights[0].device),
                     m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight) for m in mlps):
        _report_decline(owner, 'operands')
        return False
    from . import fused_mlp_pdl, fused_mlp_tail, mlp_tile_kn
    fused_mlp_pdl.configure(run_config, weights[0].device)
    mlp_tile_kn.configure(run_config)
    fused_mlp_tail.configure(run_config, weights[0].device)
    for m in mlps:
        packed = packed_weights(m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight)
        mlp_tile_kn.prepare_weights(packed)
        fused_mlp_tail.prepare_weights(packed)
    for m in qualified:
        for name in ((owner,) if isinstance(owner, str) else owner):
            prepare(weights[0].device, m, owner=name)
    return True


def _zeros(rows, device):
    key = (rows, device)
    if key not in _ZEROS:
        _ZEROS[key] = torch.full((rows, HIDDEN), -0.0, dtype=torch.bfloat16, device=device)
    return _ZEROS[key]


def _ones(device):
    if device not in _ONES:
        _ONES[device] = torch.ones(HIDDEN, dtype=torch.bfloat16, device=device)
    return _ONES[device]


def mlp_block(x, residual, gate_w, up_w, down_w, norm_weight=None, eps=EPS, *, owner='draft', out=None,
              pre=None):
    """`(rmsnorm(residual + mlp(x)) * norm_weight, residual + mlp(x))` in one launch, or None when unqualified.

    x and residual are contiguous [rows, 4096] BF16. Without norm_weight the first output is normalized with unit
    weights. Both outputs are new tensors, unless out (a contiguous [rows, 4096] BF16 tensor, which may be a row
    slice of a larger buffer) receives the first. Packing and compilation happen on the first eager call (or
    prepare()); inside a capture that would need either, the call returns None.

    pre = (post_weight, post_eps) is the prenorm form (draft_trim_mlpnorm): x is the raw residual s (residual is
    s too) and the block itself applies the post-attention norm, mlp(rmsnorm(s) * post_weight), through gate/up
    weights packed with post_weight folded in and a per-row inverse RMS at the gate-up epilogue."""
    reason = _decline(x, residual, gate_w, up_w, down_w, norm_weight, eps, owner, out, pre)
    if reason is not None:
        _report_decline(owner, reason)
        return None
    rows = x.shape[0]
    device = x.device
    gamma, pre_eps = (None, None) if pre is None else pre
    packed = packed_weights(gate_w, up_w, down_w, gamma)
    if packed is None:
        _report_decline(owner, 'weights_not_packed')
        return None
    from . import fused_mlp_pdl  # PDL variant when draft_mlp_pdl is engaged and compiled
    from . import fused_mlp_tail
    import cutlass
    from cuda.bindings import driver
    tile = tile_for(rows)
    act, ybuf, sync = _workspace(tile, device, owner)
    table = _schedule(tile, device)
    x = x.contiguous()
    residual = residual.contiguous()
    weight = _ones(device) if norm_weight is None else norm_weight.contiguous()
    use_tail = fused_mlp_tail.can_use_tail(residual, weight, owner)
    out = torch.empty_like(x) if out is None else out
    new_residual = torch.empty_like(x)
    args = (_ptr(packed[0]), _ptr(packed[1]), _ptr(x), _ptr(residual), _ptr(weight), _ptr(out),
            _ptr(new_residual), _ptr(act), _ptr(ybuf, cutlass.Float32), _ptr(sync, cutlass.Int32),
            _ptr(table, cutlass.Int32), driver.CUstream(torch.cuda.current_stream(device).cuda_stream))
    if use_tail and fused_mlp_tail.launch(packed, args, rows, device, eps, owner, pre_eps=pre_eps):
        _LAUNCHES.add((owner, 'tail' if pre is None else 'tail_prenorm'))
        if pre is None and fused_mlp_pdl.engaged():
            fused_mlp_pdl.record_block(owner, 'tail')
    else:
        pdl_op = fused_mlp_pdl.launch_op(rows, device, eps, owner) if pre is None else None
        if pdl_op is not None:
            from . import mlp_tile_kn
            if mlp_tile_kn.launch(packed, args, rows, device, eps, owner):
                _LAUNCHES.add((owner, 'tile_kn'))
                fused_mlp_pdl.record_block(owner, 'tile_kn')
                return out, new_residual
            try:
                pdl_op(*args)
            except Exception as error:
                fused_mlp_pdl.launched(owner, rows, device, eps, error)
            else:
                _LAUNCHES.add((owner, 'pdl'))
                fused_mlp_pdl.launched(owner, rows, device, eps)
                return out, new_residual
        _compiled(rows, device, eps, pre_eps)(*args)
        _LAUNCHES.add((owner, 'base' if pre is None else 'base_prenorm'))
    if pre is not None:
        fused_mlp_pdl.yield_block(owner, gate_w.data_ptr())  # recorded once the prenorm launch is in
    return out, new_residual


def _decline(x, residual, gate_w, up_w, down_w, norm_weight, eps, owner, out, pre):
    """Why mlp_block would return None for these operands before packing, or None (prenorm_missing makes the
    same checks for the prenorm call before its caller writes over u)."""
    rows = x.shape[0]
    if not (supports(x, gate_w, up_w, down_w) and tuple(residual.shape) == tuple(x.shape)
            and residual.dtype == torch.bfloat16 and residual.device == x.device):
        return 'operands'
    if pre is not None:
        gamma = pre[0]
        if (tuple(gamma.shape) != (HIDDEN,) or gamma.dtype != torch.bfloat16 or gamma.device != x.device
                or not x.is_contiguous() or x.data_ptr() % 16
                or residual.data_ptr() != x.data_ptr()):  # the kernel reads s through res
            return 'prenorm_operands'
    if out is not None and (tuple(out.shape) != tuple(x.shape) or out.dtype != torch.bfloat16
                            or out.device != x.device or not out.is_contiguous() or out.data_ptr() % 16):
        return 'out'
    if norm_weight is not None and (tuple(norm_weight.shape) != (HIDDEN,) or norm_weight.dtype != torch.bfloat16):
        return 'norm_weight'
    device = x.device
    key = (rows, eps, device) if pre is None else (rows, eps, device, pre[1])
    if _capturing():
        if key not in _COMPILED:
            return ('not_compiled' if pre is None else 'prenorm_not_compiled') + '_rows_%d_eps_%g' % (rows, eps)
        if (tile_for(rows), device, owner) not in _WORKSPACES:
            return 'workspace_missing'
        if norm_weight is None and device not in _ONES:
            return 'ones_missing'
    return None


def deferred(x, residual, gate_w, up_w, down_w, *, owner, pre=None):
    """The `(update, residual)` pair of a deferred residual add, or None when unqualified.

    For callers whose next operation only sums the pair (the following add+norm, the stream finish): the pair is
    `(-0.0 rows, residual + mlp(x))`, so that BF16 sum is the fused block's residual bit for bit. The zero rows are
    shared and read-only. pre as in mlp_block."""
    rows = x.reshape(-1, x.shape[-1])
    zeros = _ZEROS.get((rows.shape[0], x.device))
    if zeros is None:
        if _capturing() or not x.is_cuda:
            return None
        zeros = _zeros(rows.shape[0], x.device)
    result = mlp_block(rows, residual.reshape(rows.shape), gate_w, up_w, down_w, owner=owner,
                       **({} if pre is None else {'pre': pre}))
    if result is None:
        return None
    return zeros.view(residual.shape), result[1].view(residual.shape)
