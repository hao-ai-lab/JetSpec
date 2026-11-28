"""Select the W5 stream cache writer and Q-prologue attention before capture.

`prepare` checks the load-time preconditions once (a failure prints one TRIM_DECLINED site=load line). Each adapter
query and refresh call then checks its own route (`route`: the W5 spans, rows, attention route and the graph's
device-backed cache rows) and records the decision; a call whose route does not qualify keeps the existing launches.
A batched launch that raises (`attempt`) is recorded and that call takes the existing per-layer route from there on,
never raising. `report` prints the one TRIM_ENGAGED record at the end of warmup: a site is engaged only when every
recorded decision engaged.
"""
import sys

import torch

from jetspec.engines.jetspec_plus_plus.kernels.adapter import w5_kv_cache
from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line


SETTING = 'engine.engine_settings.draft_adapter_qk_batched'
SITES = ('query', 'refresh')
# site -> {'engaged': n, 'declined': {reason: n}}; decisions are taken eagerly and at capture, never on replay
_RECORD = {}
_STATE = {'engaged': False, 'reported': False, 'layers': 0, 'spans': 0}


def _sm100(device):
    return device.type == 'cuda' and torch.cuda.get_device_capability(device) == (10, 0)


def _head_layout(plan):
    return bool(plan) and all(part[18:22] == (32, 8, 4, 128) for part in plan)


def _decline_reason(settings, head):
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled

    if w5_kv_cache.triton is None:
        return 'triton_absent'
    if current_engine().precision_draft != 'bf16' or kernel_enabled('draft_fuse_w1', '1'):
        return 'precision'
    spans = getattr(head, '_draft_w5', None)
    if not spans or not kernel_enabled('draft_fuse_w5', '1'):
        return 'w5_absent'
    routes = (('c1_fused', '2'), ('c1_rope_norm', '1'), ('c1_qk_fused', '1'),
              ('refresh_qk_fused', '1'), ('draft_fuse_skv', '1'), ('refresh_attn_lean', '1'))
    for flag, value in routes:
        if not kernel_enabled(flag, value):
            return flag
    if settings.get('engine.engine_settings.adapter_direct_attention') != '1':
        return 'adapter_direct_attention'
    plan = head._d1_lean_plan()
    if not _head_layout(plan):
        return 'head_geometry'
    device = plan[0][4].device
    if not _sm100(device):
        return 'capability'
    for part in plan:
        for weight in (part[4], part[9]):
            if (weight.device != device or weight.dtype != torch.bfloat16
                    or weight.shape != (128,) or not weight.is_contiguous()):
                return 'head_norm_weight'
    for first, span in spans.items():
        if any(part[10] != plan[first][10] for part in plan[first:span.stop]):
            return 'stream_k_eps'
    return None


def prepare(run_config, head):
    """Record the load-time decision once, before any query or refresh captures."""
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values

    settings = config_values(run_config)
    _RECORD.clear()
    _STATE.update(engaged=False, reported=False, layers=0, spans=0)
    if settings.get(SETTING, '0') != '1':
        return
    reason = _decline_reason(settings, head)
    head._draft_adapter_qk_batched = reason is None
    if reason is None:  # the TRIM_ENGAGED record follows the loops' own route checks (report)
        _STATE.update(engaged=True, layers=len(head._d1_lean_plan()), spans=len(head._draft_w5))
    else:
        write_log_line(f'TRIM_DECLINED setting=draft_adapter_qk_batched site=load reason={reason}')


def note(site, engaged, reason=None):
    entry = _RECORD.setdefault(site, {'engaged': 0, 'declined': {}})
    if engaged:
        entry['engaged'] += 1
    else:
        reason = str(reason or 'declined').replace(' ', '_')
        if _STATE['reported'] and reason not in entry['declined']:
            write_log_line(f'TRIM_DECLINED setting=draft_adapter_qk_batched site={site} reason={reason}')
        entry['declined'][reason] = entry['declined'].get(reason, 0) + 1


def route(site, head, reason):
    """This module when the loop call at `site` takes the batched route, else None. Only a head engaged at load
    records the decision: `reason` None engages, any other value is the first unmet route check of this call."""
    if not getattr(head, '_draft_adapter_qk_batched', False):
        return None
    note(site, reason is None, reason)
    return sys.modules[__name__] if reason is None else None


def query_decline(head, source, rows, start, *, w5, qk_fused, rope_norm, flash_plan, attention, append,
                  fuse_append_cache):
    """The adapter query's first unmet route check, or None (the loop's existing launches otherwise)."""
    if w5 is None:
        return 'w5_off'
    if rows != 16:
        return 'rows_%d' % rows
    if not (qk_fused and rope_norm):
        return 'qk_route'
    if flash_plan is not None:
        return 'flashinfer'
    if not attention:
        return 'attention_route'
    if append is not None and not fuse_append_cache:
        return 'append_unfused'
    return cache_decline(head, source, rows, start)


def refresh_decline(head, source, rows, start, *, w5, qk_fused, direct):
    """The adapter refresh's first unmet route check, or None."""
    if w5 is None:
        return 'w5_off'
    if rows != 64:
        return 'rows_%d' % rows
    if not qk_fused:
        return 'qk_route'
    if not direct:
        return 'attention_route'
    return cache_decline(head, source, rows, start)


def attempt(site, call):
    """(True, call()) when the batched launch went in, else (False, None): the raise is recorded, and the caller
    takes the existing route for this layer and the rest of its loop call."""
    try:
        return True, call()
    except Exception as error:  # a measured round falls back; it never raises
        note(site, False, 'launch_raised_' + type(error).__name__)
        return False, None


def report_line():
    """`TRIM_ENGAGED setting=draft_adapter_qk_batched sites=query:<n>,refresh:<n> count=<launches removed per
    round> qk_per_loop=<layers> kv_per_loop=<spans>[ declined=<site>:<reason>xN+...]`, or None when the setting
    did not engage at load. A site is engaged only when every recorded decision engaged."""
    if not _STATE['engaged']:
        return None
    saved = _STATE['layers'] - _STATE['spans']
    engaged, declined = [], []
    for site in SITES:
        entry = _RECORD.get(site)
        if entry is None:
            declined.append(site + ':not_reached')
        elif entry['declined']:
            declined.append(site + ':' + '+'.join('%sx%d' % item for item in sorted(entry['declined'].items())))
        else:
            engaged.append(site)
    sites = ','.join(f'{site}:{saved}' for site in engaged) or 'none'
    line = (f"TRIM_ENGAGED setting=draft_adapter_qk_batched sites={sites} count={saved * len(engaged)} "
            f"qk_per_loop={_STATE['layers']} kv_per_loop={_STATE['spans']}")
    if declined:
        line += ' declined=' + ','.join(declined)
    return line


def report(run_config):
    """At the end of warmup: print the engagement record once when the setting engaged at load."""
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values

    if config_values(run_config).get(SETTING, '0') != '1' or _STATE['reported'] or not _STATE['engaged']:
        return None
    _STATE['reported'] = True
    line = report_line()
    write_log_line(line)
    return line


def supports_cache(head, source, rows, start):
    """The graph must carry the fused2 cache and a device-backed row offset."""
    return cache_decline(head, source, rows, start) is None


def cache_decline(head, source, rows, start):
    """'host_positions' without a device-backed row offset, 'cache_layout' without the fused2 cache, or None."""
    if start is None:
        return 'host_positions'
    key = getattr(head, '_c1_fast_key_cache', None)
    value = getattr(head, '_c1_fast_value_cache', None)
    weights = getattr(head, '_c1_fast_k_norm', None)
    ok = (key is not None and value is not None and key.ndim == 5
          and key.shape[1] == 1 and key.shape[-1] == 128 and source.shape[-1] == 4096
          and value.shape == key.shape and key.is_contiguous() and value.is_contiguous()
          and key.device == value.device == source.device
          and key.dtype == value.dtype == source.dtype == torch.bfloat16
          and weights is not None and weights.shape == (key.shape[0], 128)
          and weights.device == source.device and weights.dtype == source.dtype and weights.is_contiguous()
          and start.numel() >= 1 and start.ndim <= 1
          and start.dtype == torch.long and start.device == source.device
          and start.is_contiguous() and rows <= key.shape[-2])
    return None if ok else 'cache_layout'


def write_cache(head, first, stop, pieces, cos, sin, start, rows, eps, *, positions=None, append=None):
    """The first K and V pieces are views of the packed GEMM for the entire stream."""
    append_slots, append_positions = (None, None) if append is None else append[3:5]
    w5_kv_cache.write(pieces[1], pieces[2], head._c1_fast_k_norm[first:stop],
                      cos, sin, head._c1_fast_key_cache[first:stop],
                      head._c1_fast_value_cache[first:stop], start, rows=rows, eps=eps,
                      positions=positions, append_slots=append_slots, append_positions=append_positions)


def _query_view(projected, heads):
    from jetspec.engines.jetspec_plus_plus.kernels.fused_decoder import query_output

    rows = projected.shape[0]
    q = projected.view(1, rows, heads, 128).transpose(1, 2)
    return q, query_output(projected, heads, rows, 128)


def query(projected, heads, weight, cos, sin, eps, k, v, scale, *, mask, length, positions):
    from jetspec.engines.jetspec_plus_plus.kernels.draft_splitkv import attend

    q, out = _query_view(projected, heads)
    return attend(q, k, v, scale, mode='dense' if length is None else 'c1', mask=mask, length=length,
                  out=out, q_rope=(weight, cos, sin, positions, eps))


def refresh(projected, heads, weight, cos, sin, eps, k, v, scale, meta):
    from jetspec.engines.jetspec_plus_plus.kernels.adapter.adapter_attention_fused import _cuda

    q, out = _query_view(projected, heads)
    length, *visibility = meta
    return _cuda(q, k, v, scale, length=length, refresh=visibility, out=out,
                 q_rope=(weight, cos, sin, None, eps))
