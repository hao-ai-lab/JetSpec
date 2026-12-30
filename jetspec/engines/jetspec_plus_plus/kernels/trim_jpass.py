"""Opt-in SM100 trim of the 8B decoder read's small launches (engine.engine_settings.draft_trim_jpass).

With draft_mlp_fused, each decoder MLP block (target layers 34 and 35, in the decoder read of A_inc and the
refresh-swap read of B1r) is one CuTe launch that already ends in an add+RMSNorm. The decoder loops throw that
norm away: they take the `deferred()` pair `(-0.0, r)`, and the next layer's input norm (or the final norm) then
runs one more launch to add -0.0 and normalize r again. With the setting on, the block normalizes with the next
layer's input-norm weight (or the final norm's) and hands back a `Ready` pair, which the next projection or the
final norm takes as is: one launch fewer per decoder layer, four per hit round.

The J passes already take the block's own norm for the next layer and the final norm under draft_mlp_fused
(draft/rows.py `_forward_fused`); with this setting on, those decisions are recorded too. At the end of warmup the
draft rank prints one `TRIM_ENGAGED` line (`engagement_line`) with the engaged sites, the launches they remove per
round, and every decline with its reason.

The block's residual r is the same one; its normalized rows round `r * inv * w` once from FP32 where the separate
norm rounds twice (class B, at most 1 BF16 ulp). It engages only when the setting is on for the 8B (hidden 4096)
on SM100 with a BF16 draft and the MLP is marked by draft_mlp_fused; whenever `mlp_block` declines (an unqualified
shape, or a capture that would need a compile), the loop keeps its existing launches.

The B200 kernel gate also measured three launch fusions of the J-pass and decoder split-KV attention (merge
folded into the partials launch; one program per KV head; the QKV glue inside the J-pass partials). Each was
slower than the launches it removed, so none is kept (see the trim_jpass board result).
"""
import torch

from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

SETTING = 'engine.engine_settings.draft_trim_jpass'
HIDDEN = 4096
# Launches each site removes per hit round when it engages. The decoder read (A_inc) and the refresh-swap read (B1r)
# are this setting's; the J passes' next-norm reuse (5 layers x J0, J1) is draft_mlp_fused's own (rows path) and is
# recorded beside them so that a silent decline there is visible too.
SITES = {'decoder_read': 2, 'refresh_read': 2}
ALSO = {'jpass_next_norm': ('draft_mlp_fused', 10)}

_STATE = {'enabled': False}
# site -> {'engaged': n, 'declined': {reason: n}}; decisions are taken eagerly and at capture, never on replay.
_RECORD = {}
_REPORTED = {'done': False}


class Ready(tuple):
    """`(normalized rows for the next layer, residual)`: the fused MLP block already applied the next norm."""


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def setting_enabled(run_config):
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
    return config_values(run_config).get(SETTING, '0') == '1'


def enabled():
    return _STATE['enabled']


def prepare(run_config, device, hidden):
    """At load, before any capture: turn the trim on for this process.

    Returns True when the setting is on, the model is the 8B (hidden 4096), the draft is plain BF16 and the
    device is SM100."""
    if not setting_enabled(run_config) or _capturing() or hidden != HIDDEN:
        return False
    device = torch.device(device)
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (10, 0):
        return False
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    if current_engine().precision_draft != 'bf16':
        return False
    _STATE['enabled'] = True
    return True


def note(site, engaged, reason=None):
    """Record one engagement decision of a site (eager or at capture)."""
    entry = _RECORD.setdefault(site, {'engaged': 0, 'declined': {}})
    if engaged:
        entry['engaged'] += 1
    else:
        reason = str(reason or 'declined').replace(' ', '_')
        if _REPORTED['done'] and reason not in entry['declined']:
            write_log_line(f'TRIM_DECLINED setting=draft_trim_jpass site={site} reason={reason}')
        entry['declined'][reason] = entry['declined'].get(reason, 0) + 1


def decline_reason(rows):
    """Why `mlp_block` returned None for a call of `rows` rows."""
    return f'mlp_block_returned_None_rows={rows}_capturing={int(_capturing())}'


def engagement_line():
    """`TRIM_ENGAGED setting=draft_trim_jpass sites=<engaged> count=<launches removed per round> declined=<...>
    also=<site>(<setting>):<launches or declined reason>`. A site is engaged only when every recorded decision
    engaged; a site with any decline, or never reached, is listed under declined with its reasons."""
    def verdict(site):
        entry = _RECORD.get(site)
        if entry is None:
            return False, 'not_reached'
        if entry['declined']:
            return False, '+'.join(f'{reason}x{n}' for reason, n in sorted(entry['declined'].items()))
        return True, None
    engaged, declined = [], []
    for site in SITES:
        ok, reason = verdict(site)
        (engaged if ok else declined).append(site if ok else f'{site}:{reason}')
    also = []
    for site, (owner, launches) in ALSO.items():
        ok, reason = verdict(site)
        also.append(f'{site}({owner}):{launches if ok else reason}')
    return (f"TRIM_ENGAGED setting=draft_trim_jpass sites={','.join(engaged) or 'none'} "
            f"count={sum(SITES[site] for site in engaged)} declined={','.join(declined) or 'none'} "
            f"also={','.join(also)}")


def report_engagement():
    """Print the engagement record once, at the end of warmup, when the setting is on."""
    if not _STATE['enabled'] or _REPORTED['done']:
        return None
    _REPORTED['done'] = True
    try:
        line = engagement_line()
    except Exception as error:  # the record never stops a read
        line = f'TRIM_ENGAGED setting=draft_trim_jpass record_failed={type(error).__name__}'
    write_log_line(line)
    return line


def finish_ready(normed, residual, mlp, following, *, site='decoder_read'):
    """The decoder MLP block with the next norm applied: a `Ready` pair, or None to keep the deferred pair.

    normed is the post-attention norm's output and residual its sum, both [..., 4096]; following is the next
    layer's input norm or the final norm (a module with `weight` and `variance_epsilon`); site names the read
    ('decoder_read' or 'refresh_read') in the engagement record."""
    if not (_STATE['enabled'] and following is not None):
        return None
    reason = precondition(normed, residual, mlp, following)
    if reason is not None:
        note(site, False, reason)
        return None
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block
    rows = normed.reshape(-1, normed.shape[-1])
    try:
        result = fused_mlp_block.mlp_block(rows, residual.reshape(rows.shape), mlp.gate_proj.weight,
                                           mlp.up_proj.weight, mlp.down_proj.weight, following.weight,
                                           following.variance_epsilon, owner='decoder')
    except Exception as error:  # never raise from a trim: keep the untrimmed launches
        note(site, False, f'mlp_block_raised_{type(error).__name__}')
        return None
    if result is None:
        note(site, False, decline_reason(rows.shape[0]))
        return None
    note(site, True)
    return Ready((result[0].view(residual.shape), result[1].view(residual.shape)))


def _on_device(tensor):
    return bool(getattr(tensor, 'is_cuda', False))


def precondition(normed, residual, mlp, following):
    """The first unmet precondition of the trimmed block, as a record reason, or None.

    Checked where the read is built (eagerly and at capture): BF16 CUDA rows of width 4096, the residual's shape,
    SM100, the MLP marked by draft_mlp_fused, a BF16 [4096] norm weight, and at capture a block compiled for this row
    count and the norm's eps (the load-time prepare compiles eps 1e-6 at rows 16, 32, 60 and 80)."""
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block
    if not getattr(mlp, '_draft_mlp_fused', False):
        return 'mlp_not_marked_by_draft_mlp_fused'
    if not _on_device(normed):
        return 'not_cuda'
    if normed.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return 'not_bf16'
    if normed.shape[-1] != HIDDEN or tuple(residual.shape) != tuple(normed.shape):
        return f'shape_{"x".join(map(str, normed.shape))}'
    if torch.cuda.get_device_capability(normed.device) != (10, 0):
        return 'not_sm100'
    weight = getattr(following, 'weight', None)
    if (not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (HIDDEN,)
            or weight.dtype != torch.bfloat16):
        return 'norm_weight'
    rows = normed.numel() // HIDDEN
    eps = following.variance_epsilon
    if _capturing() and (rows, eps, normed.device) not in fused_mlp_block._COMPILED:
        return f'not_compiled_rows={rows}_eps={eps}'
    return None


def take(pending, norm, fused):
    """`(normalized, residual)` for a norm that follows a decoder layer: the Ready pair as is, otherwise the
    existing add+RMSNorm launch of the deferred pair."""
    if isinstance(pending, Ready):
        return pending
    return fused.fast_add_rms_norm(*pending, norm.weight, norm.variance_epsilon)
