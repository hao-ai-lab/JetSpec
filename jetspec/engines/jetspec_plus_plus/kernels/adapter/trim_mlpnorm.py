"""Opt-in SM100 fold of the adapter's post-attention add+RMSNorm into the fused MLP block
(engine.engine_settings.draft_trim_mlpnorm).

With draft_mlp_fused, each adapter layer ends in O-projection GEMM -> add+RMSNorm launch -> fused MLP block. Here
the add+RMSNorm launch goes away:

- the O-projection GEMM adds the residual itself (beta = 1, `u.addmm_(attended, o_w.T)`), so s = u + o comes out of
  one launch, rounded once from the FP32 accumulator;
- the fused MLP block takes the raw s (kernels/fused_mlp_block.mlp_block's `pre` form): the post-attention norm
  weight is folded into its packed gate/up weights at load, and the per-row inverse RMS of s scales the gate-up
  accumulator before SiLU. The block still returns s + mlp(...) as the next residual.

The GEMM writes s over u in place, so the fold engages only on layers whose u is the previous layer's own residual
inside one stream (not a stream's first layer, whose u the loop keeps as the stream input and output): the 8B
adapter's extra_stream_layers, 7 of 12 per pass. Draft rounding is class B (s rounds once, and the folded weights
round W * gamma once); the target's verification keeps the output tokens lossless. Every helper returns None off
its qualified case (capability (10, 0), BF16, width 4096, the layers prepared at load, and rows 16: the adapter
query), and the loop keeps its existing launches.

Rows 64 (the adapter refresh) stay on the existing path: on B200 the prenorm block costs 3.9 us more per call at
64 rows (every CTA reads all 64 rows of s from L2 for its inverse RMS, 512 KB per CTA), more than the removed
launch saves, so refresh uses the existing post-attention norm.

The decoder read (models/decoder_head.py, the two target layers of the chain's decoder) takes the same fold on its
second layer, whose residual is the first layer's own MLP-block output: 16 window rows per read, one launch per
chain read (`decoder_fold`; `prepare_decoder` at load). The first layer (32 rows) reads the staged decoder input
as its residual, which the GEMM must not overwrite, so it keeps its launches; so does the refresh-swap read
(60 and 80 rows, past the measured 64-row loss).
"""
from __future__ import annotations

import sys

import torch

from jetspec.engines.jetspec_plus_plus.draft import smallm_kn
from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

SETTING = 'engine.engine_settings.draft_trim_mlpnorm'
WIDTH = 4096
ROWS = frozenset({16})
# Launches each site removes per hit round when it engages: the 7 in-stream layers of the 8B adapter query.
SITES = {'query': 7}
# The decoder read's second layer, counted once prepare_decoder has run: one launch per chain read.
DECODER_SITES = {'decoder': 1}
DECODER_ROWS = frozenset({16})  # within ROWS: project_residual's own row check admits them
assert DECODER_ROWS <= ROWS
# Sites this setting leaves on the existing path by design, named in the engagement line.
OFF = {'refresh': 'rows_64_measured_slower'}
DECODER_OFF = {'decoder_layer0': 'residual_is_the_staged_input', 'refresh_read': 'rows_60_80'}
_RECORD = {}
_STATE = {'enabled': False, 'reported': False, 'decoder': False}


def setting_enabled(run_config):
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
    return config_values(run_config).get(SETTING, '0') == '1'


def loop_enabled(run_config, head):
    """The setting is on, the adapter's MLP blocks run fused and their folded copies were prepared at load, the
    projections are plain BF16, and no W1 producer owns the norms."""
    return setting_enabled(run_config) and _loop_decline(head) is None


def _loop_decline(head):
    if not getattr(head, '_draft_mlp_fused', False):
        return 'no_fused_mlp'
    if not getattr(head, '_draft_trim_mlpnorm', False):
        return 'not_prepared_at_load'
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    if current_engine().precision_draft != 'bf16':
        return 'draft_precision_' + str(current_engine().precision_draft)
    if kernel_enabled('draft_fuse_w1', '1'):
        return 'draft_fuse_w1'
    return None


def for_loop(run_config, head, u, *, site, ready=True):
    """This module when the fold may engage in this loop call, else None. With the setting on, a site of SITES
    that cannot engage records why (`ready` False: the loop has no folded add+norm or no fused MLP block)."""
    if not setting_enabled(run_config):
        return None
    _STATE['enabled'] = True
    reason = 'loop_unfolded' if not ready else _loop_decline(head)
    if reason is None and not supports(u):
        reason = 'rows_%d_width_%d' % (u.shape[0], u.shape[-1]) if u.ndim == 2 else 'shape'
    if reason is not None:
        if site in SITES:
            note(site, False, reason)
        return None
    return sys.modules[__name__]


def supports(x, rows=None):
    """The rows the fold is qualified for: SM100 BF16 [16, 4096] (the adapter query) on CUDA."""
    rows = x.shape[0] if rows is None else rows
    return (rows in ROWS and x.ndim == 2 and x.shape[-1] == WIDTH and x.is_cuda and x.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(x.device) == (10, 0))


def engages(plan, block):
    """Layer `block` reads the previous layer's residual inside one stream (plan entry [0] is the stream index)."""
    return block > 0 and plan[block - 1][0] == plan[block][0]


def project_residual(attended, u, o_weight, mlp=None, pre=None, *, owner='adapter_query', site='query',
                     following=None):
    """s = u + attended @ o_weight.T in one GEMM launch, written over u (the caller owns u), or None.

    Every precondition of the whole fold is checked first, before u is written: the shapes, dtypes and device,
    and, with mlp = (gate_w, up_w, down_w) and pre = (post_weight, post_eps), every check the prenorm block call
    makes on s (fused_mlp_block.prenorm_missing: alignment, the folded gate/up copy packed at load, and inside a
    capture the prenorm launch for these rows and eps, the owner's workspace and the deferred zero rows), so the
    block cannot decline after u is written. following = (norm_weight, eps) is the norm the block applies to its
    output (the decoder read's trim_jpass Ready pair); None is the deferred pair. A failed check, or a GEMM that
    raises, records its reason and returns None with u untouched, so the loop keeps its existing launches."""
    reason = None
    if not (supports(u) and attended.shape == u.shape and attended.dtype == u.dtype
            and attended.device == u.device and u.is_contiguous()):
        reason = 'operands'
    elif not (tuple(o_weight.shape) == (WIDTH, WIDTH) and o_weight.dtype == u.dtype
              and o_weight.device == u.device):
        reason = 'o_weight'
    elif mlp is not None:
        from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as fmb
        norm_weight, eps = (None, fmb.EPS) if following is None else following
        reason = fmb.prenorm_missing(u, *mlp, *pre, owner=owner, norm_weight=norm_weight, eps=eps)
    if reason is not None:
        note(site, False, reason)
        return None
    try:
        return _gemm(u, attended, o_weight)
    except Exception as error:  # a measured round takes the existing launches; it never raises
        note(site, False, 'gemm_raised_' + type(error).__name__)
        return None


def _gemm(u, attended, o_weight):
    if hasattr(o_weight, '_draft_slab_plans'):
        from jetspec.engines.jetspec_plus_plus.draft.smallm_slab import project
        result = project(attended, o_weight, residual=u)
        if result is not None:
            return result
    return u.addmm_(attended, o_weight.t())


def run_block(ready, deferred, *, site='query'):
    """The prenorm MLP block's (ready pair, deferred pair): `ready` (trim_adapter.next_ready, or None when that
    setting is off) is tried first, then `deferred`. Returns (None, None) when the block declined or raised; the
    decline is recorded and nothing is raised, so the loop falls back to the existing norm of s."""
    try:
        got = ready() if ready is not None else None
        pair = deferred() if got is None else None
    except Exception as error:  # a measured round falls back; it never raises
        note(site, False, 'mlp_block_raised_' + type(error).__name__)
        return None, None
    if got is None and pair is None:
        note(site, False, 'mlp_block_declined')
    else:
        note(site, True)
    return got, pair


def note(site, engaged, reason=None):
    """Record one engagement decision of a site (eager or at capture)."""
    entry = _RECORD.setdefault(site, {'engaged': 0, 'declined': {}})
    if engaged:
        entry['engaged'] += 1
    else:
        reason = str(reason or 'declined').replace(' ', '_')
        if _STATE['reported'] and reason not in entry['declined']:
            write_log_line(f'TRIM_DECLINED setting=draft_trim_mlpnorm site={site} reason={reason}')
        entry['declined'][reason] = entry['declined'].get(reason, 0) + 1


def reset_engagement():
    _RECORD.clear()
    _STATE.update(enabled=False, reported=False, decoder=False)


def _sites():
    return {**SITES, **(DECODER_SITES if _STATE['decoder'] else {})}


def engagement_line():
    """`TRIM_ENGAGED setting=draft_trim_mlpnorm sites=<engaged> count=<launches removed per round>
    declined=<site>:<reason>xN+... off=<site>:<why>`, or None when the setting was never on. A site is engaged
    only when every recorded decision engaged; a site with any decline, or never reached, is listed under
    declined with its reasons."""
    if not _STATE['enabled']:
        return None
    sites = _sites()
    engaged, declined = [], []
    for site in sites:
        entry = _RECORD.get(site)
        if entry is None:
            declined.append(site + ':not_reached')
        elif entry['declined']:
            declined.append(site + ':' + '+'.join('%sx%d' % item for item in sorted(entry['declined'].items())))
        else:
            engaged.append(site)
    line = ('TRIM_ENGAGED setting=draft_trim_mlpnorm sites=%s count=%d declined=%s off=%s'
            % (','.join(engaged) or 'none', sum(sites[site] for site in engaged), ','.join(declined) or 'none',
               ','.join('%s:%s' % item for item in {**OFF, **(DECODER_OFF if _STATE['decoder'] else {})}.items())))
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_pdl
    if fused_mlp_pdl.engaged():  # draft_mlp_pdl takes every block this setting does not launch (fused_mlp_pdl.RULE)
        line += ' rule=' + fused_mlp_pdl.RULE
    return line


def report_engagement():
    """Print the engagement record once, at the end of warmup, when the setting is on."""
    if not _STATE['enabled'] or _STATE['reported']:
        return None
    _STATE['reported'] = True
    line = engagement_line()
    write_log_line(line)
    return line


def prepare_layers(run_config, layers, rows, *, owner):
    """At load, before any capture: the folded gate/up copy of every layer that takes the fold (`layers`, each with
    .mlp and .post_attention_norm) and the prenorm launches. True when the loops may engage it."""
    if not setting_enabled(run_config):
        return False
    _STATE['enabled'] = True
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as fmb
    before = set(fmb._PACKED)
    try:
        prepared = _prepare_layers(layers, rows, owner)
    except Exception as error:  # a failed fold pack or compile must not stop the load: the loops keep their launches
        for key in set(fmb._PACKED) - before:
            del fmb._PACKED[key]
        note('query', False, 'prepare_raised_' + type(error).__name__)
        return False
    if not prepared:
        note('query', False, 'prepare_layers_declined')
    return prepared


def _prepare_layers(layers, rows, owner):
    if not layers:
        return False
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as fmb
    if fmb._capturing():
        return False
    first = layers[0].mlp
    weights = (first.gate_proj.weight, first.up_proj.weight, first.down_proj.weight)
    qualified = [m for m in sorted(set(rows)) if m in ROWS and fmb.supports(
        torch.empty((m, WIDTH), dtype=weights[0].dtype, device=weights[0].device), *weights)]
    if not qualified:
        return False
    eps = set()
    for layer in layers:
        gamma = layer.post_attention_norm.weight
        if tuple(gamma.shape) != (WIDTH,) or gamma.dtype != torch.bfloat16:
            return False
        eps.add(layer.post_attention_norm.variance_epsilon)
    for layer in layers:
        mlp = layer.mlp
        fmb.packed_weights(mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight,
                           layer.post_attention_norm.weight)
    for m in qualified:
        for name in ((owner,) if isinstance(owner, str) else owner):
            for pre_eps in sorted(eps):
                fmb.prepare(weights[0].device, m, owner=name, pre_eps=pre_eps)
    return True


def prepare_decoder(run_config, layers, norm, *, owner='decoder'):
    """At load, before any capture: fold the post-attention norm weight into the gate/up copy of each decoder layer
    after the first (`layers`: the read's layers, Qwen3-style, each .mlp marked by draft_mlp_fused; `norm` the final
    norm), and compile the prenorm launch at the decoder rows for every eps its output uses (the following input
    norms', the final norm's, and the deferred pair's default). Marks each prepared layer `_draft_trim_mlpnorm`;
    True when the read may engage. Declines (recorded), never raises."""
    if not setting_enabled(run_config):
        return False
    _STATE['enabled'] = True
    _STATE['decoder'] = True
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as fmb
    before = set(fmb._PACKED)
    folded = []
    try:
        layers = list(layers)
        folded = layers[1:]
        for layer in folded:
            layer._draft_trim_mlpnorm = False
        out_eps = {fmb.EPS, norm.variance_epsilon, *(layer.input_layernorm.variance_epsilon for layer in folded)}
        reason = _prepare_decoder(folded, out_eps, owner)
    except Exception as error:  # a failed fold pack or compile must not stop the load: the read keeps its launches
        for key in set(fmb._PACKED) - before:
            del fmb._PACKED[key]
        reason = 'prepare_raised_' + type(error).__name__
    if reason is not None:
        note('decoder', False, reason)
        return False
    for layer in folded:
        layer._draft_trim_mlpnorm = True
    return True


def _prepare_decoder(layers, out_eps, owner):
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as fmb
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    if not layers:
        return 'no_layers'
    if fmb._capturing():
        return 'capturing'
    if current_engine().precision_draft != 'bf16':
        return 'draft_precision_' + str(current_engine().precision_draft)
    device = layers[0].mlp.gate_proj.weight.device
    for layer in layers:
        mlp, norm, o_proj = layer.mlp, layer.post_attention_layernorm, layer.self_attn.o_proj
        if not getattr(mlp, '_draft_mlp_fused', False):
            return 'mlp_not_marked_by_draft_mlp_fused'
        if getattr(o_proj, 'bias', None) is not None or getattr(o_proj, 'precision', None) is not None:
            return 'o_proj_not_plain'
        if not (tuple(o_proj.weight.shape) == (WIDTH, WIDTH) and o_proj.weight.dtype == torch.bfloat16):
            return 'o_weight'
        if not (tuple(norm.weight.shape) == (WIDTH,) and norm.weight.dtype == torch.bfloat16
                and isinstance(norm.variance_epsilon, float) and norm.variance_epsilon > 0):
            return 'post_norm_weight_or_eps'
        for m in sorted(DECODER_ROWS):
            probe = torch.empty((m, WIDTH), dtype=torch.bfloat16, device=device)
            if not _decoder_rows_ok(probe) or not fmb.supports(
                    probe, mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight):
                return 'rows_%d_unqualified' % m
    for layer in layers:
        mlp = layer.mlp
        if fmb.packed_weights(mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight,
                              layer.post_attention_layernorm.weight) is None:
            return 'folded_weights_not_packed'
    for m in sorted(DECODER_ROWS):
        for pre_eps in sorted({layer.post_attention_layernorm.variance_epsilon for layer in layers}):
            for eps in sorted(out_eps):
                fmb.prepare(device, m, eps, owner=owner, pre_eps=pre_eps)
    return None


def _decoder_rows_ok(x):
    """The decoder read's rows: SM100 BF16 [16, 4096] on CUDA (the same predicate as the query's)."""
    rows = x.shape[0]
    return (rows in DECODER_ROWS and x.ndim == 2 and x.shape[-1] == WIDTH and x.is_cuda
            and x.dtype == torch.bfloat16 and torch.cuda.get_device_capability(x.device) == (10, 0))


def decoder_fold(layer, fused, hidden, attended, following=None, *, site='decoder_read'):
    """decoder_lean_finish's o_proj -> add+RMSNorm -> MLP block with the add+RMSNorm folded, for a layer whose
    residual `hidden` the caller owns (the previous layer's MLP-block output, written over in place).

    Returns None when the fold does not engage: hidden is untouched and the caller runs its existing launches.
    Otherwise returns (pair, None) when the prenorm block ran (a trim_jpass Ready pair when `following` is given and
    draft_trim_jpass is on, else the deferred pair), or (None, (normed, s)) when s = hidden + o was written but the
    block declined or raised: the caller continues from the existing norm of s. Never raises."""
    if not (_STATE['decoder'] and getattr(layer, '_draft_trim_mlpnorm', False)):
        return None
    mlp, norm = layer.mlp, layer.post_attention_layernorm
    rows = hidden.numel() // hidden.shape[-1] if hidden.ndim else 0
    if not (hidden.ndim >= 2 and hidden.is_contiguous() and attended.is_contiguous()
            and attended.numel() == hidden.numel()):
        note('decoder', False, 'operands')
        return None
    u = hidden.view(rows, hidden.shape[-1])
    if not _decoder_rows_ok(u):
        note('decoder', False, 'rows_%d' % rows)
        return None
    weights = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
    pre = (norm.weight, norm.variance_epsilon)
    from jetspec.engines.jetspec_plus_plus.kernels import fused_mlp_block as fmb
    from jetspec.engines.jetspec_plus_plus.kernels import trim_jpass
    ready = following is not None and trim_jpass.enabled()
    s = project_residual(attended.view(rows, -1), u, smallm_kn.weight_for(layer.self_attn.o_proj.weight, u), weights, pre, owner='decoder',
                         site='decoder', following=(following.weight, following.variance_epsilon) if ready else None)
    if s is None:
        return None
    try:
        if ready:
            result = fmb.mlp_block(s, s, *weights, following.weight, following.variance_epsilon, owner='decoder',
                                   pre=pre)
            pair = None if result is None else trim_jpass.Ready((result[0].view(hidden.shape),
                                                                 result[1].view(hidden.shape)))
        else:
            pair = fmb.deferred(s, s, *weights, owner='decoder', pre=pre)
            pair = None if pair is None else (pair[0].view(hidden.shape), pair[1].view(hidden.shape))
    except Exception as error:  # a measured round falls back; it never raises
        pair, reason = None, 'mlp_block_raised_' + type(error).__name__
    else:
        reason = 'mlp_block_declined'
    if pair is None:
        note('decoder', False, reason)
        return None, (fused.fast_rms_norm(hidden, norm.weight, norm.variance_epsilon), hidden)
    note('decoder', True)
    if ready:
        trim_jpass.note(site, True)  # the block applied the following norm, as finish_ready would have
    return pair, None
