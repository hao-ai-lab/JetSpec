"""K-major contiguous RHS packs for the small BF16 adapter Q and O GEMMs."""
from dataclasses import replace

import torch

from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line


def _weight_reason(weights):
    device = weights[0].device
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (10, 0):
        return 'capability'
    if any(w.device != device or w.shape != (4096, 4096) or w.dtype != torch.bfloat16
           or not w.is_contiguous() for w in weights):
        return 'weights'
    return None


def pack(weight):
    """Keep the Linear (N,K) interface while presenting cuBLAS with a dense (K,N) RHS."""
    return weight.detach().T.contiguous().T


def prepare(run_config, head):
    if config_values(run_config).get('engine.engine_settings.draft_smallm_kn') != '1':
        return
    spans = getattr(head, '_draft_w5', None)
    reason = None
    if current_engine().precision_draft != 'bf16':
        reason = 'precision'
    elif not spans:
        reason = 'no_w5'
    else:
        plan = head._d1_lean_plan()
        slots = [(i, 12) for i in range(len(plan))] + [(i, 3) for i in range(len(plan)) if i not in spans]
        reason = _weight_reason([plan[i][slot] for i, slot in slots])
        if reason is None:
            packed = [list(block) for block in plan]
            try:
                packed_spans = {
                    first: replace(span, weight=pack(span.weight))
                    if _extension_weight_ok(span.weight, (6144, 4096)) else span
                    for first, span in spans.items()
                }
                for i, slot in slots:
                    packed[i][slot] = pack(plan[i][slot])
            except torch.OutOfMemoryError:
                reason = 'pack_memory'
            else:
                head._smallm_kn_spans = packed_spans
                head._smallm_kn_plan = tuple(tuple(block) for block in packed)
                write_log_line(f'TRIM_ENGAGED setting=draft_smallm_kn site=adapter_q_o weights={len(slots)}')
                return
    write_log_line(f'TRIM_DECLINED setting=draft_smallm_kn site=load reason={reason}')


def weight_for(weight, x):
    """Use the load-time pack only at the profiled row counts."""
    packs = getattr(weight, '_smallm_kn_rows', None)
    if isinstance(packs, dict) and x.dtype == torch.bfloat16:
        return packs.get(x.numel() // x.shape[-1], weight)
    return weight


def linear(module, x):
    original = getattr(module, 'weight', None)
    chosen = weight_for(original, x)
    if hasattr(chosen, '_draft_slab_plans'):
        from .smallm_slab import project
        result = project(x, chosen, module.bias)
        if result is not None:
            return result
    if chosen is original:
        return module(x)
    return torch.nn.functional.linear(x, chosen, module.bias)


def _extension_weight_ok(weight, shape):
    return (weight is not None and tuple(weight.shape) == shape and weight.dtype == torch.bfloat16
            and weight.is_cuda and torch.cuda.get_device_capability(weight.device) == (10, 0)
            and weight.is_contiguous())


def prepare_extensions(run_config, layers, *, decoder=False, head=None):
    """Qualify and pack the row head or decoder before any graph warmup."""
    from . import smallm_slab
    kn = config_values(run_config).get('engine.engine_settings.draft_smallm_kn') == '1'
    slab = smallm_slab.enabled(run_config)
    if not (kn or slab):
        return
    site = 'decoder' if decoder else 'row_head'
    entries = []
    if current_engine().precision_draft == 'bf16':
        for layer in layers:
            attn = layer.self_attn
            o = getattr(attn, 'o_proj', None)
            if getattr(o, 'bias', None) is None:
                entries.append((getattr(o, 'weight', None), (4096, 4096), (16, 32, 60, 80) if decoder else (64,)))
            qkv = getattr(attn, '_decoder_qkv' if decoder else '_fused_qkv', None)
            if qkv is not None and qkv[1] is None:
                entries.append((qkv[0], (6144, 4096), (32,) if decoder else (64,)))
        if head is not None:
            fc = getattr(head, 'fc', None)
            if getattr(fc, 'bias', None) is None:
                entries.append((getattr(fc, 'weight', None), (4096, 20480), (32, 64)))
            for attr, rows in [('_context_kv', (32,)), ('_refresh_inject_kv', (64,))]:
                kv = getattr(head, attr, None)
                if kv is not None and kv[1] is None:
                    entries.append((kv[0], (10240, 4096), rows))
    if kn:
        _prepare_extension_packs(entries, site)
    if slab:
        for weight, shape, rows in entries:
            if weight is None or tuple(weight.shape) != shape:
                continue
            if decoder and shape == (6144, 4096):
                rows = (32, 80)
            packs = getattr(weight, '_smallm_kn_rows', {})
            for m in rows:
                # Only the O projection (4096 x 4096) adds a residual at its call site (trim_mlpnorm.decoder_fold).
                smallm_slab.register(packs.get(m, weight), (m,), residual=shape == (4096, 4096))


def _prepare_extension_packs(entries, site):
    prepared = {}
    try:
        for weight, shape, rows in entries:
            if _extension_weight_ok(weight, shape):
                if weight not in prepared:
                    prepared[weight] = (pack(weight), {})
                packed, mapping = prepared[weight]
                mapping.update(dict.fromkeys(rows, packed))
    except torch.OutOfMemoryError:
        write_log_line(f'TRIM_DECLINED setting=draft_smallm_kn site={site} reason=pack_memory')
        return
    if not prepared:
        write_log_line(f'TRIM_DECLINED setting=draft_smallm_kn site={site} reason=no_qualified_weights')
        return
    for weight, (_, mapping) in prepared.items():
        weight._smallm_kn_rows = mapping
    write_log_line(f'TRIM_ENGAGED setting=draft_smallm_kn site={site} weights={len(prepared)}')
