"""Opt-in SM100 adapter query attention and residual norms (draft_fuse_t1).

One Triton launch replaces the C1 query attention: a dense masked form with the
existing float mask, and a device-length form with the c1 visibility rule. The
residual add + RMSNorm of the query blocks runs as one Triton row kernel. Every
entry point falls back to the existing operation off SM100 BF16, so CPU and FP32
callers keep their operations and operands.
"""
from __future__ import annotations

from functools import partial

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test environments have no Triton package.
    triton = tl = None


ARMS = ('dense', 'len', 'fused_len')
# Knob value 1 keeps the per-bucket winner of the in-unit GB200 A/B (five query
# blocks, mask launches included): dense below P 512, the in-repo length kernel
# from P 512. The fused length form is not split-KV and lost at every bucket.
_LEN_FLOOR = 512
# adapter_direct_attention: the sites whose calls took the direct kernel since the last report.
_DIRECT_SITES = set()


def route(value, prefix_bucket):
    """Attention arm for one static prefix bucket, or None for the unchanged path.

    ``dense`` swaps the dense masked kernel below the device-length floor;
    ``len`` lowers that floor from 2048 to 512 (the in-repo length kernel);
    ``fused_len`` lowers it and runs the length form of this kernel.
    """
    if value in (None, '0'):
        return None
    if value == '1':
        return 'len' if prefix_bucket >= _LEN_FLOOR else 'dense'
    if value not in ARMS:
        raise ValueError(f'draft_fuse_t1={value!r}: expected 0, 1 or one of {ARMS}')
    if prefix_bucket >= 2048:
        return 'fused_len' if value == 'fused_len' else 'len'
    if value == 'dense':
        return 'dense'
    return value if prefix_bucket >= _LEN_FLOOR else 'cudnn'


def enabled(q, k, v):
    return (triton is not None and q.device.type == "cuda" and q.dtype == torch.bfloat16
            and k.device == q.device and v.device == q.device
            and k.dtype == q.dtype and v.dtype == q.dtype
            and q.ndim == 4 and q.shape[0] == 1 and q.shape[-1] == 128
            and q.shape[2] in (16, 64) and k.shape == v.shape
            and k.shape[0] == 1 and k.shape[-1] == 128 and q.shape[1] % k.shape[1] == 0
            and 0 < k.shape[2] <= 2048
            and torch.cuda.get_device_capability(q.device) == (10, 0))


def query(q, k, v, mask, scale):
    """Dense masked attention with the existing [1, heads, rows, keys] float mask."""
    if not enabled(q, k, v):
        from jetspec.engines.jetspec_plus_plus.kernels.attn_sm100 import attend
        return attend(q, k, v, mask, scale)
    return _cuda(q, k, v, scale, mask=mask)


def query_length(q, k, v, length, scale, *, mode):
    """Device-length attention: key < length + row (the len_attention c1 rule)."""
    if mode != "c1" or not enabled(q, k, v):
        from jetspec.engines.jetspec_plus_plus.kernels.len_attention import attend
        return attend(q, k, v, length, scale, mode=mode)
    return _cuda(q, k, v, scale, length=length)


def add_norm(update, residual, weight, eps, *, fallback):
    """Return (normalized, state) with state = bf16(update + residual)."""
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    if kernel_enabled('draft_fuse_w1', '1'):
        from jetspec.engines.jetspec_plus_plus.kernels.nvfp4.producers import enabled, add_norm as produce
        if enabled(update):
            return produce(update, residual, weight, eps)
    if (triton is None or update.device.type != "cuda" or update.dtype != torch.bfloat16
            or update.ndim != 2 or tuple(update.shape) not in ((16, 4096), (64, 4096))
            or residual.shape != update.shape or weight.shape != (4096,)
            or any(t.device != update.device or t.dtype != update.dtype or not t.is_contiguous()
                   for t in (update, residual, weight))
            or torch.cuda.get_device_capability(update.device) != (10, 0)):
        return fallback(update, residual, weight, eps)
    from jetspec.engines.jetspec_plus_plus.kernels.fused_decoder import _fast_add_rms_norm_kernel

    normalized, state = torch.empty_like(update), torch.empty_like(residual)
    _fast_add_rms_norm_kernel[(update.shape[0],)](
        update, residual, weight, normalized, state, update.shape[0], 4096, eps, 4096,
        num_warps=8, enable_fp_fusion=False)
    return normalized, state


def add_norm_operation(fallback):
    return partial(add_norm, fallback=fallback)


def supports_rows(source, rows, *, max_rows):
    """The small-row BF16 adapter kernels are qualified on SM100 at width 4096."""
    return (triton is not None and 0 < rows <= max_rows and source.shape[-1] == 4096
            and source.is_cuda and source.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(source.device) == (10, 0))


def direct_query(q, k, v, mask, scale):
    """Attend the single request's small query window with its existing float mask."""
    _DIRECT_SITES.add('query')
    return _cuda(q, k, v, scale, mask=mask.expand(-1, q.shape[1], -1, -1))


def direct_refresh(q, k, v, scale, length, tail, block, starts, *, tune=False):
    """Attend directly from the fixed refresh layout's visibility metadata."""
    if q.shape[1] != 32 or q.shape[-1] != 128 or k.shape[1] not in (8, 32):
        from jetspec.engines.jetspec_plus_plus.kernels.refresh.refresh_attn import attend

        return attend(q, k, v, scale, length, tail, block, starts, tune=tune)
    _DIRECT_SITES.add('refresh')
    return _cuda(q, k, v, scale, length=length, refresh=(tail, block, starts))


def report_direct(run_config):
    """The adapter_direct_attention launch record after warmup: the sites that took the direct kernel."""
    from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
    from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

    line = None
    if config_values(run_config).get('engine.engine_settings.adapter_direct_attention', '0') == '1':
        if _DIRECT_SITES:
            line = 'TRIM_ENGAGED setting=adapter_direct_attention sites=' + ','.join(sorted(_DIRECT_SITES))
        else:
            line = 'TRIM_DECLINED setting=adapter_direct_attention site=load reason=no_launch'
        write_log_line(line)
    _DIRECT_SITES.clear()
    return line


def _cuda(q, k, v, scale, *, mask=None, length=None, refresh=None, out=None, q_rope=None):
    if q_rope is not None and (q.ndim != 4 or q.shape[-1] != 128 or q.stride(-1) != 1):
        # Both prologues (here and in draft_splitkv.attend) are qk_prologue.norm_rotary's D128 unit-stride form.
        raise ValueError('adapter attention Q prologue requires D128 unit-stride rows')
    from jetspec.engines.jetspec_plus_plus.kernels.fused_decoder import attention_output
    from jetspec.engines.jetspec_plus_plus.kernels.draft_splitkv import enabled, attend

    if refresh is None and enabled(q):
        return attend(q, k, v, scale, mode='dense' if mask is not None else 'c1',
                      mask=mask, length=length, out=out, q_rope=q_rope)

    rows, keys = q.shape[2], k.shape[2]
    output = attention_output(q) if out is None else out
    mask_strides = (0, 0, 0) if mask is None else mask.stride()[1:]
    refresh_args = {} if refresh is None else dict(zip(('Tail', 'Block', 'Starts'), refresh))
    qh, qr, qd = q.stride()[1:]
    prologue = {}
    if q_rope is not None:
        weight, cos, sin, _, eps = q_rope
        prologue = dict(QWeight=weight, Cos=cos, Sin=sin, QEPS=eps, raw_qr=qr)
        qr = 0
    _attention[(q.shape[1], triton.cdiv(rows, 16))](
        q, k, v, q if mask is None else mask, q if length is None else length, output,
        qh, qr, qd, *k.stride()[1:], *v.stride()[1:], *mask_strides, *output.stride()[1:],
        rows, keys, q.shape[1] // k.shape[1], scale,
        BK=64 if refresh is None else 128, LIVE_LENGTH=length is not None,
        num_warps=4, num_stages=2, enable_fp_fusion=False, **refresh_args, **prologue)
    return output


if triton is not None:
    from jetspec.engines.jetspec_plus_plus.kernels.adapter.qk_prologue import norm_rotary

    @triton.jit(do_not_specialize=['raw_qr'])
    def _attention(Q, K, V, Mask, Length, Out,
                   qh: tl.constexpr, qr: tl.constexpr, qd: tl.constexpr,
                   kh: tl.constexpr, kk: tl.constexpr, kd: tl.constexpr,
                   vh: tl.constexpr, vk: tl.constexpr, vd: tl.constexpr,
                   mh: tl.constexpr, mr: tl.constexpr, mk: tl.constexpr,
                   oh: tl.constexpr, orun: tl.constexpr, od: tl.constexpr,
                   rows: tl.constexpr, keys: tl.constexpr, groups: tl.constexpr,
                   scale: tl.constexpr, BK: tl.constexpr, LIVE_LENGTH: tl.constexpr,
                   Tail=None, Block=None, Starts=None,
                   QWeight=None, Cos=None, Sin=None, raw_qr=0, QEPS: tl.constexpr = 0.):
        h, rb = tl.program_id(0), tl.program_id(1)
        r = rb * 16 + tl.arange(0, 16)
        d = tl.arange(0, 128)
        if QWeight is None:
            query = tl.load(Q + h * qh + r[:, None] * qr + d[None, :] * qd,
                            r[:, None] < rows, other=0)
        else:
            query = norm_rotary(Q, QWeight, Cos, Sin, h * qh + r * raw_qr, r, d,
                                r < rows, QEPS)
        peak = tl.full((16,), -float("inf"), tl.float32)
        denom = tl.full((16,), 0., tl.float32)
        accum = tl.full((16, 128), 0., tl.float32)
        if LIVE_LENGTH:
            length = tl.load(Length)
        end = keys
        if Tail is not None:
            tail_end = length + tl.load(Tail + r, r < rows, 0)
            block = tl.load(Block)
            suffix_start = block + tl.load(Starts + r, r < rows, 0)
            suffix_end = block + r
            end = tl.minimum(keys, tl.max(tl.maximum(tail_end, suffix_end), 0)).to(tl.int32)
        for split in range(tl.cdiv(end, BK)):
            s = split * BK + tl.arange(0, BK)
            key = tl.load(K + (h // groups) * kh + s[:, None] * kk + d[None, :] * kd,
                          s[:, None] < keys, other=0)
            value = tl.load(V + (h // groups) * vh + s[:, None] * vk + d[None, :] * vd,
                            s[:, None] < keys, other=0)
            scores = tl.dot(query, tl.trans(key)) * scale
            if Tail is not None:
                visible = ((s[None, :] < length) | (s[None, :] < tail_end[:, None])
                           | ((s[None, :] >= suffix_start[:, None])
                              & (s[None, :] < suffix_end[:, None])))
                scores = tl.where(visible & (s[None, :] < keys), scores, -float("inf"))
            elif LIVE_LENGTH:
                scores = tl.where((s[None, :] < length + r[:, None]) & (s[None, :] < keys),
                                  scores, -float("inf"))
            else:
                bias = tl.load(Mask + h * mh + r[:, None] * mr + s[None, :] * mk,
                               (r[:, None] < rows) & (s[None, :] < keys), other=-float("inf"))
                scores = tl.where((bias > -10000) & (s[None, :] < keys), scores + bias, -float("inf"))
            local_peak = tl.max(scores, 1)
            new_peak = tl.maximum(peak, local_peak)
            safe_peak = tl.where(new_peak == -float("inf"), 0., new_peak)
            if Tail is not None:
                # Round the tile weights in BF16 before merging tiles in FP32.
                safe_local = tl.where(local_peak == -float("inf"), 0., local_peak)
                local = tl.exp(scores - safe_local[:, None])
                factor = tl.exp(local_peak - safe_peak)
                old_scale = tl.exp(peak - safe_peak)
                contribution = tl.dot(local.to(value.dtype), value) * factor[:, None]
                weights = local * factor[:, None]
            elif LIVE_LENGTH:
                old_scale = tl.exp2((peak - safe_peak) * 1.4426950408889634)
                weights = tl.exp2((scores - safe_peak[:, None]) * 1.4426950408889634)
                contribution = tl.dot(weights, value.to(tl.float32), input_precision="tf32x3")
            else:
                old_scale = tl.exp(peak - safe_peak)
                weights = tl.exp(scores - safe_peak[:, None])
                contribution = tl.dot(weights.to(value.dtype), value)
            accum = accum * old_scale[:, None] + contribution
            denom = denom * old_scale + tl.sum(weights, 1)
            peak = new_peak
        result = accum / tl.where(denom == 0, 1., denom)[:, None]
        tl.store(Out + h * oh + r[:, None] * orun + d[None, :] * od,
                 result, r[:, None] < rows)
