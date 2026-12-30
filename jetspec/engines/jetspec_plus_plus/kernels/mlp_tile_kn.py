"""Load-time K-major pages for the optional SM100 PDL block. Each page holds one CTA pair's weight tile."""
from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

from . import fused_mlp_pdl as pdl

KEY = 'engine.engine_settings.draft_mlp_tile_kn'
_enabled = False
_reported = False
_weights = {}
_kernels = {}
_failed = {}
_sites = set()


def requested(config):
    from ..runtime.config_values import config_values
    return config_values(config).get(KEY, '0') == '1'


def _failure(key, reason):
    if _reported and _failed.get(key) != reason:
        write_log_line(f'TRIM_DECLINED setting=draft_mlp_tile_kn reason={reason}')
    _failed[key] = reason


def reset():
    global _enabled, _reported
    _enabled = _reported = False
    _weights.clear()
    _kernels.clear()
    _failed.clear()
    _sites.clear()


def configure(config):
    global _enabled, _reported
    enabled = requested(config) and pdl.engaged()
    if enabled != _enabled:
        # Captured graphs can still replay after another config is prepared.
        # Keep their weight storage and compiled kernels until the PDL cache resets.
        _sites.clear()
        _failed.clear()
        _reported = False
    _enabled = enabled


def pack(w):
    n, k = w.shape
    return w.reshape(n // 256, 256, k // 128, 128).permute(2, 0, 1, 3).contiguous()


def packed_pages(packed):
    """Return existing K-major pages without allocating them."""
    return _weights.get(id(packed[0]))


def prepare_weights(packed):
    if _enabled:
        key = id(packed[0])
        if key not in _weights and key not in _failed:
            try:
                _weights[key] = (pack(packed[0]), pack(packed[1]), packed)
            except (RuntimeError, ValueError) as error:
                _failure(key, f'pack_{type(error).__name__}')


def prepare_kernel(rows, device, eps):
    key = (rows, device, eps)
    if _enabled and key not in _kernels and key not in _failed:
        try:
            _kernels[key] = pdl._compile(rows, device, eps, tile_kn=True)
        except Exception as error:
            _failure(key, f'compile_{type(error).__name__}')


def launch(packed, args, rows, device, eps, owner):
    if not _enabled:
        return False
    key = (rows, device, eps)
    weights = _weights.get(id(packed[0]))
    kernel = _kernels.get(key)
    if weights is None or kernel is None:
        _failure((owner, rows), 'weights_missing' if weights is None else 'kernel_missing')
        return False
    from .fused_mlp_block import _ptr
    try:
        kernel(_ptr(weights[0]), _ptr(weights[1]), *args[2:])
    except Exception as error:
        del _kernels[key]
        _failure(key, f'launch_{type(error).__name__}')
        return False
    _sites.add(owner)
    return True


def used_by_tail(owner):
    if _enabled:
        _sites.add(owner)


def report(config):
    global _reported
    if not requested(config) or _reported:
        return
    if _sites:
        line = 'TRIM_ENGAGED setting=draft_mlp_tile_kn sites=' + ','.join(sorted(_sites))
        if _failed:
            line += ' declines=' + ','.join(sorted(set(_failed.values())))
    else:
        reason = next(iter(_failed.values()), 'no_tiled_launch' if _enabled else 'pdl_absent')
        line = 'TRIM_DECLINED setting=draft_mlp_tile_kn site=load reason=' + reason
    write_log_line(line)
    _reported = True
    return line
