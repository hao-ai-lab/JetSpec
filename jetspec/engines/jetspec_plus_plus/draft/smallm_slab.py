"""Load-time BF16 weight packs and measured SM100 cuBLASLt plans for draft projections."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import weakref

import torch

from jetspec.engines.jetspec_plus_plus.runtime.config_values import config_values
from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

# (M, K, N, accumulate) -> (columns per weight slab, checked Lt heuristic index).
PLANS = {
    (16, 4096, 4096, False): (512, 0), (16, 4096, 4096, True): (128, 8),
    (32, 4096, 4096, False): (1024, 0), (60, 4096, 4096, False): (512, 1),
    (64, 4096, 4096, False): (512, 1), (80, 4096, 4096, False): (512, 1),
    (32, 4096, 6144, False): (6144, 1), (64, 4096, 6144, False): (1024, 3),
    (80, 4096, 6144, False): (128, 0),
    (32, 4096, 12288, False): (12288, 2), (64, 4096, 12288, False): (1024, 3),
    (32, 4096, 14336, False): (14336, 0), (64, 4096, 14336, False): (14336, 0),
    (32, 20480, 4096, False): (512, 4), (64, 20480, 4096, False): (512, 1),
    (32, 4096, 10240, False): (1024, 2), (64, 4096, 10240, False): (10240, 1),
}
_used = set()
_declines = set()


def enabled(config):
    return config_values(config).get('engine.engine_settings.draft_smallm_slab') == '1'


# The cuBLASLt the indices above were measured on: torch's bundled nvidia-cublas-cu12 12.8.4.1, which both platform
# lock files pin (cublasLtGetVersion() 120804). An index names a position in that library's heuristic list, so another
# cuBLASLt declines (reason=lt_version_<found>) instead of silently running a different algorithm.
LT_VERSION = 120804


def _torch_cublaslt():
    """torch's bundled libcublasLt (an nvidia-cublas-cu12 wheel), never a CUDA_HOME copy, as (wheel root, file); None
    without one. nvidia.cublas is a namespace package that can span several site directories: the copy torch has
    mapped wins, else the first wheel on the path."""
    try:
        import nvidia.cublas
    except ImportError:
        return None
    wheels = [(Path(root), (Path(root) / 'lib' / 'libcublasLt.so.12').resolve()) for root in nvidia.cublas.__path__
              if (Path(root) / 'lib' / 'libcublasLt.so.12').is_file()]
    loaded = _loaded_cublaslt()
    return next((wheel for wheel in wheels if wheel[1] in loaded), wheels[0] if wheels else None)


def _loaded_cublaslt():
    """The libcublasLt files this process has mapped (Linux), resolved. A copy replaced on disk while mapped stays a
    distinct '<path> (deleted)' entry, so it never passes for the file now at that path."""
    try:
        maps = Path('/proc/self/maps').read_text()
    except OSError:
        return set()
    paths = (line.split(None, 5)[5] for line in maps.splitlines() if len(line.split(None, 5)) == 6)
    return {Path(str(Path(path.removesuffix(' (deleted)')).resolve()) + (' (deleted)' if path.endswith(' (deleted)')
                                                                       else ''))
            for path in paths if 'libcublasLt.so' in path}


def _build(source, flags, shared, local):
    """Compile a partial and return the published path. Only a hard link can publish the shared file."""
    import fcntl
    import os
    import socket
    import threading
    target = local if shared.is_file() else shared
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f'{target.name}.{socket.gethostname()}.{threading.get_ident()}.{os.getpid()}.tmp')
    try:
        subprocess.run(['c++', str(source), *flags, '-o', str(partial)], check=True, capture_output=True)
        if target == shared:
            try:
                os.link(partial, shared)
            except FileExistsError:
                return shared  # another writer published it first
            except OSError:
                pass  # publishing without hard links uses this host's own cache file
            else:
                return shared
        with local.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not local.is_file() or _load(local) is None:
                os.replace(partial, local)
        return local
    finally:
        partial.unlink(missing_ok=True)


def _load(path):
    try:
        return ct.CDLL(str(path))
    except OSError:
        return None


@lru_cache(None)
def _library():
    """(library, None), or (None, decline reason). Built once into the torch extensions root (--cache-root): a cached
    file loads with no compiler on the host, and no shared file is ever replaced or removed."""
    import hashlib
    import os
    import platform
    import socket
    from torch.utils.cpp_extension import CUDA_HOME, get_default_build_root
    bundled = _torch_cublaslt()
    if bundled is None:
        return None, 'lt_library'
    root, cublaslt = bundled
    if any(str(path).endswith(' (deleted)') for path in _loaded_cublaslt()):
        return None, 'lt_library_deleted'  # the mapped copy is no longer the file on disk
    source = Path(__file__).resolve().parents[1] / 'kernels' / 'smallm_slab.cpp'
    # cublasLt.h from the same wheel; the CUDA runtime headers it includes from CUDA_HOME, else the runtime wheel.
    includes = [path for path in (root / 'include', Path(CUDA_HOME) / 'include' if CUDA_HOME else None,
                                  root.parent / 'cuda_runtime' / 'include')
                if path is not None and path.is_dir()]
    flags = ['-std=c++17', '-O2', '-shared', '-fPIC', *('-I' + str(path) for path in includes),
             '-L' + str(cublaslt.parent), '-l:libcublasLt.so.12', '-Wl,-rpath,' + str(cublaslt.parent)]
    # The key holds what the loaded file depends on: the architecture and the C library (one --cache-root can serve
    # x86 and aarch64 hosts, or two glibc versions). It needs no compiler, so a warm cache loads on a host without one.
    key = [source.read_text(), *flags, platform.machine(), *platform.libc_ver()]
    digest = hashlib.sha256('\0'.join(key).encode()).hexdigest()[:16]
    directory = Path(os.environ.get('TORCH_EXTENSIONS_DIR') or get_default_build_root()) / 'jetspec_smallm_slab'
    shared = directory / f'plans_{digest}.so'
    local = directory / f'plans_{digest}.{socket.gethostname()}.so'  # this host's own build, when shared will not load
    lib = next((lib for path in (shared, local) if path.is_file() for lib in [_load(path)] if lib is not None), None)
    if lib is None:
        try:
            target = _build(source, flags, shared, local)
        except (OSError, subprocess.CalledProcessError):
            return None, 'lt_library'
        lib = _load(target)
        if lib is None:
            return None, 'lt_library'
    loaded = _loaded_cublaslt()
    if loaded and loaded != {cublaslt}:
        return None, 'lt_library_mismatch'  # a second libcublasLt is mapped beside torch's
    ptr, num = ct.c_void_p, ct.c_int
    lib.prepare.argtypes = [ct.POINTER(ptr), num, num, num, num, num, ct.c_size_t]
    lib.launch.argtypes = [ptr, num, ptr, ptr, ptr, num, ptr, ct.c_size_t, ptr]
    lib.workspace_bytes.argtypes = [ptr, num]
    lib.workspace_bytes.restype = ct.c_size_t
    lib.algo_config.argtypes = [ptr, num, ct.POINTER(ct.c_int64)]
    lib.lt_version.restype = ct.c_size_t
    lib.release.argtypes = [ptr]
    lib.release.restype = None
    return lib, None


# cublasLtMatmulAlgoConfigAttributes_t, in algo_config()'s order (kernels/smallm_slab.cpp).
ALGO_FIELDS = ('id', 'tile', 'splitk', 'reduction', 'swizzle', 'custom', 'stages', 'inner_shape', 'cluster_shape')


class _Plan:
    def __init__(self, device, shape):
        m, k, n, _ = shape
        self.slab, self.index = PLANS[shape]
        self.lib, reason = _library()
        if self.lib is None:
            raise RuntimeError(reason)
        version = self.lib.lt_version()
        if version != LT_VERSION:
            raise RuntimeError(f'lt_version_{version}')
        self.ptr = ct.c_void_p()
        with torch.cuda.device(device):
            count = self.lib.prepare(ct.byref(self.ptr), m, n, k, True, self.slab, 32 << 20)
        weakref.finalize(self, self.lib.release, self.ptr)
        if count < 0:
            raise RuntimeError(f'lt_status_{-count}')  # the cuBLASLt status a setup call returned
        if count <= self.index:
            raise RuntimeError('lt_algorithm')
        self.bytes = self.lib.workspace_bytes(self.ptr, self.index)

    def algorithm(self):
        """The planned algorithm's configuration attributes (ALGO_FIELDS), for the record."""
        values = (ct.c_int64 * len(ALGO_FIELDS))()
        rc = self.lib.algo_config(self.ptr, self.index, values)
        return {'status': rc} if rc else dict(zip(ALGO_FIELDS, values))

    def apply(self, x, packed, y, residual):
        # A launch owns its workspace on the current stream, including graph capture.
        ws = x.new_empty(self.bytes, dtype=torch.uint8) if self.bytes else None
        with torch.cuda.device(x.device):
            return self.lib.launch(self.ptr, self.index, x.data_ptr(), packed.data_ptr(), y.data_ptr(),
                                   residual, ws.data_ptr() if ws is not None else None, self.bytes,
                                   torch.cuda.current_stream(x.device).cuda_stream)


_plan = lru_cache(None)(_Plan)


def _qualifies(weight):
    return (weight.dtype == torch.bfloat16 and weight.is_cuda
            and torch.cuda.get_device_capability(weight.device) == (10, 0)
            and current_engine().precision_draft == 'bf16')


def register(weight, rows, *, residual=False):
    """Attach plans only to the actual weight object consumed at this site. residual: the weight is an O projection
    whose call site adds the residual (trim_mlpnorm._gemm), so its residual routes are planned too."""
    if weight is None or weight.ndim != 2 or not _qualifies(weight):
        _declines.add('operand_or_precision')
        return
    n, k = weight.shape
    entries = getattr(weight, '_draft_slab_plans', {})
    packs = {plan.slab: packed for plan, packed in entries.values()}
    for shape in PLANS:
        m, ki, no, add = shape
        if (ki, no) != (k, n) or m not in rows or (add and not residual) or (m, add) in entries:
            continue
        try:
            plan = _plan(weight.device, shape)
            if plan.slab not in packs:
                packed = weight.detach().reshape(n // plan.slab, plan.slab, k).transpose(1, 2).contiguous()
                packs[plan.slab] = packed.clone() if packed.is_cuda and packed.data_ptr() % 256 else packed
            entries[m, add] = (plan, packs[plan.slab])
        except (OSError, RuntimeError) as error:
            _declines.add(str(error) if str(error).startswith('lt_') else type(error).__name__)
    if entries:
        weight._draft_slab_plans = entries


def prepare_adapter(config, head):
    if not enabled(config):
        return
    spans = getattr(head, '_smallm_kn_spans', None) or getattr(head, '_draft_w5', None)
    if not spans:
        _declines.add('no_w5')
        return
    plan = getattr(head, '_smallm_kn_plan', None) or head._d1_lean_plan()
    for i, block in enumerate(plan):
        register(block[12], (16, 64), residual=True)
        if i in spans:
            register(spans[i].weight, (32, 64))
        else:
            register(block[3], (16, 64))


def _runtime_decline(reason):
    if reason not in _declines:
        write_log_line(f'TRIM_DECLINED setting=draft_smallm_slab reason={reason}')
        _declines.add(reason)


def project(x, weight, bias=None, residual=None):
    entries = getattr(weight, '_draft_slab_plans', None)
    if not entries or x.ndim < 2:
        return None
    m = x.shape[:-1].numel()
    add = residual is not None
    route = entries.get((m, add))
    if route is None:
        return None
    if (bias is not None or x.shape[-1] != weight.shape[1] or x.dtype != torch.bfloat16
            or x.device != weight.device or not x.is_contiguous() or (x.is_cuda and x.data_ptr() % 256)
            or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))):
        _runtime_decline('input_operand')
        return None
    shape = (*x.shape[:-1], weight.shape[0])
    if add and (tuple(residual.shape) != shape or not residual.is_contiguous()
                or residual.device != x.device or residual.dtype != x.dtype
                or (residual.is_cuda and residual.data_ptr() % 256)
                or (torch.is_grad_enabled() and residual.requires_grad)):
        _runtime_decline('residual_operand')
        return None
    plan, packed = route
    y = residual if add else x.new_empty(shape)
    try:
        rc = plan.apply(x, packed, y, add)
    except torch.OutOfMemoryError:
        _runtime_decline('workspace_memory')
        return None
    if rc:
        _runtime_decline('lt_status_' + str(rc))
        return None
    _used.add((m, weight.shape[1], weight.shape[0], add))
    return y


def report(config):
    if enabled(config):
        declines = ','.join(sorted(_declines))
        if _used:  # a decline beside engaged shapes stays visible
            message = f'TRIM_ENGAGED setting=draft_smallm_slab shapes={len(_used)}' + (
                f' declined={declines}' if declines else '')
        else:
            message = 'TRIM_DECLINED setting=draft_smallm_slab reason=' + (declines or 'no_calls')
        write_log_line(message)
    _used.clear()
    _declines.clear()
