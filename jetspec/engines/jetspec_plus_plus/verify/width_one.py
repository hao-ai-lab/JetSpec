"""Width-one target graph bindings for dense BF16 decode."""
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial

import torch


class WidthOneDecode:
    def __init__(self, workspace, block_tables, seq_lens, max_seq_len, head_dim):
        self.workspace = workspace
        self.block_tables = block_tables
        self.seq_lens = seq_lens
        self.max_seq_len = max_seq_len
        self.scale = head_dim ** -0.5
        # The N=1 backend needs one int32 semaphore per SM or query head,
        # whichever is larger. One page covers SM100 and the 32-head target.
        self.counters = workspace.new_zeros(4096)

    def run(self, query, kv_cache, *, pdl=None):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        return trtllm_batch_decode_with_kv_cache(
            query, kv_cache, self.workspace, self.block_tables, self.seq_lens,
            max_seq_len=self.max_seq_len, bmm1_scale=self.scale,
            kv_layout="NHD", backend="trtllm-gen", multi_ctas_kv_counter_buffer=self.counters,
            **({} if pdl is None else {'enable_pdl': pdl}))


@contextmanager
def capture_target_w1_gemv(model, rows, enabled, *, pdl_mixers=()):
    """Bind the dense QKV/O implementation for this graph's warmup and capture."""
    if not enabled or rows != 1:
        yield
        return
    from flashinfer.gemm import tgv_gemm_sm100
    from jetspec.engines.jetspec_plus_plus.models.target_layers import FullAttention

    def gemv(x, weight, bias=None, *, pdl):
        return tgv_gemm_sm100(x, weight.T, bias, pdl=pdl)

    with ExitStack() as restore:
        for name, layer in model.named_modules():
            if not isinstance(layer, FullAttention):
                continue
            if layer.separate_projections:
                raise ValueError(f'target_w1_gemv requires a fused QKV projection in layer {name}')
            pdl = layer in pdl_mixers
            for projection in (layer.qkv_proj, layer.o_proj):
                precision = projection.precision
                if precision.weight_format.mode != 'bf16' or projection.weight.dtype != torch.bfloat16:
                    raise ValueError(f'target_w1_gemv requires bf16 target projections in layer {name}')
                device = projection.weight.device
                if device.type == 'cuda' and torch.cuda.get_device_capability(device) != (10, 0):
                    raise ValueError(f'target_w1_gemv requires SM100 hardware in layer {name}')
                # The bound method keeps its original precision state. Restore the owner after capture.
                bound = copy(precision)
                bound.linear = partial(precision.linear, implementation=partial(gemv, pdl=pdl))
                restore.callback(setattr, projection, 'precision', precision)
                projection.precision = bound
        yield


@contextmanager
def capture_target_w1_layer(model, rows, gemv, *, pdl, native_decode=True):
    """Bind the dense width-one layer only during warmup and graph capture."""
    from jetspec.engines.jetspec_plus_plus.models.target_layers import DecoderLayer, MLP

    if not pdl or rows != 1:
        with capture_target_w1_gemv(model, rows, gemv):
            yield
        return
    if not native_decode:
        raise ValueError('target_w1_pdl requires verify_w1_trtllm_decode=1')
    if not gemv:
        raise ValueError('target_w1_pdl requires target_w1_gemv=1')

    from jetspec.engines.jetspec_plus_plus.kernels.qwen3_8b.verify_layer8b import supported

    with ExitStack() as restore:
        pdl_mixers = set()
        for name, layer in model.named_modules():
            if not isinstance(layer, DecoderLayer):
                continue
            name = name or type(layer).__name__
            if (not hasattr(layer, 'self_attn')
                    or layer.explicit_residual or layer.residual_in_activation_dtype
                    or not isinstance(layer.mlp, MLP) or layer.mlp.separate_projections):
                raise ValueError(f'target_w1_pdl requires a dense decoder in layer {name}')
            mixer = layer.self_attn
            if (mixer.separate_projections or mixer.rotary_dim != mixer.head_dim
                    or mixer.spec.norm_offset or mixer.qkv_proj.tp_size != 1):
                raise ValueError(f'target_w1_pdl requires dense TP1 rotary attention in layer {name}')
            cache = mixer.rotary_emb.cos_sin_cache
            attn = mixer.attn
            if (cache.dtype != torch.float32 or not supported(
                    mixer.qkv_proj.weight, attn.k_cache, attn.v_cache, mixer.num_heads,
                    mixer.num_kv_heads, mixer.head_dim)):
                raise ValueError(f'target_w1_pdl cannot bind rotary or KV cache in layer {name}')
            for projection in (layer.mlp.gate_up_proj, layer.mlp.down_proj):
                if (projection.weight.dtype != torch.bfloat16
                        or projection.precision.weight_format.mode != 'bf16'):
                    raise ValueError(f'target_w1_pdl requires bf16 MLP projections in layer {name}')
            restore.callback(setattr, layer, 'forward', layer.forward)
            layer.forward = layer._forward_w1_pdl
            pdl_mixers.add(mixer)
        if not pdl_mixers:
            raise ValueError('target_w1_pdl requires a dense decoder layer')
        restore.enter_context(capture_target_w1_gemv(model, rows, gemv, pdl_mixers=pdl_mixers))
        yield
