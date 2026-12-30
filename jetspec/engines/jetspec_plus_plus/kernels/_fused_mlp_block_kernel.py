"""Persistent SM100 fused MLP. The launcher specializes the weight layout, PDL,
prenorm and slot reduction before tracing each tile shape.

Each CTA pair's schedule row starts with its item count, followed by
(role, tile, k0, nk) entries. The two TMA producer warps load weights and
activations for the leader's MMA warp. Epilogue warps drain the accumulators.
For gate-up (role 0), they publish the SwiGLU output to the down-projection
consumer once its K tile is ready. For down (role 1), each K span writes its
own FP32 partial into the slot named by the pair's companion schedule row.
The final reduction reads those slots in fixed order.
"""

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

HIDDEN = 4096
INTER = 12288
BM = 128
PAIR_M = 2 * BM
BK = 128
GU_K_TILES = HIDDEN // BK
D_K_TILES_TOTAL = INTER // BK
PAIRS = 74
CTAS = 2 * PAIRS
THREADS = 256
EPI_WARPS = 4
TAIL_WARPS = 8
MMA_WARP = 4
TMA_A_WARP = 5
TMA_B_WARP = 6
SMEM_BUDGET = 216 * 1024
MAX_ITEMS = 8
SCHED_ROW = 1 + 4 * MAX_ITEMS
NK_FLAGS = INTER // BK
SYNC_DONE = 128
SYNC_WORDS = 256
SYNC_ROW = 160


@dsl_user_op
def _l2_evict_first(*, loc=None, ip=None):
    return Int64(llvm.inline_asm(
        Int64.mlir_type, [],
        "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    ))


_SSQ8_PTX = (
    "{ .reg .b32 w0, w1, w2, w3, lo, hi; .reg .f32 a, b, s;"
    " ld.global.v4.u32 {w0, w1, w2, w3}, [$1]; mov.f32 s, 0f00000000;"
    + "".join(f" shl.b32 lo, w{i}, 16; and.b32 hi, w{i}, 0xFFFF0000; mov.b32 a, lo; mov.b32 b, hi;"
              f" fma.rn.f32 s, a, a, s; fma.rn.f32 s, b, b, s;" for i in range(4))
    + " mov.f32 $0, s; }"
)


@dsl_user_op
def _ssq8(address, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(
        T.f32(), [Int64(address).ir_value(loc=loc, ip=ip)], _SSQ8_PTX, "=f,l",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


@dsl_user_op
def _ld_v4_f32(address, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_bf16x4(address, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 w0, w1, t0, t1, t2, t3;"
        " ld.global.v2.u32 {w0, w1}, [$4];"
        " shl.b32 t0, w0, 16; and.b32 t1, w0, 0xFFFF0000;"
        " shl.b32 t2, w1, 16; and.b32 t3, w1, 0xFFFF0000;"
        " mov.b32 $0, t0; mov.b32 $1, t1; mov.b32 $2, t2; mov.b32 $3, t3; }",
        "=f,=f,=f,=f,l",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_bf16x4_ret(address, f0, f1, f2, f3, *, loc=None, ip=None):
    """Round 4 FP32 values to BF16 (RNE), store 8 bytes, and return the BF16-rounded FP32 values."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(address).ir_value(loc=loc, ip=ip),
         Float32(f0).ir_value(loc=loc, ip=ip), Float32(f1).ir_value(loc=loc, ip=ip),
         Float32(f2).ir_value(loc=loc, ip=ip), Float32(f3).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 w0, w1, t0, t1, t2, t3;"
        " cvt.rn.bf16x2.f32 w0, $6, $5;"
        " cvt.rn.bf16x2.f32 w1, $8, $7;"
        " st.global.v2.u32 [$4], {w0, w1};"
        " shl.b32 t0, w0, 16; and.b32 t1, w0, 0xFFFF0000;"
        " shl.b32 t2, w1, 16; and.b32 t3, w1, 0xFFFF0000;"
        " mov.b32 $0, t0; mov.b32 $1, t1; mov.b32 $2, t2; mov.b32 $3, t3; }",
        "=f,=f,=f,=f,l,f,f,f,f",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_bf16x4(address, f0, f1, f2, f3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip),
         Float32(f0).ir_value(loc=loc, ip=ip), Float32(f1).ir_value(loc=loc, ip=ip),
         Float32(f2).ir_value(loc=loc, ip=ip), Float32(f3).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 w0, w1;"
        " cvt.rn.bf16x2.f32 w0, $2, $1;"
        " cvt.rn.bf16x2.f32 w1, $4, $3;"
        " st.global.v2.u32 [$0], {w0, w1}; }",
        "l,f,f,f,f",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


def stages_for(rows, occ=1):
    stage = BM * BK * 2 + (rows // 2) * BK * 2
    budget = SMEM_BUDGET if occ == 1 else 110 * 1024
    return max(2, min(8, (budget - 4096) // stage))


class FusedMlpBlock:
    def __init__(self, rows, valid=None, occ=1, eps=1e-6, pre_eps=None, tile_kn=False, slots=12, split=1,
                 use_pdl=False, reduced_tail=False):
        assert rows in (16, 64, 128) and occ in (1, 2)
        valid = rows if valid is None else valid
        assert 0 < valid <= rows
        self.tile_kn = tile_kn
        self.occ = occ
        self.ctas = CTAS * occ
        self.rows = rows
        self.valid = valid
        self.eps = eps
        self.prenorm = pre_eps is not None
        self.pre_eps = 0.0 if pre_eps is None else pre_eps
        self.stages = stages_for(rows, occ)
        self.mma_tiler = (PAIR_M, rows, BK)
        self.cluster_shape_mn = (2, 1)
        self.acc_stride = max(32, rows)
        self.slots = slots
        self.split = split
        self.reduced_tail = reduced_tail
        self.threads = THREADS if reduced_tail else 224
        self.use_dsm = reduced_tail and split == 2
        self.use_pdl = use_pdl and (not self.prenorm)
        assert rows * split <= self.ctas
        if reduced_tail:
            assert split in (1, 2) and (HIDDEN // split) % (32 * TAIL_WARPS * 4) == 0
        else:
            assert split in (1, 2, 4, 8, 16) and (split == 1 or SYNC_ROW + rows <= SYNC_WORDS)

    @cute.jit
    def __call__(self, wgu: cute.Pointer, wd: cute.Pointer, x: cute.Pointer, res: cute.Pointer,
                 wn: cute.Pointer, out: cute.Pointer, new_res: cute.Pointer, act: cute.Pointer,
                 ybuf: cute.Pointer, sync: cute.Pointer, sched: cute.Pointer,
                 stream: cuda.CUstream):
        R = self.rows
        if cutlass.const_expr(self.tile_kn):
            mWgu = cute.make_tensor(wgu, cute.make_ordered_layout(
                (PAIR_M, BK, 2 * INTER // PAIR_M * GU_K_TILES), order=(1, 0, 2)))
            mWd = cute.make_tensor(wd, cute.make_ordered_layout(
                (PAIR_M, BK, HIDDEN // PAIR_M * D_K_TILES_TOTAL), order=(1, 0, 2)))
        else:
            mWgu = cute.make_tensor(wgu, cute.make_ordered_layout((2 * INTER, HIDDEN, 1), order=(1, 0, 2)))
            mWd = cute.make_tensor(wd, cute.make_ordered_layout((HIDDEN, INTER, 1), order=(1, 0, 2)))
        mX = cute.make_tensor(x, cute.make_ordered_layout((self.valid, HIDDEN, 1), order=(1, 0, 2)))
        mActB = cute.make_tensor(act, cute.make_ordered_layout((R, INTER, 1), order=(1, 0, 2)))
        gAct = cute.make_tensor(act, cute.make_layout((R, INTER), stride=(INTER, 1)))
        if cutlass.const_expr(self.reduced_tail):
            gY = cute.make_tensor(ybuf, cute.make_layout((R, self.slots, HIDDEN), stride=(self.slots * HIDDEN, HIDDEN, 1)))
        else:
            gY = cute.make_tensor(ybuf, cute.make_layout((R, self.slots + 1, HIDDEN), stride=(HIDDEN, R * HIDDEN, 1)))
        gRes = cute.make_tensor(res, cute.make_layout((self.valid, HIDDEN), stride=(HIDDEN, 1)))
        gOut = cute.make_tensor(out, cute.make_layout((self.valid, HIDDEN), stride=(HIDDEN, 1)))
        gNewRes = cute.make_tensor(new_res, cute.make_layout((self.valid, HIDDEN), stride=(HIDDEN, 1)))
        gWn = cute.make_tensor(wn, cute.make_layout(HIDDEN))

        a_major = utils.LayoutEnum.from_tensor(mWgu).mma_major_mode()
        b_major = utils.LayoutEnum.from_tensor(mActB).mma_major_mode()
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16, BFloat16, a_major, b_major, Float32, tcgen05.CtaGroup.TWO, (PAIR_M, R))
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,))
        a_smem_staged = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        b_smem_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, self.stages)
        a_smem = cute.slice_(a_smem_staged, (None, None, None, 0))
        b_smem = cute.slice_(b_smem_staged, (None, None, None, 0))

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        tma_a_gu, tma_t_gu = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mWgu, a_smem, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        tma_a_d, tma_t_d = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mWd, a_smem, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        tma_b_x, tma_t_x = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mX, b_smem, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        tma_b_act, tma_t_act = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mActB, b_smem, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape)
        self.a_bytes = cute.size_in_bytes(BFloat16, a_smem)
        self.b_bytes = cute.size_in_bytes(BFloat16, b_smem)
        self.tmem_cols = 2 * self.acc_stride

        self.kernel(
            tiled_mma, tma_a_gu, tma_t_gu, tma_a_d, tma_t_d, tma_b_x, tma_t_x, tma_b_act, tma_t_act,
            gAct, gY, gRes, gWn, gOut, gNewRes, sync, sched,
            cluster_layout_vmnk, a_smem_staged, b_smem_staged,
        ).launch(
            grid=[self.ctas, 1, 1], block=[self.threads, 1, 1], cluster=[*self.cluster_shape_mn, 1],
            stream=stream, min_blocks_per_mp=self.occ, preferred_smem_carveout=100, use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma,
               tma_a_gu: cute.CopyAtom, mA_gu: cute.Tensor, tma_a_d: cute.CopyAtom, mA_d: cute.Tensor,
               tma_b_x: cute.CopyAtom, mB_x: cute.Tensor, tma_b_act: cute.CopyAtom, mB_act: cute.Tensor,
               gAct: cute.Tensor, gY: cute.Tensor, gRes: cute.Tensor, gWn: cute.Tensor,
               gOut: cute.Tensor, gNewRes: cute.Tensor, sync: cute.Pointer, sched: cute.Pointer,
               cluster_layout_vmnk: cute.Layout, a_smem_staged: cute.ComposedLayout,
               b_smem_staged: cute.ComposedLayout):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        v = bid % 2
        pair = bid // 2
        is_leader = v == 0
        row_sched = sched + pair * SCHED_ROW
        n_items = cute.arch.load(row_sched, Int32)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == TMA_A_WARP:
            cpasync.prefetch_descriptor(tma_a_gu)
            cpasync.prefetch_descriptor(tma_a_d)
        if warp_idx == TMA_B_WARP:
            cpasync.prefetch_descriptor(tma_b_x)
            cpasync.prefetch_descriptor(tma_b_act)

        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank)

        @cute.struct
        class SharedStorage:
            ab_bar: cute.struct.MemRange[Int64, self.stages * 2]
            acc_bar: cute.struct.MemRange[Int64, 4]
            tmem_dealloc_mbar: Int64
            dsm_mbar: Int64
            tmem_holding_buf: Int32
            dsm_peer: cute.struct.MemRange[Int32, 2]
            red: cute.struct.MemRange[Float32, 16]
            inv: cute.struct.MemRange[Float32, self.rows]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        ab_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_bar.data_ptr(),
            num_stages=self.stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=2 * (self.a_bytes + self.b_bytes),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_bar.data_ptr(),
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * EPI_WARPS),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem_alloc_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * (1 + EPI_WARPS))
        tmem_dealloc_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=32 * EPI_WARPS)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_alloc_bar, allocator_warp_id=0,
            is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr)
        if cutlass.const_expr(self.use_dsm):
            if tidx == 0:
                cute.arch.mbarrier_init(storage.dsm_mbar.ptr, 1)
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sA = smem.allocate_tensor(element_type=BFloat16, layout=a_smem_staged.outer, byte_alignment=1024,
                                  swizzle=a_smem_staged.inner)
        sB = smem.allocate_tensor(element_type=BFloat16, layout=b_smem_staged.outer, byte_alignment=1024,
                                  swizzle=b_smem_staged.inner)
        sRed = cute.make_tensor(storage.red.data_ptr(), cute.make_layout(16))
        sPeer = cute.make_tensor(storage.dsm_peer.data_ptr(), cute.make_layout(2))
        sInv = cute.make_tensor(storage.inv.data_ptr(), cute.make_layout(self.rows))

        mask_a = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, cta_coord_vmnk, mcast_mode=2)
        mask_b = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, cta_coord_vmnk, mcast_mode=1)

        thr_mma = tiled_mma.get_slice(v)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tiler_a = cute.slice_(self.mma_tiler, (None, 0, None))
        tiler_b = cute.slice_(self.mma_tiler, (0, None, None))
        tAsA, tAgA_gu = cpasync.tma_partition(
            tma_a_gu, cta_coord_vmnk[2], a_cta_layout, cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(cute.local_tile(mA_gu, tiler_a, (None, None, None))), 0, 3))
        _, tAgA_d = cpasync.tma_partition(
            tma_a_d, cta_coord_vmnk[2], a_cta_layout, cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(cute.local_tile(mA_d, tiler_a, (None, None, None))), 0, 3))
        tBsB, tBgB_x = cpasync.tma_partition(
            tma_b_x, cta_coord_vmnk[1], b_cta_layout, cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(cute.local_tile(mB_x, tiler_b, (None, None, None))), 0, 3))
        _, tBgB_act = cpasync.tma_partition(
            tma_b_act, cta_coord_vmnk[1], b_cta_layout, cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(cute.local_tile(mB_act, tiler_b, (None, None, None))), 0, 3))

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((PAIR_M, self.rows))
        acc_fake = tiled_mma.make_fragment_C(acc_shape)

        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if warp_idx == TMA_A_WARP:
            policy = _l2_evict_first()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for it in cutlass.range(n_items, unroll=1):
                role = cute.arch.load(row_sched + 1 + 4 * it, Int32)
                tile = cute.arch.load(row_sched + 2 + 4 * it, Int32)
                k0 = cute.arch.load(row_sched + 3 + 4 * it, Int32)
                nk = cute.arch.load(row_sched + 4 + 4 * it, Int32)
                for k in cutlass.range(nk, unroll=1):
                    ab_pipe.producer_acquire(state, expected_tx=2 * self.a_bytes)
                    if role == 0:
                        if cutlass.const_expr(self.tile_kn):
                            src = tAgA_gu[(None, 0, 0, (k0 + k) * (2 * INTER // PAIR_M) + tile)]
                        else:
                            src = tAgA_gu[(None, tile, k0 + k, 0)]
                        cute.copy(tma_a_gu, src, tAsA[(None, state.index)],
                                  tma_bar_ptr=ab_pipe.producer_get_barrier(state), mcast_mask=mask_a,
                                  cache_policy=policy)
                    else:
                        if cutlass.const_expr(self.tile_kn):
                            src = tAgA_d[(None, 0, 0, (k0 + k) * (HIDDEN // PAIR_M) + tile)]
                        else:
                            src = tAgA_d[(None, tile, k0 + k, 0)]
                        cute.copy(tma_a_d, src, tAsA[(None, state.index)],
                                  tma_bar_ptr=ab_pipe.producer_get_barrier(state), mcast_mask=mask_a,
                                  cache_policy=policy)
                    state.advance()
            ab_pipe.producer_tail(state)

        if warp_idx == TMA_B_WARP:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages)
            for it in cutlass.range(n_items, unroll=1):
                role = cute.arch.load(row_sched + 1 + 4 * it, Int32)
                k0 = cute.arch.load(row_sched + 3 + 4 * it, Int32)
                nk = cute.arch.load(row_sched + 4 + 4 * it, Int32)
                for k in cutlass.range(nk, unroll=1):
                    if role == 1:
                        seen = cute.arch.load(sync + k0 + k, Int32, sem="acquire", scope="gpu")
                        while seen < 2:
                            seen = cute.arch.load(sync + k0 + k, Int32, sem="acquire", scope="gpu")
                        cute.arch.fence_proxy("async.global")
                    ab_pipe.producer_acquire(state, expected_tx=2 * self.b_bytes)
                    if role == 0:
                        cute.copy(tma_b_x, tBgB_x[(None, 0, k0 + k, 0)], tBsB[(None, state.index)],
                                  tma_bar_ptr=ab_pipe.producer_get_barrier(state), mcast_mask=mask_b)
                    else:
                        cute.copy(tma_b_act, tBgB_act[(None, 0, k0 + k, 0)], tBsB[(None, state.index)],
                                  tma_bar_ptr=ab_pipe.producer_get_barrier(state), mcast_mask=mask_b)
                    state.advance()
            ab_pipe.producer_tail(state)

        if warp_idx == MMA_WARP:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            if is_leader:
                cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages)
                acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                num_kblocks = cute.size(tCrA, mode=[2])
                for it in cutlass.range(n_items, unroll=1):
                    nk = cute.arch.load(row_sched + 4 + 4 * it, Int32)
                    acc_pipe.producer_acquire(acc_state)
                    tCtAcc = cute.make_tensor(tmem_ptr + acc_state.index * self.acc_stride, acc_fake.layout)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k in cutlass.range(nk, unroll=1):
                        ab_pipe.consumer_wait(cons)
                        for kb in cutlass.range(num_kblocks, unroll_full=True):
                            crd = (None, None, kb, cons.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[crd], tCrB[crd], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipe.consumer_release(cons)
                        cons.advance()
                    acc_pipe.producer_commit(acc_state)
                    acc_state.advance()
                acc_pipe.producer_tail(acc_state)

        if warp_idx < EPI_WARPS:
            tmem.allocate(self.tmem_cols)
            tmem.relinquish_alloc_permit()
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            acc0 = cute.make_tensor(tmem_ptr, acc_fake.layout)
            t2r_atom = sm100_utils.get_tmem_load_op(
                (BM, self.rows, BK), utils.LayoutEnum.ROW_MAJOR, Float32, Float32, (BM, self.rows), True)
            tiled_t2r = tcgen05.make_tmem_copy(t2r_atom, acc0[((None, None), 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)
            tCcC = thr_mma.partition_C(cute.make_identity_tensor((PAIR_M, self.rows)))
            tDcC = thr_t2r.partition_D(tCcC[((None, None), 0, 0)])
            tDrAcc = cute.make_rmem_tensor(tDcC.shape, Float32)
            if cutlass.const_expr(self.prenorm):
                lane = tidx % 32
                warp = tidx // 32
                base = gRes.iterator.toint()
                first_role = cute.arch.load(row_sched + 1, Int32)
                if first_role == 0:
                    for r in cutlass.range(warp, self.rows, EPI_WARPS, unroll=1):
                        if r < self.valid:
                            parts = cute.make_rmem_tensor((HIDDEN // 256,), Float32)
                            for j in cutlass.range_constexpr(HIDDEN // 256):
                                parts[j] = _ssq8(base + Int64(r * HIDDEN + (j * 32 + lane) * 8) * 2)
                            ssq = Float32(0.0)
                            for j in cutlass.range_constexpr(HIDDEN // 256):
                                ssq = ssq + parts[j]
                            for k in cutlass.range_constexpr(5):
                                ssq = ssq + cute.arch.shuffle_sync_bfly(ssq, offset=16 >> k)
                            if lane == 0:
                                sInv[r] = cute.math.rsqrt(ssq * (1.0 / HIDDEN) + self.pre_eps)
                        else:
                            if lane == 0:
                                sInv[r] = Float32(0.0)
                cute.arch.barrier(barrier_id=4, number_of_threads=32 * EPI_WARPS)
            acc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            for it in cutlass.range(n_items, unroll=1):
                role = cute.arch.load(row_sched + 1 + 4 * it, Int32)
                tile = cute.arch.load(row_sched + 2 + 4 * it, Int32)
                acc_pipe.consumer_wait(acc_cons)
                tAcc = cute.make_tensor(tmem_ptr + acc_cons.index * self.acc_stride, acc_fake.layout)
                tDtAcc = thr_t2r.partition_S(tAcc[((None, None), 0, 0)])
                cute.copy(tiled_t2r, tDtAcc, tDrAcc)
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipe.consumer_release(acc_cons)
                acc_cons.advance()
                if role == 0:
                    if cutlass.const_expr(self.prenorm):
                        for i in cutlass.range_constexpr(cute.size(tDrAcc)):
                            tDrAcc[i] = tDrAcc[i] * sInv[tDcC[i][1]]
                    self.swiglu_store2(tDrAcc, tDcC, gAct, tile)
                    cute.arch.fence_proxy("async.global")
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.barrier(barrier_id=4, number_of_threads=32 * EPI_WARPS)
                    if tidx == 0:
                        cute.arch.atomic_add(sync + tile, Int32(1), sem="release", scope="gpu")
                else:
                    slot = cute.arch.load(sched + (self.ctas // 2 + pair) * SCHED_ROW + 1 + it, Int32)
                    for i in cutlass.range_constexpr(cute.size(tDrAcc)):
                        crd = tDcC[i]
                        gY[crd[1], slot, tile * PAIR_M + crd[0]] = tDrAcc[i]
            tmem_dealloc_bar.arrive_and_wait()
            tmem.free(tmem_ptr)

            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier(barrier_id=4, number_of_threads=32 * EPI_WARPS)
            has_idle_reset = self.valid * self.split < self.ctas
            wait_lim = self.valid * self.split + (1 if has_idle_reset else 0)
            if tidx == 0:
                arrivals = cute.recast_ptr(sync + SYNC_DONE, dtype=Int64)
                ticket = cute.arch.atomic_add(arrivals, Int64(1), sem="acq_rel", scope="gpu")
                if bid < wait_lim:
                    target = ticket - ticket % self.ctas + self.ctas
                    seen = cute.arch.load(arrivals, Int64, sem="acquire", scope="gpu")
                    while seen < target:
                        seen = cute.arch.load(arrivals, Int64, sem="acquire", scope="gpu")
                    cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier(barrier_id=4, number_of_threads=32 * EPI_WARPS)
            if cutlass.const_expr(not self.reduced_tail):
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                if bid < self.valid * self.split:
                    self.scalar_rmsnorm(gY, gRes, gWn, gOut, gNewRes, sRed, sync,
                                        bid // self.split, bid % self.split, tidx)
                if bid == 0 and tidx == 0:
                    for j in cutlass.range_constexpr(NK_FLAGS):
                        cute.arch.store(sync + j, Int32(0))
            elif cutlass.const_expr(has_idle_reset):
                if bid == self.valid * self.split:
                    if tidx < NK_FLAGS:
                        cute.arch.store(sync + tidx, Int32(0))
            else:
                if bid == 0:
                    if tidx < NK_FLAGS:
                        cute.arch.store(sync + tidx, Int32(0))

        if cutlass.const_expr(self.reduced_tail):
            if bid < self.valid * self.split:
                cute.arch.barrier(barrier_id=5, number_of_threads=THREADS)
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                self.add_rmsnorm(gY, gRes, gWn, gOut, gNewRes, sRed, sPeer,
                                 storage.dsm_mbar.ptr, storage.dsm_peer.data_ptr(),
                                 bid // self.split, bid % self.split, cta_rank, tidx)

    @cute.jit
    def swiglu_store2(self, tDrAcc: cute.Tensor, tDcC: cute.Tensor, gAct: cute.Tensor, ptile):
        half = self.rows // 2
        m = tDcC[0][0]
        row = ptile * PAIR_M + m
        within = row % BM
        j = within % 32
        col = (row // BM) * (BM // 2) + (within // 32) * 16 + j % 16
        hi = j // 16
        fh = Float32(hi)
        fl = 1.0 - fh
        for i in cutlass.range_constexpr(half):
            a_lo = tDrAcc[i]
            a_hi = tDrAcc[i + half]
            send = a_hi * fl + a_lo * fh
            recv = cute.arch.shuffle_sync_bfly(send, offset=16)
            mine = a_lo * fl + a_hi * fh
            g = mine * fl + recv * fh
            u = recv * fl + mine * fh
            n = tDcC[i][1] + hi * (tDcC[i + half][1] - tDcC[i][1])
            sig = cute.arch.rcp_approx(1.0 + cute.math.exp(-g, fastmath=True))
            gAct[n, col] = (g * sig * u).to(BFloat16)

    @cute.jit
    def add_rmsnorm(self, gY: cute.Tensor, gRes: cute.Tensor, gWn: cute.Tensor,
                    gOut: cute.Tensor, gNewRes: cute.Tensor, sRed: cute.Tensor, sPeer: cute.Tensor,
                    dsm_mbar_ptr: cute.Pointer, dsm_peer_ptr: cute.Pointer,
                    row, chunk, cta_rank, tidx):
        width = HIDDEN // self.split
        per = width // THREADS
        vec_per = per // 4
        vals = cute.make_rmem_tensor((per,), Float32)
        wns = cute.make_rmem_tensor((per,), Float32)
        y_base = gY.iterator.toint() + Int64(row * self.slots * HIDDEN) * 4
        res_base = gRes.iterator.toint() + Int64(row * HIDDEN) * 2
        wn_base = gWn.iterator.toint()
        new_res_base = gNewRes.iterator.toint() + Int64(row * HIDDEN) * 2
        out_base = gOut.iterator.toint() + Int64(row * HIDDEN) * 2
        slot_bytes = Int64(HIDDEN * 4)
        ssq = Float32(0.0)
        for j in cutlass.range_constexpr(vec_per):
            col = chunk * width + tidx * 4 + j * (THREADS * 4)
            y_addr = y_base + Int64(col) * 4
            a0, a1, a2, a3 = _ld_v4_f32(y_addr)
            for s in cutlass.range_constexpr(self.slots - 1):
                b0, b1, b2, b3 = _ld_v4_f32(y_addr + Int64(s + 1) * slot_bytes)
                a0 = a0 + b0
                a1 = a1 + b1
                a2 = a2 + b2
                a3 = a3 + b3
            r0, r1, r2, r3 = _ld_bf16x4(res_base + Int64(col) * 2)
            w0, w1, w2, w3 = _ld_bf16x4(wn_base + Int64(col) * 2)
            rf0, rf1, rf2, rf3 = _st_bf16x4_ret(
                new_res_base + Int64(col) * 2, r0 + a0, r1 + a1, r2 + a2, r3 + a3)
            vals[4 * j + 0] = rf0
            vals[4 * j + 1] = rf1
            vals[4 * j + 2] = rf2
            vals[4 * j + 3] = rf3
            wns[4 * j + 0] = w0
            wns[4 * j + 1] = w1
            wns[4 * j + 2] = w2
            wns[4 * j + 3] = w3
            ssq = ssq + rf0 * rf0 + rf1 * rf1 + rf2 * rf2 + rf3 * rf3
        for k in cutlass.range_constexpr(5):
            ssq = ssq + cute.arch.shuffle_sync_bfly(ssq, offset=16 >> k)
        if cute.arch.lane_idx() == 0:
            sRed[tidx // 32] = ssq
        cute.arch.barrier(barrier_id=5, number_of_threads=THREADS)
        total = (sRed[0] + sRed[1] + sRed[2] + sRed[3]) + (sRed[4] + sRed[5] + sRed[6] + sRed[7])
        if cutlass.const_expr(self.use_dsm):
            if tidx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(dsm_mbar_ptr, 4)
                cute.arch.store_async_dsmem(dsm_peer_ptr, total.bitcast(Int32), dsm_mbar_ptr, Int32(1) - cta_rank)
                cute.arch.mbarrier_wait(dsm_mbar_ptr, 0)
                peer_total = sPeer[0].bitcast(Float32)
                sRed[8] = (total + peer_total) if chunk == 0 else (peer_total + total)
            cute.arch.barrier(barrier_id=5, number_of_threads=THREADS)
            total = sRed[8]
        inv = cute.math.rsqrt(total * (1.0 / HIDDEN) + self.eps)
        for j in cutlass.range_constexpr(vec_per):
            col = chunk * width + tidx * 4 + j * (THREADS * 4)
            _st_bf16x4(out_base + Int64(col) * 2,
                       vals[4 * j + 0] * inv * wns[4 * j + 0],
                       vals[4 * j + 1] * inv * wns[4 * j + 1],
                       vals[4 * j + 2] * inv * wns[4 * j + 2],
                       vals[4 * j + 3] * inv * wns[4 * j + 3])

    @cute.jit
    def scalar_rmsnorm(self, gY: cute.Tensor, gRes: cute.Tensor, gWn: cute.Tensor, gOut: cute.Tensor,
                    gNewRes: cute.Tensor, sRed: cute.Tensor, sync: cute.Pointer, row, chunk, tidx):
        # this CTA's `chunk` of `row` (all of it when split is 1): y is the sum of the row's slots in slot order
        width = HIDDEN // self.split
        per = width // (32 * EPI_WARPS)
        vals = cute.make_rmem_tensor((per,), Float32)
        rres = cute.make_rmem_tensor((per,), Float32)
        wns = cute.make_rmem_tensor((per,), Float32)
        for j in cutlass.range_constexpr(per):
            col = chunk * width + tidx + j * 32 * EPI_WARPS
            acc = Float32(0.0) + gY[row, 0, col]
            for s in cutlass.range_constexpr(self.slots - 1):
                acc = acc + gY[row, s + 1, col]
            vals[j] = acc
            rres[j] = gRes[row, col].to(Float32)
            wns[j] = gWn[col].to(Float32)
        ssq = Float32(0.0)
        for j in cutlass.range_constexpr(per):
            col = chunk * width + tidx + j * 32 * EPI_WARPS
            rb = (rres[j] + vals[j]).to(BFloat16)
            gNewRes[row, col] = rb
            rf = rb.to(Float32)
            vals[j] = rf
            ssq = ssq + rf * rf
        for k in cutlass.range_constexpr(5):
            ssq = ssq + cute.arch.shuffle_sync_bfly(ssq, offset=16 >> k)
        if cute.arch.lane_idx() == 0:
            sRed[tidx // 32] = ssq
        cute.arch.barrier(barrier_id=4, number_of_threads=32 * EPI_WARPS)
        total = sRed[0] + sRed[1] + sRed[2] + sRed[3]
        if cutlass.const_expr(self.split > 1):
            # the row's chunks exchange their sums of squares through the spare slot and a per-row arrival
            # counter (as the grid ticket: monotonic, never reset), then each adds them in chunk order
            if tidx == 0:
                gY[0, self.slots, row * self.split + chunk] = total
                cute.arch.fence_acq_rel_gpu()
                ticket = cute.arch.atomic_add(sync + SYNC_ROW + row, Int32(1), sem="acq_rel", scope="gpu")
                target = (ticket | (self.split - 1)) + Int32(1)
                seen = cute.arch.load(sync + SYNC_ROW + row, Int32, sem="acquire", scope="gpu")
                while seen != target:
                    seen = cute.arch.load(sync + SYNC_ROW + row, Int32, sem="acquire", scope="gpu")
                cute.arch.fence_acq_rel_gpu()
                whole = Float32(0.0)
                for c in cutlass.range_constexpr(self.split):
                    whole = whole + gY[0, self.slots, row * self.split + c]
                sRed[4] = whole
            cute.arch.barrier(barrier_id=4, number_of_threads=32 * EPI_WARPS)
            total = sRed[4]
        inv = cute.math.rsqrt(total * (1.0 / HIDDEN) + self.eps)
        for j in cutlass.range_constexpr(per):
            col = chunk * width + tidx + j * 32 * EPI_WARPS
            gOut[row, col] = (vals[j] * inv * wns[j]).to(BFloat16)
