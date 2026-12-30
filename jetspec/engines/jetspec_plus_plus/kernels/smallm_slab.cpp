// Standalone cuBLASLt candidates on the actual column-major operand descriptors.
#include <cublasLt.h>
#include <cstdint>
#include <cstring>
#include <vector>

struct Plans {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulPreference_t pref{};
    std::vector<cublasLtMatmulAlgo_t> algorithms;
    std::vector<size_t> workspaces;
    ~Plans() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};

#define CHECK(expr) do { auto rc = (expr); if (rc != CUBLAS_STATUS_SUCCESS) return -int(rc); } while (0)
static cublasStatus_t set_batch(cublasLtMatrixLayout_t layout, int count, int64_t stride) {
    auto rc = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                &count, sizeof(count));
    if (rc != CUBLAS_STATUS_SUCCESS) return rc;
    return cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                            &stride, sizeof(stride));
}
extern "C" int prepare(Plans **out, int m, int n, int k, int kn, int slab, size_t bytes) {
    auto *p = *out = new Plans;
    CHECK(cublasLtCreate(&p->handle));
    CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t trans = kn ? CUBLAS_OP_N : CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    const int groups = n / slab;
    CHECK(cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, kn ? slab : k, kn ? k : slab, kn ? slab : k));
    CHECK(cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, slab, m, n));
    if (groups > 1) {
        CHECK(set_batch(p->a, groups, int64_t(k)*slab));
        CHECK(set_batch(p->b, groups, 0));
        CHECK(set_batch(p->c, groups, slab));
    }
    CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                               &bytes, sizeof(bytes)));
    for (int rows : {m, 8, 32, 96}) {
        // The probe layouts are destroyed on every path; a setup failure returns its status.
        cublasLtMatrixLayout_t b{}, c{};
        auto setup = cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, rows, k);
        if (setup == CUBLAS_STATUS_SUCCESS) setup = cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, slab, rows, n);
        if (setup == CUBLAS_STATUS_SUCCESS && groups > 1) setup = set_batch(b, groups, 0);
        if (setup == CUBLAS_STATUS_SUCCESS && groups > 1) setup = set_batch(c, groups, slab);
        cublasLtMatmulHeuristicResult_t results[32]{};
        int count = 0;
        auto status = setup;
        if (setup == CUBLAS_STATUS_SUCCESS)
            status = cublasLtMatmulAlgoGetHeuristic(p->handle, p->op, p->a, b, c, c,
                                                    p->pref, 32, results, &count);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (setup != CUBLAS_STATUS_SUCCESS) return -int(setup);
        if (status != CUBLAS_STATUS_SUCCESS) continue;
        for (int i = 0; i < count; ++i) {
            const auto &candidate = results[i].algo;
            bool duplicate = false;
            for (const auto &a : p->algorithms)
                if (std::memcmp(&a, &candidate, sizeof(a)) == 0) duplicate = true;
            if (duplicate) continue;
            cublasLtMatmulHeuristicResult_t check{};
            if (cublasLtMatmulAlgoCheck(p->handle, p->op, p->a, p->b, p->c, p->c,
                                       &candidate, &check) == CUBLAS_STATUS_SUCCESS &&
                check.state == CUBLAS_STATUS_SUCCESS && check.workspaceSize <= bytes) {
                p->algorithms.push_back(candidate);
                p->workspaces.push_back(check.workspaceSize);
            }
        }
    }
    return int(p->algorithms.size());
}
extern "C" int launch(Plans *p, int index, const void *x, const void *weight,
                      void *y, int residual, void *workspace, size_t bytes, cudaStream_t stream) {
    float alpha = 1.f, beta = float(residual);
    return int(cublasLtMatmul(p->handle, p->op, &alpha, weight, p->a, x, p->b, &beta, y,
                              p->c, y, p->c, &p->algorithms.at(index), workspace, bytes, stream));
}
extern "C" void release(Plans *p) { delete p; }
extern "C" size_t lt_version() { return cublasLtGetVersion(); }
// The configuration attributes of one planned algorithm, in smallm_slab.ALGO_FIELDS order.
extern "C" int algo_config(Plans *p, int index, int64_t *out) {
    const cublasLtMatmulAlgoConfigAttributes_t fields[] = {
        CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
        CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_STAGES_ID,
        CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
    const auto &algo = p->algorithms.at(index);
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        size_t size = 0;
        uint64_t value = 0;
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&algo, fields[i], nullptr, 0, &size));
        if (size > sizeof(value)) return -1;
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&algo, fields[i], &value, size, &size));
        out[i] = int64_t(value);
    }
    return 0;
}
extern "C" size_t workspace_bytes(Plans *p, int index) { return p->workspaces.at(index); }
