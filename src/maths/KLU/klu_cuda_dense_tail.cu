/* ========================================================================== */
/* === NVIDIA CUDA Dense-Tail KLU Refactor Accelerator (FP32/Ozaki64 + LU) == */
/* ========================================================================== */
/* Offloads the dense / semi-dense trailing Schur-complement supernode (S x S)
 * of giant VLSI BTF blocks to NVIDIA CUDA GPUs:
 *   1. GPU-resident FP64 D_prev (S x S) with incremental sparse delta updates
 *   2. Step 2B-2: D_prev -= L21_heavy * U12_heavy (full & incremental)
 *      - FP32 mode (default on consumer Blackwell/Ada/Ampere): 10+ TFLOP/s
 *        cublasSgemm with FP64 accumulation into D_prev
 *      - Ozaki FP64 mode: cuBLAS 13.3 Fixed-Point FP64 Emulation (~1.5 TFLOP/s)
 *      - Native FP64 mode: IEEE-754 cublasDgemm
 *   3. Step 2B-3: 2-level recursive blocked unpivoted dense LU of D (S x S)
 *      100% on GPU, with automatic Ozaki64/FP64 fallback from untouched FP64
 *      d_D_prev if FP32 encounters any NaN/Inf/zero-pivot.
 *
 * Runtime controls:
 *   NGSPICE_CUDA_MODE=fp32|ozaki|fp64   (default: fp32)
 *   NGSPICE_CUDA_OZAKI_BITS=48..96      (default: 64)
 *   NGSPICE_NO_CUDA_KLU=1               (disable CUDA dense-tail) */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define KLU_CUDA_NB_OUTER  256
#define KLU_CUDA_NB_INNER  32
#define KLU_CUDA_CUBLAS_WS (128ULL * 1024ULL * 1024ULL)

enum KLUCudaMode {
    KLU_CUDA_MODE_FP64  = 0,
    KLU_CUDA_MODE_OZAKI = 1,
    KLU_CUDA_MODE_FP32  = 2
};

struct KLUCudaDenseCtx {
    int S;
    int K_heavy;
    int kc;
    int n_sms;
    int coop_blocks_f64;
    int coop_blocks_f32;
    int mode;
    int ozaki_bits;
    int approx_used_ever;
    unsigned long long fp32_fallbacks;

    cublasHandle_t cublas;
    cudaStream_t stream;
    void *d_cublas_ws;

    /* Device FP64 buffers */
    double *d_D_prev;    /* [S * S] col-major (always exact/FP64) */
    double *d_D;         /* [S * S] col-major */
    double *d_A_panel;   /* [S * kc] col-major */
    double *d_B_panel;   /* [kc * S] col-major */
    double *d_C_tmp;     /* [S * S] col-major */

    /* Device FP32 buffers (reused for fast 10 TFLOP/s FP32 path) */
    float  *d_D_f32;     /* [S * S] col-major */
    float  *d_A_f32;     /* [S * kc] col-major */
    float  *d_B_f32;     /* [kc * S] col-major */
    float  *d_C_f32;     /* [S * S] col-major */

    int    *d_col_list;  /* [S] */
    int    *d_sing_info; /* [2]: [0]=min_sing_local_col, [1]=has_nan_or_inf */
    double *d_x_tail;    /* [S] device vector for dense-tail L22/U22 TRSV */
    int     d_lu_valid;  /* 1 iff d_D holds current factored L22+U22 */

    /* Pinned host staging buffers */
    double *h_D_pin;     /* [S * S] */
    double *h_A_pin;     /* [S * kc] */
    double *h_B_pin;     /* [kc * S] */
    int    *h_col_pin;   /* [S] */
    double *h_x_pin;     /* [S] pinned host vector for TRSV */
};

/* --- Conversion & Accumulation Kernels --- */
__global__ void klu_cuda_f64_to_f32_kernel(
    float * __restrict__ dst, const double * __restrict__ src, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride)
        dst[i] = (float)src[i];
}

__global__ void klu_cuda_f32_to_f64_kernel(
    double * __restrict__ dst, const float * __restrict__ src, size_t n, int * __restrict__ d_sing_info)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int local_bad = 0;
    for (size_t i = idx; i < n; i += stride) {
        float v = src[i];
        if (!isfinite(v)) local_bad = 1;
        dst[i] = (double)v;
    }
    if (local_bad) d_sing_info[1] = 1;
}

__global__ void klu_cuda_sub_f32_into_f64_kernel(
    double * __restrict__ dst, const float * __restrict__ src, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride)
        dst[i] -= (double)src[i];
}

__global__ void klu_cuda_sub_f32_cols_into_f64_kernel(
    double * __restrict__ D_prev, const float * __restrict__ delta_f32,
    const int * __restrict__ col_list, int S, int n_cols)
{
    int bx = blockIdx.x;
    if (bx >= n_cols) return;
    int r = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= S) return;
    int c = col_list[bx];
    D_prev[(size_t)c * (size_t)S + r] -= (double)delta_f32[(size_t)bx * (size_t)S + r];
}

/* D_prev(:, col_list[bx]) += sign * delta(:, bx) */
__global__ void klu_cuda_axpy_cols_kernel(
    double * __restrict__ D_prev, const double * __restrict__ delta,
    const int * __restrict__ col_list, int S, int n_cols, double sign)
{
    int bx = blockIdx.x;
    if (bx >= n_cols) return;
    int r = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= S) return;
    int c = col_list[bx];
    D_prev[(size_t)c * (size_t)S + r] += sign * delta[(size_t)bx * (size_t)S + r];
}

/* --- Cooperative Multi-SM Unpivoted Panel LU (FP64) --- */
__global__ void klu_cuda_panel_lu_coop_f64(
    double * __restrict__ D, int S, int kb0, int kb, int * __restrict__ d_sing_info)
{
    cg::grid_group grid = cg::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    __shared__ double s_u[KLU_CUDA_NB_INNER];

    for (int j = 0; j < kb; j++) {
        int col = kb0 + j;
        double *dc = D + (size_t)col * (size_t)S;
        double piv = dc[col];
        if (piv == 0.0 || !isfinite(piv)) {
            if (tid == 0) {
                if (piv == 0.0) atomicMin(&d_sing_info[0], col);
                d_sing_info[1] = 1;
            }
            grid.sync();
            continue;
        }
        double inv_piv = 1.0 / piv;
        for (int i = col + 1 + tid; i < S; i += stride)
            dc[i] *= inv_piv;
        grid.sync();

        int rem_panel = kb - 1 - j;
        if (rem_panel > 0) {
            for (int k = threadIdx.x; k < rem_panel; k += blockDim.x)
                s_u[k] = D[(size_t)(col + 1 + k) * (size_t)S + col];
            __syncthreads();
            for (int i = col + 1 + tid; i < S; i += stride) {
                double lv = dc[i];
                if (lv != 0.0) {
                    for (int k = 0; k < rem_panel; k++) {
                        double u = s_u[k];
                        if (u != 0.0)
                            D[(size_t)(col + 1 + k) * (size_t)S + i] -= lv * u;
                    }
                }
            }
            grid.sync();
        }
    }
}

/* --- Cooperative Multi-SM Unpivoted Panel LU (FP32) --- */
__global__ void klu_cuda_panel_lu_coop_f32(
    float * __restrict__ D, int S, int kb0, int kb, int * __restrict__ d_sing_info)
{
    cg::grid_group grid = cg::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    __shared__ float s_u[KLU_CUDA_NB_INNER];

    for (int j = 0; j < kb; j++) {
        int col = kb0 + j;
        float *dc = D + (size_t)col * (size_t)S;
        float piv = dc[col];
        if (piv == 0.0f || !isfinite(piv)) {
            if (tid == 0) {
                if (piv == 0.0f) atomicMin(&d_sing_info[0], col);
                d_sing_info[1] = 1;
            }
            grid.sync();
            continue;
        }
        float inv_piv = 1.0f / piv;
        for (int i = col + 1 + tid; i < S; i += stride)
            dc[i] *= inv_piv;
        grid.sync();

        int rem_panel = kb - 1 - j;
        if (rem_panel > 0) {
            for (int k = threadIdx.x; k < rem_panel; k += blockDim.x)
                s_u[k] = D[(size_t)(col + 1 + k) * (size_t)S + col];
            __syncthreads();
            for (int i = col + 1 + tid; i < S; i += stride) {
                float lv = dc[i];
                if (lv != 0.0f) {
                    for (int k = 0; k < rem_panel; k++) {
                        float u = s_u[k];
                        if (u != 0.0f)
                            D[(size_t)(col + 1 + k) * (size_t)S + i] -= lv * u;
                    }
                }
            }
            grid.sync();
        }
    }
}

static inline void klu_cuda_set_gemm_math_f64(KLUCudaDenseCtx *ctx, int M, int N, int K)
{
#if defined(CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH)
    if (ctx->mode != KLU_CUDA_MODE_FP64 && M >= 256 && N >= 256 && K >= 64) {
        cublasSetMathMode(ctx->cublas, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
        cublasSetEmulationStrategy(ctx->cublas, CUBLAS_EMULATION_STRATEGY_EAGER);
        cublasSetFixedPointEmulationMantissaControl(ctx->cublas, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
        cublasSetFixedPointEmulationMaxMantissaBitCount(ctx->cublas, ctx->ozaki_bits);
        ctx->approx_used_ever = 1;
        return;
    }
#endif
    cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
}

static void klu_cuda_dense_lu_f64(KLUCudaDenseCtx *ctx, int *min_sing_local_out, int *has_nan_out)
{
    int S = ctx->S;
    size_t s2_bytes = (size_t)S * (size_t)S * sizeof(double);
    int sing_init[2] = { S, 0 };
    cudaMemcpyAsync(ctx->d_sing_info, sing_init, 2 * sizeof(int),
                    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_D, ctx->d_D_prev, s2_bytes,
                    cudaMemcpyDeviceToDevice, ctx->stream);

    const double one = 1.0, minus_one = -1.0;

    for (int kb0 = 0; kb0 < S; kb0 += KLU_CUDA_NB_OUTER) {
        int kb = (kb0 + KLU_CUDA_NB_OUTER <= S) ? KLU_CUDA_NB_OUTER : (S - kb0);

        for (int s0 = 0; s0 < kb; s0 += KLU_CUDA_NB_INNER) {
            int sub = (s0 + KLU_CUDA_NB_INNER <= kb) ? KLU_CUDA_NB_INNER : (kb - s0);
            int p_col = kb0 + s0;
            void *args[] = { &ctx->d_D, &ctx->S, &p_col, &sub, &ctx->d_sing_info };
            cudaLaunchCooperativeKernel((void *)klu_cuda_panel_lu_coop_f64,
                                        dim3(ctx->coop_blocks_f64), dim3(256), args, 0, ctx->stream);

            int p_rem_cols = kb - (s0 + sub);
            if (p_rem_cols <= 0) break;

            cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
            cublasDtrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                        sub, p_rem_cols, &one,
                        ctx->d_D + (size_t)p_col * (size_t)S + p_col, S,
                        ctx->d_D + (size_t)(p_col + sub) * (size_t)S + p_col, S);

            int p_rem_rows = S - (p_col + sub);
            if (p_rem_rows > 0) {
                cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            p_rem_rows, p_rem_cols, sub,
                            &minus_one,
                            ctx->d_D + (size_t)p_col * (size_t)S + (p_col + sub), S,
                            ctx->d_D + (size_t)(p_col + sub) * (size_t)S + p_col, S,
                            &one,
                            ctx->d_D + (size_t)(p_col + sub) * (size_t)S + (p_col + sub), S);
            }
        }

        int rem = S - (kb0 + kb);
        if (rem <= 0) break;

        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
        cublasDtrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                    CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                    kb, rem, &one,
                    ctx->d_D + (size_t)kb0 * (size_t)S + kb0, S,
                    ctx->d_D + (size_t)(kb0 + kb) * (size_t)S + kb0, S);

        klu_cuda_set_gemm_math_f64(ctx, rem, rem, kb);
        cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    rem, rem, kb,
                    &minus_one,
                    ctx->d_D + (size_t)kb0 * (size_t)S + (kb0 + kb), S,
                    ctx->d_D + (size_t)(kb0 + kb) * (size_t)S + kb0, S,
                    &one,
                    ctx->d_D + (size_t)(kb0 + kb) * (size_t)S + (kb0 + kb), S);
    }

    int h_sing[2] = { S, 0 };
    cudaMemcpyAsync(ctx->h_D_pin, ctx->d_D, s2_bytes, cudaMemcpyDeviceToHost, ctx->stream);
    cudaMemcpyAsync(h_sing, ctx->d_sing_info, 2 * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
    cudaStreamSynchronize(ctx->stream);
    *min_sing_local_out = h_sing[0];
    *has_nan_out = h_sing[1];
}

extern "C" {

void *klu_cuda_ctx_create(int S, int K_heavy, int kc)
{
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0)
        return NULL;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess)
        return NULL;

    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)calloc(1, sizeof(KLUCudaDenseCtx));
    if (!ctx) return NULL;
    ctx->S = S;
    ctx->K_heavy = K_heavy;
    ctx->kc = kc;
    ctx->n_sms = prop.multiProcessorCount;
    int sm_target = ctx->n_sms;
    const char *env_sm = getenv("NGSPICE_CUDA_SM_COUNT");
    if (env_sm != NULL) {
        int v = atoi(env_sm);
        if (v >= 1 && v <= ctx->n_sms) sm_target = v;
    }
    ctx->n_sms = sm_target;

    ctx->coop_blocks_f64 = ctx->n_sms;
    ctx->coop_blocks_f32 = ctx->n_sms;
    if (prop.cooperativeLaunch) {
        int mb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, klu_cuda_panel_lu_coop_f64, 256, 0) == cudaSuccess && mb > 0)
            ctx->coop_blocks_f64 = ctx->n_sms * (mb > 2 ? 2 : mb);
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, klu_cuda_panel_lu_coop_f32, 256, 0) == cudaSuccess && mb > 0)
            ctx->coop_blocks_f32 = ctx->n_sms * (mb > 2 ? 2 : mb);
    }

    /* Mode selection: default fp32 (10 TFLOP/s Blackwell FP32 GEMM/LU + FP64 GPU D_prev +
     * 1-step FP64 iterative refinement + automatic Ozaki64 fallback on NaN/Inf/zero-pivot). */
    ctx->mode = KLU_CUDA_MODE_FP32;
    const char *env_mode = getenv("NGSPICE_CUDA_MODE");
    if (env_mode != NULL) {
        if (strcmp(env_mode, "fp64") == 0 || strcmp(env_mode, "native") == 0)
            ctx->mode = KLU_CUDA_MODE_FP64;
        else if (strcmp(env_mode, "ozaki") == 0)
            ctx->mode = KLU_CUDA_MODE_OZAKI;
        else if (strcmp(env_mode, "fp32") == 0)
            ctx->mode = KLU_CUDA_MODE_FP32;
    }
    if (getenv("NGSPICE_CUDA_FP64_NATIVE") != NULL)
        ctx->mode = KLU_CUDA_MODE_FP64;

    ctx->ozaki_bits = 56;
    const char *env_bits = getenv("NGSPICE_CUDA_OZAKI_BITS");
    if (env_bits != NULL) {
        int b = atoi(env_bits);
        if (b >= 48 && b <= 96) ctx->ozaki_bits = b;
    }

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) goto fail;
    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (cublasSetStream(ctx->cublas, ctx->stream) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (env_sm != NULL) {
        cublasSetSmCountTarget(ctx->cublas, ctx->n_sms);
    }

    if (cudaMalloc(&ctx->d_cublas_ws, KLU_CUDA_CUBLAS_WS) == cudaSuccess)
        cublasSetWorkspace(ctx->cublas, ctx->d_cublas_ws, KLU_CUDA_CUBLAS_WS);

    {
        size_t s2_f64  = (size_t)S * (size_t)S * sizeof(double);
        size_t pan_f64 = (size_t)S * (size_t)kc * sizeof(double);
        size_t s2_f32  = (size_t)S * (size_t)S * sizeof(float);
        size_t pan_f32 = (size_t)S * (size_t)kc * sizeof(float);

        if (cudaMalloc(&ctx->d_D_prev,    s2_f64) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_D,         s2_f64) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_A_panel,   pan_f64) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_B_panel,   pan_f64) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_C_tmp,     s2_f64) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_D_f32,     s2_f32) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_A_f32,     pan_f32) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_B_f32,     pan_f32) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_C_f32,     s2_f32) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_col_list,  (size_t)S * sizeof(int)) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_sing_info, 2 * sizeof(int)) != cudaSuccess) goto fail;
        if (cudaMalloc(&ctx->d_x_tail,    (size_t)S * sizeof(double)) != cudaSuccess) goto fail;

        if (cudaMallocHost(&ctx->h_D_pin,   s2_f64) != cudaSuccess) goto fail;
        if (cudaMallocHost(&ctx->h_A_pin,   pan_f64) != cudaSuccess) goto fail;
        if (cudaMallocHost(&ctx->h_B_pin,   pan_f64) != cudaSuccess) goto fail;
        if (cudaMallocHost(&ctx->h_col_pin, (size_t)S * sizeof(int)) != cudaSuccess) goto fail;
        if (cudaMallocHost(&ctx->h_x_pin,   (size_t)S * sizeof(double)) != cudaSuccess) goto fail;
    }

    if (getenv("NGSPICE_KLU_PROF") != NULL) {
        const char *mstr = (ctx->mode == KLU_CUDA_MODE_FP32) ? "fp32+ir" :
                           (ctx->mode == KLU_CUDA_MODE_OZAKI ? "ozaki" : "fp64");
        fprintf(stderr,
            "[KLU_CUDA_INIT] GPU=%s (sm_%d%d, %d SMs) S=%d K_heavy=%d kc=%d mode=%s(ozaki_bits=%d)\n",
            prop.name, prop.major, prop.minor, ctx->n_sms,
            S, K_heavy, kc, mstr, ctx->ozaki_bits);
    }
    return ctx;

fail:
    if (ctx) {
        if (ctx->h_x_pin)     cudaFreeHost(ctx->h_x_pin);
        if (ctx->h_col_pin)   cudaFreeHost(ctx->h_col_pin);
        if (ctx->h_B_pin)     cudaFreeHost(ctx->h_B_pin);
        if (ctx->h_A_pin)     cudaFreeHost(ctx->h_A_pin);
        if (ctx->h_D_pin)     cudaFreeHost(ctx->h_D_pin);
        if (ctx->d_x_tail)    cudaFree(ctx->d_x_tail);
        if (ctx->d_sing_info) cudaFree(ctx->d_sing_info);
        if (ctx->d_col_list)  cudaFree(ctx->d_col_list);
        if (ctx->d_C_f32)     cudaFree(ctx->d_C_f32);
        if (ctx->d_B_f32)     cudaFree(ctx->d_B_f32);
        if (ctx->d_A_f32)     cudaFree(ctx->d_A_f32);
        if (ctx->d_D_f32)     cudaFree(ctx->d_D_f32);
        if (ctx->d_C_tmp)     cudaFree(ctx->d_C_tmp);
        if (ctx->d_B_panel)   cudaFree(ctx->d_B_panel);
        if (ctx->d_A_panel)   cudaFree(ctx->d_A_panel);
        if (ctx->d_D)         cudaFree(ctx->d_D);
        if (ctx->d_D_prev)    cudaFree(ctx->d_D_prev);
        if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
        if (ctx->cublas)      cublasDestroy(ctx->cublas);
        if (ctx->stream)      cudaStreamDestroy(ctx->stream);
        free(ctx);
    }
    return NULL;
}

void klu_cuda_ctx_destroy(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    if (!ctx) return;
    cudaStreamSynchronize(ctx->stream);
    if (ctx->fp32_fallbacks > 0 && getenv("NGSPICE_KLU_PROF") != NULL) {
        fprintf(stderr, "[KLU_CUDA_PROF] fp32_fallbacks=%llu\n", ctx->fp32_fallbacks);
    }
    if (ctx->h_x_pin)     cudaFreeHost(ctx->h_x_pin);
    if (ctx->h_col_pin)   cudaFreeHost(ctx->h_col_pin);
    if (ctx->h_B_pin)     cudaFreeHost(ctx->h_B_pin);
    if (ctx->h_A_pin)     cudaFreeHost(ctx->h_A_pin);
    if (ctx->h_D_pin)     cudaFreeHost(ctx->h_D_pin);
    if (ctx->d_x_tail)    cudaFree(ctx->d_x_tail);
    if (ctx->d_sing_info) cudaFree(ctx->d_sing_info);
    if (ctx->d_col_list)  cudaFree(ctx->d_col_list);
    if (ctx->d_C_f32)     cudaFree(ctx->d_C_f32);
    if (ctx->d_B_f32)     cudaFree(ctx->d_B_f32);
    if (ctx->d_A_f32)     cudaFree(ctx->d_A_f32);
    if (ctx->d_D_f32)     cudaFree(ctx->d_D_f32);
    if (ctx->d_C_tmp)     cudaFree(ctx->d_C_tmp);
    if (ctx->d_B_panel)   cudaFree(ctx->d_B_panel);
    if (ctx->d_A_panel)   cudaFree(ctx->d_A_panel);
    if (ctx->d_D)         cudaFree(ctx->d_D);
    if (ctx->d_D_prev)    cudaFree(ctx->d_D_prev);
    if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
    if (ctx->cublas)      cublasDestroy(ctx->cublas);
    if (ctx->stream)      cudaStreamDestroy(ctx->stream);
    free(ctx);
}

double *klu_cuda_get_h_D_pin(void *vctx)   { return ((KLUCudaDenseCtx *)vctx)->h_D_pin; }
double *klu_cuda_get_h_A_pin(void *vctx)   { return ((KLUCudaDenseCtx *)vctx)->h_A_pin; }
double *klu_cuda_get_h_B_pin(void *vctx)   { return ((KLUCudaDenseCtx *)vctx)->h_B_pin; }
int    *klu_cuda_get_h_col_pin(void *vctx) { return ((KLUCudaDenseCtx *)vctx)->h_col_pin; }
int     klu_cuda_used_ozaki(void *vctx)    { return ((KLUCudaDenseCtx *)vctx)->approx_used_ever; }

void klu_cuda_upload_D_prev_full(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    size_t bytes = (size_t)ctx->S * (size_t)ctx->S * sizeof(double);
    cudaMemcpyAsync(ctx->d_D_prev, ctx->h_D_pin, bytes, cudaMemcpyHostToDevice, ctx->stream);
}

void klu_cuda_add_D_prev_cols(void *vctx, int n_cols)
{
    if (n_cols <= 0) return;
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    cudaMemcpyAsync(ctx->d_C_tmp, ctx->h_D_pin, (size_t)n_cols * (size_t)S * sizeof(double),
                    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_col_list, ctx->h_col_pin, (size_t)n_cols * sizeof(int),
                    cudaMemcpyHostToDevice, ctx->stream);
    dim3 grid(n_cols, (S + 255) / 256);
    klu_cuda_axpy_cols_kernel<<<grid, 256, 0, ctx->stream>>>(
        ctx->d_D_prev, ctx->d_C_tmp, ctx->d_col_list, S, n_cols, 1.0);
}

void klu_cuda_schur_gemm_contig(void *vctx, int kb)
{
    if (kb <= 0) return;
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    size_t pan_n = (size_t)S * (size_t)kb;
    cudaMemcpyAsync(ctx->d_A_panel, ctx->h_A_pin, pan_n * sizeof(double),
                    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_B_panel, ctx->h_B_pin, pan_n * sizeof(double),
                    cudaMemcpyHostToDevice, ctx->stream);

    if (ctx->mode == KLU_CUDA_MODE_FP32) {
        int blks = ctx->n_sms * 8;
        klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_A_f32, ctx->d_A_panel, pan_n);
        klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_B_f32, ctx->d_B_panel, pan_n);
        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
        const float one = 1.0f, zero = 0.0f;
        cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, kb, &one, ctx->d_A_f32, S, ctx->d_B_f32, kb, &zero, ctx->d_C_f32, S);
        klu_cuda_sub_f32_into_f64_kernel<<<blks, 256, 0, ctx->stream>>>(
            ctx->d_D_prev, ctx->d_C_f32, (size_t)S * (size_t)S);
        ctx->approx_used_ever = 1;
    } else {
        klu_cuda_set_gemm_math_f64(ctx, S, S, kb);
        const double minus_one = -1.0, one = 1.0;
        cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, kb, &minus_one, ctx->d_A_panel, S, ctx->d_B_panel, kb, &one, ctx->d_D_prev, S);
    }
}

void klu_cuda_schur_gemm_indexed(void *vctx, int kb, int n_cols)
{
    if (kb <= 0 || n_cols <= 0) return;
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    size_t a_n = (size_t)S * (size_t)kb;
    size_t b_n = (size_t)kb * (size_t)n_cols;
    cudaMemcpyAsync(ctx->d_A_panel, ctx->h_A_pin, a_n * sizeof(double),
                    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_B_panel, ctx->h_B_pin, b_n * sizeof(double),
                    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_col_list, ctx->h_col_pin, (size_t)n_cols * sizeof(int),
                    cudaMemcpyHostToDevice, ctx->stream);

    if (ctx->mode == KLU_CUDA_MODE_FP32) {
        int blks = ctx->n_sms * 8;
        klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_A_f32, ctx->d_A_panel, a_n);
        klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_B_f32, ctx->d_B_panel, b_n);
        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
        const float one = 1.0f, zero = 0.0f;
        cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, n_cols, kb, &one, ctx->d_A_f32, S, ctx->d_B_f32, kb, &zero, ctx->d_C_f32, S);
        dim3 grid(n_cols, (S + 255) / 256);
        klu_cuda_sub_f32_cols_into_f64_kernel<<<grid, 256, 0, ctx->stream>>>(
            ctx->d_D_prev, ctx->d_C_f32, ctx->d_col_list, S, n_cols);
        ctx->approx_used_ever = 1;
    } else {
        klu_cuda_set_gemm_math_f64(ctx, S, n_cols, kb);
        const double one = 1.0, zero = 0.0;
        cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, n_cols, kb, &one, ctx->d_A_panel, S, ctx->d_B_panel, kb, &zero, ctx->d_C_tmp, S);
        dim3 grid(n_cols, (S + 255) / 256);
        klu_cuda_axpy_cols_kernel<<<grid, 256, 0, ctx->stream>>>(
            ctx->d_D_prev, ctx->d_C_tmp, ctx->d_col_list, S, n_cols, -1.0);
    }
}

void klu_cuda_sync(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    cudaStreamSynchronize(ctx->stream);
}

int klu_cuda_dense_lu_exec(void *vctx, int *min_sing_local_out, int *has_nan_out)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;

    if (ctx->mode == KLU_CUDA_MODE_FP32) {
        size_t s2 = (size_t)S * (size_t)S;
        int blks = ctx->n_sms * 8;
        int sing_init[2] = { S, 0 };
        cudaMemcpyAsync(ctx->d_sing_info, sing_init, 2 * sizeof(int),
                        cudaMemcpyHostToDevice, ctx->stream);
        klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_D_f32, ctx->d_D_prev, s2);

        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
        const float one = 1.0f, minus_one = -1.0f;

        for (int kb0 = 0; kb0 < S; kb0 += KLU_CUDA_NB_OUTER) {
            int kb = (kb0 + KLU_CUDA_NB_OUTER <= S) ? KLU_CUDA_NB_OUTER : (S - kb0);

            for (int s0 = 0; s0 < kb; s0 += KLU_CUDA_NB_INNER) {
                int sub = (s0 + KLU_CUDA_NB_INNER <= kb) ? KLU_CUDA_NB_INNER : (kb - s0);
                int p_col = kb0 + s0;
                void *args[] = { &ctx->d_D_f32, &ctx->S, &p_col, &sub, &ctx->d_sing_info };
                cudaLaunchCooperativeKernel((void *)klu_cuda_panel_lu_coop_f32,
                                            dim3(ctx->coop_blocks_f32), dim3(256), args, 0, ctx->stream);

                int p_rem_cols = kb - (s0 + sub);
                if (p_rem_cols <= 0) break;

                cublasStrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                            CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                            sub, p_rem_cols, &one,
                            ctx->d_D_f32 + (size_t)p_col * (size_t)S + p_col, S,
                            ctx->d_D_f32 + (size_t)(p_col + sub) * (size_t)S + p_col, S);

                int p_rem_rows = S - (p_col + sub);
                if (p_rem_rows > 0) {
                    cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                p_rem_rows, p_rem_cols, sub,
                                &minus_one,
                                ctx->d_D_f32 + (size_t)p_col * (size_t)S + (p_col + sub), S,
                                ctx->d_D_f32 + (size_t)(p_col + sub) * (size_t)S + p_col, S,
                                &one,
                                ctx->d_D_f32 + (size_t)(p_col + sub) * (size_t)S + (p_col + sub), S);
                }
            }

            int rem = S - (kb0 + kb);
            if (rem <= 0) break;

            cublasStrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                        kb, rem, &one,
                        ctx->d_D_f32 + (size_t)kb0 * (size_t)S + kb0, S,
                        ctx->d_D_f32 + (size_t)(kb0 + kb) * (size_t)S + kb0, S);

            cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        rem, rem, kb,
                        &minus_one,
                        ctx->d_D_f32 + (size_t)kb0 * (size_t)S + (kb0 + kb), S,
                        ctx->d_D_f32 + (size_t)(kb0 + kb) * (size_t)S + kb0, S,
                        &one,
                        ctx->d_D_f32 + (size_t)(kb0 + kb) * (size_t)S + (kb0 + kb), S);
        }

        klu_cuda_f32_to_f64_kernel<<<blks, 256, 0, ctx->stream>>>(
            ctx->d_D, ctx->d_D_f32, s2, ctx->d_sing_info);

        int h_sing[2] = { S, 0 };
        cudaMemcpyAsync(ctx->h_D_pin, ctx->d_D, s2 * sizeof(double),
                        cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(h_sing, ctx->d_sing_info, 2 * sizeof(int),
                        cudaMemcpyDeviceToHost, ctx->stream);
        cudaError_t err = cudaStreamSynchronize(ctx->stream);

        if (err == cudaSuccess && h_sing[0] >= S && h_sing[1] == 0) {
            ctx->approx_used_ever = 1;
            ctx->d_lu_valid = 1;
            *min_sing_local_out = S;
            *has_nan_out = 0;
            return 0;
        }

        /* FP32 encountered zero-pivot or NaN/Inf -> safe fallback to Ozaki64 FP64 from d_D_prev */
        ctx->fp32_fallbacks++;
    }

    klu_cuda_dense_lu_f64(ctx, min_sing_local_out, has_nan_out);
    if (cudaGetLastError() == cudaSuccess) {
        ctx->d_lu_valid = (*min_sing_local_out >= S && *has_nan_out == 0) ? 1 : 0;
        return 0;
    }
    ctx->d_lu_valid = 0;
    return -1;
}

int klu_cuda_is_lu_valid(void *vctx)
{
    return vctx ? ((KLUCudaDenseCtx *)vctx)->d_lu_valid : 0;
}

void klu_cuda_invalidate_lu(void *vctx)
{
    if (vctx) ((KLUCudaDenseCtx *)vctx)->d_lu_valid = 0;
}

/* Upload externally factored L22/U22 from h_D_pin -> d_D (e.g. after initial KLU_factor) */
void klu_cuda_upload_D_lu(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    size_t bytes = (size_t)ctx->S * (size_t)ctx->S * sizeof(double);
    cudaMemcpyAsync(ctx->d_D, ctx->h_D_pin, bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaStreamSynchronize(ctx->stream);
    ctx->d_lu_valid = 1;
}

/* Fused GPU dense-tail triangular solve: x_tail <- U22 \ (L22 \ x_tail) on GPU-resident d_D */
void klu_cuda_dense_trsv(void *vctx, double *x_tail)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    size_t bytes = (size_t)S * sizeof(double);
    memcpy(ctx->h_x_pin, x_tail, bytes);
    cudaMemcpyAsync(ctx->d_x_tail, ctx->h_x_pin, bytes, cudaMemcpyHostToDevice, ctx->stream);
    cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
    cublasDtrsv(ctx->cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                S, ctx->d_D, S, ctx->d_x_tail, 1);
    cublasDtrsv(ctx->cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                S, ctx->d_D, S, ctx->d_x_tail, 1);
    cudaMemcpyAsync(ctx->h_x_pin, ctx->d_x_tail, bytes, cudaMemcpyDeviceToHost, ctx->stream);
    cudaStreamSynchronize(ctx->stream);
    memcpy(x_tail, ctx->h_x_pin, bytes);
}

} /* extern "C" */
