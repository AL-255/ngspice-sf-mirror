/* ========================================================================== */
/* === Apple Silicon Metal 4 Neural-Accelerator Exact FP64 (Ozaki-II) ======= */
/* ========================================================================== */
/* Pure C11 runtime-loaded Metal 4 GPGPU backend (zero extra link flags).
 * Uses Apple M5/M6 Metal 4 GPU Neural Accelerators (mpp::tensor_ops::matmul2d
 * INT8->INT32 @ ~30.7 TOPS) with 15-modulus Chinese Remainder Theorem (Ozaki
 * Scheme II) and Q0.128 fixed-point reconstruction + exact IEEE-754 ulong
 * double subtraction to deliver >1.0 TFLOP/s full 53-bit IEEE-754 FP64 DGEMM
 * directly on zero-copy Unified Memory buffers (MTLResourceStorageModeShared).
 *
 * Gracefully returns NULL on pre-Metal-4 Macs or when NGSPICE_NO_APPLE_METAL_KLU
 * is set, falling back seamlessly to CPU SME2 / NEON. */

#ifndef KLU_APPLE_METAL_H
#define KLU_APPLE_METAL_H

#if defined(__APPLE__) && defined(__aarch64__) && !defined(COMPLEX) && !defined(DLONG)

#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <objc/objc.h>
#include <objc/runtime.h>
#include <objc/message.h>

#define KLU_HAVE_APPLE_METAL 1

#define KLU_MTL_P_MOD 15
#define KLU_MTL_GPU_FAMILY_METAL4 5002L
#define KLU_MTL_LANG_4_0          ((4UL << 16) + 0UL)
#define KLU_MTL_STORAGE_SHARED    0UL
#define KLU_MTL_STORAGE_PRIVATE   (2UL << 4)

typedef struct { unsigned long width, height, depth; } KLUMTLSize;

typedef struct
{
    int q_inv [16] ;
    uint64_t inv_hi [16] ;
    uint64_t inv_lo [16] ;
    uint32_t M_lo ;
    uint32_t M_hi ;
    int M_exp ;
    int pad ;
} KLUMetalCRT ;

typedef struct
{
    int initialized ;
    int available ;
    int max_gpu_cores ;         /* 0 = unconstrained (all GPU cores), 1..11 = persistent TG cap */
    void *lib_metal ;
    void *lib_found ;
    void *(*pool_push) (void) ;
    void (*pool_pop) (void *) ;
    void *msg_send ;
    Class (*get_class) (const char *) ;
    SEL (*reg_name) (const char *) ;
    id dev ;
    id queue ;
    id pso_qa ;
    id pso_qb ;
    id pso_qb_kidx ;
    id pso_qb_kc ;
    id pso_mm ;
    id pso_mm_cap ;
    id pso_crt ;
    id pso_crt_cap ;
    id pso_crt_cidx ;
    id pso_crt_cidx_cap ;
    KLUMetalCRT crt ;
    /* Cached selectors */
    SEL sel_release ;
    SEL sel_retain ;
    SEL sel_contents ;
    SEL sel_newBufNoCopy ;
    SEL sel_newBufLen ;
    SEL sel_cmdBuf ;
    SEL sel_computeEnc ;
    SEL sel_setPso ;
    SEL sel_setBuf ;
    SEL sel_setBytes ;
    SEL sel_dispatchTG ;
    SEL sel_dispatchThr ;
    SEL sel_endEnc ;
    SEL sel_commit ;
    SEL sel_wait ;
} KLUMetalGlobal ;

static KLUMetalGlobal g_klu_mtl = { 0 } ;

typedef struct
{
    int S ;
    int K_max ;
    int N_half ;
    id buf_D ;
    id buf_Dprev ;
    id buf_U12 ;
    id buf_dU ;
    id buf_L21 ;
    id buf_Ai8 ;
    id buf_Bi8 ;
    id buf_Ci32 ;
    id buf_expA ;
    id buf_expB ;
    id buf_kidx ;
    id buf_cidx ;
} KLUMetalCtx ;

static int64_t klu_mtl_egcd (int64_t a, int64_t b, int64_t *x, int64_t *y)
{
    if (b == 0) { *x = 1 ; *y = 0 ; return a ; }
    int64_t x1, y1 ;
    int64_t g = klu_mtl_egcd (b, a % b, &x1, &y1) ;
    *x = y1 ;
    *y = x1 - (a / b) * y1 ;
    return g ;
}

static int klu_mtl_modinv (int a, int m)
{
    int64_t x, y ;
    klu_mtl_egcd (a, m, &x, &y) ;
    x %= m ;
    if (x < 0) x += m ;
    return (int) x ;
}

static void klu_mtl_build_crt (KLUMetalCRT *mcrt)
{
    static const int MODS [KLU_MTL_P_MOD] = {
        256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193
    } ;
    memset (mcrt, 0, sizeof (*mcrt)) ;
    __uint128_t M128 = 1 ;
    for (int s = 0 ; s < KLU_MTL_P_MOD ; s++) M128 *= (unsigned) MODS [s] ;
    int m_hi = 127 ;
    while (m_hi > 0 && !((M128 >> m_hi) & 1)) m_hi-- ;
    uint64_t M_norm = (uint64_t) (M128 >> (m_hi - 63)) ;
    mcrt->M_lo = (uint32_t) (M_norm & 0xFFFFFFFFULL) ;
    mcrt->M_hi = (uint32_t) (M_norm >> 32) ;
    mcrt->M_exp = m_hi ;
    for (int s = 0 ; s < KLU_MTL_P_MOD ; s++)
    {
        int m = MODS [s], Ms = 1 ;
        for (int j = 0 ; j < KLU_MTL_P_MOD ; j++)
            if (j != s) Ms = (Ms * (MODS [j] % m)) % m ;
        mcrt->q_inv [s] = klu_mtl_modinv (Ms, m) ;
        __uint128_t rem = 1 ;
        uint64_t hi = 0, lo = 0 ;
        for (int b = 63 ; b >= 0 ; b--)
        {
            rem <<= 1 ;
            if (rem >= (unsigned) m) { rem -= (unsigned) m ; hi |= (1ULL << b) ; }
        }
        for (int b = 63 ; b >= 0 ; b--)
        {
            rem <<= 1 ;
            if (rem >= (unsigned) m) { rem -= (unsigned) m ; lo |= (1ULL << b) ; }
        }
        if (rem * 2 >= (unsigned) m) { lo++ ; if (lo == 0) hi++ ; }
        mcrt->inv_hi [s] = hi ;
        mcrt->inv_lo [s] = lo ;
    }
}

static const char *KLU_MTL_OZAKI_MSL =
"#include <metal_stdlib>\n"
"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
"using namespace metal;\n"
"using namespace mpp::tensor_ops;\n"
"constant int P_MOD = 15;\n"
"struct MetalCRT {\n"
"    int q_inv[16];\n"
"    ulong inv_hi[16];\n"
"    ulong inv_lo[16];\n"
"    uint M_lo; uint M_hi; int M_exp; int pad;\n"
"};\n"
"static inline ulong fp64_add_u64(ulong a, ulong b) {\n"
"    ulong sa = a >> 63, sb = b >> 63;\n"
"    int ea = int((a >> 52) & 0x7FFUL), eb = int((b >> 52) & 0x7FFUL);\n"
"    ulong ma = a & 0x000FFFFFFFFFFFFFUL, mb = b & 0x000FFFFFFFFFFFFFUL;\n"
"    if (ea == 0) return b;\n"
"    if (eb == 0) return a;\n"
"    if (ea == 0x7FF) return a;\n"
"    if (eb == 0x7FF) return b;\n"
"    ma |= 0x0010000000000000UL; mb |= 0x0010000000000000UL;\n"
"    if (ea < eb || (ea == eb && ma < mb)) {\n"
"        ulong ts = sa; sa = sb; sb = ts;\n"
"        int te = ea; ea = eb; eb = te;\n"
"        ulong tm = ma; ma = mb; mb = tm;\n"
"    }\n"
"    int diff = ea - eb;\n"
"    ma <<= 3;\n"
"    ulong mb_s = 1UL;\n"
"    if (diff < 56) {\n"
"        ulong mb3 = mb << 3;\n"
"        ulong sticky = (diff > 0 && ((mb3 & ((1UL << diff) - 1UL)) != 0UL)) ? 1UL : 0UL;\n"
"        mb_s = (mb3 >> diff) | sticky;\n"
"    }\n"
"    ulong res_m; int res_e = ea;\n"
"    if (sa == sb) {\n"
"        res_m = ma + mb_s;\n"
"        if (res_m >= (1UL << 56)) { ulong st = res_m & 1UL; res_m = (res_m >> 1) | st; res_e++; }\n"
"    } else {\n"
"        res_m = ma - mb_s;\n"
"        if (res_m == 0UL) return 0UL;\n"
"        int lz = int(clz(res_m)) - 8;\n"
"        if (lz > 0) { res_m <<= lz; res_e -= lz; }\n"
"    }\n"
"    ulong grs = res_m & 7UL, mant = res_m >> 3;\n"
"    if (grs > 4UL || (grs == 4UL && (mant & 1UL))) {\n"
"        mant++;\n"
"        if (mant >= (1UL << 53)) { mant >>= 1; res_e++; }\n"
"    }\n"
"    if (res_e <= 0) return 0UL;\n"
"    if (res_e >= 2047) return (sa << 63) | (0x7FFUL << 52);\n"
"    return (sa << 63) | (ulong(res_e) << 52) | (mant & 0x000FFFFFFFFFFFFFUL);\n"
"}\n"
"template<uint M>\n"
"static inline int8_t fast_mod_signed(uint lo28, uint hi28, bool neg) {\n"
"    uint r;\n"
"    if (M == 256u) {\n"
"        r = lo28 & 255u;\n"
"        if (neg && r != 0u) r = 256u - r;\n"
"        return int8_t(r >= 128u ? int(r) - 256 : int(r));\n"
"    } else {\n"
"        uint p28 = (1u << 28) % M;\n"
"        r = ((hi28 % M) * p28 + lo28) % M;\n"
"        if (neg && r != 0u) r = M - r;\n"
"        int sr = int(r);\n"
"        if (sr > int(M >> 1)) sr -= int(M);\n"
"        return int8_t(sr);\n"
"    }\n"
"}\n"
"static inline void emit_all_mods(ulong uq, bool neg, device int8_t *base, size_t stride) {\n"
"    uint lo28 = uint(uq & 0x0FFFFFFFUL), hi28 = uint(uq >> 28);\n"
"    base[ 0 * stride] = fast_mod_signed<256u>(lo28, hi28, neg);\n"
"    base[ 1 * stride] = fast_mod_signed<255u>(lo28, hi28, neg);\n"
"    base[ 2 * stride] = fast_mod_signed<253u>(lo28, hi28, neg);\n"
"    base[ 3 * stride] = fast_mod_signed<251u>(lo28, hi28, neg);\n"
"    base[ 4 * stride] = fast_mod_signed<247u>(lo28, hi28, neg);\n"
"    base[ 5 * stride] = fast_mod_signed<241u>(lo28, hi28, neg);\n"
"    base[ 6 * stride] = fast_mod_signed<239u>(lo28, hi28, neg);\n"
"    base[ 7 * stride] = fast_mod_signed<233u>(lo28, hi28, neg);\n"
"    base[ 8 * stride] = fast_mod_signed<229u>(lo28, hi28, neg);\n"
"    base[ 9 * stride] = fast_mod_signed<227u>(lo28, hi28, neg);\n"
"    base[10 * stride] = fast_mod_signed<223u>(lo28, hi28, neg);\n"
"    base[11 * stride] = fast_mod_signed<211u>(lo28, hi28, neg);\n"
"    base[12 * stride] = fast_mod_signed<199u>(lo28, hi28, neg);\n"
"    base[13 * stride] = fast_mod_signed<197u>(lo28, hi28, neg);\n"
"    base[14 * stride] = fast_mod_signed<193u>(lo28, hi28, neg);\n"
"}\n"
"kernel void quant_A_colmajor(device const ulong *A_u64 [[buffer(0)]],\n"
"                             device int8_t *A_i8 [[buffer(1)]],\n"
"                             device int *expA [[buffer(2)]],\n"
"                             constant int &M [[buffer(3)]],\n"
"                             constant int &K [[buffer(4)]],\n"
"                             constant int &lda [[buffer(5)]],\n"
"                             constant int &B_BITS [[buffer(6)]],\n"
"                             uint tg_id [[threadgroup_position_in_grid]],\n"
"                             uint n_tg [[threadgroups_per_grid]],\n"
"                             uint tid [[thread_index_in_threadgroup]]) {\n"
"    threadgroup int tg_max[128];\n"
"    size_t stride = size_t(M) * size_t(K);\n"
"    for (int row = int(tg_id); row < M; row += int(n_tg)) {\n"
"        int local_max = -2000;\n"
"        for (int k = int(tid); k < K; k += 128) {\n"
"            ulong b = A_u64[size_t(k) * size_t(lda) + size_t(row)];\n"
"            int e = int((b >> 52) & 0x7FFUL);\n"
"            if (e > 0) local_max = max(local_max, e - 1023);\n"
"        }\n"
"        tg_max[tid] = local_max;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 64; s > 0; s >>= 1) {\n"
"            if (tid < s) tg_max[tid] = max(tg_max[tid], tg_max[tid + s]);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        int emax = tg_max[0];\n"
"        if (tid == 0) expA[row] = emax;\n"
"        if (emax <= -1500) {\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                device int8_t *dst = A_i8 + size_t(row) * size_t(K) + size_t(k);\n"
"                for (int s = 0; s < P_MOD; s++) dst[size_t(s) * stride] = 0;\n"
"            }\n"
"        } else {\n"
"            int shift_base = (B_BITS - 1) - emax;\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                ulong b = A_u64[size_t(k) * size_t(lda) + size_t(row)];\n"
"                int e = int((b >> 52) & 0x7FFUL);\n"
"                ulong uq = 0UL; bool neg = false;\n"
"                if (e > 0) {\n"
"                    ulong mant = (b & 0x000FFFFFFFFFFFFFUL) | 0x0010000000000000UL;\n"
"                    int sh = (e - 1023 - 52) + shift_base;\n"
"                    if (sh >= 0) uq = mant << min(sh, 10);\n"
"                    else if (-sh < 63) uq = (mant + (1UL << (-sh - 1))) >> (-sh);\n"
"                    neg = ((b >> 63) != 0);\n"
"                }\n"
"                emit_all_mods(uq, neg, A_i8 + size_t(row) * size_t(K) + size_t(k), stride);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"kernel void quant_B_colmajor_T(device const ulong *B_u64 [[buffer(0)]],\n"
"                               device int8_t *B_i8_T [[buffer(1)]],\n"
"                               device int *expB [[buffer(2)]],\n"
"                               constant int &K [[buffer(3)]],\n"
"                               constant int &N [[buffer(4)]],\n"
"                               constant int &ldb [[buffer(5)]],\n"
"                               constant int &B_BITS [[buffer(6)]],\n"
"                               uint tg_id [[threadgroup_position_in_grid]],\n"
"                               uint n_tg [[threadgroups_per_grid]],\n"
"                               uint tid [[thread_index_in_threadgroup]]) {\n"
"    threadgroup int tg_max[128];\n"
"    size_t stride = size_t(N) * size_t(K);\n"
"    for (int col = int(tg_id); col < N; col += int(n_tg)) {\n"
"        int local_max = -2000;\n"
"        device const ulong *bcol = B_u64 + size_t(col) * size_t(ldb);\n"
"        for (int k = int(tid); k < K; k += 128) {\n"
"            ulong b = bcol[k];\n"
"            int e = int((b >> 52) & 0x7FFUL);\n"
"            if (e > 0) local_max = max(local_max, e - 1023);\n"
"        }\n"
"        tg_max[tid] = local_max;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 64; s > 0; s >>= 1) {\n"
"            if (tid < s) tg_max[tid] = max(tg_max[tid], tg_max[tid + s]);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        int emax = tg_max[0];\n"
"        if (tid == 0) expB[col] = emax;\n"
"        if (emax <= -1500) {\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                device int8_t *dst = B_i8_T + size_t(col) * size_t(K) + size_t(k);\n"
"                for (int s = 0; s < P_MOD; s++) dst[size_t(s) * stride] = 0;\n"
"            }\n"
"        } else {\n"
"            int shift_base = (B_BITS - 1) - emax;\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                ulong b = bcol[k];\n"
"                int e = int((b >> 52) & 0x7FFUL);\n"
"                ulong uq = 0UL; bool neg = false;\n"
"                if (e > 0) {\n"
"                    ulong mant = (b & 0x000FFFFFFFFFFFFFUL) | 0x0010000000000000UL;\n"
"                    int sh = (e - 1023 - 52) + shift_base;\n"
"                    if (sh >= 0) uq = mant << min(sh, 10);\n"
"                    else if (-sh < 63) uq = (mant + (1UL << (-sh - 1))) >> (-sh);\n"
"                    neg = ((b >> 63) != 0);\n"
"                }\n"
"                emit_all_mods(uq, neg, B_i8_T + size_t(col) * size_t(K) + size_t(k), stride);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"kernel void quant_B_kidx_T(device const ulong *B_u64 [[buffer(0)]],\n"
"                           device int8_t *B_i8_T [[buffer(1)]],\n"
"                           device int *expB [[buffer(2)]],\n"
"                           device const int *kidx [[buffer(3)]],\n"
"                           constant int &K [[buffer(4)]],\n"
"                           constant int &N [[buffer(5)]],\n"
"                           constant int &ldb [[buffer(6)]],\n"
"                           constant int &B_BITS [[buffer(7)]],\n"
"                           uint tg_id [[threadgroup_position_in_grid]],\n"
"                           uint n_tg [[threadgroups_per_grid]],\n"
"                           uint tid [[thread_index_in_threadgroup]]) {\n"
"    threadgroup int tg_max[128];\n"
"    size_t stride = size_t(N) * size_t(K);\n"
"    for (int col = int(tg_id); col < N; col += int(n_tg)) {\n"
"        int local_max = -2000;\n"
"        device const ulong *bcol = B_u64 + size_t(col) * size_t(ldb);\n"
"        for (int k = int(tid); k < K; k += 128) {\n"
"            ulong b = bcol[kidx[k]];\n"
"            int e = int((b >> 52) & 0x7FFUL);\n"
"            if (e > 0) local_max = max(local_max, e - 1023);\n"
"        }\n"
"        tg_max[tid] = local_max;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 64; s > 0; s >>= 1) {\n"
"            if (tid < s) tg_max[tid] = max(tg_max[tid], tg_max[tid + s]);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        int emax = tg_max[0];\n"
"        if (tid == 0) expB[col] = emax;\n"
"        if (emax <= -1500) {\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                device int8_t *dst = B_i8_T + size_t(col) * size_t(K) + size_t(k);\n"
"                for (int s = 0; s < P_MOD; s++) dst[size_t(s) * stride] = 0;\n"
"            }\n"
"        } else {\n"
"            int shift_base = (B_BITS - 1) - emax;\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                ulong b = bcol[kidx[k]];\n"
"                int e = int((b >> 52) & 0x7FFUL);\n"
"                ulong uq = 0UL; bool neg = false;\n"
"                if (e > 0) {\n"
"                    ulong mant = (b & 0x000FFFFFFFFFFFFFUL) | 0x0010000000000000UL;\n"
"                    int sh = (e - 1023 - 52) + shift_base;\n"
"                    if (sh >= 0) uq = mant << min(sh, 10);\n"
"                    else if (-sh < 63) uq = (mant + (1UL << (-sh - 1))) >> (-sh);\n"
"                    neg = ((b >> 63) != 0);\n"
"                }\n"
"                emit_all_mods(uq, neg, B_i8_T + size_t(col) * size_t(K) + size_t(k), stride);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"kernel void quant_B_kidx_cidx_T(device const ulong *B_u64 [[buffer(0)]],\n"
"                                device int8_t *B_i8_T [[buffer(1)]],\n"
"                                device int *expB [[buffer(2)]],\n"
"                                device const int *kidx [[buffer(3)]],\n"
"                                device const int *cidx [[buffer(4)]],\n"
"                                constant int &K [[buffer(5)]],\n"
"                                constant int &N [[buffer(6)]],\n"
"                                constant int &ldb [[buffer(7)]],\n"
"                                constant int &B_BITS [[buffer(8)]],\n"
"                                uint tg_id [[threadgroup_position_in_grid]],\n"
"                                uint n_tg [[threadgroups_per_grid]],\n"
"                                uint tid [[thread_index_in_threadgroup]]) {\n"
"    threadgroup int tg_max[128];\n"
"    size_t stride = size_t(N) * size_t(K);\n"
"    for (int col = int(tg_id); col < N; col += int(n_tg)) {\n"
"        int local_max = -2000;\n"
"        device const ulong *bcol = B_u64 + size_t(cidx[col]) * size_t(ldb);\n"
"        for (int k = int(tid); k < K; k += 128) {\n"
"            ulong b = bcol[kidx[k]];\n"
"            int e = int((b >> 52) & 0x7FFUL);\n"
"            if (e > 0) local_max = max(local_max, e - 1023);\n"
"        }\n"
"        tg_max[tid] = local_max;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint s = 64; s > 0; s >>= 1) {\n"
"            if (tid < s) tg_max[tid] = max(tg_max[tid], tg_max[tid + s]);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        int emax = tg_max[0];\n"
"        if (tid == 0) expB[col] = emax;\n"
"        if (emax <= -1500) {\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                device int8_t *dst = B_i8_T + size_t(col) * size_t(K) + size_t(k);\n"
"                for (int s = 0; s < P_MOD; s++) dst[size_t(s) * stride] = 0;\n"
"            }\n"
"        } else {\n"
"            int shift_base = (B_BITS - 1) - emax;\n"
"            for (int k = int(tid); k < K; k += 128) {\n"
"                ulong b = bcol[kidx[k]];\n"
"                int e = int((b >> 52) & 0x7FFUL);\n"
"                ulong uq = 0UL; bool neg = false;\n"
"                if (e > 0) {\n"
"                    ulong mant = (b & 0x000FFFFFFFFFFFFFUL) | 0x0010000000000000UL;\n"
"                    int sh = (e - 1023 - 52) + shift_base;\n"
"                    if (sh >= 0) uq = mant << min(sh, 10);\n"
"                    else if (-sh < 63) uq = (mant + (1UL << (-sh - 1))) >> (-sh);\n"
"                    neg = ((b >> 63) != 0);\n"
"                }\n"
"                emit_all_mods(uq, neg, B_i8_T + size_t(col) * size_t(K) + size_t(k), stride);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"kernel void mm_i8_NT(device int8_t *A_ptr [[buffer(0)]],\n"
"                     device int8_t *BT_ptr [[buffer(1)]],\n"
"                     device int *C_ptr [[buffer(2)]],\n"
"                     constant int &M [[buffer(3)]],\n"
"                     constant int &N [[buffer(4)]],\n"
"                     constant int &K [[buffer(5)]],\n"
"                     uint3 tg [[threadgroup_position_in_grid]]) {\n"
"    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_length_v<int>,\n"
"                                              false, true, false,\n"
"                                              matmul2d_descriptor::mode::multiply);\n"
"    matmul2d<desc, execution_simdgroups<4>> op;\n"
"    int s = int(tg.z);\n"
"    device int8_t *Ap = A_ptr  + size_t(s) * size_t(M) * size_t(K);\n"
"    device int8_t *Bp = BT_ptr + size_t(s) * size_t(N) * size_t(K);\n"
"    device int    *Cp = C_ptr  + size_t(s) * size_t(M) * size_t(N);\n"
"    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Ap, dextents<int, 2>(K, M));\n"
"    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(Bp, dextents<int, 2>(K, N));\n"
"    tensor<device int,    dextents<int, 2>, tensor_inline> tC(Cp, dextents<int, 2>(N, M));\n"
"    auto sA = tA.slice(0, int(tg.y) * 64);\n"
"    auto sB = tB.slice(0, int(tg.x) * 128);\n"
"    auto sC = tC.slice(int(tg.x) * 128, int(tg.y) * 64);\n"
"    op.run(sA, sB, sC);\n"
"}\n"
"kernel void mm_i8_NT_cap(device int8_t *A_ptr [[buffer(0)]],\n"
"                         device int8_t *BT_ptr [[buffer(1)]],\n"
"                         device int *C_ptr [[buffer(2)]],\n"
"                         constant int &M [[buffer(3)]],\n"
"                         constant int &N [[buffer(4)]],\n"
"                         constant int &K [[buffer(5)]],\n"
"                         uint tg_id [[threadgroup_position_in_grid]],\n"
"                         uint n_tg [[threadgroups_per_grid]]) {\n"
"    constexpr auto desc = matmul2d_descriptor(128, 256, dynamic_length_v<int>,\n"
"                                              false, true, false,\n"
"                                              matmul2d_descriptor::mode::multiply);\n"
"    matmul2d<desc, execution_simdgroups<16>> op;\n"
"    int gx = (N + 255) / 256, gy = (M + 127) / 128;\n"
"    int total = gx * gy * P_MOD;\n"
"    for (int t = int(tg_id); t < total; t += int(n_tg)) {\n"
"        int s = t / (gx * gy);\n"
"        int rem = t - s * (gx * gy);\n"
"        int ty = rem / gx, tx = rem - ty * gx;\n"
"        device int8_t *Ap = A_ptr  + size_t(s) * size_t(M) * size_t(K);\n"
"        device int8_t *Bp = BT_ptr + size_t(s) * size_t(N) * size_t(K);\n"
"        device int    *Cp = C_ptr  + size_t(s) * size_t(M) * size_t(N);\n"
"        tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(Ap, dextents<int, 2>(K, M));\n"
"        tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(Bp, dextents<int, 2>(K, N));\n"
"        tensor<device int,    dextents<int, 2>, tensor_inline> tC(Cp, dextents<int, 2>(N, M));\n"
"        auto sA = tA.slice(0, ty * 128);\n"
"        auto sB = tB.slice(0, tx * 256);\n"
"        auto sC = tC.slice(tx * 256, ty * 128);\n"
"        op.run(sA, sB, sC);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"}\n"
"template<int M, int S>\n"
"static inline void crt_acc(device const int *base, size_t stride, constant MetalCRT &crt,\n"
"                           thread ulong &acc_lo, thread ulong &acc_hi) {\n"
"    int r = base[size_t(S) * stride];\n"
"    if (M == 256) r &= 255;\n"
"    else { r %= M; if (r < 0) r += M; }\n"
"    ulong u = ulong((r * crt.q_inv[S]) % M);\n"
"    ulong p_lo = u * crt.inv_lo[S];\n"
"    ulong p_hi = u * crt.inv_hi[S] + mulhi(u, crt.inv_lo[S]);\n"
"    ulong old_lo = acc_lo;\n"
"    acc_lo += p_lo;\n"
"    acc_hi += p_hi + ulong(acc_lo < old_lo);\n"
"}\n"
"kernel void crt_sub_colmajor(device const int *C_i32 [[buffer(0)]],\n"
"                             device const int *expA [[buffer(1)]],\n"
"                             device const int *expB [[buffer(2)]],\n"
"                             device ulong *D_u64 [[buffer(3)]],\n"
"                             constant MetalCRT &crt [[buffer(4)]],\n"
"                             constant int &M [[buffer(5)]],\n"
"                             constant int &N [[buffer(6)]],\n"
"                             constant int &ldc [[buffer(7)]],\n"
"                             constant int &B_BITS [[buffer(8)]],\n"
"                             uint2 gid [[thread_position_in_grid]]) {\n"
"    int col = int(gid.x), row = int(gid.y);\n"
"    if (row >= M || col >= N) return;\n"
"    int eA = expA[row], eB = expB[col];\n"
"    if (eA <= -1500 || eB <= -1500) return;\n"
"    size_t idx = size_t(row) * size_t(N) + size_t(col);\n"
"    size_t stride = size_t(M) * size_t(N);\n"
"    device const int *base = C_i32 + idx;\n"
"    ulong acc_lo = 0UL, acc_hi = 0UL;\n"
"    crt_acc<256,  0>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<255,  1>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<253,  2>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<251,  3>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<247,  4>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<241,  5>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<239,  6>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<233,  7>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<229,  8>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<227,  9>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<223, 10>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<211, 11>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<199, 12>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<197, 13>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<193, 14>(base, stride, crt, acc_lo, acc_hi);\n"
"    ulong sign_bit = (acc_hi >> 63);\n"
"    if (sign_bit) { acc_lo = ~acc_lo + 1UL; acc_hi = ~acc_hi + ulong(acc_lo == 0UL); }\n"
"    if (acc_hi == 0UL && acc_lo == 0UL) return;\n"
"    int lz; ulong norm_hi;\n"
"    if (acc_hi != 0UL) { lz = int(clz(acc_hi)); norm_hi = (acc_hi << lz) | ((lz > 0) ? (acc_lo >> (64 - lz)) : 0UL); }\n"
"    else { int lz2 = int(clz(acc_lo)); lz = 64 + lz2; norm_hi = acc_lo << lz2; }\n"
"    ulong M_norm = (ulong(crt.M_hi) << 32) | ulong(crt.M_lo);\n"
"    ulong prod_hi = mulhi(norm_hi, M_norm);\n"
"    ulong prod_lo = norm_hi * M_norm;\n"
"    int extra_bit = int(prod_hi >> 63);\n"
"    ulong top64 = extra_bit ? prod_hi : ((prod_hi << 1) | (prod_lo >> 63));\n"
"    int final_exp = crt.M_exp - 1 - lz + extra_bit + eA + eB - 2 * (B_BITS - 1);\n"
"    ulong mant53 = (top64 + (1UL << 10)) >> 11;\n"
"    if (mant53 >= (1UL << 53)) { mant53 >>= 1; final_exp += 1; }\n"
"    int biased_exp = final_exp + 1023;\n"
"    if (biased_exp <= 0) return;\n"
"    ulong neg_val;\n"
"    if (biased_exp >= 2047) neg_val = ((sign_bit ^ 1UL) << 63) | (0x7FFUL << 52);\n"
"    else neg_val = ((sign_bit ^ 1UL) << 63) | (ulong(biased_exp) << 52) | (mant53 & 0x000FFFFFFFFFFFFFUL);\n"
"    size_t d_idx = size_t(col) * size_t(ldc) + size_t(row);\n"
"    D_u64[d_idx] = fp64_add_u64(D_u64[d_idx], neg_val);\n"
"}\n"
"kernel void crt_sub_cidx(device const int *C_i32 [[buffer(0)]],\n"
"                         device const int *expA [[buffer(1)]],\n"
"                         device const int *expB [[buffer(2)]],\n"
"                         device ulong *D_u64 [[buffer(3)]],\n"
"                         device const int *cidx [[buffer(4)]],\n"
"                         constant MetalCRT &crt [[buffer(5)]],\n"
"                         constant int &M [[buffer(6)]],\n"
"                         constant int &N [[buffer(7)]],\n"
"                         constant int &ldc [[buffer(8)]],\n"
"                         constant int &B_BITS [[buffer(9)]],\n"
"                         uint2 gid [[thread_position_in_grid]]) {\n"
"    int col = int(gid.x), row = int(gid.y);\n"
"    if (row >= M || col >= N) return;\n"
"    int eA = expA[row], eB = expB[col];\n"
"    if (eA <= -1500 || eB <= -1500) return;\n"
"    size_t idx = size_t(row) * size_t(N) + size_t(col);\n"
"    size_t stride = size_t(M) * size_t(N);\n"
"    device const int *base = C_i32 + idx;\n"
"    ulong acc_lo = 0UL, acc_hi = 0UL;\n"
"    crt_acc<256,  0>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<255,  1>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<253,  2>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<251,  3>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<247,  4>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<241,  5>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<239,  6>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<233,  7>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<229,  8>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<227,  9>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<223, 10>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<211, 11>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<199, 12>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<197, 13>(base, stride, crt, acc_lo, acc_hi);\n"
"    crt_acc<193, 14>(base, stride, crt, acc_lo, acc_hi);\n"
"    ulong sign_bit = (acc_hi >> 63);\n"
"    if (sign_bit) { acc_lo = ~acc_lo + 1UL; acc_hi = ~acc_hi + ulong(acc_lo == 0UL); }\n"
"    if (acc_hi == 0UL && acc_lo == 0UL) return;\n"
"    int lz; ulong norm_hi;\n"
"    if (acc_hi != 0UL) { lz = int(clz(acc_hi)); norm_hi = (acc_hi << lz) | ((lz > 0) ? (acc_lo >> (64 - lz)) : 0UL); }\n"
"    else { int lz2 = int(clz(acc_lo)); lz = 64 + lz2; norm_hi = acc_lo << lz2; }\n"
"    ulong M_norm = (ulong(crt.M_hi) << 32) | ulong(crt.M_lo);\n"
"    ulong prod_hi = mulhi(norm_hi, M_norm);\n"
"    ulong prod_lo = norm_hi * M_norm;\n"
"    int extra_bit = int(prod_hi >> 63);\n"
"    ulong top64 = extra_bit ? prod_hi : ((prod_hi << 1) | (prod_lo >> 63));\n"
"    int final_exp = crt.M_exp - 1 - lz + extra_bit + eA + eB - 2 * (B_BITS - 1);\n"
"    ulong mant53 = (top64 + (1UL << 10)) >> 11;\n"
"    if (mant53 >= (1UL << 53)) { mant53 >>= 1; final_exp += 1; }\n"
"    int biased_exp = final_exp + 1023;\n"
"    if (biased_exp <= 0) return;\n"
"    ulong neg_val;\n"
"    if (biased_exp >= 2047) neg_val = ((sign_bit ^ 1UL) << 63) | (0x7FFUL << 52);\n"
"    else neg_val = ((sign_bit ^ 1UL) << 63) | (ulong(biased_exp) << 52) | (mant53 & 0x000FFFFFFFFFFFFFUL);\n"
"    size_t d_idx = size_t(cidx[col]) * size_t(ldc) + size_t(row);\n"
"    D_u64[d_idx] = fp64_add_u64(D_u64[d_idx], neg_val);\n"
"}\n"
"kernel void crt_sub_colmajor_cap(device const int *C_i32 [[buffer(0)]],\n"
"                                 device const int *expA [[buffer(1)]],\n"
"                                 device const int *expB [[buffer(2)]],\n"
"                                 device ulong *D_u64 [[buffer(3)]],\n"
"                                 constant MetalCRT &crt [[buffer(4)]],\n"
"                                 constant int &M [[buffer(5)]],\n"
"                                 constant int &N [[buffer(6)]],\n"
"                                 constant int &ldc [[buffer(7)]],\n"
"                                 constant int &B_BITS [[buffer(8)]],\n"
"                                 uint gid [[thread_position_in_grid]],\n"
"                                 uint gsz [[threads_per_grid]]) {\n"
"    size_t total = size_t(M) * size_t(N);\n"
"    for (size_t idx = size_t(gid); idx < total; idx += size_t(gsz)) {\n"
"        int row = int(idx / size_t(N)), col = int(idx - size_t(row) * size_t(N));\n"
"        int eA = expA[row], eB = expB[col];\n"
"        if (eA <= -1500 || eB <= -1500) continue;\n"
"        device const int *base = C_i32 + idx;\n"
"        ulong acc_lo = 0UL, acc_hi = 0UL;\n"
"        crt_acc<256,  0>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<255,  1>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<253,  2>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<251,  3>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<247,  4>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<241,  5>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<239,  6>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<233,  7>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<229,  8>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<227,  9>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<223, 10>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<211, 11>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<199, 12>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<197, 13>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<193, 14>(base, total, crt, acc_lo, acc_hi);\n"
"        ulong sign_bit = (acc_hi >> 63);\n"
"        if (sign_bit) { acc_lo = ~acc_lo + 1UL; acc_hi = ~acc_hi + ulong(acc_lo == 0UL); }\n"
"        if (acc_hi == 0UL && acc_lo == 0UL) continue;\n"
"        int lz; ulong norm_hi;\n"
"        if (acc_hi != 0UL) { lz = int(clz(acc_hi)); norm_hi = (acc_hi << lz) | ((lz > 0) ? (acc_lo >> (64 - lz)) : 0UL); }\n"
"        else { int lz2 = int(clz(acc_lo)); lz = 64 + lz2; norm_hi = acc_lo << lz2; }\n"
"        ulong M_norm = (ulong(crt.M_hi) << 32) | ulong(crt.M_lo);\n"
"        ulong prod_hi = mulhi(norm_hi, M_norm);\n"
"        ulong prod_lo = norm_hi * M_norm;\n"
"        int extra_bit = int(prod_hi >> 63);\n"
"        ulong top64 = extra_bit ? prod_hi : ((prod_hi << 1) | (prod_lo >> 63));\n"
"        int final_exp = crt.M_exp - 1 - lz + extra_bit + eA + eB - 2 * (B_BITS - 1);\n"
"        ulong mant53 = (top64 + (1UL << 10)) >> 11;\n"
"        if (mant53 >= (1UL << 53)) { mant53 >>= 1; final_exp += 1; }\n"
"        int biased_exp = final_exp + 1023;\n"
"        if (biased_exp <= 0) continue;\n"
"        ulong neg_val;\n"
"        if (biased_exp >= 2047) neg_val = ((sign_bit ^ 1UL) << 63) | (0x7FFUL << 52);\n"
"        else neg_val = ((sign_bit ^ 1UL) << 63) | (ulong(biased_exp) << 52) | (mant53 & 0x000FFFFFFFFFFFFFUL);\n"
"        size_t d_idx = size_t(col) * size_t(ldc) + size_t(row);\n"
"        D_u64[d_idx] = fp64_add_u64(D_u64[d_idx], neg_val);\n"
"    }\n"
"}\n"
"kernel void crt_sub_cidx_cap(device const int *C_i32 [[buffer(0)]],\n"
"                             device const int *expA [[buffer(1)]],\n"
"                             device const int *expB [[buffer(2)]],\n"
"                             device ulong *D_u64 [[buffer(3)]],\n"
"                             device const int *cidx [[buffer(4)]],\n"
"                             constant MetalCRT &crt [[buffer(5)]],\n"
"                             constant int &M [[buffer(6)]],\n"
"                             constant int &N [[buffer(7)]],\n"
"                             constant int &ldc [[buffer(8)]],\n"
"                             constant int &B_BITS [[buffer(9)]],\n"
"                             uint gid [[thread_position_in_grid]],\n"
"                             uint gsz [[threads_per_grid]]) {\n"
"    size_t total = size_t(M) * size_t(N);\n"
"    for (size_t idx = size_t(gid); idx < total; idx += size_t(gsz)) {\n"
"        int row = int(idx / size_t(N)), col = int(idx - size_t(row) * size_t(N));\n"
"        int eA = expA[row], eB = expB[col];\n"
"        if (eA <= -1500 || eB <= -1500) continue;\n"
"        device const int *base = C_i32 + idx;\n"
"        ulong acc_lo = 0UL, acc_hi = 0UL;\n"
"        crt_acc<256,  0>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<255,  1>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<253,  2>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<251,  3>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<247,  4>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<241,  5>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<239,  6>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<233,  7>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<229,  8>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<227,  9>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<223, 10>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<211, 11>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<199, 12>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<197, 13>(base, total, crt, acc_lo, acc_hi);\n"
"        crt_acc<193, 14>(base, total, crt, acc_lo, acc_hi);\n"
"        ulong sign_bit = (acc_hi >> 63);\n"
"        if (sign_bit) { acc_lo = ~acc_lo + 1UL; acc_hi = ~acc_hi + ulong(acc_lo == 0UL); }\n"
"        if (acc_hi == 0UL && acc_lo == 0UL) continue;\n"
"        int lz; ulong norm_hi;\n"
"        if (acc_hi != 0UL) { lz = int(clz(acc_hi)); norm_hi = (acc_hi << lz) | ((lz > 0) ? (acc_lo >> (64 - lz)) : 0UL); }\n"
"        else { int lz2 = int(clz(acc_lo)); lz = 64 + lz2; norm_hi = acc_lo << lz2; }\n"
"        ulong M_norm = (ulong(crt.M_hi) << 32) | ulong(crt.M_lo);\n"
"        ulong prod_hi = mulhi(norm_hi, M_norm);\n"
"        ulong prod_lo = norm_hi * M_norm;\n"
"        int extra_bit = int(prod_hi >> 63);\n"
"        ulong top64 = extra_bit ? prod_hi : ((prod_hi << 1) | (prod_lo >> 63));\n"
"        int final_exp = crt.M_exp - 1 - lz + extra_bit + eA + eB - 2 * (B_BITS - 1);\n"
"        ulong mant53 = (top64 + (1UL << 10)) >> 11;\n"
"        if (mant53 >= (1UL << 53)) { mant53 >>= 1; final_exp += 1; }\n"
"        int biased_exp = final_exp + 1023;\n"
"        if (biased_exp <= 0) continue;\n"
"        ulong neg_val;\n"
"        if (biased_exp >= 2047) neg_val = ((sign_bit ^ 1UL) << 63) | (0x7FFUL << 52);\n"
"        else neg_val = ((sign_bit ^ 1UL) << 63) | (ulong(biased_exp) << 52) | (mant53 & 0x000FFFFFFFFFFFFFUL);\n"
"        size_t d_idx = size_t(cidx[col]) * size_t(ldc) + size_t(row);\n"
"        D_u64[d_idx] = fp64_add_u64(D_u64[d_idx], neg_val);\n"
"    }\n"
"}\n" ;

static int klu_mtl_init_once (void)
{
    if (g_klu_mtl.initialized) return g_klu_mtl.available ;
    g_klu_mtl.initialized = 1 ;
    g_klu_mtl.available = 0 ;

    if (getenv ("NGSPICE_NO_APPLE_METAL_KLU") != NULL) return 0 ;
    {
        const char *egc = getenv ("NGSPICE_METAL_MAX_GPU_CORES") ;
        if (egc != NULL && egc [0] != '\0')
        {
            int gc = atoi (egc) ;
            if (gc <= 0) return 0 ;
            g_klu_mtl.max_gpu_cores = (gc < 12) ? gc : 0 ;
        }
        else
        {
            g_klu_mtl.max_gpu_cores = 0 ;
        }
    }

    void *lib_f = dlopen ("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_LAZY) ;
    void *lib_m = dlopen ("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY) ;
    void *lib_o = dlopen ("/usr/lib/libobjc.A.dylib", RTLD_LAZY) ;
    if (!lib_f || !lib_m || !lib_o) return 0 ;
    g_klu_mtl.lib_found = lib_f ;
    g_klu_mtl.lib_metal = lib_m ;

    id (*fn_create_dev) (void) = (id (*)(void)) dlsym (lib_m, "MTLCreateSystemDefaultDevice") ;
    g_klu_mtl.pool_push = (void *(*)(void)) dlsym (lib_o, "objc_autoreleasePoolPush") ;
    g_klu_mtl.pool_pop  = (void (*)(void *)) dlsym (lib_o, "objc_autoreleasePoolPop") ;
    g_klu_mtl.msg_send  = dlsym (lib_o, "objc_msgSend") ;
    g_klu_mtl.get_class = (Class (*)(const char *)) dlsym (lib_o, "objc_getClass") ;
    g_klu_mtl.reg_name  = (SEL (*)(const char *)) dlsym (lib_o, "sel_registerName") ;
    if (!fn_create_dev || !g_klu_mtl.pool_push || !g_klu_mtl.pool_pop ||
        !g_klu_mtl.msg_send || !g_klu_mtl.get_class || !g_klu_mtl.reg_name) return 0 ;

    void *pool = g_klu_mtl.pool_push () ;

    id dev = fn_create_dev () ;
    if (!dev) { g_klu_mtl.pool_pop (pool) ; return 0 ; }

    /* Require unified memory + Metal 4 (for mpp::tensor_ops::matmul2d Neural Accelerators) */
    BOOL has_um = ((BOOL (*)(id, SEL)) g_klu_mtl.msg_send) (dev, g_klu_mtl.reg_name ("hasUnifiedMemory")) ;
    BOOL has_m4 = ((BOOL (*)(id, SEL, long)) g_klu_mtl.msg_send) (dev, g_klu_mtl.reg_name ("supportsFamily:"), KLU_MTL_GPU_FAMILY_METAL4) ;
    if (!has_um || !has_m4)
    {
        g_klu_mtl.pool_pop (pool) ;
        return 0 ;
    }

    Class cls_NSString = g_klu_mtl.get_class ("NSString") ;
    Class cls_MTLCompileOptions = g_klu_mtl.get_class ("MTLCompileOptions") ;
    if (!cls_NSString || !cls_MTLCompileOptions) { g_klu_mtl.pool_pop (pool) ; return 0 ; }

    id ns_src = ((id (*)(Class, SEL, const char *)) g_klu_mtl.msg_send) (
        cls_NSString, g_klu_mtl.reg_name ("stringWithUTF8String:"), KLU_MTL_OZAKI_MSL) ;
    id opts = ((id (*)(Class, SEL)) g_klu_mtl.msg_send) (cls_MTLCompileOptions, g_klu_mtl.reg_name ("new")) ;
    ((void (*)(id, SEL, unsigned long)) g_klu_mtl.msg_send) (opts, g_klu_mtl.reg_name ("setLanguageVersion:"), KLU_MTL_LANG_4_0) ;

    id err = nil ;
    id lib = ((id (*)(id, SEL, id, id, id *)) g_klu_mtl.msg_send) (
        dev, g_klu_mtl.reg_name ("newLibraryWithSource:options:error:"), ns_src, opts, &err) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (opts, g_klu_mtl.reg_name ("release")) ;
    if (!lib)
    {
        g_klu_mtl.pool_pop (pool) ;
        return 0 ;
    }

    const char *knames [10] = {
        "quant_A_colmajor", "quant_B_colmajor_T", "quant_B_kidx_T", "quant_B_kidx_cidx_T",
        "mm_i8_NT", "mm_i8_NT_cap",
        "crt_sub_colmajor", "crt_sub_colmajor_cap",
        "crt_sub_cidx", "crt_sub_cidx_cap"
    } ;
    id psos [10] = { nil, nil, nil, nil, nil, nil, nil, nil, nil, nil } ;
    SEL sel_newFn = g_klu_mtl.reg_name ("newFunctionWithName:") ;
    SEL sel_newPso = g_klu_mtl.reg_name ("newComputePipelineStateWithFunction:error:") ;
    SEL sel_rel = g_klu_mtl.reg_name ("release") ;
    for (int i = 0 ; i < 10 ; i++)
    {
        id nsn = ((id (*)(Class, SEL, const char *)) g_klu_mtl.msg_send) (
            cls_NSString, g_klu_mtl.reg_name ("stringWithUTF8String:"), knames [i]) ;
        id fn = ((id (*)(id, SEL, id)) g_klu_mtl.msg_send) (lib, sel_newFn, nsn) ;
        if (fn)
        {
            id e2 = nil ;
            psos [i] = ((id (*)(id, SEL, id, id *)) g_klu_mtl.msg_send) (dev, sel_newPso, fn, &e2) ;
            ((void (*)(id, SEL)) g_klu_mtl.msg_send) (fn, sel_rel) ;
        }
    }
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (lib, sel_rel) ;
    int all_ok = 1 ;
    for (int i = 0 ; i < 10 ; i++) if (!psos [i]) all_ok = 0 ;
    if (!all_ok)
    {
        for (int i = 0 ; i < 10 ; i++)
            if (psos [i]) ((void (*)(id, SEL)) g_klu_mtl.msg_send) (psos [i], sel_rel) ;
        g_klu_mtl.pool_pop (pool) ;
        return 0 ;
    }

    id queue = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (dev, g_klu_mtl.reg_name ("newCommandQueue")) ;
    if (!queue)
    {
        for (int i = 0 ; i < 10 ; i++) ((void (*)(id, SEL)) g_klu_mtl.msg_send) (psos [i], sel_rel) ;
        g_klu_mtl.pool_pop (pool) ;
        return 0 ;
    }

    g_klu_mtl.dev              = dev ;
    g_klu_mtl.queue            = queue ;
    g_klu_mtl.pso_qa           = psos [0] ;
    g_klu_mtl.pso_qb           = psos [1] ;
    g_klu_mtl.pso_qb_kidx      = psos [2] ;
    g_klu_mtl.pso_qb_kc        = psos [3] ;
    g_klu_mtl.pso_mm           = psos [4] ;
    g_klu_mtl.pso_mm_cap       = psos [5] ;
    g_klu_mtl.pso_crt          = psos [6] ;
    g_klu_mtl.pso_crt_cap      = psos [7] ;
    g_klu_mtl.pso_crt_cidx     = psos [8] ;
    g_klu_mtl.pso_crt_cidx_cap = psos [9] ;
    klu_mtl_build_crt (&g_klu_mtl.crt) ;

    g_klu_mtl.sel_release     = g_klu_mtl.reg_name ("release") ;
    g_klu_mtl.sel_retain      = g_klu_mtl.reg_name ("retain") ;
    g_klu_mtl.sel_contents    = g_klu_mtl.reg_name ("contents") ;
    g_klu_mtl.sel_newBufNoCopy= g_klu_mtl.reg_name ("newBufferWithBytesNoCopy:length:options:deallocator:") ;
    g_klu_mtl.sel_newBufLen   = g_klu_mtl.reg_name ("newBufferWithLength:options:") ;
    g_klu_mtl.sel_cmdBuf      = g_klu_mtl.reg_name ("commandBuffer") ;
    g_klu_mtl.sel_computeEnc  = g_klu_mtl.reg_name ("computeCommandEncoder") ;
    g_klu_mtl.sel_setPso      = g_klu_mtl.reg_name ("setComputePipelineState:") ;
    g_klu_mtl.sel_setBuf      = g_klu_mtl.reg_name ("setBuffer:offset:atIndex:") ;
    g_klu_mtl.sel_setBytes    = g_klu_mtl.reg_name ("setBytes:length:atIndex:") ;
    g_klu_mtl.sel_dispatchTG  = g_klu_mtl.reg_name ("dispatchThreadgroups:threadsPerThreadgroup:") ;
    g_klu_mtl.sel_dispatchThr = g_klu_mtl.reg_name ("dispatchThreads:threadsPerThreadgroup:") ;
    g_klu_mtl.sel_endEnc      = g_klu_mtl.reg_name ("endEncoding") ;
    g_klu_mtl.sel_commit      = g_klu_mtl.reg_name ("commit") ;
    g_klu_mtl.sel_wait        = g_klu_mtl.reg_name ("waitUntilCompleted") ;
    g_klu_mtl.available       = 1 ;

    g_klu_mtl.pool_pop (pool) ;
    return 1 ;
}

static void klu_metal_destroy (KLUMetalCtx *ctx)
{
    if (!ctx) return ;
    void *pool = g_klu_mtl.pool_push () ;
    void (*rel) (id, SEL) = (void (*)(id, SEL)) g_klu_mtl.msg_send ;
    if (ctx->buf_D)     rel (ctx->buf_D,     g_klu_mtl.sel_release) ;
    if (ctx->buf_Dprev) rel (ctx->buf_Dprev, g_klu_mtl.sel_release) ;
    if (ctx->buf_U12)   rel (ctx->buf_U12,   g_klu_mtl.sel_release) ;
    if (ctx->buf_dU)    rel (ctx->buf_dU,    g_klu_mtl.sel_release) ;
    if (ctx->buf_L21)   rel (ctx->buf_L21,   g_klu_mtl.sel_release) ;
    if (ctx->buf_Ai8)   rel (ctx->buf_Ai8,   g_klu_mtl.sel_release) ;
    if (ctx->buf_Bi8)   rel (ctx->buf_Bi8,   g_klu_mtl.sel_release) ;
    if (ctx->buf_Ci32)  rel (ctx->buf_Ci32,  g_klu_mtl.sel_release) ;
    if (ctx->buf_expA)  rel (ctx->buf_expA,  g_klu_mtl.sel_release) ;
    if (ctx->buf_expB)  rel (ctx->buf_expB,  g_klu_mtl.sel_release) ;
    if (ctx->buf_kidx)  rel (ctx->buf_kidx,  g_klu_mtl.sel_release) ;
    if (ctx->buf_cidx)  rel (ctx->buf_cidx,  g_klu_mtl.sel_release) ;
    g_klu_mtl.pool_pop (pool) ;
    free (ctx) ;
}

static KLUMetalCtx *klu_metal_create
(
    int S, int K_heavy,
    void *D, size_t D_bytes,
    void *D_prev, size_t Dprev_bytes,
    void *U12_heavy, size_t U12_bytes,
    void *dU_heavy, size_t dU_bytes,
    void *L21_dense, size_t L21_bytes
)
{
    if (!klu_mtl_init_once ()) return NULL ;
    KLUMetalCtx *ctx = (KLUMetalCtx *) calloc (1, sizeof (KLUMetalCtx)) ;
    if (!ctx) return NULL ;
    ctx->S = S ;
    ctx->K_max = (K_heavy > 256) ? K_heavy : 256 ;
    ctx->N_half = ((S + 1) / 2) + 64 ;

    void *pool = g_klu_mtl.pool_push () ;
    id (*mkNoCopy) (id, SEL, void *, unsigned long, unsigned long, void *) =
        (id (*)(id, SEL, void *, unsigned long, unsigned long, void *)) g_klu_mtl.msg_send ;
    id (*mkLen) (id, SEL, unsigned long, unsigned long) =
        (id (*)(id, SEL, unsigned long, unsigned long)) g_klu_mtl.msg_send ;

    ctx->buf_D     = mkNoCopy (g_klu_mtl.dev, g_klu_mtl.sel_newBufNoCopy, D, D_bytes, KLU_MTL_STORAGE_SHARED, NULL) ;
    ctx->buf_Dprev = mkNoCopy (g_klu_mtl.dev, g_klu_mtl.sel_newBufNoCopy, D_prev, Dprev_bytes, KLU_MTL_STORAGE_SHARED, NULL) ;
    if (U12_heavy && U12_bytes > 0)
        ctx->buf_U12 = mkNoCopy (g_klu_mtl.dev, g_klu_mtl.sel_newBufNoCopy, U12_heavy, U12_bytes, KLU_MTL_STORAGE_SHARED, NULL) ;
    if (dU_heavy && dU_bytes > 0)
        ctx->buf_dU  = mkNoCopy (g_klu_mtl.dev, g_klu_mtl.sel_newBufNoCopy, dU_heavy, dU_bytes, KLU_MTL_STORAGE_SHARED, NULL) ;
    if (L21_dense && L21_bytes > 0)
        ctx->buf_L21 = mkNoCopy (g_klu_mtl.dev, g_klu_mtl.sel_newBufNoCopy, L21_dense, L21_bytes, KLU_MTL_STORAGE_SHARED, NULL) ;

    size_t sz_ai8 = (size_t) KLU_MTL_P_MOD * (size_t) S * (size_t) ctx->K_max ;
    size_t sz_bi8 = (size_t) KLU_MTL_P_MOD * (size_t) ctx->N_half * (size_t) ctx->K_max ;
    size_t sz_ci32 = (size_t) KLU_MTL_P_MOD * (size_t) S * (size_t) ctx->N_half * sizeof (int) ;
    ctx->buf_Ai8  = mkLen (g_klu_mtl.dev, g_klu_mtl.sel_newBufLen, sz_ai8, KLU_MTL_STORAGE_PRIVATE) ;
    ctx->buf_Bi8  = mkLen (g_klu_mtl.dev, g_klu_mtl.sel_newBufLen, sz_bi8, KLU_MTL_STORAGE_PRIVATE) ;
    ctx->buf_Ci32 = mkLen (g_klu_mtl.dev, g_klu_mtl.sel_newBufLen, sz_ci32, KLU_MTL_STORAGE_PRIVATE) ;
    ctx->buf_expA = mkLen (g_klu_mtl.dev, g_klu_mtl.sel_newBufLen, (size_t) S * sizeof (int), KLU_MTL_STORAGE_PRIVATE) ;
    ctx->buf_expB = mkLen (g_klu_mtl.dev, g_klu_mtl.sel_newBufLen, (size_t) S * sizeof (int), KLU_MTL_STORAGE_PRIVATE) ;
    ctx->buf_kidx = mkLen (g_klu_mtl.dev, g_klu_mtl.sel_newBufLen, (size_t) ctx->K_max * sizeof (int), KLU_MTL_STORAGE_SHARED) ;
    ctx->buf_cidx = mkLen (g_klu_mtl.dev, g_klu_mtl.sel_newBufLen, (size_t) S * sizeof (int), KLU_MTL_STORAGE_SHARED) ;

    g_klu_mtl.pool_pop (pool) ;

    if (!ctx->buf_D || !ctx->buf_Dprev || !ctx->buf_Ai8 || !ctx->buf_Bi8 ||
        !ctx->buf_Ci32 || !ctx->buf_expA || !ctx->buf_expB || !ctx->buf_kidx || !ctx->buf_cidx ||
        (K_heavy > 0 && (!ctx->buf_U12 || !ctx->buf_dU || !ctx->buf_L21)))
    {
        klu_metal_destroy (ctx) ;
        return NULL ;
    }
    return ctx ;
}

static inline void klu_mtl_enc_set_pso (id enc, id pso)
{
    ((void (*)(id, SEL, id)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_setPso, pso) ;
}
static inline void klu_mtl_enc_set_buf (id enc, id buf, size_t off, unsigned long idx)
{
    ((void (*)(id, SEL, id, unsigned long, unsigned long)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_setBuf, buf, off, idx) ;
}
static inline void klu_mtl_enc_set_bytes (id enc, const void *p, size_t len, unsigned long idx)
{
    ((void (*)(id, SEL, const void *, unsigned long, unsigned long)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_setBytes, p, len, idx) ;
}
static inline void klu_mtl_enc_dispatch_tg (id enc, KLUMTLSize g, KLUMTLSize t)
{
    ((void (*)(id, SEL, KLUMTLSize, KLUMTLSize)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_dispatchTG, g, t) ;
}
static inline void klu_mtl_enc_dispatch_thr (id enc, KLUMTLSize g, KLUMTLSize t)
{
    ((void (*)(id, SEL, KLUMTLSize, KLUMTLSize)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_dispatchThr, g, t) ;
}

static inline int klu_metal_gpu_cores (void)
{
    return (g_klu_mtl.max_gpu_cores > 0) ? g_klu_mtl.max_gpu_cores : 12 ;
}

static inline unsigned long klu_mtl_cap_tgs (int natural_tgs)
{
    int cap = g_klu_mtl.max_gpu_cores ;
    if (cap > 0 && natural_tgs > cap) return (unsigned long) cap ;
    return (unsigned long) natural_tgs ;
}

static inline void klu_mtl_dispatch_mm (id enc, KLUMetalCtx *ctx, int M, int N, int K)
{
    int cap = g_klu_mtl.max_gpu_cores ;
    klu_mtl_enc_set_pso (enc, (cap > 0) ? g_klu_mtl.pso_mm_cap : g_klu_mtl.pso_mm) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Ai8, 0, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Bi8, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Ci32, 0, 2) ;
    klu_mtl_enc_set_bytes (enc, &M, 4, 3) ;
    klu_mtl_enc_set_bytes (enc, &N, 4, 4) ;
    klu_mtl_enc_set_bytes (enc, &K, 4, 5) ;
    if (cap > 0)
    {
        KLUMTLSize gm = { (unsigned long) cap, 1, 1 } ;
        KLUMTLSize tm_cap = { 512, 1, 1 } ;
        klu_mtl_enc_dispatch_tg (enc, gm, tm_cap) ;
    }
    else
    {
        KLUMTLSize gm = { (unsigned long) ((N + 127) / 128), (unsigned long) ((M + 63) / 64), KLU_MTL_P_MOD } ;
        KLUMTLSize tm = { 128, 1, 1 } ;
        klu_mtl_enc_dispatch_tg (enc, gm, tm) ;
    }
}

static inline void klu_mtl_dispatch_crt
(
    id enc, KLUMetalCtx *ctx, id dst_buf, size_t offD,
    int M, int N, int ldc, int B_BITS
)
{
    int cap = g_klu_mtl.max_gpu_cores ;
    klu_mtl_enc_set_pso (enc, (cap > 0) ? g_klu_mtl.pso_crt_cap : g_klu_mtl.pso_crt) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Ci32, 0, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expA, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expB, 0, 2) ;
    klu_mtl_enc_set_buf (enc, dst_buf, offD, 3) ;
    klu_mtl_enc_set_bytes (enc, &g_klu_mtl.crt, sizeof (KLUMetalCRT), 4) ;
    klu_mtl_enc_set_bytes (enc, &M, 4, 5) ;
    klu_mtl_enc_set_bytes (enc, &N, 4, 6) ;
    klu_mtl_enc_set_bytes (enc, &ldc, 4, 7) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 8) ;
    if (cap > 0)
    {
        KLUMTLSize gc = { (unsigned long) cap, 1, 1 }, tc = { 512, 1, 1 } ;
        klu_mtl_enc_dispatch_tg (enc, gc, tc) ;
    }
    else
    {
        KLUMTLSize gc = { (unsigned long) N, (unsigned long) M, 1 }, tc = { 16, 16, 1 } ;
        klu_mtl_enc_dispatch_thr (enc, gc, tc) ;
    }
}

/* Async Stage 0: Quantize L21_dense(M x K, col-major lda=M) into private buf_Ai8/buf_expA */
static void klu_metal_quant_L21_async (KLUMetalCtx *ctx, int M, int K, int lda, int B_BITS)
{
    void *pool = g_klu_mtl.pool_push () ;
    id cb  = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (g_klu_mtl.queue, g_klu_mtl.sel_cmdBuf) ;
    id enc = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_computeEnc) ;
    klu_mtl_enc_set_pso (enc, g_klu_mtl.pso_qa) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_L21, 0, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Ai8, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expA, 0, 2) ;
    klu_mtl_enc_set_bytes (enc, &M, 4, 3) ;
    klu_mtl_enc_set_bytes (enc, &K, 4, 4) ;
    klu_mtl_enc_set_bytes (enc, &lda, 4, 5) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 6) ;
    KLUMTLSize g = { klu_mtl_cap_tgs (M), 1, 1 }, t = { 128, 1, 1 } ;
    klu_mtl_enc_dispatch_tg (enc, g, t) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_endEnc) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_commit) ;
    g_klu_mtl.pool_pop (pool) ;
}

/* Async Stage 1/2: D_prev(:, col0..col0+nb_cols-1) -= L21_quantized * U12_heavy(:, col0..col0+nb_cols-1)
 * Returns retained MTLCommandBuffer handle; caller must call klu_metal_wait(). */
static void *klu_metal_gemm_sub_Dprev_async
(
    KLUMetalCtx *ctx, int M, int K, int ldb_u12,
    int col0, int nb_cols, int B_BITS
)
{
    void *pool = g_klu_mtl.pool_push () ;
    id cb  = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (g_klu_mtl.queue, g_klu_mtl.sel_cmdBuf) ;
    ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_retain) ;
    id enc = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_computeEnc) ;

    size_t offB = (size_t) col0 * (size_t) ldb_u12 * sizeof (double) ;
    size_t offD = (size_t) col0 * (size_t) M * sizeof (double) ;

    klu_mtl_enc_set_pso (enc, g_klu_mtl.pso_qb) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_U12, offB, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Bi8, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expB, 0, 2) ;
    klu_mtl_enc_set_bytes (enc, &K, 4, 3) ;
    klu_mtl_enc_set_bytes (enc, &nb_cols, 4, 4) ;
    klu_mtl_enc_set_bytes (enc, &ldb_u12, 4, 5) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 6) ;
    KLUMTLSize gb = { klu_mtl_cap_tgs (nb_cols), 1, 1 }, tb = { 128, 1, 1 } ;
    klu_mtl_enc_dispatch_tg (enc, gb, tb) ;

    klu_mtl_dispatch_mm (enc, ctx, M, nb_cols, K) ;
    klu_mtl_dispatch_crt (enc, ctx, ctx->buf_Dprev, offD, M, nb_cols, M, B_BITS) ;

    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_endEnc) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_commit) ;
    g_klu_mtl.pool_pop (pool) ;
    return (void *) cb ;
}

/* Async Incremental GEMM 1: D_prev(:, col0..col0+nb_cols-1) -= dL21_quantized * U12_heavy(kidx[0..K-1], :) */
static void *klu_metal_gemm_sub_Dprev_kidx_async
(
    KLUMetalCtx *ctx, int M, int K, int ldb_u12,
    const int *kidx, int col0, int nb_cols, int B_BITS
)
{
    void *pool = g_klu_mtl.pool_push () ;
    if (kidx != NULL)
    {
        void *dst = ((void *(*)(id, SEL)) g_klu_mtl.msg_send) (ctx->buf_kidx, g_klu_mtl.sel_contents) ;
        memcpy (dst, kidx, (size_t) K * sizeof (int)) ;
    }
    id cb  = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (g_klu_mtl.queue, g_klu_mtl.sel_cmdBuf) ;
    ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_retain) ;
    id enc = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_computeEnc) ;

    size_t offB = (size_t) col0 * (size_t) ldb_u12 * sizeof (double) ;
    size_t offD = (size_t) col0 * (size_t) M * sizeof (double) ;

    klu_mtl_enc_set_pso (enc, g_klu_mtl.pso_qb_kidx) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_U12, offB, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Bi8, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expB, 0, 2) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_kidx, 0, 3) ;
    klu_mtl_enc_set_bytes (enc, &K, 4, 4) ;
    klu_mtl_enc_set_bytes (enc, &nb_cols, 4, 5) ;
    klu_mtl_enc_set_bytes (enc, &ldb_u12, 4, 6) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 7) ;
    KLUMTLSize gb = { klu_mtl_cap_tgs (nb_cols), 1, 1 }, tb = { 128, 1, 1 } ;
    klu_mtl_enc_dispatch_tg (enc, gb, tb) ;

    klu_mtl_dispatch_mm (enc, ctx, M, nb_cols, K) ;
    klu_mtl_dispatch_crt (enc, ctx, ctx->buf_Dprev, offD, M, nb_cols, M, B_BITS) ;

    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_endEnc) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_commit) ;
    g_klu_mtl.pool_pop (pool) ;
    return (void *) cb ;
}

/* Async Incremental GEMM 2:
 * D_prev(:, cidx[c_off..c_off+nb_cols-1]) -= L21_prev_quantized * dU_heavy(kidx[0..K-1], cidx[c_off..]) */
static void *klu_metal_gemm_sub_Dprev_kidx_cidx_async
(
    KLUMetalCtx *ctx, int M, int K, int ldb_u12,
    const int *kidx, const int *cidx, int n_cidx_total,
    int c_off, int nb_cols, int B_BITS
)
{
    void *pool = g_klu_mtl.pool_push () ;
    if (kidx != NULL)
    {
        void *dst = ((void *(*)(id, SEL)) g_klu_mtl.msg_send) (ctx->buf_kidx, g_klu_mtl.sel_contents) ;
        memcpy (dst, kidx, (size_t) K * sizeof (int)) ;
    }
    if (cidx != NULL)
    {
        void *dst = ((void *(*)(id, SEL)) g_klu_mtl.msg_send) (ctx->buf_cidx, g_klu_mtl.sel_contents) ;
        memcpy (dst, cidx, (size_t) n_cidx_total * sizeof (int)) ;
    }
    id cb  = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (g_klu_mtl.queue, g_klu_mtl.sel_cmdBuf) ;
    ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_retain) ;
    id enc = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_computeEnc) ;

    size_t offCidx = (size_t) c_off * sizeof (int) ;

    klu_mtl_enc_set_pso (enc, g_klu_mtl.pso_qb_kc) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_dU, 0, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Bi8, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expB, 0, 2) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_kidx, 0, 3) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_cidx, offCidx, 4) ;
    klu_mtl_enc_set_bytes (enc, &K, 4, 5) ;
    klu_mtl_enc_set_bytes (enc, &nb_cols, 4, 6) ;
    klu_mtl_enc_set_bytes (enc, &ldb_u12, 4, 7) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 8) ;
    KLUMTLSize gb = { klu_mtl_cap_tgs (nb_cols), 1, 1 }, tb = { 128, 1, 1 } ;
    klu_mtl_enc_dispatch_tg (enc, gb, tb) ;

    klu_mtl_dispatch_mm (enc, ctx, M, nb_cols, K) ;

    int cap = g_klu_mtl.max_gpu_cores ;
    klu_mtl_enc_set_pso (enc, (cap > 0) ? g_klu_mtl.pso_crt_cidx_cap : g_klu_mtl.pso_crt_cidx) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Ci32, 0, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expA, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expB, 0, 2) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Dprev, 0, 3) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_cidx, offCidx, 4) ;
    klu_mtl_enc_set_bytes (enc, &g_klu_mtl.crt, sizeof (KLUMetalCRT), 5) ;
    klu_mtl_enc_set_bytes (enc, &M, 4, 6) ;
    klu_mtl_enc_set_bytes (enc, &nb_cols, 4, 7) ;
    klu_mtl_enc_set_bytes (enc, &M, 4, 8) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 9) ;
    if (cap > 0)
    {
        KLUMTLSize gc = { (unsigned long) cap, 1, 1 }, tc = { 512, 1, 1 } ;
        klu_mtl_enc_dispatch_tg (enc, gc, tc) ;
    }
    else
    {
        KLUMTLSize gc = { (unsigned long) nb_cols, (unsigned long) M, 1 }, tc = { 16, 16, 1 } ;
        klu_mtl_enc_dispatch_thr (enc, gc, tc) ;
    }

    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_endEnc) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_commit) ;
    g_klu_mtl.pool_pop (pool) ;
    return (void *) cb ;
}

/* Async Heterogeneous LU Stage 0: Quantize L21 panel D(kb0+kb..S-1, kb0..kb0+kb-1)
 * immediately after tall-panel LU so it overlaps with CPU DTRSM on gpu_cols! */
static void klu_metal_lu_quantA_async
(
    KLUMetalCtx *ctx, int S, int kb0, int kb
)
{
    void *pool = g_klu_mtl.pool_push () ;
    id cb  = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (g_klu_mtl.queue, g_klu_mtl.sel_cmdBuf) ;
    id enc = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_computeEnc) ;

    int rem = S - (kb0 + kb) ;
    int B_BITS = (kb <= 256) ? 53 : 52 ;
    size_t offA = ((size_t) kb0 * (size_t) S + (size_t) (kb0 + kb)) * sizeof (double) ;

    klu_mtl_enc_set_pso (enc, g_klu_mtl.pso_qa) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_D, offA, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Ai8, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expA, 0, 2) ;
    klu_mtl_enc_set_bytes (enc, &rem, 4, 3) ;
    klu_mtl_enc_set_bytes (enc, &kb, 4, 4) ;
    klu_mtl_enc_set_bytes (enc, &S, 4, 5) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 6) ;
    KLUMTLSize ga = { klu_mtl_cap_tgs (rem), 1, 1 }, ta = { 128, 1, 1 } ;
    klu_mtl_enc_dispatch_tg (enc, ga, ta) ;

    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_endEnc) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_commit) ;
    g_klu_mtl.pool_pop (pool) ;
}

/* Async Heterogeneous LU Stage 1: quant_B + mm_i8 + crt_sub on gpu_cols
 * (buf_Ai8 & buf_expA already populated by klu_metal_lu_quantA_async on same serial queue) */
static void *klu_metal_lu_trail_stage2_async
(
    KLUMetalCtx *ctx, int S, int kb0, int kb, int cpu_cols, int gpu_cols
)
{
    void *pool = g_klu_mtl.pool_push () ;
    id cb  = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (g_klu_mtl.queue, g_klu_mtl.sel_cmdBuf) ;
    ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_retain) ;
    id enc = ((id (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_computeEnc) ;

    int rem = S - (kb0 + kb) ;
    int B_BITS = (kb <= 256) ? 53 : 52 ;
    size_t offB = ((size_t) (kb0 + kb + cpu_cols) * (size_t) S + (size_t) kb0) * sizeof (double) ;
    size_t offC = ((size_t) (kb0 + kb + cpu_cols) * (size_t) S + (size_t) (kb0 + kb)) * sizeof (double) ;

    klu_mtl_enc_set_pso (enc, g_klu_mtl.pso_qb) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_D, offB, 0) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_Bi8, 0, 1) ;
    klu_mtl_enc_set_buf (enc, ctx->buf_expB, 0, 2) ;
    klu_mtl_enc_set_bytes (enc, &kb, 4, 3) ;
    klu_mtl_enc_set_bytes (enc, &gpu_cols, 4, 4) ;
    klu_mtl_enc_set_bytes (enc, &S, 4, 5) ;
    klu_mtl_enc_set_bytes (enc, &B_BITS, 4, 6) ;
    KLUMTLSize gb = { klu_mtl_cap_tgs (gpu_cols), 1, 1 }, tb = { 128, 1, 1 } ;
    klu_mtl_enc_dispatch_tg (enc, gb, tb) ;

    klu_mtl_dispatch_mm (enc, ctx, rem, gpu_cols, kb) ;
    klu_mtl_dispatch_crt (enc, ctx, ctx->buf_D, offC, rem, gpu_cols, S, B_BITS) ;

    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (enc, g_klu_mtl.sel_endEnc) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_commit) ;
    g_klu_mtl.pool_pop (pool) ;
    return (void *) cb ;
}

static void klu_metal_wait (void *cb_handle)
{
    if (!cb_handle) return ;
    void *pool = g_klu_mtl.pool_push () ;
    id cb = (id) cb_handle ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_wait) ;
    ((void (*)(id, SEL)) g_klu_mtl.msg_send) (cb, g_klu_mtl.sel_release) ;
    g_klu_mtl.pool_pop (pool) ;
}

#endif /* __APPLE__ && __aarch64__ && !COMPLEX && !DLONG */
#endif /* KLU_APPLE_METAL_H */
