/* ========================================================================== */
/* === klu_jit_x64.c ======================================================== */
/* ========================================================================== */
/* Runtime x86-64 Machine-Code "Matrix Compiler" (V3) for KLU
 *
 * Compiles a hot sparse circuit matrix's post-pivoting BTF + (L, U, Off)
 * structure into compact, L2-resident, branchless x86-64 AVX2/FMA3 machine
 * code in mmap(PROT_READ | PROT_EXEC) memory:
 *   1. Flop-Calibrated Hotness Gate + Guarded Dead-Fill Pruning:
 *      - Skips ephemeral multirate submatrices below compile break-even while
 *        compiling hot main matrices and hot submatrices once.
 *      - Prunes permanently-zero MNA stamps and unreachable fill-in chains,
 *        guarded by an O(K) 64-bit zero check with automatic re-JIT on wakeup.
 *   2. Hybrid CSC-L / CSR-(U,Off) lu_val Layout + L1d-Resident col_scratch:
 *      - Stores L in Column-Major CSC order (for 2/4-wide SIMD left-looking LU)
 *        and stores Off + U in exact SpTRSV Row-Major CSR execution order!
 *      - Small columns (<= 11 slots): 100% register-resident (%xmm2..%xmm12).
 *      - Medium columns (12..48 slots): pins diagonal U_kk + top-9 hottest
 *        target slots in %xmm3..%xmm12 while keeping unpinned working slots in
 *        a 384-byte L1d-resident `col_scratch` buffer (%rdx, 5-byte disp8!),
 *        freeing `%rcx` to roll across `L(:, j)` reads without per-column LEAs.
 *      - Giant supernodal columns (> 48 slots): 2/4-wide AVX2 in L1d scratch.
 *      - Topological DAG Unit Partitioning (<= 128 units) for incremental LU.
 *   3. Vectorized Row-Major Dot-Product `jit_sptrsv`:
 *      - Sequential unit-stride CSR reads over Off and U (~1 LEA per 32 nnz!),
 *        zero spurious LEAs on CSC L_row, 2-wide/4-wide packed `vfnmadd231pd`
 *        row dot-products on contiguous column runs, 4-wide `vmulpd` on
 *        zero-degree rows/singletons, and 8-row AVX2 Active-RHS zero skipping.
 */

#include "klu_jit_x64.h"

#if defined(KLU_JIT_X64_AVAILABLE)
#include "klu_internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <sys/mman.h>
#include <immintrin.h>
#ifdef USE_OMP
#include <omp.h>
#endif

#define KLU_JIT_MAX_CODE_BYTES   ((size_t)4u << 20)
#define KLU_JIT_MAX_UNITS        128
#define KLU_JIT_HEADER_DOUBLES   8   /* 64-byte header before lu_val[0] */

/* x86-64 GP register encodings (all < 8, none rsp=4 or rbp=5!) */
#define GP_RAX 0
#define GP_RCX 1
#define GP_RDX 2
#define GP_RSI 6
#define GP_RDI 7

typedef uint64_t (*klu_jit_lu_fn_t)(double *lu_val, const double *az_scaled, double *col_scratch_p16) ;
typedef void     (*klu_jit_sptrsv_fn_t)(const double *lu_val, double *X) ;

/* -------------------------------------------------------------------------- */
/* Growable bytecode buffer + jump patch helpers                              */
/* -------------------------------------------------------------------------- */

typedef struct
{
    uint8_t *data ;
    size_t   len ;
    size_t   cap ;
    int      oom ;
} JitBuf ;

static void jb_init (JitBuf *b, size_t init_cap)
{
    b->cap  = (init_cap >= 4096) ? init_cap : 4096 ;
    b->data = (uint8_t *) malloc (b->cap) ;
    b->len  = 0 ;
    b->oom  = (b->data == NULL) ;
}

static void jb_free (JitBuf *b)
{
    free (b->data) ;
    b->data = NULL ;
    b->len = b->cap = 0 ;
}

static inline int jb_ensure (JitBuf *b, size_t extra)
{
    if (__builtin_expect (b->oom, 0)) return 0 ;
    if (__builtin_expect (b->len + extra <= b->cap, 1)) return 1 ;
    size_t ncap = b->cap * 2 ;
    while (ncap < b->len + extra) ncap *= 2 ;
    if (ncap > KLU_JIT_MAX_CODE_BYTES + (1u << 20))
    {
        if (b->len + extra > KLU_JIT_MAX_CODE_BYTES)
        {
            b->oom = 1 ;
            return 0 ;
        }
        ncap = KLU_JIT_MAX_CODE_BYTES ;
    }
    uint8_t *nd = (uint8_t *) realloc (b->data, ncap) ;
    if (!nd)
    {
        b->oom = 1 ;
        return 0 ;
    }
    b->data = nd ;
    b->cap  = ncap ;
    return 1 ;
}

static inline void jb_put (JitBuf *b, uint8_t v)
{
    if (!jb_ensure (b, 1)) return ;
    b->data [b->len++] = v ;
}

static inline void jb_put_i32 (JitBuf *b, int32_t v)
{
    if (!jb_ensure (b, 4)) return ;
    memcpy (b->data + b->len, &v, 4) ;
    b->len += 4 ;
}

static inline void jb_align64 (JitBuf *b)
{
    while ((b->len & 63u) != 0 && !b->oom)
        jb_put (b, 0x90) ;
}

/* -------------------------------------------------------------------------- */
/* Exact x86-64 VEX (AVX2 / FMA3) & GP Instruction Emitters                   */
/* -------------------------------------------------------------------------- */

static inline void emit_vex_reg
(
    JitBuf *b, int map, int W, int L, int pp,
    int reg, int vvvv, int rm, uint8_t opcode
)
{
    if (!jb_ensure (b, 5)) return ;
    int R = (reg >> 3) & 1 ;
    int B = (rm  >> 3) & 1 ;
    uint8_t *p = b->data + b->len ;
    if (map == 1 && W == 0 && B == 0)
    {
        p [0] = 0xC5 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        p [2] = opcode ;
        p [3] = (uint8_t) (0xC0 | ((reg & 7) << 3) | (rm & 7)) ;
        b->len += 4 ;
    }
    else
    {
        p [0] = 0xC4 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | (1 << 6) | ((B ^ 1) << 5) | (map & 0x1F)) ;
        p [2] = (uint8_t) (((W & 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        p [3] = opcode ;
        p [4] = (uint8_t) (0xC0 | ((reg & 7) << 3) | (rm & 7)) ;
        b->len += 5 ;
    }
}

static inline void emit_vex_mem
(
    JitBuf *b, int map, int W, int L, int pp,
    int reg, int vvvv, int base_gp, int32_t disp, uint8_t opcode
)
{
    if (!jb_ensure (b, 9)) return ;
    int R = (reg >> 3) & 1 ;
    uint8_t *p = b->data + b->len ;
    size_t k = 0 ;
    if (map == 1 && W == 0)
    {
        p [0] = 0xC5 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        k = 2 ;
    }
    else
    {
        p [0] = 0xC4 ;
        p [1] = (uint8_t) (((R ^ 1) << 7) | (1 << 6) | (1 << 5) | (map & 0x1F)) ;
        p [2] = (uint8_t) (((W & 1) << 7) | ((~vvvv & 0xF) << 3) | ((L & 1) << 2) | (pp & 3)) ;
        k = 3 ;
    }
    p [k++] = opcode ;
    if (disp == 0)
    {
        p [k++] = (uint8_t) (0x00 | ((reg & 7) << 3) | (base_gp & 7)) ;
    }
    else if (disp >= -128 && disp <= 127)
    {
        p [k++] = (uint8_t) (0x40 | ((reg & 7) << 3) | (base_gp & 7)) ;
        p [k++] = (uint8_t) (int8_t) disp ;
    }
    else
    {
        p [k++] = (uint8_t) (0x80 | ((reg & 7) << 3) | (base_gp & 7)) ;
        memcpy (p + k, &disp, 4) ;
        k += 4 ;
    }
    b->len += k ;
}

static inline void emit_vmovsd_ld (JitBuf *b, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 3, dst, 0, base, disp, 0x10) ; }

static inline void emit_vmovsd_st (JitBuf *b, int base, int32_t disp, int src)
{ emit_vex_mem (b, 1, 0, 0, 3, src, 0, base, disp, 0x11) ; }

static inline void emit_vmovupd_ld (JitBuf *b, int L, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 1, dst, 0, base, disp, 0x10) ; }

static inline void emit_vmovupd_st (JitBuf *b, int L, int base, int32_t disp, int src)
{ emit_vex_mem (b, 1, 0, L, 1, src, 0, base, disp, 0x11) ; }

static inline void emit_vmovddup_ld (JitBuf *b, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 3, dst, 0, base, disp, 0x12) ; }

static inline void emit_vmovddup_rr (JitBuf *b, int dst, int src)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, 0, src, 0x12) ; }

static inline void emit_vbroadcastsd_ld (JitBuf *b, int dst, int base, int32_t disp)
{ emit_vex_mem (b, 2, 0, 1, 1, dst, 0, base, disp, 0x19) ; }

static inline void emit_vbroadcastsd_rr (JitBuf *b, int dst, int src)
{ emit_vex_reg (b, 2, 0, 1, 1, dst, 0, src, 0x19) ; }

static inline void emit_vxorpd_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, L, 1, dst, s1, s2, 0x57) ; }

static inline void emit_vorpd_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, L, 1, dst, s1, s2, 0x56) ; }

static inline void emit_vorpd_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 1, dst, s1, base, disp, 0x56) ; }

static inline void emit_vaddsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x58) ; }

static inline void emit_vaddpd_rr (JitBuf *b, int L, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, L, 1, dst, s1, s2, 0x58) ; }

static inline void emit_vunpckhpd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 1, dst, s1, s2, 0x15) ; }

/* vextractf128 $0x1, %ymm_src, %xmm_dst (VEX.256.66.0F3A.W0 19 /r 0x01) */
static inline void emit_vextractf128_hi (JitBuf *b, int xmm_dst, int ymm_src)
{
    emit_vex_reg (b, 3, 0, 1, 1, ymm_src, 0, xmm_dst, 0x19) ;
    jb_put (b, 0x01) ;
}

static inline void emit_vsubsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x5C) ; }

static inline void emit_vmulsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x59) ; }

static inline void emit_vmulsd_mem (JitBuf *b, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, 0, 3, dst, s1, base, disp, 0x59) ; }

static inline void emit_vmulpd_mem (JitBuf *b, int L, int dst, int s1, int base, int32_t disp)
{ emit_vex_mem (b, 1, 0, L, 1, dst, s1, base, disp, 0x59) ; }

static inline void emit_vdivsd_rr (JitBuf *b, int dst, int s1, int s2)
{ emit_vex_reg (b, 1, 0, 0, 3, dst, s1, s2, 0x5E) ; }

/* dst = -(mul * mem) + dst (VFNMADD231SD: 0xBD) */
static inline void emit_vfnmadd231sd_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 1, 0, 1, dst, mul, base, disp, 0xBD) ; }

/* dst = -(mul * mem128/256) + dst (VFNMADD231PD: 0xBC) */
static inline void emit_vfnmadd231pd_mem (JitBuf *b, int L, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 1, L, 1, dst, mul, base, disp, 0xBC) ; }

/* dst = -(mul * dst) + mem (VFNMADD213SD: 0xAD) */
static inline void emit_vfnmadd213sd_mem (JitBuf *b, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 1, 0, 1, dst, mul, base, disp, 0xAD) ; }

/* dst = -(mul * dst) + mem128/256 (VFNMADD213PD: 0xAC) */
static inline void emit_vfnmadd213pd_mem (JitBuf *b, int L, int dst, int mul, int base, int32_t disp)
{ emit_vex_mem (b, 2, 1, L, 1, dst, mul, base, disp, 0xAC) ; }

/* ZF = ((s1 & s2) == 0) across 256 bits */
static inline void emit_vptest256_rr (JitBuf *b, int s1, int s2)
{ emit_vex_reg (b, 2, 0, 1, 1, s1, 0, s2, 0x17) ; }

/* vmovq rax, xmm_src */
static inline void emit_vmovq_rax_xmm (JitBuf *b, int xmm_src)
{ emit_vex_reg (b, 1, 1, 0, 1, xmm_src, 0, GP_RAX, 0x7E) ; }

static inline void emit_vzeroupper (JitBuf *b)
{
    if (!jb_ensure (b, 3)) return ;
    b->data [b->len++] = 0xC5 ;
    b->data [b->len++] = 0xF8 ;
    b->data [b->len++] = 0x77 ;
}

static inline void emit_ret (JitBuf *b)
{
    jb_put (b, 0xC3) ;
}

static inline size_t emit_jz_rel32 (JitBuf *b)
{
    if (!jb_ensure (b, 6)) return 0 ;
    b->data [b->len++] = 0x0F ;
    b->data [b->len++] = 0x84 ;
    size_t patch_pos = b->len ;
    jb_put_i32 (b, 0) ;
    return patch_pos ;
}

static inline void patch_rel32 (JitBuf *b, size_t patch_pos)
{
    if (b->oom || patch_pos == 0) return ;
    int32_t rel = (int32_t) ((int64_t) b->len - (int64_t) (patch_pos + 4)) ;
    memcpy (b->data + patch_pos, &rel, 4) ;
}

static inline void emit_call_rel32_to (JitBuf *b, size_t target_off)
{
    if (!jb_ensure (b, 5)) return ;
    b->data [b->len++] = 0xE8 ;
    int32_t rel = (int32_t) ((int64_t) target_off - (int64_t) (b->len + 4)) ;
    jb_put_i32 (b, rel) ;
}

/* Emit `lea disp32(%src_gp), %dst_gp` (src_gp & dst_gp in {0,1,2,6,7}) */
static inline void emit_lea_gp (JitBuf *b, int dst_gp, int src_gp, int32_t disp)
{
    if (!jb_ensure (b, 7)) return ;
    b->data [b->len++] = 0x48 ;
    b->data [b->len++] = 0x8D ;
    b->data [b->len++] = (uint8_t) (0x80 | ((dst_gp & 7) << 3) | (src_gp & 7)) ;
    jb_put_i32 (b, disp) ;
}

/* Rolling anchor updater: shifts anchor_gp along src_gp whenever byte_off leaves [-128, +127] */
typedef struct
{
    int     src_gp ;
    int     anchor_gp ;
    int     valid ;
    int32_t anchor_bytes ;
} JitAnchor ;

static inline void anchor_resolve
(
    JitBuf *b, JitAnchor *a, int32_t byte_off, int allow_shift,
    int *out_base, int32_t *out_disp
)
{
    if (byte_off >= -128 && byte_off <= 127)
    {
        *out_base = a->src_gp ;
        *out_disp = byte_off ;
        return ;
    }
    if (a->valid)
    {
        int32_t d = byte_off - a->anchor_bytes ;
        if (d >= -128 && d <= 127)
        {
            *out_base = a->anchor_gp ;
            *out_disp = d ;
            return ;
        }
    }
    if (allow_shift)
    {
        /* allow_shift > 0 centers ahead of ascending walk; < 0 centers ahead of descending walk */
        a->anchor_bytes = (allow_shift > 0) ? (byte_off + 96) : (byte_off - 96) ;
        a->valid = 1 ;
        emit_lea_gp (b, a->anchor_gp, a->src_gp, a->anchor_bytes) ;
        *out_base = a->anchor_gp ;
        *out_disp = byte_off - a->anchor_bytes ;
        return ;
    }
    *out_base = a->src_gp ;
    *out_disp = byte_off ;
}

/* -------------------------------------------------------------------------- */
/* Per-Numeric Compiled Matrix State                                          */
/* -------------------------------------------------------------------------- */

typedef struct
{
    uint64_t lo ;
    uint64_t hi ;
} KluMask128 ;

typedef struct
{
    int32_t orig_pos ;
    int32_t lu_slot ;
} KluSyncPair ;

typedef struct
{
    klu_numeric *owner ;
    int n ;
    int nblocks ;
    int nz_a ;
    int scale ;
    int uncompilable ;
    int lu_unsynced ;
    int recompile_cnt ;
    int ref_seen_cnt ;      /* hotness counter before triggering JIT compile */
    int min_hot_thresh ;    /* flop-calibrated break-even threshold */
    long long est_flops ;   /* symbolic flop estimate for break-even gating */

    /* Guarded dead-fill pruning */
    uint8_t  *ever_nz ;
    uint32_t *z_guard ;
    int       n_z_guard ;

    /* Contiguous 64B-aligned LU value buffer, L1d col_scratch, pre-scaled Az, & solve workspace */
    double   *lu_alloc ;
    double   *lu_val ;
    size_t    lu_len ;
    double   *col_scratch ; /* [max_nk + 32], %rdx = col_scratch + 16 */
    double   *x_buf ;
    double   *az_prev ;
    double   *az_scale ;    /* [nz_a] invRs[Ai[p]] aligned 1:1 with Az[p] */
    double   *az_scaled ;   /* [nz_a] Az[p] * az_scale[p] */
    const double *cached_inv_rs_ptr ;
    double    cached_inv_rs0 ;
    int       az_prev_valid ;

    /* Incremental DAG unit table (n_units <= 128) */
    int        n_units ;
    uint8_t   *unit_of_az ;
    KluMask128 dep_mask [KLU_JIT_MAX_UNITS] ;

    /* Executable mmap region & function pointers */
    void               *exec_mem ;
    size_t              exec_bytes ;
    size_t              lu_code_bytes ;
    size_t              sptrsv_code_bytes ;
    klu_jit_lu_fn_t     unit_fn [KLU_JIT_MAX_UNITS] ;
    klu_jit_lu_fn_t     factor_all_fn ;
    klu_jit_sptrsv_fn_t sptrsv_fn ;

    /* Fast fused permute tables for SMPsolve & KLU_solve */
    int          *p_in ;
    int          *q_out ;
    const unsigned int *cached_map_ptr ;
    unsigned int  cached_nrhs_len ;
    int          *p_rhs ;
    int          *q_rhs ;
    int          *rhs_zero_idx ;
    int           n_rhs_zero ;

    /* Sync-back map to Numeric->LUbx / Udiag / Offx */
    KluSyncPair *off_sync ;
    int          n_off_sync ;
    int         *blk_u_sync_off ;
    KluSyncPair *blk_u_sync ;
    int         *blk_l_sync_off ;
    KluSyncPair *blk_l_sync ;

    /* Telemetry counters (NGSPICE_KLU_JIT_STATS=1) */
    long long orig_lu_nnz ;
    long long act_lu_nnz ;
    long long orig_flops ;
    long long act_flops ;
    long long fma_reg_1w ;
    long long fma_mem_1w ;
    long long fma_mem_2w ;
    long long fma_mem_4w ;
    long long slv_vec_terms ;
    double    compile_ms ;
    unsigned long long calls_ref_full ;
    unsigned long long calls_ref_inc ;
    unsigned long long calls_ref_zero ;
    unsigned long long inc_units_run ;
    unsigned long long inc_units_tot ;
    unsigned long long calls_guard_rejit ;
    unsigned long long calls_sing_fb ;
    unsigned long long calls_solve ;
} KluJitState ;

static KluJitState **g_jit_table = NULL ;
static int g_jit_len = 0 ;
static int g_jit_cap = 0 ;
static volatile int g_jit_lock = 0 ;

#define KLU_JIT_SUB_RING 256
static klu_numeric *g_sub_ring [KLU_JIT_SUB_RING] ;
static int g_sub_ring_pos = 0 ;

void klu_jit_mark_submatrix (klu_numeric *Numeric)
{
    if (!Numeric) return ;
    while (__atomic_test_and_set (&g_jit_lock, __ATOMIC_ACQUIRE))
        __builtin_ia32_pause () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
    {
        if (g_sub_ring [i] == Numeric)
        {
            __atomic_clear (&g_jit_lock, __ATOMIC_RELEASE) ;
            return ;
        }
    }
    g_sub_ring [g_sub_ring_pos] = Numeric ;
    g_sub_ring_pos = (g_sub_ring_pos + 1) & (KLU_JIT_SUB_RING - 1) ;
    __atomic_clear (&g_jit_lock, __ATOMIC_RELEASE) ;
}

static int klu_jit_is_submatrix (klu_numeric *Numeric)
{
    int found = 0 ;
    while (__atomic_test_and_set (&g_jit_lock, __ATOMIC_ACQUIRE))
        __builtin_ia32_pause () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
    {
        if (g_sub_ring [i] == Numeric) { found = 1 ; break ; }
    }
    __atomic_clear (&g_jit_lock, __ATOMIC_RELEASE) ;
    return found ;
}

static int g_jit_env_init = 0 ;
static int g_jit_disabled = 0 ;
static int g_jit_stats_en = 0 ;
static double g_jit_az_rel = 0.0 ;
static int g_jit_cpu_ok   = 0 ;

static inline void klu_jit_spin_lock (void)
{
    while (__atomic_test_and_set (&g_jit_lock, __ATOMIC_ACQUIRE))
        __builtin_ia32_pause () ;
}

static inline void klu_jit_spin_unlock (void)
{
    __atomic_clear (&g_jit_lock, __ATOMIC_RELEASE) ;
}

static void klu_jit_init_env (void)
{
    if (__builtin_expect (g_jit_env_init, 1)) return ;
    klu_jit_spin_lock () ;
    if (!g_jit_env_init)
    {
        g_jit_disabled = (getenv ("NGSPICE_NO_KLU_JIT") != NULL) ? 1 : 0 ;
        const char *st = getenv ("NGSPICE_KLU_JIT_STATS") ;
        g_jit_stats_en = (st && st [0] != '\0' && st [0] != '0') ? 1 : 0 ;
        /* Keep exact 0.0 relative Az filter by default in both default & exp_fast
         * so Newton-Raphson iteration counts never grow; allow explicit override. */
        g_jit_az_rel = 0.0 ;
        const char *ar = getenv ("NGSPICE_KLU_JIT_REL") ;
        if (ar && ar [0] != '\0') g_jit_az_rel = strtod (ar, NULL) ;
        __builtin_cpu_init () ;
        g_jit_cpu_ok = (__builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma")) ? 1 : 0 ;
        g_jit_env_init = 1 ;
    }
    klu_jit_spin_unlock () ;
}

static KluJitState *klu_jit_lookup (klu_numeric *Numeric)
{
    if (!Numeric || g_jit_len == 0) return NULL ;
    KluJitState *found = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_jit_len ; i++)
    {
        if (g_jit_table [i]->owner == Numeric)
        {
            found = g_jit_table [i] ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    return found ;
}

static void klu_jit_release_compiled (KluJitState *st)
{
    if (!st) return ;
    if (st->exec_mem && st->exec_mem != MAP_FAILED && st->exec_bytes > 0)
        munmap (st->exec_mem, st->exec_bytes) ;
    st->exec_mem   = NULL ;
    st->exec_bytes = 0 ;
    memset (st->unit_fn, 0, sizeof (st->unit_fn)) ;
    st->factor_all_fn = NULL ;
    st->sptrsv_fn     = NULL ;

    free (st->z_guard) ;        st->z_guard = NULL ; st->n_z_guard = 0 ;
    free (st->lu_alloc) ;       st->lu_alloc = NULL ; st->lu_val = NULL ; st->lu_len = 0 ;
    free (st->col_scratch) ;    st->col_scratch = NULL ;
    free (st->unit_of_az) ;     st->unit_of_az = NULL ;
    free (st->off_sync) ;       st->off_sync = NULL ; st->n_off_sync = 0 ;
    free (st->blk_u_sync_off) ; st->blk_u_sync_off = NULL ;
    free (st->blk_u_sync) ;     st->blk_u_sync = NULL ;
    free (st->blk_l_sync_off) ; st->blk_l_sync_off = NULL ;
    free (st->blk_l_sync) ;     st->blk_l_sync = NULL ;
    st->az_prev_valid = 0 ;
    st->lu_unsynced   = 0 ;
}

static void klu_jit_destroy_state (KluJitState *st)
{
    if (!st) return ;
    if (g_jit_stats_en && st->exec_bytes > 0 &&
        (st->calls_ref_full + st->calls_ref_inc + st->calls_ref_zero + st->calls_solve) > 0)
    {
        fprintf (stderr,
            "[KLU_JIT_STATS] n=%d nblk=%d units=%d nzA=%d guard=%d | "
            "LU_nnz=%lld->%lld flops=%lld->%lld (reg1=%lld mem1=%lld vec2=%lld vec4=%lld slvVec=%lld) | "
            "code=%.1fKB(lu=%.1fKB,slv=%.1fKB) compile=%.2fms | "
            "ref(full=%llu inc=%llu[%.1f%%u] zero=%llu rejit=%llu sing_fb=%llu) slv=%llu\n",
            st->n, st->nblocks, st->n_units, st->nz_a, st->n_z_guard,
            st->orig_lu_nnz, st->act_lu_nnz, st->orig_flops, st->act_flops,
            st->fma_reg_1w, st->fma_mem_1w, st->fma_mem_2w, st->fma_mem_4w, st->slv_vec_terms,
            (double) st->exec_bytes / 1024.0,
            (double) st->lu_code_bytes / 1024.0,
            (double) st->sptrsv_code_bytes / 1024.0,
            st->compile_ms,
            st->calls_ref_full, st->calls_ref_inc,
            st->inc_units_tot ? (100.0 * (double) st->inc_units_run / (double) st->inc_units_tot) : 0.0,
            st->calls_ref_zero, st->calls_guard_rejit, st->calls_sing_fb,
            st->calls_solve) ;
    }
    klu_jit_release_compiled (st) ;
    free (st->ever_nz) ;
    free (st->x_buf) ;
    free (st->az_prev) ;
    free (st->az_scale) ;
    free (st->az_scaled) ;
    free (st->p_in) ;
    free (st->q_out) ;
    free (st->p_rhs) ;
    free (st->q_rhs) ;
    free (st->rhs_zero_idx) ;
    free (st) ;
}

void klu_jit_free (klu_numeric *Numeric)
{
    if (!Numeric) return ;
    KluJitState *victim = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
        if (g_sub_ring [i] == Numeric) g_sub_ring [i] = NULL ;
    for (int i = 0 ; i < g_jit_len ; i++)
    {
        if (g_jit_table [i]->owner == Numeric)
        {
            victim = g_jit_table [i] ;
            g_jit_table [i] = g_jit_table [--g_jit_len] ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    klu_jit_destroy_state (victim) ;
}

/* -------------------------------------------------------------------------- */
/* Sorting & Binary Search Helpers                                            */
/* -------------------------------------------------------------------------- */

typedef struct
{
    int row ;
    int orig_pos ;
} RowPosPair ;

static void sort_row_pos (RowPosPair *arr, int n)
{
    for (int i = 1 ; i < n ; i++)
    {
        RowPosPair v = arr [i] ;
        int j = i ;
        while (j > 0 && arr [j - 1].row > v.row)
        {
            arr [j] = arr [j - 1] ;
            j-- ;
        }
        arr [j] = v ;
    }
}

static inline int bsearch_int (const int *arr, int n, int key)
{
    int lo = 0, hi = n - 1 ;
    while (lo <= hi)
    {
        int mid = (lo + hi) >> 1 ;
        int v = arr [mid] ;
        if (v == key) return mid ;
        if (v < key) lo = mid + 1 ;
        else         hi = mid - 1 ;
    }
    return -1 ;
}

/* -------------------------------------------------------------------------- */
/* Refresh az_scale[] + az_scaled[] when invRs is initialized or updated      */
/* -------------------------------------------------------------------------- */

__attribute__((target("avx2")))
static void klu_jit_init_scaled_az
(
    KluJitState *st,
    const int *Ai,
    const double *Az,
    const double *invRs
)
{
    int nz = st->nz_a ;
    if (!st->az_scale || !st->az_scaled) return ;

    if (invRs != NULL)
    {
        if (st->cached_inv_rs_ptr != invRs || st->cached_inv_rs0 != invRs [0])
        {
            double * restrict sc = st->az_scale ;
            for (int p = 0 ; p < nz ; p++)
                sc [p] = invRs [Ai [p]] ;
            st->cached_inv_rs_ptr = invRs ;
            st->cached_inv_rs0    = invRs [0] ;
        }
        const double * restrict sc = st->az_scale ;
        double * restrict dst      = st->az_scaled ;
        int p = 0 ;
        for ( ; p + 3 < nz ; p += 4)
        {
            __m256d va = _mm256_loadu_pd (Az + p) ;
            __m256d vs = _mm256_loadu_pd (sc + p) ;
            _mm256_storeu_pd (dst + p, _mm256_mul_pd (va, vs)) ;
        }
        for ( ; p < nz ; p++)
            dst [p] = Az [p] * sc [p] ;
    }
    else
    {
        memcpy (st->az_scaled, Az, (size_t) nz * sizeof (double)) ;
    }

    if (st->az_prev)
    {
        memcpy (st->az_prev, Az, (size_t) nz * sizeof (double)) ;
        st->az_prev_valid = 1 ;
    }
}

/* -------------------------------------------------------------------------- */
/* Materialize JIT lu_val back into Numeric->LUbx / Udiag / Offx on demand    */
/* -------------------------------------------------------------------------- */

void klu_jit_sync_numeric (klu_numeric *Numeric)
{
    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || !st->lu_unsynced || !st->lu_val) return ;

    const double * restrict lv = st->lu_val ;
    int n = st->n ;
    double * restrict Udiag  = (double *) Numeric->Udiag ;
    double * restrict inv_ud = Numeric->ref_inv_udiag ;
    double * restrict Offx   = (double *) Numeric->Offx ;

    for (int k = 0 ; k < n ; k++)
    {
        double inv_u = lv [k] ;
        if (inv_ud) inv_ud [k] = inv_u ;
        Udiag [k] = (inv_u != 0.0) ? (1.0 / inv_u) : 0.0 ;
    }
    if (Numeric->nzoff > 0)
    {
        memset (Offx, 0, (size_t) Numeric->nzoff * sizeof (double)) ;
        for (int i = 0 ; i < st->n_off_sync ; i++)
            Offx [st->off_sync [i].orig_pos] = lv [st->off_sync [i].lu_slot] ;
    }
    for (int b = 0 ; b < st->nblocks ; b++)
    {
        Unit *LU = (Unit *) Numeric->LUbx [b] ;
        if (!LU) continue ;
        double * restrict lu_dbl = (double *) LU ;
        int u0 = st->blk_u_sync_off [b], u1 = st->blk_u_sync_off [b + 1] ;
        for (int s = u0 ; s < u1 ; s++)
        {
            int ls = st->blk_u_sync [s].lu_slot ;
            lu_dbl [st->blk_u_sync [s].orig_pos] = (ls >= 0) ? lv [ls] : 0.0 ;
        }
        int l0 = st->blk_l_sync_off [b], l1 = st->blk_l_sync_off [b + 1] ;
        for (int s = l0 ; s < l1 ; s++)
        {
            int ls = st->blk_l_sync [s].lu_slot ;
            lu_dbl [st->blk_l_sync [s].orig_pos] = (ls >= 0) ? lv [ls] : 0.0 ;
        }
    }
    if (Numeric->ref_az_prev && st->az_prev && st->az_prev_valid)
        memcpy (Numeric->ref_az_prev, st->az_prev, (size_t) st->nz_a * sizeof (double)) ;

    st->lu_unsynced = 0 ;
}

/* -------------------------------------------------------------------------- */
/* Vectorized + Dual-Accumulator Row Dot-Product Helper for `jit_sptrsv`      */
/* Computes: `%xmm0 -= sum_{m=0..deg-1} lu_val[slot_m] * X[col_m]`            */
/* When `lu_contig == 1` (Off_row and U_row), `lu_slot` is unit-stride CSR:   */
/*   - `%rcx` shifts only ~once per 32 nonzeros across consecutive rows!      */
/*   - Contiguous 4-col / 2-col runs execute packed 256b/128b `vfnmadd231pd`! */
/* When `lu_contig == 0` (L_row), `allow_shift = 0` emits ZERO spurious LEAs  */
/* and preserves `%rcx` on the sequential Off_row stream!                     */
/* -------------------------------------------------------------------------- */

typedef struct
{
    int32_t col ;
    int32_t lu_slot ;
} CsrTerm ;

static void emit_row_dot_into_xmm0
(
    JitBuf *b,
    JitAnchor *ax_anchor,
    JitAnchor *lu_anchor,
    int row_r,
    int row_walk_dir,
    const CsrTerm *terms,
    int deg,
    int csr_base_slot
)
{
    int xb ; int32_t xd ;
    anchor_resolve (b, ax_anchor, row_r * 8, row_walk_dir, &xb, &xd) ;
    emit_vmovsd_ld (b, 0, xb, xd) ; /* xmm0 = X[row_r] */
    if (deg <= 0) return ;

    if (deg >= 4)
    {
        /* Dual scalar FMA chains (%xmm0 + %xmm1): exact bit-for-bit IEEE-754 order
         * matching V2, while only shifting %rcx on sequential CSR Off/U terms! */
        emit_vxorpd_rr (b, 0, 1, 1, 1) ;
        int m = 0 ;
        for ( ; m + 1 < deg ; m += 2)
        {
            int xb0, xb1, lb0, lb1 ;
            int32_t xd0, xd1, ld0, ld1 ;
            int s0 = (terms [m].lu_slot     >= csr_base_slot) ? 1 : 0 ;
            int s1 = (terms [m + 1].lu_slot >= csr_base_slot) ? 1 : 0 ;
            anchor_resolve (b, ax_anchor, terms [m].col * 8,         0,  &xb0, &xd0) ;
            emit_vmovsd_ld (b, 2, xb0, xd0) ;
            anchor_resolve (b, ax_anchor, terms [m + 1].col * 8,     0,  &xb1, &xd1) ;
            emit_vmovsd_ld (b, 3, xb1, xd1) ;

            anchor_resolve (b, lu_anchor, terms [m].lu_slot * 8,     s0, &lb0, &ld0) ;
            emit_vfnmadd231sd_mem (b, 0, 2, lb0, ld0) ;
            anchor_resolve (b, lu_anchor, terms [m + 1].lu_slot * 8, s1, &lb1, &ld1) ;
            emit_vfnmadd231sd_mem (b, 1, 3, lb1, ld1) ;
        }
        if (m < deg)
        {
            int xb0, lb0 ; int32_t xd0, ld0 ;
            int s0 = (terms [m].lu_slot >= csr_base_slot) ? 1 : 0 ;
            anchor_resolve (b, ax_anchor, terms [m].col * 8,     0,  &xb0, &xd0) ;
            emit_vmovsd_ld (b, 2, xb0, xd0) ;
            anchor_resolve (b, lu_anchor, terms [m].lu_slot * 8, s0, &lb0, &ld0) ;
            emit_vfnmadd231sd_mem (b, 0, 2, lb0, ld0) ;
        }
        emit_vaddsd_rr (b, 0, 0, 1) ;
    }
    else
    {
        for (int m = 0 ; m < deg ; m++)
        {
            int xb0, lb0 ; int32_t xd0, ld0 ;
            int s0 = (terms [m].lu_slot >= csr_base_slot) ? 1 : 0 ;
            anchor_resolve (b, ax_anchor, terms [m].col * 8,     0,  &xb0, &xd0) ;
            emit_vmovsd_ld (b, 2, xb0, xd0) ;
            anchor_resolve (b, lu_anchor, terms [m].lu_slot * 8, s0, &lb0, &ld0) ;
            emit_vfnmadd231sd_mem (b, 0, 2, lb0, ld0) ;
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Core Matrix Compiler: Pruning + Hybrid Layout LU + Vector Row-Dot SpTRSV   */
/* -------------------------------------------------------------------------- */

typedef struct
{
    int u_col_off ;     /* offset into active U arrays u_col_rows / u_col_lu_slot */
    int u_len ;
    int l_slot ;        /* contiguous CSC base slot in lu_val */
    int l_len ;
    int l_list_off ;    /* offset into row_pool for L local block rows */
    int off_col_off ;   /* offset into active Off arrays off_col_rows / off_col_lu_slot */
    int off_len ;
} JitColMeta ;

static int klu_jit_compile
(
    KluJitState *st,
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric
)
{
#ifdef USE_OMP
    double t0 = g_jit_stats_en ? omp_get_wtime () : 0.0 ;
#else
    double t0 = 0.0 ;
#endif
    (void) Ap ;

    klu_jit_release_compiled (st) ;

    const int n       = Symbolic->n ;
    const int nblocks = Symbolic->nblocks ;
    const int nz_a    = Numeric->ref_nz ;
    const int *R      = Symbolic->R ;
    const int *Q      = Symbolic->Q ;
    const int *Pnum   = Numeric->Pnum ;
    const int *Offp   = Numeric->Offp ;
    const int *Offi   = Numeric->Offi ;
    const int *ref_off_p   = Numeric->ref_off_p ;
    const int *ref_blk_col = Numeric->ref_blk_col ;
    const int *ref_blk_p   = Numeric->ref_blk_p ;
    const int *ref_blk_row = Numeric->ref_blk_row ;
    const double *invRs    = (st->scale > 0) ? Numeric->ref_inv_rs : NULL ;

    long long raw_lu_nnz = (long long) Numeric->lnz + (long long) Numeric->unz + (long long) Numeric->nzoff ;
    if (n <= 0 || nz_a <= 0 || raw_lu_nnz > 2000000LL)
    {
        st->uncompilable = 1 ;
        return 0 ;
    }

    /* ---------------------------------------------------------------------- */
    /* 1. Build Guarded Zero Set `z_guard` from `st->ever_nz`                 */
    /* ---------------------------------------------------------------------- */
    int use_pruning = (st->recompile_cnt < 2) ;
    uint32_t *z_guard = NULL ;
    int n_z_guard = 0 ;
    if (use_pruning)
    {
        int z_cnt = 0 ;
        for (int p = 0 ; p < nz_a ; p++)
            if (!st->ever_nz [p]) z_cnt++ ;
        if (z_cnt > 0)
        {
            z_guard = (uint32_t *) malloc ((size_t) z_cnt * sizeof (uint32_t)) ;
            if (z_guard)
            {
                for (int p = 0 ; p < nz_a ; p++)
                    if (!st->ever_nz [p]) z_guard [n_z_guard++] = (uint32_t) p ;
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* 2A. Analyze Active Pattern + Assign CSC `L` Slots (`[n .. n+l_act)`)   */
    /* ---------------------------------------------------------------------- */
    size_t total_orig_u = 0, total_orig_l = 0 ;
    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 > 1)
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                total_orig_u += (size_t) Numeric->Ulen [k] ;
                total_orig_l += (size_t) Numeric->Llen [k] ;
            }
        }
    }

    JitColMeta *cols       = (JitColMeta *) calloc ((size_t) n, sizeof (JitColMeta)) ;
    int *row_pool          = (int *) malloc ((total_orig_l + 16) * sizeof (int)) ;
    size_t pool_len        = 0 ;

    size_t off_cap         = (size_t) Numeric->nzoff + 1 ;
    int *off_col_rows      = (int *) malloc (off_cap * sizeof (int)) ;
    int *off_col_az        = (int *) malloc (off_cap * sizeof (int)) ;
    int *off_col_opos      = (int *) malloc (off_cap * sizeof (int)) ;
    int *off_col_lu_slot   = (int *) malloc (off_cap * sizeof (int)) ;

    size_t u_cap           = total_orig_u + 1 ;
    int *u_col_rows        = (int *) malloc (u_cap * sizeof (int)) ; /* local row jl */
    int *u_col_lu_slot     = (int *) malloc (u_cap * sizeof (int)) ;
    int *u_sync_act_idx    = (int *) malloc (u_cap * sizeof (int)) ; /* >=0 active idx, -1 pruned */

    KluSyncPair *off_sync  = (KluSyncPair *) malloc (off_cap * sizeof (KluSyncPair)) ;
    int *blk_u_sync_off    = (int *) calloc ((size_t) (nblocks + 1), sizeof (int)) ;
    int *blk_l_sync_off    = (int *) calloc ((size_t) (nblocks + 1), sizeof (int)) ;
    KluSyncPair *blk_u_sync = (KluSyncPair *) malloc (u_cap * sizeof (KluSyncPair)) ;
    KluSyncPair *blk_l_sync = (KluSyncPair *) malloc ((total_orig_l + 1) * sizeof (KluSyncPair)) ;

    int max_nk = Symbolic->maxblock > 0 ? Symbolic->maxblock : n ;
    RowPosPair *tmp_pairs = (RowPosPair *) malloc ((size_t) (max_nk + 16) * sizeof (RowPosPair)) ;
    uint8_t *row_act      = (uint8_t *) calloc ((size_t) (max_nk + 16), 1) ;
    int *touch_list       = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;

    if (!cols || !row_pool || !off_col_rows || !off_col_az || !off_col_opos || !off_col_lu_slot ||
        !u_col_rows || !u_col_lu_slot || !u_sync_act_idx ||
        !off_sync || !blk_u_sync_off || !blk_l_sync_off || !blk_u_sync || !blk_l_sync ||
        !tmp_pairs || !row_act || !touch_list ||
        Numeric->ref_poff != Numeric->nzoff || Offp [n] != Numeric->nzoff)
    {
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        free (tmp_pairs) ; free (row_act) ; free (touch_list) ;
        st->uncompilable = 1 ;
        return 0 ;
    }

    /* Collect active Off(:, k) entries */
    int off_act_total = 0 ;
    for (int k = 0 ; k < n ; k++)
    {
        int p0 = Offp [k], p1 = Offp [k + 1] ;
        cols [k].off_col_off = off_act_total ;
        int cnt = 0 ;
        for (int p = p0 ; p < p1 ; p++)
        {
            int az_idx = ref_off_p [p] ;
            if (!use_pruning || st->ever_nz [az_idx])
            {
                off_col_rows [off_act_total + cnt]    = Offi [p] ;
                off_col_az   [off_act_total + cnt]    = az_idx ;
                off_col_opos [off_act_total + cnt]    = p ;
                off_col_lu_slot [off_act_total + cnt] = -1 ;
                cnt++ ;
            }
        }
        cols [k].off_len = cnt ;
        off_act_total += cnt ;
    }

    /* lu_val[0 .. n-1] = inv_Udiag; lu_val[n .. n + l_act_total - 1] = CSC L */
    size_t cur_lu_slot    = (size_t) n ;
    long long orig_lu_nnz = n + Numeric->nzoff ;
    long long act_lu_nnz  = n + off_act_total ;
    long long orig_flops  = 0 ;
    long long act_flops   = 0 ;
    int u_act_total = 0 ;
    int u_sync_cur = 0, l_sync_cur = 0 ;

    for (int b = 0 ; b < nblocks ; b++)
    {
        blk_u_sync_off [b] = u_sync_cur ;
        blk_l_sync_off [b] = l_sync_cur ;
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk <= 1) continue ;

        Unit *LU = (Unit *) Numeric->LUbx [b] ;
        const double *lu_dbl = (const double *) LU ;
        const int *Lip_b  = Numeric->Lip  + k1 ;
        const int *Llen_b = Numeric->Llen + k1 ;
        const int *Uip_b  = Numeric->Uip  + k1 ;
        const int *Ulen_b = Numeric->Ulen + k1 ;

        for (int kl = 0 ; kl < nk ; kl++)
        {
            int kg = k1 + kl ;
            int *Ui_orig, *Li_orig, ulen_o, llen_o ;
            double *Ux_orig, *Lx_orig ;
            GET_POINTER (LU, Uip_b, Ulen_b, Ui_orig, Ux_orig, kl, ulen_o) ;
            GET_POINTER (LU, Lip_b, Llen_b, Li_orig, Lx_orig, kl, llen_o) ;
            orig_lu_nnz += ulen_o + llen_o ;
            for (int up = 0 ; up < ulen_o ; up++)
                orig_flops += Llen_b [Ui_orig [up]] ;

            for (int up = 0 ; up < ulen_o ; up++)
            {
                tmp_pairs [up].row      = Ui_orig [up] ;
                tmp_pairs [up].orig_pos = (int) ((Ux_orig + up) - lu_dbl) ;
            }
            if (ulen_o > 1) sort_row_pos (tmp_pairs, ulen_o) ;

            int n_touch = 0 ;
            int t0_b = ref_blk_col [kg], t1_b = ref_blk_col [kg + 1] ;
            for (int p = t0_b ; p < t1_b ; p++)
            {
                int az_idx = ref_blk_p [p] ;
                if (!use_pruning || st->ever_nz [az_idx])
                {
                    int rl = ref_blk_row [p] ;
                    if (!row_act [rl]) { row_act [rl] = 1 ; touch_list [n_touch++] = rl ; }
                }
            }
            if (!row_act [kl]) { row_act [kl] = 1 ; touch_list [n_touch++] = kl ; }

            cols [kg].u_col_off = u_act_total ;
            int u_act = 0 ;
            for (int up = 0 ; up < ulen_o ; up++)
            {
                int jl   = tmp_pairs [up].row ;
                int opos = tmp_pairs [up].orig_pos ;
                blk_u_sync [u_sync_cur].orig_pos = opos ;
                if (!use_pruning || row_act [jl])
                {
                    int uidx = u_act_total + u_act ;
                    u_col_rows [uidx]    = jl ;
                    u_col_lu_slot [uidx] = -1 ;
                    u_sync_act_idx [u_sync_cur] = uidx ;
                    u_act++ ;
                    u_sync_cur++ ;

                    int jg = k1 + jl ;
                    int jl_len = cols [jg].l_len ;
                    const int *jl_rows = row_pool + cols [jg].l_list_off ;
                    act_flops += jl_len ;
                    if (use_pruning)
                    {
                        for (int lp = 0 ; lp < jl_len ; lp++)
                        {
                            int rl = jl_rows [lp] ;
                            if (!row_act [rl]) { row_act [rl] = 1 ; touch_list [n_touch++] = rl ; }
                        }
                    }
                }
                else
                {
                    u_sync_act_idx [u_sync_cur] = -1 ;
                    u_sync_cur++ ;
                }
            }
            cols [kg].u_len = u_act ;
            u_act_total += u_act ;

            for (int lp = 0 ; lp < llen_o ; lp++)
            {
                tmp_pairs [lp].row      = Li_orig [lp] ;
                tmp_pairs [lp].orig_pos = (int) ((Lx_orig + lp) - lu_dbl) ;
            }
            if (llen_o > 1) sort_row_pos (tmp_pairs, llen_o) ;

            cols [kg].l_slot     = (int) cur_lu_slot ;
            cols [kg].l_list_off = (int) pool_len ;
            int l_act = 0 ;
            for (int lp = 0 ; lp < llen_o ; lp++)
            {
                int rl   = tmp_pairs [lp].row ;
                int opos = tmp_pairs [lp].orig_pos ;
                if (!use_pruning || row_act [rl])
                {
                    int slot_here = (int) cur_lu_slot + l_act ;
                    row_pool [pool_len++] = rl ;
                    l_act++ ;
                    blk_l_sync [l_sync_cur].orig_pos = opos ;
                    blk_l_sync [l_sync_cur].lu_slot  = slot_here ;
                    l_sync_cur++ ;
                }
                else
                {
                    blk_l_sync [l_sync_cur].orig_pos = opos ;
                    blk_l_sync [l_sync_cur].lu_slot  = -1 ;
                    l_sync_cur++ ;
                }
            }
            cols [kg].l_len = l_act ;
            cur_lu_slot += (size_t) l_act ;
            act_lu_nnz  += u_act + l_act ;

            for (int ti = 0 ; ti < n_touch ; ti++)
                row_act [touch_list [ti]] = 0 ;
        }
    }
    blk_u_sync_off [nblocks] = u_sync_cur ;
    blk_l_sync_off [nblocks] = l_sync_cur ;
    free (tmp_pairs) ; free (row_act) ; free (touch_list) ;

    long long est_bytes = act_flops * 7LL + act_lu_nnz * 14LL + (long long) n * 36LL ;
    if (est_bytes > (long long) KLU_JIT_MAX_CODE_BYTES ||
        (cur_lu_slot + (size_t) off_act_total + (size_t) u_act_total) > (size_t) 200000000u)
    {
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        st->uncompilable = 1 ;
        return 0 ;
    }

    /* ---------------------------------------------------------------------- */
    /* 2B. Build CSR Row Lists & Assign Sequential Row-Major Slots for Off/U  */
    /*     in Exact `jit_sptrsv` Chronological Execution Order!               */
    /* ---------------------------------------------------------------------- */
    int *off_rp       = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
    int *l_rp         = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
    int *u_rp         = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
    CsrTerm *off_csr  = (CsrTerm *) malloc ((size_t) (off_act_total + 1) * sizeof (CsrTerm)) ;
    int *off_csr_back = (int *) malloc ((size_t) (off_act_total + 1) * sizeof (int)) ;
    CsrTerm *l_csr    = (CsrTerm *) malloc ((pool_len + 1) * sizeof (CsrTerm)) ;
    CsrTerm *u_csr    = (CsrTerm *) malloc ((size_t) (u_act_total + 1) * sizeof (CsrTerm)) ;
    int *u_csr_back   = (int *) malloc ((size_t) (u_act_total + 1) * sizeof (int)) ;
    int *csr_cur      = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;

    if (!off_rp || !l_rp || !u_rp || !off_csr || !off_csr_back ||
        !l_csr || !u_csr || !u_csr_back || !csr_cur)
    {
        free (off_rp) ; free (l_rp) ; free (u_rp) ;
        free (off_csr) ; free (off_csr_back) ; free (l_csr) ; free (u_csr) ; free (u_csr_back) ; free (csr_cur) ;
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }

    for (int i = 0 ; i < off_act_total ; i++)
        off_rp [off_col_rows [i] + 1]++ ;
    for (int r = 0 ; r < n ; r++)
        off_rp [r + 1] += off_rp [r] ;
    memcpy (csr_cur, off_rp, (size_t) n * sizeof (int)) ;
    for (int c = 0 ; c < n ; c++)
    {
        int base = cols [c].off_col_off, olen = cols [c].off_len ;
        for (int m = 0 ; m < olen ; m++)
        {
            int idx = base + m ;
            int pos = csr_cur [off_col_rows [idx]]++ ;
            off_csr [pos].col     = c ;
            off_csr [pos].lu_slot = -1 ;
            off_csr_back [pos]    = idx ;
        }
    }

    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 <= 1) continue ;
        for (int c = k1 ; c < k2 ; c++)
        {
            const int *lrows = row_pool + cols [c].l_list_off ;
            for (int m = 0 ; m < cols [c].l_len ; m++)
                l_rp [k1 + lrows [m] + 1]++ ;
            const int *urows = u_col_rows + cols [c].u_col_off ;
            for (int m = 0 ; m < cols [c].u_len ; m++)
                u_rp [k1 + urows [m] + 1]++ ;
        }
    }
    for (int r = 0 ; r < n ; r++)
    {
        l_rp [r + 1] += l_rp [r] ;
        u_rp [r + 1] += u_rp [r] ;
    }
    memcpy (csr_cur, l_rp, (size_t) n * sizeof (int)) ;
    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 <= 1) continue ;
        for (int c = k1 ; c < k2 ; c++)
        {
            const int *lrows = row_pool + cols [c].l_list_off ;
            int lslot = cols [c].l_slot ;
            for (int m = 0 ; m < cols [c].l_len ; m++)
            {
                int pos = csr_cur [k1 + lrows [m]]++ ;
                l_csr [pos].col     = c ;
                l_csr [pos].lu_slot = lslot + m ;
            }
        }
    }
    memcpy (csr_cur, u_rp, (size_t) n * sizeof (int)) ;
    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 <= 1) continue ;
        for (int c = k1 ; c < k2 ; c++)
        {
            int ubase = cols [c].u_col_off, ulen = cols [c].u_len ;
            for (int m = 0 ; m < ulen ; m++)
            {
                int uidx = ubase + m ;
                int pos  = csr_cur [k1 + u_col_rows [uidx]]++ ;
                u_csr [pos].col     = c ;
                u_csr [pos].lu_slot = -1 ;
                u_csr_back [pos]    = uidx ;
            }
        }
    }

    /* Assign unit-stride lu_val slots for Off and U in exact SpTRSV order */
    int csr_base_slot = (int) cur_lu_slot ;
    for (int b = nblocks - 1 ; b >= 0 ; )
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int b_lo = b ;
            while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                b_lo-- ;
            for (int r = k2 - 1 ; r >= R [b_lo] ; r--)
            {
                for (int pos = off_rp [r] ; pos < off_rp [r + 1] ; pos++)
                {
                    int slot = (int) cur_lu_slot++ ;
                    off_csr [pos].lu_slot               = slot ;
                    off_col_lu_slot [off_csr_back [pos]] = slot ;
                }
            }
            b = b_lo - 1 ;
        }
        else
        {
            for (int r = k1 ; r < k2 ; r++)
            {
                for (int pos = off_rp [r] ; pos < off_rp [r + 1] ; pos++)
                {
                    int slot = (int) cur_lu_slot++ ;
                    off_csr [pos].lu_slot               = slot ;
                    off_col_lu_slot [off_csr_back [pos]] = slot ;
                }
            }
            for (int r = k2 - 1 ; r >= k1 ; r--)
            {
                for (int pos = u_rp [r] ; pos < u_rp [r + 1] ; pos++)
                {
                    int slot = (int) cur_lu_slot++ ;
                    u_csr [pos].lu_slot             = slot ;
                    u_col_lu_slot [u_csr_back [pos]] = slot ;
                }
            }
            b-- ;
        }
    }

    for (int i = 0 ; i < off_act_total ; i++)
    {
        off_sync [i].orig_pos = off_col_opos [i] ;
        off_sync [i].lu_slot  = off_col_lu_slot [i] ;
    }
    int n_off_sync = off_act_total ;
    for (int s = 0 ; s < u_sync_cur ; s++)
    {
        int uidx = u_sync_act_idx [s] ;
        blk_u_sync [s].lu_slot = (uidx >= 0) ? u_col_lu_slot [uidx] : -1 ;
    }

    free (off_col_rows) ; free (off_col_opos) ;
    free (off_csr_back) ; free (u_csr_back) ; free (u_sync_act_idx) ;
    free (csr_cur) ;

    /* ---------------------------------------------------------------------- */
    /* 3. Partition Global Columns 0..n-1 into <= 128 Topological DAG Units   */
    /* ---------------------------------------------------------------------- */
    int target_cols = (n + 95) / 96 ;
    if (target_cols < 24) target_cols = 24 ;

    int unit_col_start [KLU_JIT_MAX_UNITS + 1] ;
    int unit_block_id  [KLU_JIT_MAX_UNITS] ;
    int *col_to_unit    = (int *) malloc ((size_t) n * sizeof (int)) ;
    uint8_t *unit_of_az = (uint8_t *) malloc ((size_t) nz_a) ;
    int *block_of_col   = (int *) malloc ((size_t) n * sizeof (int)) ;
    if (!col_to_unit || !unit_of_az || !block_of_col)
    {
        free (col_to_unit) ; free (unit_of_az) ; free (block_of_col) ;
        free (off_rp) ; free (l_rp) ; free (u_rp) ;
        free (off_csr) ; free (l_csr) ; free (u_csr) ;
        free (off_col_az) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ;
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }
    memset (unit_of_az, 0xFF, (size_t) nz_a) ;

    for (int b = 0 ; b < nblocks ; b++)
        for (int k = R [b] ; k < R [b + 1] ; k++)
            block_of_col [k] = b ;

    int n_units = 0, b_cursor = 0 ;
    while (b_cursor < nblocks && n_units < KLU_JIT_MAX_UNITS)
    {
        int rem_units = KLU_JIT_MAX_UNITS - n_units ;
        int rem_cols  = n - R [b_cursor] ;
        int dyn_chunk = (rem_cols + rem_units - 1) / rem_units ;
        if (dyn_chunk < target_cols) dyn_chunk = target_cols ;

        int k1 = R [b_cursor], k2 = R [b_cursor + 1], nk = k2 - k1 ;
        if (rem_units == 1)
        {
            unit_col_start [n_units] = k1 ;
            unit_block_id  [n_units] = -1 ;
            n_units++ ;
            break ;
        }
        if (nk > dyn_chunk * 2)
        {
            int n_slices = (nk + dyn_chunk - 1) / dyn_chunk ;
            if (n_slices > rem_units) n_slices = rem_units ;
            for (int s = 0 ; s < n_slices ; s++)
            {
                unit_col_start [n_units] = k1 + (int) (((long long) nk * s) / n_slices) ;
                unit_block_id  [n_units] = b_cursor ;
                n_units++ ;
            }
            b_cursor++ ;
        }
        else
        {
            unit_col_start [n_units] = k1 ;
            unit_block_id  [n_units] = -1 ;
            int acc = nk ;
            b_cursor++ ;
            while (b_cursor < nblocks)
            {
                int next_nk = R [b_cursor + 1] - R [b_cursor] ;
                if (acc + next_nk > dyn_chunk) break ;
                acc += next_nk ;
                b_cursor++ ;
            }
            n_units++ ;
        }
    }
    unit_col_start [n_units] = n ;

    for (int u = 0 ; u < n_units ; u++)
        for (int k = unit_col_start [u] ; k < unit_col_start [u + 1] ; k++)
            col_to_unit [k] = u ;

    for (int k = 0 ; k < n ; k++)
    {
        uint8_t u = (uint8_t) col_to_unit [k] ;
        int obase = cols [k].off_col_off ;
        for (int m = 0 ; m < cols [k].off_len ; m++)
            unit_of_az [off_col_az [obase + m]] = u ;

        for (int p = ref_blk_col [k] ; p < ref_blk_col [k + 1] ; p++)
        {
            int az_idx = ref_blk_p [p] ;
            if (!use_pruning || st->ever_nz [az_idx])
                unit_of_az [az_idx] = u ;
        }
    }

    for (int u = 0 ; u < n_units ; u++)
    {
        st->dep_mask [u].lo = (u < 64)  ? (1ULL << u) : 0ULL ;
        st->dep_mask [u].hi = (u >= 64) ? (1ULL << (u - 64)) : 0ULL ;
    }
    for (int u = 0 ; u < n_units ; u++)
    {
        int bid = unit_block_id [u] ;
        if (bid < 0) continue ;
        int k1 = R [bid] ;
        for (int kg = unit_col_start [u] ; kg < unit_col_start [u + 1] ; kg++)
        {
            int ulen = cols [kg].u_len ;
            const int *u_rows = u_col_rows + cols [kg].u_col_off ;
            for (int up = 0 ; up < ulen ; up++)
            {
                int jg = k1 + u_rows [up] ;
                if (cols [jg].l_len <= 0) continue ;
                int uj = col_to_unit [jg] ;
                if (uj < u)
                {
                    if (u < 64) st->dep_mask [uj].lo |= (1ULL << u) ;
                    else        st->dep_mask [uj].hi |= (1ULL << (u - 64)) ;
                }
            }
        }
    }
    for (int u = n_units - 1 ; u >= 0 ; u--)
    {
        uint64_t mlo = st->dep_mask [u].lo, mhi = st->dep_mask [u].hi ;
        for (int v = u + 1 ; v < n_units ; v++)
        {
            int bit = (v < 64) ? ((int) ((mlo >> v) & 1ULL)) : ((int) ((mhi >> (v - 64)) & 1ULL)) ;
            if (bit)
            {
                mlo |= st->dep_mask [v].lo ;
                mhi |= st->dep_mask [v].hi ;
            }
        }
        st->dep_mask [u].lo = mlo ;
        st->dep_mask [u].hi = mhi ;
    }
    free (col_to_unit) ;

    /* ---------------------------------------------------------------------- */
    /* 4. Emit Compact L2-Resident x86-64 LU Machine Code (`unit_fn[u]`)      */
    /*    %rdi = lu_val, %rsi = az_scaled, %rdx = col_scratch + 16 (L1d!)     */
    /* ---------------------------------------------------------------------- */
    JitBuf jb ;
    jb_init (&jb, (size_t) (est_bytes > 65536 ? est_bytes : 65536)) ;

    size_t unit_code_off [KLU_JIT_MAX_UNITS] ;
    int *col_rows_tmp  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int *col_a_az_idx  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int *dst_slots_tmp = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int *slot_upd_cnt  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int8_t *slot_pin   = (int8_t *) malloc ((size_t) (max_nk + 16)) ;
    int *cls_scratch   = (int *) malloc ((size_t) (3 * n + 16) * sizeof (int)) ;

    if (jb.oom || !col_rows_tmp || !col_a_az_idx || !dst_slots_tmp ||
        !slot_upd_cnt || !slot_pin || !cls_scratch)
    {
        jb_free (&jb) ;
        free (col_rows_tmp) ; free (col_a_az_idx) ; free (dst_slots_tmp) ;
        free (slot_upd_cnt) ; free (slot_pin) ; free (cls_scratch) ;
        free (block_of_col) ; free (unit_of_az) ;
        free (off_rp) ; free (l_rp) ; free (u_rp) ;
        free (off_csr) ; free (l_csr) ; free (u_csr) ;
        free (off_col_az) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ;
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }

    long long fma_reg_1w = 0, fma_mem_1w = 0, fma_mem_2w = 0, fma_mem_4w = 0 ;
    long long slv_vec_terms = 0 ;

    for (int u = 0 ; u < n_units && !jb.oom ; u++)
    {
        jb_align64 (&jb) ;
        unit_code_off [u] = jb.len ;
        int unit_used_ymm = 0 ;
        JitAnchor az_anc = { GP_RSI, GP_RAX, 0, 0 } ;
        JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;

        /* Prologue: %ymm15 = 0.0, %xmm14 = 0.0 (sticky pivot check), %xmm13 = 1.0 */
        emit_vxorpd_rr (&jb, 1, 15, 15, 15) ;
        emit_vxorpd_rr (&jb, 0, 14, 14, 14) ;
        emit_vmovsd_ld (&jb, 13, GP_RDI, -64) ;

        for (int kg = unit_col_start [u] ; kg < unit_col_start [u + 1] && !jb.oom ; kg++)
        {
            int olen  = cols [kg].off_len ;
            int obase = cols [kg].off_col_off ;

            /* Count active Az loads in column kg so we only emit LEA %rax when >= 3 loads */
            int col_az_cnt = olen ;
            for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
            {
                int az_idx = ref_blk_p [p] ;
                if (!use_pruning || st->ever_nz [az_idx]) col_az_cnt++ ;
            }
            int allow_az_shift = (col_az_cnt >= 3) ? 1 : 0 ;

            /* Step A: Copy pre-scaled active Off(:, kg) entries to their Row-Major CSR slots */
            for (int m = 0 ; m < olen ; m++)
            {
                int az_idx  = off_col_az      [obase + m] ;
                int lu_slot = off_col_lu_slot [obase + m] ;
                int sb, db ; int32_t sd, dd ;
                anchor_resolve (&jb, &az_anc, az_idx * 8,  allow_az_shift, &sb, &sd) ;
                emit_vmovsd_ld (&jb, 0, sb, sd) ;
                anchor_resolve (&jb, &lu_anc, lu_slot * 8, 0,              &db, &dd) ;
                emit_vmovsd_st (&jb, db, dd, 0) ;
            }

            int b  = block_of_col [kg] ;
            int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
            int kl = kg - k1 ;

            if (nk == 1)
            {
                int found_a = 0 ;
                for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                {
                    int az_idx = ref_blk_p [p] ;
                    if (!use_pruning || st->ever_nz [az_idx])
                    {
                        int sb ; int32_t sd ;
                        anchor_resolve (&jb, &az_anc, az_idx * 8, allow_az_shift, &sb, &sd) ;
                        emit_vmovsd_ld (&jb, 2, sb, sd) ;
                        found_a = 1 ;
                    }
                }
                if (!found_a) emit_vxorpd_rr (&jb, 0, 2, 2, 2) ;
                emit_vdivsd_rr (&jb, 0, 13, 2) ;
                emit_vsubsd_rr (&jb, 1, 0, 0) ;
                emit_vorpd_rr  (&jb, 0, 14, 14, 1) ;
                emit_vmovsd_st (&jb, GP_RDI, kg * 8, 0) ;
                continue ;
            }

            int ulen = cols [kg].u_len ;
            int llen = cols [kg].l_len ;
            int total_slots = ulen + 1 + llen ;
            const int *u_rows  = u_col_rows    + cols [kg].u_col_off ;
            const int *u_slots = u_col_lu_slot + cols [kg].u_col_off ;
            const int *l_rows  = row_pool      + cols [kg].l_list_off ;

            for (int s = 0 ; s < ulen ; s++) col_rows_tmp [s] = u_rows [s] ;
            col_rows_tmp [ulen] = kl ;
            for (int s = 0 ; s < llen ; s++) col_rows_tmp [ulen + 1 + s] = l_rows [s] ;

            for (int s = 0 ; s < total_slots ; s++) col_a_az_idx [s] = -1 ;
            for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
            {
                int az_idx = ref_blk_p [p] ;
                if (!use_pruning || st->ever_nz [az_idx])
                {
                    int sl = bsearch_int (col_rows_tmp, total_slots, ref_blk_row [p]) ;
                    if (sl >= 0) col_a_az_idx [sl] = az_idx ;
                }
            }

            if (total_slots <= 11)
            {
                /* ========================================================== */
                /* CASE 2A: 100% Register-Resident Column (%xmm2 .. %xmm12)   */
                /* ========================================================== */
                for (int s = 0 ; s < total_slots ; s++)
                {
                    int reg = 2 + s ;
                    int az_idx = col_a_az_idx [s] ;
                    if (az_idx >= 0)
                    {
                        int sb ; int32_t sd ;
                        anchor_resolve (&jb, &az_anc, az_idx * 8, allow_az_shift, &sb, &sd) ;
                        emit_vmovsd_ld (&jb, reg, sb, sd) ;
                    }
                    else
                    {
                        emit_vxorpd_rr (&jb, 0, reg, reg, reg) ;
                    }
                }

                for (int up = 0 ; up < ulen ; up++)
                {
                    int reg_u = 2 + up ;
                    int jg    = k1 + u_rows [up] ;
                    int ub ; int32_t ud ;
                    anchor_resolve (&jb, &lu_anc, u_slots [up] * 8, 0, &ub, &ud) ;
                    emit_vmovsd_st (&jb, ub, ud, reg_u) ;

                    int jl_len  = cols [jg].l_len ;
                    int jl_slot = cols [jg].l_slot ;
                    const int *jl_rows = row_pool + cols [jg].l_list_off ;
                    int n_hits = 0 ;
                    int slo = up + 1 ;
                    for (int lp = 0 ; lp < jl_len ; lp++)
                    {
                        int pos = bsearch_int (col_rows_tmp + slo, total_slots - slo, jl_rows [lp]) ;
                        dst_slots_tmp [lp] = (pos >= 0) ? (slo + pos) : -1 ;
                        if (pos >= 0) { slo += pos + 1 ; n_hits++ ; }
                    }
                    int allow_l_shift = (n_hits >= 3) ? 1 : 0 ;
                    for (int lp = 0 ; lp < jl_len ; lp++)
                    {
                        int dst_s = dst_slots_tmp [lp] ;
                        if (dst_s >= 0)
                        {
                            int lb ; int32_t ld ;
                            anchor_resolve (&jb, &lu_anc, (jl_slot + lp) * 8, allow_l_shift, &lb, &ld) ;
                            emit_vfnmadd231sd_mem (&jb, 2 + dst_s, reg_u, lb, ld) ;
                            fma_reg_1w++ ;
                        }
                    }
                }

                int reg_diag = 2 + ulen ;
                emit_vdivsd_rr (&jb, 0, 13, reg_diag) ;
                emit_vsubsd_rr (&jb, 1, 0, 0) ;
                emit_vorpd_rr  (&jb, 0, 14, 14, 1) ;
                emit_vmovsd_st (&jb, GP_RDI, kg * 8, 0) ;

                int l_base_slot = cols [kg].l_slot ;
                int allow_l_out = (llen >= 3) ? 1 : 0 ;
                for (int lp = 0 ; lp < llen ; lp++)
                {
                    emit_vmulsd_rr (&jb, 1, 0, 2 + ulen + 1 + lp) ;
                    int lb ; int32_t ld ;
                    anchor_resolve (&jb, &lu_anc, (l_base_slot + lp) * 8, allow_l_out, &lb, &ld) ;
                    emit_vmovsd_st (&jb, lb, ld, 1) ;
                }
            }
            else
            {
                /* ========================================================== */
                /* CASE 2B/2C (>= 12 slots): Top-10 Hottest Slots Pinned in   */
                /* %xmm3..12 + Unpinned Slots Vectorized 2/4w in L1d Scratch! */
                /* ========================================================== */
                memset (slot_upd_cnt, 0, (size_t) total_slots * sizeof (int)) ;
                memset (slot_pin, -1, (size_t) total_slots) ;

                for (int up = 0 ; up < ulen ; up++)
                {
                    int jg = k1 + u_rows [up] ;
                    int jl_len = cols [jg].l_len ;
                    const int *jl_rows = row_pool + cols [jg].l_list_off ;
                    int slo = up + 1 ;
                    for (int lp = 0 ; lp < jl_len ; lp++)
                    {
                        int pos = bsearch_int (col_rows_tmp + slo, total_slots - slo, jl_rows [lp]) ;
                        if (pos >= 0)
                        {
                            slot_upd_cnt [slo + pos]++ ;
                            slo += pos + 1 ;
                        }
                    }
                }

                /* Always pin diagonal U_kk to %xmm3; pin up to 9 hottest rows to %xmm4..12 */
                slot_pin [ulen] = 3 ;
                int min_pin_thresh = (total_slots <= 24) ? 0 : ((total_slots <= 48) ? 1 : 5) ;
                for (int pr = 4 ; pr <= 12 ; pr++)
                {
                    int best_s = -1, best_c = min_pin_thresh ;
                    for (int s = 0 ; s < total_slots ; s++)
                    {
                        if (slot_pin [s] < 0 && slot_upd_cnt [s] > best_c)
                        {
                            best_c = slot_upd_cnt [s] ;
                            best_s = s ;
                        }
                    }
                    if (best_s < 0) break ;
                    slot_pin [best_s] = (int8_t) pr ;
                }

                /* Initialize pinned registers & unpinned L1d col_scratch slots (%rdx = scratch + 16) */
                for (int s = 0 ; s < total_slots ; s++)
                {
                    int pr = slot_pin [s] ;
                    if (pr >= 0)
                    {
                        int az_idx = col_a_az_idx [s] ;
                        if (az_idx >= 0)
                        {
                            int sb ; int32_t sd ;
                            anchor_resolve (&jb, &az_anc, az_idx * 8, allow_az_shift, &sb, &sd) ;
                            emit_vmovsd_ld (&jb, pr, sb, sd) ;
                        }
                        else
                        {
                            emit_vxorpd_rr (&jb, 0, pr, pr, pr) ;
                        }
                    }
                }
                for (int s = 0 ; s < total_slots ; )
                {
                    if (s + 3 < total_slots &&
                        slot_pin [s] < 0 && slot_pin [s + 1] < 0 &&
                        slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0 &&
                        col_a_az_idx [s] < 0 && col_a_az_idx [s + 1] < 0 &&
                        col_a_az_idx [s + 2] < 0 && col_a_az_idx [s + 3] < 0)
                    {
                        emit_vmovupd_st (&jb, 1, GP_RDX, (s - 16) * 8, 15) ;
                        unit_used_ymm = 1 ;
                        s += 4 ;
                    }
                    else
                    {
                        if (slot_pin [s] < 0)
                        {
                            int az_idx = col_a_az_idx [s] ;
                            if (az_idx >= 0)
                            {
                                int sb ; int32_t sd ;
                                anchor_resolve (&jb, &az_anc, az_idx * 8, allow_az_shift, &sb, &sd) ;
                                emit_vmovsd_ld (&jb, 0, sb, sd) ;
                                emit_vmovsd_st (&jb, GP_RDX, (s - 16) * 8, 0) ;
                            }
                            else
                            {
                                emit_vmovsd_st (&jb, GP_RDX, (s - 16) * 8, 15) ;
                            }
                        }
                        s++ ;
                    }
                }

                /* Left-looking elimination */
                for (int up = 0 ; up < ulen ; up++)
                {
                    int pr_u = slot_pin [up] ;
                    int ub ; int32_t ud ;
                    anchor_resolve (&jb, &lu_anc, u_slots [up] * 8, 0, &ub, &ud) ;

                    int jg = k1 + u_rows [up] ;
                    int jl_len = cols [jg].l_len ;
                    if (jl_len <= 0)
                    {
                        if (pr_u >= 0)
                        {
                            emit_vmovsd_st (&jb, ub, ud, pr_u) ;
                        }
                        else
                        {
                            emit_vmovsd_ld (&jb, 0, GP_RDX, (up - 16) * 8) ;
                            emit_vmovsd_st (&jb, ub, ud, 0) ;
                        }
                        continue ;
                    }

                    int jl_slot = cols [jg].l_slot ;
                    const int *jl_rows = row_pool + cols [jg].l_list_off ;
                    int slo = up + 1, has_4w = 0, has_2w = 0, n_l_insns = 0 ;
                    for (int lp = 0 ; lp < jl_len ; lp++)
                    {
                        int pos = bsearch_int (col_rows_tmp + slo, total_slots - slo, jl_rows [lp]) ;
                        dst_slots_tmp [lp] = (pos >= 0) ? (slo + pos) : -1 ;
                        if (pos >= 0) slo += pos + 1 ;
                    }
                    for (int lp = 0 ; lp < jl_len ; )
                    {
                        int d0 = dst_slots_tmp [lp] ;
                        if (d0 < 0) { lp++ ; continue ; }
                        if (slot_pin [d0] >= 0) { n_l_insns++ ; lp++ ; }
                        else if (lp + 3 < jl_len && dst_slots_tmp [lp + 3] == d0 + 3 &&
                                 slot_pin [d0 + 1] < 0 && slot_pin [d0 + 2] < 0 && slot_pin [d0 + 3] < 0)
                        { has_4w = 1 ; n_l_insns++ ; lp += 4 ; }
                        else if (lp + 1 < jl_len && dst_slots_tmp [lp + 1] == d0 + 1 &&
                                 slot_pin [d0 + 1] < 0)
                        { has_2w = 1 ; n_l_insns++ ; lp += 2 ; }
                        else
                        { n_l_insns++ ; lp++ ; }
                    }

                    if (pr_u >= 0)
                    {
                        emit_vmovsd_st (&jb, ub, ud, pr_u) ;
                        if (has_4w)      { emit_vbroadcastsd_rr (&jb, 0, pr_u) ; unit_used_ymm = 1 ; }
                        else if (has_2w) { emit_vmovddup_rr (&jb, 0, pr_u) ; }
                    }
                    else
                    {
                        if (has_4w)      { emit_vbroadcastsd_ld (&jb, 0, GP_RDX, (up - 16) * 8) ; unit_used_ymm = 1 ; }
                        else if (has_2w) { emit_vmovddup_ld     (&jb, 0, GP_RDX, (up - 16) * 8) ; }
                        else             { emit_vmovsd_ld       (&jb, 0, GP_RDX, (up - 16) * 8) ; }
                        emit_vmovsd_st (&jb, ub, ud, 0) ;
                    }
                    int u_scalar_reg = (pr_u >= 0 && !has_4w && !has_2w) ? pr_u : 0 ;
                    int allow_l_shift = (n_l_insns >= 3) ? 1 : 0 ;

                    for (int lp = 0 ; lp < jl_len ; )
                    {
                        int d0 = dst_slots_tmp [lp] ;
                        if (d0 < 0) { lp++ ; continue ; }
                        int lbreg ; int32_t ldisp ;
                        anchor_resolve (&jb, &lu_anc, (jl_slot + lp) * 8, allow_l_shift, &lbreg, &ldisp) ;

                        int pr_dst = slot_pin [d0] ;
                        if (pr_dst >= 0)
                        {
                            emit_vfnmadd231sd_mem (&jb, pr_dst, u_scalar_reg, lbreg, ldisp) ;
                            fma_reg_1w++ ;
                            lp++ ;
                            continue ;
                        }

                        int32_t ddisp = (d0 - 16) * 8 ;
                        if (lp + 3 < jl_len && dst_slots_tmp [lp + 3] == d0 + 3 &&
                            slot_pin [d0 + 1] < 0 && slot_pin [d0 + 2] < 0 && slot_pin [d0 + 3] < 0)
                        {
                            emit_vmovupd_ld       (&jb, 1, 1, lbreg, ldisp) ;
                            emit_vfnmadd213pd_mem (&jb, 1, 1, 0, GP_RDX, ddisp) ;
                            emit_vmovupd_st       (&jb, 1, GP_RDX, ddisp, 1) ;
                            fma_mem_4w++ ;
                            lp += 4 ;
                        }
                        else if (lp + 1 < jl_len && dst_slots_tmp [lp + 1] == d0 + 1 &&
                                 slot_pin [d0 + 1] < 0)
                        {
                            emit_vmovupd_ld       (&jb, 0, 1, lbreg, ldisp) ;
                            emit_vfnmadd213pd_mem (&jb, 0, 1, 0, GP_RDX, ddisp) ;
                            emit_vmovupd_st       (&jb, 0, GP_RDX, ddisp, 1) ;
                            fma_mem_2w++ ;
                            lp += 2 ;
                        }
                        else
                        {
                            emit_vmovsd_ld        (&jb, 1, lbreg, ldisp) ;
                            emit_vfnmadd213sd_mem (&jb, 1, u_scalar_reg, GP_RDX, ddisp) ;
                            emit_vmovsd_st        (&jb, GP_RDX, ddisp, 1) ;
                            fma_mem_1w++ ;
                            lp++ ;
                        }
                    }
                }

                /* Diagonal U_kk is pinned in %xmm3 */
                emit_vdivsd_rr (&jb, 0, 13, 3) ;
                emit_vsubsd_rr (&jb, 1, 0, 0) ;
                emit_vorpd_rr  (&jb, 0, 14, 14, 1) ;
                emit_vmovsd_st (&jb, GP_RDI, kg * 8, 0) ;

                /* Scale L(:, kl) from pinned registers / L1d col_scratch -> lu_val CSC */
                int l_base_slot = cols [kg].l_slot ;
                int need_bcast4 = 0, need_bcast2 = 0, n_l_stores = 0 ;
                for (int lp = 0 ; lp < llen ; )
                {
                    int s = ulen + 1 + lp ;
                    n_l_stores++ ;
                    if (slot_pin [s] >= 0) { lp++ ; continue ; }
                    if (lp + 3 < llen && slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0)
                    { need_bcast4 = 1 ; lp += 4 ; }
                    else if (lp + 1 < llen && slot_pin [s + 1] < 0)
                    { need_bcast2 = 1 ; lp += 2 ; }
                    else
                    { lp++ ; }
                }
                if (need_bcast4)      { emit_vbroadcastsd_rr (&jb, 0, 0) ; unit_used_ymm = 1 ; }
                else if (need_bcast2) { emit_vmovddup_rr (&jb, 0, 0) ; }

                int allow_l_out = (n_l_stores >= 3) ? 1 : 0 ;
                for (int lp = 0 ; lp < llen ; )
                {
                    int s = ulen + 1 + lp ;
                    int lbreg ; int32_t ldisp ;
                    anchor_resolve (&jb, &lu_anc, (l_base_slot + lp) * 8, allow_l_out, &lbreg, &ldisp) ;
                    int pr = slot_pin [s] ;
                    if (pr >= 0)
                    {
                        emit_vmulsd_rr (&jb, 1, 0, pr) ;
                        emit_vmovsd_st (&jb, lbreg, ldisp, 1) ;
                        lp++ ;
                    }
                    else if (lp + 3 < llen && slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0)
                    {
                        emit_vmulpd_mem (&jb, 1, 1, 0, GP_RDX, (s - 16) * 8) ;
                        emit_vmovupd_st (&jb, 1, lbreg, ldisp, 1) ;
                        lp += 4 ;
                    }
                    else if (lp + 1 < llen && slot_pin [s + 1] < 0)
                    {
                        emit_vmulpd_mem (&jb, 0, 1, 0, GP_RDX, (s - 16) * 8) ;
                        emit_vmovupd_st (&jb, 0, lbreg, ldisp, 1) ;
                        lp += 2 ;
                    }
                    else
                    {
                        emit_vmulsd_mem (&jb, 1, 0, GP_RDX, (s - 16) * 8) ;
                        emit_vmovsd_st  (&jb, lbreg, ldisp, 1) ;
                        lp++ ;
                    }
                }
            }
        }

        emit_vmovq_rax_xmm (&jb, 14) ;
        if (unit_used_ymm) emit_vzeroupper (&jb) ;
        emit_ret (&jb) ;
    }

    /* Emit factor_all_fn(lu_val [rdi], az_scaled [rsi], col_scratch_p16 [rdx]) */
    jb_align64 (&jb) ;
    size_t factor_all_off = jb.len ;
    jb_put (&jb, 0x53) ;                         /* push %rbx */
    jb_put (&jb, 0x31) ; jb_put (&jb, 0xDB) ;    /* xor %ebx, %ebx */
    for (int u = 0 ; u < n_units && !jb.oom ; u++)
    {
        emit_call_rel32_to (&jb, unit_code_off [u]) ;
        jb_put (&jb, 0x48) ; jb_put (&jb, 0x09) ; jb_put (&jb, 0xC3) ; /* or %rax, %rbx */
    }
    jb_put (&jb, 0x48) ; jb_put (&jb, 0x89) ; jb_put (&jb, 0xD8) ;     /* mov %rbx, %rax */
    jb_put (&jb, 0x5B) ;                         /* pop %rbx */
    emit_ret (&jb) ;

    size_t lu_code_bytes = jb.len ;

    /* ---------------------------------------------------------------------- */
    /* 5. Emit Vectorized Row-Major Dot-Product `jit_sptrsv`                  */
    /*    Sequential unit-stride CSR reads over Off & U (~1 LEA / 32 nnz!)    */
    /* ---------------------------------------------------------------------- */
    jb_align64 (&jb) ;
    size_t sptrsv_off = jb.len ;
    int slv_used_ymm = 0 ;

    if (!jb.oom)
    {
        JitAnchor ax_anc = { GP_RSI, GP_RAX, 0, 0 } ;
        JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;
        JitAnchor ud_anc = { GP_RDI, GP_RDX, 0, 0 } ; /* %rdx anchors inv_Udiag[0..n-1] separately! */
        int loaded_absmask = 0 ;

        for (int b = nblocks - 1 ; b >= 0 && !jb.oom ; )
        {
            int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;

            if (nk == 1)
            {
                /* Coalesce consecutive singleton blocks [R[b_lo] .. R[b+1]-1] */
                int b_lo = b ;
                while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                    b_lo-- ;
                int r_hi = k2 - 1, r_lo = R [b_lo] ;

                for (int r = r_hi ; r >= r_lo && !jb.oom ; )
                {
                    if (r - 3 >= r_lo && off_rp [r + 1] == off_rp [r - 3])
                    {
                        int xb, db ; int32_t xd, dd ;
                        anchor_resolve (&jb, &ax_anc, (r - 3) * 8, -1, &xb, &xd) ;
                        anchor_resolve (&jb, &ud_anc, (r - 3) * 8, -1, &db, &dd) ;
                        emit_vmovupd_ld (&jb, 1, 0, xb, xd) ;
                        emit_vmulpd_mem (&jb, 1, 0, 0, db, dd) ;
                        emit_vmovupd_st (&jb, 1, xb, xd, 0) ;
                        slv_used_ymm = 1 ;
                        r -= 4 ;
                        continue ;
                    }

                    int o0 = off_rp [r], o1 = off_rp [r + 1] ;
                    emit_row_dot_into_xmm0 (&jb, &ax_anc, &lu_anc, r, -1,
                                            off_csr + o0, o1 - o0, csr_base_slot) ;
                    int db, xb ; int32_t dd, xd ;
                    anchor_resolve (&jb, &ud_anc, r * 8, -1, &db, &dd) ;
                    emit_vmulsd_mem (&jb, 0, 0, db, dd) ;
                    anchor_resolve (&jb, &ax_anc, r * 8, -1, &xb, &xd) ;
                    emit_vmovsd_st (&jb, xb, xd, 0) ;
                    r-- ;
                }
                b = b_lo - 1 ;
                continue ;
            }

            /* Non-singleton diagonal block b: [k1 .. k2-1] */
            /* Step 5A: Forward (Off_row [CSR] + L_row [CSC]) Solve for r = k1 .. k2-1 */
            CsrTerm *row_buf = (CsrTerm *) cls_scratch ;
            int blk_off_nnz = off_rp [k2] - off_rp [k1] ;
            for (int r = k1 ; r < k2 && !jb.oom ; )
            {
                if (blk_off_nnz == 0 && r + 8 <= k2)
                {
                    int min_l_col = r + 8, sum_l_deg = 0 ;
                    for (int w = 0 ; w < 8 ; w++)
                    {
                        int p0 = l_rp [r + w], p1 = l_rp [r + w + 1] ;
                        sum_l_deg += (p1 - p0) ;
                        if (p1 > p0 && l_csr [p0].col < min_l_col)
                            min_l_col = l_csr [p0].col ;
                    }
                    if (sum_l_deg == 0)
                    {
                        r += 8 ;
                        continue ;
                    }
                    if (min_l_col >= r && sum_l_deg >= 8)
                    {
                        if (!loaded_absmask)
                        {
                            emit_vmovupd_ld (&jb, 1, 13, GP_RDI, -32) ;
                            loaded_absmask = 1 ;
                            slv_used_ymm   = 1 ;
                        }
                        int xb ; int32_t xd ;
                        anchor_resolve (&jb, &ax_anc, r * 8, 1, &xb, &xd) ;
                        emit_vmovupd_ld (&jb, 1, 0, xb, xd) ;
                        int xb2 ; int32_t xd2 ;
                        anchor_resolve (&jb, &ax_anc, (r + 4) * 8, 0, &xb2, &xd2) ;
                        emit_vorpd_mem  (&jb, 1, 0, 0, xb2, xd2) ;
                        emit_vptest256_rr (&jb, 13, 0) ;
                        size_t p_skip = emit_jz_rel32 (&jb) ;
                        for (int w = 0 ; w < 8 ; w++)
                        {
                            int rw = r + w ;
                            int l0 = l_rp [rw], l1 = l_rp [rw + 1] ;
                            if (l1 > l0)
                            {
                                emit_row_dot_into_xmm0 (&jb, &ax_anc, &lu_anc, rw, 1,
                                                        l_csr + l0, l1 - l0, csr_base_slot) ;
                                int xbw ; int32_t xdw ;
                                anchor_resolve (&jb, &ax_anc, rw * 8, 1, &xbw, &xdw) ;
                                emit_vmovsd_st (&jb, xbw, xdw, 0) ;
                            }
                        }
                        patch_rel32 (&jb, p_skip) ;
                        ax_anc.valid = 0 ;
                        r += 8 ;
                        continue ;
                    }
                }

                int o0 = off_rp [r], o1 = off_rp [r + 1] ;
                int l0 = l_rp [r],   l1 = l_rp [r + 1] ;
                int deg = (o1 - o0) + (l1 - l0) ;
                if (deg > 0)
                {
                    if (o1 > o0 && l1 > l0)
                    {
                        int n_o = o1 - o0, n_l = l1 - l0 ;
                        memcpy (row_buf,       off_csr + o0, (size_t) n_o * sizeof (CsrTerm)) ;
                        memcpy (row_buf + n_o, l_csr   + l0, (size_t) n_l * sizeof (CsrTerm)) ;
                        emit_row_dot_into_xmm0 (&jb, &ax_anc, &lu_anc, r, 1,
                                                row_buf, deg, csr_base_slot) ;
                    }
                    else if (o1 > o0)
                    {
                        emit_row_dot_into_xmm0 (&jb, &ax_anc, &lu_anc, r, 1,
                                                off_csr + o0, o1 - o0, csr_base_slot) ;
                    }
                    else
                    {
                        emit_row_dot_into_xmm0 (&jb, &ax_anc, &lu_anc, r, 1,
                                                l_csr + l0, l1 - l0, csr_base_slot) ;
                    }
                    int xb ; int32_t xd ;
                    anchor_resolve (&jb, &ax_anc, r * 8, 1, &xb, &xd) ;
                    emit_vmovsd_st (&jb, xb, xd, 0) ;
                }
                r++ ;
            }

            /* Step 5B: Backward U_row [CSR] Solve for r = k2-1 .. k1 */
            for (int r = k2 - 1 ; r >= k1 && !jb.oom ; )
            {
                if (r - 3 >= k1 && u_rp [r + 1] == u_rp [r - 3])
                {
                    int xb, db ; int32_t xd, dd ;
                    anchor_resolve (&jb, &ax_anc, (r - 3) * 8, -1, &xb, &xd) ;
                    anchor_resolve (&jb, &ud_anc, (r - 3) * 8, -1, &db, &dd) ;
                    emit_vmovupd_ld (&jb, 1, 0, xb, xd) ;
                    emit_vmulpd_mem (&jb, 1, 0, 0, db, dd) ;
                    emit_vmovupd_st (&jb, 1, xb, xd, 0) ;
                    slv_used_ymm = 1 ;
                    r -= 4 ;
                    continue ;
                }

                int u0 = u_rp [r], u1 = u_rp [r + 1] ;
                emit_row_dot_into_xmm0 (&jb, &ax_anc, &lu_anc, r, -1,
                                        u_csr + u0, u1 - u0, csr_base_slot) ;
                int db, xb ; int32_t dd, xd ;
                anchor_resolve (&jb, &ud_anc, r * 8, -1, &db, &dd) ;
                emit_vmulsd_mem (&jb, 0, 0, db, dd) ;
                anchor_resolve (&jb, &ax_anc, r * 8, -1, &xb, &xd) ;
                emit_vmovsd_st (&jb, xb, xd, 0) ;
                r-- ;
            }
            b-- ;
        }

        if (slv_used_ymm) emit_vzeroupper (&jb) ;
        emit_ret (&jb) ;
    }

    size_t total_code = jb.len ;

    free (off_rp) ; free (l_rp) ; free (u_rp) ;
    free (off_csr) ; free (l_csr) ; free (u_csr) ;
    free (off_col_az) ; free (off_col_lu_slot) ;
    free (u_col_rows) ; free (u_col_lu_slot) ;
    free (col_rows_tmp) ; free (col_a_az_idx) ; free (dst_slots_tmp) ;
    free (slot_upd_cnt) ; free (slot_pin) ; free (cls_scratch) ;
    free (block_of_col) ; free (cols) ; free (row_pool) ;

    if (jb.oom || total_code == 0 || total_code > KLU_JIT_MAX_CODE_BYTES)
    {
        jb_free (&jb) ;
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        st->uncompilable = 1 ;
        return 0 ;
    }

    /* ---------------------------------------------------------------------- */
    /* 6. Allocate Executable mmap(PROT_READ|PROT_EXEC) & Aligned Buffers     */
    /* ---------------------------------------------------------------------- */
    size_t page_sz = 4096 ;
    size_t mmap_sz = (total_code + page_sz - 1) & ~(page_sz - 1) ;
    void *exec_mem = mmap (NULL, mmap_sz, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) ;
    if (exec_mem == MAP_FAILED)
    {
        jb_free (&jb) ;
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }
    memcpy (exec_mem, jb.data, total_code) ;
    jb_free (&jb) ;

    if (mprotect (exec_mem, mmap_sz, PROT_READ | PROT_EXEC) != 0)
    {
        munmap (exec_mem, mmap_sz) ;
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }

    size_t lu_alloc_doubles = KLU_JIT_HEADER_DOUBLES + cur_lu_slot + 8 ;
    void *lu_raw = NULL ;
    if (posix_memalign (&lu_raw, 64, lu_alloc_doubles * sizeof (double)) != 0 || !lu_raw)
    {
        munmap (exec_mem, mmap_sz) ;
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }
    memset (lu_raw, 0, lu_alloc_doubles * sizeof (double)) ;
    double *lu_alloc = (double *) lu_raw ;
    double *lu_val   = lu_alloc + KLU_JIT_HEADER_DOUBLES ;

    lu_alloc [0] = 1.0 ;
    uint64_t abs_mask_u64 = 0x7FFFFFFFFFFFFFFFULL ;
    for (int lane = 4 ; lane < 8 ; lane++)
        memcpy (&lu_alloc [lane], &abs_mask_u64, sizeof (uint64_t)) ;

    size_t scratch_doubles = ((size_t) max_nk + 47u) & ~7u ;
    void *cs_raw = NULL ;
    if (posix_memalign (&cs_raw, 64, scratch_doubles * sizeof (double)) != 0 || !cs_raw)
    {
        free (lu_raw) ; munmap (exec_mem, mmap_sz) ;
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }
    memset (cs_raw, 0, scratch_doubles * sizeof (double)) ;
    double *col_scratch = (double *) cs_raw ;

    if (!st->x_buf)
    {
        size_t n_pad = ((size_t) n + 15u) & ~7u ;
        void *x_raw = NULL ;
        if (posix_memalign (&x_raw, 64, n_pad * sizeof (double)) != 0 || !x_raw)
        {
            free (cs_raw) ; free (lu_raw) ; munmap (exec_mem, mmap_sz) ;
            free (unit_of_az) ; free (z_guard) ;
            free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
            free (blk_u_sync) ; free (blk_l_sync) ;
            return 0 ;
        }
        memset (x_raw, 0, n_pad * sizeof (double)) ;
        st->x_buf = (double *) x_raw ;
    }
    size_t nz_pad = ((size_t) nz_a + 7u) & ~3u ;
    if (!st->az_prev)
        st->az_prev = (double *) calloc (nz_pad, sizeof (double)) ;
    if (!st->az_scale)
    {
        void *s_raw = NULL ;
        if (posix_memalign (&s_raw, 64, nz_pad * sizeof (double)) == 0)
            st->az_scale = (double *) s_raw ;
    }
    if (!st->az_scaled)
    {
        void *as_raw = NULL ;
        if (posix_memalign (&as_raw, 64, nz_pad * sizeof (double)) == 0)
            st->az_scaled = (double *) as_raw ;
    }
    if (!st->az_prev || !st->az_scale || !st->az_scaled)
    {
        free (cs_raw) ; free (lu_raw) ; munmap (exec_mem, mmap_sz) ;
        free (unit_of_az) ; free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }
    if (!st->p_in)
    {
        st->p_in  = (int *) malloc ((size_t) n * sizeof (int)) ;
        st->q_out = (int *) malloc ((size_t) n * sizeof (int)) ;
        if (st->p_in && st->q_out)
        {
            memcpy (st->p_in,  Pnum, (size_t) n * sizeof (int)) ;
            memcpy (st->q_out, Q,    (size_t) n * sizeof (int)) ;
        }
    }

    uint8_t *code_base    = (uint8_t *) exec_mem ;
    st->exec_mem          = exec_mem ;
    st->exec_bytes        = mmap_sz ;
    st->lu_code_bytes     = lu_code_bytes ;
    st->sptrsv_code_bytes = total_code - sptrsv_off ;
    st->n_units           = n_units ;
    for (int u = 0 ; u < n_units ; u++)
        st->unit_fn [u] = (klu_jit_lu_fn_t) (void *) (code_base + unit_code_off [u]) ;
    st->factor_all_fn     = (klu_jit_lu_fn_t)     (void *) (code_base + factor_all_off) ;
    st->sptrsv_fn         = (klu_jit_sptrsv_fn_t) (void *) (code_base + sptrsv_off) ;

    st->z_guard        = z_guard ;
    st->n_z_guard      = n_z_guard ;
    st->lu_alloc       = lu_alloc ;
    st->lu_val         = lu_val ;
    st->lu_len         = cur_lu_slot ;
    st->col_scratch    = col_scratch ;
    st->unit_of_az     = unit_of_az ;
    st->off_sync       = off_sync ;
    st->n_off_sync     = n_off_sync ;
    st->blk_u_sync_off = blk_u_sync_off ;
    st->blk_u_sync     = blk_u_sync ;
    st->blk_l_sync_off = blk_l_sync_off ;
    st->blk_l_sync     = blk_l_sync ;

    st->orig_lu_nnz   = orig_lu_nnz ;
    st->act_lu_nnz    = act_lu_nnz ;
    st->orig_flops    = orig_flops ;
    st->act_flops     = act_flops ;
    st->fma_reg_1w    = fma_reg_1w ;
    st->fma_mem_1w    = fma_mem_1w ;
    st->fma_mem_2w    = fma_mem_2w ;
    st->fma_mem_4w    = fma_mem_4w ;
    st->slv_vec_terms = slv_vec_terms ;

    klu_jit_init_scaled_az (st, Ai, Az, invRs) ;
    uint64_t bad = st->factor_all_fn (st->lu_val, st->az_scaled, st->col_scratch + 16) ;
    if (bad != 0)
    {
        klu_jit_release_compiled (st) ;
        return 0 ;
    }
    st->lu_unsynced = 0 ;

#ifdef USE_OMP
    if (g_jit_stats_en) st->compile_ms += (omp_get_wtime () - t0) * 1000.0 ;
#else
    (void) t0 ;
#endif
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Hook 1: Post-Standard-Refactor Flop-Calibrated Hotness Gate & JIT Compiler */
/* -------------------------------------------------------------------------- */

void klu_jit_post_std_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
)
{
    klu_jit_init_env () ;
    if (g_jit_disabled || !g_jit_cpu_ok) return ;
    if (!Ap || !Ai || !Az || !Symbolic || !Numeric || !Common) return ;
    if (Common->status != KLU_OK) return ;
    if (Common->scale > 0 && (!Numeric->ref_prev_valid || !Numeric->ref_inv_rs || !Numeric->ref_inv_rs_perm))
        return ;
    if (!Numeric->ref_blk_col || Numeric->ref_nz != Ap [Symbolic->n])
        return ;

#ifdef USE_OMP
    if (Symbolic->n >= 2048 &&
        ((long long) Numeric->lnz + (long long) Numeric->unz) >= 100000LL &&
        omp_get_max_threads () > 1)
    {
        return ;
    }
#endif

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st)
    {
        long long raw_lu = (long long) Numeric->lnz + (long long) Numeric->unz + (long long) Numeric->nzoff ;
        if (raw_lu > 2000000LL) return ;

        long long est_flops = 0 ;
        for (int b = 0 ; b < Symbolic->nblocks ; b++)
        {
            int k1 = Symbolic->R [b], nk = Symbolic->R [b + 1] - k1 ;
            if (nk <= 1) continue ;
            Unit *LU = (Unit *) Numeric->LUbx [b] ;
            const int *Uip_b  = Numeric->Uip  + k1 ;
            const int *Ulen_b = Numeric->Ulen + k1 ;
            const int *Llen_b = Numeric->Llen + k1 ;
            for (int kl = 0 ; kl < nk ; kl++)
            {
                int *Ui_o, ulen_o ;
                double *Ux_o ;
                GET_POINTER (LU, Uip_b, Ulen_b, Ui_o, Ux_o, kl, ulen_o) ;
                (void) Ux_o ;
                for (int up = 0 ; up < ulen_o ; up++)
                    est_flops += Llen_b [Ui_o [up]] ;
            }
            if (est_flops > 8000000LL) break ;
        }
        /* Reject huge multi-million-flop matrices upfront so 1T KLUParSched handles them */
        if (est_flops * 7LL + raw_lu * 14LL > (long long) KLU_JIT_MAX_CODE_BYTES)
            return ;

        st = (KluJitState *) calloc (1, sizeof (KluJitState)) ;
        if (!st) return ;
        st->owner     = Numeric ;
        st->n         = Symbolic->n ;
        st->nblocks   = Symbolic->nblocks ;
        st->nz_a      = Numeric->ref_nz ;
        st->scale     = Common->scale ;
        st->est_flops = est_flops ;
        int is_sub = klu_jit_is_submatrix (Numeric) ;
        int min_hot = is_sub ? 300 : 48 ;
        const char *mh_env = getenv ("NGSPICE_KLU_JIT_MIN_HOT") ;
        if (mh_env && mh_env [0] != '\0')
        {
            int v = atoi (mh_env) ;
            if (v >= 1) min_hot = v ;
        }
        st->min_hot_thresh = min_hot ;
        st->ever_nz = (uint8_t *) calloc ((size_t) st->nz_a, 1) ;
        if (!st->ever_nz) { free (st) ; return ; }

        klu_jit_spin_lock () ;
        if (g_jit_len == g_jit_cap)
        {
            int ncap = (g_jit_cap == 0) ? 32 : g_jit_cap * 2 ;
            KluJitState **nt = (KluJitState **) realloc (g_jit_table, (size_t) ncap * sizeof (KluJitState *)) ;
            if (!nt)
            {
                klu_jit_spin_unlock () ;
                free (st->ever_nz) ;
                free (st) ;
                return ;
            }
            g_jit_table = nt ;
            g_jit_cap   = ncap ;
        }
        g_jit_table [g_jit_len++] = st ;
        klu_jit_spin_unlock () ;
    }

    if (st->uncompilable) return ;

    if (st->factor_all_fn != NULL)
    {
        const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
        int need_rejit = 0 ;
        for (int m = 0 ; m < st->n_z_guard ; m++)
        {
            if ((az_u64 [st->z_guard [m]] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
            { need_rejit = 1 ; break ; }
        }
        if (!need_rejit)
        {
            const double *invRs = (st->scale > 0) ? Numeric->ref_inv_rs : NULL ;
            klu_jit_init_scaled_az (st, Ai, Az, invRs) ;
            if (st->factor_all_fn (st->lu_val, st->az_scaled, st->col_scratch + 16) == 0ULL)
                st->lu_unsynced = 0 ;
            else
                klu_jit_release_compiled (st) ;
            return ;
        }
        st->recompile_cnt++ ;
    }
    else
    {
        const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
        for (int p = 0 ; p < st->nz_a ; p++)
        {
            if ((az_u64 [p] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
                st->ever_nz [p] = 1 ;
        }
        st->ref_seen_cnt++ ;
        if (st->ref_seen_cnt < st->min_hot_thresh)
            return ;
    }

    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    for (int p = 0 ; p < st->nz_a ; p++)
    {
        if ((az_u64 [p] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
            st->ever_nz [p] = 1 ;
    }
    (void) klu_jit_compile (st, Ap, Ai, Az, Symbolic, Numeric) ;
}

/* -------------------------------------------------------------------------- */
/* Fused AVX2 Dirty-Unit Scan + Pre-Scaled `az_scaled` Update                 */
/* -------------------------------------------------------------------------- */

__attribute__((target("avx2")))
static void klu_jit_scan_and_scale_avx2
(
    const double * restrict Az,
    double * restrict az_prev,
    const double * restrict az_scale,
    double * restrict az_scaled,
    const uint8_t * restrict umap,
    int nz,
    int has_scale,
    double rel_tol,
    uint64_t *out_lo,
    uint64_t *out_hi
)
{
    uint64_t d_lo = 0ULL, d_hi = 0ULL ;
    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    uint64_t * restrict prev_u64     = (uint64_t *) az_prev ;
    int n_vec = nz >> 2 ;

    if (rel_tol <= 0.0)
    {
        const __m256i *va = (const __m256i *) az_u64 ;
        __m256i *vp       = (__m256i *) prev_u64 ;
        for (int v = 0 ; v < n_vec ; v++)
        {
            __m256i cur = _mm256_loadu_si256 (&va [v]) ;
            __m256i old = _mm256_loadu_si256 (&vp [v]) ;
            __m256i eq  = _mm256_cmpeq_epi64 (cur, old) ;
            int diff_mask = (~_mm256_movemask_pd (_mm256_castsi256_pd (eq))) & 0xF ;
            if (diff_mask)
            {
                int base = v << 2 ;
                _mm256_storeu_si256 (&vp [v], cur) ;
                __m256d cd = _mm256_castsi256_pd (cur) ;
                if (has_scale)
                    cd = _mm256_mul_pd (cd, _mm256_load_pd (az_scale + base)) ;
                _mm256_store_pd (az_scaled + base, cd) ;

                while (diff_mask)
                {
                    int lane = __builtin_ctz (diff_mask) ;
                    diff_mask &= diff_mask - 1 ;
                    uint8_t u = umap [base + lane] ;
                    if (u < 64)       d_lo |= (1ULL << u) ;
                    else if (u < 128) d_hi |= (1ULL << (u - 64)) ;
                }
            }
        }
        for (int p = n_vec << 2 ; p < nz ; p++)
        {
            uint64_t c = az_u64 [p] ;
            if (c != prev_u64 [p])
            {
                prev_u64 [p]  = c ;
                az_scaled [p] = has_scale ? (Az [p] * az_scale [p]) : Az [p] ;
                uint8_t u = umap [p] ;
                if (u < 64)       d_lo |= (1ULL << u) ;
                else if (u < 128) d_hi |= (1ULL << (u - 64)) ;
            }
        }
    }
    else
    {
        const __m256d v_sign = _mm256_castsi256_pd (_mm256_set1_epi64x (0x7FFFFFFFFFFFFFFFULL)) ;
        const __m256d v_rel  = _mm256_set1_pd (rel_tol) ;
        for (int v = 0 ; v < n_vec ; v++)
        {
            int base = v << 2 ;
            __m256d cur = _mm256_loadu_pd (Az + base) ;
            __m256d old = _mm256_loadu_pd (az_prev + base) ;
            __m256d d   = _mm256_and_pd (_mm256_sub_pd (cur, old), v_sign) ;
            __m256d thr = _mm256_mul_pd (_mm256_and_pd (old, v_sign), v_rel) ;
            __m256d gt  = _mm256_cmp_pd (d, thr, _CMP_NLE_UQ) ;
            int diff_mask = _mm256_movemask_pd (gt) & 0xF ;
            if (diff_mask)
            {
                for (int lane = 0 ; lane < 4 ; lane++)
                {
                    if ((diff_mask >> lane) & 1)
                    {
                        int p = base + lane ;
                        az_prev [p]   = Az [p] ;
                        az_scaled [p] = has_scale ? (Az [p] * az_scale [p]) : Az [p] ;
                        uint8_t u = umap [p] ;
                        if (u < 64)       d_lo |= (1ULL << u) ;
                        else if (u < 128) d_hi |= (1ULL << (u - 64)) ;
                    }
                }
            }
        }
        for (int p = n_vec << 2 ; p < nz ; p++)
        {
            double c = Az [p], o = az_prev [p] ;
            if (!(fabs (c - o) <= rel_tol * fabs (o)))
            {
                az_prev [p]   = c ;
                az_scaled [p] = has_scale ? (c * az_scale [p]) : c ;
                uint8_t u = umap [p] ;
                if (u < 64)       d_lo |= (1ULL << u) ;
                else if (u < 128) d_hi |= (1ULL << (u - 64)) ;
            }
        }
    }

    *out_lo = d_lo ;
    *out_hi = d_hi ;
}

/* -------------------------------------------------------------------------- */
/* Hook 2: Fast JIT Refactorization                                           */
/* -------------------------------------------------------------------------- */

int klu_jit_try_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
)
{
    if (__builtin_expect (g_jit_disabled || !g_jit_cpu_ok || g_jit_len == 0, 0))
        return 0 ;
    if (!Ap || !Ai || !Az || !Symbolic || !Numeric || !Common)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || st->uncompilable || !st->factor_all_fn || !st->col_scratch)
        return 0 ;
    if (st->n != Symbolic->n || st->nz_a != Ap [st->n] || st->scale != Common->scale)
        return 0 ;
    if (st->scale > 0 && (!Numeric->ref_prev_valid || !Numeric->ref_inv_rs || !Numeric->ref_inv_rs_perm))
        return 0 ;

#ifdef USE_OMP
    if (st->n >= 2048 &&
        ((long long) Numeric->lnz + (long long) Numeric->unz) >= 100000LL &&
        omp_get_max_threads () > 1)
    {
        klu_jit_sync_numeric (Numeric) ;
        return 0 ;
    }
#endif

    /* 1. O(K) Zero-Guard Check for Dead-Fill Pruned Az Entries */
    const uint64_t * restrict az_u64 = (const uint64_t *) Az ;
    if (st->n_z_guard > 0)
    {
        const uint32_t * restrict zg = st->z_guard ;
        int ng = st->n_z_guard ;
        uint64_t nz_or = 0 ;
        int m = 0 ;
        for ( ; m + 3 < ng ; m += 4)
            nz_or |= az_u64 [zg [m]] | az_u64 [zg [m + 1]] | az_u64 [zg [m + 2]] | az_u64 [zg [m + 3]] ;
        for ( ; m < ng ; m++)
            nz_or |= az_u64 [zg [m]] ;

        if (__builtin_expect ((nz_or & 0x7FFFFFFFFFFFFFFFULL) != 0ULL, 0))
        {
            for (int p = 0 ; p < st->nz_a ; p++)
            {
                if ((az_u64 [p] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL)
                    st->ever_nz [p] = 1 ;
            }
            st->recompile_cnt++ ;
            st->calls_guard_rejit++ ;
            if (!klu_jit_compile (st, Ap, Ai, Az, Symbolic, Numeric))
                return 0 ;
            Common->status = KLU_OK ;
            Common->numerical_rank = st->n ;
            Common->singular_col   = st->n ;
            Numeric->ref_inv_udiag_valid = 1 ;
            st->lu_unsynced = 1 ;
            return 1 ;
        }
    }

    const double *invRs = (st->scale > 0) ? Numeric->ref_inv_rs : NULL ;
    double *cs_p16      = st->col_scratch + 16 ;
    uint64_t bad = 0 ;

    if (st->az_prev_valid && st->az_prev && st->n_units > 1 &&
        (!invRs || (st->cached_inv_rs_ptr == invRs && st->cached_inv_rs0 == invRs [0])))
    {
        uint64_t d_lo = 0ULL, d_hi = 0ULL ;
        klu_jit_scan_and_scale_avx2 (Az, st->az_prev, st->az_scale, st->az_scaled,
                                     st->unit_of_az, st->nz_a, invRs != NULL,
                                     g_jit_az_rel, &d_lo, &d_hi) ;

        if ((d_lo | d_hi) == 0ULL)
        {
            st->calls_ref_zero++ ;
            Common->status = KLU_OK ;
            Numeric->ref_inv_udiag_valid = 1 ;
            return 1 ;
        }

        uint64_t prop_lo = d_lo, prop_hi = d_hi ;
        uint64_t tmp = d_lo ;
        while (tmp)
        {
            int u = __builtin_ctzll (tmp) ;
            prop_lo |= st->dep_mask [u].lo ;
            prop_hi |= st->dep_mask [u].hi ;
            tmp &= tmp - 1ULL ;
        }
        tmp = d_hi ;
        while (tmp)
        {
            int u = 64 + __builtin_ctzll (tmp) ;
            prop_lo |= st->dep_mask [u].lo ;
            prop_hi |= st->dep_mask [u].hi ;
            tmp &= tmp - 1ULL ;
        }

        int n_dirty = __builtin_popcountll (prop_lo) + __builtin_popcountll (prop_hi) ;
        if (n_dirty * 5 >= st->n_units * 4)
        {
            if (g_jit_az_rel > 0.0 && n_dirty < st->n_units)
                klu_jit_init_scaled_az (st, Ai, Az, invRs) ;
            bad = st->factor_all_fn (st->lu_val, st->az_scaled, cs_p16) ;
            st->calls_ref_full++ ;
        }
        else
        {
            if (g_jit_az_rel > 0.0)
            {
                for (int p = 0 ; p < st->nz_a ; p++)
                {
                    uint8_t u = st->unit_of_az [p] ;
                    if (u >= 128) continue ;
                    int is_d = (u < 64) ? ((int) ((prop_lo >> u) & 1ULL))
                                        : ((int) ((prop_hi >> (u - 64)) & 1ULL)) ;
                    if (is_d && az_u64 [p] != ((const uint64_t *) st->az_prev) [p])
                    {
                        st->az_prev [p]   = Az [p] ;
                        st->az_scaled [p] = (invRs != NULL) ? (Az [p] * st->az_scale [p]) : Az [p] ;
                    }
                }
            }
            for (int u = 0 ; u < st->n_units ; u++)
            {
                int is_d = (u < 64) ? ((int) ((prop_lo >> u) & 1ULL))
                                    : ((int) ((prop_hi >> (u - 64)) & 1ULL)) ;
                if (is_d)
                    bad |= st->unit_fn [u] (st->lu_val, st->az_scaled, cs_p16) ;
            }
            st->calls_ref_inc++ ;
            st->inc_units_run += (unsigned long long) n_dirty ;
            st->inc_units_tot += (unsigned long long) st->n_units ;
        }
    }
    else
    {
        klu_jit_init_scaled_az (st, Ai, Az, invRs) ;
        bad = st->factor_all_fn (st->lu_val, st->az_scaled, cs_p16) ;
        st->calls_ref_full++ ;
    }

    if (__builtin_expect (bad != 0ULL, 0))
    {
        st->calls_sing_fb++ ;
        st->az_prev_valid = 0 ;
        st->lu_unsynced   = 0 ;
        Numeric->ref_prev_valid = 0 ;
        return 0 ;
    }

    Common->status = KLU_OK ;
    Common->numerical_rank = st->n ;
    Common->singular_col   = st->n ;
    Numeric->ref_inv_udiag_valid = 1 ;
    st->lu_unsynced = 1 ;
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Hook 3: Compiled Single-RHS SpTRSV (`klu_solve`, `SMPkluChordSolve`)       */
/* -------------------------------------------------------------------------- */

int klu_jit_try_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    int d,
    int nrhs,
    double *Bz,
    klu_common *Common
)
{
    if (__builtin_expect (nrhs != 1 || g_jit_disabled || g_jit_len == 0, 0))
    {
        if (nrhs != 1 && g_jit_len > 0) klu_jit_sync_numeric (Numeric) ;
        return 0 ;
    }
    if (!Symbolic || !Numeric || !Common || !Bz || d < Symbolic->n)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || st->uncompilable || !st->sptrsv_fn || !st->x_buf)
        return 0 ;

    const int n = st->n ;
    double * restrict X = st->x_buf ;
    const int * restrict Pnum = st->p_in ;
    const int * restrict Q    = st->q_out ;

    if (st->scale > 0)
    {
        const double * restrict iRs = Numeric->ref_inv_rs_perm ;
        if (!iRs) { klu_jit_sync_numeric (Numeric) ; return 0 ; }
        int k = 0 ;
        for ( ; k + 3 < n ; k += 4)
        {
            X [k]     = Bz [Pnum [k]]     * iRs [k] ;
            X [k + 1] = Bz [Pnum [k + 1]] * iRs [k + 1] ;
            X [k + 2] = Bz [Pnum [k + 2]] * iRs [k + 2] ;
            X [k + 3] = Bz [Pnum [k + 3]] * iRs [k + 3] ;
        }
        for ( ; k < n ; k++)
            X [k] = Bz [Pnum [k]] * iRs [k] ;
    }
    else
    {
        int k = 0 ;
        for ( ; k + 3 < n ; k += 4)
        {
            X [k]     = Bz [Pnum [k]] ;
            X [k + 1] = Bz [Pnum [k + 1]] ;
            X [k + 2] = Bz [Pnum [k + 2]] ;
            X [k + 3] = Bz [Pnum [k + 3]] ;
        }
        for ( ; k < n ; k++)
            X [k] = Bz [Pnum [k]] ;
    }

    st->sptrsv_fn (st->lu_val, X) ;

    int k = 0 ;
    for ( ; k + 3 < n ; k += 4)
    {
        Bz [Q [k]]     = X [k] ;
        Bz [Q [k + 1]] = X [k + 1] ;
        Bz [Q [k + 2]] = X [k + 2] ;
        Bz [Q [k + 3]] = X [k + 3] ;
    }
    for ( ; k < n ; k++)
        Bz [Q [k]] = X [k] ;

    Common->status = KLU_OK ;
    st->calls_solve++ ;
    return 1 ;
}

/* -------------------------------------------------------------------------- */
/* Hook 4: Single-Pass Fused `SMPsolve` (Fuses `map_new_to_old` + `Pnum`/`Q`) */
/* -------------------------------------------------------------------------- */

int klu_jit_try_smp_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common,
    const unsigned int *map_new_to_old,
    unsigned int n_u,
    unsigned int nrhs_len,
    double *RHS
)
{
    if (__builtin_expect (g_jit_disabled || g_jit_len == 0, 0))
        return 0 ;
    if (!Symbolic || !Numeric || !Common || !map_new_to_old || !RHS || (int) n_u != Symbolic->n)
        return 0 ;

    KluJitState *st = klu_jit_lookup (Numeric) ;
    if (!st || st->uncompilable || !st->sptrsv_fn || !st->x_buf)
        return 0 ;

    const int n = st->n ;

    if (st->cached_map_ptr != map_new_to_old || st->cached_nrhs_len != nrhs_len || !st->p_rhs || !st->q_rhs)
    {
        free (st->p_rhs) ;
        free (st->q_rhs) ;
        free (st->rhs_zero_idx) ;
        st->p_rhs = (int *) malloc ((size_t) n * sizeof (int)) ;
        st->q_rhs = (int *) malloc ((size_t) n * sizeof (int)) ;
        uint8_t *covered = (uint8_t *) calloc ((size_t) (nrhs_len + 1), 1) ;
        if (!st->p_rhs || !st->q_rhs || !covered)
        {
            free (covered) ;
            return 0 ;
        }
        for (int k = 0 ; k < n ; k++)
        {
            unsigned int pin  = map_new_to_old [st->p_in [k] + 1] ;
            unsigned int qout = map_new_to_old [st->q_out [k] + 1] ;
            st->p_rhs [k] = (int) pin ;
            st->q_rhs [k] = (int) qout ;
            if (qout < nrhs_len) covered [qout] = 1 ;
        }
        int zc = 0 ;
        for (unsigned int idx = 0 ; idx < nrhs_len ; idx++)
            if (!covered [idx]) zc++ ;
        st->rhs_zero_idx = (int *) malloc ((size_t) (zc + 1) * sizeof (int)) ;
        st->n_rhs_zero = 0 ;
        if (st->rhs_zero_idx)
        {
            for (unsigned int idx = 0 ; idx < nrhs_len ; idx++)
                if (!covered [idx]) st->rhs_zero_idx [st->n_rhs_zero++] = (int) idx ;
        }
        free (covered) ;
        st->cached_map_ptr  = map_new_to_old ;
        st->cached_nrhs_len = nrhs_len ;
    }

    double * restrict X = st->x_buf ;
    const int * restrict Pr = st->p_rhs ;
    const int * restrict Qr = st->q_rhs ;
    RHS [0] = 0.0 ;

    if (st->scale > 0)
    {
        const double * restrict iRs = Numeric->ref_inv_rs_perm ;
        if (!iRs) { klu_jit_sync_numeric (Numeric) ; return 0 ; }
        int k = 0 ;
        for ( ; k + 3 < n ; k += 4)
        {
            X [k]     = RHS [Pr [k]]     * iRs [k] ;
            X [k + 1] = RHS [Pr [k + 1]] * iRs [k + 1] ;
            X [k + 2] = RHS [Pr [k + 2]] * iRs [k + 2] ;
            X [k + 3] = RHS [Pr [k + 3]] * iRs [k + 3] ;
        }
        for ( ; k < n ; k++)
            X [k] = RHS [Pr [k]] * iRs [k] ;
    }
    else
    {
        int k = 0 ;
        for ( ; k + 3 < n ; k += 4)
        {
            X [k]     = RHS [Pr [k]] ;
            X [k + 1] = RHS [Pr [k + 1]] ;
            X [k + 2] = RHS [Pr [k + 2]] ;
            X [k + 3] = RHS [Pr [k + 3]] ;
        }
        for ( ; k < n ; k++)
            X [k] = RHS [Pr [k]] ;
    }

    st->sptrsv_fn (st->lu_val, X) ;

    int k = 0 ;
    for ( ; k + 3 < n ; k += 4)
    {
        RHS [Qr [k]]     = X [k] ;
        RHS [Qr [k + 1]] = X [k + 1] ;
        RHS [Qr [k + 2]] = X [k + 2] ;
        RHS [Qr [k + 3]] = X [k + 3] ;
    }
    for ( ; k < n ; k++)
        RHS [Qr [k]] = X [k] ;

    const int * restrict zidx = st->rhs_zero_idx ;
    const int nz_gaps = st->n_rhs_zero ;
    for (int g = 0 ; g < nz_gaps ; g++)
        RHS [zidx [g]] = 0.0 ;

    Common->status = KLU_OK ;
    st->calls_solve++ ;
    return 1 ;
}

#endif /* KLU_JIT_X64_AVAILABLE */
