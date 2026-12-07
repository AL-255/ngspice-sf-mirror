/* ========================================================================== */
/* === klu_jit_x64.c ======================================================== */
/* ========================================================================== */
/* Runtime x86-64 Machine-Code "Matrix Compiler" (Wave 2) for KLU
 *
 *   1. Flop-Guarded Linear-First AMD Symbolic Re-Analysis:
 *      - Uses KLUmatrixAxResConst + KLUmatrixAxCapUnit + KLUmatrixResCapAg0
 *        across initial transient refactors to identify exact passive G+ag0*C
 *        entries vs active/latent nonlinear device stamps.
 *      - Re-orders BTF diagonal blocks once (< 1.5 ms) using non-compounding
 *        bucket-biased AMD (`klu_amd_nl_bias = 6`, per-block `<= 1.25x` flop
 *        guard) so low-degree passive RC subnetworks eliminate first into a
 *        pure-linear DAG prefix (`Layer 0`).
 *   2. 32 MiB Buffer Cap + Two-Layer (`layer0_fn` + `layer1_fn`) Code Split +
 *      Exact Per-Column Transitive-Reduced DAG Bitmask Skipping:
 *      - Lifts JIT code cap to 32 MiB so 7,221-eqn `ti12_full_300ns` compiles.
 *      - Moves 100% of BTF `Off` copies and `1x1` singleton inversions out of
 *        JIT code into the AVX2 `Az` diff-and-scale pass (smaller JIT code and
 *        zero false dirty propagation from `Off` into diagonal LU blocks!).
 *      - Splits non-singleton columns topologically into `layer0_fn` (pure
 *        passive RC prefix, skipped in 0 cycles & 0 I-cache touches on all
 *        same-ag0 Newton iterations & constant-dt steps!) and `layer1_fn`
 *        (nonlinear + downstream), each using 64-column `testq %r9, %r9; jz` +
 *        1-column `shrq $1, %r9; jnc` dirty-bitmask skipping.
 *   3. Hybrid CSC-L / Row-Major CSR-(U, Off) `lu_val[]` + L1d `col_scratch` +
 *      Dual-Accumulator Row-Dot `jit_sptrsv` + Single-Pass Fused `SMPsolve`.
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

extern __thread const unsigned char *klu_amd_nl_mask ;
extern __thread int klu_amd_nl_bias ;

#define KLU_JIT_MAX_CODE_BYTES   ((size_t)32u << 20)
#define KLU_JIT_MAX_UNITS        128
#define KLU_JIT_HEADER_DOUBLES   8   /* 64-byte header before lu_val[0] */

/* x86-64 GP register encodings (< 8, none rsp=4 or rbp=5!) */
#define GP_RAX 0
#define GP_RCX 1
#define GP_RDX 2
#define GP_RSI 6
#define GP_RDI 7

typedef uint64_t (*klu_jit_unit_fn_t)
(
    double *lu_val,
    const double *az_scaled,
    double *col_scratch_p16
) ;
typedef void (*klu_jit_sptrsv_fn_t)(const double *lu_val, double *X) ;

typedef struct
{
    uint64_t lo ;
    uint64_t hi ;
} KluMask128 ;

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
/* Per-KLUmatrix Linear-First Symbolic Re-Order Tracker                       */
/* -------------------------------------------------------------------------- */

typedef struct
{
    KLUmatrix     *km ;
    klu_numeric   *tagged_numeric ;
    int            n ;
    int            nz ;
    int            obs_cnt ;
    int            saw_ag0_chg ;
    int            done ;
    int            reordered ;
    int            n_lin_cols ;
    double         ag0_first ;
    unsigned char *nl_col ;
    unsigned char *nl_row ;
    unsigned char *nl_az ;
    double        *rem0 ;
} KluKmTracker ;

/* -------------------------------------------------------------------------- */
/* Per-Numeric Compiled Matrix State                                          */
/* -------------------------------------------------------------------------- */

typedef struct
{
    int u_col_off ;
    int u_len ;
    int l_slot ;
    int l_len ;
    int l_list_off ;
    int off_col_off ;
    int off_len ;
} JitColMeta ;

typedef struct
{
    int32_t col ;
    int32_t lu_slot ;
} CsrTerm ;

typedef struct
{
    int32_t orig_pos ;
    int32_t lu_slot ;
} KluSyncPair ;

typedef struct
{
    int32_t az_idx ;
    int32_t target ; /* lu_slot for Off, kg for 1x1 singleton */
} KluAzDirectPair ;

typedef struct
{
    klu_numeric *owner ;
    int n ;
    int nblocks ;
    int nz_a ;
    int scale ;
    int uncompilable ;
    int is_compiled ;
    int lu_unsynced ;
    int recompile_cnt ;
    int ref_seen_cnt ;
    int min_hot_thresh ;
    long long est_flops ;

    /* Guarded dead-fill pruning + warmup nonlinear Az detector */
    uint8_t  *ever_nz ;
    uint8_t  *warmup_nl_az ;
    double   *warmup_prev_az ;
    int       warmup_has_prev ;
    uint32_t *z_guard ;
    int       n_z_guard ;

    /* Contiguous 64B-aligned LU value buffer, L1d col_scratch, pre-scaled Az, & solve workspace */
    double   *lu_alloc ;
    double   *lu_val ;
    size_t    lu_len ;
    double   *col_scratch ;
    double   *x_buf ;
    double   *az_prev ;
    double   *az_scale ;
    double   *az_scaled ;
    const double *cached_inv_rs_ptr ;
    double    cached_inv_rs0 ;
    int       az_prev_valid ;

    /* Zero-branch 128-unit non-interleaved (Band0 Passive | Band1 NL | Leaf Single/Off) DAG */
    int        n_layer0 ;
    int        n_layer1 ;
    int        n_units ;
    int        n_l0_units ;
    uint64_t   l0_mask_lo ;
    uint64_t   l0_mask_hi ;
    uint8_t   *unit_of_az ;           /* [nz_a]: 0..127 or 255 */
    KluMask128 dep_mask [KLU_JIT_MAX_UNITS] ;

    /* L2-friendly Flat-LU & Flat-CSR tables (used when code exceeds L2/L3 budget) */
    int          has_flat_lu ;
    int         *f_blk_of_col ;
    JitColMeta  *f_cols ;
    int         *f_u_col_rows ;
    int         *f_u_col_slot ;
    int         *f_row_pool ;
    int         *f_az_p ;
    KluSyncPair *f_az_scat ;
    int         *f_unit_cols ;
    int          f_unit_off [KLU_JIT_MAX_UNITS + 1] ;
    uint8_t      f_unit_kind [KLU_JIT_MAX_UNITS] ; /* 0=cols, 1=sing_lin, 2=sing_nl, 3=off */
    KluAzDirectPair *f_sing_lin ;
    int              f_n_sing_lin ;
    KluAzDirectPair *f_sing_nl ;
    int              f_n_sing_nl ;
    KluAzDirectPair *f_off_pairs ;
    int              f_n_off_pairs ;

    int        has_flat_csr ;
    int       *f_R ;
    int       *f_off_rp ;
    int       *f_off_slot ;
    int32_t   *f_off_col ;
    int       *f_l_rp ;
    CsrTerm   *f_l_csr ;
    int       *f_u_rp ;
    int       *f_u_slot ;
    int32_t   *f_u_col ;

    /* Executable mmap region & function pointers */
    void               *exec_mem ;
    size_t              exec_bytes ;
    size_t              l0_code_bytes ;
    size_t              l1_code_bytes ;
    size_t              sptrsv_code_bytes ;
    klu_jit_unit_fn_t   unit_fn [KLU_JIT_MAX_UNITS] ;
    klu_jit_unit_fn_t   factor_all_fn ;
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
    long long l0_flops ;
    long long l1_flops ;
    long long fma_reg_1w ;
    long long fma_mem_1w ;
    long long fma_mem_2w ;
    long long fma_mem_4w ;
    double    compile_ms ;
    unsigned long long calls_ref_full ;
    unsigned long long calls_ref_inc ;
    unsigned long long calls_ref_zero ;
    unsigned long long calls_l0_skipped ;
    unsigned long long inc_cols_run ;
    unsigned long long inc_cols_tot ;
    unsigned long long calls_guard_rejit ;
    unsigned long long calls_sing_fb ;
    unsigned long long calls_solve ;
} KluJitState ;

static KluJitState **g_jit_table = NULL ;
static int g_jit_len = 0 ;
static int g_jit_cap = 0 ;

static KluKmTracker **g_km_table = NULL ;
static int g_km_len = 0 ;
static int g_km_cap = 0 ;

static volatile int g_jit_lock = 0 ;

#define KLU_JIT_SUB_RING 256
static klu_numeric *g_sub_ring [KLU_JIT_SUB_RING] ;
static int g_sub_ring_pos = 0 ;

static int g_jit_env_init      = 0 ;
static int g_jit_disabled      = 0 ;
static int g_linfirst_disabled = 0 ;
static int g_linfirst_min_n    = 6000 ;
static int g_jit_stats_en      = 0 ;
static double g_jit_az_rel     = 0.0 ;
static size_t g_jit_flat_lu_b  = ((size_t) 2600u << 10) ;
static size_t g_jit_flat_slv_b = ((size_t) 1200u << 10) ;
static int g_jit_cpu_ok        = 0 ;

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
        g_jit_disabled      = (getenv ("NGSPICE_NO_KLU_JIT") != NULL) ? 1 : 0 ;
        g_linfirst_disabled = (getenv ("NGSPICE_NO_KLU_LINFIRST") != NULL) ? 1 : 0 ;
        const char *lmn = getenv ("NGSPICE_KLU_LINFIRST_MIN_N") ;
        if (lmn && lmn [0] != '\0')
        {
            int v = atoi (lmn) ;
            if (v >= 16) g_linfirst_min_n = v ;
        }
        const char *st = getenv ("NGSPICE_KLU_JIT_STATS") ;
        g_jit_stats_en = (st && st [0] != '\0' && st [0] != '0') ? 1 : 0 ;
        g_jit_az_rel   = 0.0 ;
        const char *ar = getenv ("NGSPICE_KLU_JIT_REL") ;
        if (ar && ar [0] != '\0') g_jit_az_rel = strtod (ar, NULL) ;
        const char *fl = getenv ("NGSPICE_KLU_JIT_FLAT_LU_KB") ;
        if (fl && fl [0] != '\0')
        {
            long kb = strtol (fl, NULL, 10) ;
            if (kb >= 0) g_jit_flat_lu_b = (size_t) kb << 10 ;
        }
        const char *fs = getenv ("NGSPICE_KLU_JIT_FLAT_SOLVE_KB") ;
        if (fs && fs [0] != '\0')
        {
            long kb = strtol (fs, NULL, 10) ;
            if (kb >= 0) g_jit_flat_slv_b = (size_t) kb << 10 ;
        }
        __builtin_cpu_init () ;
        g_jit_cpu_ok = (__builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma")) ? 1 : 0 ;
        g_jit_env_init = 1 ;
    }
    klu_jit_spin_unlock () ;
}

void klu_jit_mark_submatrix (klu_numeric *Numeric)
{
    if (!Numeric) return ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
    {
        if (g_sub_ring [i] == Numeric)
        {
            klu_jit_spin_unlock () ;
            return ;
        }
    }
    g_sub_ring [g_sub_ring_pos] = Numeric ;
    g_sub_ring_pos = (g_sub_ring_pos + 1) & (KLU_JIT_SUB_RING - 1) ;
    klu_jit_spin_unlock () ;
}

static int klu_jit_is_submatrix (klu_numeric *Numeric)
{
    int found = 0 ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < KLU_JIT_SUB_RING ; i++)
    {
        if (g_sub_ring [i] == Numeric) { found = 1 ; break ; }
    }
    klu_jit_spin_unlock () ;
    return found ;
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

/* -------------------------------------------------------------------------- */
/* Flop-Guarded Linear-First AMD Symbolic Re-Analysis (`SMPluFac` hook)       */
/* -------------------------------------------------------------------------- */

static void klu_km_tracker_destroy (KluKmTracker *tr)
{
    if (!tr) return ;
    free (tr->nl_col) ;
    free (tr->nl_row) ;
    free (tr->nl_az) ;
    free (tr->rem0) ;
    free (tr) ;
}

void klu_jit_forget_km (KLUmatrix *km)
{
    if (!km || g_km_len == 0) return ;
    KluKmTracker *victim = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_km_len ; i++)
    {
        if (g_km_table [i]->km == km)
        {
            victim = g_km_table [i] ;
            g_km_table [i] = g_km_table [--g_km_len] ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    klu_km_tracker_destroy (victim) ;
}

static const unsigned char *klu_jit_find_nl_az (klu_numeric *Numeric, int nz_a)
{
    if (!Numeric || g_km_len == 0) return NULL ;
    const unsigned char *res = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_km_len ; i++)
    {
        KluKmTracker *tr = g_km_table [i] ;
        if ((tr->tagged_numeric == Numeric || (tr->km && tr->km->KLUmatrixNumeric == Numeric)) &&
            tr->nz == nz_a && tr->nl_az != NULL)
        {
            res = tr->nl_az ;
            break ;
        }
    }
    klu_jit_spin_unlock () ;
    return res ;
}

void klu_jit_maybe_reorder_linear_first (KLUmatrix *km)
{
    klu_jit_init_env () ;
    if (!km || km->KLUmatrixIsComplex != KLUmatrixReal)
        return ;
    if (!km->KLUmatrixResCapValid || !km->KLUmatrixSymbolic || !km->KLUmatrixNumeric ||
        !km->KLUmatrixCommon || !km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixAx)
        return ;

    int n  = (int) km->KLUmatrixN ;
    int nz = (int) km->KLUmatrixNZ ;
    if (n < 200 || nz <= 0 || km->KLUmatrixAp [n] != nz)
        return ;

    KluKmTracker *tr = NULL ;
    klu_jit_spin_lock () ;
    for (int i = 0 ; i < g_km_len ; i++)
    {
        if (g_km_table [i]->km == km)
        {
            tr = g_km_table [i] ;
            break ;
        }
    }
    if (!tr)
    {
        tr = (KluKmTracker *) calloc (1, sizeof (KluKmTracker)) ;
        if (tr)
        {
            tr->km     = km ;
            tr->n      = n ;
            tr->nz     = nz ;
            tr->nl_col = (unsigned char *) calloc ((size_t) n, 1) ;
            tr->nl_row = (unsigned char *) calloc ((size_t) n, 1) ;
            tr->nl_az  = (unsigned char *) calloc ((size_t) nz, 1) ;
            tr->rem0   = (double *) malloc ((size_t) nz * sizeof (double)) ;
            if (!tr->nl_col || !tr->nl_row || !tr->nl_az || !tr->rem0)
            {
                klu_km_tracker_destroy (tr) ;
                tr = NULL ;
            }
            else
            {
                if (g_km_len == g_km_cap)
                {
                    int ncap = (g_km_cap == 0) ? 16 : g_km_cap * 2 ;
                    KluKmTracker **nt = (KluKmTracker **) realloc (
                        g_km_table, (size_t) ncap * sizeof (KluKmTracker *)) ;
                    if (nt) { g_km_table = nt ; g_km_cap = ncap ; }
                }
                if (g_km_len < g_km_cap)
                    g_km_table [g_km_len++] = tr ;
                else
                {
                    klu_km_tracker_destroy (tr) ;
                    tr = NULL ;
                }
            }
        }
    }
    klu_jit_spin_unlock () ;

    if (!tr || tr->done) return ;
    if (tr->n != n || tr->nz != nz) { tr->done = 1 ; return ; }

    const int * restrict Ap       = km->KLUmatrixAp ;
    const int * restrict Ai       = km->KLUmatrixAi ;
    const double * restrict Ax    = km->KLUmatrixAx ;
    const double * restrict rbase = km->KLUmatrixResConstValid ? km->KLUmatrixAxResConst : NULL ;
    const double * restrict cunit = km->KLUmatrixCapUnitValid  ? km->KLUmatrixAxCapUnit  : NULL ;
    const double * restrict ldc   = km->KLUmatrixAxLatentDC ;
    const double * restrict lcap  = km->KLUmatrixAxLatentCap ;
    double ag0 = km->KLUmatrixResCapAg0 ;

    if (tr->obs_cnt == 0)
        tr->ag0_first = ag0 ;
    else if (ag0 != tr->ag0_first)
        tr->saw_ag0_chg = 1 ;

    for (int col = 0 ; col < n ; col++)
    {
        for (int p = Ap [col] ; p < Ap [col + 1] ; p++)
        {
            double base_p = (rbase ? rbase [p] : 0.0) + ag0 * (cunit ? cunit [p] : 0.0) ;
            double rem_p  = Ax [p] - base_p ;
            if (tr->obs_cnt == 0)
                tr->rem0 [p] = rem_p ;
            int has_lat = (ldc && ldc [p] != 0.0) || (lcap && lcap [p] != 0.0) ;
            double arem = fabs (rem_p) ;
            /* An entry is pure passive-linear iff Ax[p] == base_p (R + ag0*C)
             * or rem_p is a constant ideal Vsource/branch incidence (+1.0 / -1.0). */
            int is_const_vsrc = (fabs (arem - 1.0) <= 1e-13 &&
                                 fabs (rem_p - tr->rem0 [p]) <= 1e-13) ;
            int is_pure_rc    = (arem <= 1e-13 * fabs (base_p)) ;
            if (has_lat || (!is_pure_rc && !is_const_vsrc))
            {
                tr->nl_az  [p]      = 1 ;
                tr->nl_col [col]    = 1 ;
                tr->nl_row [Ai [p]] = 1 ;
            }
        }
    }

    tr->obs_cnt++ ;
    if (tr->obs_cnt < 6 || (!tr->saw_ag0_chg && tr->obs_cnt < 12))
        return ;

    tr->done = 1 ;
    free (tr->rem0) ;
    tr->rem0 = NULL ;
    tr->tagged_numeric = km->KLUmatrixNumeric ;

    int n_lin_cols = 0 ;
    for (int col = 0 ; col < n ; col++)
        if (!tr->nl_col [col]) n_lin_cols++ ;
    tr->n_lin_cols = n_lin_cols ;

    if (g_linfirst_disabled || n < g_linfirst_min_n || n > 15000 || n_lin_cols < (n / 4) || n_lin_cols >= n)
        return ;

    /* Build a candidate Linear-First Symbolic preserving exact BTF blocks */
    klu_symbolic *Sym_old = km->KLUmatrixSymbolic ;
    klu_common   *Common  = km->KLUmatrixCommon ;
    int nblocks  = Sym_old->nblocks ;
    int maxblock = Sym_old->maxblock ;
    if (nblocks <= 0 || maxblock <= 3)
        return ;

    klu_symbolic *Sym_new = KLU_alloc_symbolic (n, (int *) Ap, (int *) Ai, Common) ;
    if (!Sym_new)
    {
        Common->status = KLU_OK ;
        return ;
    }
    Sym_new->nblocks  = nblocks ;
    Sym_new->maxblock = maxblock ;
    Sym_new->nzoff    = Sym_old->nzoff ;
    Sym_new->ordering = Sym_old->ordering ;
    Sym_new->do_btf   = Sym_old->do_btf ;
    Sym_new->symmetry = Sym_old->symmetry ;
    memcpy (Sym_new->R, Sym_old->R, (size_t) (nblocks + 1) * sizeof (int)) ;

    int *Pinv_old = (int *) malloc ((size_t) n * sizeof (int)) ;
    int *Cp       = (int *) malloc ((size_t) (maxblock + 1) * sizeof (int)) ;
    int *Ci       = (int *) malloc ((size_t) (nz + 1) * sizeof (int)) ;
    int *Pblk_std = (int *) malloc ((size_t) maxblock * sizeof (int)) ;
    int *Pblk_lf  = (int *) malloc ((size_t) maxblock * sizeof (int)) ;
    unsigned char *blk_nl = (unsigned char *) malloc ((size_t) maxblock) ;

    if (!Pinv_old || !Cp || !Ci || !Pblk_std || !Pblk_lf || !blk_nl)
    {
        free (Pinv_old) ; free (Cp) ; free (Ci) ;
        free (Pblk_std) ; free (Pblk_lf) ; free (blk_nl) ;
        klu_free_symbolic (&Sym_new, Common) ;
        Common->status = KLU_OK ;
        return ;
    }

    for (int k = 0 ; k < n ; k++)
        Pinv_old [Sym_old->P [k]] = k ;

    int any_changed = 0 ;
    double tot_lnz = 0.0, tot_flops = 0.0 ;

    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = Sym_old->R [b], k2 = Sym_old->R [b + 1], nk = k2 - k1 ;
        if (nk <= 3)
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                Sym_new->P [k] = Sym_old->P [k] ;
                Sym_new->Q [k] = Sym_old->Q [k] ;
            }
            Sym_new->Lnz [b] = Sym_old->Lnz [b] ;
            tot_lnz += (Sym_old->Lnz [b] > 0) ? Sym_old->Lnz [b] : (double) nk ;
            continue ;
        }

        int n_blk_nl = 0 ;
        for (int v = 0 ; v < nk ; v++)
        {
            unsigned char is_nl = (unsigned char) (tr->nl_col [Sym_old->Q [k1 + v]] |
                                                   tr->nl_row [Sym_old->P [k1 + v]]) ;
            blk_nl [v] = is_nl ;
            n_blk_nl += (int) is_nl ;
        }

        if (n_blk_nl == 0 || n_blk_nl == nk)
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                Sym_new->P [k] = Sym_old->P [k] ;
                Sym_new->Q [k] = Sym_old->Q [k] ;
            }
            Sym_new->Lnz [b] = Sym_old->Lnz [b] ;
            tot_lnz += (Sym_old->Lnz [b] > 0) ? Sym_old->Lnz [b] : (double) nk ;
            continue ;
        }

        int pc = 0 ;
        for (int v = 0 ; v < nk ; v++)
        {
            Cp [v] = pc ;
            int oc = Sym_old->Q [k1 + v] ;
            for (int p = Ap [oc] ; p < Ap [oc + 1] ; p++)
            {
                int nr = Pinv_old [Ai [p]] ;
                if (nr >= k1 && nr < k2)
                    Ci [pc++] = nr - k1 ;
            }
        }
        Cp [nk] = pc ;

        double ainfo_std [AMD_INFO], ainfo_lf [AMD_INFO] ;
        klu_amd_nl_mask = NULL ;
        klu_amd_nl_bias = 0 ;
        int r_std = AMD_order (nk, Cp, Ci, Pblk_std, NULL, ainfo_std) ;

        klu_amd_nl_mask = blk_nl ;
        klu_amd_nl_bias = 6 ;
        int r_lf  = AMD_order (nk, Cp, Ci, Pblk_lf, NULL, ainfo_lf) ;
        klu_amd_nl_mask = NULL ;
        klu_amd_nl_bias = 0 ;

        double fl_std = (r_std >= AMD_OK) ? (2.0 * ainfo_std [AMD_NMULTSUBS_LU] + ainfo_std [AMD_NDIV]) : 1e30 ;
        double fl_lf  = (r_lf  >= AMD_OK) ? (2.0 * ainfo_lf  [AMD_NMULTSUBS_LU] + ainfo_lf  [AMD_NDIV]) : 1e30 ;

        if (r_lf >= AMD_OK && fl_lf <= 1.22 * fl_std + 256.0)
        {
            for (int v = 0 ; v < nk ; v++)
            {
                Sym_new->Q [k1 + v] = Sym_old->Q [k1 + Pblk_lf [v]] ;
                Sym_new->P [k1 + v] = Sym_old->P [k1 + Pblk_lf [v]] ;
            }
            Sym_new->Lnz [b] = (double) ((int) ainfo_lf [AMD_LNZ] + nk) ;
            tot_lnz   += Sym_new->Lnz [b] ;
            tot_flops += fl_lf ;
            any_changed = 1 ;
        }
        else
        {
            for (int k = k1 ; k < k2 ; k++)
            {
                Sym_new->P [k] = Sym_old->P [k] ;
                Sym_new->Q [k] = Sym_old->Q [k] ;
            }
            Sym_new->Lnz [b] = Sym_old->Lnz [b] ;
            tot_lnz   += (Sym_old->Lnz [b] > 0) ? Sym_old->Lnz [b] : (double) nk ;
            tot_flops += fl_std ;
        }
    }

    free (Pinv_old) ; free (Cp) ; free (Ci) ;
    free (Pblk_std) ; free (Pblk_lf) ; free (blk_nl) ;

    if (!any_changed)
    {
        klu_free_symbolic (&Sym_new, Common) ;
        Common->status = KLU_OK ;
        return ;
    }

    Sym_new->lnz       = (int) tot_lnz ;
    Sym_new->unz       = (int) tot_lnz ;
    Sym_new->est_flops = tot_flops ;

    int saved_status = Common->status ;
    klu_numeric *Num_new = klu_factor ((int *) Ap, (int *) Ai, (double *) Ax, Sym_new, Common) ;
    if (!Num_new || Common->status != KLU_OK)
    {
        if (Num_new) klu_free_numeric (&Num_new, Common) ;
        klu_free_symbolic (&Sym_new, Common) ;
        Common->status = saved_status ;
        return ;
    }

    if (g_jit_stats_en)
    {
        fprintf (stderr,
            "[KLU_LINFIRST] n=%d lin_cols=%d/%d (%.1f%%) est_flops=%.0f->%.0f\n",
            n, n_lin_cols, n, 100.0 * (double) n_lin_cols / (double) n,
            Sym_old->est_flops, Sym_new->est_flops) ;
    }

    klu_free_numeric (&km->KLUmatrixNumeric, Common) ;
    klu_free_symbolic (&km->KLUmatrixSymbolic, Common) ;
    km->KLUmatrixSymbolic = Sym_new ;
    km->KLUmatrixNumeric  = Num_new ;
    tr->tagged_numeric    = Num_new ;
    tr->reordered         = 1 ;
}

/* -------------------------------------------------------------------------- */
/* State Cleanup & Diagnostics                                                */
/* -------------------------------------------------------------------------- */

static void klu_jit_release_compiled (KluJitState *st)
{
    if (!st) return ;
    if (st->exec_mem && st->exec_mem != MAP_FAILED && st->exec_bytes > 0)
        munmap (st->exec_mem, st->exec_bytes) ;
    st->exec_mem      = NULL ;
    st->exec_bytes    = 0 ;
    st->is_compiled   = 0 ;
    st->factor_all_fn = NULL ;
    st->sptrsv_fn     = NULL ;
    memset (st->unit_fn, 0, sizeof (st->unit_fn)) ;
    st->n_units       = 0 ;
    st->n_l0_units    = 0 ;
    st->l0_mask_lo    = 0ULL ;
    st->l0_mask_hi    = 0ULL ;

    free (st->z_guard) ;        st->z_guard = NULL ; st->n_z_guard = 0 ;
    free (st->lu_alloc) ;       st->lu_alloc = NULL ; st->lu_val = NULL ; st->lu_len = 0 ;
    free (st->col_scratch) ;    st->col_scratch = NULL ;
    free (st->unit_of_az) ;     st->unit_of_az = NULL ;
    free (st->f_blk_of_col) ;   st->f_blk_of_col = NULL ;
    free (st->f_cols) ;         st->f_cols = NULL ;
    free (st->f_u_col_rows) ;   st->f_u_col_rows = NULL ;
    free (st->f_u_col_slot) ;   st->f_u_col_slot = NULL ;
    free (st->f_row_pool) ;     st->f_row_pool = NULL ;
    free (st->f_az_p) ;         st->f_az_p = NULL ;
    free (st->f_az_scat) ;      st->f_az_scat = NULL ;
    free (st->f_unit_cols) ;    st->f_unit_cols = NULL ;
    free (st->f_sing_lin) ;     st->f_sing_lin = NULL ; st->f_n_sing_lin = 0 ;
    free (st->f_sing_nl) ;      st->f_sing_nl = NULL ;  st->f_n_sing_nl = 0 ;
    free (st->f_off_pairs) ;    st->f_off_pairs = NULL ; st->f_n_off_pairs = 0 ;
    st->has_flat_lu = 0 ;
    free (st->f_R) ;            st->f_R = NULL ;
    free (st->f_off_rp) ;       st->f_off_rp = NULL ;
    free (st->f_off_slot) ;     st->f_off_slot = NULL ;
    free (st->f_off_col) ;      st->f_off_col = NULL ;
    free (st->f_l_rp) ;         st->f_l_rp = NULL ;
    free (st->f_l_csr) ;        st->f_l_csr = NULL ;
    free (st->f_u_rp) ;         st->f_u_rp = NULL ;
    free (st->f_u_slot) ;       st->f_u_slot = NULL ;
    free (st->f_u_col) ;        st->f_u_col = NULL ;
    st->has_flat_csr = 0 ;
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
            "[KLU_JIT_STATS] n=%d nblk=%d units=%d(u0=%d) L0=%d(%lldf) L1=%d(%lldf) | "
            "LU_nnz=%lld->%lld flops=%lld->%lld (reg1=%lld mem1=%lld vec2=%lld vec4=%lld) | "
            "code=%.1fKB(l0=%.1fKB,l1=%.1fKB,slv=%.1fKB) compile=%.2fms | "
            "ref(full=%llu inc=%llu[L0skip=%llu,%.1f%%u] zero=%llu rejit=%llu sing_fb=%llu) slv=%llu\n",
            st->n, st->nblocks, st->n_units, st->n_l0_units,
            st->n_layer0, st->l0_flops, st->n_layer1, st->l1_flops,
            st->orig_lu_nnz, st->act_lu_nnz, st->orig_flops, st->act_flops,
            st->fma_reg_1w, st->fma_mem_1w, st->fma_mem_2w, st->fma_mem_4w,
            (double) st->exec_bytes / 1024.0,
            (double) st->l0_code_bytes / 1024.0,
            (double) st->l1_code_bytes / 1024.0,
            (double) st->sptrsv_code_bytes / 1024.0,
            st->compile_ms,
            st->calls_ref_full, st->calls_ref_inc, st->calls_l0_skipped,
            st->inc_cols_tot ? (100.0 * (double) st->inc_cols_run / (double) st->inc_cols_tot) : 0.0,
            st->calls_ref_zero, st->calls_guard_rejit, st->calls_sing_fb,
            st->calls_solve) ;
    }
    klu_jit_release_compiled (st) ;
    free (st->ever_nz) ;
    free (st->warmup_nl_az) ;
    free (st->warmup_prev_az) ;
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
    for (int i = 0 ; i < g_km_len ; i++)
        if (g_km_table [i]->tagged_numeric == Numeric) g_km_table [i]->tagged_numeric = NULL ;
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
/* L1i-Resident Flat-Data 128-Unit LU & Flat-CSR SpTRSV (for > 2.6 MiB LU)    */
/* -------------------------------------------------------------------------- */

__attribute__((target("avx2,fma")))
static uint64_t klu_jit_flat_lu_unit (const KluJitState *st, int u)
{
    double * restrict lv        = st->lu_val ;
    const double * restrict azs = st->az_scaled ;
    uint8_t kind = st->f_unit_kind [u] ;

    if (kind == 3)
    {
        const KluAzDirectPair * restrict op = st->f_off_pairs ;
        int noff = st->f_n_off_pairs ;
        for (int i = 0 ; i < noff ; i++)
            lv [op [i].target] = azs [op [i].az_idx] ;
        return 0ULL ;
    }
    if (kind == 1 || kind == 2)
    {
        const KluAzDirectPair * restrict sp = (kind == 1) ? st->f_sing_lin : st->f_sing_nl ;
        int nsing = (kind == 1) ? st->f_n_sing_lin : st->f_n_sing_nl ;
        uint64_t bad = 0ULL ;
        for (int i = 0 ; i < nsing ; i++)
        {
            double inv = 1.0 / azs [sp [i].az_idx] ;
            if (__builtin_expect (!(inv - inv == 0.0), 0)) bad = 1ULL ;
            lv [sp [i].target] = inv ;
        }
        return bad ;
    }

    double * restrict X               = st->col_scratch + 16 ;
    const int * restrict R            = st->f_R ;
    const int * restrict blk_of       = st->f_blk_of_col ;
    const JitColMeta * restrict cm    = st->f_cols ;
    const int * restrict u_rows_a     = st->f_u_col_rows ;
    const int * restrict u_slots_a    = st->f_u_col_slot ;
    const int * restrict l_pool       = st->f_row_pool ;
    const int * restrict az_p         = st->f_az_p ;
    const KluSyncPair * restrict az_s = st->f_az_scat ;
    const int * restrict ucols        = st->f_unit_cols ;
    int c0 = st->f_unit_off [u], c1 = st->f_unit_off [u + 1] ;
    uint64_t bad = 0ULL ;

    for (int idx = c0 ; idx < c1 ; idx++)
    {
        int kg = ucols [idx] ;
        int b  = blk_of [kg] ;
        int k1 = R [b] ;
        int kl = kg - k1 ;

        for (int p = az_p [kg], p1 = az_p [kg + 1] ; p < p1 ; p++)
            X [az_s [p].orig_pos] = azs [az_s [p].lu_slot] ;

        const int * restrict u_rows  = u_rows_a  + cm [kg].u_col_off ;
        const int * restrict u_slots = u_slots_a + cm [kg].u_col_off ;
        int ulen = cm [kg].u_len ;
        for (int up = 0 ; up < ulen ; up++)
        {
            int jl = u_rows [up] ;
            double ujk = X [jl] ;
            X [jl] = 0.0 ;
            lv [u_slots [up]] = ujk ;
            if (ujk == 0.0) continue ;

            int jg = k1 + jl ;
            int jllen = cm [jg].l_len ;
            const int * restrict jl_rows = l_pool + cm [jg].l_list_off ;
            const double * restrict jlx  = lv     + cm [jg].l_slot ;
            for (int lp = 0 ; lp < jllen ; lp++)
                X [jl_rows [lp]] -= ujk * jlx [lp] ;
        }

        double ukk = X [kl] ;
        X [kl] = 0.0 ;
        double inv_u = 1.0 / ukk ;
        if (__builtin_expect (!(inv_u - inv_u == 0.0), 0)) bad = 1ULL ;
        lv [kg] = inv_u ;

        int llen = cm [kg].l_len ;
        const int * restrict l_rows = l_pool + cm [kg].l_list_off ;
        double * restrict lx        = lv     + cm [kg].l_slot ;
        for (int lp = 0 ; lp < llen ; lp++)
        {
            int rl = l_rows [lp] ;
            double v = X [rl] ;
            X [rl] = 0.0 ;
            lx [lp] = v * inv_u ;
        }
    }
    return bad ;
}

static uint64_t klu_jit_flat_lu_all (const KluJitState *st)
{
    uint64_t bad = 0ULL ;
    for (int u = 0 ; u < st->n_units ; u++)
        bad |= klu_jit_flat_lu_unit (st, u) ;
    return bad ;
}

/* -------------------------------------------------------------------------- */
/* Full Refresh of az_scale[], az_scaled[], & 128-Unit LU                     */
/* -------------------------------------------------------------------------- */

__attribute__((target("avx2")))
static uint64_t klu_jit_run_full_factor
(
    KluJitState *st,
    const int *Ai,
    const double *Az,
    const double *invRs
)
{
    int nz = st->nz_a ;
    if (!st->az_scale || !st->az_scaled || !st->lu_val || (!st->factor_all_fn && !st->has_flat_lu)) return 1ULL ;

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

    if (st->has_flat_lu)
        return klu_jit_flat_lu_all (st) ;
    return st->factor_all_fn (st->lu_val, st->az_scaled, st->col_scratch + 16) ;
}

/* -------------------------------------------------------------------------- */
/* L1i-Resident Flat-CSR SpTRSV over `st->lu_val[]` (when sptrsv > 1200 KB)   */
/* -------------------------------------------------------------------------- */

__attribute__((target("avx2,fma")))
static inline double flat_dot_seq
(
    const double * restrict X,
    const int32_t * restrict cols,
    const double * restrict vals,
    int deg,
    double acc
)
{
    if (deg >= 4)
    {
        double s0 = acc, s1 = 0.0 ;
        int m = 0 ;
        for ( ; m + 1 < deg ; m += 2)
        {
            s0 -= X [cols [m]]     * vals [m] ;
            s1 -= X [cols [m + 1]] * vals [m + 1] ;
        }
        if (m < deg)
            s0 -= X [cols [m]] * vals [m] ;
        return s0 + s1 ;
    }
    for (int m = 0 ; m < deg ; m++)
        acc -= X [cols [m]] * vals [m] ;
    return acc ;
}

__attribute__((target("avx2,fma")))
static inline double flat_dot_terms
(
    const double * restrict X,
    const CsrTerm * restrict terms,
    const double * restrict lv,
    int deg,
    double acc
)
{
    if (deg >= 4)
    {
        double s0 = acc, s1 = 0.0 ;
        int m = 0 ;
        for ( ; m + 1 < deg ; m += 2)
        {
            s0 -= X [terms [m].col]     * lv [terms [m].lu_slot] ;
            s1 -= X [terms [m + 1].col] * lv [terms [m + 1].lu_slot] ;
        }
        if (m < deg)
            s0 -= X [terms [m].col] * lv [terms [m].lu_slot] ;
        return s0 + s1 ;
    }
    for (int m = 0 ; m < deg ; m++)
        acc -= X [terms [m].col] * lv [terms [m].lu_slot] ;
    return acc ;
}

__attribute__((target("avx2,fma")))
static void klu_jit_flat_csr_sptrsv (const KluJitState *st, double * restrict X)
{
    const double * restrict lv      = st->lu_val ;
    const int * restrict R          = st->f_R ;
    const int * restrict off_rp     = st->f_off_rp ;
    const int * restrict off_slot   = st->f_off_slot ;
    const int32_t * restrict off_c  = st->f_off_col ;
    const int * restrict l_rp       = st->f_l_rp ;
    const CsrTerm * restrict l_csr  = st->f_l_csr ;
    const int * restrict u_rp       = st->f_u_rp ;
    const int * restrict u_slot     = st->f_u_slot ;
    const int32_t * restrict u_c    = st->f_u_col ;

    for (int b = st->nblocks - 1 ; b >= 0 ; )
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        if (nk == 1)
        {
            int b_lo = b ;
            while (b_lo > 0 && (R [b_lo] - R [b_lo - 1]) == 1)
                b_lo-- ;
            for (int r = k2 - 1 ; r >= R [b_lo] ; r--)
            {
                int o0 = off_rp [r], no = off_rp [r + 1] - o0 ;
                double s = (no > 0) ? flat_dot_seq (X, off_c + o0, lv + off_slot [r], no, X [r]) : X [r] ;
                X [r] = s * lv [r] ;
            }
            b = b_lo - 1 ;
            continue ;
        }

        for (int r = k1 ; r < k2 ; r++)
        {
            int o0 = off_rp [r], no = off_rp [r + 1] - o0 ;
            int l0 = l_rp [r],   nl = l_rp [r + 1] - l0 ;
            if (no + nl > 0)
            {
                double s = X [r] ;
                if (no > 0) s = flat_dot_seq   (X, off_c + o0, lv + off_slot [r], no, s) ;
                if (nl > 0) s = flat_dot_terms (X, l_csr + l0, lv, nl, s) ;
                X [r] = s ;
            }
        }

        for (int r = k2 - 1 ; r >= k1 ; r--)
        {
            int u0 = u_rp [r], nu = u_rp [r + 1] - u0 ;
            double s = (nu > 0) ? flat_dot_seq (X, u_c + u0, lv + u_slot [r], nu, X [r]) : X [r] ;
            X [r] = s * lv [r] ;
        }
        b-- ;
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
/* Dual-Accumulator Row Dot-Product Helper for `jit_sptrsv`                   */
/* -------------------------------------------------------------------------- */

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
    emit_vmovsd_ld (b, 0, xb, xd) ;
    if (deg <= 0) return ;

    if (deg >= 4)
    {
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
/* Emit Straight-Line Branchless LU Unit Function (`unit_fn[u]`)              */
/*   %rdi = lu_val, %rsi = az_scaled, %rdx = col_scratch + 16                 */
/* -------------------------------------------------------------------------- */

static void emit_lu_unit_cols_fn
(
    JitBuf *jb,
    const int *unit_cols,
    int n_unit_cols,
    const int *R,
    const int *block_of_col,
    const int *ref_blk_col,
    const int *ref_blk_p,
    const int *ref_blk_row,
    int use_pruning,
    const uint8_t *ever_nz,
    const JitColMeta *cols,
    const int *u_col_rows,
    const int *u_col_lu_slot,
    const int *row_pool,
    int *col_rows_tmp,
    int *col_a_az_idx,
    int *dst_slots_tmp,
    int *slot_upd_cnt,
    int8_t *slot_pin,
    long long *fma_reg_1w,
    long long *fma_mem_1w,
    long long *fma_mem_2w,
    long long *fma_mem_4w
)
{
    int layer_used_ymm = 0 ;
    JitAnchor az_anc = { GP_RSI, GP_RAX, 0, 0 } ;
    JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;

    emit_vxorpd_rr (jb, 1, 15, 15, 15) ;
    emit_vxorpd_rr (jb, 0, 14, 14, 14) ;
    emit_vmovsd_ld (jb, 13, GP_RDI, -64) ;

    for (int idx = 0 ; idx < n_unit_cols && !jb->oom ; idx++)
    {
        int kg = unit_cols [idx] ;
        int col_az_cnt = 0 ;
        for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
        {
            int az_idx = ref_blk_p [p] ;
            if (!use_pruning || ever_nz [az_idx]) col_az_cnt++ ;
        }
        int allow_az_shift = (col_az_cnt >= 3) ? 1 : 0 ;

            int b  = block_of_col [kg] ;
            int k1 = R [b] ;
            int kl = kg - k1 ;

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
                if (!use_pruning || ever_nz [az_idx])
                {
                    int sl = bsearch_int (col_rows_tmp, total_slots, ref_blk_row [p]) ;
                    if (sl >= 0) col_a_az_idx [sl] = az_idx ;
                }
            }

            if (total_slots <= 11)
            {
                for (int s = 0 ; s < total_slots ; s++)
                {
                    int reg = 2 + s ;
                    int az_idx = col_a_az_idx [s] ;
                    if (az_idx >= 0)
                    {
                        int sb ; int32_t sd ;
                        anchor_resolve (jb, &az_anc, az_idx * 8, allow_az_shift, &sb, &sd) ;
                        emit_vmovsd_ld (jb, reg, sb, sd) ;
                    }
                    else
                    {
                        emit_vxorpd_rr (jb, 0, reg, reg, reg) ;
                    }
                }

                for (int up = 0 ; up < ulen ; up++)
                {
                    int reg_u = 2 + up ;
                    int jg    = k1 + u_rows [up] ;
                    int ub ; int32_t ud ;
                    anchor_resolve (jb, &lu_anc, u_slots [up] * 8, 0, &ub, &ud) ;
                    emit_vmovsd_st (jb, ub, ud, reg_u) ;

                    int jl_len  = cols [jg].l_len ;
                    int jl_slot = cols [jg].l_slot ;
                    const int *jl_rows = row_pool + cols [jg].l_list_off ;
                    int n_hits = 0, slo = up + 1 ;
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
                            anchor_resolve (jb, &lu_anc, (jl_slot + lp) * 8, allow_l_shift, &lb, &ld) ;
                            emit_vfnmadd231sd_mem (jb, 2 + dst_s, reg_u, lb, ld) ;
                            (*fma_reg_1w)++ ;
                        }
                    }
                }

                int reg_diag = 2 + ulen ;
                emit_vdivsd_rr (jb, 0, 13, reg_diag) ;
                emit_vsubsd_rr (jb, 1, 0, 0) ;
                emit_vorpd_rr  (jb, 0, 14, 14, 1) ;
                emit_vmovsd_st (jb, GP_RDI, kg * 8, 0) ;

                int l_base_slot = cols [kg].l_slot ;
                int allow_l_out = (llen >= 3) ? 1 : 0 ;
                for (int lp = 0 ; lp < llen ; lp++)
                {
                    emit_vmulsd_rr (jb, 1, 0, 2 + ulen + 1 + lp) ;
                    int lb ; int32_t ld ;
                    anchor_resolve (jb, &lu_anc, (l_base_slot + lp) * 8, allow_l_out, &lb, &ld) ;
                    emit_vmovsd_st (jb, lb, ld, 1) ;
                }
            }
            else
            {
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

                for (int s = 0 ; s < total_slots ; s++)
                {
                    int pr = slot_pin [s] ;
                    if (pr >= 0)
                    {
                        int az_idx = col_a_az_idx [s] ;
                        if (az_idx >= 0)
                        {
                            int sb ; int32_t sd ;
                            anchor_resolve (jb, &az_anc, az_idx * 8, allow_az_shift, &sb, &sd) ;
                            emit_vmovsd_ld (jb, pr, sb, sd) ;
                        }
                        else
                        {
                            emit_vxorpd_rr (jb, 0, pr, pr, pr) ;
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
                        emit_vmovupd_st (jb, 1, GP_RDX, (s - 16) * 8, 15) ;
                        layer_used_ymm = 1 ;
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
                                anchor_resolve (jb, &az_anc, az_idx * 8, allow_az_shift, &sb, &sd) ;
                                emit_vmovsd_ld (jb, 0, sb, sd) ;
                                emit_vmovsd_st (jb, GP_RDX, (s - 16) * 8, 0) ;
                            }
                            else
                            {
                                emit_vmovsd_st (jb, GP_RDX, (s - 16) * 8, 15) ;
                            }
                        }
                        s++ ;
                    }
                }

                for (int up = 0 ; up < ulen ; up++)
                {
                    int pr_u = slot_pin [up] ;
                    int ub ; int32_t ud ;
                    anchor_resolve (jb, &lu_anc, u_slots [up] * 8, 0, &ub, &ud) ;

                    int jg = k1 + u_rows [up] ;
                    int jl_len = cols [jg].l_len ;
                    if (jl_len <= 0)
                    {
                        if (pr_u >= 0)
                            emit_vmovsd_st (jb, ub, ud, pr_u) ;
                        else
                        {
                            emit_vmovsd_ld (jb, 0, GP_RDX, (up - 16) * 8) ;
                            emit_vmovsd_st (jb, ub, ud, 0) ;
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
                        emit_vmovsd_st (jb, ub, ud, pr_u) ;
                        if (has_4w)      { emit_vbroadcastsd_rr (jb, 0, pr_u) ; layer_used_ymm = 1 ; }
                        else if (has_2w) { emit_vmovddup_rr (jb, 0, pr_u) ; }
                    }
                    else
                    {
                        if (has_4w)      { emit_vbroadcastsd_ld (jb, 0, GP_RDX, (up - 16) * 8) ; layer_used_ymm = 1 ; }
                        else if (has_2w) { emit_vmovddup_ld     (jb, 0, GP_RDX, (up - 16) * 8) ; }
                        else             { emit_vmovsd_ld       (jb, 0, GP_RDX, (up - 16) * 8) ; }
                        emit_vmovsd_st (jb, ub, ud, 0) ;
                    }
                    int u_scalar_reg = (pr_u >= 0 && !has_4w && !has_2w) ? pr_u : 0 ;
                    int allow_l_shift = (n_l_insns >= 3) ? 1 : 0 ;

                    for (int lp = 0 ; lp < jl_len ; )
                    {
                        int d0 = dst_slots_tmp [lp] ;
                        if (d0 < 0) { lp++ ; continue ; }
                        int lbreg ; int32_t ldisp ;
                        anchor_resolve (jb, &lu_anc, (jl_slot + lp) * 8, allow_l_shift, &lbreg, &ldisp) ;

                        int pr_dst = slot_pin [d0] ;
                        if (pr_dst >= 0)
                        {
                            emit_vfnmadd231sd_mem (jb, pr_dst, u_scalar_reg, lbreg, ldisp) ;
                            (*fma_reg_1w)++ ;
                            lp++ ;
                            continue ;
                        }

                        int32_t ddisp = (d0 - 16) * 8 ;
                        if (lp + 3 < jl_len && dst_slots_tmp [lp + 3] == d0 + 3 &&
                            slot_pin [d0 + 1] < 0 && slot_pin [d0 + 2] < 0 && slot_pin [d0 + 3] < 0)
                        {
                            emit_vmovupd_ld       (jb, 1, 1, lbreg, ldisp) ;
                            emit_vfnmadd213pd_mem (jb, 1, 1, 0, GP_RDX, ddisp) ;
                            emit_vmovupd_st       (jb, 1, GP_RDX, ddisp, 1) ;
                            (*fma_mem_4w)++ ;
                            lp += 4 ;
                        }
                        else if (lp + 1 < jl_len && dst_slots_tmp [lp + 1] == d0 + 1 &&
                                 slot_pin [d0 + 1] < 0)
                        {
                            emit_vmovupd_ld       (jb, 0, 1, lbreg, ldisp) ;
                            emit_vfnmadd213pd_mem (jb, 0, 1, 0, GP_RDX, ddisp) ;
                            emit_vmovupd_st       (jb, 0, GP_RDX, ddisp, 1) ;
                            (*fma_mem_2w)++ ;
                            lp += 2 ;
                        }
                        else
                        {
                            emit_vmovsd_ld        (jb, 1, lbreg, ldisp) ;
                            emit_vfnmadd213sd_mem (jb, 1, u_scalar_reg, GP_RDX, ddisp) ;
                            emit_vmovsd_st        (jb, GP_RDX, ddisp, 1) ;
                            (*fma_mem_1w)++ ;
                            lp++ ;
                        }
                    }
                }

                emit_vdivsd_rr (jb, 0, 13, 3) ;
                emit_vsubsd_rr (jb, 1, 0, 0) ;
                emit_vorpd_rr  (jb, 0, 14, 14, 1) ;
                emit_vmovsd_st (jb, GP_RDI, kg * 8, 0) ;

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
                if (need_bcast4)      { emit_vbroadcastsd_rr (jb, 0, 0) ; layer_used_ymm = 1 ; }
                else if (need_bcast2) { emit_vmovddup_rr (jb, 0, 0) ; }

                int allow_l_out = (n_l_stores >= 3) ? 1 : 0 ;
                for (int lp = 0 ; lp < llen ; )
                {
                    int s = ulen + 1 + lp ;
                    int lbreg ; int32_t ldisp ;
                    anchor_resolve (jb, &lu_anc, (l_base_slot + lp) * 8, allow_l_out, &lbreg, &ldisp) ;
                    int pr = slot_pin [s] ;
                    if (pr >= 0)
                    {
                        emit_vmulsd_rr (jb, 1, 0, pr) ;
                        emit_vmovsd_st (jb, lbreg, ldisp, 1) ;
                        lp++ ;
                    }
                    else if (lp + 3 < llen && slot_pin [s + 1] < 0 && slot_pin [s + 2] < 0 && slot_pin [s + 3] < 0)
                    {
                        emit_vmulpd_mem (jb, 1, 1, 0, GP_RDX, (s - 16) * 8) ;
                        emit_vmovupd_st (jb, 1, lbreg, ldisp, 1) ;
                        lp += 4 ;
                    }
                    else if (lp + 1 < llen && slot_pin [s + 1] < 0)
                    {
                        emit_vmulpd_mem (jb, 0, 1, 0, GP_RDX, (s - 16) * 8) ;
                        emit_vmovupd_st (jb, 0, lbreg, ldisp, 1) ;
                        lp += 2 ;
                    }
                    else
                    {
                        emit_vmulsd_mem (jb, 1, 0, GP_RDX, (s - 16) * 8) ;
                        emit_vmovsd_st  (jb, lbreg, ldisp, 1) ;
                        lp++ ;
                    }
                }
            }
    }

    emit_vmovq_rax_xmm (jb, 14) ;
    if (layer_used_ymm) emit_vzeroupper (jb) ;
    emit_ret (jb) ;
}

static void slice_cols_by_weight
(
    const int *cols_arr,
    int n_cols,
    const long long *col_flops,
    long long base_w,
    int n_slices,
    int *slice_off /* [n_slices + 1] */
)
{
    slice_off [0] = 0 ;
    if (n_slices <= 0 || n_cols <= 0) return ;
    if (n_slices >= n_cols)
    {
        for (int s = 0 ; s < n_cols ; s++) slice_off [s] = s ;
        for (int s = n_cols ; s <= n_slices ; s++) slice_off [s] = n_cols ;
        return ;
    }
    long long tot_w = 0 ;
    for (int i = 0 ; i < n_cols ; i++)
        tot_w += col_flops [cols_arr [i]] + base_w ;

    int cur = 0 ;
    long long rem_w = tot_w ;
    for (int s = 0 ; s < n_slices - 1 ; s++)
    {
        int rem_s = n_slices - s ;
        int max_end = n_cols - (rem_s - 1) ;
        long long target = rem_w / rem_s ;
        if (target < 1) target = 1 ;
        long long acc = 0 ;
        int end = cur ;
        while (end < max_end)
        {
            long long w = col_flops [cols_arr [end]] + base_w ;
            if (end > cur && acc + (w >> 1) >= target) break ;
            acc += w ;
            end++ ;
        }
        if (end <= cur) end = cur + 1 ;
        slice_off [s + 1] = end ;
        rem_w -= acc ;
        if (rem_w < 0) rem_w = 0 ;
        cur = end ;
    }
    slice_off [n_slices] = n_cols ;
}

/* -------------------------------------------------------------------------- */
/* Core Matrix Compiler: Layer0/Layer1 Split + Transitive-Reduced DAG + SpTRSV*/
/* -------------------------------------------------------------------------- */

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
    int use_pruning = (st->recompile_cnt < 6) ;
    /* Never prune 1x1 singleton diagonal entries so direct singleton C-invert always has its az_idx */
    for (int b = 0 ; b < nblocks ; b++)
    {
        if (R [b + 1] - R [b] == 1)
        {
            int kg = R [b] ;
            for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                st->ever_nz [ref_blk_p [p]] = 1 ;
        }
    }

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
    int n_singletons = 0 ;
    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 == 1) n_singletons++ ;
        else if (k2 - k1 > 1)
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
    int *u_col_rows        = (int *) malloc (u_cap * sizeof (int)) ;
    int *u_col_lu_slot     = (int *) malloc (u_cap * sizeof (int)) ;
    int *u_sync_act_idx    = (int *) malloc (u_cap * sizeof (int)) ;
    long long *col_flops   = (long long *) calloc ((size_t) n, sizeof (long long)) ;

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
        !u_col_rows || !u_col_lu_slot || !u_sync_act_idx || !col_flops ||
        !off_sync || !blk_u_sync_off || !blk_l_sync_off || !blk_u_sync || !blk_l_sync ||
        !tmp_pairs || !row_act || !touch_list ||
        Numeric->ref_poff != Numeric->nzoff || Offp [n] != Numeric->nzoff)
    {
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        free (tmp_pairs) ; free (row_act) ; free (touch_list) ;
        st->uncompilable = 1 ;
        return 0 ;
    }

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
        if (nk == 1)
        {
            if (ref_blk_col [k1 + 1] - ref_blk_col [k1] != 1)
            {
                /* Structurally empty singleton -> let standard KLU handle singularity */
                free (z_guard) ; free (cols) ; free (row_pool) ;
                free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
                free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
                free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
                free (blk_u_sync) ; free (blk_l_sync) ;
                free (tmp_pairs) ; free (row_act) ; free (touch_list) ;
                st->uncompilable = 1 ;
                return 0 ;
            }
            continue ;
        }
        if (nk <= 0) continue ;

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
            long long my_fl = 0 ;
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
                    my_fl += jl_len ;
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
            u_act_total    += u_act ;
            col_flops [kg]  = my_fl ;
            act_flops      += my_fl ;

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

    long long est_bytes = act_flops * 7LL + act_lu_nnz * 14LL + (long long) n * 48LL ;
    if (est_bytes > (long long) KLU_JIT_MAX_CODE_BYTES ||
        (cur_lu_slot + (size_t) off_act_total + (size_t) u_act_total) > (size_t) 200000000u)
    {
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_col_rows) ; free (off_col_az) ; free (off_col_opos) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        st->uncompilable = 1 ;
        return 0 ;
    }

    /* ---------------------------------------------------------------------- */
    /* 2B. Build CSR Row Lists & Assign Sequential Row-Major Slots for Off/U  */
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
        free (u_col_rows) ; free (u_col_lu_slot) ; free (u_sync_act_idx) ; free (col_flops) ;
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
    /* 3. Non-Interleaved 128-Unit Partitioning + Precomputed 128-Bit DAG     */
    /*    Band 0: Passive-Linear DAG Prefix | Band 1: Flop-Balanced Nonlinear */
    /*    Leaf Units: Passive Singletons, NL Singletons, Dedicated Off Copies */
    /* ---------------------------------------------------------------------- */
    const unsigned char *km_nl_az = klu_jit_find_nl_az (Numeric, nz_a) ;
    const uint8_t *warm_nl_az     = st->warmup_nl_az ;

    int *block_of_col   = (int *) malloc ((size_t) n * sizeof (int)) ;
    uint8_t *col_layer  = (uint8_t *) calloc ((size_t) n, 1) ;
    int *col_to_unit    = (int *) malloc ((size_t) n * sizeof (int)) ;
    int *layer0_cols    = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;
    int *layer1_cols    = (int *) malloc ((size_t) (n + 1) * sizeof (int)) ;
    uint8_t *unit_of_az = (uint8_t *) malloc ((size_t) nz_a) ;
    KluAzDirectPair *sing_lin_list = (KluAzDirectPair *) malloc ((size_t) (n_singletons + 1) * sizeof (KluAzDirectPair)) ;
    KluAzDirectPair *sing_nl_list  = (KluAzDirectPair *) malloc ((size_t) (n_singletons + 1) * sizeof (KluAzDirectPair)) ;

    if (!block_of_col || !col_layer || !col_to_unit || !layer0_cols || !layer1_cols ||
        !unit_of_az || !sing_lin_list || !sing_nl_list)
    {
        free (block_of_col) ; free (col_layer) ; free (col_to_unit) ;
        free (layer0_cols) ; free (layer1_cols) ; free (unit_of_az) ;
        free (sing_lin_list) ; free (sing_nl_list) ;
        free (off_rp) ; free (l_rp) ; free (u_rp) ;
        free (off_csr) ; free (l_csr) ; free (u_csr) ;
        free (off_col_az) ; free (off_col_lu_slot) ;
        free (u_col_rows) ; free (u_col_lu_slot) ; free (col_flops) ;
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }

    memset (unit_of_az, 0xFF, (size_t) nz_a) ;
    for (int k = 0 ; k < n ; k++) col_to_unit [k] = -1 ;

    int n_layer0 = 0, n_layer1 = 0, n_sing_lin = 0, n_sing_nl = 0 ;
    long long l0_flops = 0, l1_flops = 0 ;

    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;
        for (int k = k1 ; k < k2 ; k++) block_of_col [k] = b ;

        if (nk == 1)
        {
            int az_idx = ref_blk_p [ref_blk_col [k1]] ;
            int is_nl = (km_nl_az != NULL) ? (int) km_nl_az [az_idx]
                      : ((warm_nl_az != NULL) ? (int) warm_nl_az [az_idx] : 1) ;
            if (!is_nl)
            {
                sing_lin_list [n_sing_lin].az_idx = az_idx ;
                sing_lin_list [n_sing_lin].target = k1 ;
                n_sing_lin++ ;
            }
            else
            {
                sing_nl_list [n_sing_nl].az_idx = az_idx ;
                sing_nl_list [n_sing_nl].target = k1 ;
                n_sing_nl++ ;
            }
            continue ;
        }

        for (int kg = k1 ; kg < k2 ; kg++)
        {
            int is_nl = 0 ;
            if (km_nl_az != NULL)
            {
                for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                {
                    int az_idx = ref_blk_p [p] ;
                    if ((!use_pruning || st->ever_nz [az_idx]) && km_nl_az [az_idx])
                    { is_nl = 1 ; break ; }
                }
            }
            else if (warm_nl_az != NULL)
            {
                for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
                {
                    int az_idx = ref_blk_p [p] ;
                    if ((!use_pruning || st->ever_nz [az_idx]) && warm_nl_az [az_idx])
                    { is_nl = 1 ; break ; }
                }
            }
            else
            {
                is_nl = 1 ;
            }

            if (!is_nl)
            {
                const int *u_rows = u_col_rows + cols [kg].u_col_off ;
                int ulen = cols [kg].u_len ;
                for (int up = 0 ; up < ulen ; up++)
                {
                    int jg = k1 + u_rows [up] ;
                    if (cols [jg].l_len > 0 && col_layer [jg] == 1)
                    { is_nl = 1 ; break ; }
                }
            }

            col_layer [kg] = (uint8_t) is_nl ;
            if (is_nl == 0)
            {
                layer0_cols [n_layer0++] = kg ;
                l0_flops += col_flops [kg] ;
            }
            else
            {
                layer1_cols [n_layer1++] = kg ;
                l1_flops += col_flops [kg] ;
            }
        }
    }

    int reserve_leaf = (n_sing_lin > 0 ? 1 : 0)
                     + (n_sing_nl  > 0 ? 1 : 0)
                     + (off_act_total > 0 ? 1 : 0) ;
    int avail_lu = KLU_JIT_MAX_UNITS - reserve_leaf ;
    int n_u0 = 0, n_u1 = 0 ;

    if (n_layer0 > 0 && n_layer1 > 0)
    {
        long long w0 = l0_flops + 8LL * n_layer0 ;
        long long w1 = l1_flops + 12LL * n_layer1 ;
        int est0 = (int) ((w0 * avail_lu + (w0 + w1) / 2) / (w0 + w1)) ;
        if (est0 < 1) est0 = 1 ;
        if (est0 > 32) est0 = 32 ;
        if (est0 > n_layer0) est0 = n_layer0 ;
        if (avail_lu - est0 > n_layer1)
            est0 = (n_layer0 < (avail_lu - n_layer1)) ? n_layer0 : (avail_lu - n_layer1) ;
        if (est0 >= avail_lu) est0 = avail_lu - 1 ;
        n_u0 = est0 ;
        n_u1 = (n_layer1 < (avail_lu - n_u0)) ? n_layer1 : (avail_lu - n_u0) ;
    }
    else if (n_layer0 > 0)
    {
        n_u0 = (n_layer0 < avail_lu) ? n_layer0 : avail_lu ;
    }
    else if (n_layer1 > 0)
    {
        n_u1 = (n_layer1 < avail_lu) ? n_layer1 : avail_lu ;
    }

    int u0_slice [KLU_JIT_MAX_UNITS + 1] ;
    int u1_slice [KLU_JIT_MAX_UNITS + 1] ;
    slice_cols_by_weight (layer0_cols, n_layer0, col_flops, 8LL,  n_u0, u0_slice) ;
    slice_cols_by_weight (layer1_cols, n_layer1, col_flops, 12LL, n_u1, u1_slice) ;

    int n_units    = 0 ;
    int u_sing_lin = -1, u_sing_nl = -1, u_off = -1 ;
    uint64_t l0_mask_lo = 0ULL, l0_mask_hi = 0ULL ;

    if (n_sing_lin > 0)
    {
        u_sing_lin = n_units++ ;
        if (u_sing_lin < 64) l0_mask_lo |= (1ULL << u_sing_lin) ;
        else                 l0_mask_hi |= (1ULL << (u_sing_lin - 64)) ;
        for (int i = 0 ; i < n_sing_lin ; i++)
            unit_of_az [sing_lin_list [i].az_idx] = (uint8_t) u_sing_lin ;
    }

    int u_l0_base = n_units ;
    for (int s = 0 ; s < n_u0 ; s++)
    {
        int u = n_units++ ;
        if (u < 64) l0_mask_lo |= (1ULL << u) ;
        else        l0_mask_hi |= (1ULL << (u - 64)) ;
        for (int idx = u0_slice [s] ; idx < u0_slice [s + 1] ; idx++)
            col_to_unit [layer0_cols [idx]] = u ;
    }
    int n_l0_units = n_units ;

    int u_l1_base = n_units ;
    for (int s = 0 ; s < n_u1 ; s++)
    {
        int u = n_units++ ;
        for (int idx = u1_slice [s] ; idx < u1_slice [s + 1] ; idx++)
            col_to_unit [layer1_cols [idx]] = u ;
    }

    if (n_sing_nl > 0)
    {
        u_sing_nl = n_units++ ;
        for (int i = 0 ; i < n_sing_nl ; i++)
            unit_of_az [sing_nl_list [i].az_idx] = (uint8_t) u_sing_nl ;
    }
    if (off_act_total > 0)
    {
        u_off = n_units++ ;
        for (int i = 0 ; i < off_act_total ; i++)
            unit_of_az [off_col_az [i]] = (uint8_t) u_off ;
    }

    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 <= 1) continue ;
        for (int kg = k1 ; kg < k2 ; kg++)
        {
            uint8_t u = (uint8_t) col_to_unit [kg] ;
            for (int p = ref_blk_col [kg] ; p < ref_blk_col [kg + 1] ; p++)
            {
                int az_idx = ref_blk_p [p] ;
                if (!use_pruning || st->ever_nz [az_idx])
                    unit_of_az [az_idx] = u ;
            }
        }
    }

    /* Precompute exact 128-bit transitive closure across all n_units! */
    memset (st->dep_mask, 0, sizeof (st->dep_mask)) ;
    for (int u = 0 ; u < n_units ; u++)
    {
        st->dep_mask [u].lo = (u < 64)  ? (1ULL << u) : 0ULL ;
        st->dep_mask [u].hi = (u >= 64) ? (1ULL << (u - 64)) : 0ULL ;
    }
    for (int b = 0 ; b < nblocks ; b++)
    {
        int k1 = R [b], k2 = R [b + 1] ;
        if (k2 - k1 <= 1) continue ;
        for (int kg = k1 ; kg < k2 ; kg++)
        {
            int u = col_to_unit [kg] ;
            const int *u_rows = u_col_rows + cols [kg].u_col_off ;
            int ulen = cols [kg].u_len ;
            for (int up = 0 ; up < ulen ; up++)
            {
                int jg = k1 + u_rows [up] ;
                if (cols [jg].l_len <= 0) continue ;
                int uj = col_to_unit [jg] ;
                if (uj >= 0 && uj < u)
                {
                    if (u < 64) st->dep_mask [uj].lo |= (1ULL << u) ;
                    else        st->dep_mask [uj].hi |= (1ULL << (u - 64)) ;
                }
            }
        }
    }
    for (int u = u_l1_base + n_u1 - 1 ; u >= 0 ; u--)
    {
        uint64_t mlo = st->dep_mask [u].lo, mhi = st->dep_mask [u].hi ;
        for (int v = u + 1 ; v < u_l1_base + n_u1 ; v++)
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

    free (col_layer) ; free (col_to_unit) ; free (col_flops) ;

    /* ---------------------------------------------------------------------- */
    /* 4. Emit 128 Straight-Line Branchless `unit_fn[u]` (or L1i Flat-LU)     */
    /* ---------------------------------------------------------------------- */
    size_t est_lu_bytes = (size_t) act_flops * 7u
                        + ((size_t) off_act_total + pool_len + (size_t) u_act_total) * 8u
                        + (size_t) n * 24u ;
    int use_flat_lu = (est_lu_bytes > g_jit_flat_lu_b) ? 1 : 0 ;

    JitBuf jb ;
    jb_init (&jb, use_flat_lu ? 4096 : (size_t) (est_bytes > 65536 ? est_bytes : 65536)) ;

    size_t unit_code_off [KLU_JIT_MAX_UNITS] ;
    memset (unit_code_off, 0, sizeof (unit_code_off)) ;
    int *col_rows_tmp  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int *col_a_az_idx  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int *dst_slots_tmp = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int *slot_upd_cnt  = (int *) malloc ((size_t) (max_nk + 16) * sizeof (int)) ;
    int8_t *slot_pin   = (int8_t *) malloc ((size_t) (max_nk + 16)) ;
    CsrTerm *row_buf   = (CsrTerm *) malloc ((size_t) (n + 16) * sizeof (CsrTerm)) ;

    if (jb.oom || n_units <= 0 || !col_rows_tmp || !col_a_az_idx || !dst_slots_tmp ||
        !slot_upd_cnt || !slot_pin || !row_buf)
    {
        jb_free (&jb) ;
        free (col_rows_tmp) ; free (col_a_az_idx) ; free (dst_slots_tmp) ;
        free (slot_upd_cnt) ; free (slot_pin) ; free (row_buf) ;
        free (block_of_col) ; free (layer0_cols) ; free (layer1_cols) ;
        free (unit_of_az) ; free (sing_lin_list) ; free (sing_nl_list) ;
        free (off_col_az) ; free (off_col_lu_slot) ;
        free (off_rp) ; free (l_rp) ; free (u_rp) ;
        free (off_csr) ; free (l_csr) ; free (u_csr) ;
        free (u_col_rows) ; free (u_col_lu_slot) ;
        free (z_guard) ; free (cols) ; free (row_pool) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }

    int *f_az_p          = NULL ;
    KluSyncPair *f_az_s  = NULL ;
    int *f_unit_cols     = NULL ;
    KluAzDirectPair *f_off_pairs = NULL ;
    uint8_t f_unit_kind [KLU_JIT_MAX_UNITS] ;
    int f_unit_off [KLU_JIT_MAX_UNITS + 1] ;
    memset (f_unit_kind, 0, sizeof (f_unit_kind)) ;
    memset (f_unit_off, 0, sizeof (f_unit_off)) ;

    if (use_flat_lu)
    {
        f_az_p      = (int *) calloc ((size_t) (n + 1), sizeof (int)) ;
        f_az_s      = (KluSyncPair *) malloc ((size_t) (nz_a + 1) * sizeof (KluSyncPair)) ;
        f_unit_cols = (int *) malloc ((size_t) (n_layer0 + n_layer1 + 1) * sizeof (int)) ;
        f_off_pairs = (KluAzDirectPair *) malloc ((size_t) (off_act_total + 1) * sizeof (KluAzDirectPair)) ;
        if (!f_az_p || !f_az_s || !f_unit_cols || !f_off_pairs)
        {
            free (f_az_p) ; free (f_az_s) ; free (f_unit_cols) ; free (f_off_pairs) ;
            f_az_p = f_unit_cols = NULL ;
            f_az_s = NULL ; f_off_pairs = NULL ;
            use_flat_lu = 0 ;
        }
        else
        {
            int cur_az = 0 ;
            for (int k = 0 ; k < n ; k++)
            {
                f_az_p [k] = cur_az ;
                int b = block_of_col [k], k1 = R [b], nk = R [b + 1] - k1 ;
                if (nk <= 1) continue ;
                int kl = k - k1, ulen = cols [k].u_len, llen = cols [k].l_len ;
                int total_slots = ulen + 1 + llen ;
                const int *ur = u_col_rows + cols [k].u_col_off ;
                const int *lr = row_pool   + cols [k].l_list_off ;
                for (int s = 0 ; s < ulen ; s++) col_rows_tmp [s] = ur [s] ;
                col_rows_tmp [ulen] = kl ;
                for (int s = 0 ; s < llen ; s++) col_rows_tmp [ulen + 1 + s] = lr [s] ;
                for (int p = ref_blk_col [k] ; p < ref_blk_col [k + 1] ; p++)
                {
                    int az_idx = ref_blk_p [p] ;
                    if (!use_pruning || st->ever_nz [az_idx])
                    {
                        int rl = ref_blk_row [p] ;
                        if (bsearch_int (col_rows_tmp, total_slots, rl) >= 0)
                        {
                            f_az_s [cur_az].orig_pos = rl ;
                            f_az_s [cur_az].lu_slot  = az_idx ;
                            cur_az++ ;
                        }
                    }
                }
            }
            f_az_p [n] = cur_az ;
            for (int i = 0 ; i < off_act_total ; i++)
            {
                f_off_pairs [i].az_idx = off_col_az      [i] ;
                f_off_pairs [i].target = off_col_lu_slot [i] ;
            }
            int ucur = 0 ;
            for (int u = 0 ; u < n_units ; u++)
            {
                f_unit_off [u] = ucur ;
                if (u == u_sing_lin)      f_unit_kind [u] = 1 ;
                else if (u == u_sing_nl)  f_unit_kind [u] = 2 ;
                else if (u == u_off)      f_unit_kind [u] = 3 ;
                else if (u >= u_l0_base && u < u_l0_base + n_u0)
                {
                    f_unit_kind [u] = 0 ;
                    int s = u - u_l0_base, len = u0_slice [s + 1] - u0_slice [s] ;
                    memcpy (f_unit_cols + ucur, layer0_cols + u0_slice [s], (size_t) len * sizeof (int)) ;
                    ucur += len ;
                }
                else
                {
                    f_unit_kind [u] = 0 ;
                    int s = u - u_l1_base, len = u1_slice [s + 1] - u1_slice [s] ;
                    memcpy (f_unit_cols + ucur, layer1_cols + u1_slice [s], (size_t) len * sizeof (int)) ;
                    ucur += len ;
                }
            }
            f_unit_off [n_units] = ucur ;
        }
    }

    long long fma_reg_1w = 0, fma_mem_1w = 0, fma_mem_2w = 0, fma_mem_4w = 0 ;
    size_t l0_bytes = 0, l1_bytes = 0, factor_all_off = 0 ;

    if (!use_flat_lu)
    {
        for (int u = 0 ; u < n_units && !jb.oom ; u++)
        {
            jb_align64 (&jb) ;
            unit_code_off [u] = jb.len ;
            size_t u_start = jb.len ;

            if (u == u_sing_lin || u == u_sing_nl)
            {
                const KluAzDirectPair *slist = (u == u_sing_lin) ? sing_lin_list : sing_nl_list ;
                int nsing = (u == u_sing_lin) ? n_sing_lin : n_sing_nl ;
                JitAnchor az_anc = { GP_RSI, GP_RAX, 0, 0 } ;
                JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;
                emit_vxorpd_rr (&jb, 0, 14, 14, 14) ;
                emit_vmovsd_ld (&jb, 13, GP_RDI, -64) ;
                for (int i = 0 ; i < nsing && !jb.oom ; i++)
                {
                    int sb, db ; int32_t sd, dd ;
                    anchor_resolve (&jb, &az_anc, slist [i].az_idx * 8, 1, &sb, &sd) ;
                    emit_vmovsd_ld (&jb, 0, sb, sd) ;
                    emit_vdivsd_rr (&jb, 0, 13, 0) ;
                    emit_vsubsd_rr (&jb, 1, 0, 0) ;
                    emit_vorpd_rr  (&jb, 0, 14, 14, 1) ;
                    anchor_resolve (&jb, &lu_anc, slist [i].target * 8, 1, &db, &dd) ;
                    emit_vmovsd_st (&jb, db, dd, 0) ;
                }
                emit_vmovq_rax_xmm (&jb, 14) ;
                emit_ret (&jb) ;
            }
            else if (u == u_off)
            {
                JitAnchor az_anc = { GP_RSI, GP_RAX, 0, 0 } ;
                JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;
                for (int i = 0 ; i < off_act_total && !jb.oom ; i++)
                {
                    int sb, db ; int32_t sd, dd ;
                    anchor_resolve (&jb, &az_anc, off_col_az      [i] * 8, 1, &sb, &sd) ;
                    emit_vmovsd_ld (&jb, 0, sb, sd) ;
                    anchor_resolve (&jb, &lu_anc, off_col_lu_slot [i] * 8, 1, &db, &dd) ;
                    emit_vmovsd_st (&jb, db, dd, 0) ;
                }
                jb_put (&jb, 0x31) ; jb_put (&jb, 0xC0) ; /* xor %eax, %eax */
                emit_ret (&jb) ;
            }
            else if (u >= u_l0_base && u < u_l0_base + n_u0)
            {
                int s = u - u_l0_base ;
                emit_lu_unit_cols_fn (&jb, layer0_cols + u0_slice [s], u0_slice [s + 1] - u0_slice [s],
                                      R, block_of_col, ref_blk_col, ref_blk_p, ref_blk_row,
                                      use_pruning, st->ever_nz, cols, u_col_rows, u_col_lu_slot, row_pool,
                                      col_rows_tmp, col_a_az_idx, dst_slots_tmp, slot_upd_cnt, slot_pin,
                                      &fma_reg_1w, &fma_mem_1w, &fma_mem_2w, &fma_mem_4w) ;
            }
            else
            {
                int s = u - u_l1_base ;
                emit_lu_unit_cols_fn (&jb, layer1_cols + u1_slice [s], u1_slice [s + 1] - u1_slice [s],
                                      R, block_of_col, ref_blk_col, ref_blk_p, ref_blk_row,
                                      use_pruning, st->ever_nz, cols, u_col_rows, u_col_lu_slot, row_pool,
                                      col_rows_tmp, col_a_az_idx, dst_slots_tmp, slot_upd_cnt, slot_pin,
                                      &fma_reg_1w, &fma_mem_1w, &fma_mem_2w, &fma_mem_4w) ;
            }

            if (u < n_l0_units) l0_bytes += (jb.len - u_start) ;
            else                l1_bytes += (jb.len - u_start) ;
        }

        free (sing_lin_list) ; sing_lin_list = NULL ;
        free (sing_nl_list) ;  sing_nl_list  = NULL ;

        /* Emit factor_all_fn(lu_val [rdi], az_scaled [rsi], col_scratch_p16 [rdx]) */
        jb_align64 (&jb) ;
        factor_all_off = jb.len ;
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
    }

    free (off_col_az) ; free (off_col_lu_slot) ;

    /* ---------------------------------------------------------------------- */
    /* 5. Emit Row-Major CSR `jit_sptrsv` (or L1i Flat-CSR if > 1,200 KB)     */
    /* ---------------------------------------------------------------------- */
    size_t est_sptrsv_bytes = ((size_t) off_act_total + pool_len + (size_t) u_act_total) * 15u
                            + (size_t) n * 24u ;
    int use_flat_sptrsv = (use_flat_lu || est_sptrsv_bytes > g_jit_flat_slv_b) ? 1 : 0 ;

    int *f_R        = NULL ;
    int *f_off_slot = NULL ;
    int32_t *f_off_col = NULL ;
    int *f_u_slot   = NULL ;
    int32_t *f_u_col   = NULL ;

    if (use_flat_sptrsv)
    {
        f_R        = (int *) malloc ((size_t) (nblocks + 1) * sizeof (int)) ;
        f_off_slot = (int *) calloc ((size_t) n, sizeof (int)) ;
        f_off_col  = (int32_t *) malloc ((size_t) (off_act_total + 1) * sizeof (int32_t)) ;
        f_u_slot   = (int *) calloc ((size_t) n, sizeof (int)) ;
        f_u_col    = (int32_t *) malloc ((size_t) (u_act_total + 1) * sizeof (int32_t)) ;
        if (!f_R || !f_off_slot || !f_off_col || !f_u_slot || !f_u_col)
        {
            free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
            f_R = f_off_slot = f_u_slot = NULL ;
            f_off_col = f_u_col = NULL ;
            use_flat_sptrsv = 0 ;
        }
        else
        {
            memcpy (f_R, R, (size_t) (nblocks + 1) * sizeof (int)) ;
            for (int r = 0 ; r < n ; r++)
            {
                if (off_rp [r + 1] > off_rp [r])
                    f_off_slot [r] = off_csr [off_rp [r]].lu_slot ;
                if (u_rp [r + 1] > u_rp [r])
                    f_u_slot [r] = u_csr [u_rp [r]].lu_slot ;
            }
            for (int i = 0 ; i < off_act_total ; i++)
                f_off_col [i] = off_csr [i].col ;
            for (int i = 0 ; i < u_act_total ; i++)
                f_u_col [i] = u_csr [i].col ;
        }
    }

    jb_align64 (&jb) ;
    size_t sptrsv_off = jb.len ;
    int slv_used_ymm = 0 ;

    if (!use_flat_sptrsv && !jb.oom)
    {
        JitAnchor ax_anc = { GP_RSI, GP_RAX, 0, 0 } ;
        JitAnchor lu_anc = { GP_RDI, GP_RCX, 0, 0 } ;
        JitAnchor ud_anc = { GP_RDI, GP_RDX, 0, 0 } ;
        int loaded_absmask = 0 ;

        for (int b = nblocks - 1 ; b >= 0 && !jb.oom ; )
        {
            int k1 = R [b], k2 = R [b + 1], nk = k2 - k1 ;

            if (nk == 1)
            {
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

    if (jb.len == 0) emit_ret (&jb) ;
    size_t total_code = jb.len ;

    free (off_csr) ; free (u_csr) ;
    if (!use_flat_sptrsv)
    {
        free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
    }
    if (!use_flat_lu)
    {
        free (u_col_rows) ; free (u_col_lu_slot) ;
        free (block_of_col) ; free (cols) ; free (row_pool) ;
    }
    free (col_rows_tmp) ; free (col_a_az_idx) ; free (dst_slots_tmp) ;
    free (slot_upd_cnt) ; free (slot_pin) ; free (row_buf) ;
    free (layer0_cols) ; free (layer1_cols) ;

#define KLU_FLAT_LU_CLEANUP() do { \
    if (use_flat_lu) { \
        free (u_col_rows) ; free (u_col_lu_slot) ; free (block_of_col) ; free (cols) ; free (row_pool) ; \
        free (f_az_p) ; free (f_az_s) ; free (f_unit_cols) ; free (f_off_pairs) ; \
        free (sing_lin_list) ; free (sing_nl_list) ; \
    } \
} while (0)

    if (jb.oom || total_code == 0 || total_code > KLU_JIT_MAX_CODE_BYTES)
    {
        jb_free (&jb) ;
        KLU_FLAT_LU_CLEANUP () ;
        if (use_flat_sptrsv)
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
            free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
        }
        free (unit_of_az) ;
        free (z_guard) ;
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
        KLU_FLAT_LU_CLEANUP () ;
        if (use_flat_sptrsv)
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
            free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
        }
        free (unit_of_az) ;
        free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }
    memcpy (exec_mem, jb.data, total_code) ;
    jb_free (&jb) ;

    if (mprotect (exec_mem, mmap_sz, PROT_READ | PROT_EXEC) != 0)
    {
        munmap (exec_mem, mmap_sz) ;
        KLU_FLAT_LU_CLEANUP () ;
        if (use_flat_sptrsv)
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
            free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
        }
        free (unit_of_az) ;
        free (z_guard) ;
        free (off_sync) ; free (blk_u_sync_off) ; free (blk_l_sync_off) ;
        free (blk_u_sync) ; free (blk_l_sync) ;
        return 0 ;
    }

    size_t lu_alloc_doubles = KLU_JIT_HEADER_DOUBLES + cur_lu_slot + 8 ;
    void *lu_raw = NULL ;
    if (posix_memalign (&lu_raw, 64, lu_alloc_doubles * sizeof (double)) != 0 || !lu_raw)
    {
        munmap (exec_mem, mmap_sz) ;
        KLU_FLAT_LU_CLEANUP () ;
        if (use_flat_sptrsv)
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
            free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
        }
        free (unit_of_az) ;
        free (z_guard) ;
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
        KLU_FLAT_LU_CLEANUP () ;
        if (use_flat_sptrsv)
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
            free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
        }
        free (unit_of_az) ;
        free (z_guard) ;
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
            KLU_FLAT_LU_CLEANUP () ;
            if (use_flat_sptrsv)
            {
                free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
                free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
            }
            free (unit_of_az) ;
            free (z_guard) ;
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
        KLU_FLAT_LU_CLEANUP () ;
        if (use_flat_sptrsv)
        {
            free (off_rp) ; free (l_rp) ; free (u_rp) ; free (l_csr) ;
            free (f_R) ; free (f_off_slot) ; free (f_off_col) ; free (f_u_slot) ; free (f_u_col) ;
        }
        free (unit_of_az) ;
        free (z_guard) ;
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

#undef KLU_FLAT_LU_CLEANUP
    uint8_t *code_base    = (uint8_t *) exec_mem ;
    st->exec_mem          = exec_mem ;
    st->exec_bytes        = mmap_sz ;
    st->l0_code_bytes     = l0_bytes ;
    st->l1_code_bytes     = l1_bytes ;
    st->sptrsv_code_bytes = use_flat_sptrsv ? 0 : (total_code - sptrsv_off) ;
    if (!use_flat_lu)
    {
        for (int u = 0 ; u < n_units ; u++)
            st->unit_fn [u] = (klu_jit_unit_fn_t) (void *) (code_base + unit_code_off [u]) ;
        st->factor_all_fn = (klu_jit_unit_fn_t) (void *) (code_base + factor_all_off) ;
    }
    st->has_flat_lu = use_flat_lu ;
    if (use_flat_lu)
    {
        st->f_blk_of_col  = block_of_col ;
        st->f_cols        = cols ;
        st->f_u_col_rows  = u_col_rows ;
        st->f_u_col_slot  = u_col_lu_slot ;
        st->f_row_pool    = row_pool ;
        st->f_az_p        = f_az_p ;
        st->f_az_scat     = f_az_s ;
        st->f_unit_cols   = f_unit_cols ;
        memcpy (st->f_unit_off,  f_unit_off,  sizeof (f_unit_off)) ;
        memcpy (st->f_unit_kind, f_unit_kind, sizeof (f_unit_kind)) ;
        st->f_sing_lin    = sing_lin_list ;
        st->f_n_sing_lin  = n_sing_lin ;
        st->f_sing_nl     = sing_nl_list ;
        st->f_n_sing_nl   = n_sing_nl ;
        st->f_off_pairs   = f_off_pairs ;
        st->f_n_off_pairs = off_act_total ;
    }
    st->sptrsv_fn         = use_flat_sptrsv ? NULL : (klu_jit_sptrsv_fn_t) (void *) (code_base + sptrsv_off) ;
    st->has_flat_csr      = use_flat_sptrsv ;
    if (use_flat_sptrsv)
    {
        st->f_R        = f_R ;
        st->f_off_rp   = off_rp ;
        st->f_off_slot = f_off_slot ;
        st->f_off_col  = f_off_col ;
        st->f_l_rp     = l_rp ;
        st->f_l_csr    = l_csr ;
        st->f_u_rp     = u_rp ;
        st->f_u_slot   = f_u_slot ;
        st->f_u_col    = f_u_col ;
    }
    st->is_compiled    = 1 ;

    st->z_guard        = z_guard ;
    st->n_z_guard      = n_z_guard ;
    st->lu_alloc       = lu_alloc ;
    st->lu_val         = lu_val ;
    st->lu_len         = cur_lu_slot ;
    st->col_scratch    = col_scratch ;

    st->n_layer0       = n_layer0 ;
    st->n_layer1       = n_layer1 ;
    st->n_units        = n_units ;
    st->n_l0_units     = n_l0_units ;
    st->l0_mask_lo     = l0_mask_lo ;
    st->l0_mask_hi     = l0_mask_hi ;
    st->unit_of_az     = unit_of_az ;

    st->off_sync       = off_sync ;
    st->n_off_sync     = n_off_sync ;
    st->blk_u_sync_off = blk_u_sync_off ;
    st->blk_u_sync     = blk_u_sync ;
    st->blk_l_sync_off = blk_l_sync_off ;
    st->blk_l_sync     = blk_l_sync ;

    st->orig_lu_nnz = orig_lu_nnz ;
    st->act_lu_nnz  = act_lu_nnz ;
    st->orig_flops  = orig_flops ;
    st->act_flops   = act_flops ;
    st->l0_flops    = l0_flops ;
    st->l1_flops    = l1_flops ;
    st->fma_reg_1w  = fma_reg_1w ;
    st->fma_mem_1w  = fma_mem_1w ;
    st->fma_mem_2w  = fma_mem_2w ;
    st->fma_mem_4w  = fma_mem_4w ;

    uint64_t bad = klu_jit_run_full_factor (st, Ai, Az, invRs) ;
    if (bad != 0ULL)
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
/* Hook 1: Post-Standard-Refactor Hotness Gate & JIT Compiler                 */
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
    if (Symbolic->n < 200 && !klu_jit_is_submatrix (Numeric)) return ;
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
            if (est_flops > 6000000LL) break ;
        }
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
        int is_sub    = klu_jit_is_submatrix (Numeric) ;
        int min_hot   = is_sub ? 96 : 48 ;
        const char *mh_env = getenv ("NGSPICE_KLU_JIT_MIN_HOT") ;
        if (mh_env && mh_env [0] != '\0')
        {
            int v = atoi (mh_env) ;
            if (v >= 1) min_hot = v ;
        }
        st->min_hot_thresh = min_hot ;
        st->ever_nz        = (uint8_t *) calloc ((size_t) st->nz_a, 1) ;
        st->warmup_nl_az   = (uint8_t *) calloc ((size_t) st->nz_a, 1) ;
        st->warmup_prev_az = (double *) malloc ((size_t) st->nz_a * sizeof (double)) ;
        if (!st->ever_nz || !st->warmup_nl_az || !st->warmup_prev_az)
        {
            free (st->ever_nz) ; free (st->warmup_nl_az) ; free (st->warmup_prev_az) ;
            free (st) ;
            return ;
        }

        klu_jit_spin_lock () ;
        if (g_jit_len == g_jit_cap)
        {
            int ncap = (g_jit_cap == 0) ? 32 : g_jit_cap * 2 ;
            KluJitState **nt = (KluJitState **) realloc (g_jit_table, (size_t) ncap * sizeof (KluJitState *)) ;
            if (!nt)
            {
                klu_jit_spin_unlock () ;
                free (st->ever_nz) ; free (st->warmup_nl_az) ; free (st->warmup_prev_az) ;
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

    if (st->is_compiled)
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
            if (klu_jit_run_full_factor (st, Ai, Az, invRs) == 0ULL)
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
        /* Fallback warmup nonlinear detector (used when KLUmatrix tracker isn't attached, e.g. submatrices):
         * on same-timestep calls where < 45% of Az changed, mark those changing Az entries nonlinear! */
        if (st->warmup_has_prev)
        {
            const uint64_t * restrict prev_u64 = (const uint64_t *) st->warmup_prev_az ;
            int n_chg = 0 ;
            for (int p = 0 ; p < st->nz_a ; p++)
                if (az_u64 [p] != prev_u64 [p]) n_chg++ ;
            if (n_chg > 0 && n_chg * 20 < st->nz_a * 9)
            {
                for (int p = 0 ; p < st->nz_a ; p++)
                    if (az_u64 [p] != prev_u64 [p]) st->warmup_nl_az [p] = 1 ;
            }
        }
        memcpy (st->warmup_prev_az, Az, (size_t) st->nz_a * sizeof (double)) ;
        st->warmup_has_prev = 1 ;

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
    if (klu_jit_compile (st, Ap, Ai, Az, Symbolic, Numeric))
    {
        free (st->warmup_prev_az) ;
        st->warmup_prev_az = NULL ;
    }
}

/* -------------------------------------------------------------------------- */
/* Zero-Branch AVX2 Dirty-Unit Scan + Pre-Scaling (`d_lo` / `d_hi` registers) */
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
        for (int p = 0 ; p < nz ; p++)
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
/* Hook 2: Fast 25-Cycle 128-Unit Incremental JIT Refactorization             */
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
    if (!st || st->uncompilable || !st->is_compiled || (!st->factor_all_fn && !st->has_flat_lu) || !st->col_scratch)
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
    uint64_t bad = 0ULL ;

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
            Common->numerical_rank = st->n ;
            Common->singular_col   = st->n ;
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
        if (n_dirty >= st->n_units)
        {
            bad = st->has_flat_lu
                ? klu_jit_flat_lu_all (st)
                : st->factor_all_fn (st->lu_val, st->az_scaled, cs_p16) ;
            st->calls_ref_full++ ;
        }
        else
        {
            uint64_t run_lo = prop_lo, run_hi = prop_hi ;
            if (st->has_flat_lu)
            {
                while (run_lo)
                {
                    int u = __builtin_ctzll (run_lo) ;
                    bad |= klu_jit_flat_lu_unit (st, u) ;
                    run_lo &= run_lo - 1ULL ;
                }
                while (run_hi)
                {
                    int u = 64 + __builtin_ctzll (run_hi) ;
                    bad |= klu_jit_flat_lu_unit (st, u) ;
                    run_hi &= run_hi - 1ULL ;
                }
            }
            else
            {
                while (run_lo)
                {
                    int u = __builtin_ctzll (run_lo) ;
                    bad |= st->unit_fn [u] (st->lu_val, st->az_scaled, cs_p16) ;
                    run_lo &= run_lo - 1ULL ;
                }
                while (run_hi)
                {
                    int u = 64 + __builtin_ctzll (run_hi) ;
                    bad |= st->unit_fn [u] (st->lu_val, st->az_scaled, cs_p16) ;
                    run_hi &= run_hi - 1ULL ;
                }
            }
            st->calls_ref_inc++ ;
            if (((prop_lo & st->l0_mask_lo) | (prop_hi & st->l0_mask_hi)) == 0ULL)
                st->calls_l0_skipped++ ;
            st->inc_cols_run += (unsigned long long) n_dirty ;
            st->inc_cols_tot += (unsigned long long) st->n_units ;
        }
    }
    else
    {
        bad = klu_jit_run_full_factor (st, Ai, Az, invRs) ;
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
    if (!st || st->uncompilable || !st->az_prev_valid || (!st->sptrsv_fn && !st->has_flat_csr) || !st->x_buf)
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

    if (st->sptrsv_fn)
        st->sptrsv_fn (st->lu_val, X) ;
    else
        klu_jit_flat_csr_sptrsv (st, X) ;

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
    if (!st || st->uncompilable || !st->az_prev_valid || (!st->sptrsv_fn && !st->has_flat_csr) || !st->x_buf)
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

    if (st->sptrsv_fn)
        st->sptrsv_fn (st->lu_val, X) ;
    else
        klu_jit_flat_csr_sptrsv (st, X) ;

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
