/* ========================================================================== */
/* === NVIDIA CUDA Dense-Tail KLU Refactor Accelerator (Host Orchestrator) == */
/* ========================================================================== */
#ifndef KLU_CUDA_DENSE_TAIL_H
#define KLU_CUDA_DENSE_TAIL_H

#if NGSPICE_OPT_CUDA && !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL && defined(USE_OMP)

#define KLU_HAVE_CUDA_DENSE_TAIL 1

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#define KLU_CUDA_MIN_TAIL        128
#define KLU_CUDA_MAX_TAIL        6144
#define KLU_CUDA_KC              512
#define KLU_CUDA_INC_MAX_STREAK  64

#ifdef __cplusplus
extern "C" {
#endif
void   *klu_cuda_ctx_create(int S, int K_heavy, int kc);
void    klu_cuda_ctx_destroy(void *vctx);
double *klu_cuda_get_h_D_pin(void *vctx);
double *klu_cuda_get_h_A_pin(void *vctx);
double *klu_cuda_get_h_B_pin(void *vctx);
int    *klu_cuda_get_h_col_pin(void *vctx);
int     klu_cuda_used_ozaki(void *vctx);
void    klu_cuda_upload_D_prev_full(void *vctx);
void    klu_cuda_add_D_prev_cols(void *vctx, int n_cols);
void    klu_cuda_schur_gemm_contig(void *vctx, int kb);
void    klu_cuda_schur_gemm_indexed(void *vctx, int kb, int n_cols);
void    klu_cuda_sync(void *vctx);
int     klu_cuda_dense_lu_exec(void *vctx, int *min_sing_local_out, int *has_nan_out);
int     klu_cuda_is_lu_valid(void *vctx);
void    klu_cuda_invalidate_lu(void *vctx);
void    klu_cuda_upload_D_lu(void *vctx);
void    klu_cuda_dense_trsv(void *vctx, double *x_tail);
#ifdef __cplusplus
}
#endif

typedef struct
{
    Int S ;                     /* dense/semi-dense trailing block dimension (nk - k_d) */
    Int k_d ;                   /* starting block-local col/row of dense tail */
    Int si_start ;              /* starting index in ss->sep_cols */
    Int K_heavy ;               /* # external cols j < k_d offloaded to GPU GEMM */
    Int *u_ext_len ;            /* [S] # entries Ui[up] < k_d in column k_d + c */
    Int *j_c21_split ;          /* [k_d] index in L(:,j) where rows >= k_d begin */
    Int *heavy_j_slot ;         /* [k_d] 0..K_heavy-1 if heavy, else -1 */
    Int *heavy_j_list ;         /* [K_heavy] block-local col index j for each heavy slot */

    void *gpu_ctx ;             /* opaque KLUCudaDenseCtx* */
    double *D_delta ;           /* [S * S] host scratch for incremental sparse deltas (zeroed on touched cols) */
    double *U12_heavy ;         /* [K_heavy * S] col-major U12_heavy[c * K_heavy + h] */
    double *dU_heavy ;          /* [K_heavy * S] col-major delta-U12 (maintained zeroed) */

    Int *dl_list ;              /* [K_heavy] active heavy slots with dirty L21 */
    uint8_t *du_h_dirty ;       /* [K_heavy] active heavy slots with nonzero dU (maintained 0) */
    Int *du_h_list ;            /* [K_heavy] compacted active heavy slots for L21_prev * dU */
    uint8_t *du_c_dirty ;       /* [S] active tail cols with nonzero dU (maintained 0) */
    Int *du_c_list ;            /* [S] compacted active tail cols for L21_prev * dU */
    uint8_t *dd_c_dirty ;       /* [S] active tail cols with nonzero sparse delta into D_prev */
    Int *dd_c_list ;            /* [S] compacted active tail cols for sparse delta upload */

    int d_prev_valid ;          /* 1 iff GPU d_D_prev & host U12_heavy are synchronized */
    int d_inc_streak ;          /* consecutive incremental D updates since last full refresh */
    int cur_do_inc ;
    Int cur_K_dl ;
    Int cur_K_du ;
    Int cur_N_du ;
    Int cur_N_dd ;
    int cur_gpu_err ;

    double prof_t2b1, prof_t2b2, prof_t2b3, prof_t2b4 ;
    unsigned long long prof_calls, prof_inc_calls ;
    unsigned long long prof_sum_kdl, prof_sum_kdu, prof_sum_ndu, prof_sum_ndd ;
} KLUDenseTailCUDA ;

static void *klu_cuda_alloc64 (size_t bytes)
{
    void *p = NULL ;
    size_t sz = (bytes < 64u) ? 64u : ((bytes + 63u) & ~(size_t) 63u) ;
    if (posix_memalign (&p, 64u, sz) != 0) return NULL ;
    return p ;
}

static void klu_cuda_dense_tail_free (KLUDenseTailCUDA *dt)
{
    if (dt == NULL) return ;
    if (dt->prof_calls > 0 && getenv ("NGSPICE_KLU_PROF") != NULL)
    {
        double inv_inc = dt->prof_inc_calls ? (1.0 / (double) dt->prof_inc_calls) : 0.0 ;
        fprintf (stderr,
            "[KLU_CUDA_PROF] S=%d K_heavy=%d calls=%llu(inc=%llu,avgKdl=%.0f,avgKdu=%.0f,avgNdu=%.0f,avgNdd=%.0f) | "
            "2B1(L11+sp)=%.3fs 2B2(GPU_GEMM)=%.3fs 2B3(GPU_LU)=%.3fs 2B4(copy)=%.3fs (sum=%.3fs)\n",
            (int) dt->S, (int) dt->K_heavy, dt->prof_calls, dt->prof_inc_calls,
            dt->prof_sum_kdl * inv_inc, dt->prof_sum_kdu * inv_inc,
            dt->prof_sum_ndu * inv_inc, dt->prof_sum_ndd * inv_inc,
            dt->prof_t2b1, dt->prof_t2b2, dt->prof_t2b3, dt->prof_t2b4,
            dt->prof_t2b1 + dt->prof_t2b2 + dt->prof_t2b3 + dt->prof_t2b4) ;
    }
    if (dt->gpu_ctx != NULL) klu_cuda_ctx_destroy (dt->gpu_ctx) ;
    free (dt->u_ext_len) ;
    free (dt->j_c21_split) ;
    free (dt->heavy_j_slot) ;
    free (dt->heavy_j_list) ;
    free (dt->D_delta) ;
    free (dt->U12_heavy) ;
    free (dt->dU_heavy) ;
    free (dt->dl_list) ;
    free (dt->du_h_dirty) ;
    free (dt->du_h_list) ;
    free (dt->du_c_dirty) ;
    free (dt->du_c_list) ;
    free (dt->dd_c_dirty) ;
    free (dt->dd_c_list) ;
    free (dt) ;
}

/* UB-free dense/sparse scatter into D_col[0..S-1] for rows >= row_off */
static inline void klu_cuda_scatter_sub_off
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lxr, double ujk, Int llen, Int row_off
)
{
    Int p = 0 ;
    while (p + 3 < llen)
    {
        D_col [Lir [p]     - row_off] -= Lxr [p]     * ujk ;
        D_col [Lir [p + 1] - row_off] -= Lxr [p + 1] * ujk ;
        D_col [Lir [p + 2] - row_off] -= Lxr [p + 2] * ujk ;
        D_col [Lir [p + 3] - row_off] -= Lxr [p + 3] * ujk ;
        p += 4 ;
    }
    for ( ; p < llen ; p++)
        D_col [Lir [p] - row_off] -= Lxr [p] * ujk ;
}

static inline void klu_cuda_scatter_delta_off
(
    double * restrict D_col, const Int * restrict Lir,
    const double * restrict Lxr, const double * restrict Lxr_prev,
    double u_new, double u_old, Int llen, Int row_off
)
{
    Int p = 0 ;
    while (p + 3 < llen)
    {
        D_col [Lir [p]     - row_off] -= (Lxr [p]     * u_new - Lxr_prev [p]     * u_old) ;
        D_col [Lir [p + 1] - row_off] -= (Lxr [p + 1] * u_new - Lxr_prev [p + 1] * u_old) ;
        D_col [Lir [p + 2] - row_off] -= (Lxr [p + 2] * u_new - Lxr_prev [p + 2] * u_old) ;
        D_col [Lir [p + 3] - row_off] -= (Lxr [p + 3] * u_new - Lxr_prev [p + 3] * u_old) ;
        p += 4 ;
    }
    for ( ; p < llen ; p++)
        D_col [Lir [p] - row_off] -= (Lxr [p] * u_new - Lxr_prev [p] * u_old) ;
}

/* Detect and allocate CUDA GPU dense trailing Schur-complement supernode S x S */
static KLUDenseTailCUDA *klu_cuda_dense_tail_build
(
    Unit *LU, const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    Int nk, Int n_sep, const Int *sep_cols, int all_sorted
)
{
    if (!all_sorted || n_sep < KLU_CUDA_MIN_TAIL || getenv ("NGSPICE_NO_CUDA_KLU") != NULL)
        return NULL ;

    /* 1. Find maximal trailing consecutive columns with >= col_pct% per-column L density
     *    and >= cum_pct% cumulative lower-triangle density (capped at KLU_CUDA_MAX_TAIL).
     *    Because the GPU executes dense FP32/Ozaki BLAS-3 at 1.5-10 TFLOP/s, we can
     *    profitably absorb semi-dense separator columns (default 35% col / 50% cum). */
    long long col_pct = 35LL ;
    long long cum_pct = 50LL ;
    const char *env_cd = getenv ("NGSPICE_CUDA_TAIL_DENS") ;
    if (env_cd != NULL)
    {
        int v = atoi (env_cd) ;
        if (v >= 20 && v <= 95) { cum_pct = (long long) v ; col_pct = (v > 15) ? (long long) (v - 15) : 20LL ; }
    }
    Int S = 0 ;
    long long cum_l_nnz = 0 ;
    Int best_S = 0 ;
    for (Int si = n_sep - 1 ; si >= 0 && S < KLU_CUDA_MAX_TAIL ; si--)
    {
        Int k = sep_cols [si] ;
        Int expected_k = nk - 1 - S ;
        if (k != expected_k) break ;
        Int rem = nk - 1 - k ;
        Int ll = Llen [k] ;
        if (rem > 0 && (long long) ll * 100LL < (long long) rem * col_pct) break ;
        cum_l_nnz += ll ;
        S++ ;
        if (S >= KLU_CUDA_MIN_TAIL)
        {
            long long tri = (long long) S * (long long) (S - 1) / 2LL ;
            if (tri > 0 && cum_l_nnz * 100LL >= tri * cum_pct)
                best_S = S ;
        }
    }
    S = best_S ;
    if (S < KLU_CUDA_MIN_TAIL) return NULL ;

    Int k_d = nk - S ;
    Int si_start = n_sep - S ;

    /* 2. Verify Ui is partitioned cleanly (all < k_d before all >= k_d) and U_22 >= cum_pct% dense */
    Int *u_ext_len = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    if (u_ext_len == NULL) return NULL ;

    long long cum_u_nnz = 0 ;
    for (Int c = 0 ; c < S ; c++)
    {
        Int k = k_d + c ;
        Int *Ui, ulen ;
        double *Ux ;
        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
        (void) Ux ;
        Int split = ulen ;
        for (Int up = 0 ; up < ulen ; up++)
        {
            if (Ui [up] >= k_d) { split = up ; break ; }
        }
        for (Int up = split ; up < ulen ; up++)
        {
            if (Ui [up] < k_d || Ui [up] >= k)
            {
                free (u_ext_len) ;
                return NULL ;
            }
        }
        u_ext_len [c] = split ;
        cum_u_nnz += (ulen - split) ;
    }
    {
        long long tri = (long long) S * (long long) (S - 1) / 2LL ;
        if (tri > 0 && cum_u_nnz * 100LL < tri * cum_pct)
        {
            free (u_ext_len) ;
            return NULL ;
        }
    }

    KLUDenseTailCUDA *dt = (KLUDenseTailCUDA *) calloc (1, sizeof (KLUDenseTailCUDA)) ;
    if (dt == NULL) { free (u_ext_len) ; return NULL ; }
    dt->S = S ;
    dt->k_d = k_d ;
    dt->si_start = si_start ;
    dt->u_ext_len = u_ext_len ;

    /* 3. Compute exact L_11 / L_21 split for every column j < k_d, and find heavy GEMM columns */
    dt->j_c21_split  = (Int *) malloc ((size_t) (k_d > 0 ? k_d : 1) * sizeof (Int)) ;
    dt->heavy_j_slot = (Int *) malloc ((size_t) (k_d > 0 ? k_d : 1) * sizeof (Int)) ;
    Int *deg_u12     = (Int *) calloc ((size_t) (k_d > 0 ? k_d : 1), sizeof (Int)) ;
    if (!dt->j_c21_split || !dt->heavy_j_slot || !deg_u12)
    {
        free (deg_u12) ;
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }

    for (Int c = 0 ; c < S ; c++)
    {
        Int k = k_d + c ;
        Int *Ui, ulen ;
        double *Ux ;
        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
        (void) Ux ; (void) ulen ;
        Int u_ext = u_ext_len [c] ;
        for (Int up = 0 ; up < u_ext ; up++)
            deg_u12 [Ui [up]]++ ;
    }

    /* Outer-product density gate: offload col j < k_d to GPU GEMM iff its
     * L21(:,j) * U12(j,:) outer product is >= 5% dense */
    long long s2 = (long long) S * (long long) S ;
    Int min_dim = (S / 6 > 64) ? (S / 6) : 64 ;
    Int K_heavy = 0 ;
    for (Int j = 0 ; j < k_d ; j++)
    {
        Int *Li_j, ll_j ;
        double *Lx_j ;
        GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
        (void) Lx_j ;
        Int lo = 0, hi = ll_j ;
        while (lo < hi)
        {
            Int mid = lo + ((hi - lo) >> 1) ;
            if (Li_j [mid] < k_d) lo = mid + 1 ;
            else hi = mid ;
        }
        dt->j_c21_split [j] = lo ;
        Int c21 = ll_j - lo ;
        if (c21 >= min_dim && deg_u12 [j] >= min_dim &&
            (long long) c21 * (long long) deg_u12 [j] * 20LL >= s2)
            dt->heavy_j_slot [j] = K_heavy++ ;
        else
            dt->heavy_j_slot [j] = -1 ;
    }
    free (deg_u12) ;

    dt->K_heavy = K_heavy ;
    dt->heavy_j_list = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->dl_list      = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->du_h_dirty   = (uint8_t *) calloc ((size_t) (K_heavy > 0 ? K_heavy : 1), sizeof (uint8_t)) ;
    dt->du_h_list    = (Int *) malloc ((size_t) (K_heavy > 0 ? K_heavy : 1) * sizeof (Int)) ;
    dt->du_c_dirty   = (uint8_t *) calloc ((size_t) S, sizeof (uint8_t)) ;
    dt->du_c_list    = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    dt->dd_c_dirty   = (uint8_t *) calloc ((size_t) S, sizeof (uint8_t)) ;
    dt->dd_c_list    = (Int *) malloc ((size_t) S * sizeof (Int)) ;
    if (!dt->heavy_j_list || !dt->dl_list || !dt->du_h_dirty || !dt->du_h_list ||
        !dt->du_c_dirty || !dt->du_c_list || !dt->dd_c_dirty || !dt->dd_c_list)
    {
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }
    for (Int j = 0 ; j < k_d ; j++)
    {
        Int sl = dt->heavy_j_slot [j] ;
        if (sl >= 0) dt->heavy_j_list [sl] = j ;
    }

    dt->D_delta   = (double *) klu_cuda_alloc64 ((size_t) S * (size_t) S * sizeof (double)) ;
    dt->U12_heavy = (K_heavy > 0)
                    ? (double *) klu_cuda_alloc64 ((size_t) K_heavy * (size_t) S * sizeof (double))
                    : NULL ;
    dt->dU_heavy  = (K_heavy > 0)
                    ? (double *) klu_cuda_alloc64 ((size_t) K_heavy * (size_t) S * sizeof (double))
                    : NULL ;
    if (!dt->D_delta || (K_heavy > 0 && (!dt->U12_heavy || !dt->dU_heavy)))
    {
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }
    memset (dt->D_delta, 0, (size_t) S * (size_t) S * sizeof (double)) ;
    if (dt->dU_heavy != NULL)
        memset (dt->dU_heavy, 0, (size_t) K_heavy * (size_t) S * sizeof (double)) ;

    dt->gpu_ctx = klu_cuda_ctx_create ((int) S, (int) K_heavy, KLU_CUDA_KC) ;
    if (dt->gpu_ctx == NULL)
    {
        klu_cuda_dense_tail_free (dt) ;
        return NULL ;
    }
    return dt ;
}

/* Execute CUDA-accelerated dense trailing block refactor (2B-1..2B-4) INSIDE caller's #pragma omp parallel */
static void klu_cuda_dense_tail_exec_omp
(
    KLUDenseTailCUDA *dt, int tid,
    Int k1, Int nk, Unit *LU,
    const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    const Int * restrict ref_blk_col, const Int * restrict ref_blk_p, const Int * restrict ref_blk_row,
    const Int * restrict Ai, const double * restrict Az_eff, const double * restrict invRs,
    int scale_pos, double * restrict Udiag, double * restrict ref_inv_udiag,
    int use_inc_d, double lx_rel,
    const double * restrict lx_prev_arr, const size_t * restrict loff_arr,
    const uint8_t * restrict a_dirty_b,
    unsigned char * restrict col_dirty, Int * restrict L_first_dirty_row_blk,
    double * restrict sep_Ux_prev, const size_t * restrict sep_ux_off,
    double * restrict sep_A_prev, const size_t * restrict sep_a_off,
    uint32_t * restrict sep_done, uint32_t cur_epoch,
    double * restrict Xr,
    int halt_if_sing, volatile int *abort_sing_p, Int *min_sing_col_p, int *has_nan_p,
    int *used_ozaki_out
)
{
    const Int S        = dt->S ;
    const Int k_d      = dt->k_d ;
    const Int si_start = dt->si_start ;
    const Int K_heavy  = dt->K_heavy ;
    const Int * restrict u_ext_len    = dt->u_ext_len ;
    const Int * restrict j_c21_split  = dt->j_c21_split ;
    const Int * restrict heavy_j_slot = dt->heavy_j_slot ;
    const Int * restrict heavy_j_list = dt->heavy_j_list ;
    double * restrict h_D_pin   = klu_cuda_get_h_D_pin (dt->gpu_ctx) ;
    double * restrict h_A_pin   = klu_cuda_get_h_A_pin (dt->gpu_ctx) ;
    double * restrict h_B_pin   = klu_cuda_get_h_B_pin (dt->gpu_ctx) ;
    int    * restrict h_col_pin = klu_cuda_get_h_col_pin (dt->gpu_ctx) ;
    double * restrict D_delta   = dt->D_delta ;
    double * restrict U12_heavy = dt->U12_heavy ;
    double * restrict dU_heavy  = dt->dU_heavy ;

    double t_s0 = (tid == 0) ? omp_get_wtime () : 0.0 ;

    #pragma omp single
    {
        int can_inc = (use_inc_d && dt->d_prev_valid && dt->d_inc_streak < KLU_CUDA_INC_MAX_STREAK &&
                       lx_prev_arr != NULL && loff_arr != NULL &&
                       sep_Ux_prev != NULL && sep_ux_off != NULL &&
                       sep_A_prev != NULL && sep_a_off != NULL &&
                       a_dirty_b != NULL && col_dirty != NULL) ? 1 : 0 ;
        Int k_dl = 0 ;
        if (can_inc && K_heavy > 0)
        {
            for (Int h = 0 ; h < K_heavy ; h++)
            {
                if ((col_dirty [heavy_j_list [h]] & 1u) != 0)
                    dt->dl_list [k_dl++] = h ;
            }
            if (k_dl * 10 > K_heavy * 7)
                can_inc = 0 ;
        }
        dt->cur_do_inc = can_inc ;
        dt->cur_K_dl = k_dl ;
        dt->cur_K_du = 0 ;
        dt->cur_N_du = 0 ;
        dt->cur_N_dd = 0 ;
        dt->cur_gpu_err = 0 ;
    }

    int do_inc = dt->cur_do_inc ;
    int use_lx_eff_full = (use_inc_d && lx_prev_arr != NULL && loff_arr != NULL && col_dirty != NULL) ? 1 : 0 ;

    double t_s1 = 0.0 ;
    if (!do_inc)
    {
        /* ------------------------------------------------------------------ */
        /* Step 2B-1 (Full): L_11 \ A_12 + sparse L_21 scatter into h_D_pin   */
        /* ------------------------------------------------------------------ */
        #pragma omp for schedule(dynamic, 8)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = k_d + c ;
            double * restrict dc = h_D_pin + (size_t) c * (size_t) S ;
            memset (dc, 0, (size_t) S * sizeof (double)) ;
            double * restrict u12_c = (K_heavy > 0) ? (U12_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            if (u12_c != NULL)
                memset (u12_c, 0, (size_t) K_heavy * sizeof (double)) ;

            Int t0 = ref_blk_col [k1 + k], t1 = ref_blk_col [k1 + k + 1] ;
            double * restrict ap_k = (sep_A_prev != NULL && sep_a_off != NULL)
                                     ? (sep_A_prev + sep_a_off [si_start + c]) : NULL ;
            if (scale_pos)
            {
                for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                {
                    Int idx = ref_blk_p [t] ;
                    Int row = ref_blk_row [t] ;
                    double val = Az_eff [idx] * invRs [Ai [idx]] ;
                    if (ap_k != NULL) ap_k [ai] = val ;
                    if (row < k_d) Xr [row] = val ;
                    else           dc [row - k_d] = val ;
                }
            }
            else
            {
                for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                {
                    Int row = ref_blk_row [t] ;
                    double val = Az_eff [ref_blk_p [t]] ;
                    if (ap_k != NULL) ap_k [ai] = val ;
                    if (row < k_d) Xr [row] = val ;
                    else           dc [row - k_d] = val ;
                }
            }

            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) ulen ;
            Int u_ext = u_ext_len [c] ;

            for (Int up = 0 ; up < u_ext ; up++)
            {
                Int j = Ui [up] ;
                double ujk = Xr [j] ;
                Xr [j] = 0.0 ;
                Ux [up] = ujk ;
                if (ujk == 0.0) continue ;

                Int *Li_j, ll_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                const double *Lx_eff = (!use_lx_eff_full || (col_dirty [j] & 1u) != 0)
                                       ? Lx_j : (lx_prev_arr + loff_arr [k1 + j]) ;
                Int p_sp = j_c21_split [j] ;
                if (p_sp > 0)
                    klu_scatter_sub_sorted (Xr, Li_j, Lx_eff, ujk, p_sp) ;
                if (p_sp < ll_j)
                {
                    Int hslot = heavy_j_slot [j] ;
                    if (hslot >= 0)
                        u12_c [hslot] = ujk ;
                    else
                        klu_cuda_scatter_sub_off (dc, Li_j + p_sp, Lx_eff + p_sp, ujk, ll_j - p_sp, k_d) ;
                }
            }
        }
        /* Implicit barrier */
        t_s1 = (tid == 0) ? omp_get_wtime () : 0.0 ;

        /* Upload full h_D_pin -> d_D_prev on GPU */
        #pragma omp single
        {
            klu_cuda_upload_D_prev_full (dt->gpu_ctx) ;
        }

        /* ------------------------------------------------------------------ */
        /* Step 2B-2 (Full): GPU Ozaki FP64 GEMM d_D_prev -= L21_heavy * U12  */
        /* ------------------------------------------------------------------ */
        for (Int k0 = 0 ; k0 < K_heavy ; k0 += KLU_CUDA_KC)
        {
            Int kb = (k0 + KLU_CUDA_KC <= K_heavy) ? KLU_CUDA_KC : (K_heavy - k0) ;

            /* Pack A_panel (S x kb) & B_panel (kb x S) into pinned buffers in parallel */
            #pragma omp for schedule(static)
            for (Int kk = 0 ; kk < kb ; kk++)
            {
                double *ac = h_A_pin + (size_t) kk * (size_t) S ;
                memset (ac, 0, (size_t) S * sizeof (double)) ;
                Int j = heavy_j_list [k0 + kk] ;
                Int *Li_j, ll_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                const double *Lx_eff = (!use_lx_eff_full || (col_dirty [j] & 1u) != 0)
                                       ? Lx_j : (lx_prev_arr + loff_arr [k1 + j]) ;
                for (Int p = j_c21_split [j] ; p < ll_j ; p++)
                    ac [Li_j [p] - k_d] = Lx_eff [p] ;
            }
            #pragma omp for schedule(static)
            for (Int c = 0 ; c < S ; c++)
            {
                memcpy (h_B_pin + (size_t) c * (size_t) kb,
                        U12_heavy + (size_t) c * (size_t) K_heavy + k0,
                        (size_t) kb * sizeof (double)) ;
            }
            #pragma omp single
            {
                klu_cuda_schur_gemm_contig (dt->gpu_ctx, (int) kb) ;
                if (k0 + kb < K_heavy) klu_cuda_sync (dt->gpu_ctx) ;
            }
        }
        #pragma omp single
        {
            dt->d_prev_valid = 1 ;
            dt->d_inc_streak = 0 ;
        }
    }
    else
    {
        /* ------------------------------------------------------------------ */
        /* Step 2B-1 (Incremental): Delta L_11 + Delta A + Delta sparse L_21  */
        /* ------------------------------------------------------------------ */
        uint8_t * restrict du_h_dirty = dt->du_h_dirty ;
        uint8_t * restrict du_c_dirty = dt->du_c_dirty ;
        uint8_t * restrict dd_c_dirty = dt->dd_c_dirty ;

        #pragma omp for schedule(dynamic, 8)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = k_d + c ;
            double * restrict dc = D_delta + (size_t) c * (size_t) S ;
            double * restrict u12_c = (K_heavy > 0) ? (U12_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            double * restrict du12_c = (K_heavy > 0) ? (dU_heavy + (size_t) c * (size_t) K_heavy) : NULL ;
            double * restrict Ux_prev_k = sep_Ux_prev + sep_ux_off [si_start + c] ;
            double ux_zero_tol = 1.0e-10 * fabs (Udiag [k1 + k]) ;
            uint8_t c_has_du = 0 ;
            uint8_t c_has_dd = 0 ;

            if (a_dirty_b [k])
            {
                Int t0 = ref_blk_col [k1 + k], t1 = ref_blk_col [k1 + k + 1] ;
                double * restrict ap_k = sep_A_prev + sep_a_off [si_start + c] ;
                if (scale_pos)
                {
                    for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                    {
                        Int idx = ref_blk_p [t] ;
                        double nv = Az_eff [idx] * invRs [Ai [idx]] ;
                        double da = nv - ap_k [ai] ;
                        if (da != 0.0)
                        {
                            ap_k [ai] = nv ;
                            Int row = ref_blk_row [t] ;
                            if (row < k_d) Xr [row] += da ;
                            else           { dc [row - k_d] += da ; c_has_dd = 1 ; }
                        }
                    }
                }
                else
                {
                    for (Int t = t0, ai = 0 ; t < t1 ; t++, ai++)
                    {
                        double nv = Az_eff [ref_blk_p [t]] ;
                        double da = nv - ap_k [ai] ;
                        if (da != 0.0)
                        {
                            ap_k [ai] = nv ;
                            Int row = ref_blk_row [t] ;
                            if (row < k_d) Xr [row] += da ;
                            else           { dc [row - k_d] += da ; c_has_dd = 1 ; }
                        }
                    }
                }
            }

            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) ulen ;
            Int u_ext = u_ext_len [c] ;

            for (Int up = 0 ; up < u_ext ; up++)
            {
                Int j = Ui [up] ;
                double du = Xr [j] ;
                unsigned char dj = col_dirty [j] & 1u ;
                if ((dj == 0) & (du == 0.0)) continue ;
                Xr [j] = 0.0 ;
                double u_true = Ux [up] + du ;
                if (du != 0.0) Ux [up] = u_true ;
                double u_old = Ux_prev_k [up] ;

                if (dj == 0)
                {
                    double du_scat = u_true - u_old ;
                    if (fabs (du_scat) <= lx_rel * fabs (u_old) + ux_zero_tol)
                        continue ;
                    Ux_prev_k [up] = u_true ;
                    Int *Li_j, ll_j ;
                    double *Lx_dummy ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, ll_j) ;
                    (void) Lx_dummy ;
                    const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                    Int p_sp = j_c21_split [j] ;
                    if (p_sp > 0)
                        klu_scatter_sub_sorted (Xr, Li_j, Lx_prev_j, du_scat, p_sp) ;
                    if (p_sp < ll_j)
                    {
                        Int hslot = heavy_j_slot [j] ;
                        if (hslot >= 0)
                        {
                            u12_c [hslot] = u_true ;
                            du12_c [hslot] = du_scat ;
                            c_has_du = 1 ;
                            if (!du_h_dirty [hslot])
                                __atomic_store_n (&du_h_dirty [hslot], 1, __ATOMIC_RELAXED) ;
                        }
                        else
                        {
                            klu_cuda_scatter_sub_off (dc, Li_j + p_sp, Lx_prev_j + p_sp, du_scat, ll_j - p_sp, k_d) ;
                            c_has_dd = 1 ;
                        }
                    }
                }
                else
                {
                    Ux_prev_k [up] = u_true ;
                    if (u_true != 0.0 || u_old != 0.0)
                    {
                        Int *Li_j, ll_j ;
                        double *Lx_j ;
                        GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                        const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                        Int p_sp = j_c21_split [j] ;
                        if (p_sp > 0)
                            klu_scatter_delta_sorted (Xr, Li_j, Lx_j, Lx_prev_j, u_true, u_old, p_sp) ;
                        if (p_sp < ll_j)
                        {
                            Int hslot = heavy_j_slot [j] ;
                            if (hslot >= 0)
                            {
                                u12_c [hslot] = u_true ;
                                double du_scat = u_true - u_old ;
                                if (du_scat != 0.0)
                                {
                                    du12_c [hslot] = du_scat ;
                                    c_has_du = 1 ;
                                    if (!du_h_dirty [hslot])
                                        __atomic_store_n (&du_h_dirty [hslot], 1, __ATOMIC_RELAXED) ;
                                }
                            }
                            else
                            {
                                klu_cuda_scatter_delta_off (dc, Li_j + p_sp, Lx_j + p_sp, Lx_prev_j + p_sp,
                                                            u_true, u_old, ll_j - p_sp, k_d) ;
                                c_has_dd = 1 ;
                            }
                        }
                    }
                }
            }
            du_c_dirty [c] = c_has_du ;
            dd_c_dirty [c] = c_has_dd ;
        }
        /* Implicit barrier */
        t_s1 = (tid == 0) ? omp_get_wtime () : 0.0 ;

        #pragma omp single
        {
            Int k_du = 0, n_du = 0, n_dd = 0 ;
            for (Int h = 0 ; h < K_heavy ; h++)
            {
                if (du_h_dirty [h]) { du_h_dirty [h] = 0 ; dt->du_h_list [k_du++] = h ; }
            }
            for (Int c = 0 ; c < S ; c++)
            {
                if (du_c_dirty [c]) { du_c_dirty [c] = 0 ; dt->du_c_list [n_du++] = c ; }
                if (dd_c_dirty [c]) { dd_c_dirty [c] = 0 ; dt->dd_c_list [n_dd++] = c ; }
            }
            dt->cur_K_du = k_du ;
            dt->cur_N_du = n_du ;
            dt->cur_N_dd = n_dd ;
            dt->d_inc_streak++ ;
        }

        /* 2B-2a: Apply compact sparse delta columns to GPU-resident d_D_prev */
        Int N_dd = dt->cur_N_dd ;
        if (N_dd > 0)
        {
            #pragma omp for schedule(static)
            for (Int i = 0 ; i < N_dd ; i++)
            {
                Int c = dt->dd_c_list [i] ;
                h_col_pin [i] = (int) c ;
                memcpy (h_D_pin + (size_t) i * (size_t) S,
                        D_delta + (size_t) c * (size_t) S,
                        (size_t) S * sizeof (double)) ;
                memset (D_delta + (size_t) c * (size_t) S, 0, (size_t) S * sizeof (double)) ;
            }
            #pragma omp single
            {
                klu_cuda_add_D_prev_cols (dt->gpu_ctx, (int) N_dd) ;
            }
        }

        /* 2B-2b: GPU GEMM 1: d_D_prev -= dL_21(dl_list) * U12_heavy(dl_list, :) */
        Int K_dl = dt->cur_K_dl ;
        for (Int k0 = 0 ; k0 < K_dl ; k0 += KLU_CUDA_KC)
        {
            Int kb = (k0 + KLU_CUDA_KC <= K_dl) ? KLU_CUDA_KC : (K_dl - k0) ;
            #pragma omp for schedule(static)
            for (Int kk = 0 ; kk < kb ; kk++)
            {
                double *ac = h_A_pin + (size_t) kk * (size_t) S ;
                memset (ac, 0, (size_t) S * sizeof (double)) ;
                Int h = dt->dl_list [k0 + kk] ;
                Int j = heavy_j_list [h] ;
                Int *Li_j, ll_j ;
                double *Lx_j ;
                GET_POINTER (LU, Lip, Llen, Li_j, Lx_j, j, ll_j) ;
                const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                for (Int p = j_c21_split [j] ; p < ll_j ; p++)
                    ac [Li_j [p] - k_d] = Lx_j [p] - Lx_prev_j [p] ;
            }
            #pragma omp for schedule(static)
            for (Int c = 0 ; c < S ; c++)
            {
                const double *u12_c = U12_heavy + (size_t) c * (size_t) K_heavy ;
                double *bc = h_B_pin + (size_t) c * (size_t) kb ;
                for (Int kk = 0 ; kk < kb ; kk++)
                    bc [kk] = u12_c [dt->dl_list [k0 + kk]] ;
            }
            #pragma omp single
            {
                klu_cuda_schur_gemm_contig (dt->gpu_ctx, (int) kb) ;
                klu_cuda_sync (dt->gpu_ctx) ;
            }
        }

        /* 2B-2c: GPU GEMM 2: d_D_prev(:, du_c) -= L_21_prev(du_h) * dU_heavy(du_h, du_c) */
        Int K_du = dt->cur_K_du ;
        Int N_du = dt->cur_N_du ;
        if (K_du > 0 && N_du > 0)
        {
            const Int * restrict du_h_list = dt->du_h_list ;
            const Int * restrict du_c_list = dt->du_c_list ;
            for (Int k0 = 0 ; k0 < K_du ; k0 += KLU_CUDA_KC)
            {
                Int kb = (k0 + KLU_CUDA_KC <= K_du) ? KLU_CUDA_KC : (K_du - k0) ;
                #pragma omp for schedule(static)
                for (Int kk = 0 ; kk < kb ; kk++)
                {
                    double *ac = h_A_pin + (size_t) kk * (size_t) S ;
                    memset (ac, 0, (size_t) S * sizeof (double)) ;
                    Int h = du_h_list [k0 + kk] ;
                    Int j = heavy_j_list [h] ;
                    Int *Li_j, ll_j ;
                    double *Lx_dummy ;
                    GET_POINTER (LU, Lip, Llen, Li_j, Lx_dummy, j, ll_j) ;
                    (void) Lx_dummy ;
                    const double *Lx_prev_j = lx_prev_arr + loff_arr [k1 + j] ;
                    for (Int p = j_c21_split [j] ; p < ll_j ; p++)
                        ac [Li_j [p] - k_d] = Lx_prev_j [p] ;
                }
                #pragma omp for schedule(static)
                for (Int i = 0 ; i < N_du ; i++)
                {
                    Int c = du_c_list [i] ;
                    h_col_pin [i] = (int) c ;
                    const double *du12_c = dU_heavy + (size_t) c * (size_t) K_heavy ;
                    double *bc = h_B_pin + (size_t) i * (size_t) kb ;
                    for (Int kk = 0 ; kk < kb ; kk++)
                        bc [kk] = du12_c [du_h_list [k0 + kk]] ;
                }
                #pragma omp single
                {
                    klu_cuda_schur_gemm_indexed (dt->gpu_ctx, (int) kb, (int) N_du) ;
                    if (k0 + kb < K_du) klu_cuda_sync (dt->gpu_ctx) ;
                }
            }
            /* Restore zeroed dU_heavy invariant on touched columns */
            #pragma omp for schedule(static)
            for (Int i = 0 ; i < N_du ; i++)
            {
                Int c = du_c_list [i] ;
                memset (dU_heavy + (size_t) c * (size_t) K_heavy, 0, (size_t) K_heavy * sizeof (double)) ;
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* Step 2B-3: GPU Blocked Unpivoted Dense LU of D (S x S) + D2H copy      */
    /* ---------------------------------------------------------------------- */
    double t_s2 = (tid == 0) ? omp_get_wtime () : 0.0 ;
    #pragma omp single
    {
        int min_sing_loc = (int) S ;
        int gpu_nan = 0 ;
        dt->cur_gpu_err = klu_cuda_dense_lu_exec (dt->gpu_ctx, &min_sing_loc, &gpu_nan) ;
        if (min_sing_loc < (int) S)
        {
            Int gcol = k1 + k_d + (Int) min_sing_loc ;
            if (gcol < *min_sing_col_p) *min_sing_col_p = gcol ;
            __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
            if (halt_if_sing)
                __atomic_store_n (abort_sing_p, 1, __ATOMIC_RELAXED) ;
        }
        if (gpu_nan || dt->cur_gpu_err != 0)
            __atomic_store_n (has_nan_p, 1, __ATOMIC_RELAXED) ;
        if (used_ozaki_out != NULL && klu_cuda_used_ozaki (dt->gpu_ctx))
            *used_ozaki_out = 1 ;
    }
    /* Implicit barrier */

    /* ---------------------------------------------------------------------- */
    /* Step 2B-4: Copy factored h_D_pin -> KLU LU/Udiag/ref_inv_udiag         */
    /* ---------------------------------------------------------------------- */
    double t_s3 = (tid == 0) ? omp_get_wtime () : 0.0 ;
    if (!halt_if_sing || !__atomic_load_n (abort_sing_p, __ATOMIC_RELAXED))
    {
        #pragma omp for schedule(static)
        for (Int c = 0 ; c < S ; c++)
        {
            Int k = k_d + c ;
            const double * restrict dc = h_D_pin + (size_t) c * (size_t) S ;
            Int *Ui, ulen, *Li, llen ;
            double *Ux, *Lx ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;

            Int u_ext = u_ext_len [c] ;
            for (Int up = u_ext ; up < ulen ; up++)
                Ux [up] = dc [Ui [up] - k_d] ;
            for (Int lp = 0 ; lp < llen ; lp++)
                Lx [lp] = dc [Li [lp] - k_d] ;

            double piv = dc [c] ;
            Udiag [k1 + k] = piv ;
            if (ref_inv_udiag != NULL)
                ref_inv_udiag [k1 + k] = (piv != 0.0) ? (1.0 / piv) : 0.0 ;

            if (col_dirty != NULL) col_dirty [k] = 1u ;
            if (L_first_dirty_row_blk != NULL) L_first_dirty_row_blk [k] = nk ;
            if (sep_Ux_prev != NULL && sep_ux_off != NULL && ulen > 0)
            {
                double *up_dst = sep_Ux_prev + sep_ux_off [si_start + c] ;
                if (!do_inc)
                    memcpy (up_dst, Ux, (size_t) ulen * sizeof (double)) ;
                else if (ulen > u_ext)
                    memcpy (up_dst + u_ext, Ux + u_ext, (size_t) (ulen - u_ext) * sizeof (double)) ;
            }
            if (sep_done != NULL)
                __atomic_store_n (&sep_done [(size_t) (si_start + c) * 16u], cur_epoch, __ATOMIC_RELEASE) ;
        }
    }
    else
    {
        #pragma omp for schedule(static)
        for (Int c = 0 ; c < S ; c++)
        {
            if (sep_done != NULL)
                __atomic_store_n (&sep_done [(size_t) (si_start + c) * 16u], cur_epoch, __ATOMIC_RELEASE) ;
        }
    }

    if (tid == 0)
    {
        double t_s4 = omp_get_wtime () ;
        dt->prof_t2b1 += (t_s1 - t_s0) ;
        dt->prof_t2b2 += (t_s2 - t_s1) ;
        dt->prof_t2b3 += (t_s3 - t_s2) ;
        dt->prof_t2b4 += (t_s4 - t_s3) ;
        dt->prof_calls++ ;
        if (do_inc)
        {
            dt->prof_inc_calls++ ;
            dt->prof_sum_kdl += (unsigned long long) dt->cur_K_dl ;
            dt->prof_sum_kdu += (unsigned long long) dt->cur_K_du ;
            dt->prof_sum_ndu += (unsigned long long) dt->cur_N_du ;
            dt->prof_sum_ndd += (unsigned long long) dt->cur_N_dd ;
        }
    }
}

#endif /* NGSPICE_OPT_CUDA && !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL && USE_OMP */
#endif /* KLU_CUDA_DENSE_TAIL_H */
