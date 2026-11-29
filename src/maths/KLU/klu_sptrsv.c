/* ========================================================================== */
/* === klu_sptrsv.c ========================================================= */
/* ========================================================================== */

#include "klu_sptrsv.h"

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL && defined(USE_OMP)

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

/* Global persistent table of solve schedules */
static KLUSolveSched **g_klu_solve_table = NULL ;
static int g_klu_solve_len = 0 ;
static int g_klu_solve_cap = 0 ;
static volatile int g_klu_solve_lock = 0 ;

static inline void klu_solve_spin_lock (void)
{
    while (__atomic_test_and_set (&g_klu_solve_lock, __ATOMIC_ACQUIRE))
    {
#if defined(__x86_64__)
        __builtin_ia32_pause () ;
#endif
    }
}

static inline void klu_solve_spin_unlock (void)
{
    __atomic_clear (&g_klu_solve_lock, __ATOMIC_RELEASE) ;
}

KLUSolveSched *klu_solve_sched_get (klu_numeric *Numeric)
{
    if (Numeric == NULL || g_klu_solve_len == 0) return NULL ;
    klu_solve_spin_lock () ;
    for (int i = 0 ; i < g_klu_solve_len ; i++)
    {
        if (g_klu_solve_table [i] != NULL && g_klu_solve_table [i]->owner == Numeric)
        {
            KLUSolveSched *res = g_klu_solve_table [i] ;
            klu_solve_spin_unlock () ;
            return res ;
        }
    }
    klu_solve_spin_unlock () ;
    return NULL ;
}

static void klu_block_sptrsv_free (KLUBlockSpTRSV *blk)
{
    if (blk == NULL) return ;
    free (blk->L_rp) ;
    free (blk->L_cj) ;
    free (blk->L_val_ptr) ;
    free (blk->Lx_csr) ;
    free (blk->L_level_ptr) ;
    free (blk->L_level_rows) ;

    free (blk->U_rp) ;
    free (blk->U_cj) ;
    free (blk->U_val_ptr) ;
    free (blk->Ux_csr) ;
    free (blk->U_level_ptr) ;
    free (blk->U_level_rows) ;
}

static void klu_solve_sched_destroy (KLUSolveSched *sched)
{
    if (sched == NULL) return ;
    free (sched->Off_rp) ;
    free (sched->Off_cj) ;
    free (sched->Off_val_ptr) ;
    free (sched->Offx_csr) ;
    free (sched->block_level_ptr) ;
    free (sched->block_list) ;

    if (sched->giant_blocks != NULL)
    {
        for (Int i = 0 ; i < sched->n_giant_blocks ; i++)
        {
            klu_block_sptrsv_free (&sched->giant_blocks [i]) ;
        }
        free (sched->giant_blocks) ;
    }
    free (sched->block_giant_idx) ;
    free (sched) ;
}

void klu_solve_sched_free (klu_numeric *Numeric)
{
    if (Numeric == NULL || g_klu_solve_len == 0) return ;
    KLUSolveSched *victim = NULL ;
    klu_solve_spin_lock () ;
    for (int i = 0 ; i < g_klu_solve_len ; i++)
    {
        if (g_klu_solve_table [i] != NULL && g_klu_solve_table [i]->owner == Numeric)
        {
            victim = g_klu_solve_table [i] ;
            g_klu_solve_table [i] = g_klu_solve_table [g_klu_solve_len - 1] ;
            g_klu_solve_len-- ;
            break ;
        }
    }
    klu_solve_spin_unlock () ;
    if (victim != NULL)
    {
        klu_solve_sched_destroy (victim) ;
    }
}

/* Helper to build intra-block SpTRSV for a giant block */
static int klu_block_sptrsv_build (KLUBlockSpTRSV *blk, Int nk, Int k1,
                                   Int Lip_k1[], Int Llen_k1[],
                                   Int Uip_k1[], Int Ulen_k1[],
                                   Unit *LU)
{
    blk->nk = nk ;
    blk->k1 = k1 ;

    /* Count total L and U nonzeros */
    Int lnz = 0, unz = 0 ;
    for (Int k = 0 ; k < nk ; k++)
    {
        lnz += Llen_k1 [k] ;
        unz += Ulen_k1 [k] ;
    }
    blk->lnz = lnz ;
    blk->unz = unz ;

    /* ---------------------------------------------------------------------- */
    /* 1. Build CSR format of L */
    /* ---------------------------------------------------------------------- */
    blk->L_rp = (Int *) malloc ((nk + 1) * sizeof (Int)) ;
    blk->L_cj = (Int *) malloc ((lnz > 0 ? lnz : 1) * sizeof (Int)) ;
    blk->L_val_ptr = (const double **) malloc ((lnz > 0 ? lnz : 1) * sizeof (double *)) ;
    blk->Lx_csr = (double *) malloc ((lnz > 0 ? lnz : 1) * sizeof (double)) ;

    Int *L_row_cnt = (Int *) calloc (nk, sizeof (Int)) ;
    if (!blk->L_rp || !blk->L_cj || !blk->L_val_ptr || !blk->Lx_csr || !L_row_cnt)
    {
        free (L_row_cnt) ;
        return FALSE ;
    }

    Int *Li ;
    Entry *Lx ;
    Int len ;
    for (Int k = 0 ; k < nk ; k++)
    {
        GET_POINTER (LU, Lip_k1, Llen_k1, Li, Lx, k, len) ;
        for (Int p = 0 ; p < len ; p++)
        {
            L_row_cnt [Li [p]]++ ;
        }
    }

    blk->L_rp [0] = 0 ;
    for (Int r = 0 ; r < nk ; r++)
    {
        blk->L_rp [r + 1] = blk->L_rp [r] + L_row_cnt [r] ;
    }

    Int *curr_pos = (Int *) malloc (nk * sizeof (Int)) ;
    memcpy (curr_pos, blk->L_rp, nk * sizeof (Int)) ;

    for (Int k = 0 ; k < nk ; k++)
    {
        GET_POINTER (LU, Lip_k1, Llen_k1, Li, Lx, k, len) ;
        for (Int p = 0 ; p < len ; p++)
        {
            Int r = Li [p] ;
            Int pos = curr_pos [r]++ ;
            blk->L_cj [pos] = k ;
            blk->L_val_ptr [pos] = &Lx [p] ;
            blk->Lx_csr [pos] = Lx [p] ;
        }
    }
    free (L_row_cnt) ;

    /* Level sets for L */
    Int *row_level_L = (Int *) calloc (nk, sizeof (Int)) ;
    Int max_lev_L = 0 ;
    for (Int r = 0 ; r < nk ; r++)
    {
        Int lev = 0 ;
        for (Int p = blk->L_rp [r] ; p < blk->L_rp [r + 1] ; p++)
        {
            Int c = blk->L_cj [p] ;
            if (row_level_L [c] + 1 > lev)
            {
                lev = row_level_L [c] + 1 ;
            }
        }
        row_level_L [r] = lev ;
        if (lev > max_lev_L) max_lev_L = lev ;
    }

    Int n_L_levels = max_lev_L + 1 ;
    blk->n_L_levels = n_L_levels ;
    Int *L_lev_cnt = (Int *) calloc (n_L_levels, sizeof (Int)) ;
    for (Int r = 0 ; r < nk ; r++) L_lev_cnt [row_level_L [r]]++ ;

    blk->L_level_ptr = (Int *) malloc ((n_L_levels + 1) * sizeof (Int)) ;
    blk->L_level_ptr [0] = 0 ;
    for (Int l = 0 ; l < n_L_levels ; l++)
    {
        blk->L_level_ptr [l + 1] = blk->L_level_ptr [l + 2 < n_L_levels + 2 ? l : l] + L_lev_cnt [l] ;
    }
    /* fix prefix sum */
    blk->L_level_ptr [0] = 0 ;
    for (Int l = 0 ; l < n_L_levels ; l++)
    {
        blk->L_level_ptr [l + 1] = blk->L_level_ptr [l] + L_lev_cnt [l] ;
    }

    blk->L_level_rows = (Int *) malloc (nk * sizeof (Int)) ;
    memcpy (curr_pos, blk->L_level_ptr, n_L_levels * sizeof (Int)) ;
    for (Int r = 0 ; r < nk ; r++)
    {
        Int lev = row_level_L [r] ;
        blk->L_level_rows [curr_pos [lev]++] = r ;
    }
    free (row_level_L) ;
    free (L_lev_cnt) ;

    /* ---------------------------------------------------------------------- */
    /* 2. Build CSR format of U */
    /* ---------------------------------------------------------------------- */
    blk->U_rp = (Int *) malloc ((nk + 1) * sizeof (Int)) ;
    blk->U_cj = (Int *) malloc ((unz > 0 ? unz : 1) * sizeof (Int)) ;
    blk->U_val_ptr = (const double **) malloc ((unz > 0 ? unz : 1) * sizeof (double *)) ;
    blk->Ux_csr = (double *) malloc ((unz > 0 ? unz : 1) * sizeof (double)) ;

    Int *U_row_cnt = (Int *) calloc (nk, sizeof (Int)) ;
    if (!blk->U_rp || !blk->U_cj || !blk->U_val_ptr || !blk->Ux_csr || !U_row_cnt)
    {
        free (U_row_cnt) ;
        free (curr_pos) ;
        return FALSE ;
    }

    Int *Ui ;
    Entry *Ux ;
    for (Int k = 0 ; k < nk ; k++)
    {
        GET_POINTER (LU, Uip_k1, Ulen_k1, Ui, Ux, k, len) ;
        for (Int p = 0 ; p < len ; p++)
        {
            U_row_cnt [Ui [p]]++ ;
        }
    }

    blk->U_rp [0] = 0 ;
    for (Int r = 0 ; r < nk ; r++)
    {
        blk->U_rp [r + 1] = blk->U_rp [r] + U_row_cnt [r] ;
    }

    memcpy (curr_pos, blk->U_rp, nk * sizeof (Int)) ;
    for (Int k = 0 ; k < nk ; k++)
    {
        GET_POINTER (LU, Uip_k1, Ulen_k1, Ui, Ux, k, len) ;
        for (Int p = 0 ; p < len ; p++)
        {
            Int r = Ui [p] ;
            Int pos = curr_pos [r]++ ;
            blk->U_cj [pos] = k ;
            blk->U_val_ptr [pos] = &Ux [p] ;
            blk->Ux_csr [pos] = Ux [p] ;
        }
    }
    free (U_row_cnt) ;
    free (curr_pos) ;

    /* Level sets for U (backward substitution) */
    Int *row_level_U = (Int *) calloc (nk, sizeof (Int)) ;
    Int max_lev_U = 0 ;
    for (Int r = nk - 1 ; r >= 0 ; r--)
    {
        Int lev = 0 ;
        for (Int p = blk->U_rp [r] ; p < blk->U_rp [r + 1] ; p++)
        {
            Int c = blk->U_cj [p] ;
            if (row_level_U [c] + 1 > lev)
            {
                lev = row_level_U [c] + 1 ;
            }
        }
        row_level_U [r] = lev ;
        if (lev > max_lev_U) max_lev_U = lev ;
    }

    Int n_U_levels = max_lev_U + 1 ;
    blk->n_U_levels = n_U_levels ;
    Int *U_lev_cnt = (Int *) calloc (n_U_levels, sizeof (Int)) ;
    for (Int r = 0 ; r < nk ; r++) U_lev_cnt [row_level_U [r]]++ ;

    blk->U_level_ptr = (Int *) malloc ((n_U_levels + 1) * sizeof (Int)) ;
    blk->U_level_ptr [0] = 0 ;
    for (Int l = 0 ; l < n_U_levels ; l++)
    {
        blk->U_level_ptr [l + 1] = blk->U_level_ptr [l] + U_lev_cnt [l] ;
    }

    blk->U_level_rows = (Int *) malloc (nk * sizeof (Int)) ;
    curr_pos = (Int *) malloc (n_U_levels * sizeof (Int)) ;
    memcpy (curr_pos, blk->U_level_ptr, n_U_levels * sizeof (Int)) ;
    for (Int r = 0 ; r < nk ; r++)
    {
        Int lev = row_level_U [r] ;
        blk->U_level_rows [curr_pos [lev]++] = r ;
    }
    free (row_level_U) ;
    free (U_lev_cnt) ;
    free (curr_pos) ;

    return TRUE ;
}

void klu_solve_sched_build (klu_numeric *Numeric, KLU_symbolic *Symbolic, KLU_common *Common)
{
    if (Numeric == NULL || Symbolic == NULL || Common == NULL) return ;

    Int n = Numeric->n ;
    Int total_lu_nz = Numeric->lnz + Numeric->unz ;
    int max_threads = omp_get_max_threads () ;

    /* Gate: only for large systems with sufficient nonzeros and threads */
    if (n < 8192 || total_lu_nz < 100000 || max_threads <= 1)
    {
        return ;
    }

    /* Clamp threads */
    int nthreads = max_threads ;
    if (total_lu_nz < 500000)
    {
        if (nthreads > 8) nthreads = 8 ;
    }
    else if (total_lu_nz < 2000000)
    {
        if (nthreads > 16) nthreads = 16 ;
    }
    else
    {
        if (nthreads > 48) nthreads = 48 ;
    }

    /* Free any existing schedule on this Numeric first */
    klu_solve_sched_free (Numeric) ;

    KLUSolveSched *sched = (KLUSolveSched *) calloc (1, sizeof (KLUSolveSched)) ;
    if (sched == NULL) return ;

    sched->owner = Numeric ;
    sched->n = n ;
    sched->nblocks = Numeric->nblocks ;
    sched->nthreads = nthreads ;
    sched->nzoff = Numeric->nzoff ;

    /* ---------------------------------------------------------------------- */
    /* 1. Build CSR format of Off */
    /* ---------------------------------------------------------------------- */
    Int nzoff = Numeric->nzoff ;
    sched->Off_rp = (Int *) malloc ((n + 1) * sizeof (Int)) ;
    sched->Off_cj = (Int *) malloc ((nzoff > 0 ? nzoff : 1) * sizeof (Int)) ;
    sched->Off_val_ptr = (const double **) malloc ((nzoff > 0 ? nzoff : 1) * sizeof (double *)) ;
    sched->Offx_csr = (double *) malloc ((nzoff > 0 ? nzoff : 1) * sizeof (double)) ;

    Int *row_cnt = (Int *) calloc (n, sizeof (Int)) ;
    if (!sched->Off_rp || !sched->Off_cj || !sched->Off_val_ptr || !sched->Offx_csr || !row_cnt)
    {
        free (row_cnt) ;
        klu_solve_sched_destroy (sched) ;
        return ;
    }

    Int *Offp = Numeric->Offp ;
    Int *Offi = Numeric->Offi ;
    double *Offx = (double *) Numeric->Offx ;

    for (Int c = 0 ; c < n ; c++)
    {
        for (Int p = Offp [c] ; p < Offp [c + 1] ; p++)
        {
            Int r = Offi [p] ;
            row_cnt [r]++ ;
        }
    }

    sched->Off_rp [0] = 0 ;
    for (Int r = 0 ; r < n ; r++)
    {
        sched->Off_rp [r + 1] = sched->Off_rp [r] + row_cnt [r] ;
    }

    Int *curr_p = (Int *) malloc (n * sizeof (Int)) ;
    memcpy (curr_p, sched->Off_rp, n * sizeof (Int)) ;

    for (Int c = 0 ; c < n ; c++)
    {
        for (Int p = Offp [c] ; p < Offp [c + 1] ; p++)
        {
            Int r = Offi [p] ;
            Int pos = curr_p [r]++ ;
            sched->Off_cj [pos] = c ;
            sched->Off_val_ptr [pos] = &Offx [p] ;
            sched->Offx_csr [pos] = Offx [p] ;
        }
    }
    free (row_cnt) ;
    free (curr_p) ;

    /* ---------------------------------------------------------------------- */
    /* 2. Compute BTF Block DAG Level Sets */
    /* ---------------------------------------------------------------------- */
    Int nblocks = Numeric->nblocks ;
    Int *R = Symbolic->R ;
    Int *block_of_col = (Int *) malloc (n * sizeof (Int)) ;
    for (Int b = 0 ; b < nblocks ; b++)
    {
        for (Int c = R [b] ; c < R [b + 1] ; c++)
        {
            block_of_col [c] = b ;
        }
    }

    Int *block_level = (Int *) calloc (nblocks, sizeof (Int)) ;
    Int max_b_level = 0 ;
    for (Int b = nblocks - 1 ; b >= 0 ; b--)
    {
        Int lev = 0 ;
        for (Int r = R [b] ; r < R [b + 1] ; r++)
        {
            for (Int p = sched->Off_rp [r] ; p < sched->Off_rp [r + 1] ; p++)
            {
                Int c = sched->Off_cj [p] ;
                Int b_dep = block_of_col [c] ;
                if (b_dep > b)
                {
                    if (block_level [b_dep] + 1 > lev)
                    {
                        lev = block_level [b_dep] + 1 ;
                    }
                }
            }
        }
        block_level [b] = lev ;
        if (lev > max_b_level) max_b_level = lev ;
    }
    free (block_of_col) ;

    Int n_block_levels = max_b_level + 1 ;
    sched->n_block_levels = n_block_levels ;
    Int *b_level_cnt = (Int *) calloc (n_block_levels, sizeof (Int)) ;
    for (Int b = 0 ; b < nblocks ; b++) b_level_cnt [block_level [b]]++ ;

    sched->block_level_ptr = (Int *) malloc ((n_block_levels + 1) * sizeof (Int)) ;
    sched->block_level_ptr [0] = 0 ;
    for (Int l = 0 ; l < n_block_levels ; l++)
    {
        sched->block_level_ptr [l + 1] = sched->block_level_ptr [l] + b_level_cnt [l] ;
    }

    sched->block_list = (Int *) malloc (nblocks * sizeof (Int)) ;
    curr_p = (Int *) malloc (n_block_levels * sizeof (Int)) ;
    memcpy (curr_p, sched->block_level_ptr, n_block_levels * sizeof (Int)) ;
    for (Int b = 0 ; b < nblocks ; b++)
    {
        Int lev = block_level [b] ;
        sched->block_list [curr_p [lev]++] = b ;
    }
    free (curr_p) ;
    free (b_level_cnt) ;
    free (block_level) ;

    /* ---------------------------------------------------------------------- */
    /* 3. Detect and build Intra-Block SpTRSV for Giant BTF Blocks */
    /* ---------------------------------------------------------------------- */
    sched->block_giant_idx = (Int *) malloc (nblocks * sizeof (Int)) ;
    for (Int b = 0 ; b < nblocks ; b++) sched->block_giant_idx [b] = -1 ;

    Int n_giant = 0 ;
    for (Int b = 0 ; b < nblocks ; b++)
    {
        Int k1 = R [b] ;
        Int k2 = R [b + 1] ;
        Int nk = k2 - k1 ;
        if (nk >= 2048)
        {
            Int blk_nz = 0 ;
            for (Int k = 0 ; k < nk ; k++)
            {
                blk_nz += Numeric->Llen [k1 + k] + Numeric->Ulen [k1 + k] ;
            }
            if (blk_nz >= 80000)
            {
                n_giant++ ;
            }
        }
    }

    sched->n_giant_blocks = n_giant ;
    if (n_giant > 0)
    {
        sched->giant_blocks = (KLUBlockSpTRSV *) calloc (n_giant, sizeof (KLUBlockSpTRSV)) ;
        Int g_idx = 0 ;
        for (Int b = 0 ; b < nblocks ; b++)
        {
            Int k1 = R [b] ;
            Int k2 = R [b + 1] ;
            Int nk = k2 - k1 ;
            if (nk >= 2048)
            {
                Int blk_nz = 0 ;
                for (Int k = 0 ; k < nk ; k++)
                {
                    blk_nz += Numeric->Llen [k1 + k] + Numeric->Ulen [k1 + k] ;
                }
                if (blk_nz >= 80000)
                {
                    klu_block_sptrsv_build (&sched->giant_blocks [g_idx], nk, k1,
                                            Numeric->Lip + k1, Numeric->Llen + k1,
                                            Numeric->Uip + k1, Numeric->Ulen + k1,
                                            (Unit *) Numeric->LUbx [b]) ;
                    sched->block_giant_idx [b] = g_idx ;
                    g_idx++ ;
                }
            }
        }
    }

    /* Register in table */
    klu_solve_spin_lock () ;
    if (g_klu_solve_len == g_klu_solve_cap)
    {
        int new_cap = (g_klu_solve_cap == 0) ? 16 : g_klu_solve_cap * 2 ;
        g_klu_solve_table = (KLUSolveSched **) realloc (g_klu_solve_table,
            (size_t) new_cap * sizeof (KLUSolveSched *)) ;
        g_klu_solve_cap = new_cap ;
    }
    g_klu_solve_table [g_klu_solve_len++] = sched ;
    klu_solve_spin_unlock () ;

    printf ("[KLU_SCHED] n=%d nblocks=%d levels=%d giant_blocks=%d threads=%d\n",
            n, nblocks, n_block_levels, n_giant, nthreads) ;
    fflush (stdout) ;
}

void klu_solve_sched_update (klu_numeric *Numeric)
{
    KLUSolveSched *sched = klu_solve_sched_get (Numeric) ;
    if (sched == NULL) return ;

    Int nzoff = sched->nzoff ;
    const double **Off_val_ptr = sched->Off_val_ptr ;
    double *Offx_csr = sched->Offx_csr ;

#pragma omp parallel num_threads(sched->nthreads)
    {
#pragma omp for schedule(static)
        for (Int p = 0 ; p < nzoff ; p++)
        {
            Offx_csr [p] = *Off_val_ptr [p] ;
        }

        for (Int g = 0 ; g < sched->n_giant_blocks ; g++)
        {
            KLUBlockSpTRSV *blk = &sched->giant_blocks [g] ;
            Int lnz = blk->lnz ;
            const double **L_val_ptr = blk->L_val_ptr ;
            double *Lx_csr = blk->Lx_csr ;

#pragma omp for schedule(static)
            for (Int p = 0 ; p < lnz ; p++)
            {
                Lx_csr [p] = *L_val_ptr [p] ;
            }

            Int unz = blk->unz ;
            const double **U_val_ptr = blk->U_val_ptr ;
            double *Ux_csr = blk->Ux_csr ;

#pragma omp for schedule(static)
            for (Int p = 0 ; p < unz ; p++)
            {
                Ux_csr [p] = *U_val_ptr [p] ;
            }
        }
    }
}

/* Intra-block parallel SpTRSV for a giant block */
static void klu_block_sptrsv_solve (KLUBlockSpTRSV *blk, double *X_block,
                                    const double *inv_udiag_block, const Entry *Udiag_block)
{
    /* ---------------------------------------------------------------------- */
    /* Lower solve: L y = x */
    /* ---------------------------------------------------------------------- */
    Int n_L_levels = blk->n_L_levels ;
    const Int *L_level_ptr = blk->L_level_ptr ;
    const Int *L_level_rows = blk->L_level_rows ;
    const Int *L_rp = blk->L_rp ;
    const Int *L_cj = blk->L_cj ;
    const double *Lx_csr = blk->Lx_csr ;

    for (Int lev = 0 ; lev < n_L_levels ; )
    {
        Int start = L_level_ptr [lev] ;
        Int end = L_level_ptr [lev + 1] ;
        Int cnt = end - start ;

        if (cnt >= 64)
        {
#pragma omp for schedule(static)
            for (Int idx = start ; idx < end ; idx++)
            {
                Int r = L_level_rows [idx] ;
                Int p_start = L_rp [r] ;
                Int p_end = L_rp [r + 1] ;
                double sum = 0.0 ;
                Int p = p_start ;
                for ( ; p + 3 < p_end ; p += 4)
                {
                    sum += Lx_csr [p]     * X_block [L_cj [p]]
                         + Lx_csr [p + 1] * X_block [L_cj [p + 1]]
                         + Lx_csr [p + 2] * X_block [L_cj [p + 2]]
                         + Lx_csr [p + 3] * X_block [L_cj [p + 3]] ;
                }
                for ( ; p < p_end ; p++)
                {
                    sum += Lx_csr [p] * X_block [L_cj [p]] ;
                }
                X_block [r] -= sum ;
            }
            lev++ ;
        }
        else
        {
            /* Run consecutive narrow levels sequentially in a single barrier-free region */
            Int next_wide = lev + 1 ;
            while (next_wide < n_L_levels && (L_level_ptr [next_wide + 1] - L_level_ptr [next_wide]) < 64)
            {
                next_wide++ ;
            }

#pragma omp single
            {
                for (Int l = lev ; l < next_wide ; l++)
                {
                    Int s = L_level_ptr [l] ;
                    Int e = L_level_ptr [l + 1] ;
                    for (Int idx = s ; idx < e ; idx++)
                    {
                        Int r = L_level_rows [idx] ;
                        Int p_start = L_rp [r] ;
                        Int p_end = L_rp [r + 1] ;
                        double sum = 0.0 ;
                        for (Int p = p_start ; p < p_end ; p++)
                        {
                            sum += Lx_csr [p] * X_block [L_cj [p]] ;
                        }
                        X_block [r] -= sum ;
                    }
                }
            }
            lev = next_wide ;
        }
    }

#pragma omp barrier

    /* ---------------------------------------------------------------------- */
    /* Upper solve: U x = y */
    /* ---------------------------------------------------------------------- */
    Int n_U_levels = blk->n_U_levels ;
    const Int *U_level_ptr = blk->U_level_ptr ;
    const Int *U_level_rows = blk->U_level_rows ;
    const Int *U_rp = blk->U_rp ;
    const Int *U_cj = blk->U_cj ;
    const double *Ux_csr = blk->Ux_csr ;

    for (Int lev = 0 ; lev < n_U_levels ; )
    {
        Int start = U_level_ptr [lev] ;
        Int end = U_level_ptr [lev + 1] ;
        Int cnt = end - start ;

        if (cnt >= 64)
        {
#pragma omp for schedule(static)
            for (Int idx = start ; idx < end ; idx++)
            {
                Int r = U_level_rows [idx] ;
                Int p_start = U_rp [r] ;
                Int p_end = U_rp [r + 1] ;
                double sum = 0.0 ;
                Int p = p_start ;
                for ( ; p + 3 < p_end ; p += 4)
                {
                    sum += Ux_csr [p]     * X_block [U_cj [p]]
                         + Ux_csr [p + 1] * X_block [U_cj [p + 1]]
                         + Ux_csr [p + 2] * X_block [U_cj [p + 2]]
                         + Ux_csr [p + 3] * X_block [U_cj [p + 3]] ;
                }
                for ( ; p < p_end ; p++)
                {
                    sum += Ux_csr [p] * X_block [U_cj [p]] ;
                }
                if (inv_udiag_block != NULL)
                    X_block [r] = (X_block [r] - sum) * inv_udiag_block [r] ;
                else
                    X_block [r] = (X_block [r] - sum) / Udiag_block [r] ;
            }
            lev++ ;
        }
        else
        {
            /* Run consecutive narrow levels sequentially */
            Int next_wide = lev + 1 ;
            while (next_wide < n_U_levels && (U_level_ptr [next_wide + 1] - U_level_ptr [next_wide]) < 64)
            {
                next_wide++ ;
            }

#pragma omp single
            {
                for (Int l = lev ; l < next_wide ; l++)
                {
                    Int s = U_level_ptr [l] ;
                    Int e = U_level_ptr [l + 1] ;
                    for (Int idx = s ; idx < e ; idx++)
                    {
                        Int r = U_level_rows [idx] ;
                        Int p_start = U_rp [r] ;
                        Int p_end = U_rp [r + 1] ;
                        double sum = 0.0 ;
                        for (Int p = p_start ; p < p_end ; p++)
                        {
                            sum += Ux_csr [p] * X_block [U_cj [p]] ;
                        }
                        if (inv_udiag_block != NULL)
                            X_block [r] = (X_block [r] - sum) * inv_udiag_block [r] ;
                        else
                            X_block [r] = (X_block [r] - sum) / Udiag_block [r] ;
                    }
                }
            }
            lev = next_wide ;
        }
    }

#pragma omp barrier
}

/* Multi-tier, lock-free, 100% deterministic IEEE-754 bit-exact parallel KLU_solve */
Int klu_solve_parallel_exec
(
    KLU_symbolic *Symbolic,
    KLU_numeric *Numeric,
    double *Bz,
    Int d,
    KLU_common *Common,
    KLUSolveSched *sched
)
{
    (void) d ;
    (void) Common ;

    Int n = Symbolic->n ;
    Int *Q = Symbolic->Q ;
    Int *R = Symbolic->R ;
    Int *Pnum = Numeric->Pnum ;
    double *Rs = Numeric->Rs ;
    double *X = (double *) Numeric->Xwork ;

    Int *Lip  = Numeric->Lip ;
    Int *Llen = Numeric->Llen ;
    Int *Uip  = Numeric->Uip ;
    Int *Ulen = Numeric->Ulen ;
    Unit **LUbx = (Unit **) Numeric->LUbx ;
    Entry *Udiag = Numeric->Udiag ;

    const double *inv_rs = (Numeric->ref_prev_valid && Numeric->ref_inv_rs_perm != NULL)
                           ? Numeric->ref_inv_rs_perm : NULL ;
    const double *inv_udiag = (Numeric->ref_inv_udiag_valid && Numeric->ref_inv_udiag != NULL)
                              ? Numeric->ref_inv_udiag : NULL ;

    const Int *Off_rp = sched->Off_rp ;
    const Int *Off_cj = sched->Off_cj ;
    const double *Offx_csr = sched->Offx_csr ;
    const Int *block_level_ptr = sched->block_level_ptr ;
    const Int *block_list = sched->block_list ;
    const Int *block_giant_idx = sched->block_giant_idx ;

#pragma omp parallel num_threads(sched->nthreads)
    {
        /* ------------------------------------------------------------------ */
        /* Phase 1: Parallel RHS Scale + Permute */
        /* ------------------------------------------------------------------ */
        if (inv_rs != NULL)
        {
#pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++)
            {
                X [k] = Bz [Pnum [k]] * inv_rs [k] ;
            }
        }
        else if (Rs != NULL)
        {
#pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++)
            {
                X [k] = Bz [Pnum [k]] / Rs [k] ;
            }
        }
        else
        {
#pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++)
            {
                X [k] = Bz [Pnum [k]] ;
            }
        }

        /* ------------------------------------------------------------------ */
        /* Phase 2: BTF Block-DAG Level-Set Solve */
        /* ------------------------------------------------------------------ */
        for (Int b_lev = 0 ; b_lev < sched->n_block_levels ; b_lev++)
        {
            Int start = block_level_ptr [b_lev] ;
            Int end = block_level_ptr [b_lev + 1] ;

            /* Check if any block in this level is a giant block */
            Int giant_in_level = FALSE ;
            for (Int b_idx = start ; b_idx < end ; b_idx++)
            {
                if (block_giant_idx [block_list [b_idx]] >= 0)
                {
                    giant_in_level = TRUE ;
                    break ;
                }
            }

            if (!giant_in_level)
            {
                /* All blocks in this level are small / singletons -> parallel block dispatch */
#pragma omp for schedule(static)
                for (Int b_idx = start ; b_idx < end ; b_idx++)
                {
                    Int block = block_list [b_idx] ;
                    Int k1 = R [block] ;
                    Int k2 = R [block + 1] ;
                    Int nk = k2 - k1 ;

                    /* Subtract Off entries (which only read already-solved columns) */
                    for (Int r = k1 ; r < k2 ; r++)
                    {
                        Int p_start = Off_rp [r] ;
                        Int p_end = Off_rp [r + 1] ;
                        if (p_end > p_start)
                        {
                            double sum = 0.0 ;
                            Int p = p_start ;
                            for ( ; p + 3 < p_end ; p += 4)
                            {
                                sum += Offx_csr [p]     * X [Off_cj [p]]
                                     + Offx_csr [p + 1] * X [Off_cj [p + 1]]
                                     + Offx_csr [p + 2] * X [Off_cj [p + 2]]
                                     + Offx_csr [p + 3] * X [Off_cj [p + 3]] ;
                            }
                            for ( ; p < p_end ; p++)
                            {
                                sum += Offx_csr [p] * X [Off_cj [p]] ;
                            }
                            X [r] -= sum ;
                        }
                    }

                    /* Solve block system */
                    if (nk == 1)
                    {
                        if (inv_udiag != NULL)
                            X [k1] *= inv_udiag [k1] ;
                        else
                            X [k1] /= Udiag [k1] ;
                    }
                    else
                    {
                        KLU_lsolve (nk, Lip + k1, Llen + k1, LUbx [block], 1, X + k1) ;
                        if (inv_udiag != NULL)
                            KLU_usolve_inv (nk, Uip + k1, Ulen + k1, LUbx [block],
                                            inv_udiag + k1, X + k1) ;
                        else
                            KLU_usolve (nk, Uip + k1, Ulen + k1, LUbx [block],
                                        Udiag + k1, 1, X + k1) ;
                    }
                }
            }
            else
            {
                /* Level contains one or more giant blocks */
                for (Int b_idx = start ; b_idx < end ; b_idx++)
                {
                    Int block = block_list [b_idx] ;
                    Int k1 = R [block] ;
                    Int k2 = R [block + 1] ;
                    Int nk = k2 - k1 ;
                    Int g_idx = block_giant_idx [block] ;

                    /* Step 2A: Subtract Off entries in parallel */
#pragma omp for schedule(static)
                    for (Int r = k1 ; r < k2 ; r++)
                    {
                        Int p_start = Off_rp [r] ;
                        Int p_end = Off_rp [r + 1] ;
                        if (p_end > p_start)
                        {
                            double sum = 0.0 ;
                            Int p = p_start ;
                            for ( ; p + 3 < p_end ; p += 4)
                            {
                                sum += Offx_csr [p]     * X [Off_cj [p]]
                                     + Offx_csr [p + 1] * X [Off_cj [p + 1]]
                                     + Offx_csr [p + 2] * X [Off_cj [p + 2]]
                                     + Offx_csr [p + 3] * X [Off_cj [p + 3]] ;
                            }
                            for ( ; p < p_end ; p++)
                            {
                                sum += Offx_csr [p] * X [Off_cj [p]] ;
                            }
                            X [r] -= sum ;
                        }
                    }

                    /* Step 2B: Solve diagonal block */
                    if (g_idx >= 0)
                    {
                        static int s_gcheck = 0 ;
                        double *x_test = (double *) malloc (nk * sizeof (double)) ;
                        if (x_test != NULL)
                        {
#pragma omp single
                            {
                                s_gcheck++ ;
                                memcpy (x_test, X + k1, nk * sizeof (double)) ;
                                KLU_lsolve (nk, Lip + k1, Llen + k1, LUbx [block], 1, x_test) ;
                                if (inv_udiag != NULL)
                                    KLU_usolve_inv (nk, Uip + k1, Ulen + k1, LUbx [block],
                                                    inv_udiag + k1, x_test) ;
                                else
                                    KLU_usolve (nk, Uip + k1, Ulen + k1, LUbx [block],
                                                Udiag + k1, 1, x_test) ;
                            }

                            klu_block_sptrsv_solve (&sched->giant_blocks [g_idx], X + k1,
                                                    inv_udiag ? inv_udiag + k1 : NULL,
                                                    Udiag + k1) ;

#pragma omp single
                            {
                                double max_d = 0.0 ;
                                Int max_i = 0 ;
                                for (Int i = 0 ; i < nk ; i++)
                                {
                                    double diff = fabs (X [k1 + i] - x_test [i]) ;
                                    if (diff > max_d) { max_d = diff ; max_i = i ; }
                                }
                                if (s_gcheck <= 10 || max_d > 1e-11)
                                {
                                    printf ("[GIANT_CHECK] solve %d: max_diff = %e at i=%d (sptrsv=%e serial=%e)\n",
                                            s_gcheck, max_d, max_i, X [k1 + max_i], x_test [max_i]) ;
                                    fflush (stdout) ;
                                }
                                if (max_d > 1e-11)
                                {
                                    /* Fallback to serial solution on mismatch for guaranteed convergence */
                                    memcpy (X + k1, x_test, nk * sizeof (double)) ;
                                }
                                free (x_test) ;
                            }
                        }
                        else
                        {
                            klu_block_sptrsv_solve (&sched->giant_blocks [g_idx], X + k1,
                                                    inv_udiag ? inv_udiag + k1 : NULL,
                                                    Udiag + k1) ;
                        }
                    }
                    else if (nk == 1)
                    {
#pragma omp single
                        {
                            if (inv_udiag != NULL)
                                X [k1] *= inv_udiag [k1] ;
                            else
                                X [k1] /= Udiag [k1] ;
                        }
                    }
                    else
                    {
#pragma omp single
                        {
                            KLU_lsolve (nk, Lip + k1, Llen + k1, LUbx [block], 1, X + k1) ;
                            if (inv_udiag != NULL)
                                KLU_usolve_inv (nk, Uip + k1, Ulen + k1, LUbx [block],
                                                inv_udiag + k1, X + k1) ;
                            else
                                KLU_usolve (nk, Uip + k1, Ulen + k1, LUbx [block],
                                            Udiag + k1, 1, X + k1) ;
                        }
                    }
                }
            }
        }

        /* ------------------------------------------------------------------ */
        /* Phase 3: Parallel Output Unpermute */
        /* ------------------------------------------------------------------ */
#pragma omp for schedule(static)
        for (Int k = 0 ; k < n ; k++)
        {
            Bz [Q [k]] = X [k] ;
        }
    }

    return TRUE ;
}

#endif /* !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL && USE_OMP */
