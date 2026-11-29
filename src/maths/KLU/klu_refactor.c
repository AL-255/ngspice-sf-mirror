/* ========================================================================== */
/* === KLU_refactor ========================================================= */
/* ========================================================================== */

/* Factor the matrix, after ordering and analyzing it with KLU_analyze, and
 * factoring it once with KLU_factor.  This routine cannot do any numerical
 * pivoting.  The pattern of the input matrix (Ap, Ai) must be identical to
 * the pattern given to KLU_factor.
 */

#include <string.h>
#include <stdint.h>
#include "klu_internal.h"
#if !defined(COMPLEX) && !defined(DLONG) && defined(USE_OMP)
#include <omp.h>
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL && defined(USE_OMP)

/* ========================================================================== */
/* === Three-Tier Bit-Exact Multi-Core KLU_refactor Engine ================== */
/* ========================================================================== */
/* Tier 0: Parallel row scaling (IEEE-754 lock-free max), Offx, & singletons  */
/* Tier 1: LPT-scheduled independent BTF blocks & coalescence-tree subtrees   */
/* Tier 2: Cache-line-isolated pipelined wavefront across separator columns   */

typedef struct
{
    int kind ;          /* 0: whole block, 1: block range, 2: subtree cols */
    Int block ;         /* block index (or blk_start for kind==1) */
    Int k1 ;            /* R[block] (or blk_end for kind==1) */
    Int col_start ;     /* offset in task_cols (for kind==2) */
    Int col_len ;       /* nk (kind==0) or col count (kind==2) */
    long long work ;
} KLUParTask ;

typedef struct
{
    Int block ;
    Int k1 ;
    Int nk ;
    Int n_sep ;
    Int *sep_cols ;         /* [n_sep] block-local column indices */
    Int *sep_up_start ;     /* [n_sep] first Ui index belonging to separator */
    Int *sep_slot_1b ;      /* [nk] 0 if subtree col, (s+1) if sep col s */
    uint32_t *sep_done ;    /* [n_sep * 16] 64B cache-line isolated epochs */
} KLUSepSched ;

typedef struct
{
    klu_numeric *owner ;
    Int owner_n ;
    Int owner_nblocks ;
    Int owner_lnz ;
    Int owner_unz ;
    void **owner_lubx ;
    int max_threads ;
    size_t thr_stride ;
    double *thr_X ;         /* [max_threads * thr_stride], maintained zeroed */
    Int n_single ;
    Int *single_k1 ;        /* [n_single] */
    Int n_tasks ;
    KLUParTask *tasks ;     /* LPT-sorted independent tasks */
    Int *task_cols ;        /* subtree column lists */
    Int n_seps ;
    KLUSepSched *seps ;
    long long total_work ;
    uint32_t epoch ;
} KLUParSched ;

static KLUParSched **g_klu_par_table = NULL ;
static int g_klu_par_len = 0 ;
static int g_klu_par_cap = 0 ;
static volatile int g_klu_par_lock = 0 ;

static inline void klu_par_spin_lock (void)
{
    while (__atomic_test_and_set (&g_klu_par_lock, __ATOMIC_ACQUIRE))
    {
#if defined(__x86_64__)
        __builtin_ia32_pause () ;
#endif
    }
}

static inline void klu_par_spin_unlock (void)
{
    __atomic_clear (&g_klu_par_lock, __ATOMIC_RELEASE) ;
}

static void klu_par_sched_destroy (KLUParSched *ps)
{
    if (ps == NULL) return ;
    if (ps->seps != NULL)
    {
        for (Int i = 0 ; i < ps->n_seps ; i++)
        {
            free (ps->seps [i].sep_cols) ;
            free (ps->seps [i].sep_up_start) ;
            free (ps->seps [i].sep_slot_1b) ;
            free (ps->seps [i].sep_done) ;
        }
        free (ps->seps) ;
    }
    free (ps->thr_X) ;
    free (ps->single_k1) ;
    free (ps->tasks) ;
    free (ps->task_cols) ;
    free (ps) ;
}

void klu_par_refactor_free (klu_numeric *Numeric)
{
    if (Numeric == NULL) return ;
    KLUParSched *victim = NULL ;
    klu_par_spin_lock () ;
    for (int i = 0 ; i < g_klu_par_len ; i++)
    {
        if (g_klu_par_table [i]->owner == Numeric)
        {
            victim = g_klu_par_table [i] ;
            g_klu_par_table [i] = g_klu_par_table [--g_klu_par_len] ;
            break ;
        }
    }
    klu_par_spin_unlock () ;
    klu_par_sched_destroy (victim) ;
}

static inline Int klu_uf_find (Int *uf, Int x)
{
    Int r = x ;
    while (uf [r] != r) r = uf [r] ;
    while (uf [x] != r) { Int nx = uf [x] ; uf [x] = r ; x = nx ; }
    return r ;
}

static int klu_cmp_task_desc (const void *a, const void *b)
{
    long long wa = ((const KLUParTask *) a)->work ;
    long long wb = ((const KLUParTask *) b)->work ;
    return (wb > wa) - (wb < wa) ;
}

static KLUParSched *klu_par_sched_build (KLU_symbolic *Symbolic, KLU_numeric *Numeric, int init_threads)
{
    KLUParSched *ps = (KLUParSched *) calloc (1, sizeof (KLUParSched)) ;
    if (ps == NULL) return NULL ;

    ps->owner = Numeric ;
    ps->owner_n = Numeric->n ;
    ps->owner_nblocks = Numeric->nblocks ;
    ps->owner_lnz = Numeric->lnz ;
    ps->owner_unz = Numeric->unz ;
    ps->owner_lubx = Numeric->LUbx ;
    ps->max_threads = (init_threads > 1) ? init_threads : 2 ;
    ps->thr_stride = (((size_t) Symbolic->maxblock + 15u) & ~15u) ;
    if (ps->thr_stride < 16u) ps->thr_stride = 16u ;
    ps->thr_X = (double *) calloc ((size_t) ps->max_threads * ps->thr_stride, sizeof (double)) ;
    ps->epoch = 1 ;

    Int nblocks = Symbolic->nblocks ;
    const Int *R = Symbolic->R ;
    Unit **LUbx = (Unit **) Numeric->LUbx ;

    ps->single_k1 = (Int *) malloc ((size_t) (nblocks + 1) * sizeof (Int)) ;
    Int cap_tasks = (nblocks > 256 ? nblocks / 4 : 64) + 512 ;
    ps->tasks = (KLUParTask *) malloc ((size_t) cap_tasks * sizeof (KLUParTask)) ;
    Int cap_tcols = Symbolic->n + 16 ;
    ps->task_cols = (Int *) malloc ((size_t) cap_tcols * sizeof (Int)) ;
    ps->seps = (KLUSepSched *) calloc ((size_t) (nblocks + 1), sizeof (KLUSepSched)) ;

    if (ps->thr_X == NULL || ps->single_k1 == NULL || ps->tasks == NULL ||
        ps->task_cols == NULL || ps->seps == NULL)
    {
        klu_par_sched_destroy (ps) ;
        return NULL ;
    }

    Int n_tcols = 0 ;
    long long total_work = 0 ;
    Int range_b0 = -1 ;
    long long range_work = 0 ;

    for (Int b = 0 ; b < nblocks ; b++)
    {
        Int k1 = R [b], nk = R [b + 1] - k1 ;
        if (nk == 1)
        {
            ps->single_k1 [ps->n_single++] = k1 ;
            total_work += 2 ;
            continue ;
        }

        const Int *Llen = Numeric->Llen + k1 ;
        const Int *Uip  = Numeric->Uip  + k1 ;
        const Int *Ulen = Numeric->Ulen + k1 ;
        Unit *LU = LUbx [b] ;
        long long bw = 0 ;
        for (Int k = 0 ; k < nk ; k++)
        {
            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) Ux ;
            long long cw = 2 + Llen [k] + ulen ;
            for (Int up = 0 ; up < ulen ; up++) cw += Llen [Ui [up]] ;
            bw += cw ;
        }
        total_work += bw ;

        /* Coalesce consecutive small multi-node blocks into >=32k-op ranges */
        if (nk < 2048 && bw < 32768)
        {
            if (range_b0 < 0) range_b0 = b ;
            range_work += bw ;
            if (range_work >= 32768)
            {
                if (ps->n_tasks >= cap_tasks)
                {
                    cap_tasks *= 2 ;
                    ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
                }
                ps->tasks [ps->n_tasks++] = (KLUParTask) { 1, range_b0, b + 1, 0, 0, range_work } ;
                range_b0 = -1 ;
                range_work = 0 ;
            }
            continue ;
        }

        if (range_b0 >= 0)
        {
            if (ps->n_tasks >= cap_tasks)
            {
                cap_tasks *= 2 ;
                ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
            }
            ps->tasks [ps->n_tasks++] = (KLUParTask) { 1, range_b0, b, 0, 0, range_work } ;
            range_b0 = -1 ;
            range_work = 0 ;
        }

        if (nk < 2048 || bw < 200000)
        {
            if (ps->n_tasks >= cap_tasks)
            {
                cap_tasks *= 2 ;
                ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
            }
            ps->tasks [ps->n_tasks++] = (KLUParTask) { 0, b, k1, -1, nk, bw } ;
            continue ;
        }

        /* Giant block: build exact column coalescence forest & separator */
        Int *uf     = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        Int *tpar   = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        long long *subw = (long long *) malloc ((size_t) nk * sizeof (long long)) ;
        Int *root_of = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        if (uf == NULL || tpar == NULL || subw == NULL || root_of == NULL)
        {
            free (uf) ; free (tpar) ; free (subw) ; free (root_of) ;
            if (ps->n_tasks >= cap_tasks)
            {
                cap_tasks *= 2 ;
                ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
            }
            ps->tasks [ps->n_tasks++] = (KLUParTask) { 0, b, k1, -1, nk, bw } ;
            continue ;
        }

        for (Int k = 0 ; k < nk ; k++)
        {
            Int *Ui, ulen ;
            double *Ux ;
            GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
            (void) Ux ;
            long long w = 2 + Llen [k] + ulen ;
            uf [k] = k ;
            tpar [k] = -1 ;
            subw [k] = 0 ;
            for (Int up = 0 ; up < ulen ; up++)
            {
                Int j = Ui [up] ;
                w += Llen [j] ;
                Int r = klu_uf_find (uf, j) ;
                if (r != k)
                {
                    tpar [r] = k ;
                    uf [r] = k ;
                    subw [k] += subw [r] ;
                }
            }
            subw [k] += w ;
        }

        long long thresh = bw / 128 ;
        if (thresh < 8192) thresh = 8192 ;

        Int n_sep = 0 ;
        for (Int k = nk - 1 ; k >= 0 ; k--)
        {
            if (subw [k] > thresh)
            {
                root_of [k] = -1 ;
                n_sep++ ;
            }
            else if (tpar [k] == -1 || subw [tpar [k]] > thresh)
            {
                root_of [k] = k ;
            }
            else
            {
                root_of [k] = root_of [tpar [k]] ;
            }
        }

        Int *root_cnt   = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
        Int *root_off   = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        Int *roots_list = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        for (Int k = 0 ; k < nk ; k++)
        {
            if (root_of [k] >= 0) root_cnt [root_of [k]]++ ;
        }
        Int n_roots = 0, cur_off = 0 ;
        for (Int r = 0 ; r < nk ; r++)
        {
            if (root_cnt [r] > 0)
            {
                root_off [r] = cur_off ;
                cur_off += root_cnt [r] ;
                roots_list [n_roots++] = r ;
            }
        }
        Int *grouped  = (Int *) malloc ((size_t) (cur_off + 1) * sizeof (Int)) ;
        Int *fill_ptr = (Int *) malloc ((size_t) nk * sizeof (Int)) ;
        memcpy (fill_ptr, root_off, (size_t) nk * sizeof (Int)) ;
        for (Int k = 0 ; k < nk ; k++)
        {
            Int r = root_of [k] ;
            if (r >= 0) grouped [fill_ptr [r]++] = k ;
        }

        Int batch_start = n_tcols, batch_len = 0 ;
        long long batch_work = 0 ;
        for (Int ri = 0 ; ri < n_roots ; ri++)
        {
            Int r = roots_list [ri] ;
            Int cnt = root_cnt [r] ;
            long long rw = subw [r] ;
            if (n_tcols + cnt >= cap_tcols)
            {
                cap_tcols = (cap_tcols + cnt) * 2 ;
                ps->task_cols = (Int *) realloc (ps->task_cols, (size_t) cap_tcols * sizeof (Int)) ;
            }
            memcpy (ps->task_cols + n_tcols, grouped + root_off [r], (size_t) cnt * sizeof (Int)) ;
            n_tcols += cnt ;
            batch_len += cnt ;
            batch_work += rw ;
            if (batch_work >= 32768 || ri == n_roots - 1)
            {
                if (ps->n_tasks >= cap_tasks)
                {
                    cap_tasks *= 2 ;
                    ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
                }
                ps->tasks [ps->n_tasks++] = (KLUParTask) { 2, b, k1, batch_start, batch_len, batch_work } ;
                batch_start = n_tcols ;
                batch_len = 0 ;
                batch_work = 0 ;
            }
        }

        if (n_sep > 0)
        {
            KLUSepSched *ss = &ps->seps [ps->n_seps++] ;
            ss->block = b ;
            ss->k1 = k1 ;
            ss->nk = nk ;
            ss->n_sep = n_sep ;
            ss->sep_cols     = (Int *) malloc ((size_t) n_sep * sizeof (Int)) ;
            ss->sep_up_start = (Int *) malloc ((size_t) n_sep * sizeof (Int)) ;
            ss->sep_slot_1b  = (Int *) calloc ((size_t) nk, sizeof (Int)) ;
            ss->sep_done     = (uint32_t *) calloc ((size_t) n_sep * 16u, sizeof (uint32_t)) ;
            Int s = 0 ;
            for (Int k = 0 ; k < nk ; k++)
            {
                if (root_of [k] < 0)
                {
                    ss->sep_cols [s] = k ;
                    ss->sep_slot_1b [k] = s + 1 ;
                    s++ ;
                }
            }
            for (Int si = 0 ; si < n_sep ; si++)
            {
                Int k = ss->sep_cols [si] ;
                Int *Ui, ulen ;
                double *Ux ;
                GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                (void) Ux ;
                Int fst = ulen ;
                for (Int up = 0 ; up < ulen ; up++)
                {
                    if (ss->sep_slot_1b [Ui [up]] > 0) { fst = up ; break ; }
                }
                ss->sep_up_start [si] = fst ;
            }
        }

        free (uf) ; free (tpar) ; free (subw) ; free (root_of) ;
        free (root_cnt) ; free (root_off) ; free (roots_list) ;
        free (grouped) ; free (fill_ptr) ;
    }

    if (range_b0 >= 0)
    {
        if (ps->n_tasks >= cap_tasks)
        {
            cap_tasks *= 2 ;
            ps->tasks = (KLUParTask *) realloc (ps->tasks, (size_t) cap_tasks * sizeof (KLUParTask)) ;
        }
        ps->tasks [ps->n_tasks++] = (KLUParTask) { 1, range_b0, nblocks, 0, 0, range_work } ;
    }

    if (ps->n_tasks > 1)
    {
        qsort (ps->tasks, (size_t) ps->n_tasks, sizeof (KLUParTask), klu_cmp_task_desc) ;
    }
    ps->total_work = total_work ;
    return ps ;
}

static KLUParSched *klu_par_sched_get_or_create (KLU_symbolic *Symbolic, KLU_numeric *Numeric, int req_threads)
{
    KLUParSched *found = NULL ;
    KLUParSched *stale = NULL ;

    klu_par_spin_lock () ;
    for (int i = 0 ; i < g_klu_par_len ; i++)
    {
        KLUParSched *cand = g_klu_par_table [i] ;
        if (cand->owner == Numeric)
        {
            if (cand->owner_n == Numeric->n &&
                cand->owner_nblocks == Numeric->nblocks &&
                cand->owner_lnz == Numeric->lnz &&
                cand->owner_unz == Numeric->unz &&
                cand->owner_lubx == Numeric->LUbx)
            {
                found = cand ;
            }
            else
            {
                stale = cand ;
                g_klu_par_table [i] = g_klu_par_table [--g_klu_par_len] ;
            }
            break ;
        }
    }
    klu_par_spin_unlock () ;

    if (stale != NULL)
    {
        klu_par_sched_destroy (stale) ;
    }

    if (found == NULL)
    {
        found = klu_par_sched_build (Symbolic, Numeric, req_threads) ;
        if (found == NULL) return NULL ;
        klu_par_spin_lock () ;
        if (g_klu_par_len >= g_klu_par_cap)
        {
            int ncap = (g_klu_par_cap == 0) ? 16 : (g_klu_par_cap * 2) ;
            KLUParSched **ntab = (KLUParSched **) realloc (g_klu_par_table, (size_t) ncap * sizeof (KLUParSched *)) ;
            if (ntab != NULL)
            {
                g_klu_par_table = ntab ;
                g_klu_par_cap = ncap ;
            }
        }
        if (g_klu_par_len < g_klu_par_cap)
        {
            g_klu_par_table [g_klu_par_len++] = found ;
        }
        klu_par_spin_unlock () ;
    }

    if (req_threads > found->max_threads)
    {
        double *new_X = (double *) calloc ((size_t) req_threads * found->thr_stride, sizeof (double)) ;
        if (new_X == NULL) return NULL ;
        free (found->thr_X) ;
        found->thr_X = new_X ;
        found->max_threads = req_threads ;
    }
    return found ;
}

static inline void klu_par_refactor_col
(
    Int k, Int k1, Unit *LU,
    const Int *Lip, const Int *Llen, const Int *Uip, const Int *Ulen,
    const Int * restrict ref_blk_col, const Int * restrict ref_blk_p, const Int * restrict ref_blk_row,
    const Int * restrict Ai, const double * restrict Az, const double * restrict invRs,
    int scale_pos,
    double * restrict Udiag, double * restrict ref_inv_udiag,
    int use_partial, unsigned char * restrict col_dirty, double * restrict azp,
    double * restrict Xr,
    const Int * restrict sep_slot_1b, uint32_t * restrict sep_done,
    Int sep_up_start, uint32_t cur_epoch, Int my_sep_idx,
    int halt_if_sing, volatile int *abort_sing_p, Int *min_sing_col
)
{
    Int *Ui, *Li ;
    double *Ux, *Lx ;
    Int ulen, llen, p, up ;

    GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;

    if (use_partial)
    {
        Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;
        int dirty = 0 ;
        for (p = t0 ; p < t1 ; p++)
        {
            Int idx = ref_blk_p [p] ;
            if (Az [idx] != azp [idx]) { dirty = 1 ; break ; }
        }
        if (!dirty)
        {
            if (sep_slot_1b == NULL)
            {
                for (up = 0 ; up < ulen ; up++)
                {
                    if (col_dirty [Ui [up]]) { dirty = 1 ; break ; }
                }
            }
            else
            {
                for (up = 0 ; up < sep_up_start ; up++)
                {
                    if (col_dirty [Ui [up]]) { dirty = 1 ; break ; }
                }
                if (!dirty)
                {
                    for (up = sep_up_start ; up < ulen ; up++)
                    {
                        Int j = Ui [up] ;
                        Int sl = sep_slot_1b [j] ;
                        if (sl > 0)
                        {
                            const uint32_t *flagp = &sep_done [(size_t) (sl - 1) * 16u] ;
                            while (__atomic_load_n (flagp, __ATOMIC_ACQUIRE) != cur_epoch)
                            {
#if defined(__x86_64__)
                                __builtin_ia32_pause () ;
#endif
                            }
                        }
                        if (col_dirty [j]) { dirty = 1 ; break ; }
                    }
                }
            }
        }
        if (!dirty)
        {
            col_dirty [k] = 0 ;
            if (my_sep_idx >= 0)
            {
                __atomic_store_n (&sep_done [(size_t) my_sep_idx * 16u], cur_epoch, __ATOMIC_RELEASE) ;
            }
            return ;
        }
        col_dirty [k] = 1 ;
        for (p = t0 ; p < t1 ; p++)
        {
            Int idx = ref_blk_p [p] ;
            double v = Az [idx] ;
            azp [idx] = v ;
            Xr [ref_blk_row [p]] = v * invRs [Ai [idx]] ;
        }
    }
    else if (scale_pos)
    {
        Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;
        for (p = t0 ; p < t1 ; p++)
        {
            Int idx = ref_blk_p [p] ;
            Xr [ref_blk_row [p]] = Az [idx] * invRs [Ai [idx]] ;
        }
    }
    else
    {
        Int t0 = ref_blk_col [k + k1], t1 = ref_blk_col [k + k1 + 1] ;
        for (p = t0 ; p < t1 ; p++)
        {
            Xr [ref_blk_row [p]] = Az [ref_blk_p [p]] ;
        }
    }

    Int fast_end = (sep_slot_1b == NULL) ? ulen : sep_up_start ;
    for (up = 0 ; up < fast_end ; up++)
    {
        Int j = Ui [up] ;
        double ujk = Xr [j] ;
        Xr [j] = 0.0 ;
        Ux [up] = ujk ;
        if (ujk != 0.0)
        {
            GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
            const Int * restrict Lir = Li ;
            const double * restrict Lxr = Lx ;
            for (p = 0 ; p + 3 < llen ; p += 4)
            {
                Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
                double x0 = Xr [i0], x1 = Xr [i1], x2 = Xr [i2], x3 = Xr [i3] ;
                x0 -= Lxr [p]     * ujk ;
                x1 -= Lxr [p + 1] * ujk ;
                x2 -= Lxr [p + 2] * ujk ;
                x3 -= Lxr [p + 3] * ujk ;
                Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
            }
            for ( ; p < llen ; p++) Xr [Lir [p]] -= Lxr [p] * ujk ;
        }
    }
    for (up = fast_end ; up < ulen ; up++)
    {
        Int j = Ui [up] ;
        Int sl = sep_slot_1b [j] ;
        if (sl > 0)
        {
            const uint32_t *flagp = &sep_done [(size_t) (sl - 1) * 16u] ;
            while (__atomic_load_n (flagp, __ATOMIC_ACQUIRE) != cur_epoch)
            {
#if defined(__x86_64__)
                __builtin_ia32_pause () ;
#endif
            }
        }
        double ujk = Xr [j] ;
        Xr [j] = 0.0 ;
        Ux [up] = ujk ;
        if (ujk != 0.0)
        {
            GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
            const Int * restrict Lir = Li ;
            const double * restrict Lxr = Lx ;
            for (p = 0 ; p + 3 < llen ; p += 4)
            {
                Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
                double x0 = Xr [i0], x1 = Xr [i1], x2 = Xr [i2], x3 = Xr [i3] ;
                x0 -= Lxr [p]     * ujk ;
                x1 -= Lxr [p + 1] * ujk ;
                x2 -= Lxr [p + 2] * ujk ;
                x3 -= Lxr [p + 3] * ujk ;
                Xr [i0] = x0 ; Xr [i1] = x1 ; Xr [i2] = x2 ; Xr [i3] = x3 ;
            }
            for ( ; p < llen ; p++) Xr [Lir [p]] -= Lxr [p] * ujk ;
        }
    }

    double ukk = Xr [k] ;
    Xr [k] = 0.0 ;
    if (ukk == 0.0)
    {
        if (k + k1 < *min_sing_col) *min_sing_col = k + k1 ;
        if (halt_if_sing) __atomic_store_n (abort_sing_p, 1, __ATOMIC_RELAXED) ;
    }
    Udiag [k + k1] = ukk ;
    GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
    if (ukk != 0.0)
    {
        double inv_ukk = 1.0 / ukk ;
        if (ref_inv_udiag != NULL) ref_inv_udiag [k + k1] = inv_ukk ;
        if (llen > 0)
        {
            const Int * restrict Lir = Li ;
            double * restrict Lxr = Lx ;
            for (p = 0 ; p + 3 < llen ; p += 4)
            {
                Int i0 = Lir [p], i1 = Lir [p + 1], i2 = Lir [p + 2], i3 = Lir [p + 3] ;
                double x0 = Xr [i0], x1 = Xr [i1], x2 = Xr [i2], x3 = Xr [i3] ;
                Xr [i0] = 0.0 ; Xr [i1] = 0.0 ; Xr [i2] = 0.0 ; Xr [i3] = 0.0 ;
                Lxr [p]     = x0 * inv_ukk ;
                Lxr [p + 1] = x1 * inv_ukk ;
                Lxr [p + 2] = x2 * inv_ukk ;
                Lxr [p + 3] = x3 * inv_ukk ;
            }
            for ( ; p < llen ; p++)
            {
                Int i = Lir [p] ;
                Lxr [p] = Xr [i] * inv_ukk ;
                Xr [i] = 0.0 ;
            }
        }
    }
    else
    {
        for (p = 0 ; p < llen ; p++)
        {
            Int i = Li [p] ;
            Lx [p] = Xr [i] / ukk ;
            Xr [i] = 0.0 ;
        }
    }

    if (my_sep_idx >= 0)
    {
        __atomic_store_n (&sep_done [(size_t) my_sep_idx * 16u], cur_epoch, __ATOMIC_RELEASE) ;
    }
}

static Int klu_refactor_parallel_exec
(
    const Int *Ap, const Int *Ai, const double *Az,
    KLU_symbolic *Symbolic, KLU_numeric *Numeric, KLU_common *Common,
    KLUParSched *ps, int eff_threads, int use_partial, int partial_disabled
)
{
    Int n = Symbolic->n ;
    Int nz = Ap [n] ;
    Int scale = Common->scale ;
    int scale_pos = (scale > 0) ? 1 : 0 ;
    int halt_if_sing = Common->halt_if_singular ? 1 : 0 ;

    double *Rs = Numeric->Rs ;
    double *Xwork = (double *) Numeric->Xwork ;
    double *invRs = use_partial ? Numeric->ref_inv_rs : (scale_pos ? (Xwork + n) : NULL) ;

    uint32_t cur_epoch = ++ps->epoch ;
    if (cur_epoch == 0)
    {
        for (Int gi = 0 ; gi < ps->n_seps ; gi++)
        {
            memset (ps->seps [gi].sep_done, 0, (size_t) ps->seps [gi].n_sep * 16u * sizeof (uint32_t)) ;
        }
        cur_epoch = ++ps->epoch ;
    }

    const Int * restrict ref_off_p   = Numeric->ref_off_p ;
    const Int * restrict ref_blk_col = Numeric->ref_blk_col ;
    const Int * restrict ref_blk_p   = Numeric->ref_blk_p ;
    const Int * restrict ref_blk_row = Numeric->ref_blk_row ;
    const Int *R = Symbolic->R ;
    double * restrict Offx = (double *) Numeric->Offx ;
    double * restrict Udiag = (double *) Numeric->Udiag ;
    double * restrict ref_inv_udiag = Numeric->ref_inv_udiag ;
    Unit **LUbx = (Unit **) Numeric->LUbx ;
    Int npoff = Numeric->ref_poff ;

    Int min_sing_col = n ;
    volatile int abort_sing = 0 ;

    #pragma omp parallel num_threads(eff_threads) reduction(min:min_sing_col)
    {
        int tid = omp_get_thread_num () ;
        int nth = omp_get_num_threads () ;
        double * restrict Xr = ps->thr_X + (size_t) tid * ps->thr_stride ;

        /* 1. Row scaling (when scale > 0 and not reusing partial invRs) */
        if (scale_pos && !use_partial)
        {
            #pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++) Rs [k] = 0.0 ;

            if (scale >= 2)
            {
                uint64_t * restrict Rs_u64 = (uint64_t *) Rs ;
                #pragma omp for schedule(static)
                for (Int p = 0 ; p < nz ; p++)
                {
                    double a = fabs (Az [p]) ;
                    if (a > 0.0)
                    {
                        uint64_t ua ;
                        memcpy (&ua, &a, sizeof (ua)) ;
                        uint64_t *slot = &Rs_u64 [Ai [p]] ;
                        uint64_t cur = __atomic_load_n (slot, __ATOMIC_RELAXED) ;
                        while (ua > cur)
                        {
                            if (__atomic_compare_exchange_n (slot, &cur, ua, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                                break ;
                        }
                    }
                }
            }
            else
            {
                /* scale == 1: preserve exact sequential sum order */
                #pragma omp single
                {
                    for (Int p = 0 ; p < nz ; p++) Rs [Ai [p]] += fabs (Az [p]) ;
                }
            }

            #pragma omp for schedule(static)
            for (Int k = 0 ; k < n ; k++)
            {
                double rk = Rs [k] ;
                if (rk == 0.0) { Rs [k] = 1.0 ; invRs [k] = 1.0 ; }
                else invRs [k] = 1.0 / rk ;
            }
        }

        /* 2. Off-diagonal block scaling */
        if (use_partial)
        {
            double * restrict azp = Numeric->ref_az_prev ;
            #pragma omp for schedule(static) nowait
            for (Int p = 0 ; p < npoff ; p++)
            {
                Int idx = ref_off_p [p] ;
                double v = Az [idx] ;
                if (v != azp [idx])
                {
                    azp [idx] = v ;
                    Offx [p] = v * invRs [Ai [idx]] ;
                }
            }
        }
        else if (scale_pos)
        {
            #pragma omp for schedule(static) nowait
            for (Int p = 0 ; p < npoff ; p++)
            {
                Int idx = ref_off_p [p] ;
                Offx [p] = Az [idx] * invRs [Ai [idx]] ;
            }
        }
        else
        {
            #pragma omp for schedule(static) nowait
            for (Int p = 0 ; p < npoff ; p++)
            {
                Offx [p] = Az [ref_off_p [p]] ;
            }
        }

        /* 3. Singleton blocks (nk == 1) */
        #pragma omp for schedule(static) nowait
        for (Int s = 0 ; s < ps->n_single ; s++)
        {
            Int k1 = ps->single_k1 [s] ;
            Int t0 = ref_blk_col [k1], t1 = ref_blk_col [k1 + 1] ;
            if (use_partial && t0 + 1 == t1)
            {
                Int idx = ref_blk_p [t0] ;
                double v = Az [idx] ;
                if (v != Numeric->ref_az_prev [idx])
                {
                    double u = v * invRs [Ai [idx]] ;
                    Numeric->ref_az_prev [idx] = v ;
                    Udiag [k1] = u ;
                    if (ref_inv_udiag != NULL && u != 0.0)
                        ref_inv_udiag [k1] = 1.0 / u ;
                }
                continue ;
            }
            double sv = 0.0 ;
            if (scale_pos)
            {
                for (Int p = t0 ; p < t1 ; p++)
                {
                    Int idx = ref_blk_p [p] ;
                    sv = Az [idx] * invRs [Ai [idx]] ;
                    if (use_partial) Numeric->ref_az_prev [idx] = Az [idx] ;
                }
            }
            else
            {
                for (Int p = t0 ; p < t1 ; p++)
                {
                    sv = Az [ref_blk_p [p]] ;
                }
            }
            Udiag [k1] = sv ;
            if (ref_inv_udiag != NULL)
                ref_inv_udiag [k1] = (sv != 0.0) ? (1.0 / sv) : 0.0 ;
        }

        /* 4. Tier 1: LPT-scheduled independent blocks & subtrees */
        #pragma omp for schedule(dynamic, 1)
        for (Int ti = 0 ; ti < ps->n_tasks ; ti++)
        {
            if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                continue ;
            KLUParTask wt = ps->tasks [ti] ;
            double * restrict azp = Numeric->ref_az_prev ;
            if (wt.kind == 0)
            {
                Int k1 = wt.k1 ;
                Unit *LU = LUbx [wt.block] ;
                const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                unsigned char * restrict col_dirty = Numeric->ref_dirty ? (Numeric->ref_dirty + k1) : NULL ;
                for (Int k = 0 ; k < wt.col_len ; k++)
                {
                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                    klu_par_refactor_col (k, k1, LU, Lip, Llen, Uip, Ulen,
                        ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs, scale_pos,
                        Udiag, ref_inv_udiag, use_partial, col_dirty, azp, Xr,
                        NULL, NULL, 0, cur_epoch, -1, halt_if_sing, &abort_sing, &min_sing_col) ;
                }
            }
            else if (wt.kind == 1)
            {
                for (Int b = wt.block ; b < wt.k1 ; b++)
                {
                    Int k1 = R [b], nk = R [b + 1] - k1 ;
                    if (nk <= 1) continue ;
                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                    Unit *LU = LUbx [b] ;
                    const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                    const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                    unsigned char * restrict col_dirty = Numeric->ref_dirty ? (Numeric->ref_dirty + k1) : NULL ;
                    for (Int k = 0 ; k < nk ; k++)
                    {
                        if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                        klu_par_refactor_col (k, k1, LU, Lip, Llen, Uip, Ulen,
                            ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs, scale_pos,
                            Udiag, ref_inv_udiag, use_partial, col_dirty, azp, Xr,
                            NULL, NULL, 0, cur_epoch, -1, halt_if_sing, &abort_sing, &min_sing_col) ;
                    }
                }
            }
            else
            {
                Int k1 = wt.k1 ;
                Unit *LU = LUbx [wt.block] ;
                const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
                const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
                unsigned char * restrict col_dirty = Numeric->ref_dirty ? (Numeric->ref_dirty + k1) : NULL ;
                const Int *cols = ps->task_cols + wt.col_start ;
                for (Int ci = 0 ; ci < wt.col_len ; ci++)
                {
                    if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)) break ;
                    klu_par_refactor_col (cols [ci], k1, LU, Lip, Llen, Uip, Ulen,
                        ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs, scale_pos,
                        Udiag, ref_inv_udiag, use_partial, col_dirty, azp, Xr,
                        NULL, NULL, 0, cur_epoch, -1, halt_if_sing, &abort_sing, &min_sing_col) ;
                }
            }
        }
        /* Implicit barrier guarantees all subtree columns are complete */

        /* 5. Tier 2: Pipelined wavefront across giant-block separator columns */
        for (Int gi = 0 ; gi < ps->n_seps ; gi++)
        {
            KLUSepSched *ss = &ps->seps [gi] ;
            Int k1 = ss->k1, n_sep = ss->n_sep ;
            Unit *LU = LUbx [ss->block] ;
            const Int *Lip = Numeric->Lip + k1, *Llen = Numeric->Llen + k1 ;
            const Int *Uip = Numeric->Uip + k1, *Ulen = Numeric->Ulen + k1 ;
            unsigned char * restrict col_dirty = Numeric->ref_dirty ? (Numeric->ref_dirty + k1) : NULL ;
            double * restrict azp = Numeric->ref_az_prev ;

            for (Int si = tid ; si < n_sep ; si += nth)
            {
                if (halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED))
                {
                    __atomic_store_n (&ss->sep_done [(size_t) si * 16u], cur_epoch, __ATOMIC_RELEASE) ;
                    continue ;
                }
                klu_par_refactor_col (ss->sep_cols [si], k1, LU, Lip, Llen, Uip, Ulen,
                    ref_blk_col, ref_blk_p, ref_blk_row, Ai, Az, invRs, scale_pos,
                    Udiag, ref_inv_udiag, use_partial, col_dirty, azp, Xr,
                    ss->sep_slot_1b, ss->sep_done, ss->sep_up_start [si],
                    cur_epoch, si, halt_if_sing, &abort_sing, &min_sing_col) ;
            }
            #pragma omp barrier
        }

        /* 6. Permute Rs and populate partial-refactor caches */
        if (scale_pos && !use_partial && !(halt_if_sing && __atomic_load_n (&abort_sing, __ATOMIC_RELAXED)))
        {
            const Int * restrict Pnum = Numeric->Pnum ;
            if (!partial_disabled && min_sing_col >= n &&
                Numeric->ref_az_prev != NULL && Numeric->ref_inv_rs != NULL &&
                Numeric->ref_inv_rs_perm != NULL && Numeric->ref_dirty != NULL)
            {
                #pragma omp for schedule(static)
                for (Int k = 0 ; k < n ; k++)
                {
                    Numeric->ref_inv_rs [k] = invRs [k] ;
                    Numeric->ref_inv_rs_perm [k] = invRs [Pnum [k]] ;
                    Xwork [k] = Rs [Pnum [k]] ;
                }
                #pragma omp for schedule(static) nowait
                for (Int k = 0 ; k < n ; k++) Rs [k] = Xwork [k] ;
                #pragma omp for schedule(static)
                for (Int p = 0 ; p < nz ; p++) Numeric->ref_az_prev [p] = Az [p] ;
            }
            else
            {
                #pragma omp for schedule(static)
                for (Int k = 0 ; k < n ; k++) Xwork [k] = Rs [Pnum [k]] ;
                #pragma omp for schedule(static)
                for (Int k = 0 ; k < n ; k++) Rs [k] = Xwork [k] ;
            }
        }
    }

    if (min_sing_col < n)
    {
        Common->status = KLU_SINGULAR ;
        Common->numerical_rank = min_sing_col ;
        Common->singular_col = Symbolic->Q [min_sing_col] ;
        if (halt_if_sing)
        {
            Numeric->ref_prev_valid = 0 ;
            Numeric->ref_inv_udiag_valid = 0 ;
            return (FALSE) ;
        }
    }
    else if (scale_pos && !use_partial && !partial_disabled &&
             Numeric->ref_az_prev != NULL && Numeric->ref_inv_rs != NULL &&
             Numeric->ref_inv_rs_perm != NULL && Numeric->ref_dirty != NULL)
    {
        Numeric->ref_prev_valid = 1 ;
    }

    if (Common->status == KLU_OK && scale_pos && Numeric->ref_inv_udiag != NULL)
        Numeric->ref_inv_udiag_valid = 1 ;
    else
        Numeric->ref_inv_udiag_valid = 0 ;

    return (TRUE) ;
}

#endif /* !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL && defined(USE_OMP) */


/* ========================================================================== */
/* === KLU_refactor ========================================================= */
/* ========================================================================== */

Int KLU_refactor        /* returns TRUE if successful, FALSE otherwise */
(
    /* inputs, not modified */
    Int Ap [ ],         /* size n+1, column pointers */
    Int Ai [ ],         /* size nz, row indices */
    double Ax [ ],
    KLU_symbolic *Symbolic,

    /* input/output */
    KLU_numeric *Numeric,
    KLU_common  *Common
)
{
    Entry ukk, ujk, s ;
    Entry *Offx, *Lx, *Ux, *X, *Az, *Udiag ;
    double *Rs ;
    Int *P, *Q, *R, *Pnum, *Offp, *Offi, *Ui, *Li, *Pinv, *Lip, *Uip, *Llen,
        *Ulen ;
    Unit **LUbx ;
    Unit *LU ;
    Int k1, k2, nk, k, block, oldcol, pend, oldrow, n, p, newrow, scale,
        nblocks, poff, i, j, up, ulen, llen, maxblock, nzoff ;

    /* ---------------------------------------------------------------------- */
    /* check inputs */
    /* ---------------------------------------------------------------------- */

    if (Common == NULL)
    {
        return (FALSE) ;
    }
    if (Common->status == KLU_EMPTY_MATRIX)
    {
        return (FALSE) ;
    }
    Common->status = KLU_OK ;

    if (Numeric == NULL)
    {
        /* invalid Numeric object */
        Common->status = KLU_INVALID ;
        return (FALSE) ;
    }

    Common->numerical_rank = EMPTY ;
    Common->singular_col = EMPTY ;

    Az = (Entry *) Ax ;

    /* ---------------------------------------------------------------------- */
    /* get the contents of the Symbolic object */
    /* ---------------------------------------------------------------------- */

    n = Symbolic->n ;
    P = Symbolic->P ;
    Q = Symbolic->Q ;
    R = Symbolic->R ;
    nblocks = Symbolic->nblocks ;
    maxblock = Symbolic->maxblock ;

    /* ---------------------------------------------------------------------- */
    /* get the contents of the Numeric object */
    /* ---------------------------------------------------------------------- */

    Pnum = Numeric->Pnum ;
    Offp = Numeric->Offp ;
    Offi = Numeric->Offi ;
    Offx = (Entry *) Numeric->Offx ;

    LUbx = (Unit **) Numeric->LUbx ;

    scale = Common->scale ;
    if (scale > 0)
    {
        /* factorization was not scaled, but refactorization is scaled */
        if (Numeric->Rs == NULL)
        {
            Numeric->Rs = KLU_malloc (n, sizeof (double), Common) ;
            if (Common->status < KLU_OK)
            {
                Common->status = KLU_OUT_OF_MEMORY ;
                return (FALSE) ;
            }
        }
    }
    else
    {
        /* no scaling for refactorization; ensure Numeric->Rs is freed.  This
         * does nothing if Numeric->Rs is already NULL. */
        Numeric->Rs = KLU_free (Numeric->Rs, n, sizeof (double), Common) ;
    }
    Rs = Numeric->Rs ;

    Pinv = Numeric->Pinv ;
    X = (Entry *) Numeric->Xwork ;
    Common->nrealloc = 0 ;
    Udiag = Numeric->Udiag ;
    nzoff = Symbolic->nzoff ;

    /* ---------------------------------------------------------------------- */
    /* check the input matrix & build lazy scatter map                        */
    /* ---------------------------------------------------------------------- */

    double *invRs = NULL ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
    static int partial_init = 0, partial_disabled = 0, par_disabled = 0 ;
    if (!partial_init)
    {
        partial_disabled = (getenv ("NGSPICE_NO_PARTIAL_KLU") != NULL) ;
        par_disabled     = (getenv ("NGSPICE_NO_PAR_KLU") != NULL) ;
        partial_init = 1 ;
    }
    int use_partial = (!partial_disabled && scale > 0 &&
        Numeric->ref_prev_valid && Numeric->ref_blk_col != NULL &&
        n > 0 && Ap != NULL && Ai != NULL && Az != NULL && Rs != NULL &&
        Ap [0] == 0 && Ap [n] == Numeric->ref_nz &&
        Numeric->ref_az_prev != NULL && Numeric->ref_inv_rs != NULL &&
        Numeric->ref_dirty != NULL) ;
#else
    int use_partial = 0 ;
#endif

    if (scale > 0)
    {
        if (n <= 0 || Ap == NULL || Ai == NULL || Az == NULL || Rs == NULL ||
            Ap [0] != 0 || Ap [n] < 0)
        {
            Common->status = KLU_INVALID ;
            return (FALSE) ;
        }
    }
    else if (scale == 0)
    {
        if (n <= 0 || Ap == NULL || Ai == NULL || Az == NULL ||
            Ap [0] != 0 || Ap [n] < 0)
        {
            Common->status = KLU_INVALID ;
            return (FALSE) ;
        }
    }

#if NGSPICE_OPT_GENERAL
    if (Numeric->ref_blk_col == NULL && n > 0 && Ap != NULL && Ai != NULL &&
        Ap [0] == 0 && Ap [n] >= 0)
    {
        Int nz_map = Ap [n] ;
        Int *r_off_p   = KLU_malloc (nzoff + 1, sizeof (Int), Common) ;
        Int *r_blk_col = KLU_malloc (n + 1, sizeof (Int), Common) ;
        Int *r_blk_p   = KLU_malloc (nz_map + 1, sizeof (Int), Common) ;
        Int *r_blk_row = KLU_malloc (nz_map + 1, sizeof (Int), Common) ;
        if (r_off_p != NULL && r_blk_col != NULL && r_blk_p != NULL &&
            r_blk_row != NULL && Common->status >= KLU_OK)
        {
            Int poff_b = 0, bidx = 0 ;
            for (block = 0 ; block < nblocks ; block++)
            {
                k1 = R [block] ;
                k2 = R [block+1] ;
                for (k = k1 ; k < k2 ; k++)
                {
                    r_blk_col [k] = bidx ;
                    oldcol = Q [k] ;
                    pend = Ap [oldcol+1] ;
                    for (p = Ap [oldcol] ; p < pend ; p++)
                    {
                        newrow = Pinv [Ai [p]] - k1 ;
                        if (newrow < 0 && poff_b < nzoff)
                        {
                            r_off_p [poff_b++] = p ;
                        }
                        else
                        {
                            r_blk_p [bidx] = p ;
                            r_blk_row [bidx] = newrow ;
                            bidx++ ;
                        }
                    }
                }
            }
            r_blk_col [n] = bidx ;
            Numeric->ref_nz = nz_map ;
            Numeric->ref_poff = poff_b ;
            Numeric->ref_off_p = r_off_p ;
            Numeric->ref_blk_col = r_blk_col ;
            Numeric->ref_blk_p = r_blk_p ;
            Numeric->ref_blk_row = r_blk_row ;
#ifndef COMPLEX
            Numeric->ref_inv_udiag = KLU_malloc (n + 1, sizeof (double), Common) ;
            if (Numeric->ref_inv_udiag == NULL || Common->status < KLU_OK)
            {
                KLU_free (Numeric->ref_inv_udiag, n + 1, sizeof (double), Common) ;
                Numeric->ref_inv_udiag = NULL ;
                Common->status = KLU_OK ;
            }
            if (!partial_disabled)
            {
                Numeric->ref_az_prev     = KLU_malloc (nz_map + 1, sizeof (double), Common) ;
                Numeric->ref_inv_rs      = KLU_malloc (n + 1, sizeof (double), Common) ;
                Numeric->ref_inv_rs_perm = KLU_malloc (n + 1, sizeof (double), Common) ;
                Numeric->ref_dirty       = KLU_malloc (n + 1, sizeof (unsigned char), Common) ;
                if (Numeric->ref_az_prev == NULL || Numeric->ref_inv_rs == NULL ||
                    Numeric->ref_inv_rs_perm == NULL || Numeric->ref_dirty == NULL ||
                    Common->status < KLU_OK)
                {
                    KLU_free (Numeric->ref_az_prev,     nz_map + 1, sizeof (double), Common) ;
                    KLU_free (Numeric->ref_inv_rs,      n + 1, sizeof (double), Common) ;
                    KLU_free (Numeric->ref_inv_rs_perm, n + 1, sizeof (double), Common) ;
                    KLU_free (Numeric->ref_dirty,       n + 1, sizeof (unsigned char), Common) ;
                    Numeric->ref_az_prev     = NULL ;
                    Numeric->ref_inv_rs      = NULL ;
                    Numeric->ref_inv_rs_perm = NULL ;
                    Numeric->ref_dirty       = NULL ;
                    Common->status = KLU_OK ;
                }
            }
#endif
        }
        else
        {
            KLU_free (r_off_p,   nzoff + 1, sizeof (Int), Common) ;
            KLU_free (r_blk_col, n + 1, sizeof (Int), Common) ;
            KLU_free (r_blk_p,   nz_map + 1, sizeof (Int), Common) ;
            KLU_free (r_blk_row, nz_map + 1, sizeof (Int), Common) ;
            Common->status = KLU_OK ;
        }
    }

    const Int * restrict ref_off_p   = Numeric->ref_off_p ;
    const Int * restrict ref_blk_col = Numeric->ref_blk_col ;
    const Int * restrict ref_blk_p   = Numeric->ref_blk_p ;
    const Int * restrict ref_blk_row = Numeric->ref_blk_row ;
    int have_ref_map = (n > 0 && Ap != NULL && Numeric->ref_blk_col != NULL && Numeric->ref_nz == Ap [n]) ;
#else
    const Int * restrict ref_off_p   = NULL ;
    const Int * restrict ref_blk_col = NULL ;
    const Int * restrict ref_blk_p   = NULL ;
    const Int * restrict ref_blk_row = NULL ;
    int have_ref_map = 0 ;
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL && defined(USE_OMP)
    if (!par_disabled && n >= 2048 && scale >= 0 && have_ref_map &&
        (long long) Numeric->lnz + (long long) Numeric->unz >= 100000LL &&
        !omp_in_parallel ())
    {
        int max_t = omp_get_max_threads () ;
        if (max_t > 1)
        {
            KLUParSched *ps = klu_par_sched_get_or_create (Symbolic, Numeric, max_t) ;
            if (ps != NULL && ps->total_work >= 250000LL)
            {
                long long w_cap = ps->total_work / 120000LL ;
                if (w_cap < 2) w_cap = 2 ;
                int eff_t = (w_cap < (long long) max_t) ? (int) w_cap : max_t ;
                if (ps->total_work < 100000000LL && eff_t > 32) eff_t = 32 ;
                else if (ps->total_work < 2000000000LL && eff_t > 48) eff_t = 48 ;
                return klu_refactor_parallel_exec (Ap, Ai, Az, Symbolic, Numeric,
                    Common, ps, eff_t, use_partial, partial_disabled) ;
            }
        }
    }
#endif

    /* do no scale, or check the input matrix, if scale < 0 */
    if (scale > 0)
    {
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
        if (use_partial)
        {
            invRs = Numeric->ref_inv_rs ;
        }
        else
#endif
        {
        Int nz = Ap [n] ;
        for (k = 0 ; k < n ; k++)
        {
            Rs [k] = 0.0 ;
        }
        if (scale == 1)
        {
            const Int * restrict Air = Ai ;
            double * restrict Rsr = Rs ;
            for (p = 0 ; p < nz ; p++)
            {
                double a ;
#ifndef COMPLEX
                a = fabs (Az [p]) ;
#else
                ABS (a, Az [p]) ;
#endif
                Rsr [Air [p]] += a ;
            }
        }
        else
        {
            const Int * restrict Air = Ai ;
            double * restrict Rsr = Rs ;
            for (p = 0 ; p < nz ; p++)
            {
                double a ;
#ifndef COMPLEX
                a = fabs (Az [p]) ;
#else
                ABS (a, Az [p]) ;
#endif
                Int r = Air [p] ;
                double cur = Rsr [r] ;
                Rsr [r] = (a > cur) ? a : cur ;
            }
        }
        /* Numeric->Xwork has size 4*n Entry's; X[0..n-1] is used for scatter,
         * and Iwork is unused during refactor, so (double*)(X + n) has >= 3*n doubles. */
        invRs = (double *) (X + n) ;
        for (k = 0 ; k < n ; k++)
        {
            double rk = Rs [k] ;
            if (rk == 0.0)
            {
                Rs [k] = 1.0 ;
                invRs [k] = 1.0 ;
            }
            else
            {
                invRs [k] = 1.0 / rk ;
            }
        }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* clear workspace X */
    /* ---------------------------------------------------------------------- */

    for (k = 0 ; k < maxblock ; k++)
    {
        /* X [k] = 0 */
        CLEAR (X [k]) ;
    }

    poff = 0 ;

    /* ---------------------------------------------------------------------- */
    /* factor each block */
    /* ---------------------------------------------------------------------- */

    if (scale <= 0)
    {

        /* ------------------------------------------------------------------ */
        /* no scaling */
        /* ------------------------------------------------------------------ */

        if (have_ref_map)
        {
            Int npoff = Numeric->ref_poff ;
            for (p = 0 ; p < npoff ; p++)
            {
                Offx [p] = Az [ref_off_p [p]] ;
            }
            poff = npoff ;
        }

        for (block = 0 ; block < nblocks ; block++)
        {

            /* -------------------------------------------------------------- */
            /* the block is from rows/columns k1 to k2-1 */
            /* -------------------------------------------------------------- */

            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;

            if (nk == 1)
            {

                /* ---------------------------------------------------------- */
                /* singleton case */
                /* ---------------------------------------------------------- */

                CLEAR (s) ;
                if (have_ref_map)
                {
                    Int t0 = ref_blk_col [k1] ;
                    Int t1 = ref_blk_col [k1 + 1] ;
                    for (p = t0 ; p < t1 ; p++)
                    {
                        s = Az [ref_blk_p [p]] ;
                    }
                }
                else
                {
                    oldcol = Q [k1] ;
                    pend = Ap [oldcol+1] ;
                    for (p = Ap [oldcol] ; p < pend ; p++)
                    {
                        newrow = Pinv [Ai [p]] - k1 ;
                        if (newrow < 0 && poff < nzoff)
                        {
                            /* entry in off-diagonal block */
                            Offx [poff] = Az [p] ;
                            poff++ ;
                        }
                        else
                        {
                            /* singleton */
                            s = Az [p] ;
                        }
                    }
                }
                Udiag [k1] = s ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                if (Numeric->ref_inv_udiag != NULL)
                    Numeric->ref_inv_udiag [k1] = (s != 0.0) ? (1.0 / s) : 0.0 ;
#endif

            }
            else
            {

                /* ---------------------------------------------------------- */
                /* construct and factor the kth block */
                /* ---------------------------------------------------------- */

                Lip  = Numeric->Lip  + k1 ;
                Llen = Numeric->Llen + k1 ;
                Uip  = Numeric->Uip  + k1 ;
                Ulen = Numeric->Ulen + k1 ;
                LU = LUbx [block] ;

                for (k = 0 ; k < nk ; k++)
                {

                    /* ------------------------------------------------------ */
                    /* scatter kth column of the block into workspace X */
                    /* ------------------------------------------------------ */

                    if (have_ref_map)
                    {
                        Int t0 = ref_blk_col [k + k1] ;
                        Int t1 = ref_blk_col [k + k1 + 1] ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            X [ref_blk_row [p]] = Az [ref_blk_p [p]] ;
                        }
                    }
                    else
                    {
                        oldcol = Q [k+k1] ;
                        pend = Ap [oldcol+1] ;
                        for (p = Ap [oldcol] ; p < pend ; p++)
                        {
                            newrow = Pinv [Ai [p]] - k1 ;
                            if (newrow < 0 && poff < nzoff)
                            {
                                /* entry in off-diagonal block */
                                Offx [poff] = Az [p] ;
                                poff++ ;
                            }
                            else
                            {
                                /* (newrow,k) is an entry in the block */
                                X [newrow] = Az [p] ;
                            }
                        }
                    }

                    /* ------------------------------------------------------ */
                    /* compute kth column of U, and update kth column of A */
                    /* ------------------------------------------------------ */

                    GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                    for (up = 0 ; up < ulen ; up++)
                    {
                        j = Ui [up] ;
                        ujk = X [j] ;
                        /* X [j] = 0 */
                        CLEAR (X [j]) ;
                        Ux [up] = ujk ;
                        if (IS_NONZERO (ujk))
                        {
                            GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                            double * restrict Xr = X ;
                            const Int * restrict Lir = Li ;
                            const double * restrict Lxr = Lx ;
                            for (p = 0 ; p + 3 < llen ; p += 4)
                            {
                                Int i0 = Lir [p] ;
                                Int i1 = Lir [p + 1] ;
                                Int i2 = Lir [p + 2] ;
                                Int i3 = Lir [p + 3] ;
                                double x0 = Xr [i0] ;
                                double x1 = Xr [i1] ;
                                double x2 = Xr [i2] ;
                                double x3 = Xr [i3] ;
                                x0 -= Lxr [p]     * ujk ;
                                x1 -= Lxr [p + 1] * ujk ;
                                x2 -= Lxr [p + 2] * ujk ;
                                x3 -= Lxr [p + 3] * ujk ;
                                Xr [i0] = x0 ;
                                Xr [i1] = x1 ;
                                Xr [i2] = x2 ;
                                Xr [i3] = x3 ;
                            }
                            for ( ; p < llen ; p++)
                            {
                                Xr [Lir [p]] -= Lxr [p] * ujk ;
                            }
#else
                            for (p = 0 ; p < llen ; p++)
                            {
                                /* X [Li [p]] -= Lx [p] * ujk */
                                MULT_SUB (X [Li [p]], Lx [p], ujk) ;
                            }
#endif
                        }
                    }
                    /* get the diagonal entry of U */
                    ukk = X [k] ;
                    /* X [k] = 0 */
                    CLEAR (X [k]) ;
                    /* singular case */
                    if (IS_ZERO (ukk))
                    {
                        /* matrix is numerically singular */
                        Common->status = KLU_SINGULAR ;
                        if (Common->numerical_rank == EMPTY)
                        {
                            Common->numerical_rank = k+k1 ;
                            Common->singular_col = Q [k+k1] ;
                        }
                        if (Common->halt_if_singular)
                        {
                            /* do not continue the factorization */
                            Numeric->ref_prev_valid = 0 ;
                            Numeric->ref_inv_udiag_valid = 0 ;
                            return (FALSE) ;
                        }
                    }
                    Udiag [k+k1] = ukk ;
                    /* gather and divide by pivot to get kth column of L */
                    GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (!IS_ZERO (ukk))
                    {
                        double inv_ukk = 1.0 / ukk ;
                        if (Numeric->ref_inv_udiag != NULL)
                            Numeric->ref_inv_udiag [k + k1] = inv_ukk ;
                        if (llen > 0)
                        {
                            double * restrict Xr = X ;
                            const Int * restrict Lir = Li ;
                            double * restrict Lxr = Lx ;
                            for (p = 0 ; p + 3 < llen ; p += 4)
                            {
                                Int i0 = Lir [p] ;
                                Int i1 = Lir [p + 1] ;
                                Int i2 = Lir [p + 2] ;
                                Int i3 = Lir [p + 3] ;
                                double x0 = Xr [i0] ;
                                double x1 = Xr [i1] ;
                                double x2 = Xr [i2] ;
                                double x3 = Xr [i3] ;
                                Xr [i0] = 0.0 ;
                                Xr [i1] = 0.0 ;
                                Xr [i2] = 0.0 ;
                                Xr [i3] = 0.0 ;
                                Lxr [p]     = x0 * inv_ukk ;
                                Lxr [p + 1] = x1 * inv_ukk ;
                                Lxr [p + 2] = x2 * inv_ukk ;
                                Lxr [p + 3] = x3 * inv_ukk ;
                            }
                            for ( ; p < llen ; p++)
                            {
                                i = Lir [p] ;
                                Lxr [p] = Xr [i] * inv_ukk ;
                                Xr [i] = 0.0 ;
                            }
                        }
                    }
                    else
#endif
                    for (p = 0 ; p < llen ; p++)
                    {
                        i = Li [p] ;
                        DIV (Lx [p], X [i], ukk) ;
                        CLEAR (X [i]) ;
                    }

                }
            }
        }

    }
    else
    {

        /* ------------------------------------------------------------------ */
        /* scaling */
        /* ------------------------------------------------------------------ */

        if (have_ref_map)
        {
            Int npoff = Numeric->ref_poff ;
            const Int * restrict Air = Ai ;
            const double * restrict iRs = invRs ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
            if (use_partial)
            {
                double * restrict azp = Numeric->ref_az_prev ;
                for (p = 0 ; p < npoff ; p++)
                {
                    Int idx = ref_off_p [p] ;
                    double v = Az [idx] ;
                    if (v != azp [idx])
                    {
                        azp [idx] = v ;
                        Offx [p] = v * iRs [Air [idx]] ;
                    }
                }
            }
            else
#endif
            for (p = 0 ; p < npoff ; p++)
            {
                Int idx = ref_off_p [p] ;
                oldrow = Air [idx] ;
#ifndef COMPLEX
                Offx [p] = Az [idx] * iRs [oldrow] ;
#else
                Offx [p].Real = Az [idx].Real * iRs [oldrow] ;
                Offx [p].Imag = Az [idx].Imag * iRs [oldrow] ;
#endif
            }
            poff = npoff ;
        }

        for (block = 0 ; block < nblocks ; block++)
        {

            /* -------------------------------------------------------------- */
            /* the block is from rows/columns k1 to k2-1 */
            /* -------------------------------------------------------------- */

            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;

            if (nk == 1)
            {

                /* ---------------------------------------------------------- */
                /* singleton case */
                /* ---------------------------------------------------------- */

                CLEAR (s) ;
                if (have_ref_map)
                {
                    Int t0 = ref_blk_col [k1] ;
                    Int t1 = ref_blk_col [k1 + 1] ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (use_partial && t0 + 1 == t1)
                    {
                        Int idx = ref_blk_p [t0] ;
                        double v = Az [idx] ;
                        if (v != Numeric->ref_az_prev [idx])
                        {
                            double u = v * invRs [Ai [idx]] ;
                            Numeric->ref_az_prev [idx] = v ;
                            Udiag [k1] = u ;
                            if (Numeric->ref_inv_udiag != NULL && u != 0.0)
                                Numeric->ref_inv_udiag [k1] = 1.0 / u ;
                        }
                        continue ;
                    }
#endif
                    for (p = t0 ; p < t1 ; p++)
                    {
                        Int idx = ref_blk_p [p] ;
                        oldrow = Ai [idx] ;
#ifndef COMPLEX
                        s = Az [idx] * invRs [oldrow] ;
#if NGSPICE_OPT_GENERAL
                        if (use_partial) Numeric->ref_az_prev [idx] = Az [idx] ;
#endif
#else
                        s.Real = Az [idx].Real * invRs [oldrow] ;
                        s.Imag = Az [idx].Imag * invRs [oldrow] ;
#endif
                    }
                }
                else
                {
                    oldcol = Q [k1] ;
                    pend = Ap [oldcol+1] ;
                    for (p = Ap [oldcol] ; p < pend ; p++)
                    {
                        oldrow = Ai [p] ;
                        newrow = Pinv [oldrow] - k1 ;
                        if (newrow < 0 && poff < nzoff)
                        {
                            /* entry in off-diagonal block */
                            /* Offx [poff] = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                            Offx [poff] = Az [p] * invRs [oldrow] ;
#else
                            Offx [poff].Real = Az [p].Real * invRs [oldrow] ;
                            Offx [poff].Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                            poff++ ;
                        }
                        else
                        {
                            /* singleton */
                            /* s = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                            s = Az [p] * invRs [oldrow] ;
#else
                            s.Real = Az [p].Real * invRs [oldrow] ;
                            s.Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                        }
                    }
                }
                Udiag [k1] = s ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                if (Numeric->ref_inv_udiag != NULL)
                    Numeric->ref_inv_udiag [k1] = (s != 0.0) ? (1.0 / s) : 0.0 ;
#endif

            }
            else
            {

                /* ---------------------------------------------------------- */
                /* construct and factor the kth block */
                /* ---------------------------------------------------------- */

                Lip  = Numeric->Lip  + k1 ;
                Llen = Numeric->Llen + k1 ;
                Uip  = Numeric->Uip  + k1 ;
                Ulen = Numeric->Ulen + k1 ;
                LU = LUbx [block] ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                unsigned char * restrict col_dirty = Numeric->ref_dirty ? (Numeric->ref_dirty + k1) : NULL ;
                double * restrict azp = Numeric->ref_az_prev ;
#endif

                for (k = 0 ; k < nk ; k++)
                {

                    /* ------------------------------------------------------ */
                    /* Incremental column-dirty check: skip unchanged columns */
                    /* ------------------------------------------------------ */
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (use_partial)
                    {
                        Int t0 = ref_blk_col [k + k1] ;
                        Int t1 = ref_blk_col [k + k1 + 1] ;
                        int dirty = 0 ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            Int idx = ref_blk_p [p] ;
                            if (Az [idx] != azp [idx])
                            {
                                dirty = 1 ;
                                break ;
                            }
                        }
                        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                        if (!dirty)
                        {
                            const Int * restrict Uir = Ui ;
                            for (up = 0 ; up < ulen ; up++)
                            {
                                if (col_dirty [Uir [up]])
                                {
                                    dirty = 1 ;
                                    break ;
                                }
                            }
                        }
                        if (!dirty)
                        {
                            col_dirty [k] = 0 ;
                            continue ;
                        }
                        col_dirty [k] = 1 ;
                        const Int * restrict Air = Ai ;
                        const double * restrict iRs = invRs ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            Int idx = ref_blk_p [p] ;
                            double v = Az [idx] ;
                            azp [idx] = v ;
                            X [ref_blk_row [p]] = v * iRs [Air [idx]] ;
                        }
                    }
                    else
#endif
                    /* ------------------------------------------------------ */
                    /* scatter kth column of the block into workspace X */
                    /* ------------------------------------------------------ */

                    if (have_ref_map)
                    {
                        Int t0 = ref_blk_col [k + k1] ;
                        Int t1 = ref_blk_col [k + k1 + 1] ;
                        const Int * restrict Air = Ai ;
                        const double * restrict iRs = invRs ;
                        for (p = t0 ; p < t1 ; p++)
                        {
                            Int idx = ref_blk_p [p] ;
                            oldrow = Air [idx] ;
#ifndef COMPLEX
                            X [ref_blk_row [p]] = Az [idx] * iRs [oldrow] ;
#else
                            X [ref_blk_row [p]].Real = Az [idx].Real * iRs [oldrow] ;
                            X [ref_blk_row [p]].Imag = Az [idx].Imag * iRs [oldrow] ;
#endif
                        }
                    }
                    else
                    {
                        oldcol = Q [k+k1] ;
                        pend = Ap [oldcol+1] ;
                        for (p = Ap [oldcol] ; p < pend ; p++)
                        {
                            oldrow = Ai [p] ;
                            newrow = Pinv [oldrow] - k1 ;
                            if (newrow < 0 && poff < nzoff)
                            {
                                /* entry in off-diagonal part */
                                /* Offx [poff] = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                                Offx [poff] = Az [p] * invRs [oldrow] ;
#else
                                Offx [poff].Real = Az [p].Real * invRs [oldrow] ;
                                Offx [poff].Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                                poff++ ;
                            }
                            else
                            {
                                /* (newrow,k) is an entry in the block */
                                /* X [newrow] = Az [p] / Rs [oldrow] */
#ifndef COMPLEX
                                X [newrow] = Az [p] * invRs [oldrow] ;
#else
                                X [newrow].Real = Az [p].Real * invRs [oldrow] ;
                                X [newrow].Imag = Az [p].Imag * invRs [oldrow] ;
#endif
                            }
                        }
                    }

                    /* ------------------------------------------------------ */
                    /* compute kth column of U, and update kth column of A */
                    /* ------------------------------------------------------ */

                    if (!use_partial)
                    {
                        GET_POINTER (LU, Uip, Ulen, Ui, Ux, k, ulen) ;
                    }
                    for (up = 0 ; up < ulen ; up++)
                    {
                        j = Ui [up] ;
                        ujk = X [j] ;
                        /* X [j] = 0 */
                        CLEAR (X [j]) ;
                        Ux [up] = ujk ;
                        if (IS_NONZERO (ujk))
                        {
                            GET_POINTER (LU, Lip, Llen, Li, Lx, j, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                            double * restrict Xr = X ;
                            const Int * restrict Lir = Li ;
                            const double * restrict Lxr = Lx ;
                            for (p = 0 ; p + 3 < llen ; p += 4)
                            {
                                Int i0 = Lir [p] ;
                                Int i1 = Lir [p + 1] ;
                                Int i2 = Lir [p + 2] ;
                                Int i3 = Lir [p + 3] ;
                                double x0 = Xr [i0] ;
                                double x1 = Xr [i1] ;
                                double x2 = Xr [i2] ;
                                double x3 = Xr [i3] ;
                                x0 -= Lxr [p]     * ujk ;
                                x1 -= Lxr [p + 1] * ujk ;
                                x2 -= Lxr [p + 2] * ujk ;
                                x3 -= Lxr [p + 3] * ujk ;
                                Xr [i0] = x0 ;
                                Xr [i1] = x1 ;
                                Xr [i2] = x2 ;
                                Xr [i3] = x3 ;
                            }
                            for ( ; p < llen ; p++)
                            {
                                Xr [Lir [p]] -= Lxr [p] * ujk ;
                            }
#else
                            for (p = 0 ; p < llen ; p++)
                            {
                                /* X [Li [p]] -= Lx [p] * ujk */
                                MULT_SUB (X [Li [p]], Lx [p], ujk) ;
                            }
#endif
                        }
                    }
                    /* get the diagonal entry of U */
                    ukk = X [k] ;
                    /* X [k] = 0 */
                    CLEAR (X [k]) ;
                    /* singular case */
                    if (IS_ZERO (ukk))
                    {
                        /* matrix is numerically singular */
                        Common->status = KLU_SINGULAR ;
                        if (Common->numerical_rank == EMPTY)
                        {
                            Common->numerical_rank = k+k1 ;
                            Common->singular_col = Q [k+k1] ;
                        }
                        if (Common->halt_if_singular)
                        {
                            /* do not continue the factorization */
                            Numeric->ref_prev_valid = 0 ;
                            Numeric->ref_inv_udiag_valid = 0 ;
                            return (FALSE) ;
                        }
                    }
                    Udiag [k+k1] = ukk ;
                    /* gather and divide by pivot to get kth column of L */
                    GET_POINTER (LU, Lip, Llen, Li, Lx, k, llen) ;
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
                    if (!IS_ZERO (ukk))
                    {
                        double inv_ukk = 1.0 / ukk ;
                        if (Numeric->ref_inv_udiag != NULL)
                            Numeric->ref_inv_udiag [k + k1] = inv_ukk ;
                        if (llen > 0)
                        {
                            double * restrict Xr = X ;
                            const Int * restrict Lir = Li ;
                            double * restrict Lxr = Lx ;
                            for (p = 0 ; p + 3 < llen ; p += 4)
                            {
                                Int i0 = Lir [p] ;
                                Int i1 = Lir [p + 1] ;
                                Int i2 = Lir [p + 2] ;
                                Int i3 = Lir [p + 3] ;
                                double x0 = Xr [i0] ;
                                double x1 = Xr [i1] ;
                                double x2 = Xr [i2] ;
                                double x3 = Xr [i3] ;
                                Xr [i0] = 0.0 ;
                                Xr [i1] = 0.0 ;
                                Xr [i2] = 0.0 ;
                                Xr [i3] = 0.0 ;
                                Lxr [p]     = x0 * inv_ukk ;
                                Lxr [p + 1] = x1 * inv_ukk ;
                                Lxr [p + 2] = x2 * inv_ukk ;
                                Lxr [p + 3] = x3 * inv_ukk ;
                            }
                            for ( ; p < llen ; p++)
                            {
                                i = Lir [p] ;
                                Lxr [p] = Xr [i] * inv_ukk ;
                                Xr [i] = 0.0 ;
                            }
                        }
                    }
                    else
#endif
                    for (p = 0 ; p < llen ; p++)
                    {
                        i = Li [p] ;
                        DIV (Lx [p], X [i], ukk) ;
                        CLEAR (X [i]) ;
                    }
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* permute scale factors Rs according to pivotal row order */
    /* ---------------------------------------------------------------------- */

    if (scale > 0 && !use_partial)
    {
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
        if (!partial_disabled && Common->status == KLU_OK &&
            have_ref_map && Numeric->ref_az_prev != NULL &&
            Numeric->ref_inv_rs != NULL && Numeric->ref_inv_rs_perm != NULL &&
            Numeric->ref_dirty != NULL)
        {
            memcpy (Numeric->ref_inv_rs, invRs, (size_t) n * sizeof (double)) ;
            for (k = 0 ; k < n ; k++)
                Numeric->ref_inv_rs_perm [k] = invRs [Pnum [k]] ;
            memcpy (Numeric->ref_az_prev, Az, (size_t) Ap [n] * sizeof (double)) ;
            Numeric->ref_prev_valid = 1 ;
        }
#endif
        for (k = 0 ; k < n ; k++)
        {
            REAL (X [k]) = Rs [Pnum [k]] ;
        }
        for (k = 0 ; k < n ; k++)
        {
            Rs [k] = REAL (X [k]) ;
        }
    }
#if !defined(COMPLEX) && NGSPICE_OPT_GENERAL
    if (Common->status == KLU_OK && scale > 0 && Numeric->ref_inv_udiag != NULL)
        Numeric->ref_inv_udiag_valid = 1 ;
    else
        Numeric->ref_inv_udiag_valid = 0 ;
#endif

#ifndef NDEBUG
    ASSERT (Offp [n] == poff) ;
    ASSERT (Symbolic->nzoff == poff) ;
    PRINTF (("\n------------------- Off diagonal entries, new:\n")) ;
    ASSERT (KLU_valid (n, Offp, Offi, Offx)) ;
    if (Common->status == KLU_OK)
    {
        PRINTF (("\n ########### KLU_BTF_REFACTOR done, nblocks %d\n",nblocks));
        for (block = 0 ; block < nblocks ; block++)
        {
            k1 = R [block] ;
            k2 = R [block+1] ;
            nk = k2 - k1 ;
            PRINTF ((
                "\n================KLU_refactor output: k1 %d k2 %d nk %d\n",
                k1, k2, nk)) ;
            if (nk == 1)
            {
                PRINTF (("singleton  ")) ;
                PRINT_ENTRY (Udiag [k1]) ;
            }
            else
            {
                Lip = Numeric->Lip + k1 ;
                Llen = Numeric->Llen + k1 ;
                LU = (Unit *) Numeric->LUbx [block] ;
                PRINTF (("\n---- L block %d\n", block)) ;
                ASSERT (KLU_valid_LU (nk, TRUE, Lip, Llen, LU)) ;
                Uip = Numeric->Uip + k1 ;
                Ulen = Numeric->Ulen + k1 ;
                PRINTF (("\n---- U block %d\n", block)) ;
                ASSERT (KLU_valid_LU (nk, FALSE, Uip, Ulen, LU)) ;
            }
        }
    }
#endif

    return (TRUE) ;
}
