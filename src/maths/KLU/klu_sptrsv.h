/* ========================================================================== */
/* === klu_sptrsv.h ========================================================= */
/* ========================================================================== */

#ifndef _KLU_SPTRSV_H
#define _KLU_SPTRSV_H

#include "klu_internal.h"
#if !defined(COMPLEX) && !defined(DLONG) && defined(USE_OMP)
#include <omp.h>
#endif

#if !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL && defined(USE_OMP)

typedef struct
{
    Int nk ;
    Int k1 ;
    Int lnz ;
    Int unz ;

    /* CSR format for L */
    Int *L_rp ;
    Int *L_cj ;
    const double **L_val_ptr ;
    double *Lx_csr ;

    /* CSR format for U */
    Int *U_rp ;
    Int *U_cj ;
    const double **U_val_ptr ;
    double *Ux_csr ;

    /* Row levels for L */
    Int n_L_levels ;
    Int *L_level_ptr ;
    Int *L_level_rows ;

    /* Row levels for U */
    Int n_U_levels ;
    Int *U_level_ptr ;
    Int *U_level_rows ;
} KLUBlockSpTRSV ;

typedef struct
{
    klu_numeric *owner ;
    Int n ;
    Int nblocks ;
    int nthreads ;

    /* CSR format for Off */
    Int nzoff ;
    Int *Off_rp ;
    Int *Off_cj ;
    const double **Off_val_ptr ;
    double *Offx_csr ;

    /* Block DAG Level Sets */
    Int n_block_levels ;
    Int *block_level_ptr ;
    Int *block_list ;

    /* Intra-block SpTRSV for giant blocks */
    Int n_giant_blocks ;
    KLUBlockSpTRSV *giant_blocks ;
    Int *block_giant_idx ;  /* [nblocks], index into giant_blocks or -1 */
} KLUSolveSched ;

void klu_solve_sched_build (klu_numeric *Numeric, KLU_symbolic *Symbolic, KLU_common *Common) ;
void klu_solve_sched_update (klu_numeric *Numeric) ;
void klu_solve_sched_free (klu_numeric *Numeric) ;
KLUSolveSched *klu_solve_sched_get (klu_numeric *Numeric) ;
Int klu_solve_parallel_exec (KLU_symbolic *Symbolic, KLU_numeric *Numeric,
                             double *Bz, Int d, KLU_common *Common, KLUSolveSched *sched) ;

#endif /* !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL && USE_OMP */

#endif /* _KLU_SPTRSV_H */
