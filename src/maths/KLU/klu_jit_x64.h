/* ========================================================================== */
/* === klu_jit_x64.h ======================================================== */
/* ========================================================================== */
/* Runtime x86-64 Machine-Code "Matrix Compiler" for KLU:
 *   - Post-first-refactor sparsity-specific x86-64 AVX2/FMA3 machine-code
 *     generator (mmap RW -> mprotect PROT_READ|PROT_EXEC).
 *   - Guarded Dead-Fill Pruning (algebraic reachability over active A entries,
 *     with O(K) zero-guard check & automatic one-time re-JIT if a dormant MNA
 *     stamp ever wakes up).
 *   - Register-promoted & 2/4-wide packed SIMD branchless sparse LU
 *     factorization directly inside a contiguous L2-resident lu_val[] buffer,
 *     partitioned into <= 128 topological DAG units for instant incremental
 *     dirty-unit skipping on same-timestep NR iterations.
 *   - Branchless unrolled SpTRSV (forward L + fused backward U + BTF Off)
 *     with 8-column AVX2 Active-RHS cache-line skipping and precomputed
 *     reciprocal pivots (1.0 / U_kk), plus single-pass fused SMPsolve permute.
 */

#ifndef _KLU_JIT_X64_H
#define _KLU_JIT_X64_H

#include "ngspice/config.h"
#include "ngspice/opt_config.h"
#include "ngspice/klu.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__x86_64__) && defined(__linux__) && !defined(COMPLEX) && !defined(DLONG) && NGSPICE_OPT_GENERAL
#define KLU_JIT_X64_AVAILABLE 1

/* Attempt JIT-compiled refactorization.
 * Returns:
 *   1 : JIT refactor succeeded (lu_val updated; Numeric LUbx marked unsynced)
 *   0 : Fall back to standard KLU_refactor (not yet compiled, matrix too large,
 *       multi-thread parallel path preferred, or zero/NaN pivot encountered)
 */
int klu_jit_try_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
) ;

/* Compile or update JIT state right after standard KLU_refactor establishes
 * Numeric->ref_prev_valid == 1. */
void klu_jit_post_std_refactor
(
    const int *Ap,
    const int *Ai,
    const double *Az,
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common
) ;

/* Attempt JIT-compiled single-RHS solve (Bz[0..n-1] in compressed KLU indexing).
 * Returns 1 if handled by JIT, 0 to fall back to standard KLU_solve. */
int klu_jit_try_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    int d,
    int nrhs,
    double *Bz,
    klu_common *Common
) ;

/* Fused single-pass SMPsolve directly on SPICE 1-based RHS[0..nrhs_len-1],
 * eliminating intermediate gather/memset/scatter when NodeCollapsing map has gaps!
 * Returns 1 if handled by JIT, 0 to fall back to standard SMPsolve. */
int klu_jit_try_smp_solve
(
    klu_symbolic *Symbolic,
    klu_numeric *Numeric,
    klu_common *Common,
    const unsigned int *map_new_to_old,
    unsigned int n,
    unsigned int nrhs_len,
    double *RHS
) ;

/* If JIT factored in lu_val without writing Numeric->LUbx/Udiag/Offx, materialize
 * them back into Numeric before rare routines (klu_tsolve, klu_extract, etc.). */
void klu_jit_sync_numeric
(
    klu_numeric *Numeric
) ;

/* Mark a Numeric object belonging to a multirate active-submatrix cache entry
 * so ephemeral submatrices use a higher compile break-even threshold. */
void klu_jit_mark_submatrix
(
    klu_numeric *Numeric
) ;

/* Free all JIT executable memory and buffers owned by Numeric. */
void klu_jit_free
(
    klu_numeric *Numeric
) ;

#endif /* x86_64 && linux && !COMPLEX && !DLONG && NGSPICE_OPT_GENERAL */

#ifdef __cplusplus
}
#endif

#endif /* _KLU_JIT_X64_H */
