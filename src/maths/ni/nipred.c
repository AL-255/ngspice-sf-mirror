/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
**********/

/*
 * NIpred(ckt)
 *
 *  This subroutine does node voltage prediction based on the
 *  integration method
 */

#include "ngspice/ngspice.h"
#include "ngspice/trandefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/sperror.h"
#include "ngspice/smpdefs.h"
#ifdef USE_OMP
#include <omp.h>
#endif

#ifdef PREDICTOR

int
NIpred(CKTcircuit * ckt)
{
    int i;
    int size;

    /* for our prediction, we have:
     *  ckt->CKTrhs[] is the current solution
     *  ckt->CKTsols[8][] is the set of previous solutions
     *
     * we want:
     *  ckt->CKTpred[] = ckt->CKTrhs = prediction based on proper number of
     *      previous time steps.
     */

    size = SMPmatSize(ckt->CKTmatrix);
    int par = 0, eff = 1;
#ifdef USE_OMP
    int max_t = omp_get_max_threads();
    eff = (max_t < 16) ? max_t : 16;
    par = (eff > 1 && size >= 16384);
#endif

    double * restrict pred = ckt->CKTpred;
    double * restrict rhs  = ckt->CKTrhs;
    const double * restrict s0 = ckt->CKTsols[0];
    const double * restrict s1 = ckt->CKTsols[1];
    const double * restrict s2 = ckt->CKTsols[2];
    const double * restrict s3 = ckt->CKTsols[3];
    const double * restrict s4 = ckt->CKTsols[4];
    const double * restrict s5 = ckt->CKTsols[5];
    const double * restrict s6 = ckt->CKTsols[6];

    switch (ckt->CKTintegrateMethod) {

    case TRAPEZOIDAL: {
        switch (ckt->CKTorder) {

        case 1: {
            double c0 = 1.0 + ckt->CKTdeltaOld[0] / ckt->CKTdeltaOld[1];
            double c1 = - ckt->CKTdeltaOld[0] / ckt->CKTdeltaOld[1];
#ifdef USE_OMP
            if (par) {
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (i = 0; i <= size; i++) {
                    pred[i] = rhs[i] = c0 * s0[i] + c1 * s1[i];
                }
            } else
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = c0 * s0[i] + c1 * s1[i];
            }
            break;
        }

        case 2: {
            double b = - ckt->CKTdeltaOld[0] / (2 * ckt->CKTdeltaOld[1]);
            double a = 1.0 - b;
            double f0 = a * ckt->CKTdeltaOld[0] / ckt->CKTdeltaOld[1];
            double f1 = b * ckt->CKTdeltaOld[0] / ckt->CKTdeltaOld[2];
            double c0 = 1.0 + f0;
            double c1 = - f0 + f1;
            double c2 = - f1;
#ifdef USE_OMP
            if (par) {
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (i = 0; i <= size; i++) {
                    pred[i] = rhs[i] = c0 * s0[i] + c1 * s1[i] + c2 * s2[i];
                }
            } else
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = c0 * s0[i] + c1 * s1[i] + c2 * s2[i];
            }
            break;
        }

        default:
            return(E_ORDER);
        }
    }
        break;

    case GEAR: {
        const double *agp = ckt->CKTagp;
        switch (ckt->CKTorder) {

        case 1: {
            double a0 = agp[0], a1 = agp[1];
#ifdef USE_OMP
            if (par) {
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (i = 0; i <= size; i++) {
                    pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i];
                }
            } else
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i];
            }
            break;
        }
        case 2: {
            double a0 = agp[0], a1 = agp[1], a2 = agp[2];
#ifdef USE_OMP
            if (par) {
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (i = 0; i <= size; i++) {
                    pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i];
                }
            } else
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i];
            }
            break;
        }
        case 3: {
            double a0 = agp[0], a1 = agp[1], a2 = agp[2], a3 = agp[3];
#ifdef USE_OMP
            if (par) {
                #pragma omp parallel for schedule(static) num_threads(eff)
                for (i = 0; i <= size; i++) {
                    pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i];
                }
            } else
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i];
            }
            break;
        }
        case 4: {
            double a0 = agp[0], a1 = agp[1], a2 = agp[2], a3 = agp[3], a4 = agp[4];
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i] + a4 * s4[i];
            }
            break;
        }
        case 5: {
            double a0 = agp[0], a1 = agp[1], a2 = agp[2], a3 = agp[3], a4 = agp[4], a5 = agp[5];
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i] + a4 * s4[i] + a5 * s5[i];
            }
            break;
        }
        case 6: {
            double a0 = agp[0], a1 = agp[1], a2 = agp[2], a3 = agp[3], a4 = agp[4], a5 = agp[5], a6 = agp[6];
#ifdef USE_OMP
            #pragma omp parallel for schedule(static) num_threads(eff) if(par)
#endif
            for (i = 0; i <= size; i++) {
                pred[i] = rhs[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i] + a4 * s4[i] + a5 * s5[i] + a6 * s6[i];
            }
            break;
        }
        default:
            return(E_ORDER);
        }
        break;
    }

    default:
        return(E_METHOD);
    }

    return(OK);
}

#else
int Dummy_Symbol;
#endif /* PREDICTOR */
