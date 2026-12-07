/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified: 2000 AlansFixes
**********/
/*
 */

/* CKTload(ckt)
 * this is a driver program to iterate through all the various
 * load functions provided for the circuit elements in the
 * given circuit
 */

#include "ngspice/ngspice.h"
#include "ngspice/smpdefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/devdefs.h"
#include "ngspice/sperror.h"
#include <string.h>
#ifdef USE_OMP
#include <omp.h>
#endif

#ifdef XSPICE
#include "ngspice/enh.h"
/* gtri - add - wbk - 11/26/90 - add include for MIF global data */
#include "ngspice/mif.h"
/* gtri - end - wbk - 11/26/90 */
#endif

static int ZeroNoncurRow(SMPmatrix *matrix, CKTnode *nodes, int rownum);

#if NGSPICE_OPT_GENERAL && defined(KLU) && defined(USE_OMP)
extern void ngspice_note_circuit_work(const void *ckt, int work, int nz);
extern int  ngspice_get_circuit_omp_threads(const void *ckt, int local_work, int min_par_work);
#endif

// #define PER_DEVICE_STATS
int
CKTload(CKTcircuit *ckt)
{
    int i;
    int size;
    double startTime;
#ifdef PER_DEVICE_STATS
    double td0;
#endif
    CKTnode *node;
    int error;
#ifdef STEPDEBUG
    int noncon;
#endif /* STEPDEBUG */

#ifdef XSPICE
    /* gtri - begin - Put resistors to ground at all nodes */
    /*   SMPmatrix  *matrix; maschmann : deleted , because unused */

    double gshunt;
    int num_nodes;

    /* gtri - begin - Put resistors to ground at all nodes */
#endif

#ifdef PER_DEVICE_STATS
    td0 = SPfrontEnd->IFseconds();
    ckt->CKTstat->devTimes[DEVmaxnum] += SPfrontEnd->IFseconds() - td0;
    ckt->CKTstat->devCounts[DEVmaxnum]++;
#endif

#if NGSPICE_OPT_GENERAL
    startTime = ckt->CKTfromStash ? 0.0 : SPfrontEnd->IFseconds();
#else
    startTime = SPfrontEnd->IFseconds();
#endif
    size = SMPmatSize(ckt->CKTmatrix);
#ifdef STEPDEBUG
    noncon = ckt->CKTnoncon;
#endif /* STEPDEBUG */

#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTactiveDevsValid && DEVmaxnum <= 256) {
        int na = 0;
        for (i = 0; i < DEVmaxnum; i++) {
            if (DEVices[i] && ckt->CKThead[i])
                ckt->CKTactiveDevs[na++] = (short)i;
        }
        ckt->CKTnumActiveDevs = na;
        ckt->CKTactiveDevsValid = 1;
    }
#endif

#if NGSPICE_OPT_GENERAL && defined(KLU) && defined(USE_OMP)
    if (ckt->CKTmatrix->CKTkluMODE &&
        ckt->CKTmatrix->SMPkluMatrix &&
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixIsComplex == KLUmatrixReal &&
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixAx != NULL &&
        ckt->CKTmatrix->SMPkluMatrix->KLUmatrixNZ > 0 &&
        !(ckt->CKTmode & MODEINITSMSIG))
    {
        KLUmatrix *km = ckt->CKTmatrix->SMPkluMatrix;
        int nz = (int)km->KLUmatrixNZ;
        int rhs_len = (int)km->KLUmatrixNrhs + 1;
        if (rhs_len < size + 1)
            rhs_len = size + 1;
        double * restrict ax_main = km->KLUmatrixAx;
        double * restrict rhs_main = ckt->CKTrhs;

        int tls_devs[16];
        int tls_count = 0;
        long long tls_work = 0;
        int state_devs[16];
        int state_count = 0;
        long long state_work = 0;
        int skip_mask_res = -1;
        int has_res_base = 0;
#if NGSPICE_OPT_GENERAL
        int has_cap_base = 0;
#endif
        unsigned char handled[256];
        int use_handled = (DEVmaxnum <= 256);
        int use_active = ckt->CKTactiveDevsValid;
        int n_active = ckt->CKTnumActiveDevs;
        const short * restrict active_devs = ckt->CKTactiveDevs;
        if (use_handled) {
            if (use_active) {
                for (int ai = 0; ai < n_active; ai++)
                    handled[active_devs[ai]] = 0;
            } else {
                memset(handled, 0, (size_t)DEVmaxnum);
            }
        }

        if (use_active) {
            for (int ai = 0; ai < n_active; ai++) {
                i = active_devs[ai];
                if (DEVices[i]->DEVkluPrep) {
                    int prep = DEVices[i]->DEVkluPrep(ckt->CKThead[i], ckt);
                    int pmode = prep & 0x7;
                    int pwork = (int)((unsigned int)prep >> 3);
                    if (pmode == 2) {
                        has_res_base = 1;
                        skip_mask_res = i;
                        if (use_handled) handled[i] = 1;
                    }
#if NGSPICE_OPT_GENERAL
                    else if (pmode == 4) {
                        has_cap_base = 1;
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 5) {
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 3 && DEVices[i]->DEVkluLoadPar && state_count < 16) {
                        has_cap_base = 1;
                        state_devs[state_count++] = i;
                        state_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
#endif
                    else if (pmode == 1 && DEVices[i]->DEVkluLoadPar && tls_count < 16) {
                        tls_devs[tls_count++] = i;
                        tls_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
                }
            }
        } else {
            for (i = 0; i < DEVmaxnum; i++) {
                if (DEVices[i] && DEVices[i]->DEVkluPrep && ckt->CKThead[i]) {
                    int prep = DEVices[i]->DEVkluPrep(ckt->CKThead[i], ckt);
                    int pmode = prep & 0x7;
                    int pwork = (int)((unsigned int)prep >> 3);
                    if (pmode == 2) {
                        has_res_base = 1;
                        skip_mask_res = i;
                        if (use_handled) handled[i] = 1;
                    }
#if NGSPICE_OPT_GENERAL
                    else if (pmode == 4) {
                        has_cap_base = 1;
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 5) {
                        if (use_handled) handled[i] = 1;
                    }
                    else if (pmode == 3 && DEVices[i]->DEVkluLoadPar && state_count < 16) {
                        has_cap_base = 1;
                        state_devs[state_count++] = i;
                        state_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
#endif
                    else if (pmode == 1 && DEVices[i]->DEVkluLoadPar && tls_count < 16) {
                        tls_devs[tls_count++] = i;
                        tls_work += (pwork > 0) ? pwork : size;
                        if (use_handled) handled[i] = 1;
                    }
                }
            }
        }

        const double * restrict res_base = has_res_base ? km->KLUmatrixAxResConst : NULL;
#if NGSPICE_OPT_GENERAL
        const double * restrict cap_unit = has_cap_base ? km->KLUmatrixAxCapUnit : NULL;
        const double * restrict cap_rhs  = has_cap_base ? km->KLUmatrixRhsCapCache : NULL;
        const double cap_ag0 = ckt->CKTag[0];
#endif
        int max_threads = omp_get_max_threads();
        int clamped_tls = (tls_work > 0x7FFFFFFFLL) ? 0x7FFFFFFF : (int)tls_work;
        int eff_tls = 1;
        if (tls_count > 0) {
            ngspice_note_circuit_work(ckt, clamped_tls, nz);
            eff_tls = ngspice_get_circuit_omp_threads(ckt, clamped_tls, 128);
        }
        int par_error = 0;

        if (tls_count > 0 && eff_tls > 1 && SMPkluEnsureTls(km, eff_tls, rhs_len)) {
            double * restrict ax_tls_base = km->KLUmatrixAxTls;
            double * restrict rhs_tls_base = km->KLUmatrixRhsTls;
            size_t ax_stride = km->KLUmatrixAxTlsStride;
            size_t rhs_stride = km->KLUmatrixRhsTlsStride;
            size_t ax_zero_bytes = ((size_t)nz + 1) * sizeof(double);
            size_t rhs_zero_bytes = (size_t)rhs_len * sizeof(double);

            #pragma omp parallel num_threads(eff_tls) reduction(|:par_error)
            {
                int tid = omp_get_thread_num();
                double * restrict my_ax  = ax_tls_base  + (size_t)tid * ax_stride;
                double * restrict my_rhs = rhs_tls_base + (size_t)tid * rhs_stride;
                memset(my_ax,  0, ax_zero_bytes);
                memset(my_rhs, 0, rhs_zero_bytes);

                for (int k = 0; k < tls_count; k++) {
                    int di = tls_devs[k];
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, my_ax, my_rhs);
                    if (e) par_error |= e;
                }
                for (int k = 0; k < state_count; k++) {
                    int di = state_devs[k];
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, my_ax, my_rhs);
                    if (e) par_error |= e;
                }

                #pragma omp barrier

                /* Cache-tiled deterministic parallel reduction (t = 0 .. eff_tls-1) */
                #pragma omp for schedule(static) nowait
                for (int jb = 0; jb < nz; jb += 256) {
                    int jend = jb + 256;
                    if (jend > nz) jend = nz;
#if NGSPICE_OPT_GENERAL
                    if (res_base != NULL && cap_unit != NULL) {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = (res_base[j] + cap_ag0 * cap_unit[j]) + ax_tls_base[j];
                    } else if (cap_unit != NULL) {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = cap_ag0 * cap_unit[j] + ax_tls_base[j];
                    } else
#endif
                    if (res_base != NULL) {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = res_base[j] + ax_tls_base[j];
                    } else {
                        for (int j = jb; j < jend; j++)
                            ax_main[j] = ax_tls_base[j];
                    }
                    for (int t = 1; t < eff_tls; t++) {
                        const double * restrict src = ax_tls_base + (size_t)t * ax_stride;
                        for (int j = jb; j < jend; j++)
                            ax_main[j] += src[j];
                    }
                }
                #pragma omp for schedule(static)
                for (int jb = 0; jb < rhs_len; jb += 256) {
                    int jend = jb + 256;
                    if (jend > rhs_len) jend = rhs_len;
#if NGSPICE_OPT_GENERAL
                    if (cap_rhs != NULL) {
                        for (int j = jb; j < jend; j++)
                            rhs_main[j] = cap_rhs[j] + rhs_tls_base[j];
                    } else
#endif
                    {
                        for (int j = jb; j < jend; j++)
                            rhs_main[j] = rhs_tls_base[j];
                    }
                    for (int t = 1; t < eff_tls; t++) {
                        const double * restrict src = rhs_tls_base + (size_t)t * rhs_stride;
                        for (int j = jb; j < jend; j++)
                            rhs_main[j] += src[j];
                    }
                }
            }
            ax_main[nz] = 0.0;
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
            if (par_error) return(par_error);
        }
#if NGSPICE_OPT_GENERAL
        else if (tls_count == 0 && max_threads > 1 &&
                 !ckt->CKTmrSubActive && km->KLUmatrixLatentCount == 0 &&
                 (nz >= 65536 || state_work >= 4096))
        {
            /* Match circuit team size so pool->last_team never thrashes between cktload and DEVload! */
            int init_work = (nz / 16 > (int)state_work) ? (nz / 16) : (int)state_work;
            ngspice_note_circuit_work(ckt, init_work, nz);
            int eff_init = ngspice_get_circuit_omp_threads(ckt, init_work, 4096);
            if (eff_init <= 1) eff_init = 2;

            #pragma omp parallel num_threads(eff_init) reduction(|:par_error)
            {
                for (int k = 0; k < state_count; k++) {
                    int di = state_devs[k];
                    int e = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, NULL, NULL);
                    if (e) par_error |= e;
                }
                if (res_base != NULL && cap_unit != NULL) {
                    #pragma omp for schedule(static) nowait
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j] + cap_ag0 * cap_unit[j];
                } else if (cap_unit != NULL) {
                    #pragma omp for schedule(static) nowait
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = cap_ag0 * cap_unit[j];
                } else if (res_base != NULL) {
                    #pragma omp for schedule(static) nowait
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j];
                } else {
                    #pragma omp for schedule(static) nowait
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = 0.0;
                }
                if (cap_rhs != NULL) {
                    #pragma omp for schedule(static)
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = cap_rhs[j];
                } else {
                    #pragma omp for schedule(static)
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = 0.0;
                }
            }
            ax_main[nz] = 0.0;
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
            if (par_error) return(par_error);
        }
#endif
        else {
            /* Single-thread (or no parallel devices): stamp directly into main KLU Ax & CKTrhs */
#if NGSPICE_OPT_GENERAL
            int want_latent = (km->KLUmatrixLatentCount > 0 &&
                               km->KLUmatrixAxLatentDC != NULL &&
                               km->KLUmatrixAxLatentCap != NULL) ? 1 : 0;
            const double * restrict lat_dc  = want_latent ? km->KLUmatrixAxLatentDC : NULL;
            const double * restrict lat_cap = want_latent ? km->KLUmatrixAxLatentCap : NULL;
            const double * restrict lat_rhs_dc  = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentDC : NULL;
            const double * restrict lat_rhs_cap = (want_latent && km->KLUmatrixRhsLatentLen >= rhs_len) ? km->KLUmatrixRhsLatentCap : NULL;

            if (ckt->CKTmrSubActive) {
                SMPkluSubInitLoad(ckt->CKTmatrix, ax_main, rhs_main,
                                  res_base, cap_unit, cap_rhs,
                                  lat_dc, lat_cap, lat_rhs_dc, lat_rhs_cap,
                                  cap_ag0);
            } else {
            if (cap_unit != NULL || want_latent) {
                int want_res = (res_base != NULL) ? 1 : 0;
                int want_cap = (cap_unit != NULL) ? 1 : 0;
                if (!km->KLUmatrixAxResCapBase) {
                    if (posix_memalign((void **)&km->KLUmatrixAxResCapBase, 128,
                                       ((size_t)nz + 1) * sizeof(double)) != 0)
                        km->KLUmatrixAxResCapBase = NULL;
                }
                if (km->KLUmatrixAxResCapBase) {
                    if (!km->KLUmatrixResCapValid ||
                        km->KLUmatrixResCapAg0 != cap_ag0 ||
                        km->KLUmatrixResCapHasRes != (want_res | (want_cap << 1)) ||
                        km->KLUmatrixResCapHasLatent != want_latent)
                    {
                        double * restrict rcb = km->KLUmatrixAxResCapBase;
                        if (want_latent) {
                            if (res_base != NULL && cap_unit != NULL) {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                            } else if (res_base != NULL) {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = (res_base[j] + lat_dc[j]) + cap_ag0 * lat_cap[j];
                            } else if (cap_unit != NULL) {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = lat_dc[j] + cap_ag0 * (cap_unit[j] + lat_cap[j]);
                            } else {
                                for (int j = 0; j < nz; j++)
                                    rcb[j] = lat_dc[j] + cap_ag0 * lat_cap[j];
                            }
                        } else if (res_base != NULL) {
                            for (int j = 0; j < nz; j++)
                                rcb[j] = res_base[j] + cap_ag0 * cap_unit[j];
                        } else {
                            for (int j = 0; j < nz; j++)
                                rcb[j] = cap_ag0 * cap_unit[j];
                        }
                        rcb[nz] = 0.0;
                        km->KLUmatrixResCapAg0 = cap_ag0;
                        km->KLUmatrixResCapHasRes = want_res | (want_cap << 1);
                        km->KLUmatrixResCapHasLatent = want_latent;
                        km->KLUmatrixResCapValid = 1;
                    }
                    memcpy(ax_main, km->KLUmatrixAxResCapBase, (size_t)nz * sizeof(double));
                } else if (res_base != NULL) {
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = res_base[j] + (cap_unit ? cap_ag0 * cap_unit[j] : 0.0)
                                   + (want_latent ? (lat_dc[j] + cap_ag0 * lat_cap[j]) : 0.0);
                } else {
                    for (int j = 0; j < nz; j++)
                        ax_main[j] = (cap_unit ? cap_ag0 * cap_unit[j] : 0.0)
                                   + (want_latent ? (lat_dc[j] + cap_ag0 * lat_cap[j]) : 0.0);
                }
            } else
#endif
            if (res_base != NULL)
                memcpy(ax_main, res_base, (size_t)nz * sizeof(double));
            else
                memset(ax_main, 0, (size_t)nz * sizeof(double));
            ax_main[nz] = 0.0;
#if NGSPICE_OPT_GENERAL
            if (lat_rhs_dc != NULL) {
                if (cap_rhs != NULL) {
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = cap_rhs[j] + lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                } else {
                    for (int j = 0; j < rhs_len; j++)
                        rhs_main[j] = lat_rhs_dc[j] + cap_ag0 * lat_rhs_cap[j];
                }
            } else if (cap_rhs != NULL)
                memcpy(rhs_main, cap_rhs, (size_t)rhs_len * sizeof(double));
            else
                memset(rhs_main, 0, (size_t)rhs_len * sizeof(double));
            } /* !ckt->CKTmrSubActive */
#else
            memset(rhs_main, 0, (size_t)rhs_len * sizeof(double));
#endif

            for (int k = 0; k < tls_count; k++) {
                int di = tls_devs[k];
                error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                if (ckt->CKTnoncon)
                    ckt->CKTtroubleNode = 0;
                if (error) return(error);
            }
            for (int k = 0; k < state_count; k++) {
                int di = state_devs[k];
                error = DEVices[di]->DEVkluLoadPar(ckt->CKThead[di], ckt, ax_main, rhs_main);
                if (ckt->CKTnoncon)
                    ckt->CKTtroubleNode = 0;
                if (error) return(error);
            }
        }

        /* Load all remaining devices (VSRC, ISRC, ASRC, DIO, etc.) */
        if (use_active) {
            for (int ai = 0; ai < n_active; ai++) {
                i = active_devs[ai];
                if (handled[i]) continue;
                if (DEVices[i]->DEVload) {
                    error = DEVices[i]->DEVload(ckt->CKThead[i], ckt);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
            }
        } else {
            for (i = 0; i < DEVmaxnum; i++) {
                if (use_handled) {
                    if (handled[i]) continue;
                } else {
                    int skip = (i == skip_mask_res);
                    for (int k = 0; k < tls_count && !skip; k++)
                        if (tls_devs[k] == i) skip = 1;
                    for (int k = 0; k < state_count && !skip; k++)
                        if (state_devs[k] == i) skip = 1;
                    if (skip) continue;
                }
                if (DEVices[i] && DEVices[i]->DEVload && ckt->CKThead[i]) {
                    error = DEVices[i]->DEVload(ckt->CKThead[i], ckt);
                    if (ckt->CKTnoncon)
                        ckt->CKTtroubleNode = 0;
                    if (error) return(error);
                }
            }
        }
        goto after_device_loads;
    }
#endif

    memset(ckt->CKTrhs, 0, (size_t)(size + 1) * sizeof(double));
    SMPclear(ckt->CKTmatrix);

#if NGSPICE_OPT_GENERAL
    if (ckt->CKTactiveDevsValid) {
        int n_active = ckt->CKTnumActiveDevs;
        const short * restrict active_devs = ckt->CKTactiveDevs;
        for (int ai = 0; ai < n_active; ai++) {
            i = active_devs[ai];
            if (DEVices[i]->DEVload) {
#ifdef PER_DEVICE_STATS
                td0 = SPfrontEnd->IFseconds();
#endif
                error = DEVices[i]->DEVload (ckt->CKThead[i], ckt);
#ifdef PER_DEVICE_STATS
                ckt->CKTstat->devTimes[i] += SPfrontEnd->IFseconds() - td0;
                ckt->CKTstat->devCounts[i]++;
#endif
                if (ckt->CKTnoncon)
                    ckt->CKTtroubleNode = 0;
#ifdef STEPDEBUG
                if (noncon != ckt->CKTnoncon) {
                    printf("device type %s nonconvergence\n",
                           DEVices[i]->DEVpublic.name);
                    noncon = ckt->CKTnoncon;
                }
#endif /* STEPDEBUG */
                if (error) return(error);
            }
        }
    } else
#endif
    for (i = 0; i < DEVmaxnum; i++) {
        if (DEVices[i] && DEVices[i]->DEVload && ckt->CKThead[i]) {
#ifdef PER_DEVICE_STATS
            td0 = SPfrontEnd->IFseconds();
#endif
            error = DEVices[i]->DEVload (ckt->CKThead[i], ckt);
#ifdef PER_DEVICE_STATS
            ckt->CKTstat->devTimes[i] += SPfrontEnd->IFseconds() - td0;
            ckt->CKTstat->devCounts[i]++;
#endif
            if (ckt->CKTnoncon)
                ckt->CKTtroubleNode = 0;
#ifdef STEPDEBUG
            if (noncon != ckt->CKTnoncon) {
                printf("device type %s nonconvergence\n",
                       DEVices[i]->DEVpublic.name);
                noncon = ckt->CKTnoncon;
            }
#endif /* STEPDEBUG */
            if (error) return(error);
        }
    }

#if NGSPICE_OPT_GENERAL && defined(KLU) && defined(USE_OMP)
after_device_loads:
#endif


#ifdef XSPICE
    /* gtri - add - wbk - 11/26/90 - reset the MIF init flags */

    /* init is set by CKTinit and should be true only for first load call */
    g_mif_info.circuit.init = MIF_FALSE;

    /* anal_init is set by CKTdoJob and is true for first call */
    /* of a particular analysis type */
    g_mif_info.circuit.anal_init = MIF_FALSE;

    /* gtri - end - wbk - 11/26/90 */

    /* gtri - begin - Put resistors to ground at all nodes. */
    /* Value of resistor is set by new "rshunt" option.     */

    if (ckt->enh->rshunt_data.enabled) {
        gshunt = ckt->enh->rshunt_data.gshunt;
        num_nodes = ckt->enh->rshunt_data.num_nodes;
        for (i = 0; i < num_nodes; i++) {
            *(ckt->enh->rshunt_data.diag[i]) += gshunt;
        }
    }

    /* gtri - end - Put resistors to ground at all nodes */
#endif

    if (ckt->CKTmode & MODEDC) {
        /* consider doing nodeset & ic assignments */
        if (ckt->CKTmode & (MODEINITJCT | MODEINITFIX)) {
            /* do nodesets */
            for (node = ckt->CKTnodes; node; node = node->next) {
                if (node->nsGiven) {
                    if (ZeroNoncurRow(ckt->CKTmatrix, ckt->CKTnodes,
                                      node->number)) {
                        ckt->CKTrhs[node->number] = 1.0e10 * node->nodeset *
                                                      ckt->CKTsrcFact;
                        *(node->ptr) = 1e10;
                    } else {
                        ckt->CKTrhs[node->number] = node->nodeset *
                                                      ckt->CKTsrcFact;
                        *(node->ptr) = 1;
                    }
                    /* DAG: Original CIDER fix. If above fix doesn't work,
                     * revert to this.
                     */
                    /*
                     *  ckt->CKTrhs[node->number] += 1.0e10 * node->nodeset;
                     *  *(node->ptr) += 1.0e10;
                     */
                }
            }
        }
        if ((ckt->CKTmode & MODETRANOP) && (!(ckt->CKTmode & MODEUIC))) {
            for (node = ckt->CKTnodes; node; node = node->next) {
                if (node->icGiven) {
                    if (ZeroNoncurRow(ckt->CKTmatrix, ckt->CKTnodes,
                                      node->number)) {
                        /* Original code:
                         ckt->CKTrhs[node->number] += 1.0e10 * node->ic;
                        */
                        ckt->CKTrhs[node->number] = 1.0e10 * node->ic *
                                                      ckt->CKTsrcFact;
                        *(node->ptr) += 1.0e10;
                    } else {
                        /* Original code:
                          ckt->CKTrhs[node->number] = node->ic;
                        */
                        ckt->CKTrhs[node->number] = node->ic*ckt->CKTsrcFact; /* AlansFixes */
                        *(node->ptr) = 1;
                    }
                    /* DAG: Original CIDER fix. If above fix doesn't work,
                     * revert to this.
                     */
                    /*
                     *  ckt->CKTrhs[node->number] += 1.0e10 * node->ic;
                     *  *(node->ptr) += 1.0e10;
                     */
                }
            }
        }
    }
    /* SMPprint(ckt->CKTmatrix, stdout); if you want to debug, this is a
    good place to start ... */

#if NGSPICE_OPT_GENERAL
    if (!ckt->CKTfromStash)
        ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds() - startTime;
#else
    ckt->CKTstat->STATloadTime += SPfrontEnd->IFseconds()-startTime;
#endif
    return(OK);
}

static int
ZeroNoncurRow(SMPmatrix *matrix, CKTnode *nodes, int rownum)
{
    CKTnode     *n;
    double      *x;
    int         currents;

    currents = 0;
    for (n = nodes; n; n = n->next) {
        x = (double *) SMPfindElt(matrix, rownum, n->number, 0);
        if (x) {
            if (n->type == SP_CURRENT)
                currents = 1;
            else
                *x = 0.0;
        }
    }

    return currents;
}
