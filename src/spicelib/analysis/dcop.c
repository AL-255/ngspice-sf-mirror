/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
Modified: 2000  AlansFixes
**********/

#include "ngspice/ngspice.h"
#include "ngspice/smpdefs.h"
#include "ngspice/cktdefs.h"
#include "ngspice/sperror.h"
#include "ngspice/ifsim.h"
#if NGSPICE_OPT_GENERAL
#include "vsrc/vsrcdefs.h"
#endif

#ifdef XSPICE
/* gtri - add - wbk - 12/19/90 - Add headers */
#include "ngspice/mif.h"
#include "ngspice/evt.h"
#include "ngspice/evtproto.h"
#include "ngspice/ipctiein.h"
/* gtri - end - wbk */
#endif

int
DCop(CKTcircuit *ckt, int notused)
{
#ifdef WANT_SENSE2
    int i, senmode, size;
    long save;
#endif

    int converged;
    int error;
    IFuid *nameList; /* va: tmalloc'ed list */
    int numNames;
    runDesc *plot = NULL;

    NG_IGNORE(notused);
  
#ifdef XSPICE

    /* Tell the code models what mode we're in */
    g_mif_info.circuit.anal_type = MIF_DC;

    g_mif_info.circuit.anal_init = MIF_TRUE;

#endif

#if NGSPICE_OPT_GENERAL
    int probe_only_op = (ckt->CKTprobeOnlyMode == 1);
    plot = NULL;
    if (!probe_only_op) {
        if (!ckt->CKTcachedNameList || ckt->CKTcachedNumNames <= 0 || ckt->CKTtopologyDirty) {
            FREE(ckt->CKTcachedNameList);
            ckt->CKTcachedNumNames = 0;
            error = CKTnames(ckt, &ckt->CKTcachedNumNames, &ckt->CKTcachedNameList);
            if (error) return(error);
        }
        numNames = ckt->CKTcachedNumNames;
        nameList = ckt->CKTcachedNameList;
        error = SPfrontEnd->OUTpBeginPlot (ckt, ckt->CKTcurJob,
                                           ckt->CKTcurJob->JOBname,
                                           NULL, IF_REAL,
                                           numNames, nameList, IF_REAL,
                                           &plot);
        if (error) return(error);
    }
#else
    error = CKTnames(ckt,&numNames,&nameList);
    if(error) return(error);
    error = SPfrontEnd->OUTpBeginPlot (ckt, ckt->CKTcurJob,
                                       ckt->CKTcurJob->JOBname,
                                       NULL, IF_REAL,
                                       numNames, nameList, IF_REAL,
                                       &plot);
    tfree(nameList); /* va: nameList not used any longer, it was a memory leak */
    if(error) return(error);
#endif

    /* initialize CKTsoaCheck `warn' counters */
    if (ckt->CKTsoaCheck)
        error = CKTsoaInit();

#ifdef XSPICE
/* gtri - begin - wbk - 6/10/91 - Call EVTop if event-driven instances exist */
    if(ckt->evt->counts.num_insts != 0) {
        /* use new DCOP algorithm */
        converged = EVTop(ckt,
                    (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITJCT,
                    (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITFLOAT,
                    ckt->CKTdcMaxIter,
                    MIF_TRUE);
        EVTdump(ckt, IPC_ANAL_DCOP, 0.0);
	
        EVTop_save(ckt, MIF_TRUE, 0.0);
	/* gtri - end - wbk - 6/10/91 - Call EVTop if event-driven instances exist */
	} else
        /* If no event-driven instances, do what SPICE normally does */
#endif
    converged = CKTop(ckt,
            (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITJCT,
            (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITFLOAT,
            ckt->CKTdcMaxIter);

    if(converged != 0) {
        fprintf(stdout,"\nDC solution failed -\n");
        CKTncDump(ckt);
        return(converged);
    }

    ckt->CKTmode = (ckt->CKTmode & MODEUIC) | MODEDCOP | MODEINITSMSIG;

#ifdef WANT_SENSE2
    if(ckt->CKTsenInfo && ((ckt->CKTsenInfo->SENmode&DCSEN) || 
            (ckt->CKTsenInfo->SENmode&ACSEN)) ){
#ifdef SENSDEBUG
         printf("\nDC Operating Point Sensitivity Results\n\n");
         CKTsenPrint(ckt);
#endif /* SENSDEBUG */
         senmode = ckt->CKTsenInfo->SENmode;
         save = ckt->CKTmode;
         ckt->CKTsenInfo->SENmode = DCSEN;
         size = SMPmatSize(ckt->CKTmatrix);
         for(i = 1; i<=size ; i++){
             ckt->CKTrhsOp[i] = ckt->CKTrhsOld[i];
         }
         error = CKTsenDCtran(ckt);
         if (error)
             return(error);

         ckt->CKTmode = save;
         ckt->CKTsenInfo->SENmode = senmode;

    }
#endif

    converged = CKTload(ckt);

    if(converged == 0) {
#if NGSPICE_OPT_GENERAL
        if (ckt->CKTmatrix &&
#ifdef XSPICE
            (!ckt->evt || ckt->evt->counts.num_insts == 0) &&
#endif
            !ckt->CKTsenInfo)
        {
            int mat_sz = SMPmatSize(ckt->CKTmatrix);
            int rhs_need = mat_sz + 1;
            int st_need = ckt->CKTnumStates;
            if (rhs_need > 0) {
                if (ckt->CKTdcOpRhsLen < rhs_need) {
                    FREE(ckt->CKTdcOpRhs);
                    ckt->CKTdcOpRhs = TMALLOC(double, rhs_need);
                    ckt->CKTdcOpRhsLen = ckt->CKTdcOpRhs ? rhs_need : 0;
                }
                if (ckt->CKTwarmDcOpRhsLen < rhs_need) {
                    FREE(ckt->CKTwarmDcOpRhs);
                    ckt->CKTwarmDcOpRhs = TMALLOC(double, rhs_need);
                    ckt->CKTwarmDcOpRhsLen = ckt->CKTwarmDcOpRhs ? rhs_need : 0;
                }
                if (ckt->CKTdcOpRhs)
                    memcpy(ckt->CKTdcOpRhs, ckt->CKTrhsOld, (size_t)rhs_need * sizeof(double));
                if (ckt->CKTwarmDcOpRhs)
                    memcpy(ckt->CKTwarmDcOpRhs, ckt->CKTrhsOld, (size_t)rhs_need * sizeof(double));
            }
            if (st_need > 0 && ckt->CKTstate0) {
                if (ckt->CKTdcOpStateLen < st_need) {
                    FREE(ckt->CKTdcOpState0);
                    ckt->CKTdcOpState0 = TMALLOC(double, st_need);
                    ckt->CKTdcOpStateLen = ckt->CKTdcOpState0 ? st_need : 0;
                }
                if (ckt->CKTwarmDcOpStateLen < st_need) {
                    FREE(ckt->CKTwarmDcOpState0);
                    ckt->CKTwarmDcOpState0 = TMALLOC(double, st_need);
                    ckt->CKTwarmDcOpStateLen = ckt->CKTwarmDcOpState0 ? st_need : 0;
                }
                if (ckt->CKTdcOpState0)
                    memcpy(ckt->CKTdcOpState0, ckt->CKTstate0, (size_t)st_need * sizeof(double));
                if (ckt->CKTwarmDcOpState0)
                    memcpy(ckt->CKTwarmDcOpState0, ckt->CKTstate0, (size_t)st_need * sizeof(double));
            }
            ckt->CKTdcOpValid = 1;
            ckt->CKTdcOpSmsigValid = 1;
            ckt->CKThasWarmDcOp = 1;
            ckt->CKTdcOpGen++;
            if (ckt->CKTdcOpGen == 0)
                ckt->CKTdcOpGen = 1;
            {
                static int v_code = -2;
                if (v_code == -2)
                    v_code = CKTtypelook("Vsource");
                double max_vdd = 0.0;
                if (v_code >= 0 && ckt->CKThead[v_code]) {
                    for (VSRCmodel *vm = (VSRCmodel *)ckt->CKThead[v_code]; vm; vm = VSRCnextModel(vm)) {
                        for (VSRCinstance *vi = VSRCinstances(vm); vi; vi = VSRCnextInstance(vi)) {
                            if (vi->VSRCdcGiven && vi->VSRCnegNode == 0 && vi->VSRCposNode > 0 &&
                                vi->VSRCdcValue > max_vdd)
                                max_vdd = vi->VSRCdcValue;
                        }
                    }
                }
                ckt->CKTwarmVdd = max_vdd;
            }
        }
        if (!probe_only_op)
            CKTdump(ckt, 0.0, plot);
        if (ckt->CKTsoaCheck)
            error = CKTsoaCheck(ckt);
    } else {
         fprintf(stderr,"error: circuit reload failed.\n");
    }

    if (plot)
        SPfrontEnd->OUTendPlot (plot);
#else
        CKTdump(ckt, 0.0, plot);
        if (ckt->CKTsoaCheck)
            error = CKTsoaCheck(ckt);
    } else {
         fprintf(stderr,"error: circuit reload failed.\n");
    }

    SPfrontEnd->OUTendPlot (plot);
#endif
    return(converged);
}
