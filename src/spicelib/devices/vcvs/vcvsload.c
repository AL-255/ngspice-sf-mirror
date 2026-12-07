/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
**********/
/*
 */

#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "vcvsdefs.h"
#include "ngspice/sperror.h"
#include "ngspice/suffix.h"


/*ARGSUSED*/
int
VCVSload(GENmodel *inModel, CKTcircuit *ckt)
        /* actually load the current voltage value into the 
         * sparse matrix previously provided 
         */
{
    VCVSmodel *model = (VCVSmodel *)inModel;
    VCVSinstance *here;

    NG_IGNORE(ckt);

    /*  loop through all the voltage source models */
    for( ; model != NULL; model = VCVSnextModel(model)) {

        /* loop through all the instances of the model */
        for (here = VCVSinstances(model); here != NULL ;
                here=VCVSnextInstance(here)) {
            
            *(here->VCVSposIbrPtr) += 1.0 ;
            *(here->VCVSnegIbrPtr) -= 1.0 ;
            *(here->VCVSibrPosPtr) += 1.0 ;
            *(here->VCVSibrNegPtr) -= 1.0 ;
            *(here->VCVSibrContPosPtr) -= here->VCVScoeff ;
            *(here->VCVSibrContNegPtr) += here->VCVScoeff ;
        }
    }
    return(OK);
}

#ifdef KLU
int
VCVSloadKluPar(GENmodel *inModel, CKTcircuit *ckt, double *my_ax, double *my_rhs)
{
    if (my_ax != NULL)
        return (-1);
    VCVSmodel *model = (VCVSmodel *)inModel;
    const double * restrict xold = ckt->CKTrhsOld;
    for (; model != NULL; model = VCVSnextModel(model)) {
        for (VCVSinstance *here = VCVSinstances(model); here != NULL;
             here = VCVSnextInstance(here))
        {
            int pos = here->VCVSposNode;
            int neg = here->VCVSnegNode;
            int cpos = here->VCVScontPosNode;
            int cneg = here->VCVScontNegNode;
            int br = here->VCVSbranch;
            double ibr = xold[br];
            my_rhs[pos] -= ibr;
            my_rhs[neg] += ibr;
            my_rhs[br] -= (xold[pos] - xold[neg]) - here->VCVScoeff * (xold[cpos] - xold[cneg]);
        }
    }
    return (OK);
}
#endif
