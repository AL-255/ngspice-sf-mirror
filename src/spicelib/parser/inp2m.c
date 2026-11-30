/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1988 Thomas L. Quarles
Modified: 2001 Paolo Nenzi (Cider Integration)
**********/

#include "ngspice/ngspice.h"
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include "ngspice/ifsim.h"
#include "ngspice/inpdefs.h"
#include "ngspice/inpmacs.h"
#include "ngspice/fteext.h"
#include "inpxx.h"

struct BSIM4v5instance;
struct BSIM4v6instance;
extern int BSIM4v5FastParseLine(struct BSIM4v5instance *here, char **line, double scale);
extern int BSIM4v6FastParseLine(struct BSIM4v6instance *here, char **line, double scale);

static int t_B4SOI = -2, t_B3SOIPD = -2, t_B3SOIFD = -2, t_B3SOIDD = -2;
static int t_HiSIMHV1 = -2, t_HiSIMHV2 = -2, t_SOI3 = -2, t_VDMOS = -2;
static int t_Mos1 = -2, t_Mos2 = -2, t_Mos3 = -2, t_Mos5 = -2, t_Mos6 = -2, t_Mos8 = -2, t_Mos9 = -2;
static int t_BSIM1 = -2, t_BSIM2 = -2, t_BSIM3 = -2, t_BSIM3v32 = -2;
static int t_BSIM4 = -2, t_BSIM4v5 = -2, t_BSIM4v6 = -2, t_BSIM4v7 = -2;
static int t_BSIM3v0 = -2, t_BSIM3v1 = -2, t_HiSIM2 = -2;
#ifdef CIDER
static int t_NUMOS = -2;
#endif

static void
init_model_types(void)
{
    if (t_VDMOS != -2)
        return;
    t_B4SOI = INPtypelook("B4SOI");
    t_B3SOIPD = INPtypelook("B3SOIPD");
    t_B3SOIFD = INPtypelook("B3SOIFD");
    t_B3SOIDD = INPtypelook("B3SOIDD");
    t_HiSIMHV1 = INPtypelook("HiSIMHV1");
    t_HiSIMHV2 = INPtypelook("HiSIMHV2");
    t_SOI3 = INPtypelook("SOI3");
    t_VDMOS = INPtypelook("VDMOS");
    t_Mos1 = INPtypelook("Mos1");
    t_Mos2 = INPtypelook("Mos2");
    t_Mos3 = INPtypelook("Mos3");
    t_Mos5 = INPtypelook("Mos5");
    t_Mos6 = INPtypelook("Mos6");
    t_Mos8 = INPtypelook("Mos8");
    t_Mos9 = INPtypelook("Mos9");
    t_BSIM1 = INPtypelook("BSIM1");
    t_BSIM2 = INPtypelook("BSIM2");
    t_BSIM3 = INPtypelook("BSIM3");
    t_BSIM3v32 = INPtypelook("BSIM3v32");
    t_BSIM4 = INPtypelook("BSIM4");
    t_BSIM4v5 = INPtypelook("BSIM4v5");
    t_BSIM4v6 = INPtypelook("BSIM4v6");
    t_BSIM4v7 = INPtypelook("BSIM4v7");
    t_BSIM3v0 = INPtypelook("BSIM3v0");
    t_BSIM3v1 = INPtypelook("BSIM3v1");
    t_HiSIM2 = INPtypelook("HiSIM2");
#ifdef CIDER
    t_NUMOS = INPtypelook("NUMOS");
#endif
}

static inline int
model_numnodes(int type)
{
    if (type == t_B4SOI || type == t_B3SOIPD || type == t_B3SOIFD || type == t_B3SOIDD)
        return 7;
    if (type == t_HiSIMHV1 || type == t_HiSIMHV2 || type == t_SOI3)
        return 6;
    if (type == t_VDMOS)
        return 5;
    return 4;
}

void
INP2M(CKTcircuit *ckt, INPtables *tab, struct card *current)
{
    int type;                  /* the type the model says it is */
    char *line;                /* the part of the current line left to parse */
    char *name = NULL;         /* the MOSFET's name */
    const int max_i = 7;
    CKTnode *node[7];
    int error;                 /* error code temporary */
    int numnodes;              /* flag indicating 4 or 5 (or 6 or 7) nodes */
    GENinstance *fast;         /* pointer to the actual instance */
    int waslead;               /* flag to indicate that funny unlabeled number was found */
    double leadval;            /* actual value of unlabeled number */
    INPmodel *thismodel = NULL;/* pointer to model description for user's model */
    GENmodel *mdfast;          /* pointer to the actual model */
    int i;
    const char *tok;
    size_t tok_len;

    init_model_types();

    line = current->line;

    INPgetNetTokSlice(&line, &tok, &tok_len, 1);
    INPinsertSlice(tok, tok_len, tab, &name);

    for (i = 0; ; i++) {
        INPgetNetTokSlice(&line, &tok, &tok_len, 1);

        if (i >= 3) {
            char mod_buf[256];
            char *mod_str = mod_buf;
            if (tok_len < sizeof(mod_buf)) {
                memcpy(mod_buf, tok, tok_len);
                mod_buf[tok_len] = '\0';
            } else {
                mod_str = copy_substring((char *)tok, (char *)(tok + tok_len));
            }

            txfree(INPgetMod(ckt, mod_str, &thismodel, tab));

            /* check if using model binning -- pass in line since need 'l' and 'w' */
            if (!thismodel)
                txfree(INPgetModBin(ckt, mod_str, &thismodel, tab, line));

            if (mod_str != mod_buf)
                tfree(mod_str);

            if (thismodel) {
                INPinsertSlice(tok, tok_len, tab, NULL);
                break;
            }
        }
        if (i >= max_i) {
            LITERR ("could not find a valid modelname");
            return;
        }
        INPtermInsertSlice(ckt, tok, tok_len, tab, &node[i], NULL);
    }

    /* We have at least 4 nodes, except for VDMOS */
    if (i == 3 && thismodel->INPmodType != t_VDMOS) {
        LITERR("not enough nodes");
        return;
    }

    int model_numnodes_ = model_numnodes(thismodel->INPmodType);
    if (i > model_numnodes_) {
        LITERR ("too many nodes connected to instance");
        return;
    }

    numnodes = i;
    type = thismodel->INPmodType;

    if (type != t_Mos1 && type != t_Mos2 && type != t_Mos3 &&
        type != t_Mos5 && type != t_Mos6 && type != t_Mos8 &&
        type != t_Mos9 && type != t_BSIM1 && type != t_BSIM2 &&
        type != t_BSIM3 && type != t_BSIM3v32 && type != t_B4SOI &&
        type != t_B3SOIPD && type != t_B3SOIFD && type != t_B3SOIDD &&
        type != t_BSIM4 && type != t_BSIM4v5 && type != t_BSIM4v6 &&
        type != t_BSIM4v7 && type != t_BSIM3v0 && type != t_BSIM3v1 &&
        type != t_SOI3 &&
#ifdef CIDER
        type != t_NUMOS &&
#endif
        type != t_HiSIM2 && type != t_HiSIMHV1 &&
        type != t_HiSIMHV2 && type != t_VDMOS)
    {
        LITERR ("incorrect model type");
        return;
    }

    mdfast = thismodel->INPmodfast;

    IFC (newInstance, (ckt, mdfast, &fast, name));

    for (i = 0; i < model_numnodes_; i++)
        if (i < numnodes)
            IFC (bindNode, (ckt, fast, i + 1, node[i]));
        else
            GENnode(fast)[i] = -1;

    double scale = 1.0;
    if (!cp_getvar("scale", CP_REAL, &scale, 0))
        scale = 1.0;

    if (type == t_BSIM4v5) {
        int fast_err = BSIM4v5FastParseLine((struct BSIM4v5instance *)fast, &line, scale);
        if (fast_err == 0)
            return;
    } else if (type == t_BSIM4v6) {
        int fast_err = BSIM4v6FastParseLine((struct BSIM4v6instance *)fast, &line, scale);
        if (fast_err == 0)
            return;
    }

    PARSECALL ((&line, ckt, type, fast, &leadval, &waslead, tab));
    if (waslead)
        LITERR (" error:  no unlabeled parameter permitted on mosfet\n");
}
