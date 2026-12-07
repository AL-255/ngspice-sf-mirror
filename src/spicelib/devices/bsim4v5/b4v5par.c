/**** BSIM4.5.0 Released by Xuemei (Jane) Xi 07/29/2005 ****/

/**********
 * Copyright 2004 Regents of the University of California. All rights reserved.
 * File: b4par.c of BSIM4.5.0.
 * Author: 2000 Weidong Liu
 * Authors: 2001- Xuemei Xi, Mohan Dunga, Ali Niknejad, Chenming Hu.
 * Project Director: Prof. Chenming Hu.
 * Modified by Xuemei Xi, 04/06/2001.
 * Modified by Xuemei Xi, 11/15/2002.
 * Modified by Xuemei Xi, 05/09/2003.
 * Modified by Xuemei Xi, Mohan Dunga, 07/29/2005.
**********/

#include "ngspice/ngspice.h"
#include "ngspice/ifsim.h"
#include "bsim4v5def.h"
#include "ngspice/sperror.h"
#include "ngspice/suffix.h"
#include "ngspice/fteext.h"

int
BSIM4v5param(
int param,
IFvalue *value,
GENinstance *inst,
IFvalue *select)
{
    double scale;

    BSIM4v5instance *here = (BSIM4v5instance*)inst;

    NG_IGNORE(select);

    if (!cp_getvar("scale", CP_REAL, &scale, 0))
        scale = 1;

    switch (param) {
        case BSIM4v5_W:
            here->BSIM4v5w = value->rValue*scale;
            here->BSIM4v5wGiven = TRUE;
            break;
        case BSIM4v5_L:
            here->BSIM4v5l = value->rValue*scale;
            here->BSIM4v5lGiven = TRUE;
            break;
        case BSIM4v5_M:
            here->BSIM4v5m = value->rValue;
            here->BSIM4v5mGiven = TRUE;
            break;
        case BSIM4v5_NF:
            here->BSIM4v5nf = value->rValue;
            here->BSIM4v5nfGiven = TRUE;
            break;
        case BSIM4v5_MIN:
            here->BSIM4v5min = value->iValue;
            here->BSIM4v5minGiven = TRUE;
            break;
        case BSIM4v5_AS:
            here->BSIM4v5sourceArea = value->rValue*scale*scale;
            here->BSIM4v5sourceAreaGiven = TRUE;
            break;
        case BSIM4v5_AD:
            here->BSIM4v5drainArea = value->rValue*scale*scale;
            here->BSIM4v5drainAreaGiven = TRUE;
            break;
        case BSIM4v5_PS:
            here->BSIM4v5sourcePerimeter = value->rValue*scale;
            here->BSIM4v5sourcePerimeterGiven = TRUE;
            break;
        case BSIM4v5_PD:
            here->BSIM4v5drainPerimeter = value->rValue*scale;
            here->BSIM4v5drainPerimeterGiven = TRUE;
            break;
        case BSIM4v5_NRS:
            here->BSIM4v5sourceSquares = value->rValue;
            here->BSIM4v5sourceSquaresGiven = TRUE;
            break;
        case BSIM4v5_NRD:
            here->BSIM4v5drainSquares = value->rValue;
            here->BSIM4v5drainSquaresGiven = TRUE;
            break;
        case BSIM4v5_OFF:
            here->BSIM4v5off = value->iValue;
            break;
        case BSIM4v5_SA:
            here->BSIM4v5sa = value->rValue*scale;
            here->BSIM4v5saGiven = TRUE;
            break;
        case BSIM4v5_SB:
            here->BSIM4v5sb = value->rValue*scale;
            here->BSIM4v5sbGiven = TRUE;
            break;
        case BSIM4v5_SD:
            here->BSIM4v5sd = value->rValue*scale;
            here->BSIM4v5sdGiven = TRUE;
            break;
        case BSIM4v5_SCA:
            here->BSIM4v5sca = value->rValue;
            here->BSIM4v5scaGiven = TRUE;
            break;
        case BSIM4v5_SCB:
            here->BSIM4v5scb = value->rValue;
            here->BSIM4v5scbGiven = TRUE;
            break;
        case BSIM4v5_SCC:
            here->BSIM4v5scc = value->rValue;
            here->BSIM4v5sccGiven = TRUE;
            break;
        case BSIM4v5_SC:
            here->BSIM4v5sc = value->rValue*scale;
            here->BSIM4v5scGiven = TRUE;
            break;
        case BSIM4v5_RBSB:
            here->BSIM4v5rbsb = value->rValue;
            here->BSIM4v5rbsbGiven = TRUE;
            break;
        case BSIM4v5_RBDB:
            here->BSIM4v5rbdb = value->rValue;
            here->BSIM4v5rbdbGiven = TRUE;
            break;
        case BSIM4v5_RBPB:
            here->BSIM4v5rbpb = value->rValue;
            here->BSIM4v5rbpbGiven = TRUE;
            break;
        case BSIM4v5_RBPS:
            here->BSIM4v5rbps = value->rValue;
            here->BSIM4v5rbpsGiven = TRUE;
            break;
        case BSIM4v5_RBPD:
            here->BSIM4v5rbpd = value->rValue;
            here->BSIM4v5rbpdGiven = TRUE;
            break;
        case BSIM4v5_DELVTO:
            here->BSIM4v5delvto = value->rValue;
            here->BSIM4v5delvtoGiven = TRUE;
            break;
        case BSIM4v5_MULU0:
            here->BSIM4v5mulu0 = value->rValue;
            here->BSIM4v5mulu0Given = TRUE;
            break;
        case BSIM4v5_DTEMP:
            here->BSIM4v5dtemp = value->rValue;
            here->BSIM4v5dtempGiven = TRUE;
            return(OK);
        case BSIM4v5_XGW:
            here->BSIM4v5xgw = value->rValue;
            here->BSIM4v5xgwGiven = TRUE;
            break;
        case BSIM4v5_NGCON:
            here->BSIM4v5ngcon = value->rValue;
            here->BSIM4v5ngconGiven = TRUE;
            break;
        case BSIM4v5_TRNQSMOD:
            here->BSIM4v5trnqsMod = value->iValue;
            here->BSIM4v5trnqsModGiven = TRUE;
            break;
        case BSIM4v5_ACNQSMOD:
            here->BSIM4v5acnqsMod = value->iValue;
            here->BSIM4v5acnqsModGiven = TRUE;
            break;
        case BSIM4v5_RBODYMOD:
            here->BSIM4v5rbodyMod = value->iValue;
            here->BSIM4v5rbodyModGiven = TRUE;
            break;
        case BSIM4v5_RGATEMOD:
            here->BSIM4v5rgateMod = value->iValue;
            here->BSIM4v5rgateModGiven = TRUE;
            break;
        case BSIM4v5_GEOMOD:
            here->BSIM4v5geoMod = value->iValue;
            here->BSIM4v5geoModGiven = TRUE;
            break;
        case BSIM4v5_RGEOMOD:
            here->BSIM4v5rgeoMod = value->iValue;
            here->BSIM4v5rgeoModGiven = TRUE;
            break;
        case BSIM4v5_IC_VDS:
            here->BSIM4v5icVDS = value->rValue;
            here->BSIM4v5icVDSGiven = TRUE;
            break;
        case BSIM4v5_IC_VGS:
            here->BSIM4v5icVGS = value->rValue;
            here->BSIM4v5icVGSGiven = TRUE;
            break;
        case BSIM4v5_IC_VBS:
            here->BSIM4v5icVBS = value->rValue;
            here->BSIM4v5icVBSGiven = TRUE;
            break;
        case BSIM4v5_IC:
            /* FALLTHROUGH added to suppress GCC warning due to
             * -Wimplicit-fallthrough flag */
            switch (value->v.numValue) {
                case 3:
                    here->BSIM4v5icVBS = *(value->v.vec.rVec+2);
                    here->BSIM4v5icVBSGiven = TRUE;
                    /* FALLTHROUGH */
                case 2:
                    here->BSIM4v5icVGS = *(value->v.vec.rVec+1);
                    here->BSIM4v5icVGSGiven = TRUE;
                    /* FALLTHROUGH */
                case 1:
                    here->BSIM4v5icVDS = *(value->v.vec.rVec);
                    here->BSIM4v5icVDSGiven = TRUE;
                    break;
                default:
                    return(E_BADPARM);
            }
            break;
        default:
            return(E_BADPARM);
    }
    return(OK);
}

extern double INPevaluate(char **, int *, int);

int
BSIM4v5FastParseLine(BSIM4v5instance *here, char **line, double scale)
{
    char *s = *line;

    while (*s != '\0') {
        while (*s == ' ' || *s == '\t' || *s == ',' || *s == '\r' || *s == '\n')
            s++;
        if (*s == '\0' || *s == ';' || *s == '$') {
            *line = s;
            return 0;
        }

        char *param_start = s;
        while (*s != '\0' && *s != '=' && *s != ' ' && *s != '\t' && *s != ',' && *s != '\r' && *s != '\n')
            s++;

        size_t plen = (size_t)(s - param_start);
        if (plen == 0)
            break;

        while (*s == ' ' || *s == '\t')
            s++;

        if (*s == '=') {
            s++;
            while (*s == ' ' || *s == '\t')
                s++;
        }

        int err = 0;
        double val = INPevaluate(&s, &err, 0);
        if (err != 0) {
            if (plen == 3 && (param_start[0] == 'o' || param_start[0] == 'O') &&
                             (param_start[1] == 'f' || param_start[1] == 'F') &&
                             (param_start[2] == 'f' || param_start[2] == 'F')) {
                here->BSIM4v5off = 1;
                continue;
            }
            *line = param_start;
            return -1;
        }
        while ((*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z'))
            s++;
        if (*s != '\0' && *s != ' ' && *s != '\t' && *s != ',' &&
            *s != '\r' && *s != '\n' && *s != ';' && *s != '$') {
            *line = param_start;
            return -1;
        }

        if (plen == 1) {
            char c = tolower_c(param_start[0]);
            if (c == 'l') {
                here->BSIM4v5l = val * scale;
                here->BSIM4v5lGiven = TRUE;
            } else if (c == 'w') {
                here->BSIM4v5w = val * scale;
                here->BSIM4v5wGiven = TRUE;
            } else if (c == 'm') {
                here->BSIM4v5m = val;
                here->BSIM4v5mGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 2) {
            char c0 = tolower_c(param_start[0]);
            char c1 = tolower_c(param_start[1]);
            if (c0 == 'n' && c1 == 'f') {
                here->BSIM4v5nf = val;
                here->BSIM4v5nfGiven = TRUE;
            } else if (c0 == 'a' && c1 == 's') {
                here->BSIM4v5sourceArea = val * scale * scale;
                here->BSIM4v5sourceAreaGiven = TRUE;
            } else if (c0 == 'a' && c1 == 'd') {
                here->BSIM4v5drainArea = val * scale * scale;
                here->BSIM4v5drainAreaGiven = TRUE;
            } else if (c0 == 'p' && c1 == 's') {
                here->BSIM4v5sourcePerimeter = val * scale;
                here->BSIM4v5sourcePerimeterGiven = TRUE;
            } else if (c0 == 'p' && c1 == 'd') {
                here->BSIM4v5drainPerimeter = val * scale;
                here->BSIM4v5drainPerimeterGiven = TRUE;
            } else if (c0 == 's' && c1 == 'a') {
                here->BSIM4v5sa = val * scale;
                here->BSIM4v5saGiven = TRUE;
            } else if (c0 == 's' && c1 == 'b') {
                here->BSIM4v5sb = val * scale;
                here->BSIM4v5sbGiven = TRUE;
            } else if (c0 == 's' && c1 == 'd') {
                here->BSIM4v5sd = val * scale;
                here->BSIM4v5sdGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c') {
                here->BSIM4v5sc = val * scale;
                here->BSIM4v5scGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 3) {
            char c0 = tolower_c(param_start[0]);
            char c1 = tolower_c(param_start[1]);
            char c2 = tolower_c(param_start[2]);
            if (c0 == 'n' && c1 == 'r' && c2 == 'd') {
                here->BSIM4v5drainSquares = val;
                here->BSIM4v5drainSquaresGiven = TRUE;
            } else if (c0 == 'n' && c1 == 'r' && c2 == 's') {
                here->BSIM4v5sourceSquares = val;
                here->BSIM4v5sourceSquaresGiven = TRUE;
            } else if (c0 == 'm' && c1 == 'i' && c2 == 'n') {
                here->BSIM4v5min = (int)floor(val + 0.5);
                here->BSIM4v5minGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c' && c2 == 'a') {
                here->BSIM4v5sca = val;
                here->BSIM4v5scaGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c' && c2 == 'b') {
                here->BSIM4v5scb = val;
                here->BSIM4v5scbGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c' && c2 == 'c') {
                here->BSIM4v5scc = val;
                here->BSIM4v5sccGiven = TRUE;
            } else if (c0 == 'x' && c1 == 'g' && c2 == 'w') {
                here->BSIM4v5xgw = val * scale;
                here->BSIM4v5xgwGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 5) {
            if (!strncasecmp(param_start, "mulu0", 5)) {
                here->BSIM4v5mulu0 = val;
                here->BSIM4v5mulu0Given = TRUE;
            } else if (!strncasecmp(param_start, "ngcon", 5)) {
                here->BSIM4v5ngcon = val;
                here->BSIM4v5ngconGiven = TRUE;
            } else if (!strncasecmp(param_start, "dtemp", 5)) {
                here->BSIM4v5dtemp = val;
                here->BSIM4v5dtempGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 6) {
            if (!strncasecmp(param_start, "delvto", 6) || !strncasecmp(param_start, "delvt0", 6)) {
                here->BSIM4v5delvto = val;
                here->BSIM4v5delvtoGiven = TRUE;
            } else if (!strncasecmp(param_start, "geomod", 6)) {
                here->BSIM4v5geoMod = (int)floor(val + 0.5);
                here->BSIM4v5geoModGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 4) {
            if (!strncasecmp(param_start, "rbdb", 4)) {
                here->BSIM4v5rbdb = val;
                here->BSIM4v5rbdbGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbsb", 4)) {
                here->BSIM4v5rbsb = val;
                here->BSIM4v5rbsbGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbpb", 4)) {
                here->BSIM4v5rbpb = val;
                here->BSIM4v5rbpbGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbps", 4)) {
                here->BSIM4v5rbps = val;
                here->BSIM4v5rbpsGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbpd", 4)) {
                here->BSIM4v5rbpd = val;
                here->BSIM4v5rbpdGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 7) {
            if (!strncasecmp(param_start, "rgeomod", 7)) {
                here->BSIM4v5rgeoMod = (int)floor(val + 0.5);
                here->BSIM4v5rgeoModGiven = TRUE;
            } else if (!strncasecmp(param_start, "rgatemod", 7)) {
                here->BSIM4v5rgateMod = (int)floor(val + 0.5);
                here->BSIM4v5rgateModGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbodymod", 7)) {
                here->BSIM4v5rbodyMod = (int)floor(val + 0.5);
                here->BSIM4v5rbodyModGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else {
            *line = param_start;
            return -1;
        }
    }

    *line = s;
    return 0;
}
