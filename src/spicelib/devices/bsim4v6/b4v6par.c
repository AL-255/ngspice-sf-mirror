/**** BSIM4.6.2 Released by Wenwei Yang 07/31/2008 ****/

/**********
 * Copyright 2006 Regents of the University of California. All rights reserved.
 * File: b4par.c of BSIM4.6.2.
 * Author: 2000 Weidong Liu
 * Authors: 2001- Xuemei Xi, Mohan Dunga, Ali Niknejad, Chenming Hu.
 * Authors: 2006- Mohan Dunga, Ali Niknejad, Chenming Hu
 * Authors: 2007- Mohan Dunga, Wenwei Yang, Ali Niknejad, Chenming Hu
 * Project Director: Prof. Chenming Hu.
 * Modified by Xuemei Xi, 04/06/2001.
 * Modified by Xuemei Xi, 11/15/2002.
 * Modified by Xuemei Xi, 05/09/2003.
 * Modified by Xuemei Xi, Mohan Dunga, 07/29/2005.
**********/

#include "ngspice/ngspice.h"
#include "ngspice/ifsim.h"
#include "bsim4v6def.h"
#include "ngspice/sperror.h"
#include "ngspice/suffix.h"
#include "ngspice/fteext.h"

int
BSIM4v6param(
int param,
IFvalue *value,
GENinstance *inst,
IFvalue *select)
{
    double scale;

    BSIM4v6instance *here = (BSIM4v6instance*)inst;

    NG_IGNORE(select);

    if (!cp_getvar("scale", CP_REAL, &scale, 0))
        scale = 1;

    switch (param) {
        case BSIM4v6_W:
            here->BSIM4v6w = value->rValue*scale;
            here->BSIM4v6wGiven = TRUE;
            break;
        case BSIM4v6_L:
            here->BSIM4v6l = value->rValue*scale;
            here->BSIM4v6lGiven = TRUE;
            break;
        case BSIM4v6_M:
            here->BSIM4v6m = value->rValue;
            here->BSIM4v6mGiven = TRUE;
            break;
        case BSIM4v6_NF:
            here->BSIM4v6nf = value->rValue;
            here->BSIM4v6nfGiven = TRUE;
            break;
        case BSIM4v6_MIN:
            here->BSIM4v6min = value->iValue;
            here->BSIM4v6minGiven = TRUE;
            break;
        case BSIM4v6_AS:
            here->BSIM4v6sourceArea = value->rValue*scale*scale;
            here->BSIM4v6sourceAreaGiven = TRUE;
            break;
        case BSIM4v6_AD:
            here->BSIM4v6drainArea = value->rValue*scale*scale;
            here->BSIM4v6drainAreaGiven = TRUE;
            break;
        case BSIM4v6_PS:
            here->BSIM4v6sourcePerimeter = value->rValue*scale;
            here->BSIM4v6sourcePerimeterGiven = TRUE;
            break;
        case BSIM4v6_PD:
            here->BSIM4v6drainPerimeter = value->rValue*scale;
            here->BSIM4v6drainPerimeterGiven = TRUE;
            break;
        case BSIM4v6_NRS:
            here->BSIM4v6sourceSquares = value->rValue;
            here->BSIM4v6sourceSquaresGiven = TRUE;
            break;
        case BSIM4v6_NRD:
            here->BSIM4v6drainSquares = value->rValue;
            here->BSIM4v6drainSquaresGiven = TRUE;
            break;
        case BSIM4v6_OFF:
            here->BSIM4v6off = value->iValue;
            break;
        case BSIM4v6_SA:
            here->BSIM4v6sa = value->rValue;
            here->BSIM4v6saGiven = TRUE;
            break;
        case BSIM4v6_SB:
            here->BSIM4v6sb = value->rValue;
            here->BSIM4v6sbGiven = TRUE;
            break;
        case BSIM4v6_SD:
            here->BSIM4v6sd = value->rValue;
            here->BSIM4v6sdGiven = TRUE;
            break;
        case BSIM4v6_SCA:
            here->BSIM4v6sca = value->rValue;
            here->BSIM4v6scaGiven = TRUE;
            break;
        case BSIM4v6_SCB:
            here->BSIM4v6scb = value->rValue;
            here->BSIM4v6scbGiven = TRUE;
            break;
        case BSIM4v6_SCC:
            here->BSIM4v6scc = value->rValue;
            here->BSIM4v6sccGiven = TRUE;
            break;
        case BSIM4v6_SC:
            here->BSIM4v6sc = value->rValue;
            here->BSIM4v6scGiven = TRUE;
            break;
        case BSIM4v6_RBSB:
            here->BSIM4v6rbsb = value->rValue;
            here->BSIM4v6rbsbGiven = TRUE;
            break;
        case BSIM4v6_RBDB:
            here->BSIM4v6rbdb = value->rValue;
            here->BSIM4v6rbdbGiven = TRUE;
            break;
        case BSIM4v6_RBPB:
            here->BSIM4v6rbpb = value->rValue;
            here->BSIM4v6rbpbGiven = TRUE;
            break;
        case BSIM4v6_RBPS:
            here->BSIM4v6rbps = value->rValue;
            here->BSIM4v6rbpsGiven = TRUE;
            break;
        case BSIM4v6_RBPD:
            here->BSIM4v6rbpd = value->rValue;
            here->BSIM4v6rbpdGiven = TRUE;
            break;
        case BSIM4v6_DELVTO:
            here->BSIM4v6delvto = value->rValue;
            here->BSIM4v6delvtoGiven = TRUE;
            break;
        case BSIM4v6_MULU0:
            here->BSIM4v6mulu0 = value->rValue;
            here->BSIM4v6mulu0Given = TRUE;
            break;
        case BSIM4v6_DTEMP:
            here->BSIM4v6dtemp = value->rValue;
            here->BSIM4v6dtempGiven = TRUE;
            return(OK);
        case BSIM4v6_XGW:
            here->BSIM4v6xgw = value->rValue;
            here->BSIM4v6xgwGiven = TRUE;
            break;
        case BSIM4v6_NGCON:
            here->BSIM4v6ngcon = value->rValue;
            here->BSIM4v6ngconGiven = TRUE;
            break;
        case BSIM4v6_TRNQSMOD:
            here->BSIM4v6trnqsMod = value->iValue;
            here->BSIM4v6trnqsModGiven = TRUE;
            break;
        case BSIM4v6_ACNQSMOD:
            here->BSIM4v6acnqsMod = value->iValue;
            here->BSIM4v6acnqsModGiven = TRUE;
            break;
        case BSIM4v6_RBODYMOD:
            here->BSIM4v6rbodyMod = value->iValue;
            here->BSIM4v6rbodyModGiven = TRUE;
            break;
        case BSIM4v6_RGATEMOD:
            here->BSIM4v6rgateMod = value->iValue;
            here->BSIM4v6rgateModGiven = TRUE;
            break;
        case BSIM4v6_GEOMOD:
            here->BSIM4v6geoMod = value->iValue;
            here->BSIM4v6geoModGiven = TRUE;
            break;
        case BSIM4v6_RGEOMOD:
            here->BSIM4v6rgeoMod = value->iValue;
            here->BSIM4v6rgeoModGiven = TRUE;
            break;
        case BSIM4v6_IC_VDS:
            here->BSIM4v6icVDS = value->rValue;
            here->BSIM4v6icVDSGiven = TRUE;
            break;
        case BSIM4v6_IC_VGS:
            here->BSIM4v6icVGS = value->rValue;
            here->BSIM4v6icVGSGiven = TRUE;
            break;
        case BSIM4v6_IC_VBS:
            here->BSIM4v6icVBS = value->rValue;
            here->BSIM4v6icVBSGiven = TRUE;
            break;
        case BSIM4v6_IC:
    /* FALLTHROUGH added to suppress GCC warning due to
     * -Wimplicit-fallthrough flag */
            switch (value->v.numValue) {
                case 3:
                    here->BSIM4v6icVBS = *(value->v.vec.rVec+2);
                    here->BSIM4v6icVBSGiven = TRUE;
                    /* FALLTHROUGH */
                case 2:
                    here->BSIM4v6icVGS = *(value->v.vec.rVec+1);
                    here->BSIM4v6icVGSGiven = TRUE;
                    /* FALLTHROUGH */
                case 1:
                    here->BSIM4v6icVDS = *(value->v.vec.rVec);
                    here->BSIM4v6icVDSGiven = TRUE;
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
BSIM4v6FastParseLine(BSIM4v6instance *here, char **line, double scale)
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
                here->BSIM4v6off = 1;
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
                here->BSIM4v6l = val * scale;
                here->BSIM4v6lGiven = TRUE;
            } else if (c == 'w') {
                here->BSIM4v6w = val * scale;
                here->BSIM4v6wGiven = TRUE;
            } else if (c == 'm') {
                here->BSIM4v6m = val;
                here->BSIM4v6mGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 2) {
            char c0 = tolower_c(param_start[0]);
            char c1 = tolower_c(param_start[1]);
            if (c0 == 'n' && c1 == 'f') {
                here->BSIM4v6nf = val;
                here->BSIM4v6nfGiven = TRUE;
            } else if (c0 == 'a' && c1 == 's') {
                here->BSIM4v6sourceArea = val * scale * scale;
                here->BSIM4v6sourceAreaGiven = TRUE;
            } else if (c0 == 'a' && c1 == 'd') {
                here->BSIM4v6drainArea = val * scale * scale;
                here->BSIM4v6drainAreaGiven = TRUE;
            } else if (c0 == 'p' && c1 == 's') {
                here->BSIM4v6sourcePerimeter = val * scale;
                here->BSIM4v6sourcePerimeterGiven = TRUE;
            } else if (c0 == 'p' && c1 == 'd') {
                here->BSIM4v6drainPerimeter = val * scale;
                here->BSIM4v6drainPerimeterGiven = TRUE;
            } else if (c0 == 's' && c1 == 'a') {
                here->BSIM4v6sa = val;
                here->BSIM4v6saGiven = TRUE;
            } else if (c0 == 's' && c1 == 'b') {
                here->BSIM4v6sb = val;
                here->BSIM4v6sbGiven = TRUE;
            } else if (c0 == 's' && c1 == 'd') {
                here->BSIM4v6sd = val;
                here->BSIM4v6sdGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c') {
                here->BSIM4v6sc = val * scale;
                here->BSIM4v6scGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 3) {
            char c0 = tolower_c(param_start[0]);
            char c1 = tolower_c(param_start[1]);
            char c2 = tolower_c(param_start[2]);
            if (c0 == 'n' && c1 == 'r' && c2 == 'd') {
                here->BSIM4v6drainSquares = val;
                here->BSIM4v6drainSquaresGiven = TRUE;
            } else if (c0 == 'n' && c1 == 'r' && c2 == 's') {
                here->BSIM4v6sourceSquares = val;
                here->BSIM4v6sourceSquaresGiven = TRUE;
            } else if (c0 == 'm' && c1 == 'i' && c2 == 'n') {
                here->BSIM4v6min = (int)floor(val + 0.5);
                here->BSIM4v6minGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c' && c2 == 'a') {
                here->BSIM4v6sca = val;
                here->BSIM4v6scaGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c' && c2 == 'b') {
                here->BSIM4v6scb = val;
                here->BSIM4v6scbGiven = TRUE;
            } else if (c0 == 's' && c1 == 'c' && c2 == 'c') {
                here->BSIM4v6scc = val;
                here->BSIM4v6sccGiven = TRUE;
            } else if (c0 == 'x' && c1 == 'g' && c2 == 'w') {
                here->BSIM4v6xgw = val * scale;
                here->BSIM4v6xgwGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 5) {
            if (!strncasecmp(param_start, "mulu0", 5)) {
                here->BSIM4v6mulu0 = val;
                here->BSIM4v6mulu0Given = TRUE;
            } else if (!strncasecmp(param_start, "ngcon", 5)) {
                here->BSIM4v6ngcon = val;
                here->BSIM4v6ngconGiven = TRUE;
            } else if (!strncasecmp(param_start, "dtemp", 5)) {
                here->BSIM4v6dtemp = val;
                here->BSIM4v6dtempGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 6) {
            if (!strncasecmp(param_start, "delvto", 6) || !strncasecmp(param_start, "delvt0", 6)) {
                here->BSIM4v6delvto = val;
                here->BSIM4v6delvtoGiven = TRUE;
            } else if (!strncasecmp(param_start, "geomod", 6)) {
                here->BSIM4v6geoMod = (int)floor(val + 0.5);
                here->BSIM4v6geoModGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 4) {
            if (!strncasecmp(param_start, "rbdb", 4)) {
                here->BSIM4v6rbdb = val;
                here->BSIM4v6rbdbGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbsb", 4)) {
                here->BSIM4v6rbsb = val;
                here->BSIM4v6rbsbGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbpb", 4)) {
                here->BSIM4v6rbpb = val;
                here->BSIM4v6rbpbGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbps", 4)) {
                here->BSIM4v6rbps = val;
                here->BSIM4v6rbpsGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbpd", 4)) {
                here->BSIM4v6rbpd = val;
                here->BSIM4v6rbpdGiven = TRUE;
            } else {
                *line = param_start;
                return -1;
            }
        } else if (plen == 7) {
            if (!strncasecmp(param_start, "rgeomod", 7)) {
                here->BSIM4v6rgeoMod = (int)floor(val + 0.5);
                here->BSIM4v6rgeoModGiven = TRUE;
            } else if (!strncasecmp(param_start, "rgatemod", 7)) {
                here->BSIM4v6rgateMod = (int)floor(val + 0.5);
                here->BSIM4v6rgateModGiven = TRUE;
            } else if (!strncasecmp(param_start, "rbodymod", 7)) {
                here->BSIM4v6rbodyMod = (int)floor(val + 0.5);
                here->BSIM4v6rbodyModGiven = TRUE;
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
