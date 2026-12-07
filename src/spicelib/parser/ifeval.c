/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Thomas L. Quarles
**********/

#include "ngspice/ngspice.h"
#include <stdio.h>
#include "ngspice/ifsim.h"
#include "ngspice/inpmacs.h"
#include "ngspice/fteext.h"
#include "ngspice/iferrmsg.h"
#include "ngspice/inpptree.h"
#include "inpxx.h"
#include "ngspice/cktdefs.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Uncomment to allow tracing */
/*#define TRACE*/


extern double PTfudge_factor;

static int PTeval(INPparseNode * tree, double gmin, double *res,
		  double *vals);

#if NGSPICE_OPT_GENERAL
enum {
    PTBC_CONST = 0,
    PTBC_VAR,
    PTBC_TIME,
    PTBC_TEMP,
    PTBC_FREQ,
    PTBC_ADD,
    PTBC_SUB,
    PTBC_MUL,
    PTBC_DIV,
    PTBC_NEG,
    PTBC_ABS,
    PTBC_TANH,
    PTBC_COSH,
    PTBC_SINH,
    PTBC_SQRT,
    PTBC_UNARY_FN,
    PTBC_UNARY_PRIV,
    PTBC_BINARY_FN
};

typedef struct {
    uint16_t op;
    uint16_t a;
    uint16_t b;
    uint16_t pad;
    double   c;
    void   (*fn)(void);
    void    *data;
    const char *funcname;
} PTBCInstr;

#define PTBC_MAX_INS 512
#define PTBC_MAX_OUT 33

typedef struct {
    int n_ins;
    int n_vars;
    uint16_t out_reg[PTBC_MAX_OUT]; /* [0] = result, [1..n_vars] = derivs */
    PTBCInstr ins[1];
} PTBCProg;

static int
ptbc_emit(PTBCInstr *buf, int *n_io, const PTBCInstr *cand)
{
    int n = *n_io;
    for (int k = 0; k < n; k++) {
        if (buf[k].op != cand->op)
            continue;
        switch (cand->op) {
        case PTBC_CONST:
            if (memcmp(&buf[k].c, &cand->c, sizeof(double)) == 0)
                return k;
            break;
        case PTBC_VAR:
            if (buf[k].a == cand->a)
                return k;
            break;
        case PTBC_TIME:
        case PTBC_TEMP:
        case PTBC_FREQ:
            if (buf[k].data == cand->data)
                return k;
            break;
        case PTBC_ADD:
        case PTBC_MUL:
            if ((buf[k].a == cand->a && buf[k].b == cand->b) ||
                (buf[k].a == cand->b && buf[k].b == cand->a))
                return k;
            break;
        case PTBC_SUB:
        case PTBC_DIV:
            if (buf[k].a == cand->a && buf[k].b == cand->b)
                return k;
            break;
        case PTBC_NEG:
        case PTBC_ABS:
        case PTBC_TANH:
        case PTBC_COSH:
        case PTBC_SINH:
        case PTBC_SQRT:
            if (buf[k].a == cand->a)
                return k;
            break;
        case PTBC_UNARY_FN:
            if (buf[k].a == cand->a && buf[k].fn == cand->fn)
                return k;
            break;
        case PTBC_UNARY_PRIV:
            if (buf[k].a == cand->a && buf[k].fn == cand->fn && buf[k].data == cand->data)
                return k;
            break;
        case PTBC_BINARY_FN:
            if (buf[k].a == cand->a && buf[k].b == cand->b && buf[k].fn == cand->fn)
                return k;
            break;
        default:
            break;
        }
    }
    if (n >= PTBC_MAX_INS)
        return -1;
    buf[n] = *cand;
    *n_io = n + 1;
    return n;
}

static int
ptbc_compile_node(const INPparseNode *node, PTBCInstr *buf, int *n_io)
{
    if (!node)
        return -1;
    PTBCInstr ins;
    memset(&ins, 0, sizeof(ins));
    switch (node->type) {
    case PT_CONSTANT:
        ins.op = PTBC_CONST;
        ins.c  = node->constant;
        return ptbc_emit(buf, n_io, &ins);
    case PT_VAR:
        if (node->valueIndex < 0 || node->valueIndex >= 32768)
            return -1;
        ins.op = PTBC_VAR;
        ins.a  = (uint16_t)node->valueIndex;
        return ptbc_emit(buf, n_io, &ins);
    case PT_TIME:
        ins.op   = PTBC_TIME;
        ins.data = node->data;
        return ptbc_emit(buf, n_io, &ins);
    case PT_TEMPERATURE:
        ins.op   = PTBC_TEMP;
        ins.data = node->data;
        return ptbc_emit(buf, n_io, &ins);
    case PT_FREQUENCY:
        ins.op   = PTBC_FREQ;
        ins.data = node->data;
        return ptbc_emit(buf, n_io, &ins);
    case PT_PLUS:
    case PT_MINUS:
    case PT_TIMES:
    case PT_DIVIDE:
    case PT_POWER: {
        int rl = ptbc_compile_node(node->left, buf, n_io);
        if (rl < 0) return -1;
        int rr = ptbc_compile_node(node->right, buf, n_io);
        if (rr < 0) return -1;
        ins.a = (uint16_t)rl;
        ins.b = (uint16_t)rr;
        ins.fn = node->function;
        ins.funcname = node->funcname;
        if (node->type == PT_PLUS)        ins.op = PTBC_ADD;
        else if (node->type == PT_MINUS)  ins.op = PTBC_SUB;
        else if (node->type == PT_TIMES)  ins.op = PTBC_MUL;
        else if (node->type == PT_DIVIDE) ins.op = PTBC_DIV;
        else                              ins.op = PTBC_BINARY_FN;
        return ptbc_emit(buf, n_io, &ins);
    }
    case PT_FUNCTION:
        switch (node->funcnum) {
        case PTF_POW:
        case PTF_PWR:
        case PTF_MIN:
        case PTF_MAX: {
            if (!node->left) return -1;
            int rl = ptbc_compile_node(node->left->left, buf, n_io);
            if (rl < 0) return -1;
            int rr = ptbc_compile_node(node->left->right, buf, n_io);
            if (rr < 0) return -1;
            ins.op = PTBC_BINARY_FN;
            ins.a  = (uint16_t)rl;
            ins.b  = (uint16_t)rr;
            ins.fn = node->function;
            ins.funcname = node->funcname;
            return ptbc_emit(buf, n_io, &ins);
        }
        default: {
            int rl = ptbc_compile_node(node->left, buf, n_io);
            if (rl < 0) return -1;
            ins.a = (uint16_t)rl;
            ins.fn = node->function;
            ins.data = node->data;
            ins.funcname = node->funcname;
            if (node->data != NULL) {
                ins.op = PTBC_UNARY_PRIV;
            } else if (node->funcnum == PTF_UMINUS) {
                ins.op = PTBC_NEG;
            } else if (node->funcnum == PTF_ABS) {
                ins.op = PTBC_ABS;
            } else if (node->funcnum == PTF_TANH) {
                ins.op = PTBC_TANH;
            } else if (node->funcnum == PTF_COSH) {
                ins.op = PTBC_COSH;
            } else if (node->funcnum == PTF_SINH) {
                ins.op = PTBC_SINH;
            } else if (node->funcnum == PTF_SQRT) {
                ins.op = PTBC_SQRT;
            } else {
                ins.op = PTBC_UNARY_FN;
            }
            return ptbc_emit(buf, n_io, &ins);
        }
        }
    default:
        /* PT_TERN or exotic nodes fall back to recursive PTeval */
        return -1;
    }
}

static PTBCProg *
ptbc_compile_tree(INPparseTree *myTree)
{
    int nvars = myTree->p.numVars;
    if (nvars < 0 || nvars + 1 > PTBC_MAX_OUT) {
        myTree->compiledProg = (void *)(uintptr_t)1;
        return NULL;
    }
    PTBCInstr tmp[PTBC_MAX_INS];
    int n_ins = 0;
    uint16_t outs[PTBC_MAX_OUT];
    int r0 = ptbc_compile_node(myTree->tree, tmp, &n_ins);
    if (r0 < 0) {
        myTree->compiledProg = (void *)(uintptr_t)1;
        return NULL;
    }
    outs[0] = (uint16_t)r0;
    for (int i = 0; i < nvars; i++) {
        int ri = ptbc_compile_node(myTree->derivs[i], tmp, &n_ins);
        if (ri < 0) {
            myTree->compiledProg = (void *)(uintptr_t)1;
            return NULL;
        }
        outs[i + 1] = (uint16_t)ri;
    }
    size_t bytes = sizeof(PTBCProg) + (size_t)(n_ins > 0 ? (n_ins - 1) : 0) * sizeof(PTBCInstr);
    PTBCProg *prog = (PTBCProg *)tmalloc(bytes);
    if (!prog) {
        myTree->compiledProg = (void *)(uintptr_t)1;
        return NULL;
    }
    prog->n_ins = n_ins;
    prog->n_vars = nvars;
    memcpy(prog->out_reg, outs, (size_t)(nvars + 1) * sizeof(uint16_t));
    memcpy(prog->ins, tmp, (size_t)n_ins * sizeof(PTBCInstr));
    myTree->compiledProg = prog;
    return prog;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static int
ptbc_exec(const PTBCProg * restrict prog, double gmin, double * restrict result,
          const double * restrict vals, double * restrict derivs)
{
    double reg[PTBC_MAX_INS];
    const PTBCInstr * restrict ins = prog->ins;
    const int n_ins = prog->n_ins;
    const double fudge = gmin * 1.0e-20;
    PTfudge_factor = fudge;

    for (int k = 0; k < n_ins; k++) {
        const PTBCInstr * restrict ip = &ins[k];
        double v;
        switch (ip->op) {
        case PTBC_CONST:
            v = ip->c;
            break;
        case PTBC_VAR:
            v = vals[ip->a];
            break;
        case PTBC_ADD: {
            double r1 = reg[ip->a], r2 = reg[ip->b];
            v = r1 + r2;
            if (v == HUGE) {
                fprintf(stderr, "\nError: %g, %g out of range for %s\n", r1, r2, ip->funcname);
                return E_PARMVAL;
            }
            break;
        }
        case PTBC_SUB: {
            double r1 = reg[ip->a], r2 = reg[ip->b];
            v = r1 - r2;
            if (v == HUGE) {
                fprintf(stderr, "\nError: %g, %g out of range for %s\n", r1, r2, ip->funcname);
                return E_PARMVAL;
            }
            break;
        }
        case PTBC_MUL: {
            double r1 = reg[ip->a], r2 = reg[ip->b];
            v = r1 * r2;
            if (v == HUGE) {
                fprintf(stderr, "\nError: %g, %g out of range for %s\n", r1, r2, ip->funcname);
                return E_PARMVAL;
            }
            break;
        }
        case PTBC_DIV: {
            double r1 = reg[ip->a], r2 = reg[ip->b];
            double d = (r2 >= 0.0) ? (r2 + fudge) : (r2 - fudge);
            if (d == 0.0 || (v = r1 / d) == HUGE) {
                fprintf(stderr, "\nError: %g, %g out of range for %s\n", r1, r2, ip->funcname);
                return E_PARMVAL;
            }
            break;
        }
        case PTBC_NEG:
            v = -reg[ip->a];
            break;
        case PTBC_ABS:
            v = fabs(reg[ip->a]);
            break;
        case PTBC_TANH:
            v = tanh(reg[ip->a]);
            break;
        case PTBC_COSH:
            v = cosh(reg[ip->a]);
            if (v == HUGE) {
                fprintf(stderr, "Error: %g out of range for %s\n", reg[ip->a], ip->funcname);
                return E_PARMVAL;
            }
            break;
        case PTBC_SINH:
            v = sinh(reg[ip->a]);
            if (v == HUGE) {
                fprintf(stderr, "Error: %g out of range for %s\n", reg[ip->a], ip->funcname);
                return E_PARMVAL;
            }
            break;
        case PTBC_SQRT: {
            double r1 = reg[ip->a];
            if (r1 < 0.0) {
                fprintf(stderr, "Error: %g out of range for %s\n", r1, ip->funcname);
                return E_PARMVAL;
            }
            v = sqrt(r1);
            break;
        }
        case PTBC_TIME:
            v = ((const CKTcircuit *)ip->data)->CKTtime;
            break;
        case PTBC_TEMP:
            v = ((const CKTcircuit *)ip->data)->CKTtemp - CONSTCtoK;
            break;
        case PTBC_FREQ:
            v = (((const CKTcircuit *)ip->data)->CKTomega) / 2.0 / M_PI;
            break;
        case PTBC_UNARY_FN: {
            double r1 = reg[ip->a];
            v = PTunary(ip->fn)(r1);
            if (v == HUGE) {
                fprintf(stderr, "Error: %g out of range for %s\n", r1, ip->funcname);
                return E_PARMVAL;
            }
            break;
        }
        case PTBC_UNARY_PRIV: {
            double r1 = reg[ip->a];
            v = PTunary_with_private(ip->fn)(r1, ip->data);
            if (v == HUGE) {
                fprintf(stderr, "Error: %g out of range for %s\n", r1, ip->funcname);
                return E_PARMVAL;
            }
            break;
        }
        case PTBC_BINARY_FN: {
            double r1 = reg[ip->a], r2 = reg[ip->b];
            v = PTbinary(ip->fn)(r1, r2);
            if (v == HUGE) {
                fprintf(stderr, "Error: %g, %g out of range for %s\n", r1, r2, ip->funcname);
                return E_PARMVAL;
            }
            break;
        }
        default:
            return E_PANIC;
        }
        reg[k] = v;
    }

    *result = reg[prog->out_reg[0]];
    const int nv = prog->n_vars;
    for (int i = 0; i < nv; i++)
        derivs[i] = reg[prog->out_reg[i + 1]];
    return OK;
}
#endif



int
IFeval(IFparseTree * tree, double gmin, double *result, double *vals,
       double *derivs)
{
    int i, err;
    INPparseTree *myTree = (INPparseTree *) tree;

    if (!myTree) {
        fprintf(stderr, "\nInternal error: No tree to evaluate.\n");
        controlled_exit(EXIT_BAD);
    }

#if NGSPICE_OPT_GENERAL && !defined(TRACE)
    void *cp = myTree->compiledProg;
    if (__builtin_expect(cp == NULL, 0))
        cp = ptbc_compile_tree(myTree);
    if (__builtin_expect(cp != NULL && cp != (void *)(uintptr_t)1, 1)) {
        err = ptbc_exec((const PTBCProg *)cp, gmin, result, vals, derivs);
        if (__builtin_expect(err == OK, 1))
            return OK;
        if (ft_stricterror)
            controlled_exit(EXIT_BAD);
        return err;
    }
#endif

#ifdef TRACE
    INPptPrint("calling PTeval, tree = ", tree);
    printf("values:");
    for (i = 0; i < myTree->p.numVars; i++)
	printf("\tvar%d = %lg\n", i, vals[i]);
#endif

    if ((err = PTeval(myTree->tree, gmin, result, vals)) != OK) {
        if (ft_ngdebug) {
            INPptPrint("calling PTeval, tree = ", tree);
            printf("values:");
            for (i = 0; i < myTree->p.numVars; i++)
	        printf("\tvar%d = %lg\n", i, vals[i]);
        }
        if (ft_stricterror)
            controlled_exit(EXIT_BAD);
        return err;
    }

    for (i = 0; i < myTree->p.numVars; i++)
        if ((err = PTeval(myTree->derivs[i], gmin, &derivs[i], vals)) != OK) {
            if (ft_ngdebug) {
                INPptPrint("calling PTeval, tree = ", tree);
                printf("results: function = %lg\n", *result);
                for (i = 0; i < myTree->p.numVars; i++)
	                printf("\td / d var%d = %lg\n", i, derivs[i]);
            }
            if (ft_stricterror)
                controlled_exit(EXIT_BAD);
            return err;
        }

#ifdef TRACE
    printf("results: function = %lg\n", *result);
    for (i = 0; i < myTree->p.numVars; i++)
	printf("\td / d var%d = %lg\n", i, derivs[i]);
#endif

    return (OK);
}

static int
PTeval(INPparseNode * tree, double gmin, double *res, double *vals)
{
    double r1, r2;
    int err;

    PTfudge_factor = gmin * 1.0e-20; /* defaults to 1e-32, should be small enough */
    switch (tree->type) {
    case PT_CONSTANT:
	*res = tree->constant;
	break;

    case PT_VAR:
	*res = vals[tree->valueIndex];
	break;

    case PT_FUNCTION:
        switch(tree->funcnum) {
       
        case PTF_POW:
        case PTF_PWR:
        case PTF_MIN:
        case PTF_MAX:
            err = PTeval(tree->left->left, gmin, &r1, vals);
            if (err != OK)
                return (err);
            err = PTeval(tree->left->right, gmin, &r2, vals);
            if (err != OK)
                return (err);
            *res = PTbinary(tree -> function) (r1, r2);
            if (*res == HUGE) {
                fprintf(stderr, "Error: %g, %g out of range for %s\n",
                r1, r2, tree->funcname);
                return (E_PARMVAL);
            }
        break;
        /* fcns with single argument */
        default:
            err = PTeval(tree->left, gmin, &r1, vals);
            if (err != OK)
                return (err);
            if(tree->data == NULL)
                *res = PTunary(tree -> function) (r1);
            else
                *res = PTunary_with_private(tree -> function) (r1, tree->data);
            if (*res == HUGE) {
                fprintf(stderr, "Error: %g out of range for %s\n",
                r1, tree->funcname);
                return (E_PARMVAL);
            }
        break;
        }
	break;

    case PT_TERN:
      {
        INPparseNode *arg1 = tree->left;
        INPparseNode *arg2 = tree->right->left;
        INPparseNode *arg3 = tree->right->right;

        err = PTeval(arg1, gmin, &r1, vals);
        if (err != OK)
          return (err);

        /*FIXME > 0.0, >= 0.5, != 0.0 or what ? */
        err = PTeval((r1 != 0.0) ? arg2 : arg3, gmin, &r2, vals);
        if (err != OK)
           return (err);

        *res = r2;
        break;
      }

    case PT_PLUS:
    case PT_MINUS:
    case PT_TIMES:
    case PT_DIVIDE:
    case PT_POWER:
	err = PTeval(tree->left, gmin, &r1, vals);
	if (err != OK)
	    return (err);
	err = PTeval(tree->right, gmin, &r2, vals);
	if (err != OK)
	    return (err);
	*res = PTbinary(tree -> function) (r1, r2);
	if (*res == HUGE) {
	    fprintf(stderr, "\nError: %g, %g out of range for %s\n",
		    r1, r2, tree->funcname);
	    return (E_PARMVAL);
	}
	break;

    case PT_TIME:
        *res = ((CKTcircuit*) tree->data) -> CKTtime;
	break;

    case PT_TEMPERATURE:
        *res = ((CKTcircuit*) tree->data) -> CKTtemp - CONSTCtoK;
	break;
	
    case PT_FREQUENCY:
        *res = (((CKTcircuit*) tree->data) -> CKTomega)/2./M_PI;
	break;
	
    default:
	fprintf(stderr, "Internal Error: bad node type %d\n", tree->type);
	return (E_PANIC);
    }

    return (OK);
}
