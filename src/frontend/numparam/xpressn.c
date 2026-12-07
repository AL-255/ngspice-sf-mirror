/* xpressn.c                Copyright (C)  2002    Georg Post

   This file is part of Numparam, see:  readme.txt
   Free software under the terms of the GNU Lesser General Public License
*/

#include "ngspice/ngspice.h"

#include "general.h"
#include "numparam.h"
#include "ngspice/cpdefs.h"
#include "ngspice/ftedefs.h"
#include "ngspice/dvec.h"
#include "../frontend/variable.h"
#include "ngspice/compatmode.h"
#include "ngspice/stringskip.h"
#include "ngspice/iferrmsg.h"
#include "ngspice/fteext.h"


/* random numbers in /maths/misc/randnumb.c */
#include "ngspice/randnumb.h"

/************ keywords ************/

extern long dynsubst;           /* see inpcom.c */

#define  S_init   0
#define  S_atom   1
#define  S_binop  2
#define  S_unop   3
#define  S_stop   4

static char* sort_idlist(char *list);
static char *string_expr(dico_t *, DSTRINGPTR, const char *, const char *);

static double
ternary_fcn(double conditional, double if_value, double else_value)
{
    if (conditional != 0.0)
        return if_value;
    else
        return else_value;
}


unsigned long long ng_rng_draw_gen = 0;

static double
agauss(double nominal_val, double abs_variation, double sigma)
{
    double stdvar;
    if (abs_variation <= 0 || sigma <= 0)
        return nominal_val;
    ng_rng_draw_gen++;
    stdvar = abs_variation / sigma;
    return (nominal_val + stdvar * gauss1());
}


static double
gauss(double nominal_val, double rel_variation, double sigma)
{
    double stdvar;
    if (rel_variation <= 0 || sigma <= 0)
        return nominal_val;
    ng_rng_draw_gen++;
    stdvar = nominal_val * rel_variation / sigma;
    return (nominal_val + stdvar * gauss1());
}


static double
unif(double nominal_val, double rel_variation)
{
    if (rel_variation != 0.0)
        ng_rng_draw_gen++;
    return (nominal_val + nominal_val * rel_variation * drand());
}


static double
aunif(double nominal_val, double abs_variation)
{
    if (abs_variation != 0.0)
        ng_rng_draw_gen++;
    return (nominal_val + abs_variation * drand());
}


static double
limit(double nominal_val, double abs_variation)
{
    if (abs_variation != 0.0)
        ng_rng_draw_gen++;
    return (nominal_val + (drand() > 0 ? abs_variation : -1. * abs_variation));
}

/* The list of built-in functions. Patch 'mathfunction' & 'fast_fmath_keyword' to add more.
 * Function "vec" and following take a string argument and must come last.
 */


enum {
    XFU_SQR = 1, XFU_SQRT, XFU_SIN, XFU_COS, XFU_EXP, XFU_LN, XFU_ARCTAN, XFU_ABS, XFU_POW, XFU_PWR, XFU_MAX, XFU_MIN, XFU_INT, XFU_LOG, XFU_LOG10, XFU_SINH, XFU_COSH,
    XFU_TANH, XFU_TERNARY_FCN, XFU_AGAUSS, XFU_SGN, XFU_GAUSS, XFU_UNIF, XFU_AUNIF, XFU_LIMIT, XFU_CEIL, XFU_FLOOR,
    XFU_ASIN, XFU_ACOS, XFU_ATAN, XFU_ASINH, XFU_ACOSH, XFU_ATANH, XFU_TAN, XFU_NINT,
    XFU_VEC, XFU_VAR // String arguments.
};


static double
mathfunction(int f, double z, double x)
{
    double y;
    switch (f)
    {
    case XFU_SQR:
        y = x * x;
        break;
    case XFU_SQRT:
        y = sqrt(x);
        break;
    case XFU_SIN:
        y = sin(x);
        break;
    case XFU_COS:
        y = cos(x);
        break;
    case XFU_EXP:
        y = exp(x);
        break;
    case XFU_LN:
        y = log(x);
        break;
    case XFU_ARCTAN:
        y = atan(x);
        break;
    case XFU_ABS:
        y = fabs(x);
        break;
    case XFU_POW:
        y = pow(z, x);
        break;
    case XFU_PWR:
        y = pow(fabs(z), x);
        break;
    case XFU_MAX:
        y = MAX(x, z);
        break;
    case XFU_MIN:
        y = MIN(x, z);
        break;
    case XFU_INT:
        y = trunc(x);
        break;
    case XFU_NINT:
        /* round to "nearest integer",
         *   round half-integers to the nearest even integer
         *   rely on default rounding mode of IEEE 754 to do so
         */
        y = nearbyint(x);
        break;
    case XFU_LOG:
        y = log(x);
        break;
    case XFU_LOG10:
        y = log10(x);
        break;
    case XFU_SINH:
        y = sinh(x);
        break;
    case XFU_COSH:
        y = cosh(x);
        break;
    case XFU_TANH:
        y = tanh(x);
        break;
    case XFU_SGN:
        if (x > 0)
            y = 1.;
        else if (x == 0)
            y = 0.;
        else
            y = -1.;
        break;
    case XFU_CEIL:
        y = ceil(x);
        break;
    case XFU_FLOOR:
        y = floor(x);
        break;
    case XFU_ASIN:
        y = asin(x);
        break;
    case XFU_ACOS:
        y = acos(x);
        break;
    case XFU_ATAN:
        y = atan(x);
        break;
    case XFU_ASINH:
        y = asinh(x);
        break;
    case XFU_ACOSH:
        y = acosh(x);
        break;
    case XFU_ATANH:
        y = atanh(x);
        break;
    case XFU_TAN:
        y = tan(x);
        break;
    default:
        y = x;
        break;
    }

    return y;
}


#ifdef __GNUC__
static bool message(dico_t *dico, const char *fmt, ...)
    __attribute__ ((format (__printf__, 2, 3)));
#endif


static bool
message(dico_t *dico, const char *fmt, ...)
{
    va_list ap;

    if (dico->srcline >= 0) {
        if (ft_ngdebug) {
            fprintf
            (stderr,
                "Error in netlist line no. %d, new internal line no. %d:\n"
                "%s\n\n",
                dico->srcline, dico->oldline, dico->cardline);
        }
        else {
            fprintf
            (stderr,
                "Error in netlist line no. %d, new internal line no. %d:\n\n",
                dico->srcline, dico->oldline);
        }
    }
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);

    dico->errcount++;

    return 1; /* error! */
}


/************ the input text symbol table (dictionary) *************/

void
initdico(dico_t *dico)
{
    int asize = 10;           /* default allocation depth of the synbol stack */

    dico->srcline = -1;
    dico->errcount = 0;

    dico->symbols = TMALLOC(NGHASHPTR, asize);
    dico->scope_pool = TMALLOC(NGHASHPTR, asize);
    dico->inst_name = TMALLOC(char*, asize);
    dico->max_stack_depth = asize;
    dico->stack_depth = 0;              /* top of the stack */

    dico->symbols[0] = nghash_init(NGHASH_MIN_SIZE);
    nghash_unique(dico->symbols[0], TRUE); /* no rewrite of global symbols */

    dico->free_entries = NULL;
    dico->subckt_sigs = NULL;
    dico->need_inst_symbols = TRUE;
    dico->inst_symbols = NULL;          /* instance qualified are lazily allocated */

    if (newcompat.hs)
        dico->hs_compatibility = 1;
    else
        dico->hs_compatibility = 0;
    dico->cardline = NULL;
}

void
dico_free_pools(dico_t *dico)
{
    if (!dico)
        return;
    if (dico->scope_pool) {
        for (int k = 1; k < dico->max_stack_depth; k++) {
            if (dico->scope_pool[k]) {
                if (k <= dico->stack_depth && dico->symbols && dico->symbols[k] == dico->scope_pool[k])
                    dico->symbols[k] = NULL;
                nghash_free(dico->scope_pool[k], del_attrib, NULL);
                dico->scope_pool[k] = NULL;
            }
        }
        txfree(dico->scope_pool);
        dico->scope_pool = NULL;
    }
    while (dico->free_entries) {
        entry_t *nx = dico->free_entries->free_next;
        txfree(dico->free_entries);
        dico->free_entries = nx;
    }
    if (dico->subckt_sigs) {
        for (int i = 0; i <= dico->linecount; i++) {
            nupa_subckt_sig_t *sig = dico->subckt_sigs[i];
            if (sig) {
                for (int p = 0; p < sig->n_params; p++)
                    txfree(sig->param_names[p]);
                txfree(sig->param_names);
                txfree(sig->subname);
                txfree(sig);
            }
        }
        txfree(dico->subckt_sigs);
        dico->subckt_sigs = NULL;
    }
}


void
dico_free_entry(entry_t *entry)
{
    if (entry->symbol && entry->symbol != entry->sym_inline)
        txfree(entry->symbol);
    txfree(entry);
}


/* local semantics for parameters inside a subckt */
/* arguments as wll as .param expressions  */
/* to do:  scope semantics ?
   "params:" and all new symbols should have local scope inside subcircuits.
   redefinition of old symbols gives a warning message.
*/

static void
dicostack_push(dico_t *dico, char *inst_name)
/* push operation for nested subcircuit locals */
{
    dico->stack_depth++;

    if (dico->stack_depth >= dico->max_stack_depth) {
        int old_max = dico->max_stack_depth;
        int asize = (dico->max_stack_depth *= 2);
        dico->symbols = TREALLOC(NGHASHPTR, dico->symbols, asize);
        dico->inst_name = TREALLOC(char*, dico->inst_name, asize);
        if (dico->scope_pool) {
            dico->scope_pool = TREALLOC(NGHASHPTR, dico->scope_pool, asize);
            memset(dico->scope_pool + old_max, 0, (size_t)(asize - old_max) * sizeof(NGHASHPTR));
        }
    }

    /* reuse pooled local hash table when inst_symbols are not needed */
    dico->symbols[dico->stack_depth] =
        (!dico->need_inst_symbols && dico->scope_pool)
            ? dico->scope_pool[dico->stack_depth]
            : NULL;
    dico->inst_name[dico->stack_depth] = inst_name;
}

static dico_t *s_recycle_dico = NULL;

static void
recycle_entry_cb(void *entry_p)
{
    entry_t *entry = (entry_t *)entry_p;
    if (!entry)
        return;
    if (entry->symbol && entry->symbol != entry->sym_inline)
        txfree(entry->symbol);
    entry->symbol = NULL;
    if (entry->sbbase) {
        tfree(entry->sbbase);
        entry->sbbase = NULL;
    }
    entry->free_next = s_recycle_dico->free_entries;
    s_recycle_dico->free_entries = entry;
}


static void
dicostack_pop(dico_t *dico)
/* pop operation for nested subcircuit locals */
{
    char *inst_name;            /* name of subcircuit instance */
    entry_t *entry;             /* current entry */
    NGHASHPTR htable_p;         /* current hash table */
    NGHASHITER iter;            /* hash iterator - thread safe */

    if (dico->stack_depth <= 0) {
        message(dico, " Subckt Stack underflow.\n");
        return;
    }

    inst_name = dico->inst_name[dico->stack_depth];
    htable_p = dico->symbols[dico->stack_depth];

    if (!dico->need_inst_symbols) {
        if (htable_p) {
            s_recycle_dico = dico;
            nghash_empty(htable_p, recycle_entry_cb, NULL);
            if (dico->scope_pool)
                dico->scope_pool[dico->stack_depth] = htable_p;
            else
                nghash_free(htable_p, NULL, NULL);
        }
        if (inst_name)
            tfree(inst_name);
        dico->inst_name[dico->stack_depth] = NULL;
        dico->symbols[dico->stack_depth] = NULL;
        dico->stack_depth--;
        return;
    }

    /* -----------------------------------------------------------------
     * Keep instance parameters around by transferring current local
     * scope variables to an instance qualified hash table.
     * ----------------------------------------------------------------- */
    if (htable_p) {
#if NGSPICE_OPT_GENERAL
        size_t inst_len = strlen(inst_name);
        char stack_buf[256];
        if (!(dico->inst_symbols))
            dico->inst_symbols = nghash_init(256);

        NGHASH_FIRST(&iter);
        for (entry = (entry_t *) nghash_enumerateRE(htable_p, &iter);
                 entry;
                 entry = (entry_t *) nghash_enumerateRE(htable_p, &iter)) {
            size_t sym_len = strlen(entry->symbol);
            size_t qlen = inst_len + 1 + sym_len;
            char *qname = (qlen + 1 <= sizeof(stack_buf))
                              ? stack_buf
                              : TMALLOC(char, qlen + 1);
            entry_t *existing;

            memcpy(qname, inst_name, inst_len);
            qname[inst_len] = '.';
            memcpy(qname + inst_len + 1, entry->symbol, sym_len + 1);

            existing = (entry_t *) nghash_insert(dico->inst_symbols, qname, entry);
            if (!existing) {
                char *new_sym;
                if (qname != stack_buf) {
                    new_sym = qname;
                    qname = stack_buf; /* ownership transferred */
                } else {
#if !defined(HAVE_LIBGC) && !defined(TCL_MODULE) && !defined(SHARED_MODULE)
                    new_sym = (char *)malloc(qlen + 1);
                    if (!new_sym)
                        new_sym = TMALLOC(char, qlen + 1);
#else
                    new_sym = TMALLOC(char, qlen + 1);
#endif
                    memcpy(new_sym, qname, qlen + 1);
                }
                if (entry->symbol && entry->symbol != entry->sym_inline)
                    txfree(entry->symbol);
                entry->symbol = new_sym;
                entry->level = dico->stack_depth;
            } else {
                if (!(existing->level < dico->stack_depth &&
                      existing->tp != NUPA_UNKNOWN)) {
                    existing->vl = entry->vl;
                    existing->tp = entry->tp;
                    existing->ivl = entry->ivl;
                    existing->sbbase = entry->sbbase;
                }
                dico_free_entry(entry);
            }
            if (qname != stack_buf)
                txfree(qname);
        }
        nghash_free(htable_p, NULL, NULL);
#else
        /* build a qualified name */
        DS_CREATE(param_name, 100);

        NGHASH_FIRST(&iter);
        for (entry = (entry_t *) nghash_enumerateRE(htable_p, &iter);
                 entry;
                 entry = (entry_t *) nghash_enumerateRE(htable_p, &iter)) {
            ds_clear(&param_name);
            if (ds_cat_printf(&param_name, "%s.%s",
                    inst_name, entry->symbol) != DS_E_OK) {
                fprintf(stderr, "Error: DS could not add string %s\n", inst_name);
                controlled_exit(-1);
            }
            nupa_copy_inst_entry(ds_get_buf(&param_name), entry);
            dico_free_entry(entry);
        }
        nghash_free(htable_p, NULL, NULL);
        ds_free(&param_name);
#endif
    }
    tfree(inst_name);

    dico->inst_name[dico->stack_depth] = NULL;
    dico->symbols[dico->stack_depth] = NULL;
    dico->stack_depth--;
}


int
donedico(dico_t *dico)
{
    int sze = nghash_get_size(dico->symbols[0]);
    return sze;
}


/* -----------------------------------------------------------------
 * Now entryb works on the given hash table hierarchy.   First
 * look thru the stack of local symbols and then look at the global
 * symbols in that order.
 * ----------------------------------------------------------------- */
entry_t *
entrynb(dico_t *dico, char *s)
{
    int depth;                  /* stack depth */
    entry_t *entry;             /* search hash table */
    NGHASHPTR htable_p;         /* hash table */

    /* look at the current scope and then backup the stack */
    for (depth = dico->stack_depth; depth >= 0; depth--) {
        htable_p = dico->symbols[depth];
        if (htable_p) {
            entry = (entry_t *) nghash_find(htable_p, s);
            if (entry)
                return (entry);
        }
    }

    return NULL;
}


static double
fetchnumentry(dico_t *dico, char *s, bool *perr)
{
    entry_t *entry = entrynb(dico, s);

    if (entry && (entry->tp == NUPA_REAL))
        return entry->vl;

    *perr = message(dico, "Undefined parameter [%s]\n", s);
    return 0.0;
}


/*******  writing dictionary entries *********/

entry_t *
attrib(dico_t *dico, NGHASHPTR htable_p, char *t, char op)
{
    /* seek or attribute dico entry number for string t.
       Option  op='N' : force a new entry, if tos>level and old is  valid.
    */
    entry_t *entry;             /* symbol table entry */

    entry = (entry_t *) nghash_find(htable_p, t);
    if (entry && (op == 'N') &&
        (entry->level < dico->stack_depth) && (entry->tp != NUPA_UNKNOWN))
    {
        entry = NULL;
    }

    if (!entry) {
        size_t tlen = strlen(t);
        if (dico->free_entries) {
            entry = dico->free_entries;
            dico->free_entries = entry->free_next;
            entry->free_next = NULL;
        } else {
            entry = TMALLOC(entry_t, 1);
        }
        if (tlen < sizeof(entry->sym_inline)) {
            memcpy(entry->sym_inline, t, tlen + 1);
            entry->symbol = entry->sym_inline;
        } else {
            entry->symbol = copy(t);
        }
        entry->vl = 0.0;
        entry->ivl = 0;
        entry->sbbase = NULL;
        entry->tp = NUPA_UNKNOWN;      /* signal Unknown */
        entry->level = dico->stack_depth;
        nghash_insert(htable_p, t, entry);
    }

    return entry;
}


/* user defined delete function:
 *   free the dictionary entries malloc'ed above
 * will be called by nghash_free() in nupa_del_dicoS()
 */

void
del_attrib(void *entry_p)
{
    entry_t *entry = (entry_t*) entry_p;
    if(entry) {
        if (entry->symbol && entry->symbol != entry->sym_inline)
            tfree(entry->symbol);
        if (entry->sbbase)
            tfree(entry->sbbase);
        tfree(entry);
    }
}


static bool
nupa_define(dico_t *dico,
       char *t,                 /* identifier to define */
       char op,                 /* option */
       nupa_type tpe,           /* type marker */
       double z,                /* float value if any */
       int w,                   /* integer value if any */
       char *base)              /* string pointer if any */
{
    /*define t as real or integer,
      opcode= 'N' impose a new item under local conditions.
      check for pointers, too, in full macrolanguage version:
      Call with 'N','P',0.0, ksymbol ... for VAR parameter passing.
      Overwrite warning, beware: During 1st pass (macro definition),
      we already make symbol entries which are dummy globals !
      we mark each id with its subckt level, and warn if write at higher one.
    */
    nupa_type c;
    bool warn;
    entry_t *entry;             /* spice table entry */
    NGHASHPTR htable_p;         /* hash table */

    /* can't be lazy anymore */
    if (!(dico->symbols[dico->stack_depth])) {
        NGHASHPTR h = nghash_init((dico->stack_depth > 0) ? 64 : NGHASH_MIN_SIZE);
        dico->symbols[dico->stack_depth] = h;
        if (dico->stack_depth > 0 && !dico->need_inst_symbols && dico->scope_pool)
            dico->scope_pool[dico->stack_depth] = h;
    }

    htable_p = dico->symbols[dico->stack_depth];

    entry = attrib(dico, htable_p, t, op);

    if (!entry)
        return message(dico, " Symbol table overflow\n");

    c = entry->tp;

    if (c != NUPA_SUBCKT) {

        entry->vl = z;
        entry->tp = tpe;
        entry->ivl = w;
        entry->sbbase = base;
        /* if ((c != '?') && (i <= dico->stack[dico->tos])) { */
        if (c == NUPA_UNKNOWN)
            entry->level = dico->stack_depth; /* promote! */

        /* warn about re-write to a global scope! */
        if (entry->level < dico->stack_depth)
            warn = message(dico, "%s:%d overwritten.\n", t, entry->level);

    } else {
        /* error message for redefinition of subcircuits */
        if (0)
            message(dico, "subckt %s is already used,\n cannot be redefined\n", t);
    }

    return 0;
}


bool
defsubckt(dico_t *dico, const struct card *card)
/* called on 1st pass of spice source code,
   to enter subcircuit names
*/
{
    const char *s = card->line;
    int w = card->linenum;

    bool err;

    const char *s_end;

    while (*s && (*s != '.'))
        s++;                    /* skip 1st dotword */

    while (*s && ((unsigned char) (*s) > ' '))
        s++;

    while (*s && ((unsigned char) (*s) <= ' '))
        s++;                    /* skip blank */

    s_end = s;

    while (*s_end && ((unsigned char) (*s_end) > ' '))
        s_end++;

    if (s_end > s) {
        DS_CREATE(ustr, 200); /* temp user string */
        pscopy(&ustr, s, s_end);
        err = nupa_define(dico, ds_get_buf(&ustr), ' ',
                NUPA_SUBCKT, 0.0, w, NULL);
        ds_free(&ustr);
    } else {
        err = message(dico, "Subcircuit or Model without name.\n");
    }

    return err;
}


int
findsubckt(dico_t *dico, const char *s)
/* input: s is a subcircuit invocation line.
   returns 0 if not found, else the stored definition line number value */
{
    const char *name_e = skip_back_ws(s + strlen(s), s);
    const char *name_b = skip_back_non_ws(name_e, s);
    size_t nlen = (size_t)(name_e - name_b);
    char sbuf[256];
    char *key = (nlen < sizeof(sbuf)) ? sbuf : TMALLOC(char, nlen + 1);
    entry_t *entry;             /* symbol table entry */

    memcpy(key, name_b, nlen);
    key[nlen] = '\0';
    entry = entrynb(dico, key);
    if (key != sbuf)
        txfree(key);

    if (entry && (entry->tp == NUPA_SUBCKT)) {
        return entry->ivl;
    } else {
        message(dico, "Cannot find subcircuit.\n");
        return 0;
    }
}


/************ input scanner stuff **************/

static inline unsigned char
fast_fmath_keyword(const char *s, const char *s_end)
{
    size_t len = (size_t)(s_end - s);
    switch (len) {
    case 2:
        return (s[0] == 'l' && s[1] == 'n') ? XFU_LN : 0;
    case 3:
        switch (s[0]) {
        case 'a': return (s[1] == 'b' && s[2] == 's') ? XFU_ABS : 0;
        case 'c': return (s[1] == 'o' && s[2] == 's') ? XFU_COS : 0;
        case 'e': return (s[1] == 'x' && s[2] == 'p') ? XFU_EXP : 0;
        case 'i': return (s[1] == 'n' && s[2] == 't') ? XFU_INT : 0;
        case 'l': return (s[1] == 'o' && s[2] == 'g') ? XFU_LOG : 0;
        case 'm':
            if (s[1] == 'a' && s[2] == 'x') return XFU_MAX;
            if (s[1] == 'i' && s[2] == 'n') return XFU_MIN;
            return 0;
        case 'p':
            if (s[1] == 'o' && s[2] == 'w') return XFU_POW;
            if (s[1] == 'w' && s[2] == 'r') return XFU_PWR;
            return 0;
        case 's':
            if (s[1] == 'q' && s[2] == 'r') return XFU_SQR;
            if (s[1] == 'i' && s[2] == 'n') return XFU_SIN;
            if (s[1] == 'g' && s[2] == 'n') return XFU_SGN;
            return 0;
        case 't': return (s[1] == 'a' && s[2] == 'n') ? XFU_TAN : 0;
        case 'v':
            if (s[1] == 'e' && s[2] == 'c') return XFU_VEC;
            if (s[1] == 'a' && s[2] == 'r') return XFU_VAR;
            return 0;
        default: return 0;
        }
    case 4:
        switch (s[0]) {
        case 'a':
            if (memcmp(s, "asin", 4) == 0) return XFU_ASIN;
            if (memcmp(s, "acos", 4) == 0) return XFU_ACOS;
            if (memcmp(s, "atan", 4) == 0) return XFU_ATAN;
            return 0;
        case 'c':
            if (memcmp(s, "cosh", 4) == 0) return XFU_COSH;
            if (memcmp(s, "ceil", 4) == 0) return XFU_CEIL;
            return 0;
        case 'n': return (memcmp(s, "nint", 4) == 0) ? XFU_NINT : 0;
        case 's':
            if (memcmp(s, "sqrt", 4) == 0) return XFU_SQRT;
            if (memcmp(s, "sinh", 4) == 0) return XFU_SINH;
            return 0;
        case 't': return (memcmp(s, "tanh", 4) == 0) ? XFU_TANH : 0;
        case 'u': return (memcmp(s, "unif", 4) == 0) ? XFU_UNIF : 0;
        default: return 0;
        }
    case 5:
        switch (s[0]) {
        case 'a':
            if (memcmp(s, "aunif", 5) == 0) return XFU_AUNIF;
            if (memcmp(s, "asinh", 5) == 0) return XFU_ASINH;
            if (memcmp(s, "acosh", 5) == 0) return XFU_ACOSH;
            if (memcmp(s, "atanh", 5) == 0) return XFU_ATANH;
            return 0;
        case 'f': return (memcmp(s, "floor", 5) == 0) ? XFU_FLOOR : 0;
        case 'g': return (memcmp(s, "gauss", 5) == 0) ? XFU_GAUSS : 0;
        case 'l':
            if (memcmp(s, "log10", 5) == 0) return XFU_LOG10;
            if (memcmp(s, "limit", 5) == 0) return XFU_LIMIT;
            return 0;
        default: return 0;
        }
    case 6:
        if (memcmp(s, "agauss", 6) == 0) return XFU_AGAUSS;
        if (memcmp(s, "arctan", 6) == 0) return XFU_ARCTAN;
        return 0;
    case 11:
        return (memcmp(s, "ternary_fcn", 11) == 0) ? XFU_TERNARY_FCN : 0;
    default:
        return 0;
    }
}


static double
parseunit(const char *s)
/* the Spice suffixes */
{
    switch (toupper_c(s[0]))
    {
    case 'T':  return 1e12;
    case 'G':  return 1e9;
    case 'K':  return 1e3;
    case 'M':  return ciprefix("MEG", s) ? 1e6 : 1e-3;
    case 'U':  return 1e-6;
    case 'N':  return 1e-9;
    case 'P':  return 1e-12;
    case 'F':  return 1e-15;
    case 'A':  return 1e-18;
    default :  return 1;
    }
}


static const char *
fetchid(const char *s, const char *s_end)
{
    for (; s < s_end; s++)
        if (!(alfanum(*s) || *s == '.'))
            return s;

    return s;
}


static double
fetchnumber(dico_t *dico, const char **pi, bool *perror)
/* parse a Spice number in string s */
{
    double u;
    int n = 0;
    char *endp = NULL;
    const char *s = *pi;

    u = strtod(s, &endp);
    if (endp == s) {
        *perror = message(dico, "Number format error: \"%s\"\n", s);
        return 0.0;             /* FIXME return NaN */
    }
    n = (int)(endp - s);

    u *= parseunit(s + n);

    /* swallow unit
     *   FIXME `100MegBaz42' should emit an error message
     *   FIXME should we allow whitespace ?   `100 MEG' ?
     */

    while (s[n] && alfa(s[n]))
        n++;

    *pi += n;

    return u;
}


static char
fetchoperator(dico_t *dico,
              const char *s_end,
              const char **pi,
              unsigned char *pstate, unsigned char *plevel,
              bool *perror)
/* grab an operator from string s and advance scan index pi.
   each operator has: one-char alias, precedence level, new interpreter state.
*/
{
    const char *iptr = *pi;
    unsigned char state = *pstate;
    unsigned char level = *plevel;
    bool error = *perror;
    char c, d;

    c = *iptr++;

    d = *iptr;
    if (iptr >= s_end)
        d = '\0';

    if ((c == '!') && (d == '=')) {
        c = '#';
        iptr++;
    } else if ((c == '<') && (d == '>')) {
        c = '#';
        iptr++;
    } else if ((c == '<') && (d == '=')) {
        c = 'L';
        iptr++;
    } else if ((c == '>') && (d == '=')) {
        c = 'G';
        iptr++;
    } else if ((c == '*') && (d == '*')) {
        c = '^';
        iptr++;
    } else if ((c == '=') && (d == '=')) {
        iptr++;
    } else if ((c == '&') && (d == '&')) {
        c = 'A';
        iptr++;
    } else if ((c == '|') && (d == '|')) {
        c = 'O';
        iptr++;
    }

    if ((c == '+') || (c == '-')) {
        state = S_binop;        /* pending operator */
        level = 4;
    } else if ((c == '*') || (c == '/') || (c == '%') || (c == '\\')) {
        state = S_binop;
        level = 3;
    } else if (c == '^') {
        state = S_binop;
        level = 2;
    } else if (strchr("=<>#GL", c)) {
        state = S_binop;
        level = 5;
    } else if (c == 'A') {
        state = S_binop;
        level = 6;
    } else if (c == 'O') {
        state = S_binop;
        level = 7;
    } else if (c == '!') {
        state = S_unop;
    } else if (c == '?') {
        state = S_binop;
        level = 9;
    } else if (c == ':') {
        state = S_binop;
        level = 8;
    } else {
        state = S_init;
        if ((unsigned char) c > ' ')
            error = message(dico, "Syntax error: letter [%c]\n", c);
    }

    *pi = iptr;
    *pstate = state;
    *plevel = level;
    *perror = error;

    return c;
}


static double
operate(char op, double x, double y)
{
    /* execute operator op on a pair of reals */
    /* bug:   x:=x op y or simply x:=y for empty op?  No error signalling! */
    double u = 1.0;
    double z = 0.0;
    double t;

    switch (op)
    {
    case ' ':
        x = y;                  /* problem here: do type conversions ?! */
        break;
    case '+':
        x = x + y;
        break;
    case '-':
        x = x - y;
        break;
    case '*':
        x = x * y;
        break;
    case '/':
        x = x / y;
        break;
    case '^':                   /* power */
        if (newcompat.spe) {
            if (x < 0)
                x = pow(x, round(y));
            else
                x = pow(x, y);
        }
        else if (newcompat.hs) {
            if (x < 0)
                x = pow(x, round(y));
            else if (x == 0)
                x = 0;
            else
                x = pow(x, y);
        }
        else if (newcompat.lt) {
            if (x >= 0)
                x = pow(x, y);
            else {
                /* If arg2 is quasi an integer, round it to have pow not fail
                   when arg1 is negative. Takes into account the double
                   representation which sometimes differs in the last digit(s). */
                if (AlmostEqualUlps(nearbyint(y), y, 10))
                    x = pow(x, round(y));
                else
                    /* As per LTSPICE specification for ** */
                    x = 0;
            }
        }
        else {
            x = pow(fabs(x), y);
        }
        break;
    case 'A':                   /* && */
        x = ((x != 0.0) && (y != 0.0)) ? 1.0 : 0.0;
        break;
    case 'O':                   /* || */
        x = ((x != 0.0) || (y != 0.0)) ? 1.0 : 0.0;
        break;
    case '=':
        if (x == y)
            x = u;
        else
            x = z;
        break;
    case '#':                   /* <> */
        if (x != y)
            x = u;
        else
            x = z;
        break;
    case '>':
        if (x > y)
            x = u;
        else
            x = z;
        break;
    case '<':
        if (x < y)
            x = u;
        else
            x = z;
        break;
    case 'G':                   /* >= */
        if (x >= y)
            x = u;
        else
            x = z;
        break;
    case 'L':                   /* <= */
        if (x <= y)
            x = u;
        else
            x = z;
        break;
    case '!':                   /* ! */
        if (y == z)
            x = u;
        else
            x = z;
        break;
    case '%':                   /* % */
        t = trunc(x / y);
        x = x - y * t;
        break;
    case '\\':                  /* / */
        x = trunc(fabs(x / y));
        break;
    }

    return x;
}


#define nprece 9 /* maximal nb of precedence levels */

static double
formula(dico_t *dico, const char *s, const char *s_end, bool *perror)
{
    /* Expression parser.
       s is a formula with parentheses and math ops +-* / ...
       State machine and an array of accumulators handle operator precedence.
       Parentheses handled by recursion.
       Empty expression is forbidden: must find at least 1 atom.
       Syntax error if no toggle between binoperator && (unop/state1) !
       States : 1=atom, 2=binOp, 3=unOp, 4= stop-codon.
       Allowed transitions:  1->2->(3,1) and 3->(3,1).
    */
    bool error = *perror;
    bool negate = 0;
    unsigned char state, oldstate, topop, ustack, level, fu;
    double u = 0.0;
    double accu[nprece + 1];
    char oper[nprece + 1];
    char uop[nprece + 1];
    int i, natom;
    bool ok;
    const char *s_orig = s;

    for (i = 0; i <= nprece; i++) {
        accu[i] = 0.0;
        oper[i] = ' ';
    }

    /* trim trailing whitespace */
    while ((s_end > s) && ((unsigned char) (s_end[-1]) <= ' '))
        s_end--;

    state = S_init;
    natom = 0;
    ustack = 0;
    topop = 0;
    oldstate = S_init;
    fu = 0;
    error = 0;
    level = 0;

    while ((s < s_end) && !error) {
        char c = *s;
        if (c == '(') {
            /* sub-formula or math function */
            double v = 1.0, w = 0.0;
            /* new: must support multi-arg functions */
            const char *kptr = ++s;
            const char *arg2 = NULL;
            const char *arg3 = NULL;

            level = 1;
            for (; kptr < s_end; kptr++)
            {
                char d = *kptr;

                if (d == '(')
                    level++;
                else if (d == ')')
                    level--;

                if ((d == ',') && (level == 1)) {
                    if (arg2 == NULL)
                        arg2 = kptr;
                    else
                        arg3 = kptr; /* kludge for more than 2 args (ternary expression) */
                }                 /* comma list? */

                if ((d == ')') && (level <= 0)) {
                    break;
                }
            }

            // fixme, here level = 0 !!!!! (almost)

            if (kptr >= s_end) {
                error = message(dico, "Closing \")\" not found.\n");
                natom++;        /* shut up other error message */
            } else if (fu >= XFU_VEC) {
                struct dvec *d;
                char        *vec_name;
                DS_CREATE(tstr, 200);

                /* Special case: function with string arg.
                 * Try to evaluate any string expression, else use directly.
                 */

                if (string_expr(dico, &tstr, s, kptr) != kptr)
                    pscopy(&tstr, s, kptr);  // No, or not fully consumed.
                vec_name = ds_get_buf(&tstr);

                if (fu == XFU_VEC) {
                    struct plot *cplot, *prev;

                    d = vec_get(vec_name);

                    /* A simple name will be looked-up is the current plot.
                     * Try "const" if not found.
                     */

                    if (!d && !strchr(vec_name, '.')) {
                        cplot = get_plot("const");
                        if (plot_cur != cplot) {
                            prev = plot_cur;
                            plot_cur = cplot;
                            d = vec_get(vec_name);
                            plot_cur = prev;
                        }
                    }

                    if (d && d->v_length > 0 && isreal(d))
                        u = d->v_realdata[0];
                    else
                        u = 0;
                } else if (fu == XFU_VAR) {
                    if (!cp_getvar(vec_name, CP_REAL, &u, sizeof u))
                        u = 0;
                }
                ds_free(&tstr);
                state = S_atom;
                s = kptr + 1;
                fu = 0;
            } else {
                if (arg2 >= s) {
                    v = formula(dico, s, arg2, &error);
                    s = arg2 + 1;
                }
                if (arg3 >= s) {
                    w = formula(dico, s, arg3, &error);
                    s = arg3 + 1;
                }
                u = formula(dico, s, kptr, &error);
                state = S_atom;
                if (fu > 0) {
                    if (fu == XFU_TERNARY_FCN)
                        u = ternary_fcn(v, w, u);
                    else if (fu == XFU_AGAUSS)
                        u = agauss(v, w, u);
                    else if (fu == XFU_GAUSS)
                        u = gauss(v, w, u);
                    else if (fu == XFU_UNIF)
                        u = unif(v, u);
                    else if (fu == XFU_AUNIF)
                        u = aunif(v, u);
                    else if (fu == XFU_LIMIT)
                        u = limit(v, u);
                    else
                        u = mathfunction(fu, v, u);
                }
            }
            s = kptr + 1;
            fu = 0;
        } else if (alfa(c)) {
            const char *s_next = fetchid(s, s_end);
            fu = fast_fmath_keyword(s, s_next); /* numeric function? */
            if (fu > 0) {
                state = S_init;  /* S_init means: ignore for the moment */
            } else {
                size_t idlen = (size_t)(s_next - s);
                char idbuf[256];
                char *idp = (idlen < sizeof(idbuf)) ? idbuf : TMALLOC(char, idlen + 1);
                memcpy(idp, s, idlen);
                idp[idlen] = '\0';
                u = fetchnumentry(dico, idp, &error);
                if (idp != idbuf)
                    txfree(idp);
                state = S_atom;
            }
            s = s_next;
        } else if (((c == '.') || ((c >= '0') && (c <= '9')))) {
            u = fetchnumber(dico, &s, &error);
            if (negate) {
                u = -1 * u;
                negate = 0;
            }
            state = S_atom;
        } else {
            c = fetchoperator(dico, s_end, &s, &state, &level, &error);
        }

        /* may change c to some other operator char! */
        /* control chars <' '  ignored */

        ok = (oldstate == S_init) || (state == S_init) ||
            ((oldstate == S_atom) && (state == S_binop)) ||
            ((oldstate != S_atom) && (state != S_binop));

        if (oldstate == S_binop && state == S_binop && c == '-') {
            ok = 1;
            negate = 1;
            continue;
        }

        if (!ok)
            error = message(dico, " Misplaced operator\n");

        if (state == S_unop) {
            /* push unary operator */
            uop[++ustack] = c;
        } else if (state == S_atom) {
            /* atom pending */
            natom++;
            if (s >= s_end) {
                state = S_stop;
                level = topop;
            } /* close all ops below */

            while (ustack > 0)
                u = operate(uop[ustack--], u, u);

            accu[0] = u;        /* done: all pending unary operators */
        }

        if ((state == S_binop) || (state == S_stop)) {
            /* do pending binaries of priority Upto "level" */
            for (i = 1; i <= level; i++) {
                if (i < level && oper[i] == ':' && (oper[i+1] == '?' || oper[i+1] == 'x')) {
                    if (oper[i+1] == 'x') {
                        /* this is a `first-of-triple' op */
                        accu[i+1] = accu[i+1];
                        c = 'x';  /* transform next '?' to 'first-of-triple' */
                    } else if (accu[i+1] != 0.0) {
                        /* this is a `true' ternary */
                        accu[i+1] = accu[i];
                        c = 'x';  /* transform next '?' to `first-of-triple' */
                    } else {
                        /* this is a `false' ternary */
                        accu[i+1] = accu[i-1];
                    }
                    accu[i-1] = 0.0;
                    oper[i] = ' ';  /* reset intermediates */
                    i++;
                    accu[i-1] = 0.0;
                    oper[i] = ' ';  /* reset intermediates */
                } else {
                    /* not yet speed optimized! */
                    accu[i] = operate(oper[i], accu[i], accu[i-1]);
                    accu[i-1] = 0.0;
                    oper[i] = ' ';  /* reset intermediates */
                }
            }
            oper[level] = c;

            if (topop < level)
                topop = level;
        }

        if (state != S_init)
            oldstate = state;
    }

    if ((natom == 0) || (oldstate != S_stop))
        error = message(dico, " Expression err: %s\n", s_orig);

    if (negate == 1)
        error = message(dico,
                        " Problem with formula eval -- wrongly determined negation!\n");

    *perror = error;

    if (error)
        return 1.0;
    else
        return accu[topop];
}


/* Check for a string expression, return end pointer or NULL.
 * A string expression is a sequence of quoted strings and string
 * variables, optionally enclosed by '{}' with no interventing space.
 * If successful return pointer to next char, otherwise NULL.
 * Evaluated string is returned in *qstr_p (may be NULL).
 */

static char *string_expr(dico_t *dico, DSTRINGPTR qstr_p,
                         const char *t, const char *t_end)
{
    const char *tie;
    bool        ok = FALSE;

    while (isblank(*t) && t < t_end)
        ++t;
    if (qstr_p)
        ds_clear(qstr_p);
    for (; t < t_end; ) {
        if (*t == '"') {
            /* String constant. */

            tie = ++t;
            while (*t != '"' && t < t_end)
                ++t;
            if (qstr_p)
                pscat(qstr_p, tie, t);
            if (*t == '"')
                ++t;
            ok = TRUE;
            continue;
        }
        if (*t == '{') {
            /* Isolate and check wrapped identifier. */

            tie = ++t;
            while (t < t_end) {
                if (*t == '}')
                    break;
                ++t;
            }
        } else {
            /* Last option: naked string-valued param. */
            if (!alfa(*t))
                return NULL;

            tie = t;
            t = fetchid(t, t_end);
            if (t == tie )
                return NULL;
        }
        /* Now pointers tie, t should bracket an identifier. */

        {
            size_t idlen = (size_t)(t - tie);
            char   lcl_buf[256];
            char  *lcl_p = (idlen < sizeof(lcl_buf)) ? lcl_buf : TMALLOC(char, idlen + 1);
            entry_t *entry;

            /* Formula is a single identifier. */
            memcpy(lcl_p, tie, idlen);
            lcl_p[idlen] = '\0';
            entry = entrynb(dico, lcl_p);
            if (lcl_p != lcl_buf)
                txfree(lcl_p);
            if (entry && (entry->tp == NUPA_STRING)) {
                if (qstr_p)
                    pscat(qstr_p, entry->sbbase, NULL);
                ok = TRUE;
            } else {
                return NULL;
            }
        }
        if (*t == '}')
            ++t;
    }
    return ok ? (char *)t : NULL;
}

/* stupid, produce a string representation of a given double
 *   to be spliced back into the circuit deck
 * we want *exactly* 25 (ACT_CHARACTS) chars, we have
 *   sign, leading digit, '.', 'e', sign, upto 3 digits exponent
 * ==> 8 chars, thus we have 17 left for precision
 * don't print a leading '+', something choked
 */

static void
double_to_string(DSTRINGPTR qstr_p, double value)
{
    char buf[ACT_CHARACTS + 1];
    if (snprintf(buf, sizeof(buf), "% 23.15e  ", value) != ACT_CHARACTS) {
        fprintf(stderr, "ERROR: xpressn.c, %s(%d)\n", __FUNCTION__, __LINE__);
        controlled_exit(1);
    }
    scopys(qstr_p, buf);
}


/* transform exression in string `t' to result q */
static bool
evaluate_expr(dico_t *dico, DSTRINGPTR qstr_p, const char *t, const char * const t_end)
{
    bool err = 0;
    double u;
    const char *tb = t, *te = t_end;

    while (tb < te && (unsigned char)*tb <= ' ')
        tb++;
    while (te > tb && (unsigned char)te[-1] <= ' ')
        te--;

    /* Fast path for single parameter identifier {w}, {l}, {nf}, etc. */
    if (tb < te && alfa(*tb) && fetchid(tb, te) == te && fast_fmath_keyword(tb, te) == 0) {
        size_t idlen = (size_t)(te - tb);
        char idbuf[256];
        char *idp = (idlen < sizeof(idbuf)) ? idbuf : TMALLOC(char, idlen + 1);
        memcpy(idp, tb, idlen);
        idp[idlen] = '\0';
        entry_t *entry = entrynb(dico, idp);
        if (idp != idbuf)
            txfree(idp);
        if (entry) {
            if (entry->tp == NUPA_REAL) {
                double_to_string(qstr_p, entry->vl);
                return 0;
            } else if (entry->tp == NUPA_STRING) {
                scopys(qstr_p, entry->sbbase);
                return 0;
            }
        }
    }

    ds_clear(qstr_p);
    if (string_expr(dico, qstr_p, t, t_end))
        return 0;
    u = formula(dico, t, t_end, &err);
    if (err)
        return err;

    double_to_string(qstr_p, u);

    return 0;
}


/********* interface functions for spice3f5 extension ***********/

static inline bool
parse_marker_hex8(const char *p, long *out_id)
{
    unsigned long v = 0;
    const char *h = p + (ACT_CHARACTS - 8);
    for (int i = 0; i < 8; i++) {
        unsigned char c = (unsigned char)h[i];
        unsigned int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else if (c == ' ' && i == 0) continue;
        else return FALSE;
        v = (v << 4) | d;
    }
    *out_id = (long)v;
    return TRUE;
}

static bool
insertnumber(dico_t *dico, char **lp, DSTRINGPTR ustr_p, size_t *search_off)
/* insert *ustr_p in string *lp in place of the next placeholder number */
{
    const char *u = ds_get_buf(ustr_p);
    char       *s = *lp; // Point to line contents
    long        id = 0;
    int         n;
    size_t      off = search_off ? *search_off : 0;

    char *p = strstr(s + off, MARKER);

    if (p &&
        parse_marker_hex8(p, &id) &&
        (id > 0) && (id < dynsubst + 1)) {
        /* Found a target for substitution. */
        size_t p_off = (size_t)(p - s);
        n = (int)ds_get_length(ustr_p);
        if (n <= ACT_CHARACTS) {
            /* Replace in place without snprintf. */
            if (n > 0)
                memcpy(p, u, (size_t)n);
            if (n < ACT_CHARACTS)
                memset(p + n, ' ', (size_t)(ACT_CHARACTS - n));
            if (search_off)
                *search_off = p_off + ACT_CHARACTS;
        } else {
            char *newline;

            /* Requires reallocation. */

            newline = malloc(p_off + (size_t)n + strlen(p + ACT_CHARACTS) + 1);
            if (!newline) {
                message(dico, "nupa_substitute failed: no memory\n");
                return TRUE;
            }
            memcpy(newline, s, p_off);
            memcpy(newline + p_off, u, (size_t)n);
            strcpy(newline + p_off + n, p + ACT_CHARACTS);
            free(*lp);
            *lp = newline;
            if (search_off)
                *search_off = p_off + (size_t)n;
        }
        return FALSE;
    }

    message
        (dico,
         "insertnumber: fails.\n"
         "  s = \"%s\" u=\"%s\" id=%ld\n",
         s, u, id);
    return TRUE;
}


bool
nupa_substitute(dico_t *dico, const char *s, char **lp)
/* s: pointer to original source line.
   lp: pointer to result line pointer, line already heavily modified wrt s:
   anywhere we find a 25-char numstring in *lp, substitute it.
*/
{
    const char * const s_end = s + strlen(s);
    bool err = 0;
    size_t search_off = 0;

    DS_CREATE(qstr, 200); /* temp result dynamic string */

    while (s < s_end) {
        const char *brace = (const char *)memchr(s, '{', (size_t)(s_end - s));
        if (!brace)
            break;
        s = brace + 1;
        {
            /* try ps expression syntax */
            const char *kptr = s;
            int nnest = 1;

            for (; *kptr; kptr++) {

                char d = *kptr;

                if (d == '{')
                    nnest++;
                else if (d == '}')
                    nnest--;

                if (nnest == 0)
                    break;
            }

            if (*kptr == '\0') {
                err = message(dico, "Closing \"}\" not found in line fragment\n    {%s.\n", s);
                goto Lend;
            }

            /* exeption made for .meas */
            if (s + 4 == kptr && strncasecmp(s, "LAST", 4) == 0) {
                ds_clear(&qstr);
                sadd(&qstr, "last");
            } else {
                err = evaluate_expr(dico, &qstr, s, kptr);
                if (err) {
                    err = message(dico, "Cannot compute substitute\n");
                    goto Lend;
                }
            }

            s = kptr + 1;
            err = insertnumber(dico, lp, &qstr, &search_off);
            if (err)
                break;
        }
    }

 Lend:
    ds_free(&qstr);
    return err;
}


static char *
getexpress(dico_t *dico, nupa_type *type, DSTRINGPTR tstr_p, const char *s)
/* returns expression-like string until next separator
   Input  i=position before expr, output  i=just after expr, on separator.
   returns tpe=='R' if (numeric, 'S' if (string only
*/
{
    const char *s_end = s + strlen(s);
    const char *p;
    nupa_type tpe;

    while ((s < s_end - 1) && ((unsigned char)(* s) <= ' '))
        s++;                    /*white space ? */

    /* Check for injected semicolon separator in assignment list. */
    p = strchr(s, ';');
    if (p)
        s_end = p;

    p = string_expr(dico, NULL, s, s_end);
    if (p) {
        tpe = NUPA_STRING;
    } else {

        if (*s == '{')
            s++;
        p = s;

        for (; p < s_end; p++) {

            if (strchr(",;)}", *p)) /* legal separators */
                break;

            if (*p == '(') {
                /* sub-formula */
                int level = 1;
                p++;
                for (; p < s_end; p++) {

                    char d = *p;

                    if (d == '(')
                        level++;
                    else if (d == ')')
                        level--;

                    if (level <= 0)
                        break;
                }
            }
        }
        tpe = NUPA_REAL;
    }

    pscopy(tstr_p, s, p);

    if (*p == '}')
        p++;

    if (type)
        *type = tpe;

    return (char *) p;
}


bool
nupa_assignment(dico_t *dico, const char *s, char mode)
/* is called for all 'Param' lines of the input file.
   is also called for the params: section of a subckt .
   mode='N' define new local variable, else global...
   bug: we cannot rely on the transformed line, must re-parse everything!
*/
{
    if (!s || !*s)
        return 1;
    /* s has the format: ident = expression; ident= expression ...  */
    const char * const s_end = s + strlen(s);
    const char *p = s;
    bool error = 0;
    nupa_type dtype;
    int wval = 0;
    double rval = 0.0;

    while ((p < s_end) && ((unsigned char) (*p) <= ' '))
        p++;

    if (*p == '.')            /* skip any dot keyword */
        while ((p < s_end) && (unsigned char) (*p) > ' ')
            p++;

    while (p < s_end) {
        char *sval = NULL;
        const char *wb, *we;

        while ((p < s_end - 1) && !alfa(*p))
            p++;
        wb = p;
        while ((p < s_end) && (alfa(*p) || isdigit_c(*p)))
            p++;
        we = p;

        if (we == wb) {
            error = message(dico, " Identifier expected\n");
            break;
        }

        size_t idlen = (size_t)(we - wb);
        char idbuf[256];
        char *idp = (idlen < sizeof(idbuf)) ? idbuf : TMALLOC(char, idlen + 1);
        memcpy(idp, wb, idlen);
        idp[idlen] = '\0';

        /* assignment expressions */
        while ((p < s_end) && (*p != '='))
            p++;

        if (p >= s_end) {
            if (idp != idbuf) txfree(idp);
            error = message(dico, " = sign expected.\n");
            break;
        }

        const char *es = p + 1;
        const char *seg_end = s_end;
        while ((es < seg_end - 1) && ((unsigned char)(*es) <= ' '))
            es++;
        const char *semi = (const char *)memchr(es, ';', (size_t)(s_end - es));
        if (semi)
            seg_end = semi;

        const char *ex_b = es, *ex_e = seg_end, *p_after = NULL;
        const char *sp = string_expr(dico, NULL, es, seg_end);
        if (sp) {
            dtype = NUPA_STRING;
            ex_e = sp;
            p_after = sp;
        } else {
            if (ex_b < seg_end && *ex_b == '{')
                ex_b++;
            const char *q = ex_b;
            for (; q < seg_end; q++) {
                char qc = *q;
                if (qc == ',' || qc == ';' || qc == ')' || qc == '}')
                    break;
                if (qc == '(') {
                    int level = 1;
                    q++;
                    for (; q < seg_end; q++) {
                        if (*q == '(') level++;
                        else if (*q == ')' && --level <= 0) break;
                    }
                }
            }
            ex_e = q;
            p_after = (q < s_end && *q == '}') ? (q + 1) : q;
            dtype = NUPA_REAL;
        }
        p = p_after + 1;

        if (dtype == NUPA_REAL) {
            rval = formula(dico, ex_b, ex_e, &error);
            if (error) {
                message(dico,
                        " Formula() error.\n"
                        "      |%s| : |%s|=|%.*s|\n", s, idp, (int)(ex_e - ex_b), ex_b);
                if (idp != idbuf) txfree(idp);
                break;
            }
        } else if (dtype == NUPA_STRING) {
            DS_CREATE(sstr, 200);
            string_expr(dico, &sstr, ex_b, ex_e);
            sval = copy(ds_get_buf(&sstr));
            ds_free(&sstr);
        }

        error = nupa_define(dico, idp, mode /* was ' ' */ ,
                            dtype, rval, wval, sval);
        if (idp != idbuf)
            txfree(idp);
        if (error)
            break;

        if ((p < s_end) && (p[-1] != ';')) {
            error = message(dico, " ; sign expected.\n");
            break;
        }
    }

    return error;
}


/*
 * search for whitespace delimited occurence of `identifier' in str
 *   delimited by whitespace or begin/end of string
 */

static char *
search_isolated_identifier_len(const char *str, const char *identifier, size_t id_len)
{
    const char *str_begin = str;

    while ((str = strstr(str, identifier)) != NULL) {
        if (str <= str_begin || isspace_c(str[-1])) {
            char after = str[id_len];
            if (!after || isspace_c(after))
                return (char *)str;
        }
        str += id_len;
    }

    return NULL;
}

static char *
search_isolated_identifier(char *str, const char *identifier)
{
    return search_isolated_identifier_len(str, identifier, strlen(identifier));
}

static nupa_subckt_sig_t *
get_or_build_subckt_sig(dico_t *dico, int idef, const char *s)
{
    if (!dico || idef <= 0 || idef > dico->linecount || !s)
        return NULL;
    if (!dico->subckt_sigs)
        dico->subckt_sigs = TMALLOC(nupa_subckt_sig_t *, dico->linecount + 1);
    if (dico->subckt_sigs[idef])
        return dico->subckt_sigs[idef];

    const char *j2 = strstr(s, "subckt");
    if (!j2)
        return NULL;
    j2 = skip_ws((char *)(j2 + 6));
    const char *j2_e = skip_non_ws((char *)j2);
    if (j2_e <= j2)
        return NULL;

    nupa_subckt_sig_t *sig = TMALLOC(nupa_subckt_sig_t, 1);
    sig->subname_len = (size_t)(j2_e - j2);
    sig->subname = copy_substring(j2, j2_e);
    sig->n_params = 0;
    sig->param_names = NULL;

    const char *i2 = strstr(j2_e, "params:");
    if (i2) {
        int cap = 16;
        sig->param_names = TMALLOC(char *, cap);
        const char *optr, *jptr;
        for (optr = i2 + 7; (jptr = strchr(optr, '=')) != NULL; optr = jptr + 1) {
            if (jptr[1] == '=') {
                jptr++;
                continue;
            }
            if (jptr > optr && strchr("<>!", jptr[-1]))
                continue;
            const char *kptr = jptr;
            while (--kptr >= optr && isspace_c(*kptr))
                ;
            const char *hptr = kptr;
            while (hptr >= optr && alfanum(*hptr))
                hptr--;
            if (hptr < kptr && alfa(hptr[1])) {
                if (sig->n_params >= cap) {
                    cap *= 2;
                    sig->param_names = TREALLOC(char *, sig->param_names, cap);
                }
                sig->param_names[sig->n_params++] = copy_substring(hptr + 1, kptr + 1);
            } else {
                /* Malformed header: clean up and fall back to slow path */
                for (int p = 0; p < sig->n_params; p++)
                    txfree(sig->param_names[p]);
                txfree(sig->param_names);
                txfree(sig->subname);
                txfree(sig);
                return NULL;
            }
        }
    }

    dico->subckt_sigs[idef] = sig;
    return sig;
}

static bool
nupa_subcktcall_slow(dico_t *dico, const char *s, const char *x,
        char *inst_name)
/* s= a subckt define line, with formal params.
   x= a matching subckt call line, with actual params
*/
{
    int n, narg = 0;
    bool err = 0;

    DS_CREATE(subname, 200);
    DS_CREATE(tstr, 200);
    DS_CREATE(ustr, 200);
    DS_CREATE(vstr, 200);
    DS_CREATE(idlist, 200);

    /***** first, analyze the subckt definition line */
    n = 0; /* number of parameters if any */
    scopys(&tstr, s);

    /* Get the subcircuit name in subname. */

    const char *j2 = strstr(ds_get_buf(&tstr), "subckt");
    if (j2) {
        j2 = skip_ws(j2 + 6);     /* skip subckt and whitespace */
        pscopy(&subname, j2, skip_non_ws(j2));
    } else {
        err = message(dico, " ! a subckt line!\n");
    }

    /* Scan the .subckt line for assignments, copying templates to idlist. */

    const char *i2 = strstr(ds_get_buf(&tstr), "params:");

    if (i2) {
        const char* optr, * jptr;

        /* search identifier to the left of '=' assignments */
        for (optr = i2 + 7;
                (jptr = strchr(optr, '=')) != NULL;
                optr = jptr + 1)
        {
            const char *kptr, *hptr;

            /* skip "==" */
            if (jptr[1] == '=') {
                jptr++;
                continue;
            }

            /* skip "<=" ">=" "!=" */
            if (jptr > optr && strchr("<>!", jptr[-1]))
                continue;

            kptr = jptr;
            while (--kptr >= optr && isspace_c(*kptr))
                ;

            hptr = kptr;
            while (hptr >= optr && alfanum(*hptr))
                hptr--;

            if (hptr < kptr && alfa(hptr[1])) {
                while (hptr++ < kptr)
                    cadd(&idlist, *hptr);

                sadd(&idlist, "=$;");
                n++;
            } else {
                message(dico, "identifier expected.\n");
            }
        }
    }

    /***** next, analyze the circuit call line */
    if (!err) {

        /*
          skip over instance name -- fixes bug where instance 'x1' is
          same name as subckt 'x1'
        */
        scopys(&tstr, skip_non_ws(x));

        char * const t_p = ds_get_buf(&tstr);
        char *jp = NULL;

        /* Search for the last occurence of `subname' in the call line. */
        for (;;) {
            char *next_p = search_isolated_identifier(jp ? jp + 1 : t_p,
                    ds_get_buf(&subname));
            if (!next_p)
                break;
            jp = next_p;
        }

        if (jp) {
            jp += ds_get_length(&subname);

            while (isspace_c(*jp) || (*jp == ','))
                jp++;

            /* jp is pointing to the 1st position of arglist now */

            while (*jp) {
                /* try to fetch valid arguments */
                char *kp = jp;
                ds_clear(&ustr);

                if (alfanum(*kp) || *kp == '.' || *kp == '\"') {
                    /* number, identifier, string */
                    jp = skip_non_ws(kp);
                    pscopy(&ustr, kp, jp);
                } else if (*kp == '{') {
                    jp = getexpress(dico, NULL, &ustr, jp);
                } else {
                    jp++;
                    if ((unsigned char)(*kp) > ' ') {
                        fprintf(stderr, "Error in line: %s\n", x);
                        fprintf(stderr, "    near %s\n", kp);
                        message(dico, "Subckt call, symbol %c not understood\n\n", *kp);

                    }
                }

                /* Substitute the parameter for one of the '$' characters
                 * in idlist.
                 */
                char * const u_p = ds_get_buf(&ustr);
                if (*u_p) {
                    char * const idlist_p = ds_get_buf(&idlist);
                    char *dollar = strchr(idlist_p, '$');
                    if (dollar) {
                        /* replace dollar with expression string u */
                        pscopy(&vstr, idlist_p, dollar);
                        sadd(&vstr, u_p);
                        sadd(&vstr, dollar + 1);
                        scopyd(&idlist, &vstr);
                    }
                    narg++;
                }
            }
        } else {
            message(dico, "Cannot find called subcircuit\n");
        }
    }

    /***** finally, execute the multi-assignment line */
    dicostack_push(dico, inst_name);      /* create local symbol scope */

    if (narg != n) {
        err = message(dico,
                      " Mismatch: %d formal but %d actual params.\n"
                      "%s\n",
                      n, narg, ds_get_buf(&idlist));
        /* ;} else { debugwarn(dico, idlist) */
    }

    /* sort the idlist, so that plain numerical entries like nf=2 move to the front */
    char* sortedlist = sort_idlist(ds_get_buf(&idlist));

    err = nupa_assignment(dico, sortedlist, 'N');

    ds_free(&subname);
    ds_free(&tstr);
    ds_free(&ustr);
    ds_free(&vstr);
    ds_free(&idlist);

    tfree(sortedlist);

    return err;
}

bool
nupa_subcktcall(dico_t *dico, int idef, const char *s, const char *x,
        char *inst_name)
{
    nupa_subckt_sig_t *sig = get_or_build_subckt_sig(dico, idef, s);
    if (!sig || sig->n_params > 64)
        return nupa_subcktcall_slow(dico, s, x, inst_name);

    const char *body = skip_non_ws((char *)x);
    char *jp = NULL;
    for (;;) {
        char *next_p = search_isolated_identifier_len(jp ? jp + 1 : body,
                                                      sig->subname, sig->subname_len);
        if (!next_p)
            break;
        jp = next_p;
    }
    if (!jp)
        return nupa_subcktcall_slow(dico, s, x, inst_name);

    jp += sig->subname_len;
    while (isspace_c(*jp) || (*jp == ','))
        jp++;

    /* Fast path for parameterless subcircuit calls (e.g. digital standard cells) */
    if (sig->n_params == 0 && *jp == '\0') {
        dicostack_push(dico, inst_name);
        return 0;
    }

    const char *arg_b[64];
    const char *arg_e[64];
    int narg = 0;

    while (*jp) {
        const char *kp = jp;
        if (*kp == '"' || *kp == ';')
            return nupa_subcktcall_slow(dico, s, x, inst_name);

        if (alfanum(*kp) || *kp == '.') {
            jp = skip_non_ws((char *)kp);
            if (jp > kp) {
                if (narg >= sig->n_params)
                    return nupa_subcktcall_slow(dico, s, x, inst_name);
                arg_b[narg] = kp;
                arg_e[narg] = jp;
                narg++;
            }
        } else if (*kp == '{') {
            const char *q = kp + 1;
            int p_lvl = 0;
            for (; *q; q++) {
                char qc = *q;
                if (qc == '{' || qc == '"' || qc == ';')
                    return nupa_subcktcall_slow(dico, s, x, inst_name);
                if (qc == '(') p_lvl++;
                else if (qc == ')') {
                    if (p_lvl <= 0) break;
                    p_lvl--;
                } else if ((qc == ',' && p_lvl == 0) || qc == '}') {
                    break;
                }
            }
            if (*q != '}')
                return nupa_subcktcall_slow(dico, s, x, inst_name);
            if (q > kp + 1) {
                if (narg >= sig->n_params)
                    return nupa_subcktcall_slow(dico, s, x, inst_name);
                arg_b[narg] = kp + 1;
                arg_e[narg] = q;
                narg++;
            }
            jp = (char *)(q + 1);
        } else if ((unsigned char)(*kp) <= ' ' || *kp == ',') {
            jp++;
        } else {
            return nupa_subcktcall_slow(dico, s, x, inst_name);
        }
    }

    if (narg != sig->n_params)
        return nupa_subcktcall_slow(dico, s, x, inst_name);

    dicostack_push(dico, inst_name);

    unsigned char is_num[64];
    bool err = 0;

    /* Pass 1: define plain numeric arguments first (matches sort_idlist order,
     * while evaluating via formula/fetchnumber so values match stock numparam bit-for-bit!) */
    for (int k = narg - 1; k >= 0; k--) {
        const char *nb = arg_b[k];
        const char *ne = arg_e[k];
        is_num[k] = 0;
        if (nb < ne) {
            const char *p = nb;
            if (*p == '+' || *p == '-')
                p++;
            if (p < ne && (isdigit_c(*p) || (*p == '.' && (p + 1) < ne && isdigit_c(p[1])))) {
                while (p < ne && isdigit_c(*p))
                    p++;
                if (p < ne && *p == '.') {
                    p++;
                    while (p < ne && isdigit_c(*p))
                        p++;
                }
                if (p < ne && (*p == 'e' || *p == 'E' || *p == 'd' || *p == 'D')) {
                    const char *pe = p + 1;
                    if (pe < ne && (*pe == '+' || *pe == '-'))
                        pe++;
                    if (pe < ne && isdigit_c(*pe)) {
                        p = pe;
                        while (p < ne && isdigit_c(*p))
                            p++;
                    }
                }
                while (p < ne && alfa(*p))
                    p++;
                if (p == ne) {
                    bool ferr = 0;
                    double val = formula(dico, nb, ne, &ferr);
                    if (!ferr) {
                        is_num[k] = 1;
                        err = nupa_define(dico, sig->param_names[k], 'N', NUPA_REAL, val, 0, NULL);
                        if (err)
                            return err;
                    }
                }
            }
        }
    }

    /* Pass 2: evaluate expression/string arguments in left-to-right order */
    for (int k = 0; k < narg; k++) {
        if (is_num[k])
            continue;
        const char *sp = string_expr(dico, NULL, arg_b[k], arg_e[k]);
        if (sp == arg_e[k]) {
            DS_CREATE(sstr, 200);
            string_expr(dico, &sstr, arg_b[k], arg_e[k]);
            char *sval = copy(ds_get_buf(&sstr));
            ds_free(&sstr);
            err = nupa_define(dico, sig->param_names[k], 'N', NUPA_STRING, 0.0, 0, sval);
        } else {
            double rval = formula(dico, arg_b[k], arg_e[k], &err);
            if (err) {
                message(dico, " Formula() error in subckt call %s: %s=%.*s\n",
                        sig->subname, sig->param_names[k],
                        (int)(arg_e[k] - arg_b[k]), arg_b[k]);
                return err;
            }
            err = nupa_define(dico, sig->param_names[k], 'N', NUPA_REAL, rval, 0, NULL);
        }
        if (err)
            return err;
    }

    return err;
}


void
nupa_subcktexit(dico_t *dico)
{
    dicostack_pop(dico);
}


struct nupa_type {                    /* used as a type-checked enum */
    const char *name;
};

const struct nupa_type S_nupa_real = { "NUPA_REAL" };
const struct nupa_type S_nupa_string = { "NUPA_STRING" };
const struct nupa_type S_nupa_subckt = { "NUPA_SUBCKT" };
const struct nupa_type S_nupa_unknown = { "NUPA_UNKNOWN" };

/* get the instance line list, sort numerical entries (eg. nf=1) to the front */
static char* sort_idlist(char* list) {
    wordlist* wl = NULL, *wle = NULL;
    bool start = TRUE;
    char* cut_list = list, *ret;
    while (*cut_list != '\0') {
        int error;
        char* token = gettok_char(&cut_list, ';', TRUE, FALSE);
        char* eqstr = strchr(token, '=');
        eqstr++;
        INPevaluate(&eqstr, &error, 1);
        /* num entry, prepend word */
        if (error == 0 && *eqstr == '\0') {
            wle = wl_cons(token, wle);
            if (start)
                wl = wle;
            start = FALSE;
        }
        /* expression, append word */
        else {
            wl_append_word(&wl, &wl, token);
            if (start)
                wle = wl;
            start = FALSE;
        }
    }
    ret = wl_flatten(wle);
    wl_free(wle);
    return ret;
}
