/*
 * ms_dig_part.c -- Mixed-signal standard-cell digital partitioner (exp_fast).
 *
 * Replaces recognised GF180MCU 7-track 5V standard cells (functions, pin caps
 * and timing taken from the PDK Liberty files, see ms_dig_gf180_lib.h) by
 * XSPICE event-driven digital primitives, so that purely digital nets and
 * their MOSFETs leave the analog MNA matrix.  Nets that touch any analog
 * element, or that the deck saves / prints / references, keep an adc_bridge
 * (with the Liberty input-pin capacitance) or a dac_bridge (with the Liberty
 * output transition time) at the analog/digital boundary.
 *
 * Only active in exp_fast mode (option exp_fast=1 / NGSPICE_EXP_FAST=1);
 * disabled with NGSPICE_NO_MSD.
 */

#include "ngspice/ngspice.h"
#include "ngspice/cpdefs.h"
#include "ngspice/fteext.h"
#include "ngspice/inpdefs.h"
#include "ngspice/wordlist.h"
#include "inpcom.h"
#include "mna_compiler.h"
#include "ms_dig_part.h"
#include "ms_dig_gf180_lib.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Small helpers                                                             */
/* ------------------------------------------------------------------------- */

static int
msd_ci_eq_n(const char *a, size_t an, const char *b)
{
    size_t bn = strlen(b);
    if (an != bn)
        return 0;
    for (size_t i = 0; i < an; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i]))
            return 0;
    return 1;
}

static int
msd_ci_prefix(const char *a, const char *b, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i]))
            return 0;
    return 1;
}

static int
msd_is_sep(char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' ||
           c == '(' || c == ')' || c == '=' || c == '[' || c == ']' ||
           c == '{' || c == '}' || c == '\'' || c == '"';
}

/* whitespace-only tokenizer (A-lines keep '[' and ']' as their own tokens) */
static int
msd_split_ws(const char *s, const char **tp, size_t *tl, int max)
{
    int n = 0;
    while (*s) {
        while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')
            s++;
        if (!*s)
            break;
        const char *b = s;
        while (*s && *s != ' ' && *s != '\t' && *s != '\r' && *s != '\n')
            s++;
        if (n < max) {
            tp[n] = b;
            tl[n] = (size_t)(s - b);
        }
        n++;
    }
    return n;
}

static char *
msd_dup_n(const char *s, size_t n)
{
    char *r = TMALLOC(char, n + 1);
    memcpy(r, s, n);
    r[n] = '\0';
    return r;
}

/* ------------------------------------------------------------------------- */
/* String -> int open-addressing hash map                                    */
/* ------------------------------------------------------------------------- */

typedef struct {
    char  **keys;
    int    *vals;
    size_t  cap;
    size_t  cnt;
} MsdMap;

static unsigned long long
msd_hash(const char *s, size_t n)
{
    unsigned long long h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h ^ (h >> 29);
}

static void
msd_map_init(MsdMap *m, size_t cap)
{
    size_t c = 64;
    while (c < cap * 2)
        c <<= 1;
    m->cap = c;
    m->cnt = 0;
    m->keys = TMALLOC(char *, c);
    m->vals = TMALLOC(int, c);
    for (size_t i = 0; i < c; i++) {
        m->keys[i] = NULL;
        m->vals[i] = -1;
    }
}

static void
msd_map_free(MsdMap *m)
{
    for (size_t i = 0; i < m->cap; i++)
        if (m->keys[i])
            tfree(m->keys[i]);
    tfree(m->keys);
    tfree(m->vals);
    m->cap = m->cnt = 0;
}

static size_t
msd_map_slot(const MsdMap *m, const char *k, size_t n)
{
    size_t mask = m->cap - 1;
    size_t i = (size_t)msd_hash(k, n) & mask;
    for (;;) {
        const char *kk = m->keys[i];
        if (!kk)
            return i;
        if (strncmp(kk, k, n) == 0 && kk[n] == '\0')
            return i;
        i = (i + 1) & mask;
    }
}

static void
msd_map_grow(MsdMap *m)
{
    MsdMap n2;
    msd_map_init(&n2, m->cap);
    for (size_t i = 0; i < m->cap; i++) {
        if (m->keys[i]) {
            size_t s = msd_map_slot(&n2, m->keys[i], strlen(m->keys[i]));
            n2.keys[s] = m->keys[i];
            n2.vals[s] = m->vals[i];
            n2.cnt++;
        }
    }
    tfree(m->keys);
    tfree(m->vals);
    *m = n2;
}

static int
msd_map_get(const MsdMap *m, const char *k, size_t n)
{
    size_t s = msd_map_slot(m, k, n);
    return m->keys[s] ? m->vals[s] : -1;
}

/* insert if absent; returns existing or new value */
static int
msd_map_put(MsdMap *m, const char *k, size_t n, int v)
{
    if ((m->cnt + 1) * 2 > m->cap)
        msd_map_grow(m);
    size_t s = msd_map_slot(m, k, n);
    if (m->keys[s])
        return m->vals[s];
    m->keys[s] = msd_dup_n(k, n);
    m->vals[s] = v;
    m->cnt++;
    return v;
}

static void
msd_map_set(MsdMap *m, const char *k, size_t n, int v)
{
    if ((m->cnt + 1) * 2 > m->cap)
        msd_map_grow(m);
    size_t s = msd_map_slot(m, k, n);
    if (!m->keys[s]) {
        m->keys[s] = msd_dup_n(k, n);
        m->cnt++;
    }
    m->vals[s] = v;
}

/* ------------------------------------------------------------------------- */
/* Library helpers                                                           */
/* ------------------------------------------------------------------------- */

static int
msd_lib_find(const char *name, size_t n)
{
    for (int i = 0; i < MSD_LIB_NCELLS; i++)
        if (msd_ci_eq_n(name, n, msd_lib_cells[i].name))
            return i;
    return -1;
}

static int
msd_lib_narc(const MsdLibCell *lc)
{
    return (lc->kind == 1 || lc->kind == 2) ? 4 : 1;
}

/* Evaluate fitted Liberty arc at supply vdd (V), input slew (ns), load (pF). */
static int
msd_lib_arc(const MsdLibCell *lc, int out_j, int arc, int edge,
            double vdd, double slew, double cpf, double *d_ns, double *t_ns)
{
    int narc = msd_lib_narc(lc);
    if (arc >= narc || out_j < 0 || out_j > 1 || lc->tim_off[out_j] < 0)
        return 0;
    if (!(lc->arc_mask[out_j] & (1u << (arc * 2 + edge))))
        return 0;
    int v0 = 0, v1 = 0;
    double w = 0.0;
    if (vdd <= msd_lib_volts[0]) {
        v0 = v1 = 0;
    } else if (vdd >= msd_lib_volts[MSD_LIB_NVOLT - 1]) {
        v0 = v1 = MSD_LIB_NVOLT - 1;
    } else {
        for (int i = 0; i + 1 < MSD_LIB_NVOLT; i++) {
            if (vdd >= msd_lib_volts[i] && vdd <= msd_lib_volts[i + 1]) {
                v0 = i;
                v1 = i + 1;
                w = (vdd - msd_lib_volts[i]) / (msd_lib_volts[i + 1] - msd_lib_volts[i]);
                break;
            }
        }
    }
    double dd[2], tt[2];
    int vv[2] = { v0, v1 };
    int is_dly = (lc->name[0] == 'd' && lc->name[1] == 'l' && lc->name[2] == 'y');
    for (int k = 0; k < 2; k++) {
        const float *p = &msd_lib_pool[lc->tim_off[out_j] + ((vv[k] * narc + arc) * 2 + edge) * 6];
        /* Calibrate post-layout Liberty self-loading intercept p[0],p[3] to
         * schematic gf180mcu_fd_sc_mcu7t5v0.spice (AD=0, AS=0):
         * - At 1.8 V (vv == 0), 5V thick-oxide L=0.5u-0.6u channel cap dominates (1.00x).
         * - At 5.0 V (vv == 2), high-overdrive velocity-saturated gates run faster without AD/AS. */
        double ka, kt, kb, kc;
        if (vv[k] == 0) {
            ka = is_dly ? 0.55 : 0.44; kt = 0.48; kb = 0.74; kc = 0.86;
        } else if (vv[k] == 1) {
            ka = is_dly ? 0.70 : 0.76; kt = 0.77; kb = 0.86; kc = 0.90;
        } else {
            ka = is_dly ? 0.41 : 0.52; kt = is_dly ? 0.50 : 0.55; kb = is_dly ? 0.72 : 0.78; kc = is_dly ? 0.81 : 0.90;
        }
        dd[k] = ka * p[0] + kb * p[1] * slew + kc * p[2] * cpf;
        tt[k] = kt * p[3] + kb * p[4] * slew + kc * p[5] * cpf;
    }
    double d = dd[0] + w * (dd[1] - dd[0]);
    double t = tt[0] + w * (tt[1] - tt[0]);
    if (d < 1.0e-3) d = 1.0e-3;
    if (t < 1.0e-3) t = 1.0e-3;
    *d_ns = d;
    *t_ns = t;
    return 1;
}

static int
msd_tt_single_pin_ex(unsigned long long tt, int nin, int *inv_out)
{
    int len = 1 << nin;
    unsigned long long full = (len == 64) ? ~0ULL : ((1ULL << len) - 1ULL);
    for (int p = 0; p < nin; p++) {
        unsigned long long mask = 0;
        for (int idx = 0; idx < len; idx++)
            if ((idx >> p) & 1)
                mask |= 1ULL << idx;
        if (tt == mask) {
            *inv_out = 0;
            return p;
        }
        if ((tt & full) == ((~mask) & full)) {
            *inv_out = 1;
            return p;
        }
    }
    *inv_out = 0;
    return -1;
}

static void
msd_tt_string(unsigned long long tt, int nin, char *buf)
{
    int len = 1 << nin;
    for (int idx = 0; idx < len; idx++)
        buf[idx] = ((tt >> idx) & 1ULL) ? '1' : '0';
    buf[len] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Step A: rewrite standard-cell subckt bodies                               */
/* ------------------------------------------------------------------------- */

/* numparam keys cards by linenum: every inserted card needs a unique number <= dynmaxline */
extern int dynmaxline;
static int msd_next_linenum = 0;

static void
msd_init_linenum(struct card *deck_head)
{
    int mx = dynmaxline;
    for (struct card *c = deck_head; c; c = c->nextcard)
        if (c->linenum > mx)
            mx = c->linenum;
    msd_next_linenum = mx + 1;
}

static struct card *
msd_add(struct card *after, char *line, struct card *ref)
{
    int ln = msd_next_linenum++;
    if (ln > dynmaxline)
        dynmaxline = ln;
    return insert_new_line(after, line, ln,
                           ref ? ref->linenum_orig : 0,
                           ref ? ref->linesource : NULL);
}

static int
msd_enabled_env(void)
{
    const char *e = getenv("NGSPICE_NO_MSD");
    return !(e && *e && *e != '0');
}

static void
msd_sanitize_subckt_brackets(struct card *deck_head)
{
    int depth = 0;
    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        int is_sub = (l[0] == '.' && ciprefix(".subckt", l));
        if (l[0] == '.' && ciprefix(".ends", l)) {
            if (depth > 0)
                depth--;
            continue;
        }
        if (!is_sub && depth <= 0)
            continue;
        if (is_sub)
            depth++;
        char c0 = (char)tolower((unsigned char)l[0]);
        if (!is_sub && (c0 == 'a' || c0 == 'b' || c0 == '.'))
            continue;
        if (!strchr(l, '[') && !strchr(l, ']'))
            continue;

        /* Rewrite bracketed port/net tokens (e.g. code[0] -> code__lb_0__rb_)
         * so XSPICE MIFgettok does not split '[' and ']' during subckt expansion. */
        size_t len = strlen(l);
        size_t n_br = 0;
        for (size_t i = 0; i < len; i++)
            if (l[i] == '[' || l[i] == ']')
                n_br++;
        char *nl = TMALLOC(char, len + n_br * 5 + 4);
        size_t pos = 0;
        const char *p = l;
        int tok_idx = 0;
        while (*p) {
            while (*p == ' ' || *p == '\t')
                nl[pos++] = *p++;
            if (!*p)
                break;
            const char *tb = p;
            int has_expr = 0, has_br = 0;
            while (*p && *p != ' ' && *p != '\t') {
                if (*p == '=' || *p == '{' || *p == '}' || *p == '\'' || *p == '"' || *p == '(' || *p == ')')
                    has_expr = 1;
                if (*p == '[' || *p == ']')
                    has_br = 1;
                p++;
            }
            int min_tok = is_sub ? 2 : 1;
            if (tok_idx >= min_tok && has_br && !has_expr) {
                for (const char *q = tb; q < p; q++) {
                    if (*q == '[') {
                        memcpy(nl + pos, "__lb_", 5);
                        pos += 5;
                    } else if (*q == ']') {
                        memcpy(nl + pos, "__rb_", 5);
                        pos += 5;
                    } else {
                        nl[pos++] = *q;
                    }
                }
            } else {
                size_t tl = (size_t)(p - tb);
                memcpy(nl + pos, tb, tl);
                pos += tl;
            }
            tok_idx++;
        }
        nl[pos] = '\0';
        tfree(c->line);
        c->line = nl;
    }
}

typedef struct {
    unsigned char valid;
    unsigned char nports;
    signed char   in_port[6];
    signed char   out_port[2];
    signed char   arst_port[2]; /* async clr/pre port index in X call, or -1 */
} MsdCellSig;

typedef struct {
    struct card *card;
    int          li;            /* 0..MSD_LIB_NCELLS-1, or MSD_LIB_NCELLS for antenna */
    int          ntok;
    char        *tok[32];
    int          keep_analog;
} MsdScopeInst;

static void
msd_tarjan_dfs(int u, const int *head, const int *to, const int *nxt,
               int *dfn, int *low, int *stk,
               unsigned char *on_stk, int *top, int *timer, unsigned char *in_rosc)
{
    dfn[u] = low[u] = ++(*timer);
    stk[(*top)++] = u;
    on_stk[u] = 1;
    for (int e = head[u]; e >= 0; e = nxt[e]) {
        int v = to[e];
        if (!dfn[v]) {
            msd_tarjan_dfs(v, head, to, nxt, dfn, low, stk, on_stk, top, timer, in_rosc);
            if (low[v] < low[u])
                low[u] = low[v];
        } else if (on_stk[v] && dfn[v] < low[u]) {
            low[u] = dfn[v];
        }
    }
    if (low[u] == dfn[u]) {
        int base = *top;
        while (base > 0) {
            base--;
            if (stk[base] == u)
                break;
        }
        int cnt = *top - base;
        for (int k = base; k < *top; k++) {
            int w = stk[k];
            on_stk[w] = 0;
            if (cnt >= 12)
                in_rosc[w] = 1;
        }
        *top = base;
    }
}

static void
msd_classify_and_rewrite_scope(struct card *begin, struct card *end,
                               const MsdCellSig *sigs, int has_antenna,
                               const MsdMap *scope_ports)
{
    const size_t plen = strlen(MSD_LIB_PREFIX);
    int cap_si = 64, nsi = 0;
    MsdScopeInst *si = TMALLOC(MsdScopeInst, cap_si);

    for (struct card *c = begin; c != end; c = c->nextcard) {
        char *l = c->line;
        if (!l || (l[0] != 'x' && l[0] != 'X'))
            continue;
        const char *tp[32];
        size_t tl[32];
        int nt = msd_split_ws(l, tp, tl, 32);
        if (nt < 4 || nt > 32)
            continue;
        const char *sname = tp[nt - 1];
        size_t slen = tl[nt - 1];
        if (slen <= plen || !msd_ci_prefix(sname, MSD_LIB_PREFIX, plen))
            continue;
        int li = -1;
        if (has_antenna && msd_ci_eq_n(sname + plen, slen - plen, "antenna")) {
            li = MSD_LIB_NCELLS;
        } else {
            li = msd_lib_find(sname + plen, slen - plen);
            if (li < 0 || !sigs[li].valid || nt - 2 != sigs[li].nports)
                continue;
        }
        if (nsi == cap_si) {
            cap_si *= 2;
            si = TREALLOC(MsdScopeInst, si, cap_si);
        }
        MsdScopeInst *S = &si[nsi++];
        S->card = c;
        S->li = li;
        S->ntok = nt;
        for (int t = 0; t < nt; t++)
            S->tok[t] = msd_dup_n(tp[t], tl[t]);
        S->keep_analog = 0;
    }

    if (nsi == 0) {
        tfree(si);
        return;
    }

    /* Map local net -> unique driving cell instance in this scope */
    MsdMap drv;
    msd_map_init(&drv, (size_t)nsi * 2 + 16);
    for (int i = 0; i < nsi; i++) {
        if (si[i].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lc = &msd_lib_cells[si[i].li];
        const MsdCellSig *sg = &sigs[si[i].li];
        for (int j = 0; j < lc->nout; j++) {
            int p = sg->out_port[j];
            if (p >= 0 && 1 + p < si[i].ntok - 1) {
                const char *on = si[i].tok[1 + p];
                int ex = msd_map_get(&drv, on, strlen(on));
                msd_map_set(&drv, on, strlen(on), (ex < 0) ? i : -2);
            }
        }
    }

    /* Build combinational cell adjacency (kind == 0 -> kind == 0) for Rule A */
    int *c_head = TMALLOC(int, nsi);
    int *c_to = TMALLOC(int, nsi * 6 + 4);
    int *c_nxt = TMALLOC(int, nsi * 6 + 4);
    int c_ne = 0;
    for (int i = 0; i < nsi; i++)
        c_head[i] = -1;
    for (int v = 0; v < nsi; v++) {
        if (si[v].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
        if (lcv->kind != 0)
            continue;
        const MsdCellSig *sgv = &sigs[si[v].li];
        for (int k = 0; k < lcv->nin; k++) {
            int p = sgv->in_port[k];
            const char *in_net = si[v].tok[1 + p];
            int u = msd_map_get(&drv, in_net, strlen(in_net));
            if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 0) {
                c_to[c_ne] = v;
                c_nxt[c_ne] = c_head[u];
                c_head[u] = c_ne++;
            }
        }
    }

    int *dfn = TMALLOC(int, nsi);
    int *low = TMALLOC(int, nsi);
    int *stk = TMALLOC(int, nsi);
    unsigned char *on_stk = TMALLOC(unsigned char, nsi);
    unsigned char *in_rosc = TMALLOC(unsigned char, nsi);
    memset(dfn, 0, (size_t)nsi * sizeof(int));
    memset(low, 0, (size_t)nsi * sizeof(int));
    memset(on_stk, 0, (size_t)nsi);
    memset(in_rosc, 0, (size_t)nsi);
    int top = 0, timer = 0;
    for (int i = 0; i < nsi; i++) {
        if (si[i].li < MSD_LIB_NCELLS && msd_lib_cells[si[i].li].kind == 0 && !dfn[i])
            msd_tarjan_dfs(i, c_head, c_to, c_nxt, dfn, low, stk, on_stk, &top, &timer, in_rosc);
    }

    int has_rosc = 0;
    for (int i = 0; i < nsi; i++) {
        if (in_rosc[i]) {
            si[i].keep_analog = 1;
            has_rosc = 1;
        }
    }
    /* Rule A: if this scope contains an unclocked combinational ring oscillator
     * (|SCC| >= 12, e.g. 37-stage self-timed redundant SAR controller), keep the
     * scope at exact BSIM4 transistor level so ring-oscillator period and sub-radix
     * CDAC switch feedthrough remain 100% bit-exact. */
    if (has_rosc) {
        (void)scope_ports;
        for (int i = 0; i < nsi; i++)
            si[i].keep_analog = 1;
    }

    /* Rule B: Self-resetting asynchronous PFD flip-flops (where Q feeds back
     * combinationally into the FF's own async RN/SETN pin) + ONLY the
     * combinational cells on the Q -> RN/SETN self-reset path + constant tie
     * inputs + 1-hop output buffers/inverters. */
    unsigned char *vis = TMALLOC(unsigned char, nsi);
    unsigned char *fvis = TMALLOC(unsigned char, nsi);
    unsigned char *pfd_ff = TMALLOC(unsigned char, nsi);
    memset(pfd_ff, 0, (size_t)nsi);
    int *q = stk;
    for (int f = 0; f < nsi; f++) {
        if (si[f].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lcf = &msd_lib_cells[si[f].li];
        if (lcf->kind != 1 && lcf->kind != 2)
            continue;
        const MsdCellSig *sgf = &sigs[si[f].li];
        int self_rst = 0;
        memset(vis, 0, (size_t)nsi);
        int qh = 0, qt = 0;
        for (int a = 0; a < 2; a++) {
            int ap = sgf->arst_port[a];
            if (ap < 0)
                continue;
            const char *anet = si[f].tok[1 + ap];
            int u = msd_map_get(&drv, anet, strlen(anet));
            if (u == f) {
                self_rst = 1;
            } else if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 0 && !vis[u]) {
                vis[u] = 1;
                q[qt++] = u;
            }
        }
        while (qh < qt) {
            int cur = q[qh++];
            const MsdLibCell *lcc = &msd_lib_cells[si[cur].li];
            const MsdCellSig *sgc = &sigs[si[cur].li];
            for (int k = 0; k < lcc->nin; k++) {
                const char *inet = si[cur].tok[1 + sgc->in_port[k]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u == f) {
                    self_rst = 1;
                } else if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 0 && !vis[u]) {
                    vis[u] = 1;
                    q[qt++] = u;
                }
            }
        }
        if (self_rst) {
            /* Intersect with forward combinational cone from Q(f) so unrelated
             * control fanin signals (e.g. afc_done/vc_hold) stay digital! */
            memset(fvis, 0, (size_t)nsi);
            qh = qt = 0;
            for (int v = 0; v < nsi; v++) {
                if (si[v].li >= MSD_LIB_NCELLS || msd_lib_cells[si[v].li].kind != 0)
                    continue;
                const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
                const MsdCellSig *sgv = &sigs[si[v].li];
                for (int k = 0; k < lcv->nin; k++) {
                    const char *inet = si[v].tok[1 + sgv->in_port[k]];
                    if (msd_map_get(&drv, inet, strlen(inet)) == f && !fvis[v]) {
                        fvis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
            while (qh < qt) {
                int cur = q[qh++];
                for (int e = c_head[cur]; e >= 0; e = c_nxt[e]) {
                    int v = c_to[e];
                    if (!fvis[v]) {
                        fvis[v] = 1;
                        q[qt++] = v;
                    }
                }
            }
            pfd_ff[f] = 1;
            si[f].keep_analog = 1;
            for (int u = 0; u < nsi; u++)
                if (vis[u] && fvis[u])
                    si[u].keep_analog = 1;
            /* keep any constant tieh/tiel cell driving this PFD FF */
            for (int k = 0; k < lcf->nin; k++) {
                const char *inet = si[f].tok[1 + sgf->in_port[k]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u >= 0 && si[u].li < MSD_LIB_NCELLS && msd_lib_cells[si[u].li].kind == 3)
                    si[u].keep_analog = 1;
            }
        }
    }
    /* Keep 1-hop combinational buffers/inverters driven by self-resetting PFD FFs,
     * plus any small (<= 8-cell) local frequency-divider loop driving a PFD FF clock. */
    for (int f = 0; f < nsi; f++) {
        if (!pfd_ff[f])
            continue;
        const MsdLibCell *lcf = &msd_lib_cells[si[f].li];
        const MsdCellSig *sgf = &sigs[si[f].li];
        int dummy_inv = 0;
        int cp = msd_tt_single_pin_ex(lcf->seq_clk, lcf->nin, &dummy_inv);
        if (cp < 0)
            continue;
        const char *cnet = si[f].tok[1 + sgf->in_port[cp]];
        int d0 = msd_map_get(&drv, cnet, strlen(cnet));
        if (d0 < 0 || si[d0].li >= MSD_LIB_NCELLS || msd_lib_cells[si[d0].li].kind != 1)
            continue;
        memset(vis, 0, (size_t)nsi);
        int qh = 0, qt = 0, closed = 1;
        vis[d0] = 1;
        q[qt++] = d0;
        while (qh < qt && qt <= 8) {
            int cur = q[qh++];
            const MsdLibCell *lcc = &msd_lib_cells[si[cur].li];
            const MsdCellSig *sgc = &sigs[si[cur].li];
            if (lcc->kind == 1) {
                int dp = msd_tt_single_pin_ex(lcc->seq_next, lcc->nin, &dummy_inv);
                if (dp < 0) { closed = 0; break; }
                const char *dnet = si[cur].tok[1 + sgc->in_port[dp]];
                int u = msd_map_get(&drv, dnet, strlen(dnet));
                if (u < 0 || si[u].li >= MSD_LIB_NCELLS) { closed = 0; break; }
                if (!vis[u]) { vis[u] = 1; q[qt++] = u; }
            } else if (lcc->kind == 0 && lcc->nin == 1) {
                const char *inet = si[cur].tok[1 + sgc->in_port[0]];
                int u = msd_map_get(&drv, inet, strlen(inet));
                if (u < 0 || si[u].li >= MSD_LIB_NCELLS) { closed = 0; break; }
                if (!vis[u]) { vis[u] = 1; q[qt++] = u; }
            } else {
                closed = 0;
                break;
            }
        }
        if (closed && qt <= 8) {
            for (int k = 0; k < qt; k++)
                si[q[k]].keep_analog = 1;
        }
    }
    for (int v = 0; v < nsi; v++) {
        if (si[v].keep_analog || si[v].li >= MSD_LIB_NCELLS)
            continue;
        const MsdLibCell *lcv = &msd_lib_cells[si[v].li];
        if (lcv->kind != 0)
            continue;
        const MsdCellSig *sgv = &sigs[si[v].li];
        for (int k = 0; k < lcv->nin; k++) {
            const char *inet = si[v].tok[1 + sgv->in_port[k]];
            int u = msd_map_get(&drv, inet, strlen(inet));
            if (u >= 0 && pfd_ff[u])
                si[v].keep_analog = 1;
        }
    }

    /* Rewrite non-analog X instances to __msd_sc__<cell> */
    for (int i = 0; i < nsi; i++) {
        MsdScopeInst *S = &si[i];
        if (!S->keep_analog) {
            const char *cn = (S->li == MSD_LIB_NCELLS) ? "antenna" : msd_lib_cells[S->li].name;
            size_t cap = 32 + strlen(cn);
            for (int t = 0; t < S->ntok - 1; t++)
                cap += strlen(S->tok[t]) + 2;
            char *nl = TMALLOC(char, cap);
            size_t pos = 0;
            for (int t = 0; t < S->ntok - 1; t++) {
                size_t sl = strlen(S->tok[t]);
                if (t) nl[pos++] = ' ';
                memcpy(nl + pos, S->tok[t], sl);
                pos += sl;
            }
            pos += (size_t)snprintf(nl + pos, cap - pos, " __msd_sc__%s", cn);
            nl[pos] = '\0';
            tfree(S->card->line);
            S->card->line = nl;
        }
        for (int t = 0; t < S->ntok; t++)
            tfree(S->tok[t]);
    }

    tfree(vis);
    tfree(fvis);
    tfree(pfd_ff);
    tfree(dfn);
    tfree(low);
    tfree(stk);
    tfree(on_stk);
    tfree(in_rosc);
    tfree(c_head);
    tfree(c_to);
    tfree(c_nxt);
    msd_map_free(&drv);
    tfree(si);
}

int
msd_partition_pre(struct card *deck_head,
                  const struct card *options,
                  const struct card *com_options,
                  const wordlist *controls)
{
    if (!deck_head || !msd_enabled_env())
        return 0;
    if (!mna_detect_exp_fast(options, com_options, controls))
        return 0;

    msd_sanitize_subckt_brackets(deck_head);
    msd_init_linenum(deck_head);
    const size_t plen = strlen(MSD_LIB_PREFIX);
    unsigned char used[MSD_LIB_NCELLS];
    MsdCellSig sigs[MSD_LIB_NCELLS];
    memset(used, 0, sizeof(used));
    memset(sigs, 0, sizeof(sigs));
    int has_antenna = 0;
    int n_rewritten = 0;

    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] != '.' || !ciprefix(".subckt", l))
            continue;
        const char *tp[64];
        size_t tl[64];
        int nt = msd_split_ws(l, tp, tl, 64);
        if (nt < 3 || nt > 64)
            continue;
        if (tl[1] <= plen || !msd_ci_prefix(tp[1], MSD_LIB_PREFIX, plen))
            continue;
        int nports = 0;
        for (int k = 2; k < nt; k++) {
            if (memchr(tp[k], '=', tl[k]) || msd_ci_eq_n(tp[k], tl[k], "params:"))
                break;
            nports++;
        }
        /* the body must end cleanly with .ends */
        struct card *e = c->nextcard;
        int nested = 0;
        while (e) {
            if (e->line && ciprefix(".ends", e->line))
                break;
            if (e->line && ciprefix(".subckt", e->line))
                nested = 1;
            e = e->nextcard;
        }
        if (!e || nested)
            continue;

        char pn[64][64];
        char plist[1024];
        plist[0] = '\0';
        for (int k = 0; k < nports; k++) {
            size_t n = tl[2 + k] < 63 ? tl[2 + k] : 63;
            memcpy(pn[k], tp[2 + k], n);
            pn[k][n] = '\0';
            if (strlen(plist) + n + 2 < sizeof(plist)) {
                strcat(plist, " ");
                strcat(plist, pn[k]);
            }
        }

        if (msd_ci_eq_n(tp[1] + plen, tl[1] - plen, "antenna")) {
            int i_port = -1, vdd_port = -1, vss_port = -1;
            for (int k = 0; k < nports; k++) {
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "i")) i_port = k;
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vdd")) vdd_port = k;
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vss")) vss_port = k;
            }
            if (i_port >= 0 && vdd_port >= 0 && vss_port >= 0) {
                struct card *at = e;
                at = msd_add(at, tprintf(".subckt __msd_sc__antenna%s", plist), c);
                at = msd_add(at, tprintf("c__msdc0 %s %s 1.2e-15", pn[i_port], pn[vss_port]), c);
                at = msd_add(at, tprintf("r__msdv %s %s 1e15", pn[vdd_port], pn[vss_port]), c);
                at = msd_add(at, copy(".ends __msd_sc__antenna"), e);
                has_antenna = 1;
                c = at;
            }
            continue;
        }

        int li = msd_lib_find(tp[1] + plen, tl[1] - plen);
        if (li < 0)
            continue;
        const MsdLibCell *lc = &msd_lib_cells[li];
        int in_port[6], out_port[2], vdd_port = -1, vss_port = -1;
        int ok = 1;
        for (int i = 0; i < lc->nin && ok; i++) {
            in_port[i] = -1;
            for (int k = 0; k < nports; k++)
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], lc->in[i]))
                    in_port[i] = k;
            if (in_port[i] < 0)
                ok = 0;
        }
        for (int j = 0; j < lc->nout && ok; j++) {
            out_port[j] = -1;
            for (int k = 0; k < nports; k++)
                if (msd_ci_eq_n(tp[2 + k], tl[2 + k], lc->out[j]))
                    out_port[j] = k;
            if (out_port[j] < 0)
                ok = 0;
        }
        for (int k = 0; k < nports; k++) {
            if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vdd")) vdd_port = k;
            if (msd_ci_eq_n(tp[2 + k], tl[2 + k], "vss")) vss_port = k;
        }
        if (!ok || vdd_port < 0 || vss_port < 0)
            continue;

        sigs[li].valid = 1;
        sigs[li].nports = (unsigned char)nports;
        for (int i = 0; i < 6; i++)
            sigs[li].in_port[i] = (i < lc->nin) ? (signed char)in_port[i] : -1;
        for (int j = 0; j < 2; j++)
            sigs[li].out_port[j] = (j < lc->nout) ? (signed char)out_port[j] : -1;
        sigs[li].arst_port[0] = -1;
        sigs[li].arst_port[1] = -1;
        if (lc->kind == 1 || lc->kind == 2) {
            int dummy_inv = 0;
            if (lc->seq_has_clr) {
                int p = msd_tt_single_pin_ex(lc->seq_clr, lc->nin, &dummy_inv);
                if (p >= 0) sigs[li].arst_port[0] = (signed char)in_port[p];
            }
            if (lc->seq_has_pre) {
                int p = msd_tt_single_pin_ex(lc->seq_pre, lc->nin, &dummy_inv);
                if (p >= 0) sigs[li].arst_port[1] = (signed char)in_port[p];
            }
        }

        const char *vddn = pn[vdd_port];
        const char *vssn = pn[vss_port];
        const char *cn = lc->name;

        /* Emit companion XSPICE subckt after .ends while keeping original BSIM4 subckt intact */
        struct card *at = e;
        at = msd_add(at, tprintf(".subckt __msd_sc__%s%s", cn, plist), c);
        for (int i = 0; i < lc->nin; i++) {
            at = msd_add(at, tprintf("a__msdi%d [ %s ] [ __msdd%d ] __msd_adc", i, pn[in_port[i]], i), c);
            at = msd_add(at, tprintf("c__msdc%d %s %s %.6ge-12", i, pn[in_port[i]], vssn,
                                     (double)msd_lib_pool[lc->cap_off + i]), c);
        }
        at = msd_add(at, tprintf("r__msdv %s %s 1e15", vddn, vssn), c);

        /* input vector string */
        char ivec[256];
        ivec[0] = '\0';
        for (int i = 0; i < lc->nin; i++) {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), " __msdd%d", i);
            strcat(ivec, tmp);
        }

        if (lc->kind == 0) {
            for (int j = 0; j < lc->nout; j++)
                at = msd_add(at, tprintf("a__msdg%d [%s ] __msdq%d __msd_%s__o%d", j, ivec, j, cn, j), c);
        } else if (lc->kind == 3) {
            at = msd_add(at, tprintf("a__msdg0 __msdq0 __msd_%s__o0", cn), c);
        } else {
            char dnode[32], cnode[32], snode[32], rnode[32];
            int pinv = 0;
            int p = msd_tt_single_pin_ex(lc->seq_next, lc->nin, &pinv);
            if (p >= 0) {
                snprintf(dnode, sizeof(dnode), "%s__msdd%d", pinv ? "~ " : "", p);
            } else {
                snprintf(dnode, sizeof(dnode), "__msdhn");
                at = msd_add(at, tprintf("a__msdhn [%s ] __msdhn __msd_%s__hn", ivec, cn), c);
            }
            p = msd_tt_single_pin_ex(lc->seq_clk, lc->nin, &pinv);
            if (p >= 0) {
                snprintf(cnode, sizeof(cnode), "%s__msdd%d", pinv ? "~ " : "", p);
            } else {
                snprintf(cnode, sizeof(cnode), "__msdhc");
                at = msd_add(at, tprintf("a__msdhc [%s ] __msdhc __msd_%s__hc", ivec, cn), c);
            }
            if (lc->seq_has_pre) {
                p = msd_tt_single_pin_ex(lc->seq_pre, lc->nin, &pinv);
                if (p >= 0) {
                    snprintf(snode, sizeof(snode), "%s__msdd%d", pinv ? "~ " : "", p);
                } else {
                    snprintf(snode, sizeof(snode), "__msdhs");
                    at = msd_add(at, tprintf("a__msdhs [%s ] __msdhs __msd_%s__hs", ivec, cn), c);
                }
            } else {
                snprintf(snode, sizeof(snode), "null");
            }
            if (lc->seq_has_clr) {
                p = msd_tt_single_pin_ex(lc->seq_clr, lc->nin, &pinv);
                if (p >= 0) {
                    snprintf(rnode, sizeof(rnode), "%s__msdd%d", pinv ? "~ " : "", p);
                } else {
                    snprintf(rnode, sizeof(rnode), "__msdhr");
                    at = msd_add(at, tprintf("a__msdhr [%s ] __msdhr __msd_%s__hr", ivec, cn), c);
                }
            } else {
                snprintf(rnode, sizeof(rnode), "null");
            }
            at = msd_add(at, tprintf("a__msdg0 %s %s %s %s %s %s __msd_%s__%s",
                                     dnode, cnode, snode, rnode,
                                     lc->seq_oinv ? "null" : "__msdq0",
                                     lc->seq_oinv ? "__msdq0" : "null",
                                     cn, lc->kind == 1 ? "ff" : "lat"), c);
        }
        for (int j = 0; j < lc->nout; j++)
            at = msd_add(at, tprintf("a__msdo%d [ __msdq%d ] [ %s ] __msd_dac", j, j, pn[out_port[j]]), c);
        at = msd_add(at, tprintf(".ends __msd_sc__%s", cn), e);

        used[li] = 1;
        n_rewritten++;
        c = at;
    }

    if (!n_rewritten)
        return 0;

    /* Classify X instances inside every non-7t5v0 .subckt scope (and top-level) */
    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] != '.' || !ciprefix(".subckt", l))
            continue;
        const char *tp[128];
        size_t tl[128];
        int nt = msd_split_ws(l, tp, tl, 128);
        if (nt >= 2 &&
            ((tl[1] > plen && msd_ci_prefix(tp[1], MSD_LIB_PREFIX, plen)) ||
             (tl[1] > 10 && msd_ci_prefix(tp[1], "__msd_sc__", 10)))) {
            while (c && !(c->line && ciprefix(".ends", c->line)))
                c = c->nextcard;
            if (!c)
                break;
            continue;
        }
        struct card *e = c->nextcard;
        int d = 1;
        while (e) {
            if (e->line && ciprefix(".subckt", e->line)) d++;
            else if (e->line && ciprefix(".ends", e->line)) {
                d--;
                if (d == 0) break;
            }
            e = e->nextcard;
        }
        if (!e)
            break;
        MsdMap sp;
        msd_map_init(&sp, (size_t)(nt > 2 ? nt : 8));
        int lim = nt < 128 ? nt : 128;
        for (int k = 2; k < lim; k++) {
            if (memchr(tp[k], '=', tl[k]) || msd_ci_eq_n(tp[k], tl[k], "params:"))
                break;
            msd_map_put(&sp, tp[k], tl[k], k - 2);
        }
        msd_classify_and_rewrite_scope(c->nextcard, e, sigs, has_antenna, &sp);
        msd_map_free(&sp);
        c = e;
    }
    /* Top-level X instances outside any .subckt */
    {
        int depth = 0;
        for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
            char *l = c->line;
            if (!l || l[0] == '*')
                continue;
            if (l[0] == '.' && ciprefix(".subckt", l)) { depth++; continue; }
            if (l[0] == '.' && ciprefix(".ends", l)) { if (depth > 0) depth--; continue; }
            if (depth == 0 && (l[0] == 'x' || l[0] == 'X'))
                msd_classify_and_rewrite_scope(c, c->nextcard, sigs, has_antenna, NULL);
        }
    }

    /* placeholder models (final per-instance models are emitted post-expansion) */
    struct card *at = deck_head;
    at = msd_add(at, copy(".model __msd_adc adc_bridge(in_low=0.864 in_high=0.936 rise_delay=1e-12 fall_delay=1e-12)"), deck_head);
    at = msd_add(at, copy(".model __msd_dac dac_bridge(out_low=0 out_high=1.8 out_undef=0.9 input_load=1e-15 t_rise=1e-10 t_fall=1e-10)"), deck_head);
    for (int li = 0; li < MSD_LIB_NCELLS; li++) {
        if (!used[li])
            continue;
        const MsdLibCell *lc = &msd_lib_cells[li];
        char tbuf[80];
        if (lc->kind == 0) {
            for (int j = 0; j < lc->nout; j++) {
                msd_tt_string(lc->tt[j], lc->nin, tbuf);
                at = msd_add(at, tprintf(".model __msd_%s__o%d d_lut(rise_delay=1e-10 fall_delay=1e-10 input_load=1e-15 table_values=\"%s\")",
                                         lc->name, j, tbuf), deck_head);
            }
        } else if (lc->kind == 3) {
            at = msd_add(at, tprintf(".model __msd_%s__o0 %s(load=1e-15)", lc->name,
                                     (lc->tt[0] & 1ULL) ? "d_pullup" : "d_pulldown"), deck_head);
        } else {
            static const char *hn[4] = { "hn", "hc", "hs", "hr" };
            unsigned long long ht[4] = { lc->seq_next, lc->seq_clk, lc->seq_pre, lc->seq_clr };
            for (int h = 0; h < 4; h++) {
                msd_tt_string(ht[h], lc->nin, tbuf);
                at = msd_add(at, tprintf(".model __msd_%s__%s d_lut(rise_delay=1e-12 fall_delay=1e-12 input_load=1e-15 table_values=\"%s\")",
                                         lc->name, hn[h], tbuf), deck_head);
            }
            if (lc->kind == 1)
                at = msd_add(at, tprintf(".model __msd_%s__ff d_dff(clk_delay=1e-10 set_delay=1e-10 reset_delay=1e-10 rise_delay=1e-12 fall_delay=1e-12 ic=0)",
                                         lc->name), deck_head);
            else
                at = msd_add(at, tprintf(".model __msd_%s__lat d_dlatch(data_delay=1e-10 enable_delay=1e-10 set_delay=1e-10 reset_delay=1e-10 rise_delay=1e-12 fall_delay=1e-12 ic=0)",
                                         lc->name), deck_head);
        }
    }
    printf("Note: exp_fast mixed-signal partitioner: %d standard-cell definitions mapped to XSPICE digital primitives\n",
           n_rewritten);
    return n_rewritten;
}

/* ------------------------------------------------------------------------- */
/* Step B: post-expansion bridge fusion, supply resolution and timing        */
/* ------------------------------------------------------------------------- */

#define MSD_MAXTOK 32

typedef struct {
    struct card *card;
    char   role;       /* i adc, o dac, c cap, v marker, g gate, h helper */
    int    ridx;
    int    inst;
    int    ntok;
    char  *tok[MSD_MAXTOK];
    int    del;
    int    next_on_net; /* adc/cap linked list per analog net */
} MsdCard;

typedef struct {
    char  *key;
    int    lib;
    int    marker;
    int    gate[2];
    int    adc[6];
    int    dac[2];
    double vdd;
    double vss;
} MsdInst;

typedef struct {
    char  *name;
    int    ndac, dac;
    int    nadc, adc_head;
    int    ncap, cap_head;
    int    hard_ext; /* touched by MOSFET/diode/non-grounded-V/B/E/G/F/H */
    int    is_rail;  /* '0' or pure-DC grounded Vsource rail */
    int    is_vsrc;  /* grounded time-varying independent Vsource (clk/reset) */
    int    ref;      /* referenced by .save/.print/.ic/control lines */
} MsdNet;

typedef struct {
    struct card *card;
    char        *n1;
    char        *n2;
    double       val;
} MsdPassive;

typedef struct {
    int    drv_inst;  /* -1 none / analog */
    int    drv_out;
    double load_pf;
    double wire_d_ns;
    double slew_ns;
    int    fanout;
    int    has_dac;
} MsdDNode;

static int
msd_uf_find(int *p, int x)
{
    int r = x;
    while (p[r] != r)
        r = p[r];
    while (p[x] != r) {
        int nx = p[x];
        p[x] = r;
        x = nx;
    }
    return r;
}

static double
msd_parse_num(const char *s, size_t n, int *ok)
{
    char buf[64];
    if (n == 0 || n >= sizeof(buf)) {
        *ok = 0;
        return 0.0;
    }
    memcpy(buf, s, n);
    buf[n] = '\0';
    char *end = NULL;
    double v = strtod(buf, &end);
    if (end == buf) {
        *ok = 0;
        return 0.0;
    }
    double mult = 1.0;
    if (*end) {
        char c0 = (char)tolower((unsigned char)end[0]);
        if (c0 == 'f') mult = 1e-15;
        else if (c0 == 'p') mult = 1e-12;
        else if (c0 == 'n') mult = 1e-9;
        else if (c0 == 'u') mult = 1e-6;
        else if (c0 == 'm') mult = (tolower((unsigned char)end[1]) == 'e' && tolower((unsigned char)end[2]) == 'g') ? 1e6 : 1e-3;
        else if (c0 == 'k') mult = 1e3;
        else if (c0 == 'g') mult = 1e9;
        else if (c0 == 't') mult = 1e12;
        else if (c0 == 'v') mult = 1.0;
        else { *ok = 0; return 0.0; }
    }
    *ok = 1;
    return v * mult;
}

static const char *
msd_resolve(const MsdMap *alias, char **tgt, const char *n)
{
    int a = msd_map_get(alias, n, strlen(n));
    return a >= 0 ? tgt[a] : n;
}

static int
msd_model_id(MsdMap *models, int *nmodels, const char *key)
{
    int m = msd_map_get(models, key, strlen(key));
    if (m >= 0)
        return m;
    m = (*nmodels)++;
    msd_map_put(models, key, strlen(key), m);
    return -1 - m;
}

static void
msd_ext_add_text(MsdMap *ext, const char *s)
{
    char low[512];
    while (*s) {
        while (*s && msd_is_sep(*s))
            s++;
        if (!*s)
            break;
        const char *b = s;
        while (*s && !msd_is_sep(*s))
            s++;
        size_t n = (size_t)(s - b);
        if (n < sizeof(low)) {
            for (size_t i = 0; i < n; i++)
                low[i] = (char)tolower((unsigned char)b[i]);
            msd_map_put(ext, low, n, 1);
        }
    }
}

void
msd_partition_post(struct card *deck_head,
                   const wordlist *wl_first,
                   const wordlist *controls)
{
    if (!deck_head)
        return;

    /* ---- pass 0: collect marked cards ---- */
    int ncards = 0;
    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        const char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '.')
            continue;
        const char *sp = l;
        while (*sp && *sp != ' ' && *sp != '\t')
            sp++;
        const char *m = strstr(l, "__msd");
        if (m && m < sp)
            ncards++;
    }
    if (ncards == 0)
        return;

    MsdCard *mc = TMALLOC(MsdCard, ncards);
    int nmc = 0;
    MsdMap ext, vsrc_sig, extref, instmap;
    msd_map_init(&ext, 1 << 16);
    msd_map_init(&vsrc_sig, 256);
    msd_map_init(&extref, 1 << 10);
    msd_map_init(&instmap, (size_t)ncards / 4 + 16);
    MsdInst *inst = TMALLOC(MsdInst, ncards / 2 + 16);
    int ninst = 0;

    int cap_rcr = 256, n_rcr = 0;
    int cap_rcc = 256, n_rcc = 0;
    MsdPassive *rcr = TMALLOC(MsdPassive, cap_rcr);
    MsdPassive *rcc = TMALLOC(MsdPassive, cap_rcc);

    /* supply map from V sources: net -> index into vdc[] */
    MsdMap vmap;
    msd_map_init(&vmap, 256);
    double *vdc = TMALLOC(double, 4096);
    int nvdc = 0;
    double vmax = 0.0;

    for (struct card *c = deck_head->nextcard; c; c = c->nextcard) {
        char *l = c->line;
        if (!l || l[0] == '*' || l[0] == '\0')
            continue;
        const char *tp[MSD_MAXTOK];
        size_t tl[MSD_MAXTOK];
        const char *sp = l;
        while (*sp && *sp != ' ' && *sp != '\t')
            sp++;
        const char *m = strstr(l, "__msd");
        if (l[0] != '.' && m && m < sp) {
            int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
            if (nt > MSD_MAXTOK || nt < 2)
                continue;
            MsdCard *k = &mc[nmc];
            memset(k, 0, sizeof(*k));
            k->card = c;
            k->next_on_net = -1;
            k->role = m[5];
            k->ridx = atoi(m + 6);
            k->ntok = nt;
            for (int t = 0; t < nt; t++)
                k->tok[t] = msd_dup_n(tp[t], tl[t]);
            /* instance key: between "<c>." and the '.' before "__msd" */
            const char *q = m;
            while (q > l && q[-1] != '.')
                q--;
            const char *kb = (l[1] == '.') ? l + 2 : l;
            size_t kn = (q > kb) ? (size_t)(q - 1 - kb) : 0;
            int id = msd_map_get(&instmap, kb, kn);
            if (id < 0) {
                id = ninst++;
                msd_map_put(&instmap, kb, kn, id);
                MsdInst *I = &inst[id];
                memset(I, 0, sizeof(*I));
                I->key = msd_dup_n(kb, kn);
                I->lib = -1;
                I->marker = -1;
                I->gate[0] = I->gate[1] = -1;
                for (int a = 0; a < 6; a++) I->adc[a] = -1;
                I->dac[0] = I->dac[1] = -1;
                I->vdd = -1.0;
                I->vss = 0.0;
            }
            k->inst = id;
            MsdInst *I = &inst[id];
            if (k->role == 'i' && k->ridx >= 0 && k->ridx < 6)
                I->adc[k->ridx] = nmc;
            else if (k->role == 'o' && k->ridx >= 0 && k->ridx < 2)
                I->dac[k->ridx] = nmc;
            else if (k->role == 'v')
                I->marker = nmc;
            else if (k->role == 'g' && k->ridx >= 0 && k->ridx < 2) {
                I->gate[k->ridx] = nmc;
                const char *mt = k->tok[nt - 1];
                const char *cb = strstr(mt, "__msd_");
                if (cb) {
                    cb += 6;
                    const char *ce = strstr(cb, "__");
                    if (ce)
                        I->lib = msd_lib_find(cb, (size_t)(ce - cb));
                }
            }
            nmc++;
            continue;
        }
        /* non-marked card: classify plain passive R/C vs hard analog devices */
        if (l[0] == '.') {
            msd_ext_add_text(&extref, l);
        } else {
            char c0 = (char)tolower((unsigned char)l[0]);
            if (c0 == 'r') {
                int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
                int ok = 0;
                double rv = (nt == 4) ? msd_parse_num(tp[3], tl[3], &ok) : 0.0;
                if (nt == 4 && ok && rv > 0.0 && rv < 1.0e9) {
                    if (n_rcr == cap_rcr) {
                        cap_rcr *= 2;
                        rcr = TREALLOC(MsdPassive, rcr, cap_rcr);
                    }
                    rcr[n_rcr].card = c;
                    rcr[n_rcr].n1 = msd_dup_n(tp[1], tl[1]);
                    rcr[n_rcr].n2 = msd_dup_n(tp[2], tl[2]);
                    rcr[n_rcr].val = rv;
                    n_rcr++;
                    continue;
                }
            } else if (c0 == 'c') {
                int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
                int ok = 0;
                double cv = (nt == 4) ? msd_parse_num(tp[3], tl[3], &ok) : 0.0;
                if (nt == 4 && ok && cv >= 0.0) {
                    if (n_rcc == cap_rcc) {
                        cap_rcc *= 2;
                        rcc = TREALLOC(MsdPassive, rcc, cap_rcc);
                    }
                    rcc[n_rcc].card = c;
                    rcc[n_rcc].n1 = msd_dup_n(tp[1], tl[1]);
                    rcc[n_rcc].n2 = msd_dup_n(tp[2], tl[2]);
                    rcc[n_rcc].val = cv;
                    n_rcc++;
                    continue;
                }
            } else if (c0 == 'v') {
                int nt = msd_split_ws(l, tp, tl, MSD_MAXTOK);
                if (nt >= 4 && nt <= MSD_MAXTOK && tl[2] == 1 && tp[2][0] == '0') {
                    int ok = 0;
                    int vi = 3;
                    if (msd_ci_eq_n(tp[3], tl[3], "dc") && nt >= 5)
                        vi = 4;
                    double v = msd_parse_num(tp[vi], tl[vi], &ok);
                    if (ok && ((vi == 3 && nt == 4) || (vi == 4 && nt == 5))) {
                        if (nvdc < 4096) {
                            vdc[nvdc] = v;
                            msd_map_put(&vmap, tp[1], tl[1], nvdc);
                            nvdc++;
                            if (v > vmax)
                                vmax = v;
                        }
                        continue;
                    }
                    /* Grounded time-varying independent Vsource (PULSE/PWL/SIN clk/reset) */
                    msd_map_put(&vsrc_sig, tp[1], tl[1], 1);
                    continue;
                }
            }
            const char *s = l;
            while (*s && *s != ' ' && *s != '\t')
                s++;
            msd_ext_add_text(&ext, s);
        }
    }
    for (const wordlist *w = wl_first; w; w = w->wl_next)
        if (w->wl_word)
            msd_ext_add_text(&extref, w->wl_word);
    for (const wordlist *w = controls; w; w = w->wl_next)
        if (w->wl_word)
            msd_ext_add_text(&extref, w->wl_word);

    /* ---- supply resolution (keep first marker as 1e15 bleed resistor across rails) ---- */
    for (int i = 0; i < ninst; i++) {
        MsdInst *I = &inst[i];
        double v = (vmax > 0.0) ? vmax : 1.8;
        if (I->marker >= 0 && mc[I->marker].ntok >= 3) {
            const char *vn = mc[I->marker].tok[1];
            const char *sn = mc[I->marker].tok[2];
            int vi = msd_map_get(&vmap, vn, strlen(vn));
            if (vi >= 0)
                v = vdc[vi];
            int si = msd_map_get(&vmap, sn, strlen(sn));
            if (si >= 0)
                I->vss = vdc[si];
            if (i > 0)
                mc[I->marker].del = 1;
        }
        I->vdd = v;
    }

    /* ---- analog nets touched by bridges / pin caps / passive R interconnect ---- */
    size_t net_cap = (size_t)nmc + (size_t)n_rcr * 2 + 32;
    MsdMap netmap;
    msd_map_init(&netmap, net_cap);
    MsdNet *net = TMALLOC(MsdNet, net_cap);
    int nnet = 0;

#define MSD_INTERN_NET(an_ptr, an_len, out_ni) do { \
        int _ni = msd_map_get(&netmap, (an_ptr), (an_len)); \
        if (_ni < 0) { \
            _ni = nnet++; \
            msd_map_put(&netmap, (an_ptr), (an_len), _ni); \
            MsdNet *_N = &net[_ni]; \
            memset(_N, 0, sizeof(*_N)); \
            _N->name = msd_dup_n((an_ptr), (an_len)); \
            _N->dac = -1; \
            _N->adc_head = -1; \
            _N->cap_head = -1; \
            _N->is_rail = (((an_len) == 1 && (an_ptr)[0] == '0') || \
                           (msd_map_get(&vmap, (an_ptr), (an_len)) >= 0)); \
            _N->is_vsrc = (!_N->is_rail && msd_map_get(&vsrc_sig, (an_ptr), (an_len)) >= 0); \
            _N->hard_ext = (msd_map_get(&ext, (an_ptr), (an_len)) >= 0); \
            _N->ref = (msd_map_get(&extref, (an_ptr), (an_len)) >= 0); \
        } \
        (out_ni) = _ni; \
    } while (0)

    for (int k = 0; k < nmc; k++) {
        MsdCard *K = &mc[k];
        if (K->del)
            continue;
        const char *an = NULL;
        if (K->role == 'i' && K->ntok >= 8)
            an = K->tok[2];          /* a [ an ] [ d ] model */
        else if (K->role == 'o' && K->ntok >= 8)
            an = K->tok[5];          /* a [ d ] [ an ] model */
        else if (K->role == 'c' && K->ntok >= 4)
            an = K->tok[1];
        if (!an)
            continue;
        int ni;
        MSD_INTERN_NET(an, strlen(an), ni);
        MsdNet *N = &net[ni];
        if (K->role == 'i') {
            N->nadc++;
            K->next_on_net = N->adc_head;
            N->adc_head = k;
        } else if (K->role == 'o') {
            N->ndac++;
            N->dac = k;
        } else {
            N->ncap++;
            K->next_on_net = N->cap_head;
            N->cap_head = k;
        }
    }

    int *rcr_u = TMALLOC(int, n_rcr + 1);
    int *rcr_v = TMALLOC(int, n_rcr + 1);
    for (int e = 0; e < n_rcr; e++) {
        MSD_INTERN_NET(rcr[e].n1, strlen(rcr[e].n1), rcr_u[e]);
        MSD_INTERN_NET(rcr[e].n2, strlen(rcr[e].n2), rcr_v[e]);
    }
#undef MSD_INTERN_NET

    /* ---- Rule C: Union-Find across non-rail passive-R interconnect trees ---- */
    int *uf_p = TMALLOC(int, nnet + 1);
    for (int ni = 0; ni < nnet; ni++)
        uf_p[ni] = ni;
    for (int e = 0; e < n_rcr; e++) {
        int u = rcr_u[e], v = rcr_v[e];
        if (net[u].is_rail || net[v].is_rail)
            continue;
        int ru = msd_uf_find(uf_p, u);
        int rv = msd_uf_find(uf_p, v);
        if (ru != rv)
            uf_p[rv] = ru;
    }

    int *c_ndac = TMALLOC(int, nnet + 1);
    int *c_dac = TMALLOC(int, nnet + 1);
    int *c_nadc = TMALLOC(int, nnet + 1);
    int *c_hext = TMALLOC(int, nnet + 1);
    int *c_rail_r = TMALLOC(int, nnet + 1);
    int *c_nvsrc = TMALLOC(int, nnet + 1);
    int *c_vsrc_ni = TMALLOC(int, nnet + 1);
    int *c_nref = TMALLOC(int, nnet + 1);
    int *c_ref_ni = TMALLOC(int, nnet + 1);
    int *c_other_ref = TMALLOC(int, nnet + 1);
    unsigned char *c_collapse = TMALLOC(unsigned char, nnet + 1);
    double *c_rsum = TMALLOC(double, nnet + 1);
    double *c_cpf = TMALLOC(double, nnet + 1);

    for (int ni = 0; ni < nnet; ni++) {
        c_ndac[ni] = 0;
        c_dac[ni] = -1;
        c_nadc[ni] = 0;
        c_hext[ni] = 0;
        c_rail_r[ni] = 0;
        c_nvsrc[ni] = 0;
        c_vsrc_ni[ni] = -1;
        c_nref[ni] = 0;
        c_ref_ni[ni] = -1;
        c_other_ref[ni] = 0;
        c_collapse[ni] = 0;
        c_rsum[ni] = 0.0;
        c_cpf[ni] = 0.0;
    }
    for (int e = 0; e < n_rcr; e++) {
        int u = rcr_u[e], v = rcr_v[e];
        if (net[u].is_rail && !net[v].is_rail) {
            c_rail_r[msd_uf_find(uf_p, v)] = 1;
        } else if (net[v].is_rail && !net[u].is_rail) {
            c_rail_r[msd_uf_find(uf_p, u)] = 1;
        } else if (!net[u].is_rail && !net[v].is_rail) {
            c_rsum[msd_uf_find(uf_p, u)] += rcr[e].val;
        }
    }
    /* Non-rail passive C connected to an unrecognized/hard-ext net blocks R-collapse */
    for (int e = 0; e < n_rcc; e++) {
        int iu = msd_map_get(&netmap, rcc[e].n1, strlen(rcc[e].n1));
        int iv = msd_map_get(&netmap, rcc[e].n2, strlen(rcc[e].n2));
        int u_rail = ((rcc[e].n1[0] == '0' && rcc[e].n1[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n1, strlen(rcc[e].n1)) >= 0);
        int v_rail = ((rcc[e].n2[0] == '0' && rcc[e].n2[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n2, strlen(rcc[e].n2)) >= 0);
        if (iu < 0 && !u_rail && msd_map_get(&ext, rcc[e].n1, strlen(rcc[e].n1)) >= 0 && iv >= 0 && !net[iv].is_rail)
            c_hext[msd_uf_find(uf_p, iv)] = 1;
        if (iv < 0 && !v_rail && msd_map_get(&ext, rcc[e].n2, strlen(rcc[e].n2)) >= 0 && iu >= 0 && !net[iu].is_rail)
            c_hext[msd_uf_find(uf_p, iu)] = 1;
    }

    for (int ni = 0; ni < nnet; ni++) {
        if (net[ni].is_rail)
            continue;
        int r = msd_uf_find(uf_p, ni);
        c_ndac[r] += net[ni].ndac;
        if (net[ni].dac >= 0)
            c_dac[r] = net[ni].dac;
        c_nadc[r] += net[ni].nadc;
        if (net[ni].hard_ext)
            c_hext[r] = 1;
        if (net[ni].is_vsrc) {
            c_nvsrc[r]++;
            c_vsrc_ni[r] = ni;
        }
        if (net[ni].ref) {
            c_nref[r]++;
            c_ref_ni[r] = ni;
            if (!net[ni].is_vsrc)
                c_other_ref[r]++;
        }
    }

    for (int ni = 0; ni < nnet; ni++) {
        if (net[ni].is_rail || uf_p[ni] != ni)
            continue;
        if (c_ndac[ni] == 1 && !c_hext[ni] && !c_rail_r[ni] && c_nvsrc[ni] == 0 && c_nref[ni] <= 1) {
            /* Type 1: purely digital gate-driven net or SPEF RC tree */
            c_collapse[ni] = 1;
        } else if (c_ndac[ni] == 0 && c_nadc[ni] >= 1 && !c_hext[ni] && !c_rail_r[ni] &&
                   c_nvsrc[ni] == 1 && c_other_ref[ni] == 0) {
            /* Type 2: primary digital clock/reset Vsource SPEF RC tree */
            c_collapse[ni] = 2;
        }
    }

    /* Accumulate SPEF wire capacitance into Type-1 digital drivers & delete digital-only R/C */
    for (int e = 0; e < n_rcr; e++) {
        int u = rcr_u[e], v = rcr_v[e];
        if (!net[u].is_rail && !net[v].is_rail) {
            int r = msd_uf_find(uf_p, u);
            if (c_collapse[r] > 0 && rcr[e].card->line)
                rcr[e].card->line[0] = '*';
        }
    }
    for (int e = 0; e < n_rcc; e++) {
        int iu = msd_map_get(&netmap, rcc[e].n1, strlen(rcc[e].n1));
        int iv = msd_map_get(&netmap, rcc[e].n2, strlen(rcc[e].n2));
        int u_rail = (iu >= 0) ? net[iu].is_rail :
                     ((rcc[e].n1[0] == '0' && rcc[e].n1[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n1, strlen(rcc[e].n1)) >= 0);
        int v_rail = (iv >= 0) ? net[iv].is_rail :
                     ((rcc[e].n2[0] == '0' && rcc[e].n2[1] == '\0') ||
                      msd_map_get(&vmap, rcc[e].n2, strlen(rcc[e].n2)) >= 0);
        int ru = (iu >= 0 && !u_rail) ? msd_uf_find(uf_p, iu) : -1;
        int rv = (iv >= 0 && !v_rail) ? msd_uf_find(uf_p, iv) : -1;
        double cpf = rcc[e].val * 1.0e12;
        if (ru >= 0 && c_collapse[ru] == 1)
            c_cpf[ru] += cpf;
        if (rv >= 0 && rv != ru && c_collapse[rv] == 1)
            c_cpf[rv] += cpf;
        int u_dig = u_rail || (ru >= 0 && c_collapse[ru] > 0);
        int v_dig = v_rail || (rv >= 0 && c_collapse[rv] > 0);
        if (u_dig && v_dig && rcc[e].card->line)
            rcc[e].card->line[0] = '*';
    }

    /* ---- fuse purely digital nets and collapsed SPEF RC components ---- */
    MsdMap alias;
    msd_map_init(&alias, (size_t)nmc + 16);
    char **alias_tgt = TMALLOC(char *, nmc + 16);
    int nalias = 0;
    int nfused = 0;

    int *c_master_adc = TMALLOC(int, nnet + 1);
    for (int ni = 0; ni < nnet; ni++)
        c_master_adc[ni] = -1;

    for (int ni = 0; ni < nnet; ni++) {
        MsdNet *N = &net[ni];
        if (N->is_rail) {
            /* Pin tied directly to VDD/VSS/0: keep 1 master adc_bridge per rail */
            if (N->ndac == 0 && N->nadc > 1) {
                int k0 = N->adc_head;
                const char *d0 = mc[k0].tok[5];
                for (int k = mc[k0].next_on_net; k >= 0; k = mc[k].next_on_net) {
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
            }
            continue;
        }
        int r = msd_uf_find(uf_p, ni);
        if (c_collapse[r] == 1) {
            MsdCard *D = &mc[c_dac[r]];
            const char *d0 = D->tok[2];
            for (int k = N->adc_head; k >= 0; k = mc[k].next_on_net) {
                alias_tgt[nalias] = copy(d0);
                msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                mc[k].del = 1;
            }
            for (int k = N->cap_head; k >= 0; k = mc[k].next_on_net) {
                if (inst[mc[k].inst].lib < 0)
                    c_cpf[r] += 0.0012; /* antenna protection diode capacitance */
                mc[k].del = 1;
            }
        } else if (c_collapse[r] == 2) {
            for (int k = N->adc_head; k >= 0; k = mc[k].next_on_net) {
                if (c_master_adc[r] < 0) {
                    c_master_adc[r] = k;
                    /* Retarget master adc_bridge directly onto the root Vsource net */
                    const char *vnet = net[c_vsrc_ni[r]].name;
                    tfree(mc[k].tok[2]);
                    mc[k].tok[2] = copy(vnet);
                } else {
                    const char *d0 = mc[c_master_adc[r]].tok[5];
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
            }
            for (int k = N->cap_head; k >= 0; k = mc[k].next_on_net)
                mc[k].del = 1;
        } else {
            /* Non-collapsed analog/mixed net: still fuse local single-net bridges */
            if (N->ndac == 0 && N->nadc > 1) {
                int k0 = N->adc_head;
                const char *d0 = mc[k0].tok[5];
                for (int k = mc[k0].next_on_net; k >= 0; k = mc[k].next_on_net) {
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
            } else if (N->ndac == 1) {
                MsdCard *D = &mc[N->dac];
                const char *d0 = D->tok[2];
                for (int k = N->adc_head; k >= 0; k = mc[k].next_on_net) {
                    alias_tgt[nalias] = copy(d0);
                    msd_map_set(&alias, mc[k].tok[5], strlen(mc[k].tok[5]), nalias++);
                    mc[k].del = 1;
                }
                for (int k = N->cap_head; k >= 0; k = mc[k].next_on_net)
                    mc[k].del = 1;
            }
        }
    }

    for (int r = 0; r < nnet; r++) {
        if (net[r].is_rail || uf_p[r] != r || c_collapse[r] != 1)
            continue;
        MsdCard *D = &mc[c_dac[r]];
        if (c_nref[r] == 0) {
            D->del = 1;
            nfused++;
        } else if (c_ref_ni[r] >= 0) {
            /* Retarget kept dac_bridge directly to the .save-referenced output net */
            const char *rnet = net[c_ref_ni[r]].name;
            tfree(D->tok[5]);
            D->tok[5] = copy(rnet);
        }
    }

    /* ---- digital node table for timing ---- */
    MsdMap dmap;
    msd_map_init(&dmap, (size_t)ninst * 4 + 16);
    MsdDNode *dn = TMALLOC(MsdDNode, ninst * 3 + 16);
    int ndn = 0;
    char nbuf[1024];
    for (int i = 0; i < ninst; i++) {
        MsdInst *I = &inst[i];
        if (I->lib < 0)
            continue;
        const MsdLibCell *lc = &msd_lib_cells[I->lib];
        for (int j = 0; j < lc->nout; j++) {
            snprintf(nbuf, sizeof(nbuf), "%s.__msdq%d", I->key, j);
            int di = msd_map_put(&dmap, nbuf, strlen(nbuf), ndn);
            if (di == ndn) {
                MsdDNode *X = &dn[ndn++];
                X->drv_inst = i;
                X->drv_out = j;
                X->load_pf = 0.001;  /* local wire */
                X->wire_d_ns = 0.0;
                X->slew_ns = 0.3 * 1.8 / I->vdd;
                X->fanout = 0;
                X->has_dac = (I->dac[j] >= 0 && !mc[I->dac[j]].del);
                if (I->dac[j] >= 0) {
                    const char *an = mc[I->dac[j]].tok[5];
                    int ni = msd_map_get(&netmap, an, strlen(an));
                    if (ni >= 0 && !net[ni].is_rail) {
                        int r = msd_uf_find(uf_p, ni);
                        if (c_collapse[r] == 1) {
                            X->load_pf += c_cpf[r];
                            double r_eff = c_rsum[r] / (double)(c_nadc[r] + c_nref[r] + 1);
                            X->wire_d_ns = 0.69 * r_eff * c_cpf[r] * 1.0e-3; /* Ohm * pF -> ns */
                        } else if (X->has_dac) {
                            X->load_pf += 0.005;
                        }
                    } else if (X->has_dac) {
                        X->load_pf += 0.005;
                    }
                }
            }
        }
    }
    for (int i = 0; i < ninst; i++) {
        MsdInst *I = &inst[i];
        if (I->lib < 0)
            continue;
        const MsdLibCell *lc = &msd_lib_cells[I->lib];
        for (int k = 0; k < lc->nin; k++) {
            snprintf(nbuf, sizeof(nbuf), "%s.__msdd%d", I->key, k);
            const char *r = msd_resolve(&alias, alias_tgt, nbuf);
            int di = msd_map_get(&dmap, r, strlen(r));
            if (di >= 0) {
                dn[di].load_pf += msd_lib_pool[lc->cap_off + k] + 0.0005;
                dn[di].fanout++;
            }
        }
    }

    /* ---- timing (2 passes for slew propagation) ---- */
    double *rise = TMALLOC(double, ninst * 4 + 4);
    double *fall = TMALLOC(double, ninst * 4 + 4);
    double *base = TMALLOC(double, ninst * 4 + 4);
    double *aux1 = TMALLOC(double, ninst * 4 + 4);
    double *aux2 = TMALLOC(double, ninst * 4 + 4);
    double *trise = TMALLOC(double, ninst * 2 + 4);
    double *tfall = TMALLOC(double, ninst * 2 + 4);
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < ninst; i++) {
            MsdInst *I = &inst[i];
            if (I->lib < 0)
                continue;
            const MsdLibCell *lc = &msd_lib_cells[I->lib];
            double s_in = 0.0;
            int s_cnt = 0;
            for (int k = 0; k < lc->nin; k++) {
                snprintf(nbuf, sizeof(nbuf), "%s.__msdd%d", I->key, k);
                const char *r = msd_resolve(&alias, alias_tgt, nbuf);
                int di = msd_map_get(&dmap, r, strlen(r));
                s_in += (di >= 0) ? dn[di].slew_ns : 0.3 * 1.8 / I->vdd;
                s_cnt++;
            }
            if (s_cnt)
                s_in /= s_cnt;
            else
                s_in = 0.1;
            for (int j = 0; j < lc->nout; j++) {
                snprintf(nbuf, sizeof(nbuf), "%s.__msdq%d", I->key, j);
                int di = msd_map_get(&dmap, nbuf, strlen(nbuf));
                double cl = (di >= 0) ? dn[di].load_pf : 0.005;
                double wd = (di >= 0) ? dn[di].wire_d_ns : 0.0;
                double dr = 0.1, df = 0.1, tr = 0.1, tf = 0.1, t_dummy;
                int idx = i * 2 + j;
                if (lc->kind == 0 || lc->kind == 3) {
                    if (!msd_lib_arc(lc, j, 0, 0, I->vdd, s_in, cl, &dr, &tr))
                        dr = 0.05, tr = 0.1;
                    if (!msd_lib_arc(lc, j, 0, 1, I->vdd, s_in, cl, &df, &tf))
                        df = dr, tf = tr;
                    rise[idx] = dr + wd;
                    fall[idx] = df + wd;
                } else {
                    /* Liberty arcs refer to the Q pin.  d_dff/d_dlatch add rise_delay /
                     * fall_delay according to the direction of the port actually used
                     * (out or Nout), so the Q-pin rise/fall values map directly. */
                    double rc = 1.0, fc = 1.0, fr = 0.0, rp = 0.0;
                    msd_lib_arc(lc, 0, 1, 0, I->vdd, s_in, cl, &rc, &tr);
                    msd_lib_arc(lc, 0, 1, 1, I->vdd, s_in, cl, &fc, &tf);
                    /* clear forces the state to 0: Q falls (or rises for an IQN output) */
                    int clr_edge = lc->seq_oinv ? 0 : 1;
                    int pre_edge = lc->seq_oinv ? 1 : 0;
                    int has_r = msd_lib_arc(lc, 0, 2, clr_edge, I->vdd, s_in, cl, &fr, &t_dummy);
                    int has_p = msd_lib_arc(lc, 0, 3, pre_edge, I->vdd, s_in, cl, &rp, &t_dummy);
                    if (lc->kind == 1) {
                        double b0 = 0.5 * (rc < fc ? rc : fc);
                        base[i * 2] = b0 + wd;                    /* clk_delay */
                        rise[idx] = rc - b0;
                        fall[idx] = fc - b0;
                        aux1[i * 2] = (has_r ? fr - (clr_edge ? fall[idx] : rise[idx]) : 0.1) + wd; /* reset_delay */
                        aux2[i * 2] = (has_p ? rp - (pre_edge ? fall[idx] : rise[idx]) : 0.1) + wd; /* set_delay */
                    } else {
                        double dd = 0.5, td;
                        double dr2 = 0.5, df2 = 0.5;
                        if (msd_lib_arc(lc, 0, 0, 0, I->vdd, s_in, cl, &dr2, &td) &&
                            msd_lib_arc(lc, 0, 0, 1, I->vdd, s_in, cl, &df2, &td))
                            dd = 0.5 * (dr2 + df2);
                        base[i * 2] = dd;                         /* data_delay */
                        aux2[i * 2 + 1] = 0.5 * (rc + fc);        /* enable_delay */
                        rise[idx] = 1.0e-3;
                        fall[idx] = 1.0e-3;
                        aux1[i * 2] = has_r ? fr : 0.1;
                        aux2[i * 2] = has_p ? rp : 0.1;
                    }
                }
                /* Center dac_bridge linear ramp 50%-crossing on the 50%-to-50% gate delay */
                if (di >= 0 && dn[di].has_dac) {
                    if (lc->kind == 0) {
                        rise[idx] -= 0.5 * tr;
                        fall[idx] -= 0.5 * tf;
                        if (rise[idx] < 1.0e-3) rise[idx] = 1.0e-3;
                        if (fall[idx] < 1.0e-3) fall[idx] = 1.0e-3;
                    } else if (lc->kind == 1) {
                        double c_sub = 0.5 * (tr < tf ? tr : tf);
                        if (base[i * 2] > c_sub + 1.0e-3)
                            base[i * 2] -= c_sub;
                    }
                }
                trise[idx] = tr;
                tfall[idx] = tf;
                if (di >= 0)
                    dn[di].slew_ns = 0.5 * (tr + tf);
            }
        }
    }

    /* ---- model emission (5 ps quantization for compact model table) ---- */
    msd_init_linenum(deck_head);
    MsdMap models;
    msd_map_init(&models, (size_t)ninst + 64);
    int nmodels = 0;
    struct card *mat = deck_head;
    char key[512], tbuf[80];
#define MSD_PS(x)  ((long)((((long)lround((x) * 1000.0)) <= 3) ? 1L : ((((long)lround((x) * 1000.0) + 2L) / 5L) * 5L)))
#define MSD_MODEL(...) (snprintf(key, sizeof(key), __VA_ARGS__), msd_model_id(&models, &nmodels, key))

    int nadc_left = 0, ndac_left = 0, ngates = 0;
    for (int k = 0; k < nmc; k++) {
        MsdCard *K = &mc[k];
        if (K->del)
            continue;
        if (K->role == 'c')
            continue;
        MsdInst *I = &inst[K->inst];
        const MsdLibCell *lc = (I->lib >= 0) ? &msd_lib_cells[I->lib] : NULL;
        char mname[64];
        int mid = -1;
        char *mline = NULL;
        double vdd = I->vdd, vss = I->vss;
        if (K->role == 'i') {
            double span = vdd - vss;
            double th_lo = vss + 0.48 * span;
            double th_hi = vss + 0.52 * span;
            if (th_hi <= th_lo) {
                th_lo = 0.5 * (vdd + vss) - 0.02;
                th_hi = 0.5 * (vdd + vss) + 0.02;
            }
            mid = MSD_MODEL("adc|%.4g|%.4g", th_lo, th_hi);
            if (mid < 0) {
                mid = -1 - mid;
                mline = tprintf(".model __msdm%d adc_bridge(in_low=%.6g in_high=%.6g rise_delay=1e-12 fall_delay=1e-12)", mid, th_lo, th_hi);
            }
            nadc_left++;
        } else if (K->role == 'o') {
            int idx = K->inst * 2 + (K->ridx & 1);
            long trp = MSD_PS(trise[idx]), tfp = MSD_PS(tfall[idx]);
            if (trp < 1) trp = 1;
            if (tfp < 1) tfp = 1;
            mid = MSD_MODEL("dac|%.4g|%.4g|%ld|%ld", vdd, vss, trp, tfp);
            if (mid < 0) {
                mid = -1 - mid;
                mline = tprintf(".model __msdm%d dac_bridge(out_low=%.6g out_high=%.6g out_undef=%.6g input_load=1e-15 t_rise=%ldp t_fall=%ldp)",
                                mid, vss, vdd, 0.5 * (vdd + vss), trp, tfp);
            }
            ndac_left++;
        } else if (K->role == 'g' && lc) {
            int j = K->ridx & 1;
            int idx = K->inst * 2 + j;
            long rp = MSD_PS(rise[idx]), fp = MSD_PS(fall[idx]);
            if (rp < 1) rp = 1;
            if (fp < 1) fp = 1;
            if (lc->kind == 0) {
                msd_tt_string(lc->tt[j], lc->nin, tbuf);
                mid = MSD_MODEL("lut|%s|%ld|%ld", tbuf, rp, fp);
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d d_lut(rise_delay=%ldp fall_delay=%ldp input_load=1e-15 table_values=\"%s\")",
                                    mid, rp, fp, tbuf);
                }
            } else if (lc->kind == 3) {
                mid = MSD_MODEL("const|%d", (int)(lc->tt[0] & 1ULL));
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d %s(load=1e-15)", mid, (lc->tt[0] & 1ULL) ? "d_pullup" : "d_pulldown");
                }
            } else if (lc->kind == 1) {
                long cp = MSD_PS(base[K->inst * 2]);
                long rsp = MSD_PS(aux1[K->inst * 2]);
                long stp = MSD_PS(aux2[K->inst * 2]);
                if (cp < 1) cp = 1;
                if (rsp < 1) rsp = 1;
                if (stp < 1) stp = 1;
                mid = MSD_MODEL("ff|%ld|%ld|%ld|%ld|%ld", cp, rsp, stp, rp, fp);
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d d_dff(clk_delay=%ldp set_delay=%ldp reset_delay=%ldp rise_delay=%ldp fall_delay=%ldp ic=0 "
                                    "data_load=1e-15 clk_load=1e-15 set_load=1e-15 reset_load=1e-15)",
                                    mid, cp, stp, rsp, rp, fp);
                }
            } else {
                long ddp = MSD_PS(base[K->inst * 2]);
                long edp = MSD_PS(aux2[K->inst * 2 + 1]);
                long rsp = MSD_PS(aux1[K->inst * 2]);
                long stp = MSD_PS(aux2[K->inst * 2]);
                if (ddp < 1) ddp = 1;
                if (edp < 1) edp = 1;
                if (rsp < 1) rsp = 1;
                if (stp < 1) stp = 1;
                mid = MSD_MODEL("lat|%ld|%ld|%ld|%ld", ddp, edp, rsp, stp);
                if (mid < 0) {
                    mid = -1 - mid;
                    mline = tprintf(".model __msdm%d d_dlatch(data_delay=%ldp enable_delay=%ldp set_delay=%ldp reset_delay=%ldp rise_delay=1p fall_delay=1p ic=0 "
                                    "data_load=1e-15 enable_load=1e-15 set_load=1e-15 reset_load=1e-15)",
                                    mid, ddp, edp, stp, rsp);
                }
            }
            ngates++;
        } else if (K->role == 'h') {
            /* helper LUTs keep their 1 ps placeholder models */
            mid = -2;
        }
        if (mline)
            mat = msd_add(mat, mline, deck_head);
        if (mid >= 0)
            snprintf(mname, sizeof(mname), "__msdm%d", mid);
        else
            mname[0] = '\0';

        /* rebuild the card line: alias digital nodes, replace model */
        size_t cap = 64;
        for (int t = 0; t < K->ntok; t++)
            cap += strlen(K->tok[t]) + 2;
        for (int t = 0; t < K->ntok; t++) {
            int a = msd_map_get(&alias, K->tok[t], strlen(K->tok[t]));
            if (a >= 0)
                cap += strlen(alias_tgt[a]) + 2;
        }
        char *nl = TMALLOC(char, cap + 64);
        size_t pos = 0;
        for (int t = 0; t < K->ntok; t++) {
            const char *s = K->tok[t];
            if (t == K->ntok - 1 && mname[0])
                s = mname;
            else if (t > 0) {
                int a = msd_map_get(&alias, s, strlen(s));
                if (a >= 0)
                    s = alias_tgt[a];
            }
            size_t sl = strlen(s);
            if (t) nl[pos++] = ' ';
            memcpy(nl + pos, s, sl);
            pos += sl;
        }
        nl[pos] = '\0';
        tfree(K->card->line);
        K->card->line = nl;
    }

    /* delete fused bridges, pin caps of fused nets and supply markers */
    int ndel = 0;
    for (int k = 0; k < nmc; k++) {
        if (mc[k].del && mc[k].card->line) {
            mc[k].card->line[0] = '*';
            ndel++;
        }
    }

    printf("Note: exp_fast mixed-signal partitioner: %d cell instances, %d digital nets fused, "
           "%d A/D (adc_bridge) + %d D/A (dac_bridge) boundary bridges, %d timing models\n",
           ninst, nfused, nadc_left, ndac_left, nmodels);

    /* ---- cleanup ---- */
    for (int k = 0; k < nmc; k++)
        for (int t = 0; t < mc[k].ntok; t++)
            tfree(mc[k].tok[t]);
    tfree(mc);
    for (int i = 0; i < ninst; i++)
        tfree(inst[i].key);
    tfree(inst);
    for (int a = 0; a < nalias; a++)
        tfree(alias_tgt[a]);
    tfree(alias_tgt);
    for (int ni = 0; ni < nnet; ni++)
        tfree(net[ni].name);
    tfree(net);
    for (int e = 0; e < n_rcr; e++) {
        tfree(rcr[e].n1);
        tfree(rcr[e].n2);
    }
    tfree(rcr);
    for (int e = 0; e < n_rcc; e++) {
        tfree(rcc[e].n1);
        tfree(rcc[e].n2);
    }
    tfree(rcc);
    tfree(rcr_u);
    tfree(rcr_v);
    tfree(uf_p);
    tfree(c_ndac);
    tfree(c_dac);
    tfree(c_nadc);
    tfree(c_hext);
    tfree(c_rail_r);
    tfree(c_nvsrc);
    tfree(c_vsrc_ni);
    tfree(c_nref);
    tfree(c_ref_ni);
    tfree(c_other_ref);
    tfree(c_collapse);
    tfree(c_rsum);
    tfree(c_cpf);
    tfree(c_master_adc);
    tfree(dn);
    tfree(rise);
    tfree(fall);
    tfree(base);
    tfree(aux1);
    tfree(aux2);
    tfree(trise);
    tfree(tfall);
    tfree(vdc);
    msd_map_free(&ext);
    msd_map_free(&vsrc_sig);
    msd_map_free(&extref);
    msd_map_free(&instmap);
    msd_map_free(&vmap);
    msd_map_free(&netmap);
    msd_map_free(&alias);
    msd_map_free(&dmap);
    msd_map_free(&models);
    (void)ndel;
    (void)ngates;
#undef MSD_MODEL
#undef MSD_PS
}
