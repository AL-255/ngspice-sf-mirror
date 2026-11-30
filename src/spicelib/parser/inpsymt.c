/**********
Copyright 1990 Regents of the University of California.  All rights reserved.
Author: 1985 Wayne A. Christopher, U. C. Berkeley CAD Group
**********/

/*
 * Stuff for the terminal and node symbol tables.
 * Defined: INPtabInit, INPinsert, INPtermInsert, INPtabEnd
 */
/* MW. Special INPinsertNofree for routines from spiceif.c and outif.c */

#include "ngspice/ngspice.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "ngspice/ifsim.h"
#include "ngspice/iferrmsg.h"
#include "ngspice/inpdefs.h"
#include "ngspice/cpstd.h"
#include "ngspice/fteext.h"
#include "inpxx.h"

static inline uint32_t hash_str(const char *name, uint32_t *out_len)
{
    uint32_t h = 5381;
    const unsigned char *s = (const unsigned char *) name;
    uint32_t len = 0;
    while (*s) {
        h = (h * 33) ^ (*s++);
        len++;
    }
    if (out_len)
        *out_len = len;
    return h;
}

static inline uint32_t hash_slice(const char *s, size_t len)
{
    uint32_t h = 5381;
    const unsigned char *p = (const unsigned char *) s;
    for (size_t i = 0; i < len; i++) {
        h = (h * 33) ^ (p[i]);
    }
    return h;
}

static inline int next_pow2(int v)
{
    if (v < 1024)
        v = 1024;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v++;
    return v;
}

static int hash(char *name, int tsize)
{
    uint32_t len;
    uint32_t h = hash_str(name, &len);
    if ((tsize & (tsize - 1)) == 0)
        return (int) (h & (unsigned)(tsize - 1));
    return (int) (h % (unsigned) tsize);
}

/* Initialize the symbol tables. */

INPtables *INPtabInit(int numlines)
{
    INPtables *tab;
    int sym_cap = next_pow2(numlines + 1);
    int term_cap = next_pow2(numlines * 2 + 1);

    tab = TMALLOC(INPtables, 1);
    tab->INPsymtab = TMALLOC(struct INPtab *, sym_cap);
    ZERO(tab->INPsymtab, sym_cap * sizeof(struct INPtab *));
    tab->INPtermsymtab = TMALLOC(struct INPnTab *, term_cap);
    ZERO(tab->INPtermsymtab, term_cap * sizeof(struct INPnTab *));
    tab->INPsize = sym_cap;
    tab->INPtermsize = term_cap;
    tab->INPsizemask = sym_cap - 1;
    tab->INPtermsizemask = term_cap - 1;
    return (tab);
}

/* insert 'token' into the terminal symbol table */
/* create a NEW NODE and return a pointer to it in *node */

int INPtermInsert(CKTcircuit *ckt, char **token, INPtables * tab, CKTnode **node)
{
    int key;
    int error;
    struct INPnTab *t;
    uint32_t len;
    uint32_t h = hash_str(*token, &len);

    key = (tab->INPtermsizemask > 0) ? (int)(h & (uint32_t)tab->INPtermsizemask)
                                     : (int)(h % (uint32_t)tab->INPtermsize);
    for (t = tab->INPtermsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == len && !memcmp(*token, t->t_ent, len)) {
            FREE(*token);
            *token = t->t_ent;
            if (node)
                *node = t->t_node;
            return (E_EXISTS);
        }
    }
    t = TMALLOC(struct INPnTab, 1);
    if (t == NULL)
        return (E_NOMEM);
    ZERO(t, struct INPnTab);
    error = ft_sim->newNode (ckt, &(t->t_node), *token);
    if (error) {
        FREE(t);
        return (error);
    }
    if (node)
        *node = t->t_node;
    t->t_ent = *token;
    t->t_hash = h;
    t->t_len = len;
    t->t_next = tab->INPtermsymtab[key];
    tab->INPtermsymtab[key] = t;
    return (OK);
}

/* insert zero-allocation slice into terminal symbol table */
int INPtermInsertSlice(CKTcircuit *ckt, const char *token, size_t len, INPtables *tab, CKTnode **node, char **out_name)
{
    uint32_t h = hash_slice(token, len);
    int key = (tab->INPtermsizemask > 0) ? (int)(h & (uint32_t)tab->INPtermsizemask)
                                         : (int)(h % (uint32_t)tab->INPtermsize);
    struct INPnTab *t;
    int error;

    for (t = tab->INPtermsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == (uint32_t)len && !memcmp(token, t->t_ent, len)) {
            if (out_name)
                *out_name = t->t_ent;
            if (node)
                *node = t->t_node;
            return (E_EXISTS);
        }
    }

    char *new_str = TMALLOC(char, len + 1);
    if (!new_str)
        return (E_NOMEM);
    memcpy(new_str, token, len);
    new_str[len] = '\0';

    t = TMALLOC(struct INPnTab, 1);
    if (t == NULL) {
        FREE(new_str);
        return (E_NOMEM);
    }
    ZERO(t, struct INPnTab);
    error = ft_sim->newNode(ckt, &(t->t_node), new_str);
    if (error) {
        FREE(new_str);
        FREE(t);
        return (error);
    }
    if (node)
        *node = t->t_node;
    if (out_name)
        *out_name = new_str;
    t->t_ent = new_str;
    t->t_hash = h;
    t->t_len = (uint32_t)len;
    t->t_next = tab->INPtermsymtab[key];
    tab->INPtermsymtab[key] = t;
    return (OK);
}

/* insert 'token' into the terminal symbol table */
/* USE node as the node pointer */

int INPmkTerm(CKTcircuit *ckt, char **token, INPtables * tab, CKTnode **node)
{
    int key;
    struct INPnTab *t;
    uint32_t len;
    uint32_t h = hash_str(*token, &len);

    NG_IGNORE(ckt);

    key = (tab->INPtermsizemask > 0) ? (int)(h & (uint32_t)tab->INPtermsizemask)
                                     : (int)(h % (uint32_t)tab->INPtermsize);
    for (t = tab->INPtermsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == len && !memcmp(*token, t->t_ent, len)) {
            FREE(*token);
            *token = t->t_ent;
            if (node)
                *node = t->t_node;
            return (E_EXISTS);
        }
    }
    t = TMALLOC(struct INPnTab, 1);
    if (t == NULL)
        return (E_NOMEM);
    ZERO(t, struct INPnTab);
    t->t_node = *node;
    t->t_ent = *token;
    t->t_hash = h;
    t->t_len = len;
    t->t_next = tab->INPtermsymtab[key];
    tab->INPtermsymtab[key] = t;
    return (OK);
}

/* insert 'token' into the terminal symbol table as a name for ground*/

int INPgndInsert(CKTcircuit *ckt, char **token, INPtables * tab, CKTnode **node)
{
    int key;
    int error;
    struct INPnTab *t;
    uint32_t len;
    uint32_t h = hash_str(*token, &len);

    key = (tab->INPtermsizemask > 0) ? (int)(h & (uint32_t)tab->INPtermsizemask)
                                     : (int)(h % (uint32_t)tab->INPtermsize);
    for (t = tab->INPtermsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == len && !memcmp(*token, t->t_ent, len)) {
            FREE(*token);
            *token = t->t_ent;
            if (node)
                *node = t->t_node;
            return (E_EXISTS);
        }
    }
    t = TMALLOC(struct INPnTab, 1);
    if (t == NULL)
        return (E_NOMEM);
    ZERO(t, struct INPnTab);
    error = ft_sim->groundNode (ckt, &(t->t_node), *token);
    if (error) {
        FREE(t);
        return (error);
    }
    if (node)
        *node = t->t_node;
    t->t_ent = *token;
    t->t_hash = h;
    t->t_len = len;
    t->t_next = tab->INPtermsymtab[key];
    tab->INPtermsymtab[key] = t;
    return (OK);
}

/* retrieve 'token' from the symbol table */

int INPretrieve(char **token, INPtables * tab)
{
    struct INPtab *t;
    int key;
    uint32_t len;
    uint32_t h = hash_str(*token, &len);

    key = (tab->INPsizemask > 0) ? (int)(h & (uint32_t)tab->INPsizemask)
                                 : (int)(h % (uint32_t)tab->INPsize);
    for (t = tab->INPsymtab[key]; t; t = t->t_next)
        if (t->t_hash == h && t->t_len == len && !memcmp(*token, t->t_ent, len)) {
            *token = t->t_ent;
            return (OK);
        }
    return (E_BADPARM);
}


/* insert 'token' into the symbol table */

int INPinsert(char **token, INPtables * tab)
{
    struct INPtab *t;
    int key;
    uint32_t len;
    uint32_t h = hash_str(*token, &len);

    key = (tab->INPsizemask > 0) ? (int)(h & (uint32_t)tab->INPsizemask)
                                 : (int)(h % (uint32_t)tab->INPsize);
    for (t = tab->INPsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == len && !memcmp(*token, t->t_ent, len)) {
            FREE(*token);
            *token = t->t_ent;
            return (E_EXISTS);
        }
    }
    t = TMALLOC(struct INPtab, 1);
    if (t == NULL)
        return (E_NOMEM);
    ZERO(t, struct INPtab);
    t->t_ent = *token;
    t->t_hash = h;
    t->t_len = len;
    t->t_next = tab->INPsymtab[key];
    tab->INPsymtab[key] = t;
    return (OK);
}

/* insert slice into symbol table with zero allocation if exists */
int INPinsertSlice(const char *token, size_t len, INPtables *tab, char **out_name)
{
    uint32_t h = hash_slice(token, len);
    int key = (tab->INPsizemask > 0) ? (int)(h & (uint32_t)tab->INPsizemask)
                                 : (int)(h % (uint32_t)tab->INPsize);
    struct INPtab *t;

    for (t = tab->INPsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == (uint32_t)len && !memcmp(token, t->t_ent, len)) {
            if (out_name)
                *out_name = t->t_ent;
            return (E_EXISTS);
        }
    }

    char *new_str = TMALLOC(char, len + 1);
    if (!new_str)
        return (E_NOMEM);
    memcpy(new_str, token, len);
    new_str[len] = '\0';

    t = TMALLOC(struct INPtab, 1);
    if (t == NULL) {
        FREE(new_str);
        return (E_NOMEM);
    }
    ZERO(t, struct INPtab);
    t->t_ent = new_str;
    t->t_hash = h;
    t->t_len = (uint32_t)len;
    t->t_next = tab->INPsymtab[key];
    tab->INPsymtab[key] = t;
    if (out_name)
        *out_name = new_str;
    return (OK);
}

/* MW. insert 'token' into the symbol table but no free() token pointer.
*	Calling routine should take care for this */

int INPinsertNofree(char **token, INPtables * tab)
{
    struct INPtab *t;
    int key;
    uint32_t len;
    uint32_t h = hash_str(*token, &len);

    key = (tab->INPsizemask > 0) ? (int)(h & (uint32_t)tab->INPsizemask)
                                 : (int)(h % (uint32_t)tab->INPsize);
    for (t = tab->INPsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == len && !memcmp(*token, t->t_ent, len)) {
            /* MW. We can't touch memory pointed by token now */
            *token = t->t_ent;
            return (E_EXISTS);
        }
    }
    t = TMALLOC(struct INPtab, 1);
    if (t == NULL)
        return (E_NOMEM);
    ZERO(t, struct INPtab);
    t->t_ent = *token;
    t->t_hash = h;
    t->t_len = len;
    t->t_next = tab->INPsymtab[key];
    tab->INPsymtab[key] = t;
    return (OK);
}

/* remove 'token' from the symbol table */
int INPremove(char *token, INPtables * tab)
{
    struct INPtab *t, **prevp;
    int key;
    uint32_t len;
    uint32_t h = hash_str(token, &len);

    key = (tab->INPsizemask > 0) ? (int)(h & (uint32_t)tab->INPsizemask)
                                 : (int)(h % (uint32_t)tab->INPsize);
    prevp = &tab->INPsymtab[key];
    for (t = *prevp; t && token != t->t_ent; t = t->t_next)
        prevp = &t->t_next;
    if (!t)
        return OK;

    *prevp = t->t_next;
    tfree(t->t_ent);
    tfree(t);

    return OK;
}

/* remove 'token' from the symbol table */
int INPremTerm(char *token, INPtables * tab)
{
    struct INPnTab *t, **prevp;
    int key;
    uint32_t len;
    uint32_t h = hash_str(token, &len);

    key = (tab->INPtermsizemask > 0) ? (int)(h & (uint32_t)tab->INPtermsizemask)
                                     : (int)(h % (uint32_t)tab->INPtermsize);
    prevp = &tab->INPtermsymtab[key];
    for (t = *prevp; t && token != t->t_ent; t = t->t_next)
        prevp = &t->t_next;
    if (!t)
        return OK;

    *prevp = t->t_next;
    tfree(t->t_ent);
    tfree(t);

    return OK;
}

/* Free the space used by the symbol tables. */

void INPtabEnd(INPtables * tab)
{
    struct INPtab *t, *lt;
    struct INPnTab *n, *ln;
    int i;

    for (i = 0; i < tab->INPsize; i++)
        for (t = tab->INPsymtab[i]; t; t = lt) {
            lt = t->t_next;
            FREE(t->t_ent);
            FREE(t);
        }
    FREE(tab->INPsymtab);
    for (i = 0; i < tab->INPtermsize; i++)
        for (n = tab->INPtermsymtab[i]; n; n = ln) {
            ln = n->t_next;
            FREE(n->t_ent);
            FREE(n);		/* But not t_node ! */
        }
    FREE(tab->INPtermsymtab);
    FREE(tab);
    return;
}

/* Just tests for the existence of a node. If node is found, its
   token and node adresses are fed back.
   Return value 0 if no node is found, E_EXISTS if its already there */
int INPtermSearch(CKTcircuit* ckt, char** token, INPtables* tab, CKTnode** node)
{
    int key;
    struct INPnTab* t;
    uint32_t len;
    uint32_t h = hash_str(*token, &len);
    NG_IGNORE(ckt);

    key = (tab->INPtermsizemask > 0) ? (int)(h & (uint32_t)tab->INPtermsizemask)
                                     : (int)(h % (uint32_t)tab->INPtermsize);
    for (t = tab->INPtermsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == len && !memcmp(*token, t->t_ent, len)) {
            FREE(*token);
            *token = t->t_ent;
            if (node)
                *node = t->t_node;
            return (E_EXISTS);
        }
    }
    return (0);
}

int INPtermSearchSlice(CKTcircuit* ckt, const char* token, size_t len, INPtables* tab, CKTnode** node, char** out_name)
{
    int key;
    struct INPnTab* t;
    uint32_t h = hash_slice(token, len);
    NG_IGNORE(ckt);

    key = (tab->INPtermsizemask > 0) ? (int)(h & (uint32_t)tab->INPtermsizemask)
                                     : (int)(h % (uint32_t)tab->INPtermsize);
    for (t = tab->INPtermsymtab[key]; t; t = t->t_next) {
        if (t->t_hash == h && t->t_len == (uint32_t)len && !memcmp(token, t->t_ent, len)) {
            if (out_name)
                *out_name = t->t_ent;
            if (node)
                *node = t->t_node;
            return (E_EXISTS);
        }
    }
    return (0);
}
