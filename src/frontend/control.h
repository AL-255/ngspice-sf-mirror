/**********
 * Header file for control.c
**********/

#ifndef ngspice_CONTROL_H
#define ngspice_CONTROL_H

#include "ngspice/bool.h"
#include "ngspice/opt_config.h"

struct comm;

/* Stuff to do control structures. We keep a history (seperate from
 * the cshpar history, for now at least) of commands and their event
 * numbers, with a block considered as a statement. In a goto, the
 * first word in co_text is where to go, likewise for label. For
 * conditional controls, we have to call ft_getpnames and ft_evaluate
 * each time, since the dvec pointers will change... Also we should do
 * variable and backquote substitution each time...  */
struct control {
    int co_type;            /* One of CO_* ... */
    wordlist *co_cond;      /* if, while, dowhile */
    char *co_foreachvar;        /* foreach */
    int co_numtimes;        /* repeat, break & continue levels */
    int co_timestodo;       /* the number of times left during a repeat loop */
    wordlist *co_text;      /* Ordinary text and foreach values. */
    struct control *co_parent;  /* If this is inside a block. */
    struct control *co_children;    /* The contents of this block. */
    struct control *co_elseblock;   /* For if-then-else. */
    struct control *co_next;
    struct control *co_prev;
#if NGSPICE_OPT_GENERAL
    unsigned char co_fast_checked;
    unsigned char co_has_dollar;
    unsigned char co_has_bquote;
    unsigned char co_has_glob;
    unsigned char co_no_redirect;
    unsigned char co_vlink2_clean;
    unsigned char co_peep_kind; /* 0=unchecked, 1=op, 2=ac, 3=tran, 255=ineligible */
    unsigned char co_peep_nlets;
    unsigned char co_peep_tkind[6];
    unsigned char co_direct_job_ready;
    int co_ac_step_type;
    int co_ac_nsteps;
    double co_ac_fstart;
    double co_ac_fstop;
    double co_tr_tstep;
    double co_tr_tstop;
    int co_peep_teq[6];
    int co_peep_shared_eq;
    double co_peep_tsign[6];
    const void *co_peep_ckt;
    const void *co_peep_plot;
    struct dvec *co_peep_lhs_vec[6];
    struct dvec *co_peep_idx_vec[6];
    int co_peep_fixed_idx[6];
    unsigned int co_peep_topo_dirty;
    struct control *co_peep_after_destroy;
    struct comm *co_fast_com;

    /* Compiled scalar 'let' & direct-instance 'alter' bytecode cache */
    unsigned char co_clet_kind; /* 0=uncompiled, 1=dst=c0*$var+c1, 2=dst=dst+c1, 255=ineligible */
    const void *co_clet_plot;
    struct dvec *co_clet_dst;
    char co_clet_varname[32];
    double co_clet_c0;
    double co_clet_c1;

    unsigned char co_calter_kind; /* 0=uncompiled, 1=real_from_vec, 2=pwl6_from_2vecs, 255=ineligible */
    unsigned char co_calter_is_src;
    int co_calter_pid;
    const void *co_calter_ckt;
    const void *co_calter_plot;
    void *co_calter_inst;
    struct dvec *co_calter_vec0;
    struct dvec *co_calter_vec1;
    double co_calter_t1;
    double co_calter_t2;
#endif
};

enum co_command {
    CO_UNFILLED,
    CO_STATEMENT,
    CO_WHILE,
    CO_DOWHILE,
    CO_IF,
    CO_FOREACH,
    CO_BREAK,
    CO_CONTINUE,
    CO_LABEL,
    CO_GOTO,
    CO_REPEAT
};

#define CONTROLSTACKSIZE 256    /* Better be enough. */

extern struct control *control[CONTROLSTACKSIZE];
extern struct control *cend[CONTROLSTACKSIZE];
extern int stackp;

#endif
