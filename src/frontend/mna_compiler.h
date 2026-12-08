#ifndef NGSPICE_MNA_COMPILER_H
#define NGSPICE_MNA_COMPILER_H

#include "ngspice/inpdefs.h"
#include "ngspice/wordlist.h"

struct card;

/*
 * Pre-Execution Netlist & Matrix Compiler:
 * Performs exact algebraic MNA graph contraction (0V DC voltage-source node
 * merging, self-loop & constant-DC-rail capacitor pruning, duplicate capacitor
 * .model deduplication, dangling/series pure-resistor folding, and parallel
 * C / R / BSIM4-M instance coalescing) in Default Mode, plus Elmore-bounded
 * sub-picosecond PEX RC contraction and relative-bounded weak cross-net
 * coupling-capacitor decoupling in `option exp_fast=1` / `NGSPICE_EXP_FAST=1` mode.
 */
void mna_compile_expanded_deck(struct card *deck_head,
                               const struct card *options,
                               const struct card *com_options,
                               const wordlist *wl_first,
                               const wordlist *controls);

/* Returns non-zero when exp_fast is requested (NGSPICE_EXP_FAST env, .options / control 'option exp_fast'). */
int mna_detect_exp_fast(const struct card *options,
                        const struct card *com_options,
                        const wordlist *controls);

#endif /* NGSPICE_MNA_COMPILER_H */
