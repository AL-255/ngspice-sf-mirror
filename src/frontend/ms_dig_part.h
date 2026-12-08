#ifndef NGSPICE_MS_DIG_PART_H
#define NGSPICE_MS_DIG_PART_H

#include "ngspice/inpdefs.h"
#include "ngspice/wordlist.h"

struct card;

/*
 * Mixed-signal standard-cell digital partitioner (exp_fast mode only).
 *
 * msd_partition_pre():  before subcircuit expansion, rewrites the bodies of
 *   recognised GF180MCU standard-cell .subckt definitions into XSPICE event-
 *   driven primitives (d_lut / d_dff / d_dlatch / d_pullup / d_pulldown) with
 *   adc_bridge inputs (plus Liberty pin capacitance) and dac_bridge outputs.
 *   Returns non-zero when at least one cell definition was rewritten.
 *
 * msd_partition_post(): after subcircuit expansion, fuses every net that only
 *   connects standard-cell pins into a pure digital node (removing its bridges
 *   and pin capacitors), resolves the supply voltage of each cell instance and
 *   assigns Liberty-calibrated, load/slew-dependent delays and output slews.
 */
int  msd_partition_pre(struct card *deck_head,
                       const struct card *options,
                       const struct card *com_options,
                       const wordlist *controls);

void msd_partition_post(struct card *deck_head,
                        const wordlist *wl_first,
                        const wordlist *controls);

#endif
