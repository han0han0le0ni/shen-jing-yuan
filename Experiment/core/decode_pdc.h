/* PDc population decoder (M0 interface freeze).
 *
 * Design constraints:
 *   1. Decode from spikes in a fixed window T_dec, not from a rate layer.
 *   2. Subtract each neuron's baseline firing rate before projection, so that
 *      population size and resting activity do not create a class prior.
 *   3. The neuron table may share a neuron across several classes (signed
 *      weights); counts are indexed by global neuron id.
 *
 * The posterior is a softmax over class scores; caller-provided counts/spikes
 * are never modified. Header-only: no new object file is required by M0.
 */
#ifndef NEURO_DECODE_PDC_H
#define NEURO_DECODE_PDC_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#include "neuro_types.h"

#define NEURO_PDC_MAX_CLASSES 64

typedef struct {
    uint32_t neuron;     /* global neuron index (counts[] index) */
    uint32_t class_id;   /* 0..class_count-1 */
    float    weight;     /* signed projection coefficient */
    float    baseline;   /* resting spikes per tick, subtracted */
} PdcNeuron;

typedef struct {
    uint32_t class_count;    /* 1..NEURO_PDC_MAX_CLASSES */
    uint32_t table_count;    /* rows in table[] */
    uint32_t T_dec;          /* ticks per decision (>=1) */
    float    temperature;    /* softmax temperature; <=0 means 1 */
    const PdcNeuron *table;
} PdcDecoder;

static inline int neuro_pdc_init(PdcDecoder *d, const PdcNeuron *table,
                                 uint32_t table_count, uint32_t class_count,
                                 uint32_t T_dec) {
    if (!d) return NEURO_E_BAD_ARG;
    if (class_count == 0 || class_count > NEURO_PDC_MAX_CLASSES) return NEURO_E_BAD_ARG;
    if (T_dec == 0) return NEURO_E_BAD_ARG;
    if (table_count > 0 && !table) return NEURO_E_BAD_ARG;
    d->class_count = class_count;
    d->table_count = table_count;
    d->T_dec = T_dec;
    d->temperature = 1.0f;
    d->table = table;
    return NEURO_OK;
}

/* spikes: tick-major, length ticks * n_neurons, values 0/1.
 * counts: output, zeroed then filled (length n_neurons). */
static inline int neuro_pdc_count_spikes(const uint8_t *spikes, uint32_t n_neurons,
                                         uint32_t ticks, uint32_t *counts) {
    if (!spikes || !counts || n_neurons == 0 || ticks == 0) return NEURO_E_BAD_ARG;
    memset(counts, 0, (size_t)n_neurons * sizeof(uint32_t));
    for (uint32_t t = 0; t < ticks; t++) {
        const uint8_t *row = spikes + (size_t)t * (size_t)n_neurons;
        for (uint32_t i = 0; i < n_neurons; i++) {
            if (row[i]) counts[i] += 1u;
        }
    }
    return NEURO_OK;
}

/* Baseline-subtracted, rectified projection + softmax. */
static inline int neuro_pdc_decode_counts(const PdcDecoder *d, const uint32_t *counts,
                                          float *posterior) {
    float score[NEURO_PDC_MAX_CLASSES];
    if (!d || !counts || !posterior) return NEURO_E_BAD_ARG;
    if (d->class_count == 0 || d->class_count > NEURO_PDC_MAX_CLASSES) return NEURO_E_BAD_ARG;
    if (d->T_dec == 0) return NEURO_E_BAD_ARG;
    if (d->table_count > 0 && !d->table) return NEURO_E_BAD_ARG;

    for (uint32_t c = 0; c < d->class_count; c++) score[c] = 0.0f;
    for (uint32_t r = 0; r < d->table_count; r++) {
        const PdcNeuron *row = &d->table[r];
        if (row->class_id >= d->class_count) return NEURO_E_BAD_ARG;
        float drive = (float)counts[row->neuron] - row->baseline * (float)d->T_dec;
        if (drive < 0.0f) drive = 0.0f;
        score[row->class_id] += row->weight * drive;
    }

    float t = (d->temperature > 0.0f) ? d->temperature : 1.0f;
    float mx = score[0];
    for (uint32_t c = 1; c < d->class_count; c++) {
        if (score[c] > mx) mx = score[c];
    }
    double sum = 0.0;
    for (uint32_t c = 0; c < d->class_count; c++) {
        double e = exp((double)(score[c] - mx) / (double)t);
        posterior[c] = (float)e;
        sum += e;
    }
    if (sum <= 0.0) return NEURO_E_BAD_ARG;
    for (uint32_t c = 0; c < d->class_count; c++) {
        posterior[c] = (float)((double)posterior[c] / sum);
    }
    return NEURO_OK;
}

/* Requires ticks == d->T_dec so the baseline window matches the decision window. */
static inline int neuro_pdc_decode_spikes(const PdcDecoder *d, const uint8_t *spikes,
                                          uint32_t n_neurons, uint32_t ticks,
                                          uint32_t *counts_scratch, float *posterior) {
    if (!d) return NEURO_E_BAD_ARG;
    if (ticks != d->T_dec) return NEURO_E_BAD_ARG;
    int rc = neuro_pdc_count_spikes(spikes, n_neurons, ticks, counts_scratch);
    if (rc != NEURO_OK) return rc;
    return neuro_pdc_decode_counts(d, counts_scratch, posterior);
}

static inline int neuro_pdc_argmax(const float *posterior, uint32_t n) {
    if (!posterior || n == 0) return -1;
    uint32_t best = 0;
    for (uint32_t c = 1; c < n; c++) {
        if (posterior[c] > posterior[best]) best = c;
    }
    return (int)best;
}

#endif /* NEURO_DECODE_PDC_H */
