#include "neuro_b3_pdc.h"

#include <math.h>

int neuro_b3_pdc_build_table(const float *w, NeuroPdcNeuron *table) {
    if (!w || !table) return NEURO_E_BAD_ARG;
    for (uint32_t k = 0; k < NEURO_B3_PDC_N_LAB; k++) {
        for (uint32_t j = 0; j < NEURO_B3_PDC_E_NEU; j++) {
            uint32_t r = k * NEURO_B3_PDC_E_NEU + j;
            table[r].neuron = j;
            table[r].class_id = k;
            table[r].weight = w[r];
            table[r].baseline = 0.0f;
        }
    }
    return NEURO_OK;
}

int neuro_b3_pdc_counts_from_rates(const float *a, uint32_t n,
                                   uint32_t *counts, uint32_t *bad) {
    if (!a || !counts || !bad) return NEURO_E_BAD_ARG;
    uint32_t nbad = 0;
    for (uint32_t j = 0; j < n; j++) {
        double v = (double)a[j] * (double)NEURO_B3_PDC_T_DEC;
        long c = lround(v);
        if (fabs(v - (double)c) > 1e-4 || c < 0 || c > (long)NEURO_B3_PDC_T_DEC) {
            nbad++;
            if (c < 0) c = 0;
            if (c > (long)NEURO_B3_PDC_T_DEC) c = (long)NEURO_B3_PDC_T_DEC;
        }
        counts[j] = (uint32_t)c;
    }
    *bad = nbad;
    return NEURO_OK;
}

int neuro_b3_pdc_decode(const NeuroPdcNeuron *table, uint32_t n,
                        const uint32_t *counts, float *posterior) {
    NeuroPdc d;
    int rc = neuro_pdc_rt_init(&d, table, n, NEURO_B3_PDC_N_LAB,
                               NEURO_B3_PDC_T_DEC);
    if (rc != NEURO_OK) return rc;
    return neuro_pdc_rt_decode_counts(&d, counts, posterior);
}
