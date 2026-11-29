#include "neuro_sleep.h"
#include "neuro_decode.h"
#include "neuro_io.h"

#include <math.h>
#include <string.h>

#define SLEEP_LTP 1.0f

uint32_t neuro_sleep_abi_version(void) { return NEURO_SLEEP_ABI_VERSION; }

/* W[target] += a_hat * LTP（float32 逐元素，与参考实现同口径）。 */
static void add_normalized(float *row, const float *a, uint32_t n_units) {
    double n2 = 0.0;
    for (uint32_t j = 0; j < n_units; j++) {
        double x = (double)a[j];
        n2 += x * x;
    }
    double nrm = sqrt(n2);
    if (nrm < 1e-8) nrm = 1e-8;
    float inv = (float)(1.0 / nrm) * SLEEP_LTP;
    for (uint32_t j = 0; j < n_units; j++)
        row[j] += a[j] * inv;
}

int neuro_sleep_replay(float *w, uint32_t n_classes, uint32_t n_units,
                       const float *codes, const uint32_t *labels,
                       uint32_t n_codes, uint32_t rounds, NeuroSleepStat *st) {
    if (!w || !codes || !labels || !st) return NEURO_E_BAD_ARG;
    if (rounds == 0 || rounds > NEURO_SLEEP_MAX_ROUNDS) return NEURO_E_BAD_ARG;

    memset(st, 0, sizeof(*st));
    st->rounds = rounds;

    double score[NEURO_B3_N_LAB];
    for (uint32_t r = 0; r < rounds; r++) {
        uint32_t n_w = 0;
        for (uint32_t q = 0; q < n_codes; q++) {
            const float *a = codes + (size_t)q * n_units;
            if (neuro_dec_score(w, n_classes, n_units, a, score) != 0)
                return NEURO_E_BAD_ARG;
            uint32_t target = labels[q];
            if (target >= n_classes) return NEURO_E_STATE_CORRUPT;
            if ((uint32_t)neuro_dec_argmax(score, n_classes) != target) {
                add_normalized(w + (size_t)target * n_units, a, n_units);
                st->writes++;
                n_w++;
            }
        }
        st->writes_round[r] = n_w;
    }
    return NEURO_OK;
}

int neuro_sleep_refresh(float *w, uint32_t n_classes, uint32_t n_units,
                        const float *codes, const uint32_t *labels,
                        uint32_t n_codes, uint32_t rounds, uint32_t *writes_out) {
    if (!w || !codes || !labels) return NEURO_E_BAD_ARG;
    uint32_t writes = 0;
    double score[NEURO_B3_N_LAB];
    for (uint32_t r = 0; r < rounds; r++) {
        for (uint32_t q = 0; q < n_codes; q++) {
            const float *a = codes + (size_t)q * n_units;
            if (neuro_dec_score(w, n_classes, n_units, a, score) != 0)
                return NEURO_E_BAD_ARG;
            uint32_t target = labels[q];
            if (target >= n_classes) return NEURO_E_STATE_CORRUPT;
            if ((uint32_t)neuro_dec_argmax(score, n_classes) != target) {
                add_normalized(w + (size_t)target * n_units, a, n_units);
                writes++;
            }
        }
    }
    if (writes_out) *writes_out = writes;
    return NEURO_OK;
}
