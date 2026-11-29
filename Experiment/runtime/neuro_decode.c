#include "neuro_decode.h"

#include <math.h>
#include <stdlib.h>

uint32_t neuro_dec_abi_version(void) { return NEURO_DECODE_ABI_VERSION; }

const float neuro_b3_temps[NEURO_B3_N_TEMPS] = {
    0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f,
    32.0f, 64.0f, 128.0f, 256.0f, 512.0f, 1024.0f
};

int neuro_dec_score(const float *w, uint32_t n_classes, uint32_t n_units,
                    const float *a, double *score_out) {
    if (!w || !a || !score_out || n_units == 0) return -1;
    for (uint32_t k = 0; k < n_classes; k++) {
        const float *row = w + (size_t)k * n_units;
        double dot = 0.0, n2 = 0.0;
        for (uint32_t j = 0; j < n_units; j++) {
            double wj = (double)row[j];
            dot += wj * (double)a[j];
            n2 += wj * wj;
        }
        double nrm = sqrt(n2);
        if (nrm < 1e-8) nrm = 1e-8;
        score_out[k] = dot / nrm;
    }
    return 0;
}

int neuro_dec_argmax(const double *v, uint32_t n) {
    if (!v || n == 0) return -1;
    uint32_t best = 0;
    for (uint32_t k = 1; k < n; k++)
        if (v[k] > v[best]) best = k;
    return (int)best;
}

float neuro_dec_softmax_conf(const double *score, uint32_t n, float temp) {
    if (!score || n == 0) return 0.0f;
    if (!(temp > 0.0f)) temp = 1.0f;
    double mx = score[0];
    for (uint32_t k = 1; k < n; k++)
        if (score[k] > mx) mx = score[k];
    double sum = 0.0;
    for (uint32_t k = 0; k < n; k++)
        sum += exp((score[k] - mx) * (double)temp);
    if (!(sum > 0.0)) return 0.0f;
    return (float)(1.0 / sum);
}

float neuro_dec_ece(const float *conf, const uint8_t *correct,
                    uint32_t n, uint32_t bins) {
    if (!conf || !correct || n == 0 || bins == 0) return 0.0f;
    double total = 0.0;
    for (uint32_t b = 0; b < bins; b++) {
        double lo = (double)b / (double)bins;
        double hi = (double)(b + 1) / (double)bins;
        uint32_t cnt = 0;
        double acc = 0.0, cf = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            double c = (double)conf[i];
            int in = (c >= lo && c < hi) || (b == bins - 1 && c >= hi);
            if (!in) continue;
            cnt++;
            acc += correct[i] ? 1.0 : 0.0;
            cf += c;
        }
        if (cnt == 0) continue;
        total += ((double)cnt / (double)n) * fabs(acc / (double)cnt - cf / (double)cnt);
    }
    return (float)total;
}

int neuro_dec_select_temp(const double *scores, const uint8_t *correct,
                          uint32_t n_trials, uint32_t n_classes,
                          float *temp_out, float *ece_out) {
    if (!scores || !correct || n_trials == 0 || n_classes == 0) return -1;

    float *conf = (float *)malloc((size_t)n_trials * sizeof(float));
    if (!conf) return -1;

    float best_t = neuro_b3_temps[0];
    float best_e = 0.0f;
    int have = 0;
    for (uint32_t t = 0; t < NEURO_B3_N_TEMPS; t++) {
        float temp = neuro_b3_temps[t];
        for (uint32_t i = 0; i < n_trials; i++)
            conf[i] = neuro_dec_softmax_conf(scores + (size_t)i * n_classes,
                                             n_classes, temp);
        float e = neuro_dec_ece(conf, correct, n_trials, 10);
        if (!have || e < best_e) { best_e = e; best_t = temp; have = 1; }
    }
    free(conf);
    if (temp_out) *temp_out = best_t;
    if (ece_out) *ece_out = best_e;
    return 0;
}

void neuro_dec_idf_apply(float *w, uint32_t n_classes, uint32_t n_units,
                         const float *codes, uint32_t n_codes, float *idf_out) {
    if (!w || !codes || !idf_out || n_units == 0 || n_codes == 0) return;

    for (uint32_t u = 0; u < n_units; u++) {
        uint32_t df = 0;
        for (uint32_t q = 0; q < n_codes; q++)
            if (codes[(size_t)q * n_units + u] > 0.0f) df++;
        double ratio = (double)n_codes / (double)(df < 1 ? 1 : df);
        idf_out[u] = (float)log1p(ratio);
    }
    for (uint32_t k = 0; k < n_classes; k++) {
        float *row = w + (size_t)k * n_units;
        for (uint32_t u = 0; u < n_units; u++)
            row[u] *= idf_out[u];
    }
}
