#include "neuro_ppm.h"

#include <string.h>

uint32_t neuro_ppm_abi_version(void) { return NEURO_PPM_ABI_VERSION; }

int neuro_ppm_graph_validate(const NeuroPpmGraph *g) {
    if (!g) return NEURO_E_BAD_ARG;
    if (g->primitive_count == 0 ||
        g->primitive_count > NEURO_PPM_MAX_PRIMITIVES) return NEURO_E_BAD_ARG;
    if (g->state_count < 2 ||
        g->state_count > NEURO_PPM_MAX_STATES) return NEURO_E_BAD_ARG;
    if (g->end_state < 1 || g->end_state > g->state_count) return NEURO_E_BAD_ARG;
    if (!g->edges) return NEURO_E_BAD_ARG;
    for (uint32_t p = 0; p < g->primitive_count; p++) {
        const NeuroPpmEdge *e = &g->edges[p];
        if (e->pre < 1 || e->pre > g->state_count) return NEURO_E_BAD_ARG;
        if (e->post < 1 || e->post > g->state_count) return NEURO_E_BAD_ARG;
    }
    return NEURO_OK;
}

int neuro_ppm_is_terminal(const NeuroPpmGraph *g, uint32_t primitive) {
    if (!g || !g->edges || primitive >= g->primitive_count) return NEURO_E_BAD_ARG;
    return g->edges[primitive].post == g->end_state ? 1 : 0;
}

int neuro_ppm_successors(const NeuroPpmGraph *g, uint32_t primitive,
                         uint32_t *out, uint32_t cap, uint32_t *count) {
    if (!g || !g->edges || !count) return NEURO_E_BAD_ARG;
    if (primitive >= g->primitive_count) return NEURO_E_BAD_ARG;
    if (!out && cap > 0) return NEURO_E_BAD_ARG;

    *count = 0;
    if (g->edges[primitive].post == g->end_state) return NEURO_OK;

    uint32_t target = g->edges[primitive].post;
    for (uint32_t q = 0; q < g->primitive_count; q++) {
        if (g->edges[q].pre != target) continue;
        if (out && *count < cap) out[*count] = q;
        (*count)++;
    }
    return NEURO_OK;
}

int neuro_ppm_chain_valid(const NeuroPpmGraph *g, const uint32_t *chain,
                          uint32_t len, uint32_t max_len) {
    if (!g || !g->edges || !chain) return NEURO_E_BAD_ARG;
    if (len == 0 || len > max_len) return NEURO_E_BAD_ARG;

    for (uint32_t i = 0; i < len; i++) {
        if (chain[i] >= g->primitive_count) return NEURO_E_BAD_ARG;
        if (i + 1 == len) break;
        if (g->edges[chain[i]].post == g->end_state) return NEURO_E_BAD_ARG;
        if (g->edges[chain[i]].post != g->edges[chain[i + 1]].pre)
            return NEURO_E_BAD_ARG;
    }
    return NEURO_OK;
}

int neuro_ppm_signatures_validate(const NeuroPpmSignatures *s) {
    if (!s || !s->sig) return NEURO_E_BAD_ARG;
    if (s->dim == 0 || s->k == 0 || s->k > s->dim) return NEURO_E_BAD_ARG;
    if (s->count == 0 || s->count > NEURO_PPM_MAX_PRIMITIVES) return NEURO_E_BAD_ARG;

    for (uint32_t p = 0; p < s->count; p++) {
        const uint8_t *row = s->sig + (size_t)p * (size_t)s->dim;
        uint32_t ones = 0;
        for (uint32_t j = 0; j < s->dim; j++) {
            if (row[j] > 1) return NEURO_E_BAD_ARG;
            ones += row[j] ? 1u : 0u;
        }
        if (ones != s->k) return NEURO_E_BAD_ARG;
        for (uint32_t q = 0; q < p; q++) {
            const uint8_t *other = s->sig + (size_t)q * (size_t)s->dim;
            if (memcmp(row, other, (size_t)s->dim) == 0) return NEURO_E_BAD_ARG;
        }
    }
    return NEURO_OK;
}

int neuro_ppm_build_assoc(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                          float *w, float *m_scratch) {
    if (!g || !s || !w || !m_scratch) return NEURO_E_BAD_ARG;
    if (neuro_ppm_graph_validate(g) != NEURO_OK) return NEURO_E_BAD_ARG;
    if (neuro_ppm_signatures_validate(s) != NEURO_OK) return NEURO_E_BAD_ARG;
    if (s->count != g->primitive_count) return NEURO_E_BAD_ARG;

    const uint32_t dim = s->dim;
    memset(w, 0, (size_t)dim * (size_t)dim * sizeof(float));

    uint32_t succ[NEURO_PPM_MAX_PRIMITIVES];
    for (uint32_t p = 0; p < g->primitive_count; p++) {
        uint32_t nsucc = 0;
        int rc = neuro_ppm_successors(g, p, succ, NEURO_PPM_MAX_PRIMITIVES, &nsucc);
        if (rc != NEURO_OK) return rc;
        if (nsucc == 0) continue;   /* 终止基元或死端：m_p = 0 */

        memset(m_scratch, 0, (size_t)dim * sizeof(float));
        for (uint32_t r = 0; r < nsucc; r++) {
            const uint8_t *next = s->sig + (size_t)succ[r] * (size_t)dim;
            for (uint32_t i = 0; i < dim; i++)
                m_scratch[i] += (float)next[i];
        }
        float inv_n = 1.0f / (float)nsucc;
        for (uint32_t i = 0; i < dim; i++) m_scratch[i] *= inv_n;

        const uint8_t *cur = s->sig + (size_t)p * (size_t)dim;
        float scale = 1.0f / (float)s->k;
        for (uint32_t i = 0; i < dim; i++) {
            float mi = m_scratch[i] * scale;
            if (mi == 0.0f) continue;
            float *row = w + (size_t)i * (size_t)dim;
            for (uint32_t j = 0; j < dim; j++) {
                if (cur[j]) row[j] += mi;
            }
        }
    }
    return NEURO_OK;
}

int neuro_ppm_step(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                   const float *w, uint32_t current, float *h_scratch,
                   uint32_t *next) {
    if (!g || !s || !w || !h_scratch || !next) return NEURO_E_BAD_ARG;
    if (s->count != g->primitive_count) return NEURO_E_BAD_ARG;
    if (current >= g->primitive_count) return NEURO_E_BAD_ARG;
    if (g->edges[current].post == g->end_state) return NEURO_E_BAD_ARG;

    const uint32_t dim = s->dim;
    memset(h_scratch, 0, (size_t)dim * sizeof(float));

    /* h = W ξ_current。只遍历 k 个非零列，避免 dim² 次乘加。 */
    const uint8_t *cur = s->sig + (size_t)current * (size_t)dim;
    for (uint32_t j = 0; j < dim; j++) {
        if (!cur[j]) continue;
        for (uint32_t i = 0; i < dim; i++)
            h_scratch[i] += w[(size_t)i * (size_t)dim + j];
    }

    /* next = argmax_q ξ_q·h；并列取最小下标（严格大于才替换）。 */
    uint32_t best = 0;
    double best_score = 0.0;
    for (uint32_t q = 0; q < s->count; q++) {
        const uint8_t *row = s->sig + (size_t)q * (size_t)dim;
        double score = 0.0;
        for (uint32_t i = 0; i < dim; i++) {
            if (row[i]) score += (double)h_scratch[i];
        }
        if (q == 0 || score > best_score) {
            best = q;
            best_score = score;
        }
    }
    *next = best;
    return NEURO_OK;
}

int neuro_ppm_generate(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                       const float *w, uint32_t start, uint32_t max_len,
                       uint32_t *chain, uint32_t *chain_len, float *h_scratch) {
    if (!g || !s || !w || !chain || !chain_len || !h_scratch)
        return NEURO_E_BAD_ARG;
    if (start >= g->primitive_count) return NEURO_E_BAD_ARG;
    if (max_len == 0 || max_len > NEURO_PPM_MAX_CHAIN) return NEURO_E_BAD_ARG;

    chain[0] = start;
    uint32_t n = 1;
    while (n < max_len && !neuro_ppm_is_terminal(g, chain[n - 1])) {
        uint32_t next = 0;
        int rc = neuro_ppm_step(g, s, w, chain[n - 1], h_scratch, &next);
        if (rc != NEURO_OK) return rc;
        chain[n++] = next;
    }
    *chain_len = n;
    return NEURO_OK;
}

/* --------------------------------------------------------- 意图缓冲 */

static int intent_expired(const NeuroPpmIntent *s, uint64_t now_tick) {
    if (!s->valid) return 1;
    if (now_tick < s->created_tick) return 1;   /* 时间回退按未命中处理 */
    return (now_tick - s->created_tick) >= s->ttl_ticks;
}

int neuro_ppm_intent_put(NeuroPpmIntent *slots, uint32_t cap,
                         uint64_t intent_id, uint32_t type, float confidence,
                         uint64_t now_tick, uint64_t ttl_ticks) {
    if (!slots || cap == 0 || cap > NEURO_PPM_MAX_INTENTS) return NEURO_E_BAD_ARG;

    int32_t slot = -1;
    for (uint32_t i = 0; i < cap; i++) {
        if (slots[i].valid && slots[i].intent_id == intent_id) { slot = (int32_t)i; break; }
    }
    if (slot < 0) {
        for (uint32_t i = 0; i < cap; i++) {
            if (!slots[i].valid || intent_expired(&slots[i], now_tick)) {
                slot = (int32_t)i;
                break;
            }
        }
    }
    if (slot < 0) return NEURO_E_BAD_ARG;   /* 满：不写入、不驱逐 */

    slots[slot].intent_id = intent_id;
    slots[slot].type = type;
    slots[slot].confidence = confidence;
    slots[slot].created_tick = now_tick;
    slots[slot].ttl_ticks = ttl_ticks;
    slots[slot].valid = 1;
    return NEURO_OK;
}

int neuro_ppm_intent_get(const NeuroPpmIntent *slots, uint32_t cap,
                         uint64_t intent_id, uint64_t now_tick,
                         NeuroPpmIntent *out) {
    if (!slots || !out || cap == 0 || cap > NEURO_PPM_MAX_INTENTS)
        return NEURO_E_BAD_ARG;
    for (uint32_t i = 0; i < cap; i++) {
        if (!slots[i].valid || slots[i].intent_id != intent_id) continue;
        if (intent_expired(&slots[i], now_tick)) return NEURO_E_BAD_ARG;
        *out = slots[i];
        return NEURO_OK;
    }
    return NEURO_E_BAD_ARG;
}

int neuro_ppm_intent_consume(NeuroPpmIntent *slots, uint32_t cap,
                             uint64_t intent_id, uint64_t now_tick,
                             NeuroPpmIntent *out) {
    if (!slots || !out || cap == 0 || cap > NEURO_PPM_MAX_INTENTS)
        return NEURO_E_BAD_ARG;
    for (uint32_t i = 0; i < cap; i++) {
        if (!slots[i].valid || slots[i].intent_id != intent_id) continue;
        if (intent_expired(&slots[i], now_tick)) return NEURO_E_BAD_ARG;
        *out = slots[i];
        slots[i].valid = 0;
        return NEURO_OK;
    }
    return NEURO_E_BAD_ARG;
}
