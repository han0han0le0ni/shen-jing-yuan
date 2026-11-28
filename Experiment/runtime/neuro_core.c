/* neuro-core 实现：只读，不引用任何 forge_* 符号。 */
#include "neuro_core.h"

#include <string.h>

int ncore_open(const char *path, NeuroCore *c, uint16_t runner_version) {
    if (!path || !c) return NEURO_E_BAD_ARG;
    memset(c, 0, sizeof(*c));
    return neuro_io_open(path, &c->map, runner_version, 0);
}

void ncore_close(NeuroCore *c) {
    if (!c) return;
    neuro_io_close(&c->map);
}

uint64_t ncore_synapse_count(const NeuroCore *c) {
    if (!c || !c->map.base) return 0;
    const NeuroBlockEntry *w = neuro_io_block(&c->map, NEURO_BLOCK_WEIGHT);
    if (!w) return 0;
    if (w->elem_size != (uint32_t)sizeof(SynapseHot)) return 0;
    return w->raw_size / (uint64_t)sizeof(SynapseHot);
}

const SynapseHot *ncore_synapses(const NeuroCore *c) {
    if (!c || !c->map.base) return NULL;
    uint64_t n = 0;
    const void *p = neuro_io_block_data(&c->map, NEURO_BLOCK_WEIGHT, &n);
    return (const SynapseHot *)p;
}

int ncore_get_digest(const NeuroCore *c, uint8_t out[8]) {
    if (!c) return NEURO_E_BAD_ARG;
    return neuro_io_get_config_digest(&c->map, out);
}

double ncore_tick_input(const NeuroCore *c, uint32_t target,
                        const uint8_t *pre_fired, uint64_t pre_len) {
    const SynapseHot *s = ncore_synapses(c);
    uint64_t n = ncore_synapse_count(c);
    if (!s || !pre_fired) return 0.0;

    double sum = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        if (s[i].post != target) continue;
        if ((uint64_t)s[i].pre >= pre_len) continue;
        if (!pre_fired[s[i].pre]) continue;
        if (s[i].flags & NEURO_SYN_FROZEN) continue;
        sum += (s[i].flags & NEURO_SYN_INHIBITORY) ? -(double)s[i].w
                                                    : (double)s[i].w;
    }
    return sum;
}