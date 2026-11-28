/* forge_tool：可写层（检查点 → 训练 + delta → 回滚 → 重放）。
 *
 * 用法：
 *   forge_tool <container.neuro> [workdir]                     # 既有演示
 *   forge_tool <container.neuro> --train <ticks> [--reward R] [--rollback] [workdir]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "neuro_forge.h"
#include "neuro_dyn.h"

static uint32_t weight_crc(NeuroMapped *m) {
    const NeuroBlockEntry *w = neuro_io_block(m, NEURO_BLOCK_WEIGHT);
    if (!w) return 0;
    return neuro_crc32(0, m->base + w->offset, (size_t)w->comp_size);
}

static void fill_input(float *ext, uint32_t n, uint32_t t) {
    for (uint32_t i = 0; i < n; i++)
        ext[i] = ((t + i * 7u) % 5u < 2u) ? 30.0f : 0.0f;
}

static int run_ticks(NeuroDyn *d, uint32_t ticks, double reward) {
    float *ext = (float *)malloc((size_t)d->neuron_count * sizeof(float));
    if (!ext) return NEURO_E_IO;
    uint32_t reward_tick = ticks / 2u;
    for (uint32_t t = 1; t <= ticks; t++) {
        fill_input(ext, d->neuron_count, t);
        int sp = ndyn_step(d, ext, (t == reward_tick) ? reward : 0.0);
        if (sp < 0) { free(ext); return sp; }
    }
    free(ext);
    return NEURO_OK;
}

static int train_and_rollback(const char *path, const char *dir,
                              uint32_t ticks, double reward, int do_rollback) {
    char ckpt[700], delta[700], health[700];
    snprintf(ckpt, sizeof(ckpt), "%s/forge.ckpt", dir);
    snprintf(delta, sizeof(delta), "%s/forge.ndlt", dir);
    snprintf(health, sizeof(health), "%s/forge_health.jsonl", dir);
    remove(delta);
    remove(health);

    NeuroForge f;
    int rc = forge_open(path, &f, NEURO_MIN_RUNNER_VERSION);
    if (rc != NEURO_OK) {
        fprintf(stderr, "forge: open failed: %s (%d)\n", neuro_io_strerror(rc), rc);
        return 3;
    }

    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&f.map, NEURO_BLOCK_WEIGHT, &raw);
    if (!syn || raw % sizeof(SynapseHot) != 0) {
        forge_close(&f);
        fprintf(stderr, "forge: bad weight block\n");
        return 3;
    }
    uint64_t count = raw / sizeof(SynapseHot);

    uint32_t ck_crc = 0;
    rc = forge_checkpoint(&f, ckpt, &ck_crc);
    if (rc != NEURO_OK) {
        forge_close(&f);
        fprintf(stderr, "forge: checkpoint failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }
    rc = neuro_delta_create(delta, 0);
    if (rc != NEURO_OK) {
        forge_close(&f);
        fprintf(stderr, "forge: delta create failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }

    NeuroDyn dyn;
    rc = ndyn_init(&dyn, syn, NULL, count, 0, NULL);
    if (rc != NEURO_OK) {
        forge_close(&f);
        fprintf(stderr, "forge: dyn init failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }
    (void)ndyn_set_delta_log(&dyn, delta);

    rc = run_ticks(&dyn, ticks, reward);
    if (rc != NEURO_OK) {
        ndyn_free(&dyn);
        forge_close(&f);
        fprintf(stderr, "forge: train failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }
    uint32_t crc_a = weight_crc(&f.map);
    uint64_t spikes_a = ndyn_spike_count(&dyn);
    int64_t writes = dyn.delta_writes;
    uint32_t nn = dyn.neuron_count;

    int equal = -1;
    uint32_t applied = 0;
    int action = -1;
    if (do_rollback) {
        rc = neuro_io_rollback(&f.map, delta, health, "runtime",
                               0, 0u, 0u, 0.5f, &applied, &action);
        if (rc != NEURO_OK) {
            ndyn_free(&dyn);
            forge_close(&f);
            fprintf(stderr, "forge: rollback failed: %s\n", neuro_io_strerror(rc));
            return 3;
        }
        ndyn_clear_traces(&dyn);
        ndyn_free(&dyn);

        rc = ndyn_init(&dyn, syn, NULL, count, nn, NULL);
        if (rc != NEURO_OK) {
            forge_close(&f);
            fprintf(stderr, "forge: replay init failed: %s\n", neuro_io_strerror(rc));
            return 3;
        }
        rc = run_ticks(&dyn, ticks, reward);
        if (rc != NEURO_OK) {
            ndyn_free(&dyn);
            forge_close(&f);
            fprintf(stderr, "forge: replay failed: %s\n", neuro_io_strerror(rc));
            return 3;
        }
        equal = (weight_crc(&f.map) == crc_a) ? 1 : 0;
    }

    printf("forge: synapses=%llu ticks=%u spikes=%llu delta_writes=%lld crc=%08x",
           (unsigned long long)count, ticks, (unsigned long long)spikes_a,
           (long long)writes, crc_a);
    if (do_rollback) {
        printf(" applied=%u trace_action=%s replay_equal=%d",
               applied, action == NEURO_TRACE_ACTION_CLEARED ? "cleared" : "decayed",
               equal);
    }
    printf("\n");

    ndyn_free(&dyn);
    forge_close(&f);
    return (do_rollback && equal != 1) ? 7 : 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: forge_tool <container.neuro> [--train N] [--reward R] [--rollback] [workdir]\n");
        return 2;
    }
    const char *path = argv[1];
    const char *dir = ".";
    uint32_t ticks = 0;
    double reward = 1.0;
    int do_rollback = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) {
            ticks = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--reward") == 0 && i + 1 < argc) {
            reward = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--rollback") == 0) {
            do_rollback = 1;
        } else {
            dir = argv[i];
        }
    }

    if (ticks > 0) return train_and_rollback(path, dir, ticks, reward, do_rollback);

    /* 既有演示：检查点 → 改一个权重 → 回滚。 */
    char ckpt[700], delta[700], health[700];
    snprintf(ckpt, sizeof(ckpt), "%s/forge.ckpt", dir);
    snprintf(delta, sizeof(delta), "%s/forge.ndlt", dir);
    snprintf(health, sizeof(health), "%s/forge_health.jsonl", dir);
    remove(delta);
    remove(health);

    NeuroForge f;
    int rc = forge_open(path, &f, NEURO_MIN_RUNNER_VERSION);
    if (rc != NEURO_OK) {
        fprintf(stderr, "forge: open failed: %s (%d)\n", neuro_io_strerror(rc), rc);
        return 3;
    }

    const NeuroBlockEntry *w = neuro_io_block(&f.map, NEURO_BLOCK_WEIGHT);
    if (!w || w->elem_size != (uint32_t)sizeof(SynapseHot)) {
        forge_close(&f);
        fprintf(stderr, "forge: bad weight block\n");
        return 3;
    }
    uint64_t count = w->raw_size / sizeof(SynapseHot);
    if (count < 8) { forge_close(&f); fprintf(stderr, "forge: too few synapses\n"); return 3; }

    uint32_t crc = 0;
    rc = forge_checkpoint(&f, ckpt, &crc);
    if (rc != NEURO_OK) {
        forge_close(&f);
        fprintf(stderr, "forge: checkpoint failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }

    rc = neuro_delta_create(delta, 0);
    if (rc != NEURO_OK) {
        forge_close(&f);
        fprintf(stderr, "forge: delta create failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }

    const SynapseHot *syn = (const SynapseHot *)neuro_io_block_data(&f.map, NEURO_BLOCK_WEIGHT, NULL);
    float before = syn[3].w;
    rc = forge_set_weight(&f, 3, before + 0.5f, 1, delta);
    if (rc != NEURO_OK) {
        forge_close(&f);
        fprintf(stderr, "forge: set_weight failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }

    uint32_t applied = 0;
    int action = -1;
    rc = forge_rollback(&f, delta, health, "forge-demo", 1, 4u, 2u, 0.5f,
                        &applied, &action);
    if (rc != NEURO_OK) {
        forge_close(&f);
        fprintf(stderr, "forge: rollback failed: %s\n", neuro_io_strerror(rc));
        return 3;
    }

    float after = syn[3].w;
    int restored = (fabsf(after - before) < 1e-6f);

    printf("forge: synapses=%llu applied=%u restored=%d trace_action=%s\n",
           (unsigned long long)count, applied, restored,
           action == NEURO_TRACE_ACTION_CLEARED ? "cleared" : "decayed");

    forge_close(&f);
    return restored ? 0 : 6;
}