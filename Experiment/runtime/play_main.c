/* play：只读推理可执行体。仅链接 neuro-core，不引用任何 forge_* 符号。
 *
 * 用法：play <container.neuro> [--ticks N] [--post <id>]
 * 若同目录存在 <container>.digest（16 位十六进制），则校验 config_digest。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "neuro_core.h"
#include "neuro_dyn.h"

static int parse_hex8(const char *s, uint8_t out[8]) {
    if (!s || strlen(s) < 16) return -1;
    for (int i = 0; i < 8; i++) {
        unsigned v = 0;
        if (sscanf(s + i * 2, "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: play <container.neuro> [--ticks N] [--post <id>]\n");
        return 2;
    }
    const char *path = argv[1];
    uint32_t post = 0;
    uint32_t ticks = 0;
    for (int i = 2; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--post") == 0)
            post = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        else if (strcmp(argv[i], "--ticks") == 0)
            ticks = (uint32_t)strtoul(argv[i + 1], NULL, 10);
    }

    NeuroCore core;
    int rc = ncore_open(path, &core, NEURO_MIN_RUNNER_VERSION);
    if (rc != NEURO_OK) {
        fprintf(stderr, "play: open failed: %s (%d)\n", neuro_io_strerror(rc), rc);
        return 3;
    }

    uint64_t n = ncore_synapse_count(&core);
    uint8_t digest[8];
    memset(digest, 0, sizeof(digest));
    (void)ncore_get_digest(&core, digest);

    int digest_ok = -1;   /* -1 = 未提供期望值 */
    char dpath[600];
    snprintf(dpath, sizeof(dpath), "%s.digest", path);
    FILE *df = fopen(dpath, "rb");
    if (df) {
        char hex[64] = {0};
        size_t got = fread(hex, 1, sizeof(hex) - 1, df);
        hex[got] = '\0';
        fclose(df);
        uint8_t want[8];
        if (parse_hex8(hex, want) == 0)
            digest_ok = memcmp(want, digest, 8) == 0 ? 1 : 0;
    }

    uint8_t *fired = (uint8_t *)malloc(n ? (size_t)n : 1);
    if (!fired) { ncore_close(&core); return 4; }
    memset(fired, 1, (size_t)n);

    double input = ncore_tick_input(&core, post, fired, n);
    free(fired);

    if (digest_ok == 0) {
        fprintf(stderr, "play: config_digest mismatch\n");
        ncore_close(&core);
        return 5;
    }

    uint64_t spikes = 0;
    if (ticks > 0) {
        NeuroDyn dyn;
        const SynapseHot *syn = ncore_synapses(&core);
        rc = ndyn_init(&dyn, NULL, syn, n, 0, NULL);
        if (rc != NEURO_OK) {
            fprintf(stderr, "play: dyn init failed: %s\n", neuro_io_strerror(rc));
            ncore_close(&core);
            return 6;
        }
        float *ext = (float *)malloc((size_t)dyn.neuron_count * sizeof(float));
        if (!ext) { ndyn_free(&dyn); ncore_close(&core); return 4; }
        for (uint32_t t = 0; t < ticks; t++) {
            for (uint32_t i = 0; i < dyn.neuron_count; i++)
                ext[i] = (((t + 1u) + i * 7u) % 5u < 2u) ? 30.0f : 0.0f;
            int sp = ndyn_step(&dyn, ext, 0.0);
            if (sp < 0) {
                fprintf(stderr, "play: step failed: %s\n", neuro_io_strerror(sp));
                free(ext);
                ndyn_free(&dyn);
                ncore_close(&core);
                return 6;
            }
        }
        spikes = ndyn_spike_count(&dyn);
        free(ext);
        ndyn_free(&dyn);
    }

    printf("play: blocks=%u synapses=%llu post=%u input=%.6f readonly=%d digest=%02x%02x%02x%02x%02x%02x%02x%02x digest_ok=%d ticks=%u spikes=%llu\n",
           core.map.block_count, (unsigned long long)n, post, input,
           neuro_io_mapping_is_read_only(&core.map),
           digest[0], digest[1], digest[2], digest[3],
           digest[4], digest[5], digest[6], digest[7], digest_ok,
           ticks, (unsigned long long)spikes);

    ncore_close(&core);
    return digest_ok == 0 ? 5 : 0;
}