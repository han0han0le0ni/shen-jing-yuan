/* PDc 接入 B3 的验收单元测试（Q2/Q3/Q4）与端到端驱动（Q1/Q5）。
 *
 * 单元模式（默认）只链接 runtime/neuro_b3_pdc.c + runtime/neuro_pdc.c + libm；
 * 端到端模式（-DPDC_B3_E2E）额外链接完整 B3 运行时，由 build_pdc_b3.ps1 驱动。
 * 预注册：audit/pdc_b3_prereg_2026-11-30.md。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "neuro_b3_pdc.h"

#ifdef PDC_B3_E2E
#include "neuro_b3.h"
#include "container_neuro.h"
#include "neuro_io.h"
#else
#include "neuro_pdc.h"
#include "decode_pdc.h"
#endif

/* ------------------------------------------------------------ common rng */

#ifndef PDC_B3_E2E

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ================================================================ unit Q2-Q4 */

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            g_fails++;                                                      \
            printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                   \
    } while (0)

static float         g_w[NEURO_B3_PDC_TABLE_COUNT];
static NeuroPdcNeuron g_tab[NEURO_B3_PDC_TABLE_COUNT];
static PdcNeuron      g_core[NEURO_B3_PDC_TABLE_COUNT];

/* Q2：表来源唯一（D1/D2）。 */
static void test_q2_table(void) {
    const uint32_t n = NEURO_B3_PDC_TABLE_COUNT;
    for (uint32_t r = 0; r < n; r++) {
        int64_t v = (int64_t)r * 37 % 101 - 50;
        g_w[r] = (float)v / 101.0f;
        g_tab[r].neuron = 0xFFFFFFFFu;
        g_tab[r].class_id = 0xFFFFFFFFu;
        g_tab[r].weight = 12345.0f;
        g_tab[r].baseline = 1.0f;
    }

    CHECK(neuro_b3_pdc_build_table(NULL, g_tab) == NEURO_E_BAD_ARG);
    CHECK(neuro_b3_pdc_build_table(g_w, NULL) == NEURO_E_BAD_ARG);
    CHECK(neuro_b3_pdc_build_table(g_w, g_tab) == NEURO_OK);

    CHECK(n == 81920u);
    CHECK(g_tab[0].neuron == 0u);
    CHECK(g_tab[0].class_id == 0u);
    CHECK(g_tab[0].weight == g_w[0]);
    CHECK(g_tab[0].baseline == 0.0f);

    CHECK(g_tab[n - 1].neuron == 8191u);
    CHECK(g_tab[n - 1].class_id == 9u);
    CHECK(g_tab[n - 1].weight == g_w[n - 1]);
    CHECK(g_tab[n - 1].baseline == 0.0f);

    /* 每 997 行抽 1 行全字段比对。 */
    uint32_t bad = 0, sampled = 0;
    for (uint32_t r = 0; r < n; r += 997) {
        uint32_t k = r / NEURO_B3_PDC_E_NEU;
        uint32_t j = r % NEURO_B3_PDC_E_NEU;
        sampled++;
        if (g_tab[r].neuron != j || g_tab[r].class_id != k ||
            g_tab[r].weight != g_w[r] || g_tab[r].baseline != 0.0f)
            bad++;
    }
    CHECK(sampled > 80u);
    CHECK(bad == 0);
    printf("  Q2 table: rows=%u sampled=%u bad=%u\n", n, sampled, bad);
}

/* Q3：解码等价（300 组计数向量，含全 0、全 40、单点、随机）。 */
static void test_q3_decode(void) {
    const uint32_t n = NEURO_B3_PDC_TABLE_COUNT;
    for (uint32_t r = 0; r < n; r++) {
        uint32_t k = r / NEURO_B3_PDC_E_NEU;
        uint32_t j = r % NEURO_B3_PDC_E_NEU;
        g_core[r].neuron = j;
        g_core[r].class_id = k;
        g_core[r].weight = g_w[r];
        g_core[r].baseline = 0.0f;
        g_tab[r].neuron = j;
        g_tab[r].class_id = k;
        g_tab[r].weight = g_w[r];
        g_tab[r].baseline = 0.0f;
    }

    PdcDecoder dc;
    NeuroPdc dr;
    CHECK(neuro_pdc_init(&dc, g_core, n, NEURO_B3_PDC_N_LAB,
                         NEURO_B3_PDC_T_DEC) == NEURO_OK);
    CHECK(neuro_pdc_rt_init(&dr, g_tab, n, NEURO_B3_PDC_N_LAB,
                            NEURO_B3_PDC_T_DEC) == NEURO_OK);

    static uint32_t counts[NEURO_B3_PDC_E_NEU];
    float pc[NEURO_B3_PDC_N_LAB], pr[NEURO_B3_PDC_N_LAB];
    float pb[NEURO_B3_PDC_N_LAB];
    uint64_t rnd = 20261130u;
    uint32_t mismatch_core = 0, mismatch_rt = 0, bad_rc = 0;

    for (uint32_t trial = 0; trial < 300u; trial++) {
        if (trial == 0u) {
            memset(counts, 0, sizeof(counts));
        } else if (trial == 1u) {
            for (uint32_t j = 0; j < NEURO_B3_PDC_E_NEU; j++)
                counts[j] = NEURO_B3_PDC_T_DEC;
        } else if (trial == 2u) {
            memset(counts, 0, sizeof(counts));
            counts[123] = NEURO_B3_PDC_T_DEC;
        } else if (trial == 3u) {
            memset(counts, 0, sizeof(counts));
            counts[7000] = 17u;
        } else {
            for (uint32_t j = 0; j < NEURO_B3_PDC_E_NEU; j++)
                counts[j] = (uint32_t)(splitmix64(&rnd) %
                                       (uint64_t)(NEURO_B3_PDC_T_DEC + 1u));
        }

        int rc1 = neuro_pdc_decode_counts(&dc, counts, pc);
        int rc2 = neuro_pdc_rt_decode_counts(&dr, counts, pr);
        int rc3 = neuro_b3_pdc_decode(g_tab, n, counts, pb);
        if (rc1 != NEURO_OK || rc2 != NEURO_OK || rc3 != NEURO_OK) {
            bad_rc++;
            continue;
        }
        if (memcmp(pc, pb, sizeof(pc)) != 0) mismatch_core++;
        if (memcmp(pr, pb, sizeof(pb)) != 0) mismatch_rt++;
    }
    CHECK(bad_rc == 0);
    CHECK(mismatch_core == 0);
    CHECK(mismatch_rt == 0);
    printf("  Q3 decode: trials=300 bad_rc=%u mismatch_core=%u mismatch_rt=%u\n",
           bad_rc, mismatch_core, mismatch_rt);
}

/* Q4：计数整数性（600 试次 × 8192 单元 bad_counts == 0，且违例可检出）。 */
static void test_q4_counts(void) {
    static float a[NEURO_B3_PDC_E_NEU];
    static uint32_t counts[NEURO_B3_PDC_E_NEU], want[NEURO_B3_PDC_E_NEU];
    uint64_t rnd = 77u;
    uint32_t total_bad = 0, mismatch = 0;

    for (uint32_t trial = 0; trial < 600u; trial++) {
        for (uint32_t j = 0; j < NEURO_B3_PDC_E_NEU; j++) {
            uint32_t c = (uint32_t)(splitmix64(&rnd) %
                                    (uint64_t)(NEURO_B3_PDC_T_DEC + 1u));
            want[j] = c;
            a[j] = (float)c / (float)NEURO_B3_PDC_T_DEC;
        }
        uint32_t bad = 0;
        int rc = neuro_b3_pdc_counts_from_rates(a, NEURO_B3_PDC_E_NEU,
                                                counts, &bad);
        if (rc != NEURO_OK || bad != 0) total_bad += bad + (rc != NEURO_OK);
        if (memcmp(counts, want, sizeof(want)) != 0) mismatch++;
    }
    CHECK(total_bad == 0);
    CHECK(mismatch == 0);
    printf("  Q4 counts: trials=600 units=%u bad=%u mismatch=%u\n",
           (unsigned)NEURO_B3_PDC_E_NEU, total_bad, mismatch);

    /* 容差 1e-4：边界内不报，越界必报。 */
    for (uint32_t j = 0; j < NEURO_B3_PDC_E_NEU; j++) a[j] = 0.0f;
    uint32_t bad = 0;
    a[0] = (float)((2.0 + 5e-5) / 40.0);
    CHECK(neuro_b3_pdc_counts_from_rates(a, NEURO_B3_PDC_E_NEU, counts, &bad) == NEURO_OK);
    CHECK(bad == 0 && counts[0] == 2u);

    bad = 0;
    a[0] = (float)((2.0 + 5e-4) / 40.0);
    CHECK(neuro_b3_pdc_counts_from_rates(a, NEURO_B3_PDC_E_NEU, counts, &bad) == NEURO_OK);
    CHECK(bad == 1);

    bad = 0;
    a[0] = 41.0f / 40.0f;   /* 上界 40 越界 */
    CHECK(neuro_b3_pdc_counts_from_rates(a, NEURO_B3_PDC_E_NEU, counts, &bad) == NEURO_OK);
    CHECK(bad == 1 && counts[0] == NEURO_B3_PDC_T_DEC);

    bad = 0;
    CHECK(neuro_b3_pdc_counts_from_rates(NULL, 4, counts, &bad) == NEURO_E_BAD_ARG);
    CHECK(neuro_b3_pdc_counts_from_rates(a, 4, NULL, &bad) == NEURO_E_BAD_ARG);
    CHECK(neuro_b3_pdc_counts_from_rates(a, 4, counts, NULL) == NEURO_E_BAD_ARG);
}

int main(void) {
    printf("PDc -> B3 shadow acceptance (unit Q2/Q3/Q4)\n");
    test_q2_table();
    test_q3_decode();
    test_q4_counts();
    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

#else /* PDC_B3_E2E */

/* ================================================================ e2e Q1/Q5 */

static void print_metric(const char *mode, uint64_t seed,
                         const NeuroB3Metrics *m) {
    printf("METRIC {\"mode\":\"%s\",\"seed\":%llu,\"abi_version\":%u,"
           "\"stage\":%u,\"n_pairs\":%u,",
           mode, (unsigned long long)seed, m->abi_version, m->stage, m->n_pairs);
    printf("\"before\":%.6f,\"after\":%.6f,", m->before, m->after);
    printf("\"ece_before\":%.6f,\"ece_after\":%.6f,", m->ece_before, m->ece_after);
    printf("\"temp_before\":%.1f,\"temp_after\":%.1f,", m->temp_before, m->temp_after);
    printf("\"clean_before\":%.6f,\"clean_after\":%.6f,",
           m->clean_before, m->clean_after);
    printf("\"clean_inter\":%.6f,\"noisy_inter\":%.6f,",
           m->clean_inter, m->noisy_inter);
    printf("\"writes\":%u,\"writes_online\":%u,\"writes_sleep\":%u,",
           m->writes_total, m->writes_online, m->writes_sleep);
    printf("\"writes_refresh\":%u,\"writes_round\":[", m->writes_refresh);
    for (int i = 0; i < 16; i++)
        printf("%s%u", i ? "," : "", m->writes_round[i]);
    printf("],");
    printf("\"mean_rate_top\":%.6f,\"active_units\":%.3f,", m->mean_rate_top,
           m->active_units);
    printf("\"crc_w\":\"%08x\",\"crc_slots\":\"%08x\",\"crc_dec\":\"%08x\",",
           m->crc_weight, m->crc_slots, m->crc_decoder);
    printf("\"container_bytes\":%llu,", (unsigned long long)m->container_bytes);
    printf("\"wall_ms\":0,\"rss_peak_mb\":0.0}\n");
}

static void print_pdc(const NeuroB3PdcMetrics *pm) {
    printf("PDCMETRIC {\"abi_version\":%u,\"calls\":%u,\"bad_counts\":%u,"
           "\"crc_posterior\":\"%08x\",\"class_count\":%u,\"table_count\":%u,"
           "\"T_dec\":%u,\"trials\":[",
           pm->abi_version, pm->calls, pm->bad_counts, pm->crc_posterior,
           pm->class_count, pm->table_count, pm->T_dec);
    for (int i = 0; i < 5; i++) printf("%s%u", i ? "," : "", pm->trials[i]);
    printf("],\"acc\":[");
    for (int i = 0; i < 5; i++) printf("%s%.6f", i ? "," : "", pm->acc[i]);
    printf("],\"ece_t1_pre_calib\":%.6f,\"ece_t1_post_calib\":%.6f}\n",
           pm->ece_t1_pre_calib, pm->ece_t1_post_calib);
}

static int cmd_build(const char *path, uint64_t seed) {
    int rc = neuro_b3_build_container(path, seed);
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        return 1;
    }
    printf("OK built %s seed=%llu\n", path, (unsigned long long)seed);
    return 0;
}

static int cmd_train(const char *path, int shadow, uint64_t seed,
                     const char *ckpt) {
    NeuroB3Metrics m;
    NeuroB3PdcMetrics pm;
    int rc = shadow ? neuro_b3_run_pdc_shadow(path, ckpt, 0, &m, &pm)
                    : neuro_b3_run(path, ckpt, 0, &m);
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        return 1;
    }
    print_metric(shadow ? "shadow" : "default", seed, &m);
    if (shadow) print_pdc(&pm);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: pdc_b3_e2e build <path> <seed>\n"
                        "       pdc_b3_e2e train <path> <shadow 0|1> [seed] [ckpt]\n");
        return 2;
    }
    if (strcmp(argv[1], "build") == 0) {
        if (argc < 4) return 2;
        return cmd_build(argv[2], strtoull(argv[3], NULL, 10));
    }
    if (strcmp(argv[1], "train") == 0) {
        if (argc < 4) return 2;
        int shadow = atoi(argv[3]);
        uint64_t seed = argc > 4 ? strtoull(argv[4], NULL, 10) : 0;
        const char *ckpt = argc > 5 ? argv[5] : NULL;
        return cmd_train(argv[2], shadow, seed, ckpt);
    }
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 2;
}

#endif /* PDC_B3_E2E */
