/* PDc 运行时模块验收：ABI v1、与 core/decode_pdc.h 逐位等价、语义与参数校验。
 *
 * 只链接 runtime/neuro_pdc.c + libm（P1 独立链接）。本地复制 SplitMix64，
 * 以便与 core/test_m0.c 的 PDc 用例使用完全相同的随机序列。
 * 运行时符号带 _rt 后缀，避免与冻结头 decode_pdc.h 的 static inline 同名。
 */
#include "neuro_pdc.h"
#include "decode_pdc.h"

#include <stdio.h>
#include <string.h>
#include <math.h>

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

/* 与 core/seed_bundle.c 完全相同的 SplitMix64 / [0,1)。 */
static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(uint64_t *state) {
    return (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* P1：ABI 与布局。 */
static void test_abi(void) {
    CHECK(neuro_pdc_rt_abi_version() == NEURO_PDC_ABI_VERSION);
    CHECK(NEURO_PDC_ABI_VERSION == 1u);
    CHECK(sizeof(NeuroPdcNeuron) == 16);
    CHECK(NEURO_PDC_MAX_CLASSES == 64);
}

/* P2：与 M0 头文件逐位等价（同输入、同序列、同运算顺序）。 */
static void test_equivalence(void) {
    enum { C = 10, PER = 20, NN = C * PER, TDEC = 50, TRIALS = 300 };
    PdcNeuron core_tab[NN];
    NeuroPdcNeuron rt_tab[NN];
    static uint8_t spikes[TDEC * NN];
    static uint8_t spikes_copy[TDEC * NN];
    uint32_t counts_core[NN], counts_rt[NN];
    float post_core[C], post_rt[C];
    PdcDecoder dc;
    NeuroPdc dr;
    uint64_t rnd = 20261129u;
    int core_errors = 0, rt_errors = 0, mismatch = 0;
    int bad_rc = 0;

    for (int c = 0; c < C; c++) {
        for (int k = 0; k < PER; k++) {
            int idx = c * PER + k;
            core_tab[idx].neuron = (uint32_t)idx;
            core_tab[idx].class_id = (uint32_t)c;
            core_tab[idx].weight = 1.0f;
            core_tab[idx].baseline = 0.03f;
            rt_tab[idx].neuron = (uint32_t)idx;
            rt_tab[idx].class_id = (uint32_t)c;
            rt_tab[idx].weight = 1.0f;
            rt_tab[idx].baseline = 0.03f;
        }
    }
    CHECK(neuro_pdc_init(&dc, core_tab, NN, C, TDEC) == NEURO_OK);
    CHECK(neuro_pdc_rt_init(&dr, rt_tab, NN, C, TDEC) == NEURO_OK);

    for (int t = 0; t < TRIALS; t++) {
        int truec = (int)(splitmix64(&rnd) % (uint64_t)C);
        for (int tick = 0; tick < TDEC; tick++) {
            for (int n = 0; n < NN; n++) {
                double rate = (n / PER == truec) ? 0.08 : 0.03;
                spikes[(size_t)tick * NN + n] =
                    (uniform01(&rnd) < rate) ? (uint8_t)1 : (uint8_t)0;
            }
        }
        memcpy(spikes_copy, spikes, sizeof(spikes));

        int rc1 = neuro_pdc_decode_spikes(&dc, spikes, NN, TDEC, counts_core, post_core);
        int rc2 = neuro_pdc_rt_decode_spikes(&dr, spikes, NN, TDEC, counts_rt, post_rt);
        if (rc1 != NEURO_OK || rc2 != NEURO_OK) { bad_rc = 1; break; }
        if (memcmp(counts_core, counts_rt, sizeof(counts_core)) != 0) mismatch++;
        if (memcmp(post_core, post_rt, sizeof(float) * C) != 0) mismatch++;
        if (memcmp(spikes, spikes_copy, sizeof(spikes)) != 0) mismatch++;

        if (neuro_pdc_argmax(post_core, C) != truec) core_errors++;
        if (neuro_pdc_rt_argmax(post_rt, C) != truec) rt_errors++;
    }

    double err_rate = (double)rt_errors / (double)TRIALS;
    printf("  pdc equiv: trials=%d core_errors=%d rt_errors=%d mismatch=%d err_rate=%.4f\n",
           TRIALS, core_errors, rt_errors, mismatch, err_rate);
    CHECK(bad_rc == 0);
    CHECK(mismatch == 0);
    CHECK(core_errors == rt_errors);
    CHECK(err_rate < 0.05);
}

/* P3：基线扣除、温度、argmax、参数校验。 */
static void test_semantics(void) {
    enum { NN = 60, TDEC = 50 };
    NeuroPdcNeuron tab[NN];
    uint32_t counts[NN];
    float post[2];
    NeuroPdc d;

    for (int i = 0; i < NN; i++) {
        tab[i].neuron = (uint32_t)i;
        tab[i].class_id = (i < 40) ? 0u : 1u;
        tab[i].weight = 1.0f;
        tab[i].baseline = 0.03f;
        counts[i] = 1u;   /* baseline * T_dec = 1.5 -> drive 整流为 0 */
    }
    CHECK(neuro_pdc_rt_init(&d, tab, NN, 2, TDEC) == NEURO_OK);
    CHECK(neuro_pdc_rt_decode_counts(&d, counts, post) == NEURO_OK);
    CHECK(fabsf(post[0] - 0.5f) < 1e-4f);
    CHECK(fabsf(post[1] - 0.5f) < 1e-4f);

    /* 温度 <=0 视为 1：与显式 1 逐位一致。 */
    {
        float p0[2], p1[2];
        d.temperature = 0.0f;
        CHECK(neuro_pdc_rt_decode_counts(&d, counts, p0) == NEURO_OK);
        d.temperature = 1.0f;
        CHECK(neuro_pdc_rt_decode_counts(&d, counts, p1) == NEURO_OK);
        CHECK(memcmp(p0, p1, sizeof(p0)) == 0);
    }

    /* 温度改变后验：分数接近时 temp=0.25 与 temp=1 必须不同。 */
    {
        NeuroPdcNeuron two[2] = {{0u, 0u, 1.0f, 0.0f}, {1u, 1u, 1.0f, 0.0f}};
        NeuroPdc dt;
        uint32_t c2[2] = {5u, 4u};
        float pa[2], pb[2];
        CHECK(neuro_pdc_rt_init(&dt, two, 2, 2, 1) == NEURO_OK);
        dt.temperature = 1.0f;
        CHECK(neuro_pdc_rt_decode_counts(&dt, c2, pa) == NEURO_OK);
        dt.temperature = 0.25f;
        CHECK(neuro_pdc_rt_decode_counts(&dt, c2, pb) == NEURO_OK);
        CHECK(memcmp(pa, pb, sizeof(pa)) != 0);
    }

    /* argmax 平局取最小下标。 */
    {
        float tie[3] = {0.2f, 0.4f, 0.4f};
        CHECK(neuro_pdc_rt_argmax(tie, 3) == 1);
        CHECK(neuro_pdc_rt_argmax(NULL, 3) == -1);
        CHECK(neuro_pdc_rt_argmax(tie, 0) == -1);
    }

    /* init 参数校验。 */
    CHECK(neuro_pdc_rt_init(NULL, tab, NN, 2, TDEC) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_rt_init(&d, tab, NN, 0, TDEC) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_rt_init(&d, tab, NN, 65, TDEC) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_rt_init(&d, tab, NN, 2, 0) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_rt_init(&d, NULL, 2, 2, TDEC) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_rt_init(&d, NULL, 0, 2, TDEC) == NEURO_OK);

    /* decode 参数校验：NULL、class_id 越界、窗口不符。 */
    CHECK(neuro_pdc_rt_init(&d, tab, NN, 2, TDEC) == NEURO_OK);
    CHECK(neuro_pdc_rt_decode_counts(NULL, counts, post) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_rt_decode_counts(&d, NULL, post) == NEURO_E_BAD_ARG);
    CHECK(neuro_pdc_rt_decode_counts(&d, counts, NULL) == NEURO_E_BAD_ARG);
    {
        NeuroPdcNeuron bad[NN];
        memcpy(bad, tab, sizeof(tab));
        bad[0].class_id = 99u;
        NeuroPdc db;
        CHECK(neuro_pdc_rt_init(&db, bad, NN, 2, TDEC) == NEURO_OK);
        CHECK(neuro_pdc_rt_decode_counts(&db, counts, post) == NEURO_E_BAD_ARG);
    }
    {
        static uint8_t spikes[TDEC * NN];
        uint32_t scratch[NN];
        memset(spikes, 0, sizeof(spikes));
        CHECK(neuro_pdc_rt_decode_spikes(&d, spikes, NN, TDEC, scratch, post) == NEURO_OK);
        CHECK(neuro_pdc_rt_decode_spikes(&d, spikes, NN, TDEC - 1, scratch, post) == NEURO_E_BAD_ARG);
        CHECK(neuro_pdc_rt_count_spikes(NULL, NN, TDEC, scratch) == NEURO_E_BAD_ARG);
        CHECK(neuro_pdc_rt_count_spikes(spikes, 0, TDEC, scratch) == NEURO_E_BAD_ARG);
        CHECK(neuro_pdc_rt_count_spikes(spikes, NN, 0, scratch) == NEURO_E_BAD_ARG);
        CHECK(neuro_pdc_rt_count_spikes(spikes, NN, TDEC, NULL) == NEURO_E_BAD_ARG);
    }
}

int main(void) {
    printf("PDc runtime module acceptance\n");
    test_abi();
    test_equivalence();
    test_semantics();
    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
