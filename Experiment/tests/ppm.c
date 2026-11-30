/* PPm 运行时模块验收（R1–R7）。
 *
 * 机制来源：audit/b3_chain_prereg_2026-11-28.md（10 基元 / 6 状态 / k-hot 签名）。
 * 只链接 runtime/neuro_ppm.c + libm；不接任何默认路径。
 */
#include "neuro_ppm.h"

#include <stdio.h>
#include <string.h>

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

/* 与 core/seed_bundle.c 相同的 SplitMix64。 */
static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(uint64_t *state) {
    return (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* 预注册的 10 条基元（e0..e9），状态 1..5 + END=6。 */
static const NeuroPpmEdge k_edges[10] = {
    {1, 2},  /* e0 */
    {2, 3},  /* e1 */
    {3, 4},  /* e2 */
    {4, 5},  /* e3 */
    {5, 6},  /* e4 */
    {1, 3},  /* e5 */
    {2, 4},  /* e6 */
    {3, 5},  /* e7 */
    {1, 6},  /* e8 */
    {2, 6}   /* e9 */
};

static NeuroPpmGraph make_graph(void) {
    NeuroPpmGraph g;
    g.primitive_count = 10;
    g.state_count = 6;
    g.end_state = 6;
    g.edges = k_edges;
    return g;
}

static void test_abi(void) {
    CHECK(neuro_ppm_abi_version() == NEURO_PPM_ABI_VERSION);
    CHECK(NEURO_PPM_ABI_VERSION == 1u);
    CHECK(sizeof(NeuroPpmEdge) == 8);
}

static void test_graph(void) {
    NeuroPpmGraph g = make_graph();
    CHECK(neuro_ppm_graph_validate(&g) == NEURO_OK);
    CHECK(neuro_ppm_is_terminal(&g, 4) == 1);
    CHECK(neuro_ppm_is_terminal(&g, 8) == 1);
    CHECK(neuro_ppm_is_terminal(&g, 9) == 1);
    CHECK(neuro_ppm_is_terminal(&g, 0) == 0);
    CHECK(neuro_ppm_is_terminal(NULL, 0) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_is_terminal(&g, 10) == NEURO_E_BAD_ARG);

    /* S(e0) = {e1, e6, e9} */
    uint32_t succ[10];
    uint32_t n = 0;
    CHECK(neuro_ppm_successors(&g, 0, succ, 10, &n) == NEURO_OK);
    CHECK(n == 3);
    CHECK(succ[0] == 1 && succ[1] == 6 && succ[2] == 9);
    CHECK(neuro_ppm_successors(&g, 6, succ, 10, &n) == NEURO_OK); /* e6: 2->4 */
    CHECK(n == 1 && succ[0] == 3);                                  /* S(e6)={e3} */
    CHECK(neuro_ppm_successors(&g, 2, succ, 10, &n) == NEURO_OK);   /* e2: 3->4 */
    CHECK(n == 1 && succ[0] == 3);                                  /* S(e2)={e3} */
    CHECK(neuro_ppm_successors(&g, 4, succ, 10, &n) == NEURO_OK);   /* terminal */
    CHECK(n == 0);
    CHECK(neuro_ppm_successors(&g, 10, succ, 10, &n) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_successors(&g, 0, NULL, 3, &n) == NEURO_E_BAD_ARG);

    /* 非法图 */
    NeuroPpmGraph bad = g;
    NeuroPpmEdge bad_edges[10];
    memcpy(bad_edges, k_edges, sizeof(k_edges));
    bad_edges[0].pre = 0;
    bad.edges = bad_edges;
    CHECK(neuro_ppm_graph_validate(&bad) == NEURO_E_BAD_ARG);
    memcpy(bad_edges, k_edges, sizeof(k_edges));
    bad_edges[0].post = 7;
    CHECK(neuro_ppm_graph_validate(&bad) == NEURO_E_BAD_ARG);
    bad = g;
    bad.state_count = 1;
    CHECK(neuro_ppm_graph_validate(&bad) == NEURO_E_BAD_ARG);
    bad = g;
    bad.end_state = 0;
    CHECK(neuro_ppm_graph_validate(&bad) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_graph_validate(NULL) == NEURO_E_BAD_ARG);
}

static void test_chain(void) {
    NeuroPpmGraph g = make_graph();
    uint32_t legal[5] = {0, 1, 2, 3, 4};
    uint32_t bad_adj[2] = {0, 2};
    uint32_t after_end[2] = {8, 0};
    uint32_t single_end[1] = {9};
    uint32_t single_end2[1] = {4};

    CHECK(neuro_ppm_chain_valid(&g, legal, 5, 5) == NEURO_OK);
    CHECK(neuro_ppm_chain_valid(&g, legal, 5, 4) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_chain_valid(&g, bad_adj, 2, 5) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_chain_valid(&g, after_end, 2, 5) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_chain_valid(&g, single_end, 1, 5) == NEURO_OK);
    CHECK(neuro_ppm_chain_valid(&g, single_end2, 1, 5) == NEURO_OK);
    CHECK(neuro_ppm_chain_valid(&g, legal, 0, 5) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_chain_valid(&g, NULL, 1, 5) == NEURO_E_BAD_ARG);
    uint32_t out_of_range[1] = {10};
    CHECK(neuro_ppm_chain_valid(&g, out_of_range, 1, 5) == NEURO_E_BAD_ARG);
}

/* 小例子手算 W：D=8,k=2，3 基元。 */
static void test_assoc_small(void) {
    static const NeuroPpmEdge edges[3] = {{1, 2}, {2, 3}, {1, 3}};
    NeuroPpmGraph g = {3, 3, 3, edges};

    static const uint8_t sig[3 * 8] = {
        1, 1, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 1, 0, 0
    };
    NeuroPpmSignatures s = {8, 2, 3, sig};
    float w[8 * 8];
    float m[8];
    memset(w, 0x7f, sizeof(w));   /* 确保被覆盖 */
    CHECK(neuro_ppm_signatures_validate(&s) == NEURO_OK);
    CHECK(neuro_ppm_build_assoc(&g, &s, w, m) == NEURO_OK);

    int bad = 0;
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            float expect = 0.0f;
            if ((i == 2 || i == 3) && (j == 0 || j == 1)) expect = 0.5f;
            if (w[i * 8 + j] != expect) bad++;
        }
    }
    CHECK(bad == 0);

    /* 终止基元与死端不贡献：m_p=0。 */
    CHECK(neuro_ppm_build_assoc(&g, &s, w, NULL) == NEURO_E_BAD_ARG);
    NeuroPpmSignatures mismatch = s;
    mismatch.count = 2;
    CHECK(neuro_ppm_build_assoc(&g, &mismatch, w, m) == NEURO_E_BAD_ARG);
}

static void test_signatures(void) {
    uint8_t sig[2 * 4] = {1, 0, 1, 0, 0, 1, 0, 1};
    NeuroPpmSignatures s = {4, 2, 2, sig};
    CHECK(neuro_ppm_signatures_validate(&s) == NEURO_OK);

    uint8_t bad_val[8] = {1, 0, 1, 0, 0, 1, 0, 2};
    NeuroPpmSignatures bv = {4, 2, 2, bad_val};
    CHECK(neuro_ppm_signatures_validate(&bv) == NEURO_E_BAD_ARG);

    uint8_t bad_k[8] = {1, 0, 0, 0, 0, 1, 0, 1};
    NeuroPpmSignatures bk = {4, 3, 2, bad_k};
    CHECK(neuro_ppm_signatures_validate(&bk) == NEURO_E_BAD_ARG);

    uint8_t dup[8] = {1, 0, 1, 0, 1, 0, 1, 0};
    NeuroPpmSignatures dp = {4, 2, 2, dup};
    CHECK(neuro_ppm_signatures_validate(&dp) == NEURO_E_BAD_ARG);

    NeuroPpmSignatures bad_dim = {4, 5, 2, sig};
    CHECK(neuro_ppm_signatures_validate(&bad_dim) == NEURO_E_BAD_ARG);
    NeuroPpmSignatures zero = {0, 0, 0, NULL};
    CHECK(neuro_ppm_signatures_validate(&zero) == NEURO_E_BAD_ARG);
}

/* 生成 R2.3 统计：5 seed × 200 链，视界 5。 */
static void test_generation(void) {
    enum { DIM = 1024, K = 64, COUNT = 10, TRIALS = 200, HORIZON = 5 };
    static uint8_t sig[COUNT * DIM];
    static float w[DIM * DIM];
    static float m[DIM];
    static float h[DIM];
    static uint32_t chain[HORIZON];

    NeuroPpmGraph g = make_graph();
    const uint64_t seeds[5] = {501, 502, 503, 504, 505};

    for (int si = 0; si < 5; si++) {
        uint64_t rng = seeds[si];
        memset(sig, 0, sizeof(sig));
        for (int p = 0; p < COUNT; p++) {
            uint8_t *row = sig + p * DIM;
            int unique = 0;
            while (!unique) {
                memset(row, 0, DIM);
                for (int k = 0; k < K; k++) {
                    uint32_t idx;
                    do {
                        idx = (uint32_t)(uniform01(&rng) * (double)DIM);
                    } while (idx >= DIM || row[idx]);
                    row[idx] = 1;
                }
                unique = 1;
                for (int q = 0; q < p; q++) {
                    if (memcmp(row, sig + q * DIM, DIM) == 0) { unique = 0; break; }
                }
            }
        }
        NeuroPpmSignatures s = {DIM, K, COUNT, sig};
        CHECK(neuro_ppm_signatures_validate(&s) == NEURO_OK);
        CHECK(neuro_ppm_build_assoc(&g, &s, w, m) == NEURO_OK);

        uint64_t transitions = 0, transitions_ok = 0;
        uint64_t chains_ok = 0, chains_term = 0, chains_loop = 0;

        for (int t = 0; t < TRIALS; t++) {
            uint32_t start = (uint32_t)(uniform01(&rng) * (double)COUNT);
            if (start >= COUNT) start = COUNT - 1;

            uint32_t len = 0;
            CHECK(neuro_ppm_generate(&g, &s, w, start, HORIZON,
                                     chain, &len, h) == NEURO_OK);
            CHECK(len >= 1 && len <= HORIZON);
            CHECK(neuro_ppm_chain_valid(&g, chain, len, HORIZON) == NEURO_OK);

            int terminal = neuro_ppm_is_terminal(&g, chain[len - 1]);
            if (terminal) chains_term++;

            int looped = 0;
            for (uint32_t i = 0; i < len && !looped; i++)
                for (uint32_t j = i + 1; j < len; j++)
                    if (chain[i] == chain[j]) { looped = 1; break; }
            if (looped) chains_loop++;
            if (terminal && !looped) chains_ok++;

            for (uint32_t i = 0; i + 1 < len; i++) {
                transitions++;
                if (k_edges[chain[i]].post == k_edges[chain[i + 1]].pre)
                    transitions_ok++;
            }
        }

        printf("  seed=%llu trials=%d trans=%llu/%llu chain=%llu term=%llu loop=%llu\n",
               (unsigned long long)seeds[si], TRIALS,
               (unsigned long long)transitions_ok,
               (unsigned long long)transitions,
               (unsigned long long)chains_ok,
               (unsigned long long)chains_term,
               (unsigned long long)chains_loop);

        CHECK(transitions == transitions_ok);
        CHECK(chains_ok == TRIALS);
        CHECK(chains_term == TRIALS);
        CHECK(chains_loop == 0);
    }

    /* 终止起点不得多走一步（预注册补充 1.1）。 */
    {
        NeuroPpmSignatures s = {DIM, K, COUNT, sig};
        CHECK(neuro_ppm_build_assoc(&g, &s, w, m) == NEURO_OK);
        uint32_t len = 0;
        CHECK(neuro_ppm_generate(&g, &s, w, 4, HORIZON, chain, &len, h) == NEURO_OK);
        CHECK(len == 1 && chain[0] == 4);
        CHECK(neuro_ppm_generate(&g, &s, w, 0, 0, chain, &len, h) == NEURO_E_BAD_ARG);
        CHECK(neuro_ppm_generate(&g, &s, w, COUNT, HORIZON, chain, &len, h) == NEURO_E_BAD_ARG);
        uint32_t dummy = 0;
        CHECK(neuro_ppm_step(&g, &s, w, 4, h, &dummy) == NEURO_E_BAD_ARG);
    }
}

static void test_intent(void) {
    NeuroPpmIntent slots[4];
    NeuroPpmIntent out;
    memset(slots, 0, sizeof(slots));

    CHECK(neuro_ppm_intent_put(slots, 4, 7, 2, 0.75f, 100, 50) == NEURO_OK);
    CHECK(neuro_ppm_intent_get(slots, 4, 7, 149, &out) == NEURO_OK);
    CHECK(out.intent_id == 7 && out.type == 2 && out.created_tick == 100);
    CHECK(out.ttl_ticks == 50 && out.confidence > 0.749f && out.confidence < 0.751f);
    CHECK(neuro_ppm_intent_get(slots, 4, 7, 150, &out) == NEURO_E_BAD_ARG); /* 窗口右开 */
    CHECK(neuro_ppm_intent_get(slots, 4, 7, 99, &out) == NEURO_E_BAD_ARG);  /* 时间回退 */
    CHECK(neuro_ppm_intent_get(slots, 4, 8, 120, &out) == NEURO_E_BAD_ARG); /* 未命中 */

    /* 同 id 刷新 */
    CHECK(neuro_ppm_intent_put(slots, 4, 7, 1, 0.5f, 200, 10) == NEURO_OK);
    CHECK(neuro_ppm_intent_get(slots, 4, 7, 205, &out) == NEURO_OK);
    CHECK(out.type == 1 && out.created_tick == 200);
    CHECK(neuro_ppm_intent_get(slots, 4, 7, 210, &out) == NEURO_E_BAD_ARG);

    /* 一次性消费 */
    CHECK(neuro_ppm_intent_put(slots, 4, 9, 0, 0.25f, 300, 100) == NEURO_OK);
    CHECK(neuro_ppm_intent_consume(slots, 4, 9, 301, &out) == NEURO_OK);
    CHECK(neuro_ppm_intent_get(slots, 4, 9, 302, &out) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_intent_consume(slots, 4, 9, 303, &out) == NEURO_E_BAD_ARG);

    /* 容量满：不写入、不驱逐 */
    NeuroPpmIntent small[2];
    memset(small, 0, sizeof(small));
    CHECK(neuro_ppm_intent_put(small, 2, 1, 0, 0.1f, 0, 100) == NEURO_OK);
    CHECK(neuro_ppm_intent_put(small, 2, 2, 0, 0.2f, 0, 100) == NEURO_OK);
    CHECK(neuro_ppm_intent_put(small, 2, 3, 0, 0.3f, 0, 100) == NEURO_E_BAD_ARG);
    CHECK(small[0].intent_id == 1 && small[1].intent_id == 2);

    /* 过期槽可复用 */
    CHECK(neuro_ppm_intent_put(small, 2, 3, 0, 0.3f, 100, 100) == NEURO_OK);
    CHECK((small[0].intent_id == 3 && small[0].valid) ||
          (small[1].intent_id == 3 && small[1].valid));

    /* 参数校验 */
    CHECK(neuro_ppm_intent_put(NULL, 4, 1, 0, 0.0f, 0, 10) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_intent_put(slots, 0, 1, 0, 0.0f, 0, 10) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_intent_put(slots, NEURO_PPM_MAX_INTENTS + 1, 1, 0, 0.0f, 0, 10)
          == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_intent_get(NULL, 4, 1, 0, &out) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_intent_get(slots, 4, 1, 0, NULL) == NEURO_E_BAD_ARG);
    CHECK(neuro_ppm_intent_consume(slots, 4, 1, 0, NULL) == NEURO_E_BAD_ARG);
}

int main(void) {
    printf("PPm runtime module acceptance\n");
    test_abi();
    test_graph();
    test_chain();
    test_signatures();
    test_assoc_small();
    test_generation();
    test_intent();
    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
