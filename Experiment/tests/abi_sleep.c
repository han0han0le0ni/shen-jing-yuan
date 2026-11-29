/* M7.2 B2：neuro_sleep 的独立链接测试。
 * 只链接 runtime/neuro_sleep.c + runtime/neuro_decode.c（+ libm）。 */
#include "neuro_sleep.h"
#include "neuro_decode.h"
#include "neuro_io.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            g_fails++;                                                      \
            printf("FAIL %s\n", msg);                                       \
        }                                                                   \
    } while (0)

/* 2 类 × 3 单元；codes 是两条单位基向量。 */
static void init_case(float w[6], const float codes[6]) {
    static const float w0[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    static const float c0[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    memcpy(w, w0, sizeof(w0));
    memcpy((void *)codes, c0, sizeof(c0));
}

int main(void) {
    CHECK(neuro_sleep_abi_version() == NEURO_SLEEP_ABI_VERSION, "sleep abi version");

    float codes[6];
    float w[6];
    NeuroSleepStat st;

    /* 全对：不写入。 */
    init_case(w, codes);
    uint32_t labels_ok[2] = {0, 1};
    CHECK(neuro_sleep_replay(w, 2, 3, codes, labels_ok, 2, 2, &st) == 0,
          "replay ok");
    CHECK(st.rounds == 2 && st.writes == 0, "replay all-correct writes 0");
    CHECK(st.writes_round[0] == 0 && st.writes_round[1] == 0,
          "replay per-round writes 0");

    /* 第 2 条判错：每轮写 1 次。 */
    init_case(w, codes);
    uint32_t labels_bad[2] = {0, 0};
    CHECK(neuro_sleep_replay(w, 2, 3, codes, labels_bad, 2, 3, &st) == 0,
          "replay mismatched ok");
    CHECK(st.writes == 3, "replay writes once per round");
    CHECK(st.writes_round[0] == 1 && st.writes_round[1] == 1 &&
              st.writes_round[2] == 1,
          "replay per-round distribution");
    static const float w0[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    CHECK(memcmp(w, w0, sizeof(w0)) != 0, "replay changed W[target]");

    /* 确定性：同输入两份副本结果逐位相等。 */
    float wa[6], wb[6], ca[6], cb[6];
    init_case(wa, ca);
    init_case(wb, cb);
    NeuroSleepStat sa, sb;
    CHECK(neuro_sleep_replay(wa, 2, 3, ca, labels_bad, 2, 2, &sa) == 0 &&
              neuro_sleep_replay(wb, 2, 3, cb, labels_bad, 2, 2, &sb) == 0,
          "replay two runs ok");
    CHECK(sa.writes == sb.writes && memcmp(wa, wb, sizeof(wa)) == 0,
          "replay bit-identical across runs");

    /* 非法轮次。 */
    init_case(w, codes);
    CHECK(neuro_sleep_replay(w, 2, 3, codes, labels_ok, 2, 0, &st) ==
              NEURO_E_BAD_ARG,
          "replay rounds=0 rejected");
    CHECK(neuro_sleep_replay(w, 2, 3, codes, labels_ok, 2,
                             NEURO_SLEEP_MAX_ROUNDS + 1, &st) ==
              NEURO_E_BAD_ARG,
          "replay rounds>max rejected");

    /* 复诵：同样只补判错项。 */
    init_case(w, codes);
    uint32_t wr = 0;
    CHECK(neuro_sleep_refresh(w, 2, 3, codes, labels_ok, 2, 2, &wr) == 0,
          "refresh all-correct ok");
    CHECK(wr == 0, "refresh all-correct writes 0");
    init_case(w, codes);
    CHECK(neuro_sleep_refresh(w, 2, 3, codes, labels_bad, 2, 2, &wr) == 0,
          "refresh mismatched ok");
    CHECK(wr == 2, "refresh writes once per round");

    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
