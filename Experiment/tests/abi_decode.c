/* M7.2 B2：neuro_decode 的独立链接测试。
 * 只链接 runtime/neuro_decode.c（+ libm），不引入任何其他运行体。 */
#include "neuro_decode.h"

#include <math.h>
#include <stdio.h>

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

int main(void) {
    CHECK(neuro_dec_abi_version() == NEURO_DECODE_ABI_VERSION, "decode abi version");

    /* argmax：平局取下标最小者。 */
    double tie[3] = {1.0, 2.0, 2.0};
    CHECK(neuro_dec_argmax(tie, 3) == 1, "argmax tie -> smallest index");

    /* score：行归一化后点积。 */
    float w[4] = {3.0f, 4.0f, 1.0f, 0.0f};
    float a[2] = {3.0f, 4.0f};
    double s[2] = {0.0, 0.0};
    CHECK(neuro_dec_score(w, 2, 2, a, s) == 0, "score returns 0");
    CHECK(fabs(s[0] - 5.0) < 1e-9, "score row0 = (3*3+4*4)/5");
    CHECK(fabs(s[1] - 3.0) < 1e-9, "score row1 = (1*3+0*4)/1");

    /* softmax 置信度：均匀分数 = 1/n；温度越大越平坦。 */
    double flat[4] = {0.0, 0.0, 0.0, 0.0};
    CHECK(fabs(neuro_dec_softmax_conf(flat, 4, 1.0f) - 0.25) < 1e-6,
          "softmax uniform = 1/n");
    double sharp[2] = {10.0, 0.0};
    float c_low = neuro_dec_softmax_conf(sharp, 2, 0.5f);
    float c_high = neuro_dec_softmax_conf(sharp, 2, 8.0f);
    CHECK(c_high > c_low, "larger temperature sharpens confidence (score*temp)");

    /* ECE：末桶包含 >=1.0；完美且全对 = 0，自信全错 = 1。 */
    float conf1[2] = {1.0f, 1.0f};
    uint8_t right[2] = {1, 1};
    uint8_t wrong[2] = {0, 0};
    CHECK(neuro_dec_ece(conf1, right, 2, 10) == 0.0f, "ece perfect = 0");
    CHECK(fabs(neuro_dec_ece(conf1, wrong, 2, 10) - 1.0f) < 1e-6,
          "ece confident-wrong = 1 (last bin holds >=1.0)");

    /* idf：g[u]=log1p(n/df)；W 按列缩放一次；重复调用会再次缩放（可探测）。 */
    float w_idf[2] = {1.0f, 1.0f};
    float codes[4] = {1.0f, 0.0f, 1.0f, 0.0f};
    float idf[2] = {0.0f, 0.0f};
    neuro_dec_idf_apply(w_idf, 1, 2, codes, 2, idf);
    CHECK(fabs(idf[0] - log(2.0)) < 1e-6, "idf df=2 -> log(2)");
    CHECK(fabs(idf[1] - log1p(2.0)) < 1e-6, "idf df=0 -> log1p(2)");
    CHECK(fabs(w_idf[0] - log(2.0)) < 1e-6 && fabs(w_idf[1] - log1p(2.0)) < 1e-6,
          "idf applied once");
    float w_twice[2] = {1.0f, 1.0f};
    neuro_dec_idf_apply(w_twice, 1, 2, codes, 2, idf);
    neuro_dec_idf_apply(w_twice, 1, 2, codes, 2, idf);
    CHECK(fabs(w_twice[0] - log(2.0) * log(2.0)) < 1e-6,
          "second idf application scales again");

    /* 温度网格：返回网格内值、ECE 非负、两次调用一致。 */
    double scores[4] = {2.0, 0.0, 0.0, 2.0};
    uint8_t correct[2] = {1, 0};
    float t1 = 0.0f, e1 = 0.0f, t2 = 0.0f, e2 = 0.0f;
    CHECK(neuro_dec_select_temp(scores, correct, 2, 2, &t1, &e1) == 0,
          "select_temp returns 0");
    CHECK(neuro_dec_select_temp(scores, correct, 2, 2, &t2, &e2) == 0,
          "select_temp deterministic call");
    CHECK(t1 == t2 && e1 == e2, "select_temp repeatable");
    CHECK(e1 >= 0.0f && e1 <= 1.0f, "select_temp ece in [0,1]");
    int in_grid = 0;
    for (uint32_t i = 0; i < NEURO_B3_N_TEMPS; i++)
        if (t1 == neuro_b3_temps[i]) in_grid = 1;
    CHECK(in_grid, "select_temp returns a grid temperature");

    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
