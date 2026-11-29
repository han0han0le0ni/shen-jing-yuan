/* M7.2 B2：neuro_prim 的独立链接测试。
 * 只链接 runtime/neuro_prim.c（libc + 错误码），不依赖容器。 */
#include "neuro_prim.h"
#include "neuro_io.h"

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

int main(void) {
    CHECK(neuro_prim_abi_version() == NEURO_PRIM_ABI_VERSION, "prim abi version");
    CHECK(neuro_prim_bytes() == NEURO_PRIM_COUNT * sizeof(NeuroPrimRecord),
          "prim bytes = 10 x 32");

    uint8_t buf[NEURO_PRIM_COUNT * sizeof(NeuroPrimRecord)];
    memset(buf, 0xEE, sizeof(buf));
    CHECK(neuro_prim_write(buf, sizeof(buf)) == 0, "prim write ok");

    NeuroPrimRecord out[NEURO_PRIM_COUNT];
    memset(out, 0, sizeof(out));
    CHECK(neuro_prim_load(buf, sizeof(buf), out) == 0, "prim load ok");
    int names_ok = 1;
    for (uint32_t i = 0; i < NEURO_PRIM_COUNT; i++) {
        char want[24];
        snprintf(want, sizeof(want), "label_%u", i);
        if (out[i].class_id != i || out[i].primitive_id != i + 1u ||
            strcmp(out[i].display_name, want) != 0)
            names_ok = 0;
    }
    CHECK(names_ok, "prim records class/primitive/name");

    /* class_id 被篡改必须拒绝。 */
    uint8_t bad[NEURO_PRIM_COUNT * sizeof(NeuroPrimRecord)];
    memcpy(bad, buf, sizeof(bad));
    NeuroPrimRecord *r = (NeuroPrimRecord *)bad;
    r[3].class_id = 99;
    CHECK(neuro_prim_load(bad, sizeof(bad), out) == NEURO_E_STATE_CORRUPT,
          "prim rejects corrupted class_id");

    /* 尺寸不足必须拒绝。 */
    CHECK(neuro_prim_load(buf, sizeof(buf) - 1, out) == NEURO_E_BAD_ARG,
          "prim rejects short block");
    CHECK(neuro_prim_write(buf, sizeof(buf) - 1) == NEURO_E_BAD_ARG,
          "prim write rejects short block");

    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
