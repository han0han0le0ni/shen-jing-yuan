/* M7.2 B2：neuro_mem 的独立链接测试。
 * 只链接 runtime/neuro_mem.c + core/neuro_io.c（仅为 neuro_crc32）。
 * 覆盖块 6/7 往返、CRC 拒绝、尺寸/参数错配。 */
#include "neuro_mem.h"
#include "neuro_io.h"

#include <stdio.h>
#include <stdlib.h>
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
    CHECK(neuro_mem_abi_version() == NEURO_MEM_ABI_VERSION, "mem abi version");

    const uint32_t n_pairs = 4, n_units = 3, t_steps = 40;
    uint64_t b6bytes = neuro_mem_slots_bytes(n_pairs, n_units);
    uint8_t *b6 = (uint8_t *)malloc((size_t)b6bytes);
    CHECK(b6 != NULL, "alloc block 6");
    if (!b6) { printf("CHECKS %d FAIL %d\n", g_checks, g_fails); return 1; }

    CHECK(neuro_mem_init_block(b6, b6bytes, n_pairs, n_units, t_steps, 1) == 0,
          "mem init block");
    uint32_t *labels = NULL;
    float *codes = NULL;
    CHECK(neuro_mem_payload(b6, b6bytes, &labels, &codes) == 0, "mem payload");
    if (labels && codes) {
        for (uint32_t q = 0; q < n_pairs; q++) {
            labels[q] = q % 2u;
            for (uint32_t u = 0; u < n_units; u++)
                codes[(size_t)q * n_units + u] = (float)((q + u) % 5u) / 5.0f;
        }
    } else {
        g_checks++; g_fails++; printf("FAIL mem payload pointers\n");
    }
    CHECK(neuro_mem_commit(b6, b6bytes, NEURO_B3_STAGE_ONLINE) == 0,
          "mem commit");

    const uint32_t *rl = NULL;
    const float *rc = NULL;
    uint32_t stage = 0;
    CHECK(neuro_mem_load(b6, b6bytes, n_pairs, n_units, t_steps, &rl, &rc,
                         &stage) == 0,
          "mem load roundtrip");
    CHECK(stage == NEURO_B3_STAGE_ONLINE, "mem stage = online");
    if (rl && rc) {
        CHECK(memcmp(rl, labels, (size_t)n_pairs * 4u) == 0, "mem labels equal");
        CHECK(memcmp(rc, codes, (size_t)n_pairs * n_units * 4u) == 0,
              "mem codes equal");
    }
    uint32_t got_stage = 0;
    CHECK(neuro_mem_get_stage(b6, b6bytes, &got_stage) == 0 &&
              got_stage == NEURO_B3_STAGE_ONLINE,
          "mem get_stage");

    /* payload 篡改 -> payload CRC 拒绝。 */
    b6[sizeof(NeuroMemSlotHeader) + 5] ^= 0x40u;
    CHECK(neuro_mem_load(b6, b6bytes, n_pairs, n_units, t_steps, NULL, NULL,
                         NULL) == NEURO_E_STATE_CORRUPT,
          "mem rejects payload corruption");
    b6[sizeof(NeuroMemSlotHeader) + 5] ^= 0x40u;

    /* 参数错配。 */
    CHECK(neuro_mem_load(b6, b6bytes, n_pairs + 1, n_units, t_steps, NULL,
                         NULL, NULL) == NEURO_E_STATE_MISMATCH,
          "mem rejects n_pairs mismatch");
    CHECK(neuro_mem_load(b6, b6bytes, n_pairs, n_units, t_steps + 1, NULL,
                         NULL, NULL) == NEURO_E_STATE_MISMATCH,
          "mem rejects t_steps mismatch");

    /* 块 7：idf + 类行往返。 */
    const uint32_t n_cls = 2;
    uint64_t b7bytes = neuro_dec_state_bytes(n_units, n_cls);
    uint8_t *b7 = (uint8_t *)malloc((size_t)b7bytes);
    CHECK(b7 != NULL, "alloc block 7");
    if (b7) {
        CHECK(neuro_dec_init_block(b7, b7bytes, n_units, n_cls) == 0,
              "dec init block");
        float idf[3] = {1.0f, 2.0f, 3.0f};
        float rows[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        CHECK(neuro_dec_write(b7, b7bytes, idf, rows, 2.0f, 0.125f,
                              NEURO_B3_STAGE_SLEPT, 1) == 0,
              "dec write ok");
        const float *gi = NULL, *gr = NULL;
        float temp = 0.0f, ece = 0.0f;
        uint32_t dstage = 0, applied = 0;
        CHECK(neuro_dec_load(b7, b7bytes, n_units, n_cls, &gi, &gr, &temp,
                             &ece, &dstage, &applied) == 0,
              "dec load ok");
        CHECK(gi && gr && memcmp(gi, idf, sizeof(idf)) == 0 &&
                  memcmp(gr, rows, sizeof(rows)) == 0,
              "dec payload equal");
        CHECK(temp == 2.0f && ece == 0.125f && dstage == NEURO_B3_STAGE_SLEPT &&
                  applied == 1,
              "dec header fields");
        ((uint8_t *)b7)[sizeof(NeuroDecStateHeader) + 2] ^= 0x10u;
        CHECK(neuro_dec_load(b7, b7bytes, n_units, n_cls, NULL, NULL, NULL,
                             NULL, NULL, NULL) == NEURO_E_STATE_CORRUPT,
              "dec rejects payload corruption");
        free(b7);
    }

    free(b6);
    printf("CHECKS %d FAIL %d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
