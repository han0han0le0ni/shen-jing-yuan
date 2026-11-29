/* M7.2 只读 play：从 stage=3 容器读块 6/7/9，复算干净码读出。
 *
 * 只调用读 API：neuro_io_open/block_data/close、neuro_mem_load、
 * neuro_dec_load/score/argmax、neuro_prim_load。构建时用
 * -ffunction-sections + -Wl,--gc-sections 丢弃同一目标文件里未引用的写函数，
 * 由 build_m7_2.ps1 用 objdump -t 的段索引审计。
 */
#include "neuro_b3.h"
#include "neuro_decode.h"
#include "neuro_mem.h"
#include "neuro_prim.h"
#include "neuro_io.h"

#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: b3_play <container.neuro>\n");
        return 2;
    }

    NeuroMapped map;
    int rc = neuro_io_open(argv[1], &map, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) {
        fprintf(stderr, "b3_play: open failed: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        return 3;
    }
    int readonly = neuro_io_mapping_is_read_only(&map);

    uint64_t bytes = 0;
    const void *b6 = neuro_io_block_data(&map, NEURO_BLOCK_MEMORY_SLOTS, &bytes);
    const uint32_t *labels = NULL;
    const float *codes = NULL;
    uint32_t stage = 0;
    rc = b6 ? neuro_mem_load(b6, bytes, NEURO_B3_N_PAIRS, NEURO_B3_E_NEU,
                             NEURO_B3_T_STEPS, &labels, &codes, &stage)
            : NEURO_E_BAD_BLOCK;
    if (rc != NEURO_OK) {
        fprintf(stderr, "b3_play: memory_slots unavailable: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        neuro_io_close(&map);
        return 4;
    }

    const void *b7 = neuro_io_block_data(&map, NEURO_BLOCK_DECODER_STATE, &bytes);
    const float *idf = NULL;
    const float *rows = NULL;
    float temp = 0.0f, ece = 0.0f;
    uint32_t dstage = 0, idf_applied = 0;
    rc = b7 ? neuro_dec_load(b7, bytes, NEURO_B3_E_NEU, NEURO_B3_N_LAB,
                             &idf, &rows, &temp, &ece, &dstage, &idf_applied)
            : NEURO_E_BAD_BLOCK;
    if (rc != NEURO_OK) {
        fprintf(stderr, "b3_play: decoder_state unavailable: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        neuro_io_close(&map);
        return 4;
    }
    (void)idf;

    const void *b9 = neuro_io_block_data(&map, NEURO_BLOCK_PRIMITIVE_LIBRARY,
                                         &bytes);
    NeuroPrimRecord prim[NEURO_PRIM_COUNT];
    int prim_ok = (b9 && neuro_prim_load(b9, bytes, prim) == 0) ? 1 : 0;

    double score[NEURO_B3_N_LAB];
    uint32_t correct = 0;
    double sum_rate = 0.0;
    uint64_t active = 0;
    for (uint32_t q = 0; q < NEURO_B3_N_PAIRS; q++) {
        const float *code = codes + (size_t)q * NEURO_B3_E_NEU;
        if (neuro_dec_score(rows, NEURO_B3_N_LAB, NEURO_B3_E_NEU, code,
                            score) != 0) {
            neuro_io_close(&map);
            return 5;
        }
        if ((uint32_t)neuro_dec_argmax(score, NEURO_B3_N_LAB) == labels[q])
            correct++;
        for (uint32_t u = 0; u < NEURO_B3_E_NEU; u++) {
            sum_rate += (double)code[u];
            if (code[u] > 0.0f) active++;
        }
    }

    double acc = (double)correct / (double)NEURO_B3_N_PAIRS;
    double mean_rate = sum_rate /
        ((double)NEURO_B3_N_PAIRS * (double)NEURO_B3_K_WTA);
    double active_units = (double)active / (double)NEURO_B3_N_PAIRS;

    printf("PLAY {\"n_pairs\":%u,\"stage\":%u,\"decoder_stage\":%u,"
           "\"idf_applied\":%u,\"temp\":%.1f,\"ece\":%.6f,\"acc\":%.6f,"
           "\"mean_rate_top\":%.6f,\"active_units\":%.3f,\"prim_ok\":%d,"
           "\"abi\":{\"mem\":%u,\"dec\":%u,\"prim\":%u},\"readonly\":%d}\n",
           NEURO_B3_N_PAIRS, stage, dstage, idf_applied, (double)temp,
           (double)ece, acc, mean_rate, active_units, prim_ok,
           neuro_mem_abi_version(), neuro_dec_abi_version(),
           neuro_prim_abi_version(), readonly);

    neuro_io_close(&map);
    return 0;
}
