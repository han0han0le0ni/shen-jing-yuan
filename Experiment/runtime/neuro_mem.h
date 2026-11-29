/* M7.1 冷块 6/7：记忆槽与解码器状态。
 *
 * 块 6 memory_slots：头 + labels[n_pairs] u32 + codes[n_pairs*n_units] f32。
 * 块 7 decoder_state：头 + idf[n_units] f32 + rows[n_classes*n_units] f32。
 * 均为未压缩冷块；头部自带 payload CRC，加载时校验。
 */
#ifndef NEURO_MEM_B3_H
#define NEURO_MEM_B3_H

#include <stdint.h>
#include <stddef.h>

/* M7.2 C ABI v1：块 6/7 编解码；唯一外部依赖是 neuro_crc32。 */
#define NEURO_MEM_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

#define NEURO_MEM_SLOT_VERSION 1u
#define NEURO_DEC_STATE_VERSION 1u

/* 阶段：0 构建完成 / 1 在线完成 / 2 睡眠+idf 完成 / 3 评估完成 */
enum {
    NEURO_B3_STAGE_BUILT  = 0,
    NEURO_B3_STAGE_ONLINE = 1,
    NEURO_B3_STAGE_SLEPT  = 2,
    NEURO_B3_STAGE_DONE   = 3
};

#pragma pack(push, 1)
typedef struct {
    uint8_t  magic[8];      /* "NDM7SLOT" */
    uint32_t version;
    uint32_t n_pairs;
    uint32_t n_units;
    uint32_t t_steps;
    uint32_t code_kind;     /* 1 = rate */
    uint32_t stage;         /* NEURO_B3_STAGE_* */
    uint32_t labels_bytes;
    uint32_t codes_bytes;
    uint32_t payload_crc;   /* labels + codes */
} NeuroMemSlotHeader;
#pragma pack(pop)
_Static_assert(sizeof(NeuroMemSlotHeader) == 44, "NeuroMemSlotHeader size");

#pragma pack(push, 1)
typedef struct {
    uint8_t  magic[8];      /* "NDM7DEC1" */
    uint32_t version;
    uint32_t n_units;
    uint32_t n_classes;
    float    temperature;
    float    ece;
    uint32_t stage;
    uint32_t idf_applied;
    uint32_t idf_bytes;
    uint32_t rows_bytes;
    uint32_t payload_crc;   /* idf + rows */
} NeuroDecStateHeader;
#pragma pack(pop)
_Static_assert(sizeof(NeuroDecStateHeader) == 48, "NeuroDecStateHeader size");

uint64_t neuro_mem_slots_bytes(uint32_t n_pairs, uint32_t n_units);
uint64_t neuro_dec_state_bytes(uint32_t n_units, uint32_t n_classes);

int neuro_mem_init_block(void *blk, uint64_t bytes,
                         uint32_t n_pairs, uint32_t n_units,
                         uint32_t t_steps, uint32_t code_kind);
/* 取块 6 的 payload 指针（可直接写入），随后调用 commit 刷新 CRC/阶段。 */
int neuro_mem_payload(void *blk, uint64_t bytes,
                      uint32_t **labels_out, float **codes_out);
int neuro_mem_commit(void *blk, uint64_t bytes, uint32_t stage);
int neuro_mem_load(const void *blk, uint64_t bytes,
                   uint32_t n_pairs, uint32_t n_units, uint32_t t_steps,
                   const uint32_t **labels_out, const float **codes_out,
                   uint32_t *stage_out);
int neuro_mem_get_stage(const void *blk, uint64_t bytes, uint32_t *stage_out);

int neuro_dec_init_block(void *blk, uint64_t bytes,
                         uint32_t n_units, uint32_t n_classes);
int neuro_dec_write(void *blk, uint64_t bytes,
                    const float *idf, const float *rows,
                    float temp, float ece, uint32_t stage, uint32_t idf_applied);
int neuro_dec_load(const void *blk, uint64_t bytes,
                   uint32_t n_units, uint32_t n_classes,
                   const float **idf_out, const float **rows_out,
                   float *temp_out, float *ece_out,
                   uint32_t *stage_out, uint32_t *idf_applied_out);

/* M7.2：返回 NEURO_MEM_ABI_VERSION。 */
uint32_t neuro_mem_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_MEM_B3_H */
