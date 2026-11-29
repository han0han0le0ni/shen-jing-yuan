/* 块 9 primitive_library：10 条标签基元的最小占位（不参与计算）。
 * 链权重留给 M7.4，本文件只写 class_id / primitive_id / display_name。
 */
#ifndef NEURO_PRIM_B3_H
#define NEURO_PRIM_B3_H

#include <stdint.h>

/* M7.2 C ABI v1：块 9 固定 10 条 32 B 记录，无外部依赖。 */
#define NEURO_PRIM_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

#define NEURO_PRIM_COUNT 10u

#pragma pack(push, 1)
typedef struct {
    uint32_t class_id;
    uint32_t primitive_id;
    char     display_name[24];
} NeuroPrimRecord;
#pragma pack(pop)
_Static_assert(sizeof(NeuroPrimRecord) == 32, "NeuroPrimRecord size");

uint64_t neuro_prim_bytes(void);
int neuro_prim_write(void *blk, uint64_t bytes);
int neuro_prim_load(const void *blk, uint64_t bytes,
                    NeuroPrimRecord out[NEURO_PRIM_COUNT]);

/* M7.2：返回 NEURO_PRIM_ABI_VERSION。 */
uint32_t neuro_prim_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_PRIM_B3_H */
