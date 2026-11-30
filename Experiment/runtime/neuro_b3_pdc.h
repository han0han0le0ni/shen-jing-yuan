/* PDc 只读旁路接入 B3：表派生 / 计数还原 / 解码三个纯函数 + 诊断指标。
 *
 * 预注册：audit/pdc_b3_prereg_2026-11-30.md（D1-D4、Q2-Q4、Q6）。
 * 语义与 core/decode_pdc.h、runtime/neuro_pdc.h（ABI v1）逐项一致；
 * 本模块无容器、无 IO、无线程，仅依赖 neuro_pdc.h / neuro_types.h / libm。
 * B3 默认路径不引用本模块的计算结果。
 */
#ifndef NEURO_B3_PDC_H
#define NEURO_B3_PDC_H

#include <stdint.h>

#include "neuro_types.h"
#include "neuro_pdc.h"

/* ABI v1：只增不改；布局冻结。 */
#define NEURO_B3_PDC_ABI_VERSION 1u

/* 与 neuro_b3.c 的冻结配置镜像（后者用 _Static_assert 对齐）。 */
#define NEURO_B3_PDC_N_LAB  10u
#define NEURO_B3_PDC_E_NEU  8192u
#define NEURO_B3_PDC_T_DEC  40u
#define NEURO_B3_PDC_TABLE_COUNT (NEURO_B3_PDC_N_LAB * NEURO_B3_PDC_E_NEU)

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t abi_version;      /* NEURO_B3_PDC_ABI_VERSION */
    uint32_t class_count;      /* 10 */
    uint32_t table_count;      /* 81920 */
    uint32_t T_dec;            /* 40 */
    uint32_t calls;            /* 实际槽位数，全流水线期望 5 */
    uint32_t trials[5];        /* pre_calib/pre_hold/post_calib/post_hold/final_hold */
    double   acc[5];
    double   ece_t1_pre_calib, ece_t1_post_calib;  /* temp=1，仅诊断 */
    uint32_t bad_counts;       /* D3 违例数，必须 0 */
    uint32_t crc_posterior;    /* 所有 shadow 后验字节的 CRC32（确定性复现） */
} NeuroB3PdcMetrics;

/* D2：行号 k*E_NEU + j -> {neuron=j, class_id=k, weight=w[k*E_NEU+j],
 * baseline=0}。table 至少 table_count 项；w 至少 N_LAB*E_NEU 项。 */
int neuro_b3_pdc_build_table(const float *w, NeuroPdcNeuron *table);

/* D3：counts[j] = lround(a[j] * T_dec)。要求 |a[j]*T_dec - counts[j]| <= 1e-4
 * 且 0 <= counts[j] <= T_dec；违例数写入 *bad（覆盖写，不静默截断）。 */
int neuro_b3_pdc_counts_from_rates(const float *a, uint32_t n,
                                   uint32_t *counts, uint32_t *bad);

/* 薄封装：直接调 neuro_pdc_rt_decode_counts（ABI v1），保证与 M0 头同一
 * 运算顺序。table_count 为 n；class_count/T_dec 取本模块冻结常量。 */
int neuro_b3_pdc_decode(const NeuroPdcNeuron *table, uint32_t n,
                        const uint32_t *counts, float *posterior);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_B3_PDC_H */
