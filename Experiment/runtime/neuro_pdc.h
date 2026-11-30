/* PDc 种群解码器运行时模块（M0 头文件的运行时化）。
 *
 * 语义与 core/decode_pdc.h 逐项一致：
 *   1. 从固定窗口 T_dec 内的脉冲计数解码，不读速率层；
 *   2. 先扣除每个神经元的基线发放，再投影，避免群体大小/静息活动形成类别先验；
 *   3. 神经元表允许同一神经元被多个类别共享（有符号权重），计数按全局神经元 id 索引。
 *
 * 后验是类别分数上的 softmax；调用方的 counts/spikes 只读，不会被修改。
 * M7.2 风格 C ABI v1：纯函数、无容器依赖、只依赖 libm。
 */
#ifndef NEURO_PDC_H
#define NEURO_PDC_H

#include <stdint.h>
#include <stddef.h>

#include "neuro_types.h"

/* ABI v1：结构布局与函数签名冻结。 */
#define NEURO_PDC_ABI_VERSION 1u
#define NEURO_PDC_MAX_CLASSES 64

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t neuron;     /* 全局神经元下标（counts[] 的索引） */
    uint32_t class_id;   /* 0..class_count-1 */
    float    weight;     /* 有符号投影系数 */
    float    baseline;   /* 静息发放（每 tick），投影前扣除 */
} NeuroPdcNeuron;

_Static_assert(sizeof(NeuroPdcNeuron) == 16, "NeuroPdcNeuron size");

typedef struct {
    uint32_t class_count;    /* 1..NEURO_PDC_MAX_CLASSES */
    uint32_t table_count;    /* table[] 行数 */
    uint32_t T_dec;          /* 每次决策的 tick 数（>=1） */
    float    temperature;    /* softmax 温度；<=0 视为 1 */
    const NeuroPdcNeuron *table;
} NeuroPdc;

/* 符号带 _rt 后缀：core/decode_pdc.h 已冻结并占用 neuro_pdc_* 名字，
 * 两个头同时包含时不得重定义。语义与 M0 头逐项相同。 */
int neuro_pdc_rt_init(NeuroPdc *d, const NeuroPdcNeuron *table,
                      uint32_t table_count, uint32_t class_count,
                      uint32_t T_dec);

/* spikes: tick 主序，长度 ticks * n_neurons，取值 0/1。
 * counts: 输出，先清零再填（长度 n_neurons）。 */
int neuro_pdc_rt_count_spikes(const uint8_t *spikes, uint32_t n_neurons,
                              uint32_t ticks, uint32_t *counts);

/* 基线扣除 + 整流投影 + softmax。 */
int neuro_pdc_rt_decode_counts(const NeuroPdc *d, const uint32_t *counts,
                               float *posterior);

/* 要求 ticks == d->T_dec，使基线与决策窗口一致。 */
int neuro_pdc_rt_decode_spikes(const NeuroPdc *d, const uint8_t *spikes,
                               uint32_t n_neurons, uint32_t ticks,
                               uint32_t *counts_scratch, float *posterior);

/* 平局取下标最小者；非法输入返回 -1（与 M0 一致）。 */
int neuro_pdc_rt_argmax(const float *posterior, uint32_t n);

/* 返回 NEURO_PDC_ABI_VERSION。 */
uint32_t neuro_pdc_rt_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_PDC_H */
