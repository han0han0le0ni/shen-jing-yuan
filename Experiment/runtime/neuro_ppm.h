/* PPm 基元链运行时模块（R2.3 预注册的 C 化，默认不接任何路径）。
 *
 * 机制完全取自 audit/b3_chain_prereg_2026-11-28.md：
 *   1. 基元是有向状态边；合法链要求 post(e_i) == pre(e_{i+1})，遇 END 必须停止；
 *   2. 每条基元一个 k-hot 签名；后继以混合方式存储：
 *      W = (1/k) · Σ_p m_p ξ_pᵀ，m_p = mean_{q∈S(p)} ξ_q；
 *   3. 生成：h = W ξ_cur，next = argmax_q ξ_q·h（并列取小下标），遇 END 停止。
 *
 * ABI v1：纯函数、无全局状态、无 malloc、无 IO；只依赖 libm（本实现实际不调用）。
 * M7.2 风格：调用方提供全部缓冲。
 */
#ifndef NEURO_PPM_H
#define NEURO_PPM_H

#include <stdint.h>
#include <stddef.h>

#include "neuro_types.h"

#define NEURO_PPM_ABI_VERSION 1u
#define NEURO_PPM_MAX_PRIMITIVES 64u
#define NEURO_PPM_MAX_STATES 32u
#define NEURO_PPM_MAX_CHAIN 64u
#define NEURO_PPM_MAX_INTENTS 32u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t pre;   /* 起始状态，1..state_count */
    uint32_t post;  /* 目标状态，1..state_count */
} NeuroPpmEdge;
_Static_assert(sizeof(NeuroPpmEdge) == 8, "NeuroPpmEdge size");

typedef struct {
    uint32_t primitive_count;   /* 1..NEURO_PPM_MAX_PRIMITIVES */
    uint32_t state_count;       /* 2..NEURO_PPM_MAX_STATES，含 END */
    uint32_t end_state;         /* END 的状态号 */
    const NeuroPpmEdge *edges;  /* 长度 primitive_count */
} NeuroPpmGraph;

typedef struct {
    uint32_t dim;      /* D >= 1 */
    uint32_t k;        /* 每条签名 1 的个数，1..dim */
    uint32_t count;    /* 基元数，须与图一致 */
    const uint8_t *sig; /* count * dim，row-major，取值 0/1，每行恰 k 个 1 */
} NeuroPpmSignatures;

/* 图校验：状态/边范围、END 合法。返回 NEURO_OK / NEURO_E_BAD_ARG。 */
int neuro_ppm_graph_validate(const NeuroPpmGraph *g);

/* 基元是否为终止基元（post == end_state）。 */
int neuro_ppm_is_terminal(const NeuroPpmGraph *g, uint32_t primitive);

/* 后继集：out 可空（cap=0 时只取 count）；count 必填。
 * 终止基元的后继集为空。返回 NEURO_OK / NEURO_E_BAD_ARG。 */
int neuro_ppm_successors(const NeuroPpmGraph *g, uint32_t primitive,
                         uint32_t *out, uint32_t cap, uint32_t *count);

/* 链校验：邻接合法、END 只在末尾、长度 1..max_len。 */
int neuro_ppm_chain_valid(const NeuroPpmGraph *g, const uint32_t *chain,
                          uint32_t len, uint32_t max_len);

/* 签名校验：每行恰 k 个 0/1，且两两不同。 */
int neuro_ppm_signatures_validate(const NeuroPpmSignatures *s);

/* 构建 W（dim*dim，row-major，调用方提供并会被覆盖）。
 * m_scratch 长度 dim。要求 s->count == g->primitive_count。 */
int neuro_ppm_build_assoc(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                          float *w, float *m_scratch);

/* 单步生成：h_scratch 长度 dim；current 不得为终止基元。 */
int neuro_ppm_step(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                   const float *w, uint32_t current, float *h_scratch,
                   uint32_t *next);

/* 从 start 生成链：chain 容量 max_len（<= NEURO_PPM_MAX_CHAIN）。
 * 遇 END 立即停止；输出实际长度 chain_len。h_scratch 长度 dim。 */
int neuro_ppm_generate(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                       const float *w, uint32_t start, uint32_t max_len,
                       uint32_t *chain, uint32_t *chain_len, float *h_scratch);

/* 返回 NEURO_PPM_ABI_VERSION。 */
uint32_t neuro_ppm_abi_version(void);

/* ---------------- 意图缓冲（Link 契约 v1：PROPOSE/EXECUTE 的 id 承载） ----------------
 * 规则只取自 spec/link_contract_v1.md：
 *   - PROPOSE 写意图，EXECUTE 按 intent_id 读取；id 不存在或已超时 → 端口层 E_NO_INTENT；
 *   - 时间窗长度契约未定，由调用方给 ttl_ticks；本模块不设默认值；
 *   - 容量由调用方给出；满时不写入、不驱逐（由调用方决定策略）。
 * 模块层用 NEURO_E_BAD_ARG 表示「未命中/已过期/参数非法」，端口层按契约映射为 E_NO_INTENT。
 */
typedef struct {
    uint64_t intent_id;
    uint32_t type;          /* ProposeType，由端口层校验 */
    float    confidence;    /* 最高后验 */
    uint64_t created_tick;
    uint64_t ttl_ticks;     /* 窗口 [created, created+ttl_ticks) */
    uint8_t  valid;
} NeuroPpmIntent;
_Static_assert(sizeof(NeuroPpmIntent) == 40, "NeuroPpmIntent size");

/* 写入/刷新意图（同 id 覆盖；否则占用空槽或已过期槽；满则失败且不修改）。 */
int neuro_ppm_intent_put(NeuroPpmIntent *slots, uint32_t cap,
                         uint64_t intent_id, uint32_t type, float confidence,
                         uint64_t now_tick, uint64_t ttl_ticks);

/* 读取未过期意图；命中返回 NEURO_OK，未命中/过期/参数非法返回 NEURO_E_BAD_ARG。 */
int neuro_ppm_intent_get(const NeuroPpmIntent *slots, uint32_t cap,
                         uint64_t intent_id, uint64_t now_tick,
                         NeuroPpmIntent *out);

/* 读取并置为无效（一次性消费）；返回码同 get。 */
int neuro_ppm_intent_consume(NeuroPpmIntent *slots, uint32_t cap,
                             uint64_t intent_id, uint64_t now_tick,
                             NeuroPpmIntent *out);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_PPM_H */
