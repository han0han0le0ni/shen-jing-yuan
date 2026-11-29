/* M7.3 状态侧车 v2：B3 编排中 .neuro 容器无法表达的运行态。
 *
 * 只放容器里没有的东西：4 路 live RNG、阶段、预睡快照，以及绑定用的块 CRC。
 * W_out / idf / 类行 / 记忆槽仍以容器块 3/6/7 为唯一权威，侧车不复制第二份。
 * 格式见 audit/m7_3_prereg_2026-11-29.md §3。
 */
#ifndef NEURO_B3_STATE_H
#define NEURO_B3_STATE_H

#include <stdint.h>
#include <stddef.h>

/* M7.3 侧车 ABI：独立于 neuro_b3 ABI v1，只增不改。 */
#define NEURO_B3_STATE_ABI_VERSION 1u
#define NEURO_B3_STATE_VERSION     2u
#define NEURO_B3_STATE_BYTES       264u
#define NEURO_B3_STATE_STREAMS     4u
#define NEURO_B3_STATE_ROUNDS      16u

/* 侧车只服务 M7.3 的固定配置；维度不符一律拒绝。 */
#define NEURO_B3_STATE_N_PAIRS     1002u
#define NEURO_B3_STATE_N_UNITS     8192u
#define NEURO_B3_STATE_N_LAB       10u
#define NEURO_B3_STATE_T_STEPS     40u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t stage;            /* 1=online / 2=slept / 3=done */
    uint32_t n_pairs, n_units, n_lab, t_steps;
    uint64_t seed[NEURO_B3_STATE_STREAMS];    /* 容器头部 seed（绑定） */
    uint64_t stream[NEURO_B3_STATE_STREAMS];  /* live SplitMix64 状态 */
    uint32_t crc_weight, crc_slots, crc_decoder;
    uint64_t container_bytes;
    uint8_t  config_digest[8];
    double   before, ece_before, clean_before, mean_rate_top, active_units;
    float    temp_before;
    uint32_t writes_online, writes_sleep, writes_refresh;
    uint32_t writes_round[NEURO_B3_STATE_ROUNDS];
} NeuroB3State;

/* 编码到调用方负责 free 的缓冲区；不落盘。 */
int neuro_b3_state_encode(const NeuroB3State *s, uint8_t **buf, size_t *len);
/* 临时文件 -> flush -> 原子 rename。len 必须等于 264。 */
int neuro_b3_state_write(const char *path, const uint8_t *buf, size_t len);
/* 仅解析并校验侧车；不修改任何运行体。 */
int neuro_b3_state_read(const char *path, NeuroB3State *out);

size_t   neuro_b3_state_bytes(void);
uint32_t neuro_b3_state_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_B3_STATE_H */
