/* M7.1 睡眠重放：6 轮「错误选择重放」+ 3 轮「无掩码复诵」。
 * 只改 W_out；码与标签来自块 6（记忆槽）。
 */
#ifndef NEURO_SLEEP_B3_H
#define NEURO_SLEEP_B3_H

#include <stdint.h>

/* M7.2 C ABI v1：依赖 neuro_decode（score/argmax）+ libm。 */
#define NEURO_SLEEP_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

#define NEURO_SLEEP_MAX_ROUNDS 16u

typedef struct {
    uint32_t rounds;
    uint32_t writes;
    uint32_t writes_round[NEURO_SLEEP_MAX_ROUNDS];
} NeuroSleepStat;

/* 每轮按 q=0..n_codes-1 顺序；当前判错则 W[label] += a_hat。 */
int neuro_sleep_replay(float *w, uint32_t n_classes, uint32_t n_units,
                       const float *codes, const uint32_t *labels,
                       uint32_t n_codes, uint32_t rounds, NeuroSleepStat *st);

/* 干扰后的无掩码复诵：同样只补判错的干净码。 */
int neuro_sleep_refresh(float *w, uint32_t n_classes, uint32_t n_units,
                        const float *codes, const uint32_t *labels,
                        uint32_t n_codes, uint32_t rounds, uint32_t *writes_out);

/* M7.2：返回 NEURO_SLEEP_ABI_VERSION。 */
uint32_t neuro_sleep_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_SLEEP_B3_H */
