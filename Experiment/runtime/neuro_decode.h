/* M7.1 读出层：行归一化打分、softmax 置信度、温度网格、ECE、idf。
 *
 * 纯函数，无容器依赖；与 ref/b3/spiking_dialogue.py 的 score/ece/
 * eval_acts/idf 逐项同语义（float32 权重、double 累加）。
 * M7.2 才冻结 ABI，本文件只保证行为正确。
 */
#ifndef NEURO_DECODE_B3_H
#define NEURO_DECODE_B3_H

#include <stdint.h>
#include <stddef.h>

/* M7.2 C ABI v1：纯函数、无容器依赖；只依赖 libm。 */
#define NEURO_DECODE_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

#define NEURO_B3_N_LAB   10u
#define NEURO_B3_N_TEMPS 12u

extern const float neuro_b3_temps[NEURO_B3_N_TEMPS];

/* score[k] = (W[k,:] / max(||W[k,:]||, 1e-8)) · a，行归一化后做点积。 */
int neuro_dec_score(const float *w, uint32_t n_classes, uint32_t n_units,
                    const float *a, double *score_out);

/* 严格大于才替换，平局取下标最小者（与 torch.argmax 一致）。 */
int neuro_dec_argmax(const double *v, uint32_t n);

/* softmax(score * temp) 的最大值，即置信度。 */
float neuro_dec_softmax_conf(const double *score, uint32_t n, float temp);

/* 10 桶 ECE；末桶包含 >=1.0。 */
float neuro_dec_ece(const float *conf, const uint8_t *correct,
                    uint32_t n, uint32_t bins);

/* 在温度网格上选 ECE 最小者（并列取靠前温度）。
 * scores: n_trials * n_classes 行主序。 */
int neuro_dec_select_temp(const double *scores, const uint8_t *correct,
                          uint32_t n_trials, uint32_t n_classes,
                          float *temp_out, float *ece_out);

/* df[u] = #{q : codes[q][u] > 0}；g[u] = log1p(n_codes / max(1, df[u]))；
 * W 按列缩放一次。idf_out 长度 n_units。 */
void neuro_dec_idf_apply(float *w, uint32_t n_classes, uint32_t n_units,
                         const float *codes, uint32_t n_codes, float *idf_out);

/* M7.2：返回 NEURO_DECODE_ABI_VERSION。 */
uint32_t neuro_dec_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_DECODE_B3_H */
