/* M7.4 health JSONL v1：单行编码 + 追加写。
 *
 * schema 固定 "neuro.health.v1"；一行一条、UTF-8、以 '\n' 结尾。
 * 只做编码与落盘，不做聚合/轮转（M9.5 再做演进）。
 */
#ifndef NEURO_HEALTH_H
#define NEURO_HEALTH_H

#include <stdint.h>
#include <stddef.h>

#include "neuro_types.h"

#define NEURO_HEALTH_SCHEMA      "neuro.health.v1"
#define NEURO_HEALTH_SCHEMA_V2   "neuro.health.v2"
#define NEURO_HEALTH_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *cmd;        /* build/train/checkpoint/play/restore/run */
    int         ok;
    int         exit_code;
    uint64_t    seed;
    uint32_t    stage;
    uint32_t    n_pairs;
    double      before;
    double      after;
    double      ece_after;
    float       temp_after;
    double      clean_after;
    double      clean_inter;
    double      noisy_inter;
    uint32_t    writes;
    uint32_t    crc_weight;
    uint64_t    container_bytes;
    double      wall_ms;
    double      rss_peak_mb;
    const char *ckpt;       /* 可为 NULL */
    const char *state;      /* 可为 NULL */
    int         readonly;
    double      play_acc;   /* 未 play 时 < 0 */
    const char *note;       /* 可为 NULL */
} NeuroHealth;

/* 编码为一行（不含 '\n'）；cap 不足返回 NEURO_E_BAD_ARG。 */
int neuro_health_line(const NeuroHealth *h, uint32_t seq, char *buf, size_t cap);

/* 文件中的完整行数；文件不存在返回 0，读取失败返回 -1。 */
int neuro_health_count(const char *path);

/* 追加一行：seq = 现有完整行数 + 1。返回 NEURO_OK 或 NEURO_E_IO。 */
int neuro_health_append(const char *path, const NeuroHealth *h,
                        uint32_t *seq_out);

uint32_t neuro_health_abi_version(void);

/* ---------------------------------------------------------------- v2 (M9.5) */

typedef struct {
    uint64_t n;
    double   mean;
    double   sd;     /* 总体标准差 */
    double   min;
    double   max;
} NeuroWeightStats;

typedef struct {
    const char *op;          /* stats */
    int         ok;
    const char *path;
    uint32_t    stage;       /* 0/1/2，255 未知 */
    int         readonly;
    uint64_t    container_bytes;
    uint32_t    crc_weight;
    uint64_t    synapses;
    double      w_mean;
    double      w_sd;
    double      w_min;
    double      w_max;
    double      elapsed_ms;
    double      rss_peak_mb;
} NeuroHealthV2;

/* 按元素顺序以 double 累加；sd 为总体标准差。 */
int neuro_weight_stats(const SynapseHot *syn, uint64_t count,
                       NeuroWeightStats *out);

int neuro_health_line_v2(const NeuroHealthV2 *h, uint32_t seq,
                         char *buf, size_t cap);
int neuro_health_append_v2(const char *path, const NeuroHealthV2 *h,
                           uint32_t *seq_out);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_HEALTH_H */
