/* 运行时神经回路：LIF + 多尺度资格迹 + 奖励调制（源自 B1 核心）。
 *
 * 只读模式（syn_const != NULL, syn == NULL）不写任何容器内存；
 * 可写模式（syn != NULL）按 B1 规则更新权重，并可逐条追加 .delta 记录。
 */
#ifndef NEURO_DYN_H
#define NEURO_DYN_H

#include <stdint.h>
#include "neuro_types.h"
#include "neuro_io.h"

typedef struct {
    double decay;             /* 膜电位衰减 0.95 */
    double rest;              /* 静息 -65 mV */
    double threshold;         /* 阈值 -50 mV */
    int    refractory_ticks;  /* 3 */
    double psp;               /* 突触后电位因子（B1 默认 10.0） */
    double a_plus;            /* 0.1 */
    double a_minus;           /* 0.12 */
    double tau_stdp;          /* 20 tick */
    int    trace_k;           /* 1..3 */
    double tau_trace[3];      /* {20,100,500} */
    double lambda_trace[3];   /* exp(-1/tau) */
    double alpha[3];          /* 1/3 each */
    double lr;                /* 0.005 */
    double w_min, w_max;      /* 0.001 .. 5.0 */
    int    baseline_window;   /* 100 */
} NeuroDynParams;

typedef struct {
    SynapseHot       *syn;        /* 可写突触，训练模式 */
    const SynapseHot *syn_const;  /* 只读突触，推理模式 */
    uint64_t          syn_count;
    uint32_t          neuron_count;

    double  *v;
    int32_t *last_spike;
    int32_t *refractory;
    uint8_t *fired;

    uint32_t tick;
    uint64_t total_spikes;
    double   reward_baseline;
    double  *reward_hist;
    int      reward_hist_head;
    int      reward_hist_count;

    int             train;
    NeuroDynParams  hp;
    char            delta_path[512];
    int64_t         delta_writes;

    /* 选择性信用：post ∈ [credit_lo, credit_hi)；credit_scope=0 表示全局。 */
    int      credit_scope;
    uint32_t credit_lo;
    uint32_t credit_hi;
} NeuroDyn;

void ndyn_params_default(NeuroDynParams *p);

/* neuron_count 为 0 时从突触端点推断。 */
int  ndyn_init(NeuroDyn *d, SynapseHot *syn, const SynapseHot *syn_const,
               uint64_t syn_count, uint32_t neuron_count,
               const NeuroDynParams *p);
void ndyn_free(NeuroDyn *d);
void ndyn_reset_state(NeuroDyn *d);
void ndyn_clear_traces(NeuroDyn *d);

/* 一个 tick；external 可为 NULL（按 neuron_count 长度读取）。返回发放数或负错误码。 */
int  ndyn_step(NeuroDyn *d, const float *external, double reward);

/* 只对 ER_ELIGIBLE 且非 FROZEN 的突触应用 lr*err*credit。返回更新条数或负错误码。 */
int  ndyn_apply_reward_error(NeuroDyn *d, double err);

uint64_t ndyn_spike_count(const NeuroDyn *d);
int  ndyn_set_delta_log(NeuroDyn *d, const char *path);

/* 选择性信用范围；lo < hi <= neuron_count。 */
int  ndyn_set_credit_scope(NeuroDyn *d, uint32_t lo, uint32_t hi);
void ndyn_clear_credit_scope(NeuroDyn *d);

/* 运行时状态侧车（v/last_spike/refractory/fired/tick/基线/奖励窗）。
 * 保存为临时文件→flush→rename；加载校验 magic/尺寸/参数/CRC。 */
int ndyn_save_state(const NeuroDyn *d, const char *path);
int ndyn_load_state(NeuroDyn *d, const char *path);

typedef struct {
    uint32_t version;
    uint32_t neuron_count;
    uint32_t tick;
    uint32_t baseline_window;
    uint64_t syn_count;
    uint64_t total_spikes;
    uint32_t state_bytes;
    uint32_t state_crc;     /* 侧车末尾存储的 CRC32 */
} NeuroStateInfo;

/* 编码到调用方负责 free 的缓冲区；不落盘。 */
int ndyn_state_encode(const NeuroDyn *d, uint8_t **out_buf, size_t *out_len);
int ndyn_state_write(const char *path, const uint8_t *buf, size_t len);
/* 仅解析并校验侧车头，不修改运行体。 */
int ndyn_state_info(const char *path, NeuroStateInfo *out);

#endif /* NEURO_DYN_H */