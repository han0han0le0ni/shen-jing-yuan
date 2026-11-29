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

/* 可选分阶段计时（M8.1）。prof == NULL 时不改变任何数值行为。 */
typedef struct {
    double   psp_s;        /* Step1 突触扫描/累加 */
    double   input_s;      /* 外部输入累加 */
    double   threshold_s;  /* 清零 + 衰减 + 发放判定 */
    double   trace_s;      /* update_traces */
    double   reward_s;     /* 奖励误差 + 基线 */
    uint64_t ticks;
} NeuroDynProfile;

void ndyn_profile_reset(NeuroDynProfile *p);

/* M8.3 批量内层核：按整数 dt 预计算 pow/exp，结果与标量逐位一致。 */
#define NDYN_KERNEL_MAX_DT 16384u
typedef struct {
    double  *decay;   /* 3*(MAX_DT+1)，[k*(MAX_DT+1)+d] = pow(lambda[k], d-1) */
    double  *stdp;    /* (MAX_DT+1)，[d] = a_plus * exp(-d/tau_stdp) */
    uint32_t max_dt;
} NeuroDynKernel;

/* M8.2 事件驱动稀疏：pre→出边、post→入边 CSR，不落盘。
 * 仅在 ndyn_enable_sparse(d, 1) 后生效；默认仍走 dense 参考路径。 */
typedef struct {
    uint32_t *out_off;    /* neuron_count + 1 */
    uint32_t *out_idx;    /* syn_count，按 pre 分组，组内下标升序 */
    uint32_t *in_off;     /* neuron_count + 1 */
    uint32_t *in_idx;     /* syn_count，按 post 分组，组内下标升序 */
    uint32_t *fired_list; /* neuron_count，本 tick 发放者（下标升序） */
    uint32_t  fired_n;
} NeuroDynSparse;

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

    NeuroDynProfile *prof;   /* NULL = 不计时 */
    NeuroDynSparse  *sparse; /* CSR 表；sparse_mode=1 且线程=1 时为稀疏执行 */
    int              sparse_mode; /* 1 = 事件驱动稀疏遍历 */
    int              threads;     /* 1 = 单线程参考；>1 需 OpenMP 构建 */
    NeuroDynKernel  *kern;   /* NULL = 纯标量 pow/exp */
    int              psp_avx2; /* 仅 __AVX2__ 构建有效，且需 sparse */
} NeuroDyn;

void ndyn_params_default(NeuroDynParams *p);

/* neuron_count 为 0 时从突触端点推断。 */
int  ndyn_init(NeuroDyn *d, SynapseHot *syn, const SynapseHot *syn_const,
               uint64_t syn_count, uint32_t neuron_count,
               const NeuroDynParams *p);
void ndyn_free(NeuroDyn *d);
void ndyn_reset_state(NeuroDyn *d);
void ndyn_clear_traces(NeuroDyn *d);
/* p == NULL 关闭计时；计时只累加到 p，不影响 tick 结果。 */
void ndyn_set_profile(NeuroDyn *d, NeuroDynProfile *p);

/* on=1 建立 CSR（须在首次 ndyn_step 前调用）；on=0 释放并回到 dense。
 * dense 与 sparse 在 pre-major 容器上逐位等价；见 m8_2 预注册 §6。 */
int  ndyn_enable_sparse(NeuroDyn *d, int on);
int  ndyn_sparse_active(const NeuroDyn *d);

/* 表驱动核：默认在 ndyn_init 内建表；on=0 释放并回到纯标量参考。 */
int  ndyn_enable_kernel_table(NeuroDyn *d, int on);
int  ndyn_kernel_table_active(const NeuroDyn *d);
/* AVX2 稀疏 PSP：需 sparse 且构建启用 -mavx2；否则返回 NEURO_E_UNSUPPORTED。 */
int  ndyn_enable_psp_avx2(NeuroDyn *d, int on);
/* n<=1 回到单线程参考；n>1 需 OpenMP 构建，并会确保 CSR 就绪。 */
int  ndyn_enable_threads(NeuroDyn *d, int n);
int  ndyn_thread_count(const NeuroDyn *d);

/* 一个 tick；external 可为 NULL（按 neuron_count 长度读取）。返回发放数或负错误码。 */
int  ndyn_step(NeuroDyn *d, const float *external, double reward);

/* M8.5：只跑 trace + reward，PSP/LIF 由外部（GPU）提供。
 * fired/last_spike 由调用方给出（可为 NULL 表示沿用当前值），tick 为全局序号。
 * 不改动既有 ndyn_step 语义；仅用于 GPU PoC 的 CPU 侧收尾。 */
int  ndyn_step_trace_only(NeuroDyn *d, const uint8_t *fired,
                          const int32_t *last_spike, uint32_t tick,
                          double reward);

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