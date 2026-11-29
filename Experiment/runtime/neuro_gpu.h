/* M8.5 GPU PoC：OpenCL 3.0 动态加载（不安装 SDK / CUDA Toolkit）。
 *
 * 只把 PSP + LIF 放到设备上；trace / STDP / reward 仍由 neuro_dyn 在 CPU 执行。
 * 设备侧不做权重更新（负载 A 的 ER_ELIGIBLE=0），因此权重 CRC 可作硬判据。
 * 该模块不进入默认构建/运行路径，只由 tools/bench_gpu.c 显式调用。
 */
#ifndef NEURO_GPU_H
#define NEURO_GPU_H

#include <stddef.h>
#include <stdint.h>

#include "neuro_types.h"
#include "neuro_dyn.h"

typedef struct NeuroGpu NeuroGpu;

typedef struct {
    int      ok;            /* 1 = 找到可用设备并完成枚举 */
    int      platforms;     /* 枚举到的 platform 数 */
    char     platform[128];
    char     device[128];
    char     version[64];   /* CL_DEVICE_VERSION */
    char     driver[64];    /* CL_DRIVER_VERSION */
    int      fp64;          /* 1 = 支持 double */
    uint64_t global_mem;    /* CL_DEVICE_GLOBAL_MEM_SIZE */
    uint64_t max_alloc;     /* CL_DEVICE_MAX_MEM_ALLOC_SIZE */
    char     err[256];
} NeuroGpuInfo;

typedef struct {
    double   psp_s;   /* PSP kernel（含每 tick 同步） */
    double   lif_s;   /* LIF kernel */
    double   d2h_s;   /* fired / last_spike / spike_count 回传 */
    double   h2d_s;   /* spike_count 清零 */
    uint64_t ticks;
} NeuroGpuProfile;

typedef struct {
    double   compile_ms;    /* context + program build */
    double   upload_ms;     /* 全部 H2D（热块 + SoA + CSR + 状态） */
    uint64_t device_bytes;  /* 设备驻留字节（本 PoC 即峰值） */
} NeuroGpuStats;

/* 枚举 platform/device，读取显存与 fp64 支持。 */
int  ngpu_probe(NeuroGpuInfo *out);

/* 建立 context/queue/kernel，上传热块、SoA、in-CSR 与初始状态。 */
int  ngpu_create(NeuroGpu **out, const SynapseHot *syn, uint64_t syn_count,
                 uint32_t neuron_count, const NeuroDynParams *hp,
                 NeuroGpuStats *stats, char *err, size_t err_cap);
void ngpu_destroy(NeuroGpu *g);

/* 复位 v/last_spike/refractory/fired 到初始状态。 */
void ngpu_reset(NeuroGpu *g);

/* G1：回读 32 MB 原始热块，与 host 逐字节比较并计算 CRC32。 */
int  ngpu_copy_verify(NeuroGpu *g, const void *host, uint64_t bytes,
                      uint32_t *crc_out, int *byte_equal);

/* 一个 tick：PSP -> 外部输入 + LIF -> D2H(fired/last_spike/spike_count)。
 * tick 为全局 tick 序号（与 bench_dyn 的 1 基循环一致）；prof 可为 NULL。
 * 返回设备端整数发放计数，负值表示错误。 */
int  ngpu_step(NeuroGpu *g, uint32_t tick, uint32_t drive_mod,
               NeuroGpuProfile *prof);

/* 回读常驻膜电位（G3 终态比较）。 */
int  ngpu_read_v(NeuroGpu *g, double *out_v);

const uint8_t *ngpu_fired(const NeuroGpu *g);
const int32_t *ngpu_last_spike(const NeuroGpu *g);
uint64_t ngpu_device_bytes(const NeuroGpu *g);
double   ngpu_max_kernel_ms(const NeuroGpu *g);

#endif /* NEURO_GPU_H */
