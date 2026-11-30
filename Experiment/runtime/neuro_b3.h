/* M7.1：B3「记忆槽 + 睡眠重放 + idf 读出」C 化运行体。
 *
 * 约定（见 audit/m7_1_prereg_2026-11-29.md）：
 *   - format_version=1，只用既有块 2/3/6/7/9；
 *   - seed 相同不等于逐位复现（C 用 SplitMix64 四流，Python 用 MT19937）；
 *   - 编码器连接与 theta 由头部四流 + 固定抽取顺序重建，重建时逐条校验块 3；
 *   - W_out 的权威副本在内存，落盘时同步到块 3（E→out  synapse.w）与块 7 类行。
 */
#ifndef NEURO_B3_RUN_H
#define NEURO_B3_RUN_H

#include <stdint.h>

/* M7.2 C ABI v1：NeuroB3 保持不透明；本头只冻结编排入口与读数。
 * 下列常量是冻结配置的公共镜像，neuro_b3.c 用 _Static_assert 对齐。 */
#define NEURO_B3_ABI_VERSION 1u
#define NEURO_B3_D_IN        16384u
#define NEURO_B3_E_NEU       8192u
#define NEURO_B3_N_PAIRS     1002u
#define NEURO_B3_T_STEPS     40u
#define NEURO_B3_K_WTA       410u

/* PDc 读出路径开关（默认关闭）：0=rate+idf，1=PDc。
 * 仅当编译时定义 NEURO_B3_PDC=1 时该符号存在；只增不改，ABI v1 不变。 */
#ifndef NEURO_B3_PDC
#define NEURO_B3_PDC 0u
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t abi_version;     /* M7.2：恒为 NEURO_B3_ABI_VERSION */
    uint32_t stage;
    uint32_t n_pairs;
    uint64_t seed_label;      /* 仅用于报告，不参与计算 */

    double before, after;
    double ece_before, ece_after;
    float  temp_before, temp_after;
    double clean_before, clean_after, clean_inter, noisy_inter;

    uint32_t writes_online, writes_sleep, writes_refresh, writes_total;
    uint32_t writes_round[16];

    double mean_rate_top;     /* sum(a) / (n_pairs * 410)，与 Python 同口径 */
    double active_units;      /* 平均每个干净码 >0 的单元数 */

    uint32_t crc_weight, crc_slots, crc_decoder;
    uint64_t container_bytes;
} NeuroB3Metrics;

/* 构建新容器：只写块 2/3/6/7/9，块 3 按 pre 分组（CSR 友好）。 */
int neuro_b3_build_container(const char *path, uint64_t master_seed);

/* 在已构建容器上跑完整流水线；online_only=1 时只做在线 + 记忆槽 + 检查点。 */
int neuro_b3_run(const char *path, const char *ckpt_path, int online_only,
                 NeuroB3Metrics *m);

/* 从 stage=online 的检查点恢复，完成睡眠 + idf + 校准 + 评估。 */
int neuro_b3_resume(const char *path, NeuroB3Metrics *m);

/* M7.3：跑完整流水线，在 at_stage（NEURO_B3_STAGE_ONLINE=1 /
 * NEURO_B3_STAGE_SLEPT=2）写容器 + 侧车检查点，随后继续跑到 DONE。
 * state_out 非空时在 DONE 再写一份终态侧车（验收对比用，不参与计算）。 */
int neuro_b3_run_ckpt(const char *path, const char *ckpt_path,
                      const char *state_path, const char *state_out,
                      uint32_t at_stage, NeuroB3Metrics *m);

/* M7.3：从检查点容器 + 配对侧车恢复并继续到 DONE。
 * stage=online 从预睡评估开始；stage=slept 从睡后校准开始；其余拒绝。 */
int neuro_b3_resume_state(const char *path, const char *state_path,
                          const char *state_out, NeuroB3Metrics *m);

/* M9.2：只读校验容器与侧车是否同代（等价于 resume 的绑定检查，不修改文件）。 */
int neuro_b3_state_bind_check(const char *container_path,
                              const char *state_path);

/* M7.2：返回 NEURO_B3_ABI_VERSION。 */
uint32_t neuro_b3_abi_version(void);

#if NEURO_B3_PDC
/* PDc 读出开关：0=rate+idf（默认），1=PDc；其余返回 NEURO_E_BAD_ARG。
 * 只影响后续 run/resume 的评估/统计读出，不写容器架构参数。 */
int neuro_b3_set_decode_mode(uint32_t mode);
#endif

#ifdef __cplusplus
}
#endif

#endif /* NEURO_B3_RUN_H */
