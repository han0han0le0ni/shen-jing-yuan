/* 炼丹炉层：可写容器（检查点、权重写入 + delta、回滚、digest 写入）。
 * 所有导出符号以 forge_ 前缀标识，play 不链接本层。
 */
#ifndef NEURO_FORGE_RUNTIME_H
#define NEURO_FORGE_RUNTIME_H

#include <stdint.h>
#include "neuro_io.h"
#include "neuro_dyn.h"

typedef struct {
    NeuroMapped map;
    char        path[512];
} NeuroForge;

int  forge_open(const char *path, NeuroForge *f, uint16_t runner_version);
void forge_close(NeuroForge *f);

int forge_checkpoint(NeuroForge *f, const char *dst_path, uint32_t *crc_out);

/* 写单个权重并追加 delta（old/new 由当前值自动生成）。 */
int forge_set_weight(NeuroForge *f, uint64_t syn_index, float new_w,
                     uint32_t tick, const char *delta_path);

int forge_set_digest(NeuroForge *f, const uint8_t digest[8]);

int forge_rollback(NeuroForge *f, const char *delta_path,
                   const char *health_path, const char *checkpoint_id,
                   int delta_known, uint32_t delta_ticks, uint32_t tau_e,
                   float decay_per_tick, uint32_t *applied_out,
                   int *trace_action_out);

/* 容器检查点 + 运行时状态侧车（成对）。 */
int forge_checkpoint_state(NeuroForge *f, NeuroDyn *d,
                           const char *ckpt_path, const char *state_path);
/* 恢复容器（含迹）与侧车，并把 dyn 重新绑定到新映射。 */
int forge_restore_state(NeuroForge *f, NeuroDyn *d,
                        const char *ckpt_path, const char *state_path);

#endif /* NEURO_FORGE_RUNTIME_H */