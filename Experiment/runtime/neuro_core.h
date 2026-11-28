/* neuro-core：只读推理层（play 链接此层，不得引用 forge_*）。
 * 职责：容器只读打开、区块访问、单 tick 输入电流求和、digest 读取。
 */
#ifndef NEURO_CORE_RUNTIME_H
#define NEURO_CORE_RUNTIME_H

#include <stdint.h>
#include "neuro_io.h"

typedef struct {
    NeuroMapped map;
} NeuroCore;

int  ncore_open(const char *path, NeuroCore *c, uint16_t runner_version);
void ncore_close(NeuroCore *c);

/* 突触数（weight 块按 SynapseHot 计）；无 weight 块返回 0。 */
uint64_t ncore_synapse_count(const NeuroCore *c);
const SynapseHot *ncore_synapses(const NeuroCore *c);

int ncore_get_digest(const NeuroCore *c, uint8_t out[8]);

/* 单 tick 输入电流：对 post == target 且 pre_fired[pre] 的突触累加 w，
 * 抑制性突触取负。pre_fired 长度须 >= 突触索引上界，由调用方保证。 */
double ncore_tick_input(const NeuroCore *c, uint32_t target,
                        const uint8_t *pre_fired, uint64_t pre_len);

#endif /* NEURO_CORE_RUNTIME_H */