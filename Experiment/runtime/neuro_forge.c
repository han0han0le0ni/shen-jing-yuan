/* 炼丹炉层实现。 */
#include "neuro_forge.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------- metadata 摘要（48 B）
 * 放在容器 metadata 冷块的前 48 字节，把「容器 ↔ 状态侧车」绑定为可检测的一对。
 * 布局见 audit/checkpoint_txn_prereg_2026-11-29.md §1；不新增块类型、不改头部。 */
#pragma pack(push, 1)
typedef struct {
    uint8_t  magic[8];        /* "NDMETA01" */
    uint32_t meta_version;    /* 1 */
    uint32_t state_version;   /* 侧车版本 */
    uint32_t state_crc32;     /* 侧车末尾 CRC32 */
    uint32_t state_bytes;     /* 侧车文件长度 */
    uint32_t tick;            /* 侧车对应 tick */
    uint32_t reserved0;       /* 0 */
    uint64_t syn_count;       /* 突触数 */
    uint32_t neuron_count;    /* 神经元数 */
    uint32_t reserved1;       /* 0 */
} NeuroMetaSummary;
#pragma pack(pop)
_Static_assert(sizeof(NeuroMetaSummary) == 48, "NeuroMetaSummary size");

static const char k_meta_magic[8] = { 'N','D','M','E','T','A','0','1' };

/* metadata 块必须存在、未压缩、容量足够；否则明确拒绝（不静默降级）。 */
static int meta_probe(const NeuroMapped *m, const NeuroBlockEntry **out) {
    const NeuroBlockEntry *e = neuro_io_block(m, NEURO_BLOCK_METADATA);
    if (!e) return NEURO_E_UNSUPPORTED;
    if (e->flags & NEURO_BLOCK_FLAG_COMPRESSED) return NEURO_E_UNSUPPORTED;
    if (e->comp_size < sizeof(NeuroMetaSummary) ||
        e->raw_size < sizeof(NeuroMetaSummary))
        return NEURO_E_UNSUPPORTED;
    if (out) *out = e;
    return NEURO_OK;
}

static int meta_write(NeuroMapped *m, const NeuroMetaSummary *s) {
    if (!m || !m->base || !s) return NEURO_E_BAD_ARG;
    if (!m->writable) return NEURO_E_READ_ONLY;
    const NeuroBlockEntry *e = NULL;
    int rc = meta_probe(m, &e);
    if (rc != NEURO_OK) return rc;
    memcpy(m->base + e->offset, s, sizeof(*s));
    return NEURO_OK;
}

static int meta_read(const NeuroMapped *m, NeuroMetaSummary *s) {
    if (!m || !m->base || !s) return NEURO_E_BAD_ARG;
    const NeuroBlockEntry *e = NULL;
    int rc = meta_probe(m, &e);
    if (rc != NEURO_OK) return rc;
    memcpy(s, m->base + e->offset, sizeof(*s));
    if (memcmp(s->magic, k_meta_magic, 8) != 0 || s->meta_version != 1)
        return NEURO_E_STATE_MISMATCH;
    return NEURO_OK;
}

static int summary_matches(const NeuroMetaSummary *s, const NeuroStateInfo *i) {
    return s->state_version == i->version &&
           s->state_crc32 == i->state_crc &&
           s->state_bytes == i->state_bytes &&
           s->tick == i->tick &&
           s->syn_count == i->syn_count &&
           s->neuron_count == i->neuron_count;
}

/* ---------------------------------------------------------------- opens */

int forge_open(const char *path, NeuroForge *f, uint16_t runner_version) {
    if (!path || !f) return NEURO_E_BAD_ARG;
    if (strlen(path) >= sizeof(f->path)) return NEURO_E_BAD_ARG;
    memset(f, 0, sizeof(*f));
    strcpy(f->path, path);
    return neuro_io_open(path, &f->map, runner_version,
                         NEURO_IO_WRITABLE | NEURO_IO_VERIFY_CRC);
}

void forge_close(NeuroForge *f) {
    if (!f) return;
    neuro_io_close(&f->map);
}

int forge_checkpoint(NeuroForge *f, const char *dst_path, uint32_t *crc_out) {
    if (!f || !f->map.base || !dst_path) return NEURO_E_BAD_ARG;
    return neuro_checkpoint_write(f->path, dst_path, crc_out);
}

int forge_set_weight(NeuroForge *f, uint64_t syn_index, float new_w,
                     uint32_t tick, const char *delta_path) {
    if (!f || !f->map.base) return NEURO_E_BAD_ARG;
    if (!f->map.writable) return NEURO_E_READ_ONLY;

    const NeuroBlockEntry *w = neuro_io_block(&f->map, NEURO_BLOCK_WEIGHT);
    if (!w || w->elem_size != (uint32_t)sizeof(SynapseHot)) return NEURO_E_BAD_BLOCK;

    uint64_t off = syn_index * sizeof(SynapseHot) + offsetof(SynapseHot, w);
    if (off + sizeof(float) > w->raw_size) return NEURO_E_DELTA_FORMAT;

    uint8_t *p = f->map.base + w->offset + off;
    float old_w;
    memcpy(&old_w, p, sizeof(float));
    if (delta_path) {
        int rc = neuro_delta_append_value(delta_path, tick, NEURO_BLOCK_WEIGHT,
                                          off, &old_w, &new_w, sizeof(float));
        if (rc != NEURO_OK) return rc;
    }
    memcpy(p, &new_w, sizeof(float));
    return NEURO_OK;
}

int forge_set_digest(NeuroForge *f, const uint8_t digest[8]) {
    if (!f) return NEURO_E_BAD_ARG;
    return neuro_io_set_config_digest(&f->map, digest);
}

int forge_rollback(NeuroForge *f, const char *delta_path,
                   const char *health_path, const char *checkpoint_id,
                   int delta_known, uint32_t delta_ticks, uint32_t tau_e,
                   float decay_per_tick, uint32_t *applied_out,
                   int *trace_action_out) {
    if (!f) return NEURO_E_BAD_ARG;
    return neuro_io_rollback(&f->map, delta_path, health_path, checkpoint_id,
                             delta_known, delta_ticks, tau_e, decay_per_tick,
                             applied_out, trace_action_out);
}

/* ------------------------------------------------------ transactional pair
 * 顺序：编码侧车 → 写 metadata 摘要 → 刷新所有未压缩块 CRC → flush →
 *       容器原子复制 → 侧车原子写入。
 * 事务边界：两次 rename 之间崩溃会留下错配，但摘要比对会在恢复时拒绝。 */

int forge_checkpoint_state(NeuroForge *f, NeuroDyn *d,
                           const char *ckpt_path, const char *state_path) {
    if (!f || !d || !ckpt_path || !state_path) return NEURO_E_BAD_ARG;
    if (!f->map.base || !d->syn) return NEURO_E_BAD_ARG;

    /* 先确认 metadata 容量，避免任何部分写入。 */
    int rc = meta_probe(&f->map, NULL);
    if (rc != NEURO_OK) return rc;

    uint8_t *sbuf = NULL;
    size_t slen = 0;
    rc = ndyn_state_encode(d, &sbuf, &slen);
    if (rc != NEURO_OK) return rc;
    if (slen > 0xFFFFFFFFu || slen < sizeof(uint32_t)) {
        free(sbuf);
        return NEURO_E_IO;
    }

    uint32_t state_crc = 0;
    memcpy(&state_crc, sbuf + slen - sizeof(uint32_t), sizeof(uint32_t));

    NeuroMetaSummary s;
    memset(&s, 0, sizeof(s));
    memcpy(s.magic, k_meta_magic, 8);
    s.meta_version = 1;
    s.state_version = 1;
    s.state_crc32 = state_crc;
    s.state_bytes = (uint32_t)slen;
    s.tick = d->tick;
    s.syn_count = d->syn_count;
    s.neuron_count = d->neuron_count;

    rc = meta_write(&f->map, &s);
    if (rc == NEURO_OK) rc = neuro_io_refresh_crc(&f->map);
    if (rc == NEURO_OK) rc = neuro_io_flush(&f->map);
    if (rc == NEURO_OK) rc = neuro_checkpoint_write(f->path, ckpt_path, NULL);
    if (rc == NEURO_OK) rc = ndyn_state_write(state_path, sbuf, slen);

    free(sbuf);
    return rc;
}

int forge_restore_state(NeuroForge *f, NeuroDyn *d,
                        const char *ckpt_path, const char *state_path) {
    if (!f || !d || !ckpt_path || !state_path) return NEURO_E_BAD_ARG;

    /* 先只读核对检查点摘要与侧车头部；任何不符都不触碰当前映射与运行体。 */
    NeuroMapped probe;
    int rc = neuro_io_open(ckpt_path, &probe, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) return rc;

    NeuroMetaSummary s;
    rc = meta_read(&probe, &s);
    neuro_io_close(&probe);
    if (rc != NEURO_OK) return rc;

    NeuroStateInfo info;
    rc = ndyn_state_info(state_path, &info);
    if (rc != NEURO_OK) return rc;

    if (!summary_matches(&s, &info)) return NEURO_E_STATE_MISMATCH;

    neuro_io_close(&f->map);
    rc = neuro_checkpoint_restore(ckpt_path, f->path);
    if (rc != NEURO_OK) return rc;

    rc = neuro_io_open(f->path, &f->map, NEURO_MIN_RUNNER_VERSION,
                       NEURO_IO_WRITABLE | NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) return rc;

    /* 恢复后复核容器摘要仍与侧车一致，再重绑突触。 */
    NeuroMetaSummary s2;
    rc = meta_read(&f->map, &s2);
    if (rc != NEURO_OK) return rc;
    if (!summary_matches(&s2, &info)) return NEURO_E_STATE_MISMATCH;

    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&f->map,
                                                       NEURO_BLOCK_WEIGHT, &raw);
    if (!syn || raw % sizeof(SynapseHot) != 0) return NEURO_E_BAD_BLOCK;
    if (raw / sizeof(SynapseHot) != s2.syn_count) return NEURO_E_STATE_MISMATCH;
    if (d->neuron_count != s2.neuron_count) return NEURO_E_STATE_MISMATCH;

    d->syn = syn;
    d->syn_const = NULL;
    d->syn_count = raw / sizeof(SynapseHot);
    d->train = 1;
    return ndyn_load_state(d, state_path);
}
