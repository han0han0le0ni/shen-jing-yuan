/* M5: .neuro container runtime (read-only mmap, checkpoint, delta rollback).
 *
 * Scope: mmap zero-copy load, block-table validation, optional CRC32,
 * atomic checkpoint, .delta append/replay, post-rollback trace settlement.
 *
 * Frozen M0 files (container_neuro.h / neuro_types.h) are NOT modified.
 * Container format version stays 1.
 */
#ifndef NEURO_IO_H
#define NEURO_IO_H

#include <stdint.h>
#include <stddef.h>

#include "container_neuro.h"

/* ------------------------------------------------------------- open flags */
enum {
    NEURO_IO_WRITABLE   = 1u << 0,  /* map writable (checkpoint/rollback) */
    NEURO_IO_VERIFY_CRC = 1u << 1   /* verify every block's CRC32 at open */
};

/* ------------------------------------------------ M5-specific error codes
 * M0 error enum is frozen, so these live in a separate negative range. */
enum {
    NEURO_E_IO             = -101,
    NEURO_E_TRUNCATED      = -102,
    NEURO_E_BAD_BLOCK      = -103,
    NEURO_E_CRC            = -104,
    NEURO_E_READ_ONLY      = -105,
    NEURO_E_DELTA_FORMAT   = -106,
    NEURO_E_DELTA_MISMATCH = -107,
    NEURO_E_CHECKPOINT     = -108,
    NEURO_E_UNSUPPORTED    = -109,
    NEURO_E_STATE_MISMATCH = -110,
    NEURO_E_STATE_CORRUPT  = -111
};

/* ------------------------------------------------------------ mapped file */
typedef struct {
    NeuroHeader     header;
    NeuroBlockEntry blocks[NEURO_BLOCK_COUNT];
    uint32_t        block_count;
    uint8_t        *base;       /* mapping base, NULL when closed */
    uint64_t        size;       /* mapped file size */
    int             writable;
    intptr_t        os_file;    /* HANDLE / fd */
    intptr_t        os_map;     /* HANDLE / unused */
} NeuroMapped;

/* open / close. runner_version is passed to neuro_header_check_runner. */
int  neuro_io_open(const char *path, NeuroMapped *out,
                   uint16_t runner_version, uint32_t flags);
void neuro_io_close(NeuroMapped *m);

/* block lookup; returns NULL when absent (trimmed container). */
const NeuroBlockEntry *neuro_io_block(const NeuroMapped *m, uint32_t type);
const void *neuro_io_block_data(const NeuroMapped *m, uint32_t type,
                                uint64_t *size_out);
/* NULL when the mapping is read-only. */
void *neuro_io_block_mut(NeuroMapped *m, uint32_t type, uint64_t *size_out);

int neuro_io_verify_crc(const NeuroMapped *m, uint32_t type);
int neuro_io_mapping_is_read_only(const NeuroMapped *m);
/* 可写映射落盘（检查点前调用；只读映射直接成功）。 */
int neuro_io_flush(NeuroMapped *m);
/* 重算所有未压缩块的 CRC32 并回写区块表项（需可写映射）。 */
int neuro_io_refresh_crc(NeuroMapped *m);

/* config_digest 位于头部 offset 48；写入需要 NEURO_IO_WRITABLE。 */
int neuro_io_set_config_digest(NeuroMapped *m, const uint8_t digest[8]);
int neuro_io_get_config_digest(const NeuroMapped *m, uint8_t out[8]);

/* CRC32 (poly 0xEDB88320), seed 0 for a fresh checksum. */
uint32_t neuro_crc32(uint32_t seed, const void *data, size_t n);

/* ------------------------------------------------------------ checkpoint
 * temp file -> fsync -> atomic rename. src is copied byte-for-byte. */
int neuro_checkpoint_write(const char *src_path, const char *dst_path,
                           uint32_t *crc_out);
int neuro_checkpoint_restore(const char *ckpt_path, const char *dst_path);

/* ------------------------------------------------ trace settlement (v1)
 * e is NOT rolled back. Known delta and delta <= 5*tau_e => decay;
 * unknown delta, tau_e == 0, or delta > 5*tau_e => clear.
 * Returns NEURO_TRACE_ACTION_DECAYED / _CLEARED, or negative on bad args. */
enum {
    NEURO_TRACE_ACTION_DECAYED = 0,
    NEURO_TRACE_ACTION_CLEARED = 1
};
int neuro_trace_settle(float e[3], float decay_per_tick, int delta_known,
                       uint32_t delta_ticks, uint32_t tau_e);

/* ------------------------------------------------------------------ delta
 * Record: {tick, block_type, offset(within block), value_size,
 *          old_value[8], new_value[8], crc32(over first 36 bytes)}
 * File:   magic "NDLT", version 1, record_size 40, base_tick, record_count,
 *         reserved. 20-byte header, records follow immediately. */
#pragma pack(push, 1)
typedef struct {
    uint8_t  magic[4];
    uint16_t version;
    uint16_t record_size;
    uint32_t base_tick;
    uint32_t record_count;
    uint32_t reserved;
} NeuroDeltaHeader;

typedef struct {
    uint32_t tick;
    uint32_t block_type;
    uint64_t offset;
    uint32_t value_size;
    uint8_t  old_value[8];
    uint8_t  new_value[8];
    uint32_t crc32;
} NeuroDeltaRecord;
#pragma pack(pop)
_Static_assert(sizeof(NeuroDeltaHeader) == 20, "NeuroDeltaHeader size");
_Static_assert(sizeof(NeuroDeltaRecord) == 40, "NeuroDeltaRecord size");

typedef struct {
    NeuroDeltaHeader  header;
    NeuroDeltaRecord *records;
    size_t            count;
} NeuroDeltaFile;

int  neuro_delta_create(const char *path, uint32_t base_tick);
int  neuro_delta_append(const char *path, const NeuroDeltaRecord *rec);
int  neuro_delta_append_value(const char *path, uint32_t tick,
                              uint32_t block_type, uint64_t offset,
                              const void *old_value, const void *new_value,
                              uint32_t value_size);
int  neuro_delta_load(const char *path, NeuroDeltaFile *out);
void neuro_delta_free(NeuroDeltaFile *f);
uint32_t neuro_delta_record_crc(const NeuroDeltaRecord *rec);
/* M9.2：折叠块 3 的重复更新（同 offset/size 保留首个 old、末个 new、首个 tick），
 * 净零更新丢弃；块 4/5 记录按原序保留。temp→fsync→rename，失败不动原文件。 */
int neuro_delta_compact(const char *path, uint32_t *before_out,
                        uint32_t *after_out);

/* Resolve a block type to its writable bytes. NULL => block unavailable. */
typedef uint8_t *(*NeuroBlockResolver)(void *ctx, uint32_t block_type,
                                       uint64_t *size_out);

/* Reverse-apply weight records (block_type == 3) in reverse file order.
 * Block types 4/5 (traces / metaplasticity) are skipped by design.
 * Each record verifies current bytes == new_value before writing old_value.
 * Returns NEURO_OK; *applied_out receives the number of applied records. */
int neuro_delta_reverse_apply(NeuroBlockResolver resolve, void *ctx,
                              const NeuroDeltaRecord *recs, size_t count,
                              uint32_t *applied_out);

/* ------------------------------------------------- rollback orchestration
 * Requires NEURO_IO_WRITABLE. Steps: reverse delta -> settle all SynapseHot.e
 * -> append health.jsonl line. */
int neuro_io_rollback(NeuroMapped *m, const char *delta_path,
                      const char *health_path, const char *checkpoint_id,
                      int delta_known, uint32_t delta_ticks, uint32_t tau_e,
                      float decay_per_tick,
                      uint32_t *applied_out, int *trace_action_out);

int neuro_health_log_rollback(const char *path, const char *checkpoint_id,
                              uint32_t delta_count, const char *trace_action);

const char *neuro_io_strerror(int code);

#endif /* NEURO_IO_H */
