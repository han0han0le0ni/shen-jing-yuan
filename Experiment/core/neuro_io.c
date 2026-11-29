/* M5: .neuro container runtime implementation.
 *
 * Windows uses CreateFileMapping/MapViewOfFile; other platforms use mmap.
 * Read-only loads never request write access. Checkpoints are written to a
 * temp file, flushed, then atomically renamed over the destination.
 */
#include "neuro_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <io.h>
#else
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <fcntl.h>
#  include <unistd.h>
#  include <errno.h>
#endif

/* ------------------------------------------------------------------- CRC */

/* M9.1：崩溃注入点。仅在 NEURO_FAULT 精确匹配时强杀，默认路径行为不变。 */
static void m9_fault(const char *point) {
    const char *v = getenv("NEURO_FAULT");
    if (v && strcmp(v, point) == 0) {
        fflush(NULL);
        _exit(137);
    }
}

static uint32_t g_crc_table[256];
static int      g_crc_ready = 0;

static void crc_init(void) {
    if (g_crc_ready) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++)
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        g_crc_table[i] = c;
    }
    g_crc_ready = 1;
}

uint32_t neuro_crc32(uint32_t seed, const void *data, size_t n) {
    crc_init();
    uint32_t c = seed ^ 0xFFFFFFFFu;
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++)
        c = g_crc_table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

/* --------------------------------------------------------------- helpers */

static int block_is_hot_type(uint32_t type) {
    return type == NEURO_BLOCK_WEIGHT ||
           type == NEURO_BLOCK_ELIGIBILITY_TRACE ||
           type == NEURO_BLOCK_METAPLASTICITY;
}

static int validate_index(NeuroMapped *m) {
    uint64_t index_end = (uint64_t)m->header.index_offset +
                         (uint64_t)m->header.block_count *
                         (uint64_t)sizeof(NeuroBlockEntry);
    if (index_end > m->size) return NEURO_E_BAD_HEADER;

    for (uint32_t i = 0; i < m->header.block_count; i++) {
        NeuroBlockEntry e;
        memcpy(&e, m->base + m->header.index_offset +
                    (uint64_t)i * sizeof(NeuroBlockEntry), sizeof(e));

        /* 块类型 1..9 均为文档定义值；NEURO_BLOCK_COUNT 是类型个数（9），
         * 因此有效上界是 > 而不是 >=（M7.1 需要类型 9 primitive_library）。 */
        if (e.type == 0 || e.type > NEURO_BLOCK_COUNT) return NEURO_E_BAD_BLOCK;
        for (uint32_t j = 0; j < i; j++)
            if (m->blocks[j].type == e.type) return NEURO_E_BAD_BLOCK;

        if (e.offset < index_end) return NEURO_E_BAD_BLOCK;
        if (e.comp_size > m->size || e.offset > m->size - e.comp_size)
            return NEURO_E_BAD_BLOCK;

        if (block_is_hot_type(e.type)) {
            if ((e.flags & NEURO_BLOCK_FLAG_HOT) == 0) return NEURO_E_BAD_BLOCK;
            if (e.flags & NEURO_BLOCK_FLAG_COMPRESSED) return NEURO_E_UNSUPPORTED;
        }
        /* No decompressor in M5: compressed blocks are refused explicitly. */
        if (e.flags & NEURO_BLOCK_FLAG_COMPRESSED) return NEURO_E_UNSUPPORTED;

        if (e.count != 0 && e.elem_size != 0) {
            if (e.count > (UINT64_MAX / (uint64_t)e.elem_size))
                return NEURO_E_BAD_BLOCK;
            if (e.raw_size != e.count * (uint64_t)e.elem_size)
                return NEURO_E_BAD_BLOCK;
        }
        if (e.raw_size < e.comp_size) return NEURO_E_BAD_BLOCK;

        m->blocks[i] = e;
    }
    return NEURO_OK;
}

const NeuroBlockEntry *neuro_io_block(const NeuroMapped *m, uint32_t type) {
    if (!m || !m->base) return NULL;
    for (uint32_t i = 0; i < m->block_count; i++)
        if (m->blocks[i].type == type) return &m->blocks[i];
    return NULL;
}

const void *neuro_io_block_data(const NeuroMapped *m, uint32_t type,
                                uint64_t *size_out) {
    const NeuroBlockEntry *e = neuro_io_block(m, type);
    if (!e) return NULL;
    if (size_out) *size_out = e->comp_size;
    return m->base + e->offset;
}

void *neuro_io_block_mut(NeuroMapped *m, uint32_t type, uint64_t *size_out) {
    if (!m || !m->base || !m->writable) return NULL;
    const NeuroBlockEntry *e = neuro_io_block(m, type);
    if (!e) return NULL;
    if (size_out) *size_out = e->comp_size;
    return m->base + e->offset;
}

int neuro_io_verify_crc(const NeuroMapped *m, uint32_t type) {
    const NeuroBlockEntry *e = neuro_io_block(m, type);
    if (!e) return NEURO_E_BAD_BLOCK;
    uint32_t got = neuro_crc32(0, m->base + e->offset, (size_t)e->comp_size);
    return got == e->crc32 ? NEURO_OK : NEURO_E_CRC;
}

int neuro_io_mapping_is_read_only(const NeuroMapped *m) {
    if (!m || !m->base) return -1;
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi;
    if (VirtualQuery(m->base, &mbi, sizeof(mbi)) == 0) return -1;
    return mbi.Protect == PAGE_READONLY ? 1 : 0;
#else
    return m->writable ? 0 : 1;
#endif
}

int neuro_io_flush(NeuroMapped *m) {
    if (!m || !m->base) return NEURO_E_BAD_ARG;
    if (!m->writable) return NEURO_OK;
#ifdef _WIN32
    if (!FlushViewOfFile(m->base, 0)) return NEURO_E_IO;
    if (!FlushFileBuffers((HANDLE)m->os_file)) return NEURO_E_IO;
#else
    if (msync(m->base, (size_t)m->size, MS_SYNC) != 0) return NEURO_E_IO;
#endif
    return NEURO_OK;
}

int neuro_io_refresh_crc(NeuroMapped *m) {
    if (!m || !m->base) return NEURO_E_BAD_ARG;
    if (!m->writable) return NEURO_E_READ_ONLY;

    for (uint32_t i = 0; i < m->block_count; i++) {
        NeuroBlockEntry *e = &m->blocks[i];
        if (e->flags & NEURO_BLOCK_FLAG_COMPRESSED) continue;
        uint32_t crc = neuro_crc32(0, m->base + e->offset, (size_t)e->comp_size);
        e->crc32 = crc;
        memcpy(m->base + m->header.index_offset +
                   (uint64_t)i * sizeof(NeuroBlockEntry) +
                   offsetof(NeuroBlockEntry, crc32),
               &crc, sizeof(crc));
    }
    return NEURO_OK;
}

int neuro_io_set_config_digest(NeuroMapped *m, const uint8_t digest[8]) {
    if (!m || !m->base || !digest) return NEURO_E_BAD_ARG;
    if (!m->writable) return NEURO_E_READ_ONLY;
    memcpy(m->base + offsetof(NeuroHeader, config_digest), digest, 8);
    memcpy(m->header.config_digest, digest, 8);
    return NEURO_OK;
}

int neuro_io_get_config_digest(const NeuroMapped *m, uint8_t out[8]) {
    if (!m || !m->base || !out) return NEURO_E_BAD_ARG;
    memcpy(out, m->base + offsetof(NeuroHeader, config_digest), 8);
    return NEURO_OK;
}

/* ------------------------------------------------------------------ open */

int neuro_io_open(const char *path, NeuroMapped *out,
                  uint16_t runner_version, uint32_t flags) {
    if (!path || !out) return NEURO_E_BAD_ARG;
    memset(out, 0, sizeof(*out));

    int writable = (flags & NEURO_IO_WRITABLE) != 0;

#ifdef _WIN32
    DWORD access = GENERIC_READ | (writable ? GENERIC_WRITE : 0);
    HANDLE f = CreateFileA(path, access, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) return NEURO_E_IO;

    LARGE_INTEGER li;
    if (!GetFileSizeEx(f, &li)) { CloseHandle(f); return NEURO_E_IO; }
    if (li.QuadPart < (LONGLONG)sizeof(NeuroHeader)) {
        CloseHandle(f);
        return NEURO_E_TRUNCATED;
    }
    uint64_t size = (uint64_t)li.QuadPart;

    uint8_t probe[10];
    DWORD got = 0;
    SetFilePointer(f, 0, NULL, FILE_BEGIN);
    if (!ReadFile(f, probe, sizeof(probe), &got, NULL) || got != sizeof(probe)) {
        CloseHandle(f);
        return NEURO_E_TRUNCATED;
    }
    int rc = neuro_magic_probe(probe);
    if (rc != NEURO_OK) { CloseHandle(f); return rc; }

    SetFilePointer(f, 0, NULL, FILE_BEGIN);
    if (!ReadFile(f, &out->header, sizeof(NeuroHeader), &got, NULL) ||
        got != sizeof(NeuroHeader)) {
        CloseHandle(f);
        return NEURO_E_TRUNCATED;
    }

    rc = neuro_header_validate(&out->header);
    if (rc == NEURO_OK) rc = neuro_header_check_runner(&out->header, runner_version);
    if (rc != NEURO_OK) { CloseHandle(f); return rc; }

    /* index table must fit inside the file before any mapping. */
    if (out->header.index_offset > size ||
        (uint64_t)out->header.block_count * sizeof(NeuroBlockEntry) >
            size - out->header.index_offset) {
        CloseHandle(f);
        return NEURO_E_BAD_HEADER;
    }

    HANDLE hmap = CreateFileMappingA(f, NULL, writable ? PAGE_READWRITE : PAGE_READONLY,
                                     0, 0, NULL);
    if (!hmap) { CloseHandle(f); return NEURO_E_IO; }
    void *base = MapViewOfFile(hmap, writable ? FILE_MAP_WRITE : FILE_MAP_READ,
                               0, 0, 0);
    if (!base) { CloseHandle(hmap); CloseHandle(f); return NEURO_E_IO; }

    out->base = (uint8_t *)base;
    out->size = size;
    out->writable = writable;
    out->os_file = (intptr_t)f;
    out->os_map = (intptr_t)hmap;
#else
    int fd = open(path, writable ? O_RDWR : O_RDONLY);
    if (fd < 0) return NEURO_E_IO;

    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < (uint64_t)sizeof(NeuroHeader)) {
        close(fd);
        return NEURO_E_TRUNCATED;
    }
    uint64_t size = (uint64_t)st.st_size;

    uint8_t probe[10];
    if (pread(fd, probe, sizeof(probe), 0) != (ssize_t)sizeof(probe)) {
        close(fd);
        return NEURO_E_TRUNCATED;
    }
    int rc = neuro_magic_probe(probe);
    if (rc != NEURO_OK) { close(fd); return rc; }

    if (pread(fd, &out->header, sizeof(NeuroHeader), 0) !=
        (ssize_t)sizeof(NeuroHeader)) {
        close(fd);
        return NEURO_E_TRUNCATED;
    }

    rc = neuro_header_validate(&out->header);
    if (rc == NEURO_OK) rc = neuro_header_check_runner(&out->header, runner_version);
    if (rc != NEURO_OK) { close(fd); return rc; }

    if (out->header.index_offset > size ||
        (uint64_t)out->header.block_count * sizeof(NeuroBlockEntry) >
            size - out->header.index_offset) {
        close(fd);
        return NEURO_E_BAD_HEADER;
    }

    int prot = PROT_READ | (writable ? PROT_WRITE : 0);
    void *base = mmap(NULL, (size_t)size, prot, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { close(fd); return NEURO_E_IO; }

    out->base = (uint8_t *)base;
    out->size = size;
    out->writable = writable;
    out->os_file = (intptr_t)fd;
    out->os_map = 0;
#endif

    /* Re-read the header from the mapping: probe/header and mapping agree. */
    if (memcmp(out->base, &out->header, sizeof(NeuroHeader)) != 0) {
        neuro_io_close(out);
        return NEURO_E_BAD_HEADER;
    }

    out->block_count = out->header.block_count;
    int vrc = validate_index(out);
    if (vrc != NEURO_OK) { neuro_io_close(out); return vrc; }

    if (flags & NEURO_IO_VERIFY_CRC) {
        for (uint32_t i = 0; i < out->block_count; i++) {
            int crc = neuro_io_verify_crc(out, out->blocks[i].type);
            if (crc != NEURO_OK) { neuro_io_close(out); return crc; }
        }
    }
    return NEURO_OK;
}

void neuro_io_close(NeuroMapped *m) {
    if (!m) return;
#ifdef _WIN32
    if (m->base) UnmapViewOfFile(m->base);
    if (m->os_map) CloseHandle((HANDLE)m->os_map);
    if (m->os_file) CloseHandle((HANDLE)m->os_file);
#else
    if (m->base && m->size) munmap(m->base, (size_t)m->size);
    if (m->os_file) close((int)m->os_file);
#endif
    memset(m, 0, sizeof(*m));
}

/* ------------------------------------------------------------- checkpoint */

static int copy_file_atomic(const char *src, const char *dst, uint32_t *crc_out) {
    FILE *in = fopen(src, "rb");
    if (!in) return NEURO_E_IO;

    size_t tlen = strlen(dst) + 5;
    char *tmp = (char *)malloc(tlen);
    if (!tmp) { fclose(in); return NEURO_E_IO; }
    snprintf(tmp, tlen, "%s.tmp", dst);

    FILE *out = fopen(tmp, "wb");
    if (!out) { free(tmp); fclose(in); return NEURO_E_IO; }

    const size_t k_buf = 1u << 20;
    uint8_t *buf = (uint8_t *)malloc(k_buf);
    if (!buf) { fclose(in); fclose(out); remove(tmp); free(tmp); return NEURO_E_IO; }

    uint32_t crc = 0;
    int ok = 1;
    for (;;) {
        size_t n = fread(buf, 1, k_buf, in);
        if (n > 0) {
            crc = neuro_crc32(crc, buf, n);
            if (fwrite(buf, 1, n, out) != n) { ok = 0; break; }
        }
        if (n < k_buf) {
            if (ferror(in)) ok = 0;
            break;
        }
    }
    free(buf);
    fclose(in);

    if (ok) {
        if (fflush(out) != 0) ok = 0;
#ifdef _WIN32
        if (ok && _commit(_fileno(out)) != 0) ok = 0;
#else
        if (ok && fsync(fileno(out)) != 0) ok = 0;
#endif
    }
    if (fclose(out) != 0) ok = 0;

    if (ok) m9_fault("ckpt_after_temp");
    if (ok) {
#ifdef _WIN32
        if (!MoveFileExA(tmp, dst, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            ok = 0;
#else
        if (rename(tmp, dst) != 0) ok = 0;
#endif
    }
    if (ok) m9_fault("ckpt_after_rename");
    if (!ok) remove(tmp);
    free(tmp);
    if (!ok) return NEURO_E_CHECKPOINT;
    if (crc_out) *crc_out = crc;
    return NEURO_OK;
}

int neuro_checkpoint_write(const char *src_path, const char *dst_path,
                           uint32_t *crc_out) {
    if (!src_path || !dst_path) return NEURO_E_BAD_ARG;
    return copy_file_atomic(src_path, dst_path, crc_out);
}

int neuro_checkpoint_restore(const char *ckpt_path, const char *dst_path) {
    if (!ckpt_path || !dst_path) return NEURO_E_BAD_ARG;
    return copy_file_atomic(ckpt_path, dst_path, NULL);
}

/* --------------------------------------------------------- trace settle */

static int settle_decision(int delta_known, uint32_t delta_ticks, uint32_t tau_e) {
    if (!delta_known) return NEURO_TRACE_ACTION_CLEARED;
    if (tau_e == 0) return NEURO_TRACE_ACTION_CLEARED;
    if ((uint64_t)delta_ticks > 5ull * (uint64_t)tau_e)
        return NEURO_TRACE_ACTION_CLEARED;
    return NEURO_TRACE_ACTION_DECAYED;
}

int neuro_trace_settle(float e[3], float decay_per_tick, int delta_known,
                       uint32_t delta_ticks, uint32_t tau_e) {
    if (!e) return NEURO_E_BAD_ARG;
    int action = settle_decision(delta_known, delta_ticks, tau_e);
    if (action == NEURO_TRACE_ACTION_CLEARED) {
        e[0] = e[1] = e[2] = 0.0f;
        return action;
    }
    neuro_trace_after_rollback(e, decay_per_tick, delta_ticks);
    return action;
}

/* ---------------------------------------------------------------- delta */

static const uint8_t k_delta_magic[4] = { 'N', 'D', 'L', 'T' };

uint32_t neuro_delta_record_crc(const NeuroDeltaRecord *rec) {
    if (!rec) return 0;
    return neuro_crc32(0, rec, offsetof(NeuroDeltaRecord, crc32));
}

int neuro_delta_create(const char *path, uint32_t base_tick) {
    if (!path) return NEURO_E_BAD_ARG;
    FILE *f = fopen(path, "wb");
    if (!f) return NEURO_E_IO;
    NeuroDeltaHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, k_delta_magic, 4);
    h.version = 1;
    h.record_size = (uint16_t)sizeof(NeuroDeltaRecord);
    h.base_tick = base_tick;
    h.record_count = 0;
    int ok = fwrite(&h, sizeof(h), 1, f) == 1;
    if (ok) ok = fflush(f) == 0;
    if (fclose(f) != 0) ok = 0;
    return ok ? NEURO_OK : NEURO_E_IO;
}

int neuro_delta_append(const char *path, const NeuroDeltaRecord *rec) {
    if (!path || !rec) return NEURO_E_BAD_ARG;
    FILE *f = fopen(path, "r+b");
    if (!f) return NEURO_E_IO;

    NeuroDeltaHeader h;
    if (fread(&h, sizeof(h), 1, f) != 1 ||
        memcmp(h.magic, k_delta_magic, 4) != 0 ||
        h.version != 1 || h.record_size != sizeof(NeuroDeltaRecord)) {
        fclose(f);
        return NEURO_E_DELTA_FORMAT;
    }

    NeuroDeltaRecord r = *rec;
    r.crc32 = neuro_delta_record_crc(&r);

    if (fseek(f, 0, SEEK_END) != 0 ||
        fwrite(&r, sizeof(r), 1, f) != 1) {
        fclose(f);
        return NEURO_E_IO;
    }
    h.record_count++;
    if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&h, sizeof(h), 1, f) != 1 ||
        fflush(f) != 0) {
        fclose(f);
        return NEURO_E_IO;
    }
#ifdef _WIN32
    _commit(_fileno(f));
#else
    fsync(fileno(f));
#endif
    if (fclose(f) != 0) return NEURO_E_IO;
    return NEURO_OK;
}

int neuro_delta_append_value(const char *path, uint32_t tick,
                             uint32_t block_type, uint64_t offset,
                             const void *old_value, const void *new_value,
                             uint32_t value_size) {
    if (!path || !old_value || !new_value) return NEURO_E_BAD_ARG;
    if (value_size != 1 && value_size != 2 && value_size != 4 && value_size != 8)
        return NEURO_E_BAD_ARG;
    NeuroDeltaRecord r;
    memset(&r, 0, sizeof(r));
    r.tick = tick;
    r.block_type = block_type;
    r.offset = offset;
    r.value_size = value_size;
    memcpy(r.old_value, old_value, value_size);
    memcpy(r.new_value, new_value, value_size);
    return neuro_delta_append(path, &r);
}

int neuro_delta_load(const char *path, NeuroDeltaFile *out) {
    if (!path || !out) return NEURO_E_BAD_ARG;
    memset(out, 0, sizeof(*out));

    FILE *f = fopen(path, "rb");
    if (!f) return NEURO_E_IO;

    NeuroDeltaHeader h;
    if (fread(&h, sizeof(h), 1, f) != 1 ||
        memcmp(h.magic, k_delta_magic, 4) != 0 ||
        h.version != 1 || h.record_size != sizeof(NeuroDeltaRecord)) {
        fclose(f);
        return NEURO_E_DELTA_FORMAT;
    }

    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NEURO_E_IO; }
    long fsize = ftell(f);
    if (fsize < 0) { fclose(f); return NEURO_E_IO; }
    long body = (long)((uint64_t)h.record_count * sizeof(NeuroDeltaRecord));
    if ((uint64_t)fsize < (uint64_t)sizeof(h) ||
        (uint64_t)(fsize - (long)sizeof(h)) != (uint64_t)body) {
        fclose(f);
        return NEURO_E_DELTA_FORMAT;
    }

    NeuroDeltaRecord *recs = NULL;
    if (h.record_count > 0) {
        recs = (NeuroDeltaRecord *)malloc((size_t)body);
        if (!recs) { fclose(f); return NEURO_E_IO; }
        if (fseek(f, (long)sizeof(h), SEEK_SET) != 0 ||
            fread(recs, sizeof(NeuroDeltaRecord), h.record_count, f) !=
                h.record_count) {
            free(recs);
            fclose(f);
            return NEURO_E_IO;
        }
        for (uint32_t i = 0; i < h.record_count; i++) {
            if (recs[i].crc32 != neuro_delta_record_crc(&recs[i])) {
                free(recs);
                fclose(f);
                return NEURO_E_DELTA_FORMAT;
            }
        }
    }
    fclose(f);
    out->header = h;
    out->records = recs;
    out->count = h.record_count;
    return NEURO_OK;
}

void neuro_delta_free(NeuroDeltaFile *f) {
    if (!f) return;
    free(f->records);
    memset(f, 0, sizeof(*f));
}

typedef struct {
    uint64_t off;
    uint32_t size;
    uint32_t idx;
} DeltaKey;

static int delta_key_cmp(const void *pa, const void *pb) {
    const DeltaKey *a = (const DeltaKey *)pa;
    const DeltaKey *b = (const DeltaKey *)pb;
    if (a->off != b->off) return a->off < b->off ? -1 : 1;
    if (a->size != b->size) return a->size < b->size ? -1 : 1;
    return a->idx < b->idx ? -1 : (a->idx > b->idx ? 1 : 0);
}

int neuro_delta_compact(const char *path, uint32_t *before_out,
                        uint32_t *after_out) {
    if (!path) return NEURO_E_BAD_ARG;
    NeuroDeltaFile df;
    int rc = neuro_delta_load(path, &df);
    if (rc != NEURO_OK) return rc;

    size_t nw = 0;
    for (size_t i = 0; i < df.count; i++) {
        const NeuroDeltaRecord *r = &df.records[i];
        if (r->block_type == NEURO_BLOCK_WEIGHT &&
            (r->value_size == 1 || r->value_size == 2 ||
             r->value_size == 4 || r->value_size == 8))
            nw++;
    }

    DeltaKey *keys = NULL;
    NeuroDeltaRecord *out = NULL;
    size_t on = 0;
    if (nw) {
        keys = (DeltaKey *)malloc(nw * sizeof(DeltaKey));
        if (!keys) { neuro_delta_free(&df); return NEURO_E_IO; }
        size_t k = 0;
        for (size_t i = 0; i < df.count; i++) {
            const NeuroDeltaRecord *r = &df.records[i];
            if (r->block_type != NEURO_BLOCK_WEIGHT) continue;
            if (r->value_size != 1 && r->value_size != 2 &&
                r->value_size != 4 && r->value_size != 8) continue;
            keys[k].off = r->offset;
            keys[k].size = r->value_size;
            keys[k].idx = (uint32_t)i;
            k++;
        }
        qsort(keys, nw, sizeof(DeltaKey), delta_key_cmp);
    }

    out = (NeuroDeltaRecord *)malloc((df.count ? df.count : 1) *
                                     sizeof(NeuroDeltaRecord));
    if (!out) { free(keys); neuro_delta_free(&df); return NEURO_E_IO; }

    /* 非权重记录按原序保留（逆放会跳过块 4/5）。 */
    for (size_t i = 0; i < df.count; i++) {
        const NeuroDeltaRecord *r = &df.records[i];
        if (r->block_type == NEURO_BLOCK_WEIGHT &&
            (r->value_size == 1 || r->value_size == 2 ||
             r->value_size == 4 || r->value_size == 8))
            continue;
        out[on++] = *r;
    }

    /* 同一 (offset,size) 折叠为（首个 old，末个 new）；净零丢弃。 */
    for (size_t i = 0; i < nw; ) {
        size_t j = i + 1;
        while (j < nw && keys[j].off == keys[i].off &&
               keys[j].size == keys[i].size)
            j++;
        const NeuroDeltaRecord *first = &df.records[keys[i].idx];
        const NeuroDeltaRecord *last = &df.records[keys[j - 1].idx];
        if (memcmp(first->old_value, last->new_value,
                   first->value_size) != 0) {
            NeuroDeltaRecord nr;
            memset(&nr, 0, sizeof(nr));
            nr.tick = first->tick;
            nr.block_type = NEURO_BLOCK_WEIGHT;
            nr.offset = first->offset;
            nr.value_size = first->value_size;
            memcpy(nr.old_value, first->old_value, first->value_size);
            memcpy(nr.new_value, last->new_value, first->value_size);
            out[on++] = nr;
        }
        i = j;
    }

    size_t tlen = strlen(path) + 5;
    char *tmp = (char *)malloc(tlen);
    if (!tmp) { free(out); free(keys); neuro_delta_free(&df); return NEURO_E_IO; }
    snprintf(tmp, tlen, "%s.tmp", path);

    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); free(out); free(keys); neuro_delta_free(&df); return NEURO_E_IO; }

    int ok = 1;
    NeuroDeltaHeader oh = df.header;
    oh.record_count = (uint32_t)on;
    oh.reserved = 0;
    if (fwrite(&oh, sizeof(oh), 1, f) != 1) ok = 0;
    for (size_t i = 0; ok && i < on; i++) {
        NeuroDeltaRecord r = out[i];
        r.crc32 = neuro_delta_record_crc(&r);
        if (fwrite(&r, sizeof(r), 1, f) != 1) ok = 0;
    }
    if (ok && fflush(f) != 0) ok = 0;
#ifdef _WIN32
    if (ok && _commit(_fileno(f)) != 0) ok = 0;
#else
    if (ok && fsync(fileno(f)) != 0) ok = 0;
#endif
    if (fclose(f) != 0) ok = 0;

    if (ok) m9_fault("delta_after_temp");
    if (ok) {
#ifdef _WIN32
        if (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            ok = 0;
#else
        if (rename(tmp, path) != 0) ok = 0;
#endif
    }
    if (ok) m9_fault("delta_after_rename");
    if (!ok) remove(tmp);

    free(tmp);
    if (before_out) *before_out = (uint32_t)df.count;
    if (after_out) *after_out = (uint32_t)on;
    free(out);
    free(keys);
    neuro_delta_free(&df);
    return ok ? NEURO_OK : NEURO_E_IO;
}

int neuro_delta_reverse_apply(NeuroBlockResolver resolve, void *ctx,
                              const NeuroDeltaRecord *recs, size_t count,
                              uint32_t *applied_out) {
    if ((!resolve) || (!recs && count != 0)) return NEURO_E_BAD_ARG;
    if (applied_out) *applied_out = 0;

    uint32_t applied = 0;
    /* Reverse chronological order; verify new_value before restoring old. */
    for (size_t i = count; i-- > 0; ) {
        const NeuroDeltaRecord *r = &recs[i];
        if (r->block_type == NEURO_BLOCK_ELIGIBILITY_TRACE ||
            r->block_type == NEURO_BLOCK_METAPLASTICITY) {
            continue; /* traces are not rolled back */
        }
        if (r->block_type != NEURO_BLOCK_WEIGHT) return NEURO_E_DELTA_FORMAT;
        if (r->value_size != 1 && r->value_size != 2 &&
            r->value_size != 4 && r->value_size != 8)
            return NEURO_E_DELTA_FORMAT;

        uint64_t bsize = 0;
        uint8_t *bytes = resolve(ctx, r->block_type, &bsize);
        if (!bytes) return NEURO_E_BAD_BLOCK;
        if (r->offset > bsize ||
            (uint64_t)r->value_size > bsize - r->offset)
            return NEURO_E_DELTA_FORMAT;

        if (memcmp(bytes + r->offset, r->new_value, r->value_size) != 0)
            return NEURO_E_DELTA_MISMATCH;
        memcpy(bytes + r->offset, r->old_value, r->value_size);
        applied++;
    }
    if (applied_out) *applied_out = applied;
    return NEURO_OK;
}

/* -------------------------------------------------------------- rollback */

typedef struct {
    NeuroMapped *m;
} MapResolverCtx;

static uint8_t *map_resolver(void *ctx, uint32_t block_type, uint64_t *size_out) {
    MapResolverCtx *c = (MapResolverCtx *)ctx;
    const NeuroBlockEntry *e = neuro_io_block(c->m, block_type);
    if (!e) return NULL;
    if (e->flags & NEURO_BLOCK_FLAG_COMPRESSED) return NULL;
    if (size_out) *size_out = e->raw_size;
    return c->m->base + e->offset;
}

int neuro_health_log_rollback(const char *path, const char *checkpoint_id,
                              uint32_t delta_count, const char *trace_action) {
    if (!path || !checkpoint_id || !trace_action) return NEURO_E_BAD_ARG;
    FILE *f = fopen(path, "ab");
    if (!f) return NEURO_E_IO;
    int ok = fprintf(f,
                     "{\"event\":\"rollback\",\"checkpoint_id\":\"%s\","
                     "\"delta_count\":%u,\"trace_action\":\"%s\"}\n",
                     checkpoint_id, (unsigned)delta_count, trace_action) > 0;
    if (ok) ok = fflush(f) == 0;
    if (fclose(f) != 0) ok = 0;
    return ok ? NEURO_OK : NEURO_E_IO;
}

int neuro_io_rollback(NeuroMapped *m, const char *delta_path,
                      const char *health_path, const char *checkpoint_id,
                      int delta_known, uint32_t delta_ticks, uint32_t tau_e,
                      float decay_per_tick,
                      uint32_t *applied_out, int *trace_action_out) {
    if (!m || !m->base || !delta_path) return NEURO_E_BAD_ARG;
    if (!m->writable) return NEURO_E_READ_ONLY;

    NeuroDeltaFile df;
    int rc = neuro_delta_load(delta_path, &df);
    if (rc != NEURO_OK) return rc;

    MapResolverCtx ctx = { m };
    uint32_t applied = 0;
    rc = neuro_delta_reverse_apply(map_resolver, &ctx, df.records, df.count,
                                   &applied);
    if (rc != NEURO_OK) {
        neuro_delta_free(&df);
        return rc;
    }

    int action = settle_decision(delta_known, delta_ticks, tau_e);
    const NeuroBlockEntry *w = neuro_io_block(m, NEURO_BLOCK_WEIGHT);
    if (w && w->elem_size == (uint32_t)sizeof(SynapseHot)) {
        uint64_t n = w->raw_size / (uint64_t)sizeof(SynapseHot);
        uint8_t *p = m->base + w->offset;
        for (uint64_t i = 0; i < n; i++) {
            SynapseHot *s = (SynapseHot *)(void *)(p + i * sizeof(SynapseHot));
            (void)neuro_trace_settle(s->e, decay_per_tick, delta_known,
                                     delta_ticks, tau_e);
        }
    }

    if (health_path && checkpoint_id) {
        int hrc = neuro_health_log_rollback(
            health_path, checkpoint_id, applied,
            action == NEURO_TRACE_ACTION_CLEARED ? "cleared" : "decayed");
        if (hrc != NEURO_OK) {
            neuro_delta_free(&df);
            return hrc;
        }
    }

    if (applied_out) *applied_out = applied;
    if (trace_action_out) *trace_action_out = action;
    neuro_delta_free(&df);
    return NEURO_OK;
}

/* -------------------------------------------------------------- strerror */

const char *neuro_io_strerror(int code) {
    switch (code) {
    case NEURO_OK: return "ok";
    case NEURO_E_BAD_ARG: return "bad argument";
    case NEURO_E_BAD_MAGIC: return "bad magic";
    case NEURO_E_BAD_BOM: return "bad BOM";
    case NEURO_E_BAD_FLOAT: return "bad float format";
    case NEURO_E_BAD_HEADER: return "bad header";
    case NEURO_E_RUNNER_TOO_OLD: return "runner too old";
    case NEURO_E_FORMAT_TOO_NEW: return "format too new";
    case NEURO_E_IO: return "io error";
    case NEURO_E_TRUNCATED: return "truncated file";
    case NEURO_E_BAD_BLOCK: return "bad block entry";
    case NEURO_E_CRC: return "crc mismatch";
    case NEURO_E_READ_ONLY: return "read-only mapping";
    case NEURO_E_DELTA_FORMAT: return "bad delta format";
    case NEURO_E_DELTA_MISMATCH: return "delta new_value mismatch";
    case NEURO_E_CHECKPOINT: return "checkpoint failed";
    case NEURO_E_UNSUPPORTED: return "unsupported block";
    case NEURO_E_STATE_MISMATCH: return "state does not match runtime";
    case NEURO_E_STATE_CORRUPT: return "corrupt state file";
    default: return "unknown";
    }
}
