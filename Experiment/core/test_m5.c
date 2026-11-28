/* M5 acceptance test: .neuro mmap load, checkpoint, delta rollback, trace
 * settlement, header rejection, read-only protection, trimming, CRC.
 * Test data is written to %TEMP% and removed at exit.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>

#include "neuro_types.h"
#include "seed_bundle.h"
#include "container_neuro.h"
#include "neuro_io.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#else
#  include <sys/time.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  include <dirent.h>
#endif

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

static char g_dir[600];
static char g_path[256][800];
static int  g_path_i = 0;

static const char *P(const char *name) {
    char *buf = g_path[g_path_i++ % 256];
    snprintf(buf, 800, "%s\\%s", g_dir, name);
    return buf;
}

static double now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
#endif
}

static int file_exists(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static long file_size(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

static int read_part(const char *path, long off, void *buf, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, off, SEEK_SET) != 0 || fread(buf, 1, n, f) != n) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static int patch_bytes(const char *path, long off, const void *data, size_t n) {
    FILE *f = fopen(path, "r+b");
    if (!f) return -1;
    if (fseek(f, off, SEEK_SET) != 0 || fwrite(data, 1, n, f) != n) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static int files_equal(const char *a, const char *b) {
    long na = file_size(a), nb = file_size(b);
    if (na < 0 || na != nb) return 0;
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    if (!fa || !fb) { if (fa) fclose(fa); if (fb) fclose(fb); return 0; }
    int eq = 1;
    unsigned char ba[4096], bb[4096];
    for (;;) {
        size_t ra = fread(ba, 1, sizeof(ba), fa);
        size_t rb = fread(bb, 1, sizeof(bb), fb);
        if (ra != rb || memcmp(ba, bb, ra) != 0) { eq = 0; break; }
        if (ra == 0) break;
    }
    fclose(fa);
    fclose(fb);
    return eq;
}

static int copy_prefix(const char *src, const char *dst, size_t n) {
    FILE *in = fopen(src, "rb");
    if (!in) return -1;
    FILE *out = fopen(dst, "wb");
    if (!out) { fclose(in); return -1; }
    unsigned char buf[4096];
    size_t left = n;
    while (left > 0) {
        size_t want = left < sizeof(buf) ? left : sizeof(buf);
        size_t got = fread(buf, 1, want, in);
        if (got != want || fwrite(buf, 1, got, out) != got) {
            fclose(in); fclose(out); return -1;
        }
        left -= got;
    }
    fclose(in);
    fclose(out);
    return 0;
}

/* ------------------------------------------------------ synthetic builder */

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

static int build_container(const char *path, uint64_t syn_count, int include_meta) {
    uint32_t block_count = include_meta ? 2u : 1u;
    uint64_t index_off = sizeof(NeuroHeader);
    uint64_t data_off = index_off +
                        (uint64_t)block_count * sizeof(NeuroBlockEntry);
    uint64_t wbytes = syn_count * (uint64_t)sizeof(SynapseHot);
    uint64_t meta_bytes = include_meta ? 64u : 0u;
    uint64_t total = data_off + wbytes + meta_bytes;

    uint8_t *raw = (uint8_t *)calloc(1, (size_t)total);
    if (!raw) return -1;

    NeuroHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, k_magic, NEURO_MAGIC_SIZE);
    h.bom = NEURO_BOM_LE;
    h.float_format = NEURO_FLOAT_IEEE754;
    h.format_version = NEURO_FORMAT_VERSION;
    h.min_runner_version = NEURO_MIN_RUNNER_VERSION;
    h.header_size = (uint16_t)sizeof(NeuroHeader);
    neuro_seed_bundle_init(&h.seed, 20261129u);
    h.index_offset = index_off;
    h.block_count = block_count;
    h.reserved = 0;
    memcpy(raw, &h, sizeof(h));

    SynapseHot *syn = (SynapseHot *)(void *)(raw + data_off);
    for (uint64_t i = 0; i < syn_count; i++) {
        syn[i].pre = (uint32_t)(i % 1000u);
        syn[i].post = (uint32_t)((i * 7u) % 1000u);
        syn[i].w = 1.0f + (float)(i % 97u) * 0.001f;
        syn[i].e[0] = syn[i].e[1] = syn[i].e[2] = 0.0f;
        syn[i].p_half = 0;
        syn[i].flags = (i % 3u == 0u) ? (uint16_t)NEURO_SYN_ER_ELIGIBLE : 0;
        syn[i].last_tick = (uint32_t)(i % 100000u);
    }

    NeuroBlockEntry w;
    memset(&w, 0, sizeof(w));
    w.type = NEURO_BLOCK_WEIGHT;
    w.flags = NEURO_BLOCK_FLAG_HOT;
    w.offset = data_off;
    w.comp_size = wbytes;
    w.raw_size = wbytes;
    w.count = syn_count;
    w.elem_size = (uint32_t)sizeof(SynapseHot);
    w.crc32 = neuro_crc32(0, raw + data_off, (size_t)wbytes);
    memcpy(raw + index_off, &w, sizeof(w));

    if (include_meta) {
        uint8_t *meta = raw + data_off + wbytes;
        for (int i = 0; i < 64; i++) meta[i] = (uint8_t)('A' + (i % 26));
        NeuroBlockEntry me;
        memset(&me, 0, sizeof(me));
        me.type = NEURO_BLOCK_METADATA;
        me.flags = 0;
        me.offset = data_off + wbytes;
        me.comp_size = 64;
        me.raw_size = 64;
        me.count = 0;
        me.elem_size = 0;
        me.crc32 = neuro_crc32(0, meta, 64);
        memcpy(raw + index_off + sizeof(NeuroBlockEntry), &me, sizeof(me));
    }

    FILE *f = fopen(path, "wb");
    if (!f) { free(raw); return -1; }
    int ok = fwrite(raw, 1, (size_t)total, f) == (size_t)total;
    if (fclose(f) != 0) ok = 0;
    free(raw);
    return ok ? 0 : -1;
}

/* ------------------------------------------------------------- A1 / A10 */

static void test_load_1m(void) {
    const uint64_t n = 1000000ull;
    const char *path = P("big.neuro");
    CHECK(build_container(path, n, 1) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_VERIFY_CRC);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) {
        printf("  open failed: %s\n", neuro_io_strerror(rc));
        return;
    }
    neuro_io_close(&m);

    double t0 = now_sec();
    rc = neuro_io_open(path, &m, 1, NEURO_IO_VERIFY_CRC);
    double dt = now_sec() - t0;
    CHECK(rc == NEURO_OK);
    if (rc == NEURO_OK) {
        double mb = 32.0;
        printf("  load 1M synapses (32 MB, incl CRC): %.3f s  (%.1f MB/s)\n",
               dt, mb / dt);
        CHECK(dt < 1.0);

        const NeuroBlockEntry *w = neuro_io_block(&m, NEURO_BLOCK_WEIGHT);
        CHECK(w != NULL);
        if (w) {
            CHECK(w->count == n);
            CHECK(w->elem_size == sizeof(SynapseHot));
            CHECK(w->raw_size == n * sizeof(SynapseHot));
            uint64_t sz = 0;
            const void *d1 = neuro_io_block_data(&m, NEURO_BLOCK_WEIGHT, &sz);
            const void *d2 = neuro_io_block_data(&m, NEURO_BLOCK_WEIGHT, NULL);
            CHECK(d1 == m.base + w->offset);       /* zero copy */
            CHECK(d1 == d2);
            CHECK(sz == w->raw_size);
            CHECK(neuro_io_verify_crc(&m, NEURO_BLOCK_WEIGHT) == NEURO_OK);
            CHECK(neuro_io_verify_crc(&m, NEURO_BLOCK_METADATA) == NEURO_OK);
        }
        neuro_io_close(&m);
    }
}

/* ------------------------------------------------------------------- A5 */

static void expect_open_error(const char *path, int want) {
    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, 0);
    CHECK(rc == want);
    if (rc != want)
        printf("  expected %d (%s), got %d (%s)\n",
               want, neuro_io_strerror(want), rc, neuro_io_strerror(rc));
    if (rc == NEURO_OK) neuro_io_close(&m);
}

static void test_reject_bad(void) {
    const char *base = P("base.neuro");
    CHECK(build_container(base, 1000, 1) == 0);

    uint8_t b8;
    uint16_t b16;
    uint32_t b32;
    uint64_t b64;

    const char *p;
    p = P("bad_magic.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b8 = 'X';
    CHECK(patch_bytes(p, 0, &b8, 1) == 0);
    expect_open_error(p, NEURO_E_BAD_MAGIC);

    p = P("bad_bom.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b8 = 0x02;
    CHECK(patch_bytes(p, 8, &b8, 1) == 0);
    expect_open_error(p, NEURO_E_BAD_BOM);

    p = P("bad_float.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b8 = 0x02;
    CHECK(patch_bytes(p, 9, &b8, 1) == 0);
    expect_open_error(p, NEURO_E_BAD_FLOAT);

    p = P("bad_version.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b16 = 99;
    CHECK(patch_bytes(p, 10, &b16, 2) == 0);
    expect_open_error(p, NEURO_E_FORMAT_TOO_NEW);

    p = P("bad_runner.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b16 = 5;
    CHECK(patch_bytes(p, 12, &b16, 2) == 0);
    expect_open_error(p, NEURO_E_RUNNER_TOO_OLD);

    p = P("bad_hsize.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b16 = 64;
    CHECK(patch_bytes(p, 14, &b16, 2) == 0);
    expect_open_error(p, NEURO_E_BAD_HEADER);

    p = P("bad_bcount.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b32 = 9;
    CHECK(patch_bytes(p, 64, &b32, 4) == 0);
    expect_open_error(p, NEURO_E_BAD_HEADER);

    p = P("bad_index.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b64 = 8;
    CHECK(patch_bytes(p, 56, &b64, 8) == 0);
    expect_open_error(p, NEURO_E_BAD_HEADER);

    p = P("trunc.neuro");
    CHECK(copy_prefix(base, p, 40) == 0);
    expect_open_error(p, NEURO_E_TRUNCATED);

    p = P("bad_boffset.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b64 = 0xFFFFFFFFull;
    CHECK(patch_bytes(p, 72 + 8, &b64, 8) == 0);  /* first entry offset */
    expect_open_error(p, NEURO_E_BAD_BLOCK);

    p = P("bad_compressed.neuro");
    CHECK(copy_prefix(base, p, (size_t)file_size(base)) == 0);
    b32 = NEURO_BLOCK_FLAG_HOT | NEURO_BLOCK_FLAG_COMPRESSED;
    CHECK(patch_bytes(p, 72 + 4, &b32, 4) == 0);  /* first entry flags */
    expect_open_error(p, NEURO_E_UNSUPPORTED);
}

/* ------------------------------------------------------------------- A6 */

static void test_read_only(void) {
    const char *path = P("ro.neuro");
    CHECK(build_container(path, 256, 0) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, 0);
    CHECK(rc == NEURO_OK);
    if (rc == NEURO_OK) {
        CHECK(neuro_io_mapping_is_read_only(&m) == 1);
        CHECK(neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, NULL) == NULL);
        CHECK(neuro_io_block_data(&m, NEURO_BLOCK_WEIGHT, NULL) != NULL);
        neuro_io_close(&m);
    }

    rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc == NEURO_OK) {
        CHECK(neuro_io_mapping_is_read_only(&m) == 0);
        CHECK(neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, NULL) != NULL);
        neuro_io_close(&m);
    }
}

/* ------------------------------------------------------------------- A7 */

static void test_trim(void) {
    const char *path = P("trim.neuro");
    CHECK(build_container(path, 512, 0) == 0);
    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_VERIFY_CRC);
    CHECK(rc == NEURO_OK);
    if (rc == NEURO_OK) {
        CHECK(m.block_count == 1);
        CHECK(neuro_io_block(&m, NEURO_BLOCK_WEIGHT) != NULL);
        CHECK(neuro_io_block(&m, NEURO_BLOCK_METADATA) == NULL);
        CHECK(neuro_io_block_data(&m, NEURO_BLOCK_METADATA, NULL) == NULL);
        neuro_io_close(&m);
    }
}

/* ------------------------------------------------------------------- A8 */

static void test_crc(void) {
    const char *base = P("crc_base.neuro");
    const char *bad = P("crc_bad.neuro");
    CHECK(build_container(base, 256, 0) == 0);
    long n = file_size(base);
    CHECK(n > 0);
    CHECK(copy_prefix(base, bad, (size_t)n) == 0);

    uint8_t x;
    CHECK(read_part(bad, n - 1, &x, 1) == 0);
    x ^= 0xFFu;
    CHECK(patch_bytes(bad, n - 1, &x, 1) == 0);

    NeuroMapped m;
    CHECK(neuro_io_open(bad, &m, 1, NEURO_IO_VERIFY_CRC) == NEURO_E_CRC);
    int rc = neuro_io_open(bad, &m, 1, 0);
    CHECK(rc == NEURO_OK);          /* CRC is opt-in, structure still valid */
    if (rc == NEURO_OK) {
        CHECK(neuro_io_verify_crc(&m, NEURO_BLOCK_WEIGHT) == NEURO_E_CRC);
        neuro_io_close(&m);
    }
}

/* --------------------------------------------------------- A2/A3/A4/A9 */

static void test_checkpoint_rollback(void) {
    const uint64_t n = 4096;
    const char *path = P("rb.neuro");
    const char *ckpt = P("rb.ckpt");
    const char *delta1 = P("rb1.ndlt");
    const char *delta2 = P("rb2.ndlt");
    const char *health = P("health.jsonl");
    CHECK(build_container(path, n, 1) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;

    const NeuroBlockEntry *w = neuro_io_block(&m, NEURO_BLOCK_WEIGHT);
    CHECK(w != NULL);
    if (!w) { neuro_io_close(&m); return; }

    uint32_t ck_crc = 0;
    CHECK(neuro_checkpoint_write(path, ckpt, &ck_crc) == NEURO_OK);
    CHECK(file_exists(ckpt));
    CHECK(files_equal(path, ckpt));
    CHECK(ck_crc == neuro_crc32(0, m.base, (size_t)m.size));

    uint64_t w_off = w->offset;
    uint64_t wbytes = w->raw_size;
    uint8_t *snap = (uint8_t *)malloc((size_t)wbytes);
    CHECK(snap != NULL);
    if (!snap) { neuro_io_close(&m); return; }
    CHECK(read_part(ckpt, (long)w->offset, snap, (size_t)wbytes) == 0);

    /* phase 1: three weight edits, rollback must restore bits exactly */
    CHECK(neuro_delta_create(delta1, 100) == NEURO_OK);
    uint32_t idx[3] = { 10u, 500u, 4000u };
    for (int k = 0; k < 3; k++) {
        uint64_t off = (uint64_t)idx[k] * sizeof(SynapseHot) +
                       offsetof(SynapseHot, w);
        float old_w, new_w;
        memcpy(&old_w, m.base + w->offset + off, 4);
        new_w = old_w + 0.25f;
        memcpy(m.base + w->offset + off, &new_w, 4);
        CHECK(neuro_delta_append_value(delta1, 101u + (uint32_t)k,
                                       NEURO_BLOCK_WEIGHT, off,
                                       &old_w, &new_w, 4) == NEURO_OK);
    }

    NeuroDeltaFile df;
    CHECK(neuro_delta_load(delta1, &df) == NEURO_OK);
    CHECK(df.count == 3);
    CHECK(df.header.base_tick == 100);
    if (df.count == 3) {
        CHECK(df.records[0].tick == 101 && df.records[1].tick == 102 &&
              df.records[2].tick == 103);
        CHECK(df.records[0].offset == (uint64_t)idx[0] * sizeof(SynapseHot) +
                                      offsetof(SynapseHot, w));
        CHECK(df.records[0].value_size == 4);
    }
    neuro_delta_free(&df);

    uint32_t applied = 0;
    int action = -1;
    CHECK(neuro_io_rollback(&m, delta1, health, "ckpt-100",
                            1, 8u, 2u, 0.5f, &applied, &action) == NEURO_OK);
    CHECK(applied == 3);
    CHECK(action == NEURO_TRACE_ACTION_DECAYED);
    CHECK(memcmp(m.base + w->offset, snap, (size_t)wbytes) == 0);

    /* phase 2: trace record must NOT be rolled back, then gets settled */
    CHECK(neuro_delta_create(delta2, 200) == NEURO_OK);
    uint64_t woff = (uint64_t)7 * sizeof(SynapseHot) + offsetof(SynapseHot, w);
    uint64_t eoff = (uint64_t)7 * sizeof(SynapseHot) + offsetof(SynapseHot, e);
    float old_w, new_w;
    memcpy(&old_w, m.base + w->offset + woff, 4);
    float w_before = old_w;
    new_w = old_w - 0.5f;
    memcpy(m.base + w->offset + woff, &new_w, 4);
    CHECK(neuro_delta_append_value(delta2, 201, NEURO_BLOCK_WEIGHT, woff,
                                   &old_w, &new_w, 4) == NEURO_OK);

    float e_old = 1.0f, e_new = 2.0f;
    memcpy(m.base + w->offset + eoff, &e_new, 4);
    CHECK(neuro_delta_append_value(delta2, 202, NEURO_BLOCK_ELIGIBILITY_TRACE,
                                   eoff, &e_old, &e_new, 4) == NEURO_OK);

    applied = 0;
    action = -1;
    CHECK(neuro_io_rollback(&m, delta2, health, "ckpt-200",
                            1, 8u, 2u, 0.5f, &applied, &action) == NEURO_OK);
    CHECK(applied == 1);                    /* trace record skipped */
    CHECK(action == NEURO_TRACE_ACTION_DECAYED);
    memcpy(&old_w, m.base + w->offset + woff, 4);
    CHECK(fabsf(old_w - w_before) < 1e-6f);  /* weight rolled back */
    float e_after;
    memcpy(&e_after, m.base + w->offset + eoff, 4);
    CHECK(fabsf(e_after - 2.0f * 0.00390625f) < 1e-6f);  /* 2 * 0.5^8 */

    /* A9: health line */
    {
        FILE *hf = fopen(health, "rb");
        CHECK(hf != NULL);
        if (hf) {
            char line[512] = {0};
            size_t got = fread(line, 1, sizeof(line) - 1, hf);
            line[got] = '\0';
            fclose(hf);
            CHECK(strstr(line, "\"checkpoint_id\":\"ckpt-100\"") != NULL);
            CHECK(strstr(line, "\"delta_count\":3") != NULL);
            CHECK(strstr(line, "\"trace_action\":\"decayed\"") != NULL);
        }
    }

    neuro_io_close(&m);

    /* restore checkpoint atomically over a corrupted working copy */
    uint8_t x = 0;
    CHECK(read_part(path, (long)(w_off + 100), &x, 1) == 0);
    x ^= 0xFFu;
    CHECK(patch_bytes(path, (long)(w_off + 100), &x, 1) == 0);
    CHECK(!files_equal(path, ckpt));
    CHECK(neuro_checkpoint_restore(ckpt, path) == NEURO_OK);
    CHECK(files_equal(path, ckpt));

    free(snap);
}

/* ------------------------------------------------------------------- A4 */

static void test_trace_settle(void) {
    float e[3];
    int a;

    e[0] = e[1] = e[2] = 1.0f;
    a = neuro_trace_settle(e, 0.5f, 1, 10, 100);
    CHECK(a == NEURO_TRACE_ACTION_DECAYED);
    CHECK(fabsf(e[0] - 0.0009765625f) < 1e-9f);

    e[0] = e[1] = e[2] = 1.0f;
    a = neuro_trace_settle(e, 0.5f, 1, 501, 100);
    CHECK(a == NEURO_TRACE_ACTION_CLEARED);
    CHECK(e[0] == 0.0f && e[1] == 0.0f && e[2] == 0.0f);

    e[0] = e[1] = e[2] = 1.0f;
    a = neuro_trace_settle(e, 0.5f, 0, 10, 100);
    CHECK(a == NEURO_TRACE_ACTION_CLEARED);
    CHECK(e[0] == 0.0f);

    e[0] = e[1] = e[2] = 1.0f;
    a = neuro_trace_settle(e, 0.5f, 1, 5, 1);   /* 5 * tau_e, not > */
    CHECK(a == NEURO_TRACE_ACTION_DECAYED);
    CHECK(fabsf(e[0] - 0.03125f) < 1e-7f);

    e[0] = e[1] = e[2] = 1.0f;
    a = neuro_trace_settle(e, 0.5f, 1, 6, 1);
    CHECK(a == NEURO_TRACE_ACTION_CLEARED);
    CHECK(e[0] == 0.0f);

    CHECK(neuro_trace_settle(NULL, 0.5f, 1, 1, 1) == NEURO_E_BAD_ARG);
}

/* --------------------------------------------- delta mismatch / format */

static void test_delta_errors(void) {
    const char *path = P("de.neuro");
    const char *d = P("de.ndlt");
    const char *bad = P("bad.ndlt");
    CHECK(build_container(path, 128, 0) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;
    const NeuroBlockEntry *w = neuro_io_block(&m, NEURO_BLOCK_WEIGHT);
    CHECK(w != NULL);
    if (!w) { neuro_io_close(&m); return; }

    CHECK(neuro_delta_create(d, 0) == NEURO_OK);
    uint64_t off = (uint64_t)5 * sizeof(SynapseHot) + offsetof(SynapseHot, w);
    float bogus_old = 0.0f, bogus_new = 123.0f;
    CHECK(neuro_delta_append_value(d, 1, NEURO_BLOCK_WEIGHT, off,
                                   &bogus_old, &bogus_new, 4) == NEURO_OK);

    uint32_t applied = 0;
    CHECK(neuro_io_rollback(&m, d, NULL, NULL, 1, 1, 100, 0.5f,
                            &applied, NULL) == NEURO_E_DELTA_MISMATCH);

    CHECK(neuro_delta_append_value(d, 2, NEURO_BLOCK_WEIGHT, off,
                                   &bogus_old, &bogus_new, 3) == NEURO_E_BAD_ARG);

    FILE *f = fopen(bad, "wb");
    CHECK(f != NULL);
    if (f) {
        const char junk[32] = { 'N', 'O', 'P', 'E' };
        fwrite(junk, 1, sizeof(junk), f);
        fclose(f);
    }
    NeuroDeltaFile df;
    CHECK(neuro_delta_load(bad, &df) == NEURO_E_DELTA_FORMAT);

    neuro_io_close(&m);
}

/* ---------------------------------------------------------------- setup */

static int make_temp_dir(void) {
    const char *tmp = getenv("TEMP");
    if (!tmp) tmp = getenv("TMP");
    if (!tmp) tmp = ".";
#ifdef _WIN32
    snprintf(g_dir, sizeof(g_dir), "%s\\neuro_m5_%lu", tmp,
             (unsigned long)GetCurrentProcessId());
    (void)_mkdir(g_dir);   /* ok when the directory already exists */
    DWORD attr = GetFileAttributesA(g_dir);
    return (attr != INVALID_FILE_ATTRIBUTES &&
            (attr & FILE_ATTRIBUTE_DIRECTORY)) ? 0 : -1;
#else
    snprintf(g_dir, sizeof(g_dir), "%s/neuro_m5_%ld", tmp, (long)getpid());
    return mkdir(g_dir, 0700) == 0 ? 0 : -1;
#endif
}

static void cleanup_temp_dir(void) {
#ifdef _WIN32
    char pat[700];
    snprintf(pat, sizeof(pat), "%s\\*", g_dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            char p[900];
            snprintf(p, sizeof(p), "%s\\%s", g_dir, fd.cFileName);
            DeleteFileA(p);
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryA(g_dir);
#else
    DIR *d = opendir(g_dir);
    if (d) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0)
                continue;
            char p[900];
            snprintf(p, sizeof(p), "%s/%s", g_dir, e->d_name);
            remove(p);
        }
        closedir(d);
    }
    rmdir(g_dir);
#endif
}

int main(void) {
    if (make_temp_dir() != 0) {
        printf("cannot create temp dir %s\n", g_dir);
        return 2;
    }
    printf("temp dir: %s\n", g_dir);

    printf("== A1/A10 load 1M synapses ==\n");
    test_load_1m();
    printf("== A5 reject invalid containers ==\n");
    test_reject_bad();
    printf("== A6 read-only mapping ==\n");
    test_read_only();
    printf("== A7 trimming ==\n");
    test_trim();
    printf("== A8 CRC ==\n");
    test_crc();
    printf("== A2/A3/A9 checkpoint + delta + rollback ==\n");
    test_checkpoint_rollback();
    printf("== A4 trace settlement ==\n");
    test_trace_settle();
    printf("== delta errors ==\n");
    test_delta_errors();

    cleanup_temp_dir();

    printf("\nM5 checks=%d failed=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
