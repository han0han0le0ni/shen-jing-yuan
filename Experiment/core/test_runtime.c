/* 运行时接入验收：C1 确定性、C2 隔离/方向、C4 T10 回滚漂移、C6 性能。
 * 用法：test_runtime <workdir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

#include "neuro_types.h"
#include "seed_bundle.h"
#include "container_neuro.h"
#include "neuro_io.h"
#include "neuro_dyn.h"

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

#define N_NEURON 256u
#define N_SYN    4096ull
#define TICKS    100u

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

static double now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static int build_container(const char *path) {
    uint64_t index_off = sizeof(NeuroHeader);
    uint64_t data_off = index_off + (uint64_t)sizeof(NeuroBlockEntry);
    uint64_t wbytes = N_SYN * (uint64_t)sizeof(SynapseHot);
    uint64_t total = data_off + wbytes;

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
    h.block_count = 1;
    memcpy(raw, &h, sizeof(h));

    SynapseHot *syn = (SynapseHot *)(void *)(raw + data_off);
    for (uint64_t i = 0; i < N_SYN; i++) {
        syn[i].pre = (uint32_t)(i % 64u);
        syn[i].post = (uint32_t)(64u + (i % 64u) + 64u * ((i / 64u) % 3u));
        syn[i].w = 2.0f;
        syn[i].e[0] = syn[i].e[1] = syn[i].e[2] = 0.0f;
        syn[i].p_half = 0;
        uint16_t f = 0;
        if (i % 11u == 0u) f = (uint16_t)(NEURO_SYN_ER_ELIGIBLE | NEURO_SYN_FROZEN);
        else if (i % 7u == 0u) f = NEURO_SYN_FROZEN;
        else if (i % 5u == 0u) f = NEURO_SYN_ER_ELIGIBLE;
        syn[i].flags = f;
        syn[i].last_tick = 0;
    }

    NeuroBlockEntry w;
    memset(&w, 0, sizeof(w));
    w.type = NEURO_BLOCK_WEIGHT;
    w.flags = NEURO_BLOCK_FLAG_HOT;
    w.offset = data_off;
    w.comp_size = wbytes;
    w.raw_size = wbytes;
    w.count = N_SYN;
    w.elem_size = (uint32_t)sizeof(SynapseHot);
    w.crc32 = neuro_crc32(0, raw + data_off, (size_t)wbytes);
    memcpy(raw + index_off, &w, sizeof(w));

    FILE *f = fopen(path, "wb");
    if (!f) { free(raw); return -1; }
    int ok = fwrite(raw, 1, (size_t)total, f) == (size_t)total;
    if (fclose(f) != 0) ok = 0;
    free(raw);
    return ok ? 0 : -1;
}

static int copy_file(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    if (!in) return -1;
    FILE *out = fopen(dst, "wb");
    if (!out) { fclose(in); return -1; }
    unsigned char buf[4096];
    int ok = 1;
    for (;;) {
        size_t n = fread(buf, 1, sizeof(buf), in);
        if (n && fwrite(buf, 1, n, out) != n) { ok = 0; break; }
        if (n < sizeof(buf)) { if (ferror(in)) ok = 0; break; }
    }
    fclose(in);
    if (fclose(out) != 0) ok = 0;
    return ok ? 0 : -1;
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

static void fill_input(float *ext, uint32_t n, uint32_t t) {
    for (uint32_t i = 0; i < n; i++)
        ext[i] = ((t + i * 7u) % 5u < 2u) ? 30.0f : 0.0f;
}

typedef struct {
    uint32_t crc;
    uint64_t spikes;
} RunResult;

static RunResult run_train(const char *path, uint32_t ticks, double reward) {
    RunResult r = { 0, 0 };
    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    if (rc != NEURO_OK) { printf("  open failed: %s\n", neuro_io_strerror(rc)); return r; }

    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);
    const NeuroBlockEntry *wb = neuro_io_block(&m, NEURO_BLOCK_WEIGHT);
    if (!syn || !wb) { neuro_io_close(&m); return r; }

    NeuroDyn d;
    rc = ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL);
    if (rc != NEURO_OK) { neuro_io_close(&m); return r; }

    uint32_t reward_tick = ticks / 2u;
    float *ext = (float *)malloc((size_t)d.neuron_count * sizeof(float));
    if (ext) {
        for (uint32_t t = 1; t <= ticks; t++) {
            fill_input(ext, d.neuron_count, t);
            (void)ndyn_step(&d, ext, (t == reward_tick) ? reward : 0.0);
        }
        free(ext);
    }
    r.crc = neuro_crc32(0, m.base + wb->offset, (size_t)raw);
    r.spikes = ndyn_spike_count(&d);

    ndyn_free(&d);
    neuro_io_close(&m);
    return r;
}

/* ------------------------------------------------------------------- C1 */
static void test_determinism(const char *dir) {
    char a[700], b[700];
    snprintf(a, sizeof(a), "%s/det_a.neuro", dir);
    snprintf(b, sizeof(b), "%s/det_b.neuro", dir);
    CHECK(build_container(a) == 0);
    CHECK(copy_file(a, b) == 0);

    RunResult ra = run_train(a, TICKS, 1.0);
    RunResult rb = run_train(b, TICKS, 1.0);
    CHECK(ra.crc == rb.crc);
    CHECK(ra.spikes == rb.spikes);
    CHECK(ra.spikes > 0);
    printf("  runA crc=%08x spikes=%llu | runB crc=%08x spikes=%llu\n",
           ra.crc, (unsigned long long)ra.spikes,
           rb.crc, (unsigned long long)rb.spikes);
}

/* ------------------------------------------------------------------- C2 */
static void test_isolation(const char *dir) {
    char path[700];
    snprintf(path, sizeof(path), "%s/iso.neuro", dir);
    CHECK(build_container(path) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;

    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);
    CHECK(syn != NULL);
    if (!syn) { neuro_io_close(&m); return; }

    NeuroDyn d;
    CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);

    const uint64_t idx_er = 5;       /* er_eligible, not frozen */
    const uint64_t idx_frozen = 0;   /* er_eligible + frozen */
    const uint64_t idx_none = 1;     /* neither */
    for (int k = 0; k < 3; k++) {
        syn[idx_er].e[k] = 1.0f;
        syn[idx_frozen].e[k] = 1.0f;
        syn[idx_none].e[k] = 1.0f;
        syn[idx_er].last_tick = 0;
        syn[idx_frozen].last_tick = 0;
        syn[idx_none].last_tick = 0;
    }
    float w_er0 = syn[idx_er].w, w_f0 = syn[idx_frozen].w, w_n0 = syn[idx_none].w;

    CHECK(ndyn_apply_reward_error(&d, 0.5) > 0);
    float w_er1 = syn[idx_er].w;
    CHECK(w_er1 > w_er0);
    CHECK(memcmp(&syn[idx_frozen].w, &w_f0, sizeof(float)) == 0);
    CHECK(memcmp(&syn[idx_none].w, &w_n0, sizeof(float)) == 0);

    CHECK(ndyn_apply_reward_error(&d, -0.5) > 0);
    CHECK(syn[idx_er].w < w_er1);
    CHECK(memcmp(&syn[idx_frozen].w, &w_f0, sizeof(float)) == 0);
    CHECK(memcmp(&syn[idx_none].w, &w_n0, sizeof(float)) == 0);

    /* clamp 上/下界 */
    syn[idx_er].w = 4.99f;
    CHECK(ndyn_apply_reward_error(&d, 10.0) > 0);
    CHECK(syn[idx_er].w == 5.0f);
    syn[idx_er].w = 0.002f;
    CHECK(ndyn_apply_reward_error(&d, -10.0) > 0);
    CHECK(syn[idx_er].w == 0.001f);

    printf("  er %.4f -> %.4f | frozen %.4f unchanged | none %.4f unchanged\n",
           (double)w_er0, (double)w_er1, (double)w_f0, (double)w_n0);

    ndyn_free(&d);
    neuro_io_close(&m);
}

/* ------------------------------------------------------------------- C4 */
static void test_t10(const char *dir) {
    char path[700], ckpt[700], delta[700], health[700];
    snprintf(path, sizeof(path), "%s/t10.neuro", dir);
    snprintf(ckpt, sizeof(ckpt), "%s/t10.ckpt", dir);
    snprintf(delta, sizeof(delta), "%s/t10.ndlt", dir);
    snprintf(health, sizeof(health), "%s/t10_health.jsonl", dir);
    CHECK(build_container(path) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;

    const NeuroBlockEntry *wb = neuro_io_block(&m, NEURO_BLOCK_WEIGHT);
    CHECK(wb != NULL);
    if (!wb) { neuro_io_close(&m); return; }
    uint64_t wbytes = wb->raw_size;
    uint64_t woff = wb->offset;

    uint32_t ck_crc = 0;
    CHECK(neuro_checkpoint_write(path, ckpt, &ck_crc) == NEURO_OK);
    CHECK(neuro_delta_create(delta, 0) == NEURO_OK);

    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);
    CHECK(syn != NULL);
    if (!syn) { neuro_io_close(&m); return; }

    NeuroDyn d;
    CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);
    CHECK(ndyn_set_delta_log(&d, delta) == NEURO_OK);

    uint32_t rw_tick = TICKS / 2u;
    float *ext = (float *)malloc((size_t)d.neuron_count * sizeof(float));
    CHECK(ext != NULL);
    if (!ext) { ndyn_free(&d); neuro_io_close(&m); return; }
    for (uint32_t t = 1; t <= TICKS; t++) {
        fill_input(ext, d.neuron_count, t);
        (void)ndyn_step(&d, ext, (t == rw_tick) ? 1.0 : 0.0);
    }
    free(ext);

    uint8_t *snap_a = (uint8_t *)malloc((size_t)wbytes);
    CHECK(snap_a != NULL);
    if (!snap_a) { ndyn_free(&d); neuro_io_close(&m); return; }
    memcpy(snap_a, m.base + woff, (size_t)wbytes);
    int64_t writes = d.delta_writes;

    uint32_t applied = 0;
    int action = -1;
    rc = neuro_io_rollback(&m, delta, health, "t10", 0, 0u, 0u, 0.5f,
                           &applied, &action);
    CHECK(rc == NEURO_OK);
    CHECK(action == NEURO_TRACE_ACTION_CLEARED);
    CHECK(applied > 0);
    CHECK(writes > 0);
    CHECK((int64_t)applied == writes);

    /* 回滚后权重必须与检查点逐位一致（迹/时间戳不计入）。 */
    uint8_t *ck_base = (uint8_t *)malloc((size_t)wbytes);
    CHECK(ck_base != NULL);
    if (ck_base) {
        CHECK(read_part(ckpt, (long)woff, ck_base, (size_t)wbytes) == 0);
        int w_same = 1;
        for (uint64_t i = 0; i < raw / sizeof(SynapseHot); i++) {
            if (memcmp(&syn[i].w, &((const SynapseHot *)ck_base)[i].w,
                       sizeof(float)) != 0) {
                w_same = 0;
                break;
            }
        }
        CHECK(w_same);
        free(ck_base);
    }

    ndyn_clear_traces(&d);
    ndyn_free(&d);

    CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);
    ext = (float *)malloc((size_t)d.neuron_count * sizeof(float));
    CHECK(ext != NULL);
    if (ext) {
        for (uint32_t t = 1; t <= TICKS; t++) {
            fill_input(ext, d.neuron_count, t);
            (void)ndyn_step(&d, ext, (t == rw_tick) ? 1.0 : 0.0);
        }
        free(ext);
    }

    int equal = memcmp(m.base + woff, snap_a, (size_t)wbytes) == 0;
    CHECK(equal);
    {
        double maxd = 0.0;
        const float *pa = (const float *)snap_a;
        const float *pb = (const float *)(m.base + woff);
        for (uint64_t i = 0; i < wbytes / sizeof(float); i++) {
            double dd = fabs((double)pa[i] - (double)pb[i]);
            if (dd > maxd) maxd = dd;
        }
        printf("  delta_writes=%lld applied=%u action=%s replay_equal=%d max|dw|=%.9g\n",
               (long long)writes, applied,
               action == NEURO_TRACE_ACTION_CLEARED ? "cleared" : "decayed",
               equal, maxd);
        CHECK(maxd == 0.0);
    }

    free(snap_a);
    ndyn_free(&d);
    neuro_io_close(&m);
}

/* ------------------------------------------------------------------- C6 */
static void test_perf(const char *dir) {
    char path[700];
    snprintf(path, sizeof(path), "%s/perf.neuro", dir);
    CHECK(build_container(path) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;
    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);
    NeuroDyn d;
    CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);
    float *ext = (float *)malloc((size_t)d.neuron_count * sizeof(float));
    CHECK(ext != NULL);

    if (ext) {
        fill_input(ext, d.neuron_count, 0);
        (void)ndyn_step(&d, ext, 0.0);   /* warm-up */
        double t0 = now_sec();
        const uint32_t n = 1000;
        for (uint32_t t = 0; t < n; t++) {
            fill_input(ext, d.neuron_count, t + 1);
            (void)ndyn_step(&d, ext, 0.0);
        }
        double dt = now_sec() - t0;
        printf("  %u ticks in %.4f s = %.0f ticks/s, %.2f M synapse-updates/s\n",
               n, dt, (double)n / dt,
               (double)n * (double)d.syn_count / dt / 1e6);
        CHECK(dt > 0.0);
        free(ext);
    }
    ndyn_free(&d);
    neuro_io_close(&m);
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--build") == 0) {
        if (build_container(argv[2]) != 0) {
            fprintf(stderr, "build container failed\n");
            return 1;
        }
        return 0;
    }
    if (argc < 2) {
        fprintf(stderr, "usage: test_runtime <workdir> | --build <path>\n");
        return 2;
    }
    const char *dir = argv[1];

    printf("== C1 determinism ==\n");
    test_determinism(dir);
    printf("== C2 eligibility isolation / direction ==\n");
    test_isolation(dir);
    printf("== C4 T10 rollback drift (100 ticks) ==\n");
    test_t10(dir);
    printf("== C6 performance ==\n");
    test_perf(dir);

    printf("\nruntime checks=%d failed=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}