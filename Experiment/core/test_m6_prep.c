/* M6 前置件验收：状态侧车往返、全状态回滚、对照、选择性信用。
 * 用法：test_m6_prep <workdir>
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
#include "neuro_forge.h"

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

static long file_size(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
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

static int patch_last_byte(const char *path) {
    FILE *f = fopen(path, "r+b");
    if (!f) return -1;
    if (fseek(f, -1, SEEK_END) != 0) { fclose(f); return -1; }
    int c = fgetc(f);
    if (c == EOF) { fclose(f); return -1; }
    if (fseek(f, -1, SEEK_END) != 0 || fputc(c ^ 0xFF, f) == EOF) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

#define META_BYTES 64u

static int build_container(const char *path) {
    uint64_t index_off = sizeof(NeuroHeader);
    uint64_t meta_off = index_off + 2ull * (uint64_t)sizeof(NeuroBlockEntry);
    uint64_t data_off = meta_off + META_BYTES;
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
    h.block_count = 2;
    memcpy(raw, &h, sizeof(h));

    /* metadata 冷块：前 48 B 由 forge_checkpoint_state 写摘要，这里先留空。 */
    NeuroBlockEntry md;
    memset(&md, 0, sizeof(md));
    md.type = NEURO_BLOCK_METADATA;
    md.flags = 0;
    md.offset = meta_off;
    md.comp_size = META_BYTES;
    md.raw_size = META_BYTES;
    md.crc32 = neuro_crc32(0, raw + meta_off, META_BYTES);
    memcpy(raw + index_off, &md, sizeof(md));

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
    memcpy(raw + index_off + sizeof(NeuroBlockEntry), &w, sizeof(w));

    FILE *f = fopen(path, "wb");
    if (!f) { free(raw); return -1; }
    int ok = fwrite(raw, 1, (size_t)total, f) == (size_t)total;
    if (fclose(f) != 0) ok = 0;
    free(raw);
    return ok ? 0 : -1;
}

static void fill_input(float *ext, uint32_t n, uint32_t t) {
    for (uint32_t i = 0; i < n; i++)
        ext[i] = ((t + i * 7u) % 5u < 2u) ? 30.0f : 0.0f;
}

static int run_ticks(NeuroDyn *d, uint32_t from, uint32_t to,
                     uint32_t reward_tick, double reward) {
    float *ext = (float *)malloc((size_t)d->neuron_count * sizeof(float));
    if (!ext) return NEURO_E_IO;
    for (uint32_t t = from; t <= to; t++) {
        fill_input(ext, d->neuron_count, t);
        int sp = ndyn_step(d, ext, (t == reward_tick) ? reward : 0.0);
        if (sp < 0) { free(ext); return sp; }
    }
    free(ext);
    return NEURO_OK;
}

/* ------------------------------------------------------------- snapshots */

typedef struct {
    uint8_t *weights;
    size_t   wbytes;
    double  *v;
    int32_t *last_spike;
    int32_t *refractory;
    uint8_t *fired;
    size_t   n;
    uint32_t tick;
    uint64_t spikes;
    double   baseline;
} Snap;

static void snap_capture(Snap *s, const NeuroDyn *d, const void *w, size_t wbytes) {
    memset(s, 0, sizeof(*s));
    s->wbytes = wbytes;
    s->n = d->neuron_count;
    s->weights = (uint8_t *)malloc(wbytes);
    s->v = (double *)malloc(s->n * sizeof(double));
    s->last_spike = (int32_t *)malloc(s->n * sizeof(int32_t));
    s->refractory = (int32_t *)malloc(s->n * sizeof(int32_t));
    s->fired = (uint8_t *)malloc(s->n);
    if (s->weights) memcpy(s->weights, w, wbytes);
    if (s->v) memcpy(s->v, d->v, s->n * sizeof(double));
    if (s->last_spike) memcpy(s->last_spike, d->last_spike, s->n * sizeof(int32_t));
    if (s->refractory) memcpy(s->refractory, d->refractory, s->n * sizeof(int32_t));
    if (s->fired) memcpy(s->fired, d->fired, s->n);
    s->tick = d->tick;
    s->spikes = d->total_spikes;
    s->baseline = d->reward_baseline;
}

static void snap_free(Snap *s) {
    free(s->weights);
    free(s->v);
    free(s->last_spike);
    free(s->refractory);
    free(s->fired);
    memset(s, 0, sizeof(*s));
}

/* 返回不同的分量数；maxdw 输出权重最大差。 */
static int snap_diff(const Snap *a, const Snap *b, double *maxdw) {
    int diff = 0;
    if (maxdw) *maxdw = 0.0;
    if (!a->weights || !b->weights) return 99;
    if (memcmp(a->weights, b->weights, a->wbytes) != 0) {
        diff++;
        if (maxdw) {
            const float *pa = (const float *)a->weights;
            const float *pb = (const float *)b->weights;
            size_t cnt = a->wbytes / sizeof(float);
            for (size_t i = 0; i < cnt; i++) {
                double dd = fabs((double)pa[i] - (double)pb[i]);
                if (dd > *maxdw) *maxdw = dd;
            }
        }
    }
    if (a->n != b->n) return diff + 1;
    if (memcmp(a->v, b->v, a->n * sizeof(double)) != 0) diff++;
    if (memcmp(a->last_spike, b->last_spike, a->n * sizeof(int32_t)) != 0) diff++;
    if (memcmp(a->refractory, b->refractory, a->n * sizeof(int32_t)) != 0) diff++;
    if (memcmp(a->fired, b->fired, a->n) != 0) diff++;
    if (a->tick != b->tick) diff++;
    if (a->spikes != b->spikes) diff++;
    if (a->baseline != b->baseline) diff++;
    return diff;
}

/* ------------------------------------------------------------------- D1 */
static void test_state_roundtrip(const char *dir) {
    char path[700], state[700], bad[700];
    snprintf(path, sizeof(path), "%s/d1.neuro", dir);
    snprintf(state, sizeof(state), "%s/d1.state", dir);
    snprintf(bad, sizeof(bad), "%s/d1_bad.state", dir);
    CHECK(build_container(path) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;
    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);

    NeuroDyn a;
    CHECK(ndyn_init(&a, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);
    CHECK(run_ticks(&a, 1, 20, 10, 1.0) == NEURO_OK);

    double t0 = now_sec();
    CHECK(ndyn_save_state(&a, state) == NEURO_OK);
    double tsave = now_sec() - t0;

    NeuroDyn b;
    CHECK(ndyn_init(&b, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);
    t0 = now_sec();
    CHECK(ndyn_load_state(&b, state) == NEURO_OK);
    double tload = now_sec() - t0;

    CHECK(a.tick == b.tick);
    CHECK(a.total_spikes == b.total_spikes);
    CHECK(a.reward_baseline == b.reward_baseline);
    CHECK(memcmp(a.v, b.v, a.neuron_count * sizeof(double)) == 0);
    CHECK(memcmp(a.last_spike, b.last_spike,
                 a.neuron_count * sizeof(int32_t)) == 0);
    CHECK(memcmp(a.refractory, b.refractory,
                 a.neuron_count * sizeof(int32_t)) == 0);
    CHECK(memcmp(a.fired, b.fired, a.neuron_count) == 0);
    CHECK(memcmp(a.reward_hist, b.reward_hist,
                 (size_t)a.hp.baseline_window * sizeof(double)) == 0);

    CHECK(copy_file(state, bad) == 0);
    CHECK(patch_last_byte(bad) == 0);
    CHECK(ndyn_load_state(&b, bad) == NEURO_E_STATE_CORRUPT);

    /* neuron_count 不符 */
    NeuroDyn c;
    CHECK(ndyn_init(&c, syn, NULL, raw / sizeof(SynapseHot), 512, NULL) == NEURO_OK);
    CHECK(ndyn_load_state(&c, state) == NEURO_E_STATE_MISMATCH);

    printf("  state bytes=%ld save=%.4f ms load=%.4f ms tick=%u spikes=%llu\n",
           file_size(state), tsave * 1e3, tload * 1e3,
           a.tick, (unsigned long long)a.total_spikes);

    ndyn_free(&c);
    ndyn_free(&b);
    ndyn_free(&a);
    neuro_io_close(&m);
}

/* --------------------------------------------------------------- D2/D3 */
static void test_full_rollback(const char *dir) {
    char path[700], ckpt[700], state[700];
    snprintf(path, sizeof(path), "%s/d2.neuro", dir);
    snprintf(ckpt, sizeof(ckpt), "%s/d2.ckpt", dir);
    snprintf(state, sizeof(state), "%s/d2.state", dir);
    CHECK(build_container(path) == 0);

    NeuroForge f;
    int rc = forge_open(path, &f, NEURO_MIN_RUNNER_VERSION);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;
    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&f.map, NEURO_BLOCK_WEIGHT, &raw);
    CHECK(syn != NULL);
    if (!syn) { forge_close(&f); return; }

    NeuroDyn d;
    CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);

    CHECK(run_ticks(&d, 1, 50, 25, 1.0) == NEURO_OK);
    CHECK(forge_checkpoint_state(&f, &d, ckpt, state) == NEURO_OK);
    CHECK(run_ticks(&d, 51, 100, 75, 1.0) == NEURO_OK);

    Snap A;
    snap_capture(&A, &d, f.map.base + neuro_io_block(&f.map, NEURO_BLOCK_WEIGHT)->offset,
                 (size_t)raw);

    CHECK(forge_restore_state(&f, &d, ckpt, state) == NEURO_OK);
    CHECK(d.tick == 50);
    CHECK(run_ticks(&d, 51, 100, 75, 1.0) == NEURO_OK);

    Snap B;
    snap_capture(&B, &d, f.map.base + neuro_io_block(&f.map, NEURO_BLOCK_WEIGHT)->offset,
                 (size_t)raw);

    double maxdw = -1.0;
    int diff = snap_diff(&A, &B, &maxdw);
    CHECK(diff == 0);
    CHECK(maxdw == 0.0);
    printf("  full-state rollback: diff_parts=%d max|dw|=%.9g tick=%u spikes=%llu\n",
           diff, maxdw, B.tick, (unsigned long long)B.spikes);

    /* D3 对照：保留 tick/基线/迹，只清空神经元动力学状态 */
    CHECK(forge_restore_state(&f, &d, ckpt, state) == NEURO_OK);
    for (uint32_t i = 0; i < d.neuron_count; i++) {
        d.v[i] = d.hp.rest;
        d.last_spike[i] = -1;
        d.refractory[i] = 0;
        d.fired[i] = 0;
    }
    CHECK(d.tick == 50);
    CHECK(run_ticks(&d, 51, 100, 75, 1.0) == NEURO_OK);

    Snap C;
    snap_capture(&C, &d, f.map.base + neuro_io_block(&f.map, NEURO_BLOCK_WEIGHT)->offset,
                 (size_t)raw);
    double maxdw_c = -1.0;
    int diff_c = snap_diff(&A, &C, &maxdw_c);
    CHECK(diff_c != 0);
    printf("  control (dynamics reset): diff_parts=%d max|dw|=%.9g\n",
           diff_c, maxdw_c);

    snap_free(&C);
    snap_free(&B);
    snap_free(&A);
    ndyn_free(&d);
    forge_close(&f);
}

/* ------------------------------------------------------------------- D4 */
static void test_credit_scope(const char *dir) {
    char path[700];
    snprintf(path, sizeof(path), "%s/d4.neuro", dir);
    CHECK(build_container(path) == 0);

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;
    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);
    NeuroDyn d;
    CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);

    for (uint64_t i = 0; i < d.syn_count; i++) {
        syn[i].e[0] = syn[i].e[1] = syn[i].e[2] = 1.0f;
        syn[i].last_tick = 0;
    }

    float *before = (float *)malloc((size_t)d.syn_count * sizeof(float));
    CHECK(before != NULL);
    if (!before) { ndyn_free(&d); neuro_io_close(&m); return; }
    for (uint64_t i = 0; i < d.syn_count; i++) before[i] = syn[i].w;

    CHECK(ndyn_set_credit_scope(&d, 64u, 128u) == NEURO_OK);
    CHECK(ndyn_apply_reward_error(&d, 0.5) > 0);

    int in_changed = 0, out_changed = 0;
    for (uint64_t i = 0; i < d.syn_count; i++) {
        int in_range = syn[i].post >= 64u && syn[i].post < 128u;
        int eligible = (syn[i].flags & NEURO_SYN_ER_ELIGIBLE) != 0 &&
                       (syn[i].flags & NEURO_SYN_FROZEN) == 0;
        int changed = memcmp(&syn[i].w, &before[i], sizeof(float)) != 0;
        if (in_range && eligible) {
            if (changed) in_changed++;
        } else {
            if (changed) out_changed++;
        }
    }
    CHECK(in_changed > 0);
    CHECK(out_changed == 0);

    /* 清除 scope 后范围外 eligible 也应变化 */
    ndyn_clear_credit_scope(&d);
    for (uint64_t i = 0; i < d.syn_count; i++) before[i] = syn[i].w;
    CHECK(ndyn_apply_reward_error(&d, 0.5) > 0);
    int outside_changed = 0;
    for (uint64_t i = 0; i < d.syn_count; i++) {
        int in_range = syn[i].post >= 64u && syn[i].post < 128u;
        if (!in_range && memcmp(&syn[i].w, &before[i], sizeof(float)) != 0)
            outside_changed++;
    }
    CHECK(outside_changed > 0);
    printf("  scope: in_changed=%d out_changed=%d | global outside_changed=%d\n",
           in_changed, out_changed, outside_changed);

    free(before);
    ndyn_free(&d);
    neuro_io_close(&m);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_m6_prep <workdir>\n");
        return 2;
    }
    const char *dir = argv[1];

    printf("== D1 state sidecar round-trip ==\n");
    test_state_roundtrip(dir);
    printf("== D2/D3 full-state rollback + control ==\n");
    test_full_rollback(dir);
    printf("== D4 selective credit ==\n");
    test_credit_scope(dir);

    printf("\nM6-prep checks=%d failed=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}