/* 检查点事务化验收：E1 摘要一致、E2 错配拒绝、E3 检查点自洽、
 * E4 全状态回滚 20 tick 0 漂移、E5 无 metadata 拒绝。
 * 用法：test_m6_txn <workdir>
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
#define META_BYTES 64u

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

#pragma pack(push, 1)
typedef struct {
    uint8_t  magic[8];
    uint32_t meta_version;
    uint32_t state_version;
    uint32_t state_crc32;
    uint32_t state_bytes;
    uint32_t tick;
    uint32_t reserved0;
    uint64_t syn_count;
    uint32_t neuron_count;
    uint32_t reserved1;
} MetaSummary;
#pragma pack(pop)
_Static_assert(sizeof(MetaSummary) == 48, "MetaSummary size");

static long file_size(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

/* meta_bytes == 0 表示没有 metadata 块。 */
static int build_container(const char *path, uint32_t meta_bytes) {
    uint64_t index_off = sizeof(NeuroHeader);
    uint32_t nblocks = meta_bytes ? 2u : 1u;
    uint64_t meta_off = index_off + (uint64_t)nblocks * (uint64_t)sizeof(NeuroBlockEntry);
    uint64_t data_off = meta_off + meta_bytes;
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
    h.block_count = nblocks;
    memcpy(raw, &h, sizeof(h));

    if (meta_bytes) {
        NeuroBlockEntry md;
        memset(&md, 0, sizeof(md));
        md.type = NEURO_BLOCK_METADATA;
        md.flags = 0;
        md.offset = meta_off;
        md.comp_size = meta_bytes;
        md.raw_size = meta_bytes;
        md.crc32 = neuro_crc32(0, raw + meta_off, meta_bytes);
        memcpy(raw + index_off, &md, sizeof(md));
    }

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
    memcpy(raw + index_off + (uint64_t)(nblocks - 1u) * sizeof(NeuroBlockEntry),
           &w, sizeof(w));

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

static int read_meta(const NeuroMapped *m, MetaSummary *s) {
    const NeuroBlockEntry *e = neuro_io_block(m, NEURO_BLOCK_METADATA);
    if (!e || e->comp_size < sizeof(*s)) return -1;
    memcpy(s, m->base + e->offset, sizeof(*s));
    return 0;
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

/* -------------------------------------------------------- E1/E2/E3/E4 */
static void test_txn(const char *dir) {
    char path[700], ckpt1[700], state1[700], ckpt2[700], state2[700];
    snprintf(path, sizeof(path), "%s/tx.neuro", dir);
    snprintf(ckpt1, sizeof(ckpt1), "%s/tx1.ckpt", dir);
    snprintf(state1, sizeof(state1), "%s/tx1.state", dir);
    snprintf(ckpt2, sizeof(ckpt2), "%s/tx2.ckpt", dir);
    snprintf(state2, sizeof(state2), "%s/tx2.state", dir);
    CHECK(build_container(path, META_BYTES) == 0);

    NeuroForge f;
    int rc = forge_open(path, &f, NEURO_MIN_RUNNER_VERSION);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;

    const NeuroBlockEntry *wb = neuro_io_block(&f.map, NEURO_BLOCK_WEIGHT);
    CHECK(wb != NULL);
    if (!wb) { forge_close(&f); return; }
    uint64_t wbytes = wb->raw_size;

    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&f.map, NEURO_BLOCK_WEIGHT, &raw);
    CHECK(syn != NULL);
    if (!syn) { forge_close(&f); return; }

    NeuroDyn d;
    CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);
    CHECK(run_ticks(&d, 1, 20, 10, 1.0) == NEURO_OK);

    /* ---------- E1 摘要一致 + 生成 gen1 ---------- */
    CHECK(forge_checkpoint_state(&f, &d, ckpt1, state1) == NEURO_OK);

    MetaSummary s1;
    memset(&s1, 0, sizeof(s1));
    CHECK(read_meta(&f.map, &s1) == 0);
    NeuroStateInfo info1;
    CHECK(ndyn_state_info(state1, &info1) == NEURO_OK);
    CHECK(memcmp(s1.magic, "NDMETA01", 8) == 0);
    CHECK(s1.meta_version == 1);
    CHECK(s1.state_version == info1.version);
    CHECK(s1.state_crc32 == info1.state_crc);
    CHECK(s1.state_bytes == info1.state_bytes);
    CHECK(s1.tick == info1.tick);
    CHECK(s1.tick == 20u);
    CHECK(s1.syn_count == info1.syn_count);
    CHECK(s1.neuron_count == info1.neuron_count);
    printf("  E1 meta tick=%u crc=%08x bytes=%u syn=%llu neuron=%u\n",
           s1.tick, s1.state_crc32, s1.state_bytes,
           (unsigned long long)s1.syn_count, s1.neuron_count);

    /* ---------- E3 检查点与工作容器均可 VERIFY_CRC 打开 ---------- */
    NeuroMapped cm;
    CHECK(neuro_io_open(ckpt1, &cm, NEURO_MIN_RUNNER_VERSION,
                        NEURO_IO_VERIFY_CRC) == NEURO_OK);
    neuro_io_close(&cm);
    /* 工作容器的区块表 CRC 也在检查点前刷新过，可直接在当前映射上校验。 */
    for (uint32_t i = 0; i < f.map.block_count; i++)
        CHECK(neuro_io_verify_crc(&f.map, f.map.blocks[i].type) == NEURO_OK);

    /* ---------- 生成 gen2（tick 40） ---------- */
    CHECK(run_ticks(&d, 21, 40, 30, 1.0) == NEURO_OK);
    CHECK(forge_checkpoint_state(&f, &d, ckpt2, state2) == NEURO_OK);
    CHECK(d.tick == 40u);

    /* ---------- E2 错配拒绝，且不改运行体 ---------- */
    double *v_before = (double *)malloc((size_t)d.neuron_count * sizeof(double));
    CHECK(v_before != NULL);
    if (v_before) memcpy(v_before, d.v, (size_t)d.neuron_count * sizeof(double));

    CHECK(forge_restore_state(&f, &d, ckpt2, state1) == NEURO_E_STATE_MISMATCH);
    CHECK(d.tick == 40u);
    if (v_before)
        CHECK(memcmp(v_before, d.v, (size_t)d.neuron_count * sizeof(double)) == 0);

    CHECK(forge_restore_state(&f, &d, ckpt1, state2) == NEURO_E_STATE_MISMATCH);
    CHECK(d.tick == 40u);
    if (v_before)
        CHECK(memcmp(v_before, d.v, (size_t)d.neuron_count * sizeof(double)) == 0);
    free(v_before);

    CHECK(forge_restore_state(&f, &d, ckpt1, state1) == NEURO_OK);
    CHECK(d.tick == 20u);

    /* ---------- E4 全状态回滚 20 tick 0 漂移 ---------- */
    CHECK(run_ticks(&d, 21, 40, 30, 1.0) == NEURO_OK);
    Snap A;
    snap_capture(&A, &d, f.map.base + wb->offset, (size_t)wbytes);

    CHECK(forge_restore_state(&f, &d, ckpt1, state1) == NEURO_OK);
    CHECK(d.tick == 20u);
    CHECK(run_ticks(&d, 21, 40, 30, 1.0) == NEURO_OK);
    Snap B;
    snap_capture(&B, &d, f.map.base + wb->offset, (size_t)wbytes);

    double maxdw = -1.0;
    int diff = snap_diff(&A, &B, &maxdw);
    CHECK(diff == 0);
    CHECK(maxdw == 0.0);
    printf("  E4 rollback: diff_parts=%d max|dw|=%.9g tick=%u spikes=%llu\n",
           diff, maxdw, B.tick, (unsigned long long)B.spikes);

    snap_free(&B);
    snap_free(&A);
    ndyn_free(&d);
    forge_close(&f);
}

/* ---------------------------------------------------------------- E5 */
static void test_missing_meta(const char *dir) {
    const uint32_t sizes[2] = { 0u, 16u };  /* 无块 / 过短 */
    for (int k = 0; k < 2; k++) {
        char path[700], ckpt[700], state[700];
        snprintf(path, sizeof(path), "%s/nometa%d.neuro", dir, k);
        snprintf(ckpt, sizeof(ckpt), "%s/nometa%d.ckpt", dir, k);
        snprintf(state, sizeof(state), "%s/nometa%d.state", dir, k);
        CHECK(build_container(path, sizes[k]) == 0);

        NeuroForge f;
        int rc = forge_open(path, &f, NEURO_MIN_RUNNER_VERSION);
        CHECK(rc == NEURO_OK);
        if (rc != NEURO_OK) continue;

        uint64_t raw = 0;
        SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&f.map,
                                                           NEURO_BLOCK_WEIGHT, &raw);
        CHECK(syn != NULL);
        NeuroDyn d;
        CHECK(ndyn_init(&d, syn, NULL, raw / sizeof(SynapseHot), N_NEURON, NULL) == NEURO_OK);
        CHECK(run_ticks(&d, 1, 5, 3, 1.0) == NEURO_OK);

        CHECK(forge_checkpoint_state(&f, &d, ckpt, state) == NEURO_E_UNSUPPORTED);
        CHECK(file_size(ckpt) < 0);
        CHECK(file_size(state) < 0);

        ndyn_free(&d);
        forge_close(&f);
        printf("  E5 meta_bytes=%u -> UNSUPPORTED, no files written\n", sizes[k]);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_m6_txn <workdir>\n");
        return 2;
    }
    const char *dir = argv[1];

    printf("== E1/E2/E3/E4 transactional checkpoint ==\n");
    test_txn(dir);
    printf("== E5 no/short metadata rejected ==\n");
    test_missing_meta(dir);

    printf("\nM6-txn checks=%d failed=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
