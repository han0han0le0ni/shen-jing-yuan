/* M9.5 验收：health v2 字段、统计正确性、v1 兼容、确定性与只读。 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "container_neuro.h"
#include "neuro_io.h"
#include "neuro_health.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#endif

static int g_checks = 0, g_fail = 0;
static void check(int cond, const char *tag, const char *detail) {
    g_checks++;
    if (cond) printf("M9.5 %-26s PASS\n", tag);
    else { g_fail++; printf("M9.5 %-26s FAIL  %s\n", tag, detail ? detail : ""); }
}

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

static int build_small(const char *path, uint64_t syn_count) {
    uint64_t index_off = sizeof(NeuroHeader);
    uint64_t data_off = index_off + sizeof(NeuroBlockEntry);
    uint64_t wbytes = syn_count * sizeof(SynapseHot);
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
    for (uint64_t i = 0; i < syn_count; i++) {
        syn[i].pre = (uint32_t)(i % 64u);
        syn[i].post = (uint32_t)(i % 7u);
        syn[i].w = 1.0f + (float)(i % 131u) * 0.0007f;
        syn[i].flags = (uint16_t)NEURO_SYN_ER_ELIGIBLE;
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

    FILE *f = fopen(path, "wb");
    if (!f) { free(raw); return -1; }
    int ok = fwrite(raw, 1, (size_t)total, f) == (size_t)total;
    if (fclose(f) != 0) ok = 0;
    free(raw);
    return ok ? 0 : -1;
}

static int get_double(const char *line, const char *key, double *out) {
    const char *p = strstr(line, key);
    if (!p) return 0;
    p = strchr(p, ':');
    if (!p) return 0;
    *out = strtod(p + 1, NULL);
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: m9_5 <workdir>\n"); return 2; }
    const char *dir = argv[1];
#ifdef _WIN32
    _mkdir(dir);
#else
    mkdir(dir, 0777);
#endif

    char ct[1024], copy[1024], hp[1024];
#ifdef _WIN32
    snprintf(ct, sizeof(ct), "%s\\small.neuro", dir);
    snprintf(copy, sizeof(copy), "%s\\small_copy.neuro", dir);
    snprintf(hp, sizeof(hp), "%s\\health.jsonl", dir);
#else
    snprintf(ct, sizeof(ct), "%s/small.neuro", dir);
    snprintf(copy, sizeof(copy), "%s/small_copy.neuro", dir);
    snprintf(hp, sizeof(hp), "%s/health.jsonl", dir);
#endif
    remove(hp);
    check(build_small(ct, 1000) == 0, "build-small", "1000 synapses");

    NeuroMapped map;
    int rc = neuro_io_open(ct, &map, NEURO_MIN_RUNNER_VERSION, NEURO_IO_VERIFY_CRC);
    check(rc == NEURO_OK, "open", neuro_io_strerror(rc));
    if (rc != NEURO_OK) { printf("CHECKS %d FAIL %d\n", g_checks, g_fail); return 1; }

    const NeuroBlockEntry *e = neuro_io_block(&map, NEURO_BLOCK_WEIGHT);
    uint64_t bytes = 0;
    const SynapseHot *syn = (const SynapseHot *)neuro_io_block_data(&map, NEURO_BLOCK_WEIGHT, &bytes);
    check(e && syn && e->count == 1000, "block3", "1000 elements");

    NeuroWeightStats ws;
    rc = neuro_weight_stats(syn, e->count, &ws);
    check(rc == NEURO_OK && ws.n == 1000, "stats", "computed");

    /* 独立重算：同样的 double 顺序。 */
    double sum = 0.0, sum2 = 0.0;
    float mn = syn[0].w, mx = syn[0].w;
    for (uint64_t i = 0; i < e->count; i++) {
        double w = (double)syn[i].w;
        sum += w; sum2 += w * w;
        if (syn[i].w < mn) mn = syn[i].w;
        if (syn[i].w > mx) mx = syn[i].w;
    }
    double mean = sum / (double)e->count;
    double var = sum2 / (double)e->count - mean * mean;
    if (var < 0) var = 0;
    check(ws.mean == mean && ws.sd == sqrt(var) &&
          ws.min == (double)mn && ws.max == (double)mx, "recompute", "bit-identical");

    int readonly = neuro_io_mapping_is_read_only(&map);
    uint64_t cbytes = map.size;
    uint32_t crc = e->crc32;
    uint64_t count = e->count;
    neuro_io_close(&map);   /* 只读关闭 */

    FILE *in = fopen(ct, "rb"), *out = fopen(copy, "wb");
    char buf[65536]; size_t n;
    while (in && out && (n = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, n, out);
    if (in) fclose(in);
    if (out) fclose(out);

    NeuroHealth h1;
    memset(&h1, 0, sizeof(h1));
    h1.cmd = "build";
    h1.ok = 1;
    h1.n_pairs = 1002;
    h1.play_acc = -1.0;
    uint32_t seq1 = 0;
    check(neuro_health_append(hp, &h1, &seq1) == NEURO_OK && seq1 == 1, "v1-append", "seq 1");

    NeuroHealthV2 h2;
    memset(&h2, 0, sizeof(h2));
    h2.op = "stats";
    h2.ok = 1;
    h2.path = ct;
    h2.stage = 255;
    h2.readonly = readonly;
    h2.container_bytes = cbytes;
    h2.crc_weight = crc;
    h2.synapses = count;
    h2.w_mean = ws.mean; h2.w_sd = ws.sd; h2.w_min = ws.min; h2.w_max = ws.max;
    h2.elapsed_ms = 1.0;
    h2.rss_peak_mb = 1.0;
    uint32_t seq2 = 0;
    check(neuro_health_append_v2(hp, &h2, &seq2) == NEURO_OK && seq2 == 2, "v2-append", "seq 2");

    FILE *f = fopen(hp, "rb");
    char l1[2048] = {0}, l2[2048] = {0};
    if (f) {
        if (!fgets(l1, sizeof(l1), f)) l1[0] = 0;
        if (!fgets(l2, sizeof(l2), f)) l2[0] = 0;
        fclose(f);
    }
    check(strstr(l1, "neuro.health.v1") && strstr(l2, "neuro.health.v2"), "mixed", "v1+v2");

    const char *keys[] = { "\"schema\"", "\"seq\"", "\"op\"", "\"ok\"", "\"path\"",
                           "\"stage\"", "\"readonly\"", "\"container_bytes\"",
                           "\"crc_weight\"", "\"synapses\"", "\"w_mean\"",
                           "\"w_sd\"", "\"w_min\"", "\"w_max\"", "\"elapsed_ms\"",
                           "\"rss_peak_mb\"" };
    int all = 1;
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++)
        if (!strstr(l2, keys[i])) all = 0;
    check(all, "G1-fields", "16 keys present");
    check(strstr(l2, "\"readonly\":true") != NULL, "G3-readonly", "read-only flag");
    check(strstr(l2, "\"synapses\":1000") != NULL, "G3-count", "1000");

    double vmean = 0, vsd = 0, vmin = 0, vmax = 0;
    check(get_double(l2, "\"w_mean\"", &vmean) && get_double(l2, "\"w_sd\"", &vsd) &&
          get_double(l2, "\"w_min\"", &vmin) && get_double(l2, "\"w_max\"", &vmax),
          "G3-parse", "w fields");
    check(fabs(vmean - ws.mean) <= 5e-7 && fabs(vsd - ws.sd) <= 5e-7 &&
          fabs(vmin - ws.min) <= 5e-7 && fabs(vmax - ws.max) <= 5e-7,
          "G3-values", "within 6-decimal rounding");

    /* 第二次 v2：除 seq/elapsed/rss 外全部相等。 */
    h2.elapsed_ms = 2.0;
    uint32_t seq3 = 0;
    neuro_health_append_v2(hp, &h2, &seq3);
    f = fopen(hp, "rb");
    char lines[3][2048];
    int nl = 0;
    if (f) {
        while (nl < 3 && fgets(lines[nl], sizeof(lines[nl]), f)) nl++;
        fclose(f);
    }
    double m1 = 0, s1 = 0, m2 = 0, s2 = 0;
    get_double(l2, "\"w_mean\"", &m1);
    get_double(l2, "\"w_sd\"", &s1);
    get_double(lines[2], "\"w_mean\"", &m2);
    get_double(lines[2], "\"w_sd\"", &s2);
    check(nl == 3 && m2 == m1 && s2 == s1, "G4-deterministic", "same stats");

    FILE *a = fopen(ct, "rb"), *b = fopen(copy, "rb");
    int eq = 1;
    if (!a || !b) eq = 0;
    unsigned char ba[65536], bb[65536];
    while (eq) {
        size_t ra = fread(ba, 1, sizeof(ba), a);
        size_t rb = fread(bb, 1, sizeof(bb), b);
        if (ra != rb || memcmp(ba, bb, ra) != 0) { eq = 0; break; }
        if (ra == 0) break;
    }
    if (a) fclose(a);
    if (b) fclose(b);
    check(eq, "G3-file-unchanged", "container bytes unchanged");

    printf("CHECKS %d FAIL %d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
