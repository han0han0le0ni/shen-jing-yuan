/* M9.3 验收：压缩块一律拒绝、热块零拷贝、只读无副作用。 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "container_neuro.h"
#include "neuro_io.h"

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
    if (cond) printf("M9.3 %-26s PASS\n", tag);
    else { g_fail++; printf("M9.3 %-26s FAIL  %s\n", tag, detail ? detail : ""); }
}

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

#define SYN_N 1000u
#define META_N 64u

static int build(const char *path) {
    uint64_t index_off = sizeof(NeuroHeader);
    uint64_t data_off = index_off + 2u * sizeof(NeuroBlockEntry);
    uint64_t wbytes = (uint64_t)SYN_N * sizeof(SynapseHot);
    uint64_t mbytes = META_N;
    uint64_t total = data_off + wbytes + mbytes;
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

    SynapseHot *syn = (SynapseHot *)(void *)(raw + data_off);
    for (uint32_t i = 0; i < SYN_N; i++) {
        syn[i].pre = i % 64u;
        syn[i].post = i % 7u;
        syn[i].w = 1.0f + (float)(i % 17u) * 0.01f;
        syn[i].flags = (uint16_t)NEURO_SYN_ER_ELIGIBLE;
    }
    for (uint32_t i = 0; i < META_N; i++) raw[data_off + wbytes + i] = (uint8_t)i;

    NeuroBlockEntry e[2];
    memset(e, 0, sizeof(e));
    e[0].type = NEURO_BLOCK_WEIGHT;
    e[0].flags = NEURO_BLOCK_FLAG_HOT;
    e[0].offset = data_off;
    e[0].comp_size = wbytes;
    e[0].raw_size = wbytes;
    e[0].count = SYN_N;
    e[0].elem_size = sizeof(SynapseHot);
    e[0].crc32 = neuro_crc32(0, raw + data_off, (size_t)wbytes);

    e[1].type = NEURO_BLOCK_METADATA;
    e[1].flags = 0;
    e[1].offset = data_off + wbytes;
    e[1].comp_size = mbytes;
    e[1].raw_size = mbytes;
    e[1].count = META_N;
    e[1].elem_size = 1;
    e[1].crc32 = neuro_crc32(0, raw + data_off + wbytes, (size_t)mbytes);

    memcpy(raw + index_off, e, sizeof(e));
    FILE *f = fopen(path, "wb");
    if (!f) { free(raw); return -1; }
    int ok = fwrite(raw, 1, (size_t)total, f) == (size_t)total;
    if (fclose(f) != 0) ok = 0;
    free(raw);
    return ok ? 0 : -1;
}

/* 在 index 的第 idx 项上置压缩标志。 */
static int patch_flags(const char *src, const char *dst, int idx,
                       uint32_t add_flags, int bad_sizes) {
    FILE *in = fopen(src, "rb");
    if (!in) return 0;
    fseek(in, 0, SEEK_END);
    long n = ftell(in);
    fseek(in, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf) { fclose(in); return 0; }
    size_t got = fread(buf, 1, (size_t)n, in);
    fclose(in);
    if (got != (size_t)n) { free(buf); return 0; }

    NeuroHeader h;
    memcpy(&h, buf, sizeof(h));
    uint64_t off = h.index_offset + (uint64_t)idx * sizeof(NeuroBlockEntry);
    NeuroBlockEntry e;
    memcpy(&e, buf + off, sizeof(e));
    e.flags |= add_flags;
    if (bad_sizes) e.comp_size = e.raw_size / 2;
    memcpy(buf + off, &e, sizeof(e));

    FILE *out = fopen(dst, "wb");
    if (!out) { free(buf); return 0; }
    int ok = fwrite(buf, 1, (size_t)n, out) == (size_t)n;
    if (fclose(out) != 0) ok = 0;
    free(buf);
    return ok;
}

static int file_equal(const char *a, const char *b) {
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
    fclose(fa); fclose(fb);
    return eq;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: m9_3 <workdir>\n"); return 2; }
    const char *dir = argv[1];
#ifdef _WIN32
    _mkdir(dir);
#else
    mkdir(dir, 0777);
#endif

    char base[1024], cold[1024], hot[1024], bad[1024], ref[1024];
#ifdef _WIN32
    snprintf(base, sizeof(base), "%s\\base.neuro", dir);
    snprintf(cold, sizeof(cold), "%s\\cold_cmp.neuro", dir);
    snprintf(hot,  sizeof(hot),  "%s\\hot_cmp.neuro", dir);
    snprintf(bad,  sizeof(bad),  "%s\\bad_size.neuro", dir);
    snprintf(ref,  sizeof(ref),  "%s\\base_ref.neuro", dir);
#else
    snprintf(base, sizeof(base), "%s/base.neuro", dir);
    snprintf(cold, sizeof(cold), "%s/cold_cmp.neuro", dir);
    snprintf(hot,  sizeof(hot),  "%s/hot_cmp.neuro", dir);
    snprintf(bad,  sizeof(bad),  "%s/bad_size.neuro", dir);
    snprintf(ref,  sizeof(ref),  "%s/base_ref.neuro", dir);
#endif

    check(build(base) == 0, "F1-build", "2 blocks");
    FILE *in = fopen(base, "rb"), *out = fopen(ref, "wb");
    char b[65536]; size_t n;
    while (in && out && (n = fread(b, 1, sizeof(b), in)) > 0) fwrite(b, 1, n, out);
    if (in) fclose(in);
    if (out) fclose(out);

    /* F1 基线：零拷贝。 */
    NeuroMapped m;
    int rc = neuro_io_open(base, &m, NEURO_MIN_RUNNER_VERSION, 0);
    check(rc == NEURO_OK, "F1-open", neuro_io_strerror(rc));
    if (rc == NEURO_OK) {
        uint64_t bytes = 0;
        const uint8_t *p = (const uint8_t *)neuro_io_block_data(&m, NEURO_BLOCK_WEIGHT, &bytes);
        int inside = p && p >= m.base && p < m.base + m.size;
        check(inside, "F1-zero-copy", "hot data inside mapping");
        check(neuro_io_verify_crc(&m, NEURO_BLOCK_WEIGHT) == NEURO_OK, "F1-crc", "weight crc");
        neuro_io_close(&m);
    }

    check(patch_flags(base, cold, 1, NEURO_BLOCK_FLAG_COMPRESSED, 0), "F2-patch", "cold");
    rc = neuro_io_open(cold, &m, NEURO_MIN_RUNNER_VERSION, 0);
    check(rc == NEURO_E_UNSUPPORTED, "F2-reject", neuro_io_strerror(rc));
    if (rc == NEURO_OK) neuro_io_close(&m);

    check(patch_flags(base, hot, 0, NEURO_BLOCK_FLAG_COMPRESSED, 0), "F3-patch", "hot");
    rc = neuro_io_open(hot, &m, NEURO_MIN_RUNNER_VERSION, 0);
    check(rc == NEURO_E_UNSUPPORTED, "F3-reject", neuro_io_strerror(rc));
    if (rc == NEURO_OK) neuro_io_close(&m);

    check(patch_flags(base, bad, 1, NEURO_BLOCK_FLAG_COMPRESSED, 1), "F4-patch", "sizes");
    rc = neuro_io_open(bad, &m, NEURO_MIN_RUNNER_VERSION, 0);
    check(rc == NEURO_E_UNSUPPORTED, "F4-reject", neuro_io_strerror(rc));
    if (rc == NEURO_OK) neuro_io_close(&m);

    check(file_equal(base, ref), "F5-untouched", "base unchanged");
    check(strcmp(neuro_io_strerror(NEURO_E_UNSUPPORTED), "unsupported block") == 0,
          "F5-message", "explicit");

    printf("CHECKS %d FAIL %d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
