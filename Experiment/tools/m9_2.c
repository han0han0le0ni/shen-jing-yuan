/* M9.2 验收：delta 压缩等价、代目录轮转、崩溃与自动回退。
 *
 * 用法：
 *   m9_2 <workdir>
 *   m9_2 child commit <root> <tag> <container> <state> <keep>
 *   m9_2 child compact <delta>
 *
 * 预注册：audit/m9_2_prereg_2026-11-29.md（E2-E7）。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "container_neuro.h"
#include "neuro_io.h"
#include "neuro_b3.h"
#include "neuro_ckpt_gen.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <direct.h>
#  include <process.h>
#endif

static int g_checks = 0;
static int g_fail = 0;

static void check(int cond, const char *tag, const char *detail) {
    g_checks++;
    if (cond) printf("M9.2 %-30s PASS\n", tag);
    else { g_fail++; printf("M9.2 %-30s FAIL  %s\n", tag, detail ? detail : ""); }
}

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

static void P(char *out, size_t n, const char *dir, const char *name) {
#ifdef _WIN32
    snprintf(out, n, "%s\\%s", dir, name);
#else
    snprintf(out, n, "%s/%s", dir, name);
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
    fclose(fa); fclose(fb);
    return eq;
}

static int copy_file(const char *src, const char *dst) {
#ifdef _WIN32
    return CopyFileA(src, dst, FALSE) ? 1 : 0;
#else
    FILE *in = fopen(src, "rb"), *out = fopen(dst, "wb");
    if (!in || !out) { if (in) fclose(in); if (out) fclose(out); return 0; }
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), in)) > 0) fwrite(buf, 1, n, out);
    fclose(in); fclose(out);
    return 1;
#endif
}

/* 小容器：仅权重块，syn_count 条 SynapseHot。 */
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
        syn[i].post = 0;
        syn[i].w = 1.0f + (float)(i % 97u) * 0.001f;
        syn[i].e[0] = syn[i].e[1] = syn[i].e[2] = 0.0f;
        syn[i].p_half = 0;
        syn[i].flags = (uint16_t)NEURO_SYN_ER_ELIGIBLE;
        syn[i].last_tick = 0;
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

/* 生成 delta：nkeys 个 4 B 键重复更新 nrec 次，另有 5 个 2 B 键与 3 条块 4。 */
static int make_delta(const char *delta, const char *container, int nrec, int nkeys) {
    NeuroMapped m;
    int rc = neuro_io_open(container, &m, NEURO_MIN_RUNNER_VERSION, 0);
    if (rc != NEURO_OK) return rc;
    uint64_t bsize = 0;
    const uint8_t *wb = (const uint8_t *)neuro_io_block_data(&m, NEURO_BLOCK_WEIGHT, &bsize);
    if (!wb || bsize < (uint64_t)nkeys * 4u) { neuro_io_close(&m); return NEURO_E_BAD_BLOCK; }

    uint32_t *cur = (uint32_t *)malloc((size_t)nkeys * sizeof(uint32_t));
    if (!cur) { neuro_io_close(&m); return NEURO_E_IO; }
    memcpy(cur, wb, (size_t)nkeys * 4u);
    neuro_io_close(&m);

    rc = neuro_delta_create(delta, 0);
    if (rc != NEURO_OK) { free(cur); return rc; }

    for (int i = 0; i < nrec; i++) {
        int k = i % nkeys;
        uint32_t oldv = cur[k];
        uint32_t newv = (i % 997 == 0) ? oldv : oldv + 1u;
        rc = neuro_delta_append_value(delta, (uint32_t)i, NEURO_BLOCK_WEIGHT,
                                      (uint64_t)k * 4u, &oldv, &newv, 4);
        if (rc != NEURO_OK) { free(cur); return rc; }
        cur[k] = newv;
    }

    for (int j = 0; j < 5; j++) {
        uint16_t a = (uint16_t)(100 + j), b = (uint16_t)(200 + j);
        rc = neuro_delta_append_value(delta, (uint32_t)(nrec + j), NEURO_BLOCK_WEIGHT,
                                      (uint64_t)(1024 + 2 * j), &a, &b, 2);
        if (rc != NEURO_OK) { free(cur); return rc; }
    }
    for (int j = 0; j < 3; j++) {
        uint8_t a = (uint8_t)j, b = (uint8_t)(j + 1);
        rc = neuro_delta_append_value(delta, (uint32_t)(nrec + 10 + j),
                                      NEURO_BLOCK_ELIGIBILITY_TRACE,
                                      (uint64_t)j, &a, &b, 1);
        if (rc != NEURO_OK) { free(cur); return rc; }
    }

    /* 把容器推到 delta 的最终状态，便于逆放回到初始状态。 */
    NeuroMapped wm;
    rc = neuro_io_open(container, &wm, NEURO_MIN_RUNNER_VERSION, NEURO_IO_WRITABLE);
    if (rc != NEURO_OK) { free(cur); return rc; }
    uint64_t wsz = 0;
    uint8_t *dst = (uint8_t *)neuro_io_block_mut(&wm, NEURO_BLOCK_WEIGHT, &wsz);
    if (!dst || wsz < (uint64_t)nkeys * 4u) {
        neuro_io_close(&wm); free(cur); return NEURO_E_BAD_BLOCK;
    }
    memcpy(dst, cur, (size_t)nkeys * 4u);
    for (int j = 0; j < 5; j++) {
        uint16_t b = (uint16_t)(200 + j);
        memcpy(dst + 1024 + 2 * j, &b, 2);
    }
    rc = neuro_io_flush(&wm);
    neuro_io_close(&wm);
    free(cur);
    return rc;
}

static uint8_t *m92_resolve(void *ctx, uint32_t type, uint64_t *size_out) {
    return (uint8_t *)neuro_io_block_mut((NeuroMapped *)ctx, type, size_out);
}

static int m92_pair_check(const char *c, const char *s, void *ctx) {
    (void)ctx;
    return neuro_b3_state_bind_check(c, s);
}

static int reverse_delta(const char *container, const char *delta, uint32_t *applied) {
    NeuroMapped m;
    int rc = neuro_io_open(container, &m, NEURO_MIN_RUNNER_VERSION, NEURO_IO_WRITABLE);
    if (rc != NEURO_OK) return rc;
    NeuroDeltaFile df;
    rc = neuro_delta_load(delta, &df);
    if (rc == NEURO_OK) {
        rc = neuro_delta_reverse_apply(m92_resolve, &m, df.records, df.count, applied);
        if (rc == NEURO_OK) rc = neuro_io_flush(&m);
        neuro_delta_free(&df);
    }
    neuro_io_close(&m);
    return rc;
}

static void scan_dirs(const char *root, int *count, long long *bytes) {
    *count = 0;
    *bytes = 0;
#ifdef _WIN32
    char pat[1024];
    P(pat, sizeof(pat), root, "g*");
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        const char *nm = fd.cFileName;
        if (strlen(nm) != 9 || nm[0] != 'g') continue;
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        int digits = 1;
        for (int i = 1; i < 9; i++)
            if (nm[i] < '0' || nm[i] > '9') { digits = 0; break; }
        if (!digits) continue;
        (*count)++;
        char dir[1024], c[1024], s[1024];
        P(dir, sizeof(dir), root, nm);
        P(c, sizeof(c), dir, "container.neuro");
        P(s, sizeof(s), dir, "state.b3s");
        long a = file_size(c), b = file_size(s);
        if (a > 0) *bytes += a;
        if (b > 0) *bytes += b;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#endif
}

static int spawn_self(const char *self, const char *mode, const char *a1,
                      const char *a2, const char *a3, const char *a4,
                      const char *a5, const char *fault) {
    if (fault) SetEnvironmentVariableA("NEURO_FAULT", fault);
    else SetEnvironmentVariableA("NEURO_FAULT", NULL);
    intptr_t rc = _spawnl(_P_WAIT, self, self, "child", mode, a1, a2, a3, a4, a5,
                          (char *)NULL);
    SetEnvironmentVariableA("NEURO_FAULT", NULL);
    return (int)rc;
}

static int child_main(int argc, char **argv) {
    if (argc >= 8 && strcmp(argv[2], "commit") == 0) {
        char out[1024];
        int rc = neuro_ckpt_commit(argv[3], (uint32_t)strtoul(argv[4], NULL, 10),
                                   argv[5], argv[6], atoi(argv[7]), out, sizeof(out));
        return rc == NEURO_OK ? 0 : 1;
    }
    if (argc >= 4 && strcmp(argv[2], "compact") == 0) {
        return neuro_delta_compact(argv[3], NULL, NULL) == NEURO_OK ? 0 : 1;
    }
    return 2;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "child") == 0) return child_main(argc, argv);
    if (argc < 2) { fprintf(stderr, "usage: m9_2 <workdir>\n"); return 2; }

    const char *dir = argv[1];
#ifdef _WIN32
    _mkdir(dir);
#else
    mkdir(dir, 0777);
#endif

    char self[MAX_PATH];
    GetModuleFileNameA(NULL, self, MAX_PATH);

    char small[1024], small2[1024], small3[1024], delta[1024], delta_ref[1024];
    P(small, sizeof(small), dir, "small.neuro");
    P(small2, sizeof(small2), dir, "small_a.neuro");
    P(small3, sizeof(small3), dir, "small_b.neuro");
    P(delta, sizeof(delta), dir, "e2.delta");
    P(delta_ref, sizeof(delta_ref), dir, "e2_ref.delta");

    check(build_small(small, 64) == 0, "E2-build-small", "small container");

    /* ---------------- E2 压缩正确性 ---------------- */
    {
        int rc = make_delta(delta, small, 20000, 200);
        check(rc == NEURO_OK, "E2-make-delta", "20000 records");
        copy_file(delta, delta_ref);
        copy_file(small, small2);
        copy_file(small, small3);

        uint32_t before = 0, after = 0;
        rc = neuro_delta_compact(delta, &before, &after);
        check(rc == NEURO_OK, "E2-compact", neuro_io_strerror(rc));
        check(before == 20008u && after <= 208u, "E2-counts", "20000+8 -> <=208");

        uint32_t ap1 = 0, ap2 = 0;
        int r1 = reverse_delta(small2, delta_ref, &ap1);
        int r2 = reverse_delta(small3, delta, &ap2);
        check(r1 == NEURO_OK && r2 == NEURO_OK, "E2-apply", "both deltas apply");
        check(ap1 == 20005u && ap2 == 205u, "E2-applied-all",
              "20005 records vs 205 compacted keys, all applied");
        check(files_equal(small2, small3), "E2-bytes-equal", "rollback byte-identical");
        printf("  E2 before=%u after=%u applied=%u/%u\n", before, after, ap1, ap2);
    }

    /* ---------------- E3 压缩原子性 ---------------- */
    {
        char d3[1024], d3ref[1024], d3tmp[1028];
        P(d3, sizeof(d3), dir, "e3.delta");
        P(d3ref, sizeof(d3ref), dir, "e3_ref.delta");
        snprintf(d3tmp, sizeof(d3tmp), "%s.tmp", d3);
        make_delta(d3, small, 2000, 50);
        copy_file(d3, d3ref);

        int rc = spawn_self(self, "compact", d3, "", "", "", "", "delta_after_temp");
        check(rc == 137, "E3-exit-temp", "expect 137");
        check(files_equal(d3, d3ref), "E3-original-intact", "original unchanged");
        check(file_size(d3tmp) > 0, "E3-tmp", "tmp present");

        rc = spawn_self(self, "compact", d3, "", "", "", "", NULL);
        check(rc == 0, "E3-retry", "compact succeeds");

        copy_file(d3ref, d3);
        rc = spawn_self(self, "compact", d3, "", "", "", "", "delta_after_rename");
        check(rc == 137, "E3-exit-rename", "expect 137");
        NeuroDeltaFile df;
        rc = neuro_delta_load(d3, &df);
        check(rc == NEURO_OK && df.count < 2008u, "E3-new-valid", "compacted file valid");
        if (rc == NEURO_OK) neuro_delta_free(&df);
    }

    /* ---------------- E4 轮转上界 ---------------- */
    {
        char root[1024], dummy[1024];
        P(root, sizeof(root), dir, "rot4");
        P(dummy, sizeof(dummy), dir, "dummy.b3s");
        FILE *f = fopen(dummy, "wb");
        char z[264] = {0};
        fwrite(z, 1, sizeof(z), f);
        fclose(f);

        int ok = 1;
        for (uint32_t t = 1; t <= 6; t++) {
            char tag[16];
            snprintf(tag, sizeof(tag), "%u", t);
            ok &= spawn_self(self, "commit", root, tag, small, dummy, "2", NULL) == 0;
        }
        check(ok, "E4-commit-6", "six generations");
        int n = 0; long long bytes = 0;
        scan_dirs(root, &n, &bytes);
        long long bound = 2LL * (file_size(small) + 264) + 4096;
        check(n == 2, "E4-count", "exactly 2 generations");
        check(bytes <= bound, "E4-bytes", "bounded");

        char c[1024], s[1024];
        uint32_t tag = 0;
        int rc = neuro_ckpt_latest(root, NULL, NULL, c, sizeof(c), s, sizeof(s), &tag);
        check(rc == NEURO_OK && tag == 6u, "E4-latest", "latest tag 6");
        printf("  E4 dirs=%d bytes=%lld bound=%lld\n", n, bytes, bound);
    }

    /* ---------------- E5 轮转崩溃 ---------------- */
    {
        char root[1024], dummy[1024];
        P(root, sizeof(root), dir, "rot5");
        P(dummy, sizeof(dummy), dir, "dummy5.b3s");
        FILE *f = fopen(dummy, "wb");
        char z[264] = {0};
        fwrite(z, 1, sizeof(z), f);
        fclose(f);

        for (uint32_t t = 1; t <= 3; t++) {
            char tag[16];
            snprintf(tag, sizeof(tag), "%u", t);
            spawn_self(self, "commit", root, tag, small, dummy, "2", NULL);
        }
        int n = 0; long long bytes = 0;
        scan_dirs(root, &n, &bytes);
        check(n == 2, "E5-pre", "2 generations before fault");

        int rc = spawn_self(self, "commit", root, "4", small, dummy, "2",
                            "rot_after_dir_rename");
        check(rc == 137, "E5-exit", "expect 137");
        scan_dirs(root, &n, &bytes);
        check(n == 3, "E5-keep-plus-one", "keep+1 after crash");

        spawn_self(self, "commit", root, "5", small, dummy, "2", NULL);
        scan_dirs(root, &n, &bytes);
        char c[1024], s[1024];
        uint32_t tag = 0;
        neuro_ckpt_latest(root, NULL, NULL, c, sizeof(c), s, sizeof(s), &tag);
        check(n == 2 && tag == 5u, "E5-recover", "pruned to 2, latest=5");
    }

    /* ---------------- E6 自动回退（真实 B3 对） ---------------- */
    {
        char b1[1024], b2[1024], c1[1024], s1[1024], c2[1024], s2[1024];
        P(b1, sizeof(b1), dir, "b3_2001.neuro");
        P(b2, sizeof(b2), dir, "b3_2002.neuro");
        P(c1, sizeof(c1), dir, "b3_2001.ck.neuro");
        P(s1, sizeof(s1), dir, "b3_2001.b3s");
        P(c2, sizeof(c2), dir, "b3_2002.ck.neuro");
        P(s2, sizeof(s2), dir, "b3_2002.b3s");

        NeuroB3Metrics m;
        int rc = neuro_b3_build_container(b1, 2001);
        if (rc == NEURO_OK) rc = neuro_b3_run_ckpt(b1, c1, s1, NULL, 1u, &m);
        check(rc == NEURO_OK, "E6-pair1", "seed 2001 online pair");
        rc = neuro_b3_build_container(b2, 2002);
        if (rc == NEURO_OK) rc = neuro_b3_run_ckpt(b2, c2, s2, NULL, 1u, &m);
        check(rc == NEURO_OK, "E6-pair2", "seed 2002 online pair");

        char root[1024];
        P(root, sizeof(root), dir, "rot6");
        spawn_self(self, "commit", root, "1", c1, s1, "2", NULL);
        spawn_self(self, "commit", root, "2", c2, s2, "2", NULL);

        char bad[1024], g2s[1024], g2c[1024];
        P(g2s, sizeof(g2s), root, "g00000002\\state.b3s");
        P(g2c, sizeof(g2c), root, "g00000002\\container.neuro");
        P(bad, sizeof(bad), root, "g00000001\\state.b3s");
        copy_file(bad, g2s);
        check(neuro_b3_state_bind_check(g2c, g2s) == NEURO_E_STATE_MISMATCH,
              "E6-mismatch", "new gen rejects old sidecar");

        char lc[1024], ls[1024];
        uint32_t tag = 0;
        rc = neuro_ckpt_latest(root, m92_pair_check, NULL,
                               lc, sizeof(lc), ls, sizeof(ls), &tag);
        check(rc == NEURO_OK && tag == 1u, "E6-fallback", "falls back to gen 1");

        char wc[1024], ws[1024];
        P(wc, sizeof(wc), dir, "e6_work.neuro");
        P(ws, sizeof(ws), dir, "e6_work.b3s");
        copy_file(lc, wc);
        copy_file(ls, ws);
        rc = neuro_b3_resume_state(wc, ws, NULL, &m);
        check(rc == NEURO_OK, "E6-resume", "previous generation resumes");
    }

    /* ---------------- E7 长跑增长 ---------------- */
    {
        char root[1024], dummy[1024], d7[1024];
        P(root, sizeof(root), dir, "rot7");
        P(dummy, sizeof(dummy), dir, "dummy7.b3s");
        P(d7, sizeof(d7), dir, "e7.delta");
        FILE *f = fopen(dummy, "wb");
        char z[264] = {0};
        fwrite(z, 1, sizeof(z), f);
        fclose(f);
        make_delta(d7, small, 20000, 200);

        long long b10 = 0, b20 = 0;
        int ok = 1;
        for (uint32_t t = 1; t <= 20; t++) {
            char tag[16];
            snprintf(tag, sizeof(tag), "%u", t);
            ok &= spawn_self(self, "commit", root, tag, small, dummy, "2", NULL) == 0;
            if (t % 5 == 0) neuro_delta_compact(d7, NULL, NULL);
            int n = 0; long long bytes = 0;
            scan_dirs(root, &n, &bytes);
            if (t == 10) b10 = bytes;
            if (t == 20) b20 = bytes;
        }
        NeuroDeltaFile df;
        int rc = neuro_delta_load(d7, &df);
        long long bound = 2LL * (file_size(small) + 264) + 4096;
        check(ok && b20 <= bound, "E7-bytes", "bounded after 20 commits");
        check(b20 == b10, "E7-no-growth", "no growth after 10");
        check(rc == NEURO_OK && df.count <= 208u, "E7-delta", "compacted");
        if (rc == NEURO_OK) neuro_delta_free(&df);
        printf("  E7 dirs=2 bytes10=%lld bytes20=%lld bound=%lld\n", b10, b20, bound);
    }

    printf("CHECKS %d FAIL %d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
