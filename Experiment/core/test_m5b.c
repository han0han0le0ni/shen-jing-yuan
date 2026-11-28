/* M5b 验收：config_digest 定稿（B1/B2/B3）+ 生成三层测试容器。
 * 用法：test_m5b <workdir>
 * 退出码 0 通过；非 0 失败。测试数据留在 workdir，由构建脚本清理。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#ifdef _WIN32
#  include <process.h>
#else
#  include <sys/wait.h>
#  include <unistd.h>
#endif

#include "neuro_types.h"
#include "seed_bundle.h"
#include "container_neuro.h"
#include "neuro_io.h"
#include "config_digest.h"

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { \
        printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

/* ------------------------------------------------------------ 配置构建 */

typedef struct {
    double lr;
    int    macro_er;
    const char *cc;
} CfgInput;

static void cfg_build(NeuroConfigDigest *c, const CfgInput *in, int reverse) {
    neuro_cfg_init(c);
    if (!reverse) {
        (void)neuro_cfg_add_uint(c, "fmt.version", NEURO_FORMAT_VERSION);
        (void)neuro_cfg_add_uint(c, "layout.header", sizeof(NeuroHeader));
        (void)neuro_cfg_add_uint(c, "layout.synapse", sizeof(SynapseHot));
        (void)neuro_cfg_add_real(c, "lr", in->lr);
        (void)neuro_cfg_add_int(c, "tau_e", 100);
        (void)neuro_cfg_add_int(c, "build.er_eligible", in->macro_er);
        (void)neuro_cfg_add_str(c, "cc.name", in->cc);
        (void)neuro_cfg_add_str(c, "cc.opt", "-O2");
    } else {
        (void)neuro_cfg_add_str(c, "cc.opt", "-O2");
        (void)neuro_cfg_add_str(c, "cc.name", in->cc);
        (void)neuro_cfg_add_int(c, "build.er_eligible", in->macro_er);
        (void)neuro_cfg_add_int(c, "tau_e", 100);
        (void)neuro_cfg_add_real(c, "lr", in->lr);
        (void)neuro_cfg_add_uint(c, "layout.synapse", sizeof(SynapseHot));
        (void)neuro_cfg_add_uint(c, "layout.header", sizeof(NeuroHeader));
        (void)neuro_cfg_add_uint(c, "fmt.version", NEURO_FORMAT_VERSION);
    }
}

static void test_digest_determinism(uint8_t out_ref[8]) {
    CfgInput base = { 0.35, 1, "gcc 15.2.0" };
    NeuroConfigDigest c;
    uint8_t d1[8], d2[8], d3[8];

    cfg_build(&c, &base, 0);
    CHECK(neuro_cfg_final(&c, d1) == 0);
    cfg_build(&c, &base, 1);          /* 逆序加入 */
    CHECK(neuro_cfg_final(&c, d2) == 0);
    CHECK(memcmp(d1, d2, 8) == 0);

    char text[4096];
    int n = neuro_cfg_serialize(&c, text, sizeof(text));
    CHECK(n > 0);
    if (n > 0) {
        CHECK(strncmp(text, "build.er_eligible=i:1\n", 22) == 0);
        CHECK(strstr(text, "lr=r:0.34999999999999998\n") != NULL);
        CHECK(strstr(text, "cc.name=s:gcc 15.2.0\n") != NULL);
    }

    /* 重复键拒绝 */
    neuro_cfg_init(&c);
    CHECK(neuro_cfg_add_int(&c, "x", 1) == 0);
    CHECK(neuro_cfg_add_int(&c, "x", 2) != 0);
    CHECK(neuro_cfg_final(&c, d3) != 0);

    /* 非法键 / 非法字符串 */
    neuro_cfg_init(&c);
    CHECK(neuro_cfg_add_int(&c, "Bad-Key", 1) != 0);
    neuro_cfg_init(&c);
    CHECK(neuro_cfg_add_str(&c, "s", "line\nbreak") != 0);

    memcpy(out_ref, d1, 8);
}

static void test_digest_sensitivity(const uint8_t ref[8]) {
    CfgInput base = { 0.35, 1, "gcc 15.2.0" };
    CfgInput v1 = base, v2 = base, v3 = base;
    v1.lr = 0.36;
    v2.macro_er = 0;
    v3.cc = "clang 19.1.0";

    uint8_t d[8];
    NeuroConfigDigest c;

    cfg_build(&c, &v1, 0); CHECK(neuro_cfg_final(&c, d) == 0); CHECK(memcmp(d, ref, 8) != 0);
    uint8_t d_lr[8]; memcpy(d_lr, d, 8);
    cfg_build(&c, &v2, 0); CHECK(neuro_cfg_final(&c, d) == 0); CHECK(memcmp(d, ref, 8) != 0);
    uint8_t d_macro[8]; memcpy(d_macro, d, 8);
    cfg_build(&c, &v3, 0); CHECK(neuro_cfg_final(&c, d) == 0); CHECK(memcmp(d, ref, 8) != 0);
    uint8_t d_cc[8]; memcpy(d_cc, d, 8);

    CHECK(memcmp(d_lr, d_macro, 8) != 0);
    CHECK(memcmp(d_lr, d_cc, 8) != 0);
    CHECK(memcmp(d_macro, d_cc, 8) != 0);
}

/* -------------------------------------------------------------- 容器构造 */

static int build_container(const char *path, uint64_t syn_count) {
    uint64_t index_off = sizeof(NeuroHeader);
    uint64_t data_off = index_off + (uint64_t)sizeof(NeuroBlockEntry);
    uint64_t wbytes = syn_count * (uint64_t)sizeof(SynapseHot);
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
        syn[i].pre = (uint32_t)(i % 256u);
        syn[i].post = (uint32_t)(i % 4u);
        syn[i].w = 0.5f + (float)(i % 7u) * 0.25f;
        syn[i].e[0] = syn[i].e[1] = syn[i].e[2] = 0.0f;
        syn[i].p_half = 0;
        syn[i].flags = (i % 5u == 0u) ? (uint16_t)NEURO_SYN_INHIBITORY : 0;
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

static void test_digest_roundtrip(const char *path, const uint8_t digest[8]) {
    NeuroMapped m;
    int rc = neuro_io_open(path, &m, 1, NEURO_IO_WRITABLE);
    CHECK(rc == NEURO_OK);
    if (rc != NEURO_OK) return;

    CHECK(neuro_io_set_config_digest(&m, digest) == NEURO_OK);
    uint8_t got[8];
    CHECK(neuro_io_get_config_digest(&m, got) == NEURO_OK);
    CHECK(memcmp(got, digest, 8) == 0);
    neuro_io_close(&m);

    rc = neuro_io_open(path, &m, 1, 0);
    CHECK(rc == NEURO_OK);
    if (rc == NEURO_OK) {
        CHECK(neuro_io_get_config_digest(&m, got) == NEURO_OK);
        CHECK(memcmp(got, digest, 8) == 0);
        CHECK(neuro_io_set_config_digest(&m, digest) == NEURO_E_READ_ONLY);
        neuro_io_close(&m);
    }
}

static int write_hex_file(const char *path, const uint8_t d[8]) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fprintf(f, "%02x%02x%02x%02x%02x%02x%02x%02x\n",
                     d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]) > 0;
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}

/* 子进程模式：用逆序加入构建同一配置，输出 digest 到文件。 */
static int emit_child_digest(const char *path) {
    CfgInput base = { 0.35, 1, "gcc 15.2.0" };
    NeuroConfigDigest c;
    uint8_t d[8];
    cfg_build(&c, &base, 1);
    if (neuro_cfg_final(&c, d) != 0) return 1;
    return write_hex_file(path, d) == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--emit-digest") == 0)
        return emit_child_digest(argv[2]);
    if (argc < 2) {
        fprintf(stderr, "usage: test_m5b <workdir>\n");
        return 2;
    }
    const char *dir = argv[1];

    char layers[700], forge[700], badver[700], badcrc[700], digestfile[800];
    snprintf(layers, sizeof(layers), "%s/layers.neuro", dir);
    snprintf(forge, sizeof(forge), "%s/forge.neuro", dir);
    snprintf(badver, sizeof(badver), "%s/bad_version.neuro", dir);
    snprintf(badcrc, sizeof(badcrc), "%s/bad_crc.neuro", dir);
    snprintf(digestfile, sizeof(digestfile), "%s.digest", layers);

    uint8_t ref[8];
    printf("== B1 config_digest 确定性 / 顺序无关 ==\n");
    test_digest_determinism(ref);
    printf("  CFGDIGEST=%02x%02x%02x%02x%02x%02x%02x%02x\n",
           ref[0], ref[1], ref[2], ref[3], ref[4], ref[5], ref[6], ref[7]);

    printf("== B2 config_digest 敏感性 ==\n");
    test_digest_sensitivity(ref);

    /* B1 跨进程：spawn 自身（逆序加入配置）并比对 digest。 */
    {
        char childOut[800];
        snprintf(childOut, sizeof(childOut), "%s/digest_child.txt", dir);
#ifdef _WIN32
        int sysrc = _spawnl(_P_WAIT, argv[0], argv[0], "--emit-digest",
                            childOut, (char *)NULL);
#else
        int sysrc = -1;
        pid_t pid = fork();
        if (pid == 0) {
            execl(argv[0], argv[0], "--emit-digest", childOut, (char *)NULL);
            _exit(127);
        } else if (pid > 0) {
            int st = 0;
            if (waitpid(pid, &st, 0) == pid && WIFEXITED(st))
                sysrc = WEXITSTATUS(st);
        }
#endif
        CHECK(sysrc == 0);
        FILE *cf = fopen(childOut, "rb");
        CHECK(cf != NULL);
        if (cf) {
            char hex[64] = {0};
            size_t got = fread(hex, 1, sizeof(hex) - 1, cf);
            hex[got] = '\0';
            fclose(cf);
            char want[32];
            snprintf(want, sizeof(want), "%02x%02x%02x%02x%02x%02x%02x%02x",
                     ref[0], ref[1], ref[2], ref[3], ref[4], ref[5], ref[6], ref[7]);
            CHECK(strncmp(hex, want, 16) == 0);
        }
    }

    printf("== B3 写入 / 读回 ==\n");
    CHECK(build_container(layers, 2048) == 0);
    test_digest_roundtrip(layers, ref);
    CHECK(copy_file(layers, forge) == 0);

    /* 输出 play 用的期望 digest 文本 */
    FILE *df = fopen(digestfile, "wb");
    CHECK(df != NULL);
    if (df) {
        fprintf(df, "%02x%02x%02x%02x%02x%02x%02x%02x\n",
                ref[0], ref[1], ref[2], ref[3], ref[4], ref[5], ref[6], ref[7]);
        fclose(df);
    }

    printf("== B6 生成 migrate 测试容器 ==\n");
    CHECK(copy_file(layers, badver) == 0);
    uint16_t v99 = 99;
    CHECK(patch_bytes(badver, 10, &v99, 2) == 0);

    CHECK(copy_file(layers, badcrc) == 0);
    long fsize = 0;
    {
        FILE *f = fopen(badcrc, "rb");
        CHECK(f != NULL);
        if (f) { fseek(f, 0, SEEK_END); fsize = ftell(f); fclose(f); }
    }
    CHECK(fsize > 0);
    if (fsize > 0) {
        uint8_t x = 0;
        FILE *f = fopen(badcrc, "rb");
        if (f) { fseek(f, fsize - 1, SEEK_SET); CHECK(fread(&x, 1, 1, f) == 1); fclose(f); }
        x ^= 0xFFu;
        CHECK(patch_bytes(badcrc, fsize - 1, &x, 1) == 0);
    }

    printf("\nM5b checks=%d failed=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}