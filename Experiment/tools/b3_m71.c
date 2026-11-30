/* M7.1 验收驱动：build / train / resume / inspect / strip / corrupt-slots。
 *
 * 输出约定：结果行以 "METRIC " 开头，单行 JSON；错误 "ERROR <code> <text>"。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "container_neuro.h"
#include "neuro_io.h"
#include "neuro_b3.h"
#include "neuro_mem.h"
#include "neuro_decode.h"
#include "neuro_sleep.h"
#include "neuro_prim.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <psapi.h>
#endif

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

static double rss_peak_mb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
#endif
    return 0.0;
}

static const char *type_name(uint32_t t) {
    switch (t) {
    case NEURO_BLOCK_STRING_POOL: return "string_pool";
    case NEURO_BLOCK_METADATA: return "metadata";
    case NEURO_BLOCK_WEIGHT: return "weight";
    case NEURO_BLOCK_ELIGIBILITY_TRACE: return "eligibility_trace";
    case NEURO_BLOCK_METAPLASTICITY: return "metaplasticity";
    case NEURO_BLOCK_MEMORY_SLOTS: return "memory_slots";
    case NEURO_BLOCK_DECODER_STATE: return "decoder_state";
    case NEURO_BLOCK_SNC_RECORDS: return "snc_records";
    case NEURO_BLOCK_PRIMITIVE_LIBRARY: return "primitive_library";
    default: return "?";
    }
}

static void print_error(int rc) {
    fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
}

static uint64_t arg_seed(int argc, char **argv) {
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            return strtoull(argv[i + 1], NULL, 10);
    }
    return 0;
}

static const char *arg_value(int argc, char **argv, const char *key) {
    for (int i = 0; i < argc - 1; i++)
        if (strcmp(argv[i], key) == 0) return argv[i + 1];
    return NULL;
}

static int has_flag(int argc, char **argv, const char *key) {
    for (int i = 0; i < argc; i++)
        if (strcmp(argv[i], key) == 0) return 1;
    return 0;
}

#if NEURO_B3_PDC
/* 仅当以 -DNEURO_B3_PDC=1 构建时可用；默认关闭。 */
static int apply_decode_arg(int argc, char **argv) {
    const char *dec = arg_value(argc, argv, "--decode");
    if (!dec) return NEURO_OK;
    uint32_t mode = 2u;
    if (strcmp(dec, "pdc") == 0) mode = 1u;
    else if (strcmp(dec, "rate") == 0) mode = 0u;
    int rc = neuro_b3_set_decode_mode(mode);
    if (rc != NEURO_OK) print_error(rc);
    return rc;
}
#endif

static void print_metric(const char *mode, uint64_t seed, const NeuroB3Metrics *m,
                         double wall_s) {
    printf("METRIC {\"mode\":\"%s\",\"seed\":%llu,\"abi_version\":%u,"
           "\"stage\":%u,\"n_pairs\":%u,",
           mode, (unsigned long long)seed, m->abi_version, m->stage, m->n_pairs);
    printf("\"before\":%.6f,\"after\":%.6f,", m->before, m->after);
    printf("\"ece_before\":%.6f,\"ece_after\":%.6f,", m->ece_before, m->ece_after);
    printf("\"temp_before\":%.1f,\"temp_after\":%.1f,", m->temp_before, m->temp_after);
    printf("\"clean_before\":%.6f,\"clean_after\":%.6f,",
           m->clean_before, m->clean_after);
    printf("\"clean_inter\":%.6f,\"noisy_inter\":%.6f,",
           m->clean_inter, m->noisy_inter);
    printf("\"writes\":%u,\"writes_online\":%u,\"writes_sleep\":%u,",
           m->writes_total, m->writes_online, m->writes_sleep);
    printf("\"writes_refresh\":%u,\"writes_round\":[", m->writes_refresh);
    for (int i = 0; i < 16; i++)
        printf("%s%u", i ? "," : "", m->writes_round[i]);
    printf("],");
    printf("\"mean_rate_top\":%.6f,\"active_units\":%.3f,", m->mean_rate_top,
           m->active_units);
    printf("\"crc_w\":\"%08x\",\"crc_slots\":\"%08x\",\"crc_dec\":\"%08x\",",
           m->crc_weight, m->crc_slots, m->crc_decoder);
    printf("\"container_bytes\":%llu,", (unsigned long long)m->container_bytes);
    printf("\"wall_ms\":%.0f,\"rss_peak_mb\":%.1f}\n", wall_s * 1000.0,
           rss_peak_mb());
}

/* ------------------------------------------------------------------ modes */

static int cmd_build(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: build <path> <seed>\n"); return 2; }
    uint64_t seed = strtoull(argv[3], NULL, 10);
    int rc = neuro_b3_build_container(argv[2], seed);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    printf("OK built %s seed=%llu\n", argv[2], (unsigned long long)seed);
    return 0;
}

static int cmd_train(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: train <path> [--seed N] [--online-only] [--ckpt P] [--decode rate|pdc]\n"); return 2; }
    uint64_t seed = arg_seed(argc, argv);
    const char *ckpt = arg_value(argc, argv, "--ckpt");
    int online_only = has_flag(argc, argv, "--online-only");
#if NEURO_B3_PDC
    if (apply_decode_arg(argc, argv) != NEURO_OK) return 1;
#endif

    NeuroB3Metrics m;
    double t0 = now_sec();
    int rc = neuro_b3_run(argv[2], ckpt, online_only, &m);
    double dt = now_sec() - t0;
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    print_metric(online_only ? "online" : "train", seed, &m, dt);
    return 0;
}

static int cmd_resume(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: resume <path> [--seed N] [--decode rate|pdc]\n"); return 2; }
    uint64_t seed = arg_seed(argc, argv);
#if NEURO_B3_PDC
    if (apply_decode_arg(argc, argv) != NEURO_OK) return 1;
#endif
    NeuroB3Metrics m;
    double t0 = now_sec();
    int rc = neuro_b3_resume(argv[2], &m);
    double dt = now_sec() - t0;
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    print_metric("resume", seed, &m, dt);
    return 0;
}

static int cmd_inspect(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: inspect <path>\n"); return 2; }
    NeuroMapped m;
    int rc = neuro_io_open(argv[2], &m, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    uint8_t dg[8];
    neuro_io_get_config_digest(&m, dg);
    printf("INFO format_version=%u block_count=%u size=%llu\n",
           m.header.format_version, m.header.block_count,
           (unsigned long long)m.size);
    printf("INFO seed structure=%llu weight=%llu noise=%llu trial_order=%llu\n",
           (unsigned long long)m.header.seed.structure,
           (unsigned long long)m.header.seed.weight,
           (unsigned long long)m.header.seed.noise,
           (unsigned long long)m.header.seed.trial_order);
    printf("INFO config_digest=%02x%02x%02x%02x%02x%02x%02x%02x\n",
           dg[0], dg[1], dg[2], dg[3], dg[4], dg[5], dg[6], dg[7]);
    printf("INFO abi b3=%u mem=%u dec=%u sleep=%u prim=%u\n",
           neuro_b3_abi_version(), neuro_mem_abi_version(),
           neuro_dec_abi_version(), neuro_sleep_abi_version(),
           neuro_prim_abi_version());
    for (uint32_t i = 0; i < m.block_count; i++) {
        const NeuroBlockEntry *e = &m.blocks[i];
        printf("INFO block type=%u name=%s flags=%u comp=%llu raw=%llu count=%llu elem=%u crc=%08x\n",
               e->type, type_name(e->type), e->flags,
               (unsigned long long)e->comp_size,
               (unsigned long long)e->raw_size,
               (unsigned long long)e->count, e->elem_size, e->crc32);
    }
    neuro_io_close(&m);
    printf("OK inspect\n");
    return 0;
}

/* 生成一个不含块 6 的容器副本，用于验证「缺块必须报错」。 */
static int cmd_strip(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: strip <src> <dst>\n"); return 2; }
    NeuroMapped m;
    int rc = neuro_io_open(argv[2], &m, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) { print_error(rc); return 1; }

    static const uint32_t types[4] = {
        NEURO_BLOCK_METADATA, NEURO_BLOCK_WEIGHT,
        NEURO_BLOCK_DECODER_STATE, NEURO_BLOCK_PRIMITIVE_LIBRARY
    };
    const NeuroBlockEntry *src[4];
    uint64_t off[4], size[4];
    for (int i = 0; i < 4; i++) {
        src[i] = neuro_io_block(&m, types[i]);
        if (!src[i]) { neuro_io_close(&m); print_error(NEURO_E_BAD_BLOCK); return 1; }
        size[i] = src[i]->raw_size;
    }
    off[0] = (uint64_t)sizeof(NeuroHeader) + 4ull * sizeof(NeuroBlockEntry);
    for (int i = 1; i < 4; i++) off[i] = off[i - 1] + size[i - 1];

    NeuroHeader h = m.header;
    h.block_count = 4;
    FILE *f = fopen(argv[3], "wb");
    if (!f) { neuro_io_close(&m); print_error(NEURO_E_IO); return 1; }
    int ok = fwrite(&h, sizeof(h), 1, f) == 1;
    NeuroBlockEntry ents[4];
    for (int i = 0; i < 4; i++) {
        ents[i] = *src[i];
        ents[i].offset = off[i];
        ents[i].comp_size = size[i];
        ents[i].raw_size = size[i];
        ents[i].crc32 = neuro_crc32(0, m.base + src[i]->offset, (size_t)size[i]);
    }
    if (ok) ok = fwrite(ents, sizeof(NeuroBlockEntry), 4, f) == 4;
    for (int i = 0; i < 4 && ok; i++)
        ok = fwrite(m.base + src[i]->offset, 1, (size_t)size[i], f) == (size_t)size[i];
    if (fclose(f) != 0) ok = 0;
    neuro_io_close(&m);
    if (!ok) { print_error(NEURO_E_IO); return 1; }
    printf("OK stripped %s\n", argv[3]);
    return 0;
}

static int cmd_corrupt_slots(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: corrupt-slots <path>\n"); return 2; }
    NeuroMapped m;
    int rc = neuro_io_open(argv[2], &m, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_WRITABLE);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    uint64_t bytes = 0;
    void *b6 = neuro_io_block_mut(&m, NEURO_BLOCK_MEMORY_SLOTS, &bytes);
    if (!b6) { neuro_io_close(&m); print_error(NEURO_E_BAD_BLOCK); return 1; }
    memset(b6, 0, (size_t)bytes);
    rc = neuro_io_refresh_crc(&m);
    if (rc == NEURO_OK) rc = neuro_io_flush(&m);
    neuro_io_close(&m);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    printf("OK slots zeroed %s\n", argv[2]);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: b3_m71 <build|train|resume|inspect|strip|corrupt-slots> ...\n");
        return 2;
    }
    if (strcmp(argv[1], "build") == 0) return cmd_build(argc, argv);
    if (strcmp(argv[1], "train") == 0) return cmd_train(argc, argv);
    if (strcmp(argv[1], "resume") == 0) return cmd_resume(argc, argv);
    if (strcmp(argv[1], "inspect") == 0) return cmd_inspect(argc, argv);
    if (strcmp(argv[1], "strip") == 0) return cmd_strip(argc, argv);
    if (strcmp(argv[1], "corrupt-slots") == 0) return cmd_corrupt_slots(argc, argv);
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 2;
}
