/* M7.3 验收驱动：build / train / resume / resume-legacy / state-info。
 *
 * 输出约定：结果行以 "METRIC " 或 "STATE " 开头，单行 JSON；
 * 错误 "ERROR <code> <text>"。数值以 %.9f 打印，便于逐项比对。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "container_neuro.h"
#include "neuro_io.h"
#include "neuro_b3.h"
#include "neuro_b3_state.h"
#include "neuro_mem.h"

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

static void print_error(int rc) {
    fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
}

static const char *arg_value(int argc, char **argv, const char *key) {
    for (int i = 0; i < argc - 1; i++)
        if (strcmp(argv[i], key) == 0) return argv[i + 1];
    return NULL;
}

static void print_metric(const char *mode, uint64_t seed, const NeuroB3Metrics *m,
                         double wall_s) {
    printf("METRIC {\"mode\":\"%s\",\"seed\":%llu,\"abi_version\":%u,"
           "\"stage\":%u,\"n_pairs\":%u,",
           mode, (unsigned long long)seed, m->abi_version, m->stage, m->n_pairs);
    printf("\"before\":%.9f,\"after\":%.9f,", m->before, m->after);
    printf("\"ece_before\":%.9f,\"ece_after\":%.9f,", m->ece_before, m->ece_after);
    printf("\"temp_before\":%.1f,\"temp_after\":%.1f,", m->temp_before, m->temp_after);
    printf("\"clean_before\":%.9f,\"clean_after\":%.9f,",
           m->clean_before, m->clean_after);
    printf("\"clean_inter\":%.9f,\"noisy_inter\":%.9f,",
           m->clean_inter, m->noisy_inter);
    printf("\"writes\":%u,\"writes_online\":%u,\"writes_sleep\":%u,",
           m->writes_total, m->writes_online, m->writes_sleep);
    printf("\"writes_refresh\":%u,\"writes_round\":[", m->writes_refresh);
    for (int i = 0; i < 16; i++)
        printf("%s%u", i ? "," : "", m->writes_round[i]);
    printf("],");
    printf("\"mean_rate_top\":%.9f,\"active_units\":%.9f,", m->mean_rate_top,
           m->active_units);
    printf("\"crc_w\":\"%08x\",\"crc_slots\":\"%08x\",\"crc_dec\":\"%08x\",",
           m->crc_weight, m->crc_slots, m->crc_decoder);
    printf("\"container_bytes\":%llu,", (unsigned long long)m->container_bytes);
    printf("\"wall_ms\":%.0f,\"rss_peak_mb\":%.1f}\n", wall_s * 1000.0,
           rss_peak_mb());
}

/* ---------------------------------------------------------------- modes */

static int cmd_build(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: build <path> <seed>\n"); return 2; }
    uint64_t seed = strtoull(argv[3], NULL, 10);
    int rc = neuro_b3_build_container(argv[2], seed);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    printf("OK built %s seed=%llu\n", argv[2], (unsigned long long)seed);
    return 0;
}

static int cmd_train(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: train <path> [--seed N] [--at online|slept] "
                        "[--ckpt P] [--state Q] [--state-out R]\n");
        return 2;
    }
    uint64_t seed = 0;
    const char *sv = arg_value(argc, argv, "--seed");
    if (sv) seed = strtoull(sv, NULL, 10);
    const char *at = arg_value(argc, argv, "--at");
    const char *ckpt = arg_value(argc, argv, "--ckpt");
    const char *state = arg_value(argc, argv, "--state");
    const char *state_out = arg_value(argc, argv, "--state-out");

    NeuroB3Metrics m;
    double t0 = now_sec();
    int rc;
    const char *mode;
    if (at) {
        uint32_t stage;
        if (strcmp(at, "online") == 0) stage = NEURO_B3_STAGE_ONLINE;
        else if (strcmp(at, "slept") == 0) stage = NEURO_B3_STAGE_SLEPT;
        else { fprintf(stderr, "bad --at (online|slept)\n"); return 2; }
        if (!ckpt || !state) {
            fprintf(stderr, "--at requires --ckpt and --state\n");
            return 2;
        }
        rc = neuro_b3_run_ckpt(argv[2], ckpt, state, state_out, stage, &m);
        mode = (stage == NEURO_B3_STAGE_SLEPT) ? "train-slept" : "train-online";
    } else {
        rc = neuro_b3_run(argv[2], NULL, 0, &m);
        mode = "train";
    }
    double dt = now_sec() - t0;
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    print_metric(mode, seed, &m, dt);
    return 0;
}

static int cmd_resume(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: resume <path> <state> [--state-out R]\n");
        return 2;
    }
    const char *state_out = arg_value(argc, argv, "--state-out");
    NeuroB3Metrics m;
    double t0 = now_sec();
    int rc = neuro_b3_resume_state(argv[2], argv[3], state_out, &m);
    double dt = now_sec() - t0;
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    print_metric("resume-state", 0, &m, dt);
    return 0;
}

static int cmd_resume_legacy(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: resume-legacy <path>\n"); return 2; }
    NeuroB3Metrics m;
    double t0 = now_sec();
    int rc = neuro_b3_resume(argv[2], &m);
    double dt = now_sec() - t0;
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    print_metric("resume-legacy", 0, &m, dt);
    return 0;
}

static int cmd_inspect(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: inspect <path>\n"); return 2; }
    NeuroMapped m;
    int rc = neuro_io_open(argv[2], &m, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    printf("INFO format_version=%u block_count=%u size=%llu\n",
           m.header.format_version, m.header.block_count,
           (unsigned long long)m.size);
    printf("INFO types=");
    for (uint32_t i = 0; i < m.block_count; i++)
        printf("%s%u", i ? "," : "", m.blocks[i].type);
    printf("\n");
    for (uint32_t i = 0; i < m.block_count; i++)
        printf("INFO block type=%u crc=%08x\n", m.blocks[i].type,
               m.blocks[i].crc32);
    printf("INFO abi b3=%u state=%u\n", neuro_b3_abi_version(),
           neuro_b3_state_abi_version());
    neuro_io_close(&m);
    printf("OK inspect\n");
    return 0;
}

/* 测试用：翻转检查点容器块 7 载荷的一个字节并刷新区块 CRC。 */
static int cmd_dec_poke(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: dec-poke <path>\n"); return 2; }
    NeuroMapped m;
    int rc = neuro_io_open(argv[2], &m, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_WRITABLE);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    uint64_t bytes = 0;
    uint8_t *b7 = (uint8_t *)neuro_io_block_mut(&m, NEURO_BLOCK_DECODER_STATE,
                                                &bytes);
    if (!b7 || bytes <= sizeof(NeuroDecStateHeader)) {
        neuro_io_close(&m);
        print_error(NEURO_E_BAD_BLOCK);
        return 1;
    }
    b7[sizeof(NeuroDecStateHeader) + 100] ^= 0xff;
    rc = neuro_io_refresh_crc(&m);
    if (rc == NEURO_OK) rc = neuro_io_flush(&m);
    neuro_io_close(&m);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    printf("OK dec-poked %s\n", argv[2]);
    return 0;
}

static int cmd_state_info(int argc, char **argv) {    if (argc < 3) { fprintf(stderr, "usage: state-info <path>\n"); return 2; }
    NeuroB3State s;
    int rc = neuro_b3_state_read(argv[2], &s);
    if (rc != NEURO_OK) { print_error(rc); return 1; }
    printf("STATE {\"version\":%u,\"abi\":%u,\"bytes\":%u,\"stage\":%u,",
           NEURO_B3_STATE_VERSION, neuro_b3_state_abi_version(),
           (unsigned)neuro_b3_state_bytes(), s.stage);
    printf("\"n_pairs\":%u,\"n_units\":%u,\"n_lab\":%u,\"t_steps\":%u,",
           s.n_pairs, s.n_units, s.n_lab, s.t_steps);
    printf("\"seed\":[");
    for (int i = 0; i < 4; i++)
        printf("%s\"%016llx\"", i ? "," : "", (unsigned long long)s.seed[i]);
    printf("],\"stream\":[");
    for (int i = 0; i < 4; i++)
        printf("%s\"%016llx\"", i ? "," : "", (unsigned long long)s.stream[i]);
    printf("],");
    printf("\"crc_w\":\"%08x\",\"crc_slots\":\"%08x\",\"crc_dec\":\"%08x\",",
           s.crc_weight, s.crc_slots, s.crc_decoder);
    printf("\"container_bytes\":%llu,", (unsigned long long)s.container_bytes);
    printf("\"config_digest\":\"%02x%02x%02x%02x%02x%02x%02x%02x\",",
           s.config_digest[0], s.config_digest[1], s.config_digest[2],
           s.config_digest[3], s.config_digest[4], s.config_digest[5],
           s.config_digest[6], s.config_digest[7]);
    printf("\"before\":%.9f,\"ece_before\":%.9f,\"clean_before\":%.9f,",
           s.before, s.ece_before, s.clean_before);
    printf("\"mean_rate_top\":%.9f,\"active_units\":%.9f,", s.mean_rate_top,
           s.active_units);
    printf("\"temp_before\":%.1f,", s.temp_before);
    printf("\"writes_online\":%u,\"writes_sleep\":%u,\"writes_refresh\":%u,",
           s.writes_online, s.writes_sleep, s.writes_refresh);
    printf("\"writes_round\":[");
    for (int i = 0; i < 16; i++)
        printf("%s%u", i ? "," : "", s.writes_round[i]);
    printf("]}\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: b3_m73 <build|train|resume|resume-legacy|state-info|inspect|dec-poke> ...\n");
        return 2;
    }
    if (strcmp(argv[1], "build") == 0) return cmd_build(argc, argv);
    if (strcmp(argv[1], "train") == 0) return cmd_train(argc, argv);
    if (strcmp(argv[1], "resume") == 0) return cmd_resume(argc, argv);
    if (strcmp(argv[1], "resume-legacy") == 0) return cmd_resume_legacy(argc, argv);
    if (strcmp(argv[1], "state-info") == 0) return cmd_state_info(argc, argv);
    if (strcmp(argv[1], "inspect") == 0) return cmd_inspect(argc, argv);
    if (strcmp(argv[1], "dec-poke") == 0) return cmd_dec_poke(argc, argv);
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    return 2;
}
