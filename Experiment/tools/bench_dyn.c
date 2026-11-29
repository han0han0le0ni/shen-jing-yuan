/* M8.1 基准驱动：构建 1M 突触容器 + 分阶段 Profile。
 *
 * 输出约定：结果行以 "METRIC " 开头，单行 JSON；错误 "ERROR <code> <text>"。
 * 只读/可写两种模式；profile 仅累加计时，不改变 tick 结果。
 *
 * 用法：
 *   bench_dyn build <path> [neurons] [fan_in]
 *   bench_dyn run <path> [--ticks N] [--warmup N] [--mode train|infer]
 *                        [--profile 0|1] [--verify-crc 0|1]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#include "container_neuro.h"
#include "neuro_types.h"
#include "seed_bundle.h"
#include "neuro_io.h"
#include "neuro_dyn.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <psapi.h>
#endif

static const uint8_t k_magic[NEURO_MAGIC_SIZE] =
    { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };

static double now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static void mem_stats(double *peak_mb, double *ws_mb) {
    *peak_mb = 0.0;
    *ws_mb = 0.0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        *peak_mb = (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
        *ws_mb = (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
    }
#endif
}

static const char *arg_value(int argc, char **argv, const char *key) {
    for (int i = 0; i < argc - 1; i++)
        if (strcmp(argv[i], key) == 0) return argv[i + 1];
    return NULL;
}

static uint64_t arg_u64(int argc, char **argv, const char *key, uint64_t dflt) {
    const char *v = arg_value(argc, argv, key);
    return v ? strtoull(v, NULL, 10) : dflt;
}

static double arg_f64(int argc, char **argv, const char *key, double dflt) {
    const char *v = arg_value(argc, argv, key);
    return v ? strtod(v, NULL) : dflt;
}

/* --------------------------------------------------------------- build */

static int cmd_build(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: build <path> [neurons] [fan_in]\n");
        return 2;
    }
    const char *path = argv[2];
    uint32_t neurons = (uint32_t)arg_u64(argc, argv, "--neurons", 20000u);
    uint32_t fan_in = (uint32_t)arg_u64(argc, argv, "--fan-in", 50u);
    double w_base = arg_f64(argc, argv, "--w-base", 0.30);
    double w_span = arg_f64(argc, argv, "--w-span", 0.40);
    int eligible = (int)arg_u64(argc, argv, "--eligible", 0u);
    if (neurons == 0 || fan_in == 0) {
        fprintf(stderr, "ERROR bad dims\n");
        return 2;
    }
    uint64_t syn_count = (uint64_t)neurons * (uint64_t)fan_in;

    uint64_t index_off = sizeof(NeuroHeader);
    uint64_t data_off = index_off + (uint64_t)sizeof(NeuroBlockEntry);
    uint64_t wbytes = syn_count * (uint64_t)sizeof(SynapseHot);
    uint64_t total = data_off + wbytes;

    uint8_t *raw = (uint8_t *)calloc(1, (size_t)total);
    if (!raw) { fprintf(stderr, "ERROR oom\n"); return 1; }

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

    /* pre-major：同一 pre 的突触连续，使 CSR 顺序 == 数组顺序。 */
    SynapseHot *syn = (SynapseHot *)(void *)(raw + data_off);
    for (uint64_t i = 0; i < syn_count; i++) {
        uint32_t pre = (uint32_t)(i / fan_in);
        uint32_t lane = (uint32_t)(i % fan_in);
        uint32_t post = (uint32_t)(((uint64_t)pre * 7u + (uint64_t)lane * 13u + 1u)
                                   % neurons);
        uint32_t mix = (uint32_t)((i * 2654435761ull) % 1000ull);
        syn[i].pre = pre;
        syn[i].post = post;
        syn[i].w = (float)w_base + (float)w_span * ((float)mix / 1000.0f);
        syn[i].e[0] = syn[i].e[1] = syn[i].e[2] = 0.0f;
        syn[i].p_half = 0;
        syn[i].flags = eligible ? NEURO_SYN_ER_ELIGIBLE : 0;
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
    if (!f) { free(raw); fprintf(stderr, "ERROR open %s\n", path); return 1; }
    int ok = fwrite(raw, 1, (size_t)total, f) == (size_t)total;
    if (fclose(f) != 0) ok = 0;
    free(raw);
    if (!ok) { fprintf(stderr, "ERROR write %s\n", path); return 1; }

    printf("OK built %s neurons=%u fan_in=%u syn=%llu bytes=%llu crc=%08x\n",
           path, neurons, fan_in, (unsigned long long)syn_count,
           (unsigned long long)total, w.crc32);
    return 0;
}

/* ----------------------------------------------------------------- run */

static void fill_input(float *ext, uint32_t n, uint64_t t, uint32_t mod) {
    if (mod == 0) mod = 5;
    for (uint32_t i = 0; i < n; i++)
        ext[i] = (((t * 31u) + (uint64_t)i * 7u) % mod < 1u) ? 30.0f : 0.0f;
}

static uint32_t crc_weights(const SynapseHot *syn, uint64_t n) {
    uint32_t crc = 0;
    /* 逐条增量：w 为 4 字节；用临时块批量减少调用次数。 */
    enum { BATCH = 4096 };
    float buf[BATCH];
    uint64_t i = 0;
    while (i < n) {
        uint64_t m = n - i < BATCH ? n - i : BATCH;
        for (uint64_t k = 0; k < m; k++) buf[k] = syn[i + k].w;
        crc = neuro_crc32(crc, buf, (size_t)m * sizeof(float));
        i += m;
    }
    return crc;
}

/* e[3] + last_tick 的逐位 CRC，用于稀疏/稠密迹等价判据。 */
static uint32_t crc_traces(const SynapseHot *syn, uint64_t n) {
    enum { BATCH = 2048, REC = 16 };
    uint8_t buf[BATCH * REC];
    uint32_t crc = 0;
    uint64_t i = 0;
    while (i < n) {
        uint64_t m = n - i < BATCH ? n - i : BATCH;
        for (uint64_t k = 0; k < m; k++) {
            memcpy(buf + k * REC, syn[i + k].e, 3 * sizeof(float));
            memcpy(buf + k * REC + 12, &syn[i + k].last_tick, sizeof(uint32_t));
        }
        crc = neuro_crc32(crc, buf, (size_t)m * REC);
        i += m;
    }
    return crc;
}

static int cmd_run(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: run <path> [--ticks N] [--warmup N] "
                        "[--mode train|infer] [--profile 0|1] [--verify-crc 0|1] "
                        "[--sparse 0|1] [--drive-mod K] [--reward-at N]\n");
        return 2;
    }
    const char *path = argv[2];
    uint32_t ticks = (uint32_t)arg_u64(argc, argv, "--ticks", 200u);
    uint32_t warmup = (uint32_t)arg_u64(argc, argv, "--warmup", 50u);
    const char *mode = arg_value(argc, argv, "--mode");
    int train = mode && strcmp(mode, "train") == 0;
    int use_prof = (int)arg_u64(argc, argv, "--profile", 1u);
    int verify = (int)arg_u64(argc, argv, "--verify-crc", 1u);
    int sparse = (int)arg_u64(argc, argv, "--sparse", 0u);
    const char *kernel = arg_value(argc, argv, "--kernel");
    int use_table = !(kernel && strcmp(kernel, "scalar") == 0);
    int psp_avx2 = (int)arg_u64(argc, argv, "--psp-avx2", 0u);
    int threads = (int)arg_u64(argc, argv, "--threads", 1u);
    uint32_t drive_mod = (uint32_t)arg_u64(argc, argv, "--drive-mod", 5u);
    int64_t reward_at = (int64_t)arg_u64(argc, argv, "--reward-at",
                                        (uint64_t)(warmup + ticks / 2u));
    if (ticks == 0) { fprintf(stderr, "ERROR ticks=0\n"); return 2; }

    uint32_t flags = verify ? NEURO_IO_VERIFY_CRC : 0u;
    if (train) flags |= NEURO_IO_WRITABLE;

    NeuroMapped m;
    double t_open0 = now_sec();
    int rc = neuro_io_open(path, &m, 1, flags);
    double open_ms = (now_sec() - t_open0) * 1000.0;
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        return 1;
    }

    const NeuroBlockEntry *wb = neuro_io_block(&m, NEURO_BLOCK_WEIGHT);
    uint64_t raw = 0;
    SynapseHot *syn_w = NULL;
    const SynapseHot *syn_r = NULL;
    if (train) {
        syn_w = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);
    } else {
        syn_r = (const SynapseHot *)neuro_io_block_data(&m, NEURO_BLOCK_WEIGHT, &raw);
    }
    if (!wb || (!syn_w && !syn_r)) {
        fprintf(stderr, "ERROR weight block missing\n");
        neuro_io_close(&m);
        return 1;
    }
    uint64_t syn_count = raw / sizeof(SynapseHot);

    NeuroDyn d;
    rc = ndyn_init(&d, syn_w, syn_r, syn_count, 0u, NULL);
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        neuro_io_close(&m);
        return 1;
    }

    float *ext = (float *)malloc((size_t)d.neuron_count * sizeof(float));
    if (!ext) {
        ndyn_free(&d);
        neuro_io_close(&m);
        fprintf(stderr, "ERROR oom\n");
        return 1;
    }

    NeuroDynProfile prof;
    ndyn_profile_reset(&prof);
    if (use_prof) ndyn_set_profile(&d, &prof);

    double kernel_ms = 0.0;
    if (use_table) {
        ndyn_enable_kernel_table(&d, 0);
        double tk = now_sec();
        if (ndyn_enable_kernel_table(&d, 1) != NEURO_OK) {
            fprintf(stderr, "ERROR kernel table build failed\n");
            free(ext);
            ndyn_free(&d);
            neuro_io_close(&m);
            return 1;
        }
        kernel_ms = (now_sec() - tk) * 1000.0;
    } else {
        ndyn_enable_kernel_table(&d, 0);
    }

    double csr_ms = 0.0;
    if (sparse) {
        double tc = now_sec();
        rc = ndyn_enable_sparse(&d, 1);
        csr_ms = (now_sec() - tc) * 1000.0;
        if (rc != NEURO_OK) {
            fprintf(stderr, "ERROR %d sparse build\n", rc);
            free(ext);
            ndyn_free(&d);
            neuro_io_close(&m);
            return 1;
        }
    }

    int avx2_on = 0;
    if (psp_avx2) {
        rc = ndyn_enable_psp_avx2(&d, 1);
        if (rc != NEURO_OK) {
            fprintf(stderr, "ERROR %d avx2 unsupported\n", rc);
            free(ext);
            ndyn_free(&d);
            neuro_io_close(&m);
            return 1;
        }
        avx2_on = 1;
    }

    rc = ndyn_enable_threads(&d, threads);
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d threads unsupported\n", rc);
        free(ext);
        ndyn_free(&d);
        neuro_io_close(&m);
        return 1;
    }

    double t0 = now_sec();
    for (uint32_t t = 1; t <= warmup; t++) {
        fill_input(ext, d.neuron_count, t, drive_mod);
        (void)ndyn_step(&d, ext, ((int64_t)t == reward_at) ? 1.0 : 0.0);
    }
    if (use_prof) ndyn_profile_reset(&prof);

    uint64_t spk_before = d.total_spikes;
    double t_run0 = now_sec();
    for (uint32_t t = warmup + 1; t <= warmup + ticks; t++) {
        fill_input(ext, d.neuron_count, t, drive_mod);
        (void)ndyn_step(&d, ext, ((int64_t)t == reward_at) ? 1.0 : 0.0);
    }
    double wall = now_sec() - t_run0;
    uint64_t spk = d.total_spikes - spk_before;
    double mem_wall = now_sec() - t0;

    const SynapseHot *syn_chk = train ? syn_w : syn_r;
    uint32_t crc_w = crc_weights(syn_chk, syn_count);
    uint32_t crc_t = crc_traces(syn_chk, syn_count);
    double peak_mb, ws_mb;
    mem_stats(&peak_mb, &ws_mb);

    printf("METRIC {\"mode\":\"%s\",\"neurons\":%u,\"syn\":%llu,\"ticks\":%u,",
           train ? "train" : "infer", d.neuron_count,
           (unsigned long long)syn_count, ticks);
    printf("\"wall_ms\":%.1f,\"mem_wall_ms\":%.1f,", wall * 1000.0, mem_wall * 1000.0);
    printf("\"ticks_per_s\":%.1f,", (double)ticks / wall);
    printf("\"syn_updates_per_s\":%.1f,", (double)ticks * (double)syn_count / wall);
    printf("\"spikes\":%llu,\"spike_rate\":%.6f,",
           (unsigned long long)spk, (double)spk / (double)ticks);
    printf("\"crc_w\":\"%08x\",\"crc_trace\":\"%08x\",", crc_w, crc_t);
    printf("\"block_bytes\":%llu,", (unsigned long long)(wb->raw_size));
    printf("\"open_ms\":%.1f,\"crc_verify\":%d,", open_ms, verify);
    printf("\"sparse\":%d,\"csr_ms\":%.1f,\"drive_mod\":%u,\"reward_at\":%lld,",
           sparse, csr_ms, drive_mod, (long long)reward_at);
    printf("\"kernel\":\"%s\",\"kernel_ms\":%.2f,\"avx2\":%d,",
           use_table ? "table" : "scalar", kernel_ms, avx2_on);
    printf("\"threads\":%d,", ndyn_thread_count(&d));
    printf("\"profile\":%d,", use_prof);
    printf("\"rss_peak_mb\":%.1f,\"ws_mb\":%.1f,", peak_mb, ws_mb);
    printf("\"prof\":{\"ticks\":%llu,\"psp_ms\":%.1f,\"input_ms\":%.1f,"
           "\"threshold_ms\":%.1f,\"trace_ms\":%.1f,\"reward_ms\":%.1f}",
           (unsigned long long)prof.ticks,
           prof.psp_s * 1000.0, prof.input_s * 1000.0, prof.threshold_s * 1000.0,
           prof.trace_s * 1000.0, prof.reward_s * 1000.0);
    printf("}\n");

    free(ext);
    ndyn_free(&d);
    neuro_io_close(&m);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "build") == 0) return cmd_build(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "run") == 0) return cmd_run(argc, argv);
    fprintf(stderr, "usage: bench_dyn build|run ...\n");
    return 2;
}
