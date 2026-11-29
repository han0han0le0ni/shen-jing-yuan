/* M9.4 短窗口 soak：100k tick，分窗采样 RSS/句柄/吞吐/脉冲。
 * M9.4c：新增 --seconds / --window-sec，按墙钟分窗（24h 无人值守）。
 *
 * 用法：m9_4 run <container> [--ticks N] [--windows K] [--warmup M]
 *                           [--seconds S] [--window-sec W]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include "container_neuro.h"
#include "neuro_types.h"
#include "neuro_io.h"
#include "neuro_dyn.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <psapi.h>
#else
#  include <time.h>
#  include <dirent.h>
#endif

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

static double rss_mb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
#endif
    return 0.0;
}

static uint32_t handle_count(void) {
#ifdef _WIN32
    DWORD n = 0;
    if (GetProcessHandleCount(GetCurrentProcess(), &n)) return (uint32_t)n;
#endif
    return 0;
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

static void fill_input(float *ext, uint32_t n, uint64_t t, uint32_t mod) {
    if (mod == 0) mod = 5;
    for (uint32_t i = 0; i < n; i++)
        ext[i] = (((t * 31u) + (uint64_t)i * 7u) % mod < 1u) ? 30.0f : 0.0f;
}

static uint32_t crc_weights(const SynapseHot *syn, uint64_t n) {
    uint32_t crc = 0;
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

static int finite_weights(const SynapseHot *syn, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        if (!isfinite(syn[i].w)) return 0;
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[1], "run") != 0) {
        fprintf(stderr, "usage: m9_4 run <container> [--ticks N] [--windows K] [--warmup M]\n");
        return 2;
    }
    const char *path = argv[2];
    uint32_t ticks = (uint32_t)arg_u64(argc, argv, "--ticks", 100000u);
    uint64_t seconds = arg_u64(argc, argv, "--seconds", 0);
    uint64_t window_sec = arg_u64(argc, argv, "--window-sec", 3600);
    uint32_t windows;
    if (seconds) {
        if (window_sec == 0) { fprintf(stderr, "ERROR window-sec=0\n"); return 2; }
        windows = (uint32_t)((seconds + window_sec - 1) / window_sec);
    } else {
        windows = (uint32_t)arg_u64(argc, argv, "--windows", 10u);
        if (ticks == 0 || windows == 0) return 2;
        if (ticks % windows) { fprintf(stderr, "ERROR ticks must divide windows\n"); return 2; }
    }
    uint32_t warmup = (uint32_t)arg_u64(argc, argv, "--warmup", 1000u);
    uint32_t per = seconds ? 0 : ticks / windows;
    if (windows == 0) return 2;

    NeuroMapped m;
    int rc = neuro_io_open(path, &m, NEURO_MIN_RUNNER_VERSION, NEURO_IO_WRITABLE);
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        return 1;
    }
    uint64_t raw = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &raw);
    if (!syn) { neuro_io_close(&m); fprintf(stderr, "ERROR weight block\n"); return 1; }
    uint64_t syn_count = raw / sizeof(SynapseHot);

    NeuroDyn d;
    rc = ndyn_init(&d, syn, NULL, syn_count, 0u, NULL);
    if (rc != NEURO_OK) {
        neuro_io_close(&m);
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        return 1;
    }
    ndyn_enable_kernel_table(&d, 1);

    float *ext = (float *)malloc((size_t)d.neuron_count * sizeof(float));
    double *rss = (double *)malloc((size_t)windows * sizeof(double));
    uint32_t *fds = (uint32_t *)malloc((size_t)windows * sizeof(uint32_t));
    double *tps = (double *)malloc((size_t)windows * sizeof(double));
    uint64_t *spk = (uint64_t *)malloc((size_t)windows * sizeof(uint64_t));
    if (!ext || !rss || !fds || !tps || !spk) {
        fprintf(stderr, "ERROR oom\n");
        return 1;
    }

    uint64_t t = 0;
    for (uint32_t i = 0; i < warmup; i++) {
        fill_input(ext, d.neuron_count, ++t, 5);
        (void)ndyn_step(&d, ext, 0.0);
    }
    double base_rss = rss_mb();
    uint64_t total_spk = 0;
    uint64_t total_ticks = 0;
    int spk_ok = 1;

    if (seconds) {
        printf("START seconds=%llu window_sec=%llu windows=%u\n",
               (unsigned long long)seconds, (unsigned long long)window_sec, windows);
        fflush(stdout);
    }

    for (uint32_t w = 0; w < windows; w++) {
        uint64_t before = d.total_spikes;
        double t0 = now_sec();
        uint64_t n_ticks = 0;
        if (seconds) {
            for (;;) {
                if (now_sec() - t0 >= (double)window_sec) break;
                fill_input(ext, d.neuron_count, ++t, 5);
                if (ndyn_step(&d, ext, 0.0) < 0) { spk_ok = 0; break; }
                n_ticks++;
            }
        } else {
            for (uint32_t i = 0; i < per; i++) {
                fill_input(ext, d.neuron_count, ++t, 5);
                if (ndyn_step(&d, ext, 0.0) < 0) { spk_ok = 0; break; }
                n_ticks++;
            }
        }
        double wall = now_sec() - t0;
        rss[w] = rss_mb();
        fds[w] = handle_count();
        tps[w] = (double)n_ticks / (wall > 0 ? wall : 1e-12);
        spk[w] = d.total_spikes - before;
        total_spk += spk[w];
        total_ticks += n_ticks;
        if (seconds) {
            printf("WINDOW i=%u ticks=%llu tps=%.1f rss=%.2f fd=%u spk=%llu elapsed=%.0f\n",
                   w, (unsigned long long)n_ticks, tps[w], rss[w], fds[w],
                   (unsigned long long)spk[w], wall);
            fflush(stdout);
        }
        if (!spk_ok) break;
    }

    uint32_t crc_w = crc_weights(syn, syn_count);
    uint32_t crc_t = crc_traces(syn, syn_count);
    int finite = finite_weights(syn, syn_count);

    double max_rss = rss[0], max_grow = rss[0] - base_rss;
    uint32_t max_fd = fds[0], min_fd = fds[0];
    for (uint32_t w = 1; w < windows; w++) {
        if (rss[w] > max_rss) max_rss = rss[w];
        if (rss[w] - base_rss > max_grow) max_grow = rss[w] - base_rss;
        if (fds[w] > max_fd) max_fd = fds[w];
        if (fds[w] < min_fd) min_fd = fds[w];
    }
    double decay = tps[windows - 1] / (tps[0] > 0 ? tps[0] : 1e-12);

    printf("METRIC {\"ticks\":%llu,\"windows\":%u,\"neurons\":%u,\"syn\":%llu,",
           (unsigned long long)total_ticks, windows, d.neuron_count, (unsigned long long)syn_count);
    printf("\"base_rss_mb\":%.2f,\"max_rss_mb\":%.2f,\"max_grow_mb\":%.2f,",
           base_rss, max_rss, max_grow);
    printf("\"fd_min\":%u,\"fd_max\":%u,\"tps_first\":%.1f,\"tps_last\":%.1f,",
           min_fd, max_fd, tps[0], tps[windows - 1]);
    printf("\"decay\":%.4f,\"spikes\":%llu,\"crc_w\":\"%08x\",\"crc_trace\":\"%08x\",",
           decay, (unsigned long long)total_spk, crc_w, crc_t);
    printf("\"finite\":%d,\"step_ok\":%d,", finite, spk_ok);
    printf("\"rss\":[");
    for (uint32_t w = 0; w < windows; w++) printf("%s%.2f", w ? "," : "", rss[w]);
    printf("],\"fds\":[");
    for (uint32_t w = 0; w < windows; w++) printf("%s%u", w ? "," : "", fds[w]);
    printf("],\"tps\":[");
    for (uint32_t w = 0; w < windows; w++) printf("%s%.1f", w ? "," : "", tps[w]);
    printf("],\"spk_per_window\":[");
    for (uint32_t w = 0; w < windows; w++)
        printf("%s%llu", w ? "," : "", (unsigned long long)spk[w]);
    printf("]}\n");

    int ok = spk_ok && finite && total_spk > 0 &&
             max_grow <= 8.0 && max_rss <= base_rss * 1.10 + 1e-9 &&
             (max_fd - min_fd) <= 2 && decay >= 0.90;
    printf("CHECKS %d FAIL %d\n", 1, ok ? 0 : 1);

    free(ext); free(rss); free(fds); free(tps); free(spk);
    ndyn_free(&d);
    neuro_io_close(&m);
    return ok ? 0 : 1;
}
