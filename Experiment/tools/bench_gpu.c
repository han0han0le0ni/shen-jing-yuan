/* M8.5 GPU PoC 驱动：probe / verify-copy / run。
 *
 * 输出约定：结果行以 "METRIC " 开头，单行 JSON；错误 "ERROR <code> <text>"。
 * 容器只读映射；CPU 参考在同一 host 副本上运行，避免污染输入文件。
 *
 * 用法：
 *   bench_gpu probe        [--container <path>]
 *   bench_gpu verify-copy  --container <path>
 *   bench_gpu run          --container <path> [--ticks N] [--warmup N]
 *                          [--drive-mod K] [--compare-cpu 0|1]
 *                          [--reward-at N] [--verify-crc 0|1]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "container_neuro.h"
#include "neuro_types.h"
#include "neuro_io.h"
#include "neuro_dyn.h"
#include "neuro_gpu.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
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

static const char *arg_value(int argc, char **argv, const char *key) {
    for (int i = 0; i < argc - 1; i++)
        if (strcmp(argv[i], key) == 0) return argv[i + 1];
    return NULL;
}

static uint64_t arg_u64(int argc, char **argv, const char *key,
                        uint64_t dflt) {
    const char *v = arg_value(argc, argv, key);
    return v ? strtoull(v, NULL, 10) : dflt;
}

static void fill_input(float *ext, uint32_t n, uint64_t t, uint32_t mod) {
    if (mod == 0) mod = 5;
    for (uint32_t i = 0; i < n; i++)
        ext[i] = (((t * 31u) + (uint64_t)i * 7u) % mod < 1u) ? 30.0f : 0.0f;
}

static uint32_t infer_n(const SynapseHot *s, uint64_t n) {
    uint32_t mx = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (s[i].pre > mx) mx = s[i].pre;
        if (s[i].post > mx) mx = s[i].post;
    }
    return mx + 1u;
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
            memcpy(buf + k * REC + 12, &syn[i + k].last_tick, 4);
        }
        crc = neuro_crc32(crc, buf, (size_t)m * REC);
        i += m;
    }
    return crc;
}

static uint64_t count_fired(const uint8_t *f, uint32_t n) {
    uint64_t c = 0;
    for (uint32_t i = 0; i < n; i++)
        if (f[i]) c++;
    return c;
}

static int open_container(const char *path, int verify, NeuroMapped *m,
                          const SynapseHot **syn, uint64_t *raw) {
    uint32_t flags = verify ? NEURO_IO_VERIFY_CRC : 0u;
    int rc = neuro_io_open(path, m, 1, flags);
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        return rc;
    }
    const void *p = neuro_io_block_data(m, NEURO_BLOCK_WEIGHT, raw);
    if (!p || *raw == 0 || *raw % sizeof(SynapseHot) != 0) {
        fprintf(stderr, "ERROR weight block missing\n");
        neuro_io_close(m);
        return NEURO_E_BAD_BLOCK;
    }
    *syn = (const SynapseHot *)p;
    return NEURO_OK;
}

/* ----------------------------------------------------------------- probe */

static int cmd_probe(int argc, char **argv) {
    const char *container = arg_value(argc, argv, "--container");
    NeuroGpuInfo info;
    int rc = ngpu_probe(&info);
    int compiled = 0;
    double compile_ms = 0.0;
    uint64_t device_bytes = 0;

    if (rc == NEURO_OK && info.ok && container) {
        NeuroMapped m;
        const SynapseHot *syn = NULL;
        uint64_t raw = 0;
        if (open_container(container, 0, &m, &syn, &raw) == NEURO_OK) {
            uint64_t syn_count = raw / sizeof(SynapseHot);
            uint32_t n = infer_n(syn, syn_count);
            NeuroDynParams hp;
            ndyn_params_default(&hp);
            NeuroGpu *g = NULL;
            NeuroGpuStats st;
            char err[256] = {0};
            int cr = ngpu_create(&g, syn, syn_count, n, &hp, &st, err,
                                 sizeof(err));
            if (cr == NEURO_OK) {
                compiled = 1;
                compile_ms = st.compile_ms;
                device_bytes = st.device_bytes;
                ngpu_destroy(g);
            } else if (err[0]) {
                fprintf(stderr, "ERROR gpu_create %s\n", err);
            }
            neuro_io_close(&m);
        }
    }

    printf("METRIC {\"ok\":%d,\"platforms\":%d,\"platform\":\"%s\","
           "\"device\":\"%s\",\"version\":\"%s\",\"driver\":\"%s\","
           "\"fp64\":%d,\"global_mem\":%llu,\"max_alloc\":%llu,"
           "\"compiled\":%d,\"compile_ms\":%.1f,\"device_bytes\":%llu,"
           "\"err\":\"%s\"}\n",
           info.ok, info.platforms, info.platform, info.device, info.version,
           info.driver, info.fp64, (unsigned long long)info.global_mem,
           (unsigned long long)info.max_alloc, compiled, compile_ms,
           (unsigned long long)device_bytes, info.err);
    return (info.ok && (!container || compiled)) ? 0 : 1;
}

/* ------------------------------------------------------------ verify-copy */

static int cmd_verify_copy(int argc, char **argv) {
    const char *container = arg_value(argc, argv, "--container");
    if (!container) {
        fprintf(stderr, "ERROR --container required\n");
        return 2;
    }
    NeuroMapped m;
    const SynapseHot *syn = NULL;
    uint64_t raw = 0;
    if (open_container(container, 0, &m, &syn, &raw) != NEURO_OK) return 1;

    uint64_t syn_count = raw / sizeof(SynapseHot);
    uint32_t n = infer_n(syn, syn_count);
    NeuroDynParams hp;
    ndyn_params_default(&hp);
    NeuroGpu *g = NULL;
    NeuroGpuStats st;
    char err[256] = {0};
    int rc = ngpu_create(&g, syn, syn_count, n, &hp, &st, err, sizeof(err));
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR gpu_create %s\n", err);
        neuro_io_close(&m);
        return 1;
    }

    uint32_t crc = 0;
    int byte_equal = 0;
    double t0 = now_sec();
    rc = ngpu_copy_verify(g, syn, raw, &crc, &byte_equal);
    double ms = (now_sec() - t0) * 1000.0;
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR copy_verify %d\n", rc);
        ngpu_destroy(g);
        neuro_io_close(&m);
        return 1;
    }

    printf("METRIC {\"bytes\":%llu,\"crc\":\"%08x\",\"byte_equal\":%d,"
           "\"readback_ms\":%.1f,\"compile_ms\":%.1f,\"upload_ms\":%.1f,"
           "\"device_bytes\":%llu}\n",
           (unsigned long long)raw, crc, byte_equal, ms, st.compile_ms,
           st.upload_ms, (unsigned long long)st.device_bytes);

    int ok = byte_equal && crc == 0x5d5b2908u;
    ngpu_destroy(g);
    neuro_io_close(&m);
    return ok ? 0 : 1;
}

/* ------------------------------------------------------------------- run */

static int cmd_run(int argc, char **argv) {
    const char *container = arg_value(argc, argv, "--container");
    if (!container) {
        fprintf(stderr, "ERROR --container required\n");
        return 2;
    }
    uint32_t ticks = (uint32_t)arg_u64(argc, argv, "--ticks", 600u);
    uint32_t warmup = (uint32_t)arg_u64(argc, argv, "--warmup", 50u);
    uint32_t drive_mod = (uint32_t)arg_u64(argc, argv, "--drive-mod", 5u);
    int compare = (int)arg_u64(argc, argv, "--compare-cpu", 1u);
    int verify = (int)arg_u64(argc, argv, "--verify-crc", 0u);
    int64_t reward_at = (int64_t)arg_u64(argc, argv, "--reward-at",
                                        (uint64_t)(warmup + ticks / 2u));
    if (ticks == 0) {
        fprintf(stderr, "ERROR ticks=0\n");
        return 2;
    }

    NeuroMapped m;
    const SynapseHot *syn_map = NULL;
    uint64_t raw = 0;
    if (open_container(container, verify, &m, &syn_map, &raw) != NEURO_OK)
        return 1;
    uint64_t syn_count = raw / sizeof(SynapseHot);
    uint32_t n = infer_n(syn_map, syn_count);

    /* CPU 参考在独立副本上运行，容器保持只读。 */
    SynapseHot *syn_cpu = (SynapseHot *)malloc((size_t)raw);
    float *ext = (float *)malloc((size_t)n * sizeof(float));
    double *gpu_v = (double *)malloc((size_t)n * sizeof(double));
    if (!syn_cpu || !ext || !gpu_v) {
        fprintf(stderr, "ERROR oom\n");
        free(syn_cpu); free(ext); free(gpu_v);
        neuro_io_close(&m);
        return 1;
    }
    memcpy(syn_cpu, syn_map, (size_t)raw);

    NeuroDynParams hp;
    ndyn_params_default(&hp);

    NeuroDyn cpu;
    int rc = ndyn_init(&cpu, syn_cpu, NULL, syn_count, n, &hp);
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR %d %s\n", rc, neuro_io_strerror(rc));
        free(syn_cpu); free(ext); free(gpu_v);
        neuro_io_close(&m);
        return 1;
    }

    NeuroGpu *g = NULL;
    NeuroGpuStats st;
    char err[256] = {0};
    rc = ngpu_create(&g, syn_map, syn_count, n, &hp, &st, err, sizeof(err));
    if (rc != NEURO_OK) {
        fprintf(stderr, "ERROR gpu_create %s\n", err);
        ndyn_free(&cpu);
        free(syn_cpu); free(ext); free(gpu_v);
        neuro_io_close(&m);
        return 1;
    }

    NeuroGpuProfile prof;
    memset(&prof, 0, sizeof(prof));

    uint64_t gpu_total = 0, cpu_total = 0, mism_ticks = 0, atomic_mism = 0;
    uint32_t first_mism = 0, first_atomic = 0;
    int max_tick_diff = 0;
    double gpu_wall = 0.0, first_tick_ms = -1.0;
    const uint32_t last_tick = warmup + ticks;

    for (uint32_t t = 1; t <= last_tick; t++) {
        int measured = (t > warmup);
        double t0 = measured ? now_sec() : 0.0;
        int gs = ngpu_step(g, t, drive_mod, measured ? &prof : NULL);
        if (gs < 0) {
            fprintf(stderr, "ERROR ngpu_step %d\n", gs);
            goto fail;
        }
        uint64_t host_cnt = count_fired(ngpu_fired(g), n);
        if (host_cnt != (uint64_t)gs) {
            atomic_mism++;
            if (first_atomic == 0) first_atomic = t;
        }

        int cs = gs;
        if (compare) {
            fill_input(ext, n, t, drive_mod);
            cs = ndyn_step(&cpu, ext, ((int64_t)t == reward_at) ? 1.0 : 0.0);
            if (cs < 0) {
                fprintf(stderr, "ERROR ndyn_step %d\n", cs);
                goto fail;
            }
            if (memcmp(cpu.fired, ngpu_fired(g), n) != 0) {
                mism_ticks++;
                if (first_mism == 0) first_mism = t;
            }
            int d = cs > gs ? cs - gs : gs - cs;
            if (d > max_tick_diff) max_tick_diff = d;
            if (measured) cpu_total += (uint64_t)cs;
        } else {
            rc = ndyn_step_trace_only(&cpu, ngpu_fired(g),
                                      ngpu_last_spike(g), t,
                                      ((int64_t)t == reward_at) ? 1.0 : 0.0);
            if (rc != NEURO_OK) {
                fprintf(stderr, "ERROR trace_only %d\n", rc);
                goto fail;
            }
        }
        if (measured) {
            gpu_total += (uint64_t)gs;
            double t1 = now_sec();
            double dt = t1 - t0;
            gpu_wall += dt;
            if (first_tick_ms < 0.0) first_tick_ms = dt * 1000.0;
        }
    }

    {
        uint32_t crc_w = crc_weights(cpu.syn, syn_count);
        uint32_t crc_t = crc_traces(cpu.syn, syn_count);
        double max_dv = -1.0;
        long long dv_nz = -1;
        if (compare) {
            if (ngpu_read_v(g, gpu_v) != NEURO_OK) {
                fprintf(stderr, "ERROR read_v\n");
                goto fail;
            }
            max_dv = 0.0;
            dv_nz = 0;
            for (uint32_t i = 0; i < n; i++) {
                double d = fabs(gpu_v[i] - cpu.v[i]);
                if (d > max_dv) max_dv = d;
                if (d != 0.0) dv_nz++;
            }
        }
        double dev_s = prof.psp_s + prof.lif_s + prof.d2h_s;
        int spike_match = -1;
        if (compare)
            spike_match = (gpu_total == cpu_total && mism_ticks == 0) ? 1 : 0;
        printf("METRIC {\"mode\":\"run\",\"ticks\":%u,\"warmup\":%u,"
               "\"drive_mod\":%u,\"compare_cpu\":%d,\"reward_at\":%lld,"
               "\"spikes\":%llu,\"spikes_cpu\":%lld,\"spike_match\":%d,"
               "\"fired_mismatch_ticks\":%llu,\"first_mismatch_tick\":%u,"
               "\"max_tick_spike_diff\":%d,\"atomic_mismatch_ticks\":%llu,"
               "\"first_atomic_tick\":%u,\"max_abs_dv\":%.17g,"
               "\"dv_nonzero\":%lld,\"crc_w\":\"%08x\",\"crc_trace\":\"%08x\","
               "\"gpu_wall_ms\":%.1f,\"gpu_ticks_per_s\":%.1f,"
               "\"psp_ms\":%.1f,\"lif_ms\":%.1f,\"d2h_ms\":%.1f,"
               "\"h2d_ms\":%.1f,\"device_only_ticks_per_s\":%.1f,"
               "\"max_kernel_ms\":%.3f,\"device_bytes\":%llu,"
               "\"compile_ms\":%.1f,\"upload_ms\":%.1f,"
               "\"first_tick_ms\":%.2f}\n",
               ticks, warmup, drive_mod, compare, (long long)reward_at,
               (unsigned long long)gpu_total,
               compare ? (long long)cpu_total : -1LL, spike_match,
               (unsigned long long)mism_ticks, first_mism, max_tick_diff,
               (unsigned long long)atomic_mism, first_atomic, max_dv, dv_nz,
               crc_w, crc_t, gpu_wall * 1000.0,
               gpu_wall > 0.0 ? (double)ticks / gpu_wall : 0.0,
               prof.psp_s * 1000.0, prof.lif_s * 1000.0,
               prof.d2h_s * 1000.0, prof.h2d_s * 1000.0,
               dev_s > 0.0 ? (double)ticks / dev_s : 0.0,
               ngpu_max_kernel_ms(g), (unsigned long long)st.device_bytes,
               st.compile_ms, st.upload_ms, first_tick_ms);
    }

    ngpu_destroy(g);
    ndyn_free(&cpu);
    free(syn_cpu);
    free(ext);
    free(gpu_v);
    neuro_io_close(&m);
    return 0;

fail:
    ngpu_destroy(g);
    ndyn_free(&cpu);
    free(syn_cpu);
    free(ext);
    free(gpu_v);
    neuro_io_close(&m);
    return 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "probe") == 0)
        return cmd_probe(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "verify-copy") == 0)
        return cmd_verify_copy(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "run") == 0)
        return cmd_run(argc, argv);
    fprintf(stderr, "usage: bench_gpu probe|verify-copy|run ...\n");
    return 2;
}
