/* M7.4 统一 CLI：build / train / checkpoint / play / restore / run。
 *
 * 编排层：所有数值来自既有库（neuro_b3_* / neuro_mem / neuro_decode / neuro_io），
 * 自身只做参数解析、只读 play 打分与 health 行写出。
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
#include "neuro_health.h"
#include "neuro_b3_state.h"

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

static uint64_t file_size_u64(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long n = ftell(f);
    fclose(f);
    return n < 0 ? 0ull : (uint64_t)n;
}

static int exit_for(int rc) {
    switch (rc) {
    case NEURO_OK:                 return 0;
    case NEURO_E_BAD_ARG:          return 2;
    case NEURO_E_IO:
    case NEURO_E_TRUNCATED:
    case NEURO_E_READ_ONLY:        return 3;
    case NEURO_E_BAD_BLOCK:
    case NEURO_E_CRC:
    case NEURO_E_UNSUPPORTED:
    case NEURO_E_STATE_MISMATCH:
    case NEURO_E_STATE_CORRUPT:
    case NEURO_E_DELTA_FORMAT:
    case NEURO_E_DELTA_MISMATCH:
    case NEURO_E_CHECKPOINT:       return 4;
    default:                       return 5;
    }
}

static void usage(FILE *out) {
    fprintf(out,
        "usage: neuro_run <command> [args]\n"
        "  build      <container> --seed N [--health H]\n"
        "  train      <container> --seed N [--at online|slept]\n"
        "             [--ckpt C --state S] [--health H]\n"
        "  checkpoint <container> --seed N --at online|slept\n"
        "             --out C --state S [--health H]\n"
        "  play       <container> [--health H]\n"
        "  restore    <ckpt_container> <state> <work_container>\n"
        "             [--state-out R] [--health H]\n"
        "  run        <container> --seed N [--at online|slept]\n"
        "             [--ckpt C --state S] [--health H]\n"
        "  stats      <container> [--state S] [--health H]\n"
        "exit: 0 ok, 2 usage, 3 open/io, 4 stage/format, 5 internal\n");
}

static const char *arg_value(int argc, char **argv, const char *key) {
    for (int i = 0; i < argc - 1; i++)
        if (strcmp(argv[i], key) == 0) return argv[i + 1];
    return NULL;
}

/* 校验 start..argc-1 只含允许的 --选项 且每个都有值。返回 0 或 2。 */
static int check_opts(int argc, char **argv, int start, const char *const *allowed,
                      int n_allowed, const char **bad) {
    for (int i = start; i < argc; i++) {
        if (strncmp(argv[i], "--", 2) != 0) { *bad = argv[i]; return 2; }
        int found = 0;
        for (int k = 0; k < n_allowed; k++)
            if (strcmp(argv[i], allowed[k]) == 0) { found = 1; break; }
        if (!found || i + 1 >= argc) { *bad = argv[i]; return 2; }
        i++;
    }
    return 0;
}

static void health_fill_metric(NeuroHealth *h, const NeuroB3Metrics *m) {
    h->stage = m->stage;
    h->n_pairs = m->n_pairs;
    h->before = m->before;
    h->after = m->after;
    h->ece_after = m->ece_after;
    h->temp_after = m->temp_after;
    h->clean_after = m->clean_after;
    h->clean_inter = m->clean_inter;
    h->noisy_inter = m->noisy_inter;
    h->writes = m->writes_total;
    h->crc_weight = m->crc_weight;
    h->container_bytes = m->container_bytes;
}

static void health_defaults(NeuroHealth *h) {
    memset(h, 0, sizeof(*h));
    h->before = -1.0;
    h->after = -1.0;
    h->ece_after = -1.0;
    h->clean_after = -1.0;
    h->clean_inter = -1.0;
    h->noisy_inter = -1.0;
    h->play_acc = -1.0;
}

/* 返回 health 写盘状态；未给 --health 时视为成功。 */
static int health_emit(const char *path, const NeuroHealth *h) {
    if (!path) return NEURO_OK;
    int rc = neuro_health_append(path, h, NULL);
    if (rc != NEURO_OK)
        fprintf(stderr, "neuro_run: health append failed: %s (%d)\n",
                neuro_io_strerror(rc), rc);
    return rc;
}

typedef struct {
    double   acc;
    uint32_t stage;
    uint32_t dstage;
    uint32_t idf_applied;
    int      readonly;
    uint32_t crc_w;
    uint64_t bytes;
} PlayInfo;

static int play_container(const char *path, PlayInfo *pi) {
    memset(pi, 0, sizeof(*pi));
    NeuroMapped map;
    int rc = neuro_io_open(path, &map, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) return rc;
    pi->readonly = neuro_io_mapping_is_read_only(&map);
    pi->bytes = map.size;
    const NeuroBlockEntry *e = neuro_io_block(&map, NEURO_BLOCK_WEIGHT);
    pi->crc_w = e ? e->crc32 : 0;

    uint64_t bytes = 0;
    const void *b6 = neuro_io_block_data(&map, NEURO_BLOCK_MEMORY_SLOTS, &bytes);
    const uint32_t *labels = NULL;
    const float *codes = NULL;
    uint32_t st6 = 0;
    rc = b6 ? neuro_mem_load(b6, bytes, NEURO_B3_N_PAIRS, NEURO_B3_E_NEU,
                             NEURO_B3_T_STEPS, &labels, &codes, &st6)
            : NEURO_E_BAD_BLOCK;
    if (rc != NEURO_OK) { neuro_io_close(&map); return rc; }
    pi->stage = st6;

    const void *b7 = neuro_io_block_data(&map, NEURO_BLOCK_DECODER_STATE, &bytes);
    const float *idf = NULL;
    const float *rows = NULL;
    float temp = 0.0f, ece = 0.0f;
    uint32_t ds = 0, ia = 0;
    rc = b7 ? neuro_dec_load(b7, bytes, NEURO_B3_E_NEU, NEURO_B3_N_LAB,
                             &idf, &rows, &temp, &ece, &ds, &ia)
            : NEURO_E_BAD_BLOCK;
    if (rc != NEURO_OK) { neuro_io_close(&map); return rc; }
    (void)idf;
    pi->dstage = ds;
    pi->idf_applied = ia;
    if (ds != NEURO_B3_STAGE_DONE) { neuro_io_close(&map); return NEURO_E_UNSUPPORTED; }

    double score[NEURO_B3_N_LAB];
    uint32_t correct = 0;
    for (uint32_t q = 0; q < NEURO_B3_N_PAIRS; q++) {
        const float *code = codes + (size_t)q * NEURO_B3_E_NEU;
        if (neuro_dec_score(rows, NEURO_B3_N_LAB, NEURO_B3_E_NEU, code,
                            score) != 0) {
            neuro_io_close(&map);
            return NEURO_E_BAD_BLOCK;
        }
        if ((uint32_t)neuro_dec_argmax(score, NEURO_B3_N_LAB) == labels[q])
            correct++;
    }
    pi->acc = (double)correct / (double)NEURO_B3_N_PAIRS;
    neuro_io_close(&map);
    return NEURO_OK;
}

/* ---------------------------------------------------------------- commands */

static int cmd_build(int argc, char **argv) {
    static const char *const allowed[] = { "--seed", "--health" };
    const char *bad = NULL;
    if (argc < 3) { usage(stderr); return 2; }
    if (check_opts(argc, argv, 3, allowed, 2, &bad)) {
        fprintf(stderr, "neuro_run: bad option/argument: %s\n", bad);
        return 2;
    }
    const char *sv = arg_value(argc, argv, "--seed");
    if (!sv) { fprintf(stderr, "neuro_run: build requires --seed\n"); return 2; }
    const char *hp = arg_value(argc, argv, "--health");
    uint64_t seed = strtoull(sv, NULL, 10);

    NeuroHealth h;
    health_defaults(&h);
    h.cmd = "build";
    h.seed = seed;
    h.n_pairs = NEURO_B3_N_PAIRS;
    double t0 = now_sec();
    int rc = neuro_b3_build_container(argv[2], seed);
    h.wall_ms = (now_sec() - t0) * 1000.0;
    h.rss_peak_mb = rss_peak_mb();
    h.exit_code = exit_for(rc);
    h.ok = (rc == NEURO_OK);
    h.container_bytes = file_size_u64(argv[2]);
    if (rc != NEURO_OK) {
        h.note = neuro_io_strerror(rc);
        health_emit(hp, &h);
        fprintf(stderr, "neuro_run: build failed: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        return h.exit_code;
    }
    int hr = health_emit(hp, &h);
    printf("BUILD ok seed=%llu bytes=%llu\n", (unsigned long long)seed,
           (unsigned long long)h.container_bytes);
    return hr == NEURO_OK ? 0 : 3;
}

static int run_train(const char *path, uint64_t seed, const char *at,
                     const char *ckpt, const char *state, const char *cmd,
                     const char *hp) {
    uint32_t stage = 0;
    if (at) {
        if (strcmp(at, "online") == 0) stage = NEURO_B3_STAGE_ONLINE;
        else if (strcmp(at, "slept") == 0) stage = NEURO_B3_STAGE_SLEPT;
        else { fprintf(stderr, "neuro_run: --at must be online|slept\n"); return 2; }
        if (!ckpt || !state) {
            fprintf(stderr, "neuro_run: --at requires --ckpt and --state\n");
            return 2;
        }
    }

    NeuroHealth h;
    health_defaults(&h);
    h.cmd = cmd;
    h.seed = seed;
    h.ckpt = ckpt;
    h.state = state;

    NeuroB3Metrics m;
    double t0 = now_sec();
    int rc = at ? neuro_b3_run_ckpt(path, ckpt, state, NULL, stage, &m)
                : neuro_b3_run(path, NULL, 0, &m);
    h.wall_ms = (now_sec() - t0) * 1000.0;
    h.rss_peak_mb = rss_peak_mb();
    h.exit_code = exit_for(rc);
    h.ok = (rc == NEURO_OK);
    if (rc == NEURO_OK) health_fill_metric(&h, &m);

    int hr = health_emit(hp, &h);
    if (rc != NEURO_OK) {
        fprintf(stderr, "neuro_run: %s failed: %s (%d)\n", cmd,
                neuro_io_strerror(rc), rc);
        return h.exit_code;
    }
    printf("TRAIN ok stage=%u after=%.6f clean_after=%.6f writes=%u\n",
           m.stage, m.after, m.clean_after, m.writes_total);
    return hr == NEURO_OK ? 0 : 3;
}

static int cmd_train(int argc, char **argv) {
    static const char *const allowed[] = { "--seed", "--at", "--ckpt",
                                           "--state", "--health" };
    const char *bad = NULL;
    if (argc < 3) { usage(stderr); return 2; }
    if (check_opts(argc, argv, 3, allowed, 5, &bad)) {
        fprintf(stderr, "neuro_run: bad option/argument: %s\n", bad);
        return 2;
    }
    const char *sv = arg_value(argc, argv, "--seed");
    if (!sv) { fprintf(stderr, "neuro_run: train requires --seed\n"); return 2; }
    return run_train(argv[2], strtoull(sv, NULL, 10),
                     arg_value(argc, argv, "--at"),
                     arg_value(argc, argv, "--ckpt"),
                     arg_value(argc, argv, "--state"), "train",
                     arg_value(argc, argv, "--health"));
}

static int cmd_checkpoint(int argc, char **argv) {
    static const char *const allowed[] = { "--seed", "--at", "--out",
                                           "--state", "--health" };
    const char *bad = NULL;
    if (argc < 3) { usage(stderr); return 2; }
    if (check_opts(argc, argv, 3, allowed, 5, &bad)) {
        fprintf(stderr, "neuro_run: bad option/argument: %s\n", bad);
        return 2;
    }
    const char *sv = arg_value(argc, argv, "--seed");
    const char *at = arg_value(argc, argv, "--at");
    const char *out = arg_value(argc, argv, "--out");
    const char *state = arg_value(argc, argv, "--state");
    if (!sv || !at || !out || !state) {
        fprintf(stderr, "neuro_run: checkpoint requires --seed --at --out --state\n");
        return 2;
    }
    return run_train(argv[2], strtoull(sv, NULL, 10), at, out, state,
                     "checkpoint", arg_value(argc, argv, "--health"));
}

static int cmd_play(int argc, char **argv) {
    static const char *const allowed[] = { "--health" };
    const char *bad = NULL;
    if (argc < 3) { usage(stderr); return 2; }
    if (check_opts(argc, argv, 3, allowed, 1, &bad)) {
        fprintf(stderr, "neuro_run: bad option/argument: %s\n", bad);
        return 2;
    }
    NeuroHealth h;
    health_defaults(&h);
    h.cmd = "play";
    h.n_pairs = NEURO_B3_N_PAIRS;

    PlayInfo pi;
    double t0 = now_sec();
    int rc = play_container(argv[2], &pi);
    h.wall_ms = (now_sec() - t0) * 1000.0;
    h.rss_peak_mb = rss_peak_mb();
    h.stage = pi.dstage;
    h.readonly = pi.readonly;
    h.crc_weight = pi.crc_w;
    h.container_bytes = pi.bytes;
    h.exit_code = exit_for(rc);
    h.ok = (rc == NEURO_OK);
    if (rc == NEURO_OK) h.play_acc = pi.acc;
    else if (rc == NEURO_E_UNSUPPORTED) h.note = "not_done";

    int hr = health_emit(arg_value(argc, argv, "--health"), &h);
    if (rc != NEURO_OK) {
        fprintf(stderr, "neuro_run: play failed: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        return h.exit_code;
    }
    printf("PLAY ok acc=%.6f stage=%u readonly=%d\n", pi.acc, pi.dstage,
           pi.readonly);
    return hr == NEURO_OK ? 0 : 3;
}

static int cmd_restore(int argc, char **argv) {
    static const char *const allowed[] = { "--state-out", "--health" };
    const char *bad = NULL;
    if (argc < 5) { usage(stderr); return 2; }
    if (check_opts(argc, argv, 5, allowed, 2, &bad)) {
        fprintf(stderr, "neuro_run: bad option/argument: %s\n", bad);
        return 2;
    }
    const char *state_out = arg_value(argc, argv, "--state-out");
    const char *hp = arg_value(argc, argv, "--health");

    NeuroHealth h;
    health_defaults(&h);
    h.cmd = "restore";
    h.n_pairs = NEURO_B3_N_PAIRS;
    h.ckpt = argv[2];
    h.state = argv[3];

    double t0 = now_sec();
    int rc = neuro_checkpoint_restore(argv[2], argv[4]);
    NeuroB3Metrics m;
    if (rc == NEURO_OK)
        rc = neuro_b3_resume_state(argv[4], argv[3], state_out, &m);
    h.wall_ms = (now_sec() - t0) * 1000.0;
    h.rss_peak_mb = rss_peak_mb();
    h.exit_code = exit_for(rc);
    h.ok = (rc == NEURO_OK);
    if (rc == NEURO_OK) health_fill_metric(&h, &m);

    int hr = health_emit(hp, &h);
    if (rc != NEURO_OK) {
        fprintf(stderr, "neuro_run: restore failed: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        return h.exit_code;
    }
    printf("RESTORE ok stage=%u after=%.6f\n", m.stage, m.after);
    return hr == NEURO_OK ? 0 : 3;
}

/* build -> train -> play，一条命令完成 B3 小规模复算。 */
static int cmd_run(int argc, char **argv) {
    static const char *const allowed[] = { "--seed", "--at", "--ckpt",
                                           "--state", "--health" };
    const char *bad = NULL;
    if (argc < 3) { usage(stderr); return 2; }
    if (check_opts(argc, argv, 3, allowed, 5, &bad)) {
        fprintf(stderr, "neuro_run: bad option/argument: %s\n", bad);
        return 2;
    }
    const char *sv = arg_value(argc, argv, "--seed");
    if (!sv) { fprintf(stderr, "neuro_run: run requires --seed\n"); return 2; }
    const char *path = argv[2];
    const char *at = arg_value(argc, argv, "--at");
    const char *ckpt = arg_value(argc, argv, "--ckpt");
    const char *state = arg_value(argc, argv, "--state");
    const char *hp = arg_value(argc, argv, "--health");
    uint64_t seed = strtoull(sv, NULL, 10);

    uint32_t at_stage = 0;
    if (at) {
        if (strcmp(at, "online") == 0) at_stage = NEURO_B3_STAGE_ONLINE;
        else if (strcmp(at, "slept") == 0) at_stage = NEURO_B3_STAGE_SLEPT;
        else { fprintf(stderr, "neuro_run: --at must be online|slept\n"); return 2; }
        if (!ckpt || !state) {
            fprintf(stderr, "neuro_run: --at requires --ckpt and --state\n");
            return 2;
        }
    }

    int rc_all = 0;
    double t_all = now_sec();

    /* build */
    NeuroHealth hb;
    health_defaults(&hb);
    hb.cmd = "build";
    hb.seed = seed;
    hb.n_pairs = NEURO_B3_N_PAIRS;
    double t0 = now_sec();
    int rc = neuro_b3_build_container(path, seed);
    hb.wall_ms = (now_sec() - t0) * 1000.0;
    hb.container_bytes = file_size_u64(path);
    hb.exit_code = exit_for(rc);
    hb.ok = (rc == NEURO_OK);
    if (rc != NEURO_OK) hb.note = neuro_io_strerror(rc);
    health_emit(hp, &hb);
    if (rc != NEURO_OK) rc_all = rc;

    /* train */
    NeuroB3Metrics m;
    memset(&m, 0, sizeof(m));
    if (rc_all == NEURO_OK) {
        NeuroHealth ht;
        health_defaults(&ht);
        ht.cmd = "train";
        ht.seed = seed;
        ht.ckpt = ckpt;
        ht.state = state;
        t0 = now_sec();
        rc = at ? neuro_b3_run_ckpt(path, ckpt, state, NULL, at_stage, &m)
                : neuro_b3_run(path, NULL, 0, &m);
        ht.wall_ms = (now_sec() - t0) * 1000.0;
        ht.rss_peak_mb = rss_peak_mb();
        ht.exit_code = exit_for(rc);
        ht.ok = (rc == NEURO_OK);
        if (rc == NEURO_OK) health_fill_metric(&ht, &m);
        else ht.note = neuro_io_strerror(rc);
        health_emit(hp, &ht);
        if (rc != NEURO_OK) rc_all = rc;
    }

    /* play */
    PlayInfo pi;
    memset(&pi, 0, sizeof(pi));
    if (rc_all == NEURO_OK) {
        NeuroHealth hpl;
        health_defaults(&hpl);
        hpl.cmd = "play";
        hpl.seed = seed;
        hpl.n_pairs = NEURO_B3_N_PAIRS;
        t0 = now_sec();
        rc = play_container(path, &pi);
        hpl.wall_ms = (now_sec() - t0) * 1000.0;
        hpl.rss_peak_mb = rss_peak_mb();
        hpl.stage = pi.dstage;
        hpl.readonly = pi.readonly;
        hpl.crc_weight = pi.crc_w;
        hpl.container_bytes = pi.bytes;
        hpl.exit_code = exit_for(rc);
        hpl.ok = (rc == NEURO_OK);
        if (rc == NEURO_OK) hpl.play_acc = pi.acc;
        else if (rc == NEURO_E_UNSUPPORTED) hpl.note = "not_done";
        health_emit(hp, &hpl);
        if (rc != NEURO_OK) rc_all = rc;
    }

    /* summary */
    NeuroHealth hs;
    health_defaults(&hs);
    hs.cmd = "run";
    hs.seed = seed;
    hs.ckpt = ckpt;
    hs.state = state;
    hs.n_pairs = NEURO_B3_N_PAIRS;
    hs.wall_ms = (now_sec() - t_all) * 1000.0;
    hs.rss_peak_mb = rss_peak_mb();
    hs.exit_code = exit_for(rc_all);
    hs.ok = (rc_all == NEURO_OK);
    if (rc_all == NEURO_OK) {
        health_fill_metric(&hs, &m);
        hs.play_acc = pi.acc;
        hs.readonly = pi.readonly;
        hs.container_bytes = file_size_u64(path);
    } else {
        hs.note = neuro_io_strerror(rc_all);
        hs.container_bytes = file_size_u64(path);
    }
    int hr = health_emit(hp, &hs);

    if (rc_all != NEURO_OK) {
        fprintf(stderr, "neuro_run: run failed: %s (%d)\n",
                neuro_io_strerror(rc_all), rc_all);
        return hs.exit_code;
    }
    printf("RUN ok seed=%llu after=%.6f clean_after=%.6f play_acc=%.6f\n",
           (unsigned long long)seed, m.after, m.clean_after, pi.acc);
    return hr == NEURO_OK ? 0 : 3;
}

/* M9.5：只读统计，输出 neuro.health.v2 单行。 */
static int cmd_stats(int argc, char **argv) {
    static const char *const allowed[] = { "--state", "--health" };
    const char *bad = NULL;
    if (argc < 3) { usage(stderr); return 2; }
    if (check_opts(argc, argv, 3, allowed, 2, &bad)) {
        fprintf(stderr, "neuro_run: bad option/argument: %s\n", bad);
        return 2;
    }

    double t0 = now_sec();
    NeuroMapped map;
    int rc = neuro_io_open(argv[2], &map, NEURO_MIN_RUNNER_VERSION,
                           NEURO_IO_VERIFY_CRC);
    if (rc != NEURO_OK) {
        fprintf(stderr, "neuro_run: stats open failed: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        return 1;
    }
    const NeuroBlockEntry *e = neuro_io_block(&map, NEURO_BLOCK_WEIGHT);
    uint64_t bytes = 0;
    const void *data = e ? neuro_io_block_data(&map, NEURO_BLOCK_WEIGHT, &bytes) : NULL;
    NeuroWeightStats ws;
    rc = (e && data) ? neuro_weight_stats((const SynapseHot *)data, e->count, &ws)
                     : NEURO_E_BAD_BLOCK;
    if (rc != NEURO_OK) {
        neuro_io_close(&map);
        fprintf(stderr, "neuro_run: stats failed: %s (%d)\n",
                neuro_io_strerror(rc), rc);
        return 1;
    }

    uint32_t stage = 255;
    const char *sp = arg_value(argc, argv, "--state");
    if (sp) {
        NeuroB3State s;
        if (neuro_b3_state_read(sp, &s) == NEURO_OK) stage = s.stage;
    }

    NeuroHealthV2 h;
    memset(&h, 0, sizeof(h));
    h.op = "stats";
    h.ok = 1;
    h.path = argv[2];
    h.stage = stage;
    h.readonly = neuro_io_mapping_is_read_only(&map);
    h.container_bytes = map.size;
    h.crc_weight = e->crc32;
    h.synapses = e->count;
    h.w_mean = ws.mean;
    h.w_sd = ws.sd;
    h.w_min = ws.min;
    h.w_max = ws.max;
    h.elapsed_ms = (now_sec() - t0) * 1000.0;
    h.rss_peak_mb = rss_peak_mb();
    neuro_io_close(&map);

    uint32_t seq = 1;
    const char *hp = arg_value(argc, argv, "--health");
    if (hp) {
        int hr = neuro_health_append_v2(hp, &h, &seq);
        if (hr != NEURO_OK) {
            fprintf(stderr, "neuro_run: health append failed: %s (%d)\n",
                    neuro_io_strerror(hr), hr);
            return 3;
        }
    }
    char line[1024];
    rc = neuro_health_line_v2(&h, seq, line, sizeof(line));
    if (rc != NEURO_OK) return 3;
    printf("%s\n", line);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(stderr); return 2; }
    const char *cmd = argv[1];
    if (strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0) {
        usage(stderr);
        return 2;
    }
    if (strcmp(cmd, "build") == 0)      return cmd_build(argc, argv);
    if (strcmp(cmd, "train") == 0)      return cmd_train(argc, argv);
    if (strcmp(cmd, "checkpoint") == 0) return cmd_checkpoint(argc, argv);
    if (strcmp(cmd, "play") == 0)       return cmd_play(argc, argv);
    if (strcmp(cmd, "restore") == 0)    return cmd_restore(argc, argv);
    if (strcmp(cmd, "run") == 0)        return cmd_run(argc, argv);
    if (strcmp(cmd, "stats") == 0)      return cmd_stats(argc, argv);
    fprintf(stderr, "neuro_run: unknown command: %s\n", cmd);
    usage(stderr);
    return 2;
}
