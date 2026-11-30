#include "neuro_b3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "container_neuro.h"
#include "neuro_io.h"
#include "neuro_types.h"
#include "seed_bundle.h"
#include "config_digest.h"
#include "neuro_mem.h"
#include "neuro_decode.h"
#include "neuro_sleep.h"
#include "neuro_prim.h"
#include "neuro_b3_state.h"

/* ----------------------------------------------------------- frozen config */
#define D_IN      16384u
#define K_IN      32u
#define N_CTX     3u
#define N_LAB     10u
#define E_NEU     8192u
#define I_NEU     1024u
#define FAN_IN    512u
#define FAN_EI    64u
#define T_STEPS   40u
#define DECAY     0.90f
#define INH_GAIN  20.0f
#define REF_ACTIVE 64.0f
#define N_UTT     334u
#define N_PAIRS   1002u
#define BIND_SHIFT 37u
#define K_WTA     410u
#define ONLINE_ROUNDS     1000u
#define CALIB_TRIALS      600u
#define HOLD_TRIALS       200u
#define REPLAY_ROUNDS     6u
#define REFRESH_ROUNDS    3u
#define INTERFERENCE_ROUNDS 500u

/* M7.2 ABI 守卫：公共头里的冻结常量必须与内部宏一致。 */
_Static_assert(D_IN == NEURO_B3_D_IN, "NEURO_B3_D_IN drift");
_Static_assert(E_NEU == NEURO_B3_E_NEU, "NEURO_B3_E_NEU drift");
_Static_assert(N_PAIRS == NEURO_B3_N_PAIRS, "NEURO_B3_N_PAIRS drift");
_Static_assert(T_STEPS == NEURO_B3_T_STEPS, "NEURO_B3_T_STEPS drift");
_Static_assert(K_WTA == NEURO_B3_K_WTA, "NEURO_B3_K_WTA drift");
_Static_assert(N_LAB == NEURO_B3_N_LAB, "NEURO_B3_N_LAB drift");

/* M7.3 侧车只服务这一固定配置。 */
_Static_assert(N_PAIRS == NEURO_B3_STATE_N_PAIRS, "state n_pairs drift");
_Static_assert(E_NEU == NEURO_B3_STATE_N_UNITS, "state n_units drift");
_Static_assert(N_LAB == NEURO_B3_STATE_N_LAB, "state n_lab drift");
_Static_assert(T_STEPS == NEURO_B3_STATE_T_STEPS, "state t_steps drift");

/* PDc 只读旁路：公共头里的冻结常量必须与内部宏一致。 */
_Static_assert(N_LAB == NEURO_B3_PDC_N_LAB, "pdc n_lab drift");
_Static_assert(E_NEU == NEURO_B3_PDC_E_NEU, "pdc e_neu drift");
_Static_assert(T_STEPS == NEURO_B3_PDC_T_DEC, "pdc T_dec drift");
_Static_assert(N_LAB * E_NEU == NEURO_B3_PDC_TABLE_COUNT, "pdc table drift");

uint32_t neuro_b3_abi_version(void) { return NEURO_B3_ABI_VERSION; }

/* PDc 旁路以弱符号接入：默认运行体（M7.1/M7.2/M7.3 链接）不依赖
 * neuro_b3_pdc.c；只有显式链接该模块的构建（tests/pdc_b3.c 的 E2E 模式、
 * build_pdc_b3.ps1）才使 shadow=1 可用。shadow=0 路径不受影响。 */
#pragma weak neuro_b3_pdc_build_table
#pragma weak neuro_b3_pdc_counts_from_rates
#pragma weak neuro_b3_pdc_decode

/* 与 neuro_pdc_rt_argmax 同语义（严格大于才替换，平局取最小下标），
 * 避免默认运行体引入 neuro_pdc.c 的链接依赖。 */
static int b3_pdc_argmax(const float *p, uint32_t n) {
    if (!p || n == 0u) return -1;
    uint32_t best = 0;
    for (uint32_t c = 1; c < n; c++)
        if (p[c] > p[best]) best = c;
    return (int)best;
}

#define IDX_INPUT 0u
#define IDX_E     16384u
#define IDX_I     24576u
#define IDX_LAB   25600u

#define N_SYN_IN_E  (E_NEU * FAN_IN)
#define N_SYN_E_I   (I_NEU * FAN_EI)
#define N_SYN_I_E   (I_NEU)
#define N_SYN_E_OUT (N_LAB * E_NEU)
#define N_SYN       (N_SYN_IN_E + N_SYN_E_I + N_SYN_I_E + N_SYN_E_OUT)

#define OFF_E_I   ((uint64_t)N_SYN_IN_E)
#define OFF_I_E   ((uint64_t)(N_SYN_IN_E + N_SYN_E_I))
#define OFF_E_OUT ((uint64_t)(N_SYN_IN_E + N_SYN_E_I + N_SYN_I_E))

typedef struct {
    uint32_t *off;
    uint32_t *post;
    float    *w;
} B3Csr;

typedef struct {
    NeuroMapped    map;
    NeuroSeedBundle seedb;
    uint64_t st_structure, st_weight, st_noise, st_eval;

    uint8_t *utt;      /* N_UTT * D_IN */
    uint8_t *ctx;      /* N_CTX * D_IN */
    uint8_t *cues;     /* N_PAIRS * D_IN */

    B3Csr csr_in;      /* input -> E */
    B3Csr csr_ei;      /* E -> I */

    float *theta_e;    /* E_NEU */
    float  theta_i;

    float *w;          /* N_LAB * E_NEU */
    float *idf;        /* E_NEU */

    /* scratch */
    uint8_t  *x;
    float *cur, *v, *vi, *ci, *counts, *a;
    uint32_t *act;     /* active inputs, cap D_IN */
    uint32_t *act_e;   /* active E units, cap E_NEU */

    double  *eval_scores;   /* CALIB_TRIALS * N_LAB */
    uint8_t *eval_correct;  /* CALIB_TRIALS */

    /* PDc 只读旁路（默认关闭；仅 neuro_b3_run_pdc_shadow 打开）。 */
    uint32_t pdc_shadow;
    NeuroPdcNeuron *pdc_table;  /* N_LAB * E_NEU */
    uint32_t *pdc_counts;       /* E_NEU */
    float    *pdc_conf;         /* 5 * CALIB_TRIALS（仅 calib 槽位使用） */
    uint8_t  *pdc_ok;           /* 5 * CALIB_TRIALS */
    NeuroB3PdcMetrics pdc_m;
} NeuroB3;

/* ------------------------------------------------------------- utilities */

static int cmp_float_asc(const void *pa, const void *pb) {
    float a = *(const float *)pa, b = *(const float *)pb;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

static float quantile_sorted(const float *s, uint32_t n, double q) {
    if (!s || n == 0) return 0.0f;
    double pos = q * (double)(n - 1);
    uint32_t lo = (uint32_t)pos;
    if (lo + 1 >= n) return s[n - 1];
    double frac = pos - (double)lo;
    return (float)((double)s[lo] * (1.0 - frac) + (double)s[lo + 1] * frac);
}

static void sort_small(float *v, uint32_t n) {
    for (uint32_t i = 1; i < n; i++) {
        float cur = v[i];
        uint32_t j = i;
        while (j > 0 && v[j - 1] > cur) { v[j] = v[j - 1]; j--; }
        v[j] = cur;
    }
}

static int b3_cfg_digest(uint8_t out[8]) {
    NeuroConfigDigest c;
    neuro_cfg_init(&c);
    neuro_cfg_add_uint(&c, "b3.version", 1);
    neuro_cfg_add_uint(&c, "b3.d_in", D_IN);
    neuro_cfg_add_uint(&c, "b3.k_in", K_IN);
    neuro_cfg_add_uint(&c, "b3.n_ctx", N_CTX);
    neuro_cfg_add_uint(&c, "b3.n_lab", N_LAB);
    neuro_cfg_add_uint(&c, "b3.e", E_NEU);
    neuro_cfg_add_uint(&c, "b3.i", I_NEU);
    neuro_cfg_add_uint(&c, "b3.fan_in", FAN_IN);
    neuro_cfg_add_uint(&c, "b3.fan_ei", FAN_EI);
    neuro_cfg_add_uint(&c, "b3.t_steps", T_STEPS);
    neuro_cfg_add_real(&c, "b3.decay", 0.9);
    neuro_cfg_add_real(&c, "b3.inh_gain", 20.0);
    neuro_cfg_add_uint(&c, "b3.k_wta", K_WTA);
    neuro_cfg_add_str(&c, "b3.code", "rate");
    neuro_cfg_add_real(&c, "b3.gamma", 1.0);
    neuro_cfg_add_uint(&c, "b3.gain_norm", 1);
    neuro_cfg_add_uint(&c, "b3.unit_theta", 1);
    neuro_cfg_add_uint(&c, "b3.replay_rounds", REPLAY_ROUNDS);
    neuro_cfg_add_uint(&c, "b3.refresh_rounds", REFRESH_ROUNDS);
    neuro_cfg_add_uint(&c, "b3.readout_idf", 1);
    neuro_cfg_add_uint(&c, "b3.calib_trials", CALIB_TRIALS);
    neuro_cfg_add_uint(&c, "b3.n_pairs", N_PAIRS);
    neuro_cfg_add_str(&c, "b3.rng", "splitmix64");
    neuro_cfg_add_str(&c, "b3.impl", "c11");
    if (c.error) return NEURO_E_BAD_ARG;
    return neuro_cfg_final(&c, out) == 0 ? NEURO_OK : NEURO_E_BAD_ARG;
}

/* --------------------------------------------------------- container plan */

static const uint32_t k_block_types[5] = {
    NEURO_BLOCK_METADATA, NEURO_BLOCK_WEIGHT, NEURO_BLOCK_MEMORY_SLOTS,
    NEURO_BLOCK_DECODER_STATE, NEURO_BLOCK_PRIMITIVE_LIBRARY
};

static void b3_layout(uint64_t off[5], uint64_t size[5], uint64_t *total) {
    uint64_t start = (uint64_t)sizeof(NeuroHeader) +
                     5ull * (uint64_t)sizeof(NeuroBlockEntry);
    size[0] = 64ull;
    size[1] = (uint64_t)N_SYN * (uint64_t)sizeof(SynapseHot);
    size[2] = neuro_mem_slots_bytes(N_PAIRS, E_NEU);
    size[3] = neuro_dec_state_bytes(E_NEU, N_LAB);
    size[4] = neuro_prim_bytes();
    off[0] = start;
    for (int i = 1; i < 5; i++) off[i] = off[i - 1] + size[i - 1];
    *total = off[4] + size[4];
}

/* ----------------------------------------------------- synapse group build */

static void csr_free(B3Csr *c) {
    free(c->off); free(c->post); free(c->w);
    c->off = NULL; c->post = NULL; c->w = NULL;
}

/* 生成一组连接（先全部 pre 下标、再全部权重，与参考实现同序），
 * 按 pre 计数排序后写入 dst（可选）并建立 CSR（可选）。
 * verify=1 时只校验 dst 里已有记录，不写。 */
static int b3_make_group(uint64_t *st, uint32_t n_post, uint32_t fan,
                         uint32_t n_pre, float w_scale, float w_bias,
                         SynapseHot *dst, uint64_t dst_base, uint16_t flags,
                         B3Csr *csr, int verify) {
    uint64_t n = (uint64_t)n_post * (uint64_t)fan;
    if (n == 0 || n > 0xFFFFFFFFull) return NEURO_E_BAD_ARG;

    uint32_t *idx = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    float *wts = (float *)malloc((size_t)n * sizeof(float));
    uint32_t *off = (uint32_t *)malloc(((size_t)n_pre + 1) * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc(((size_t)n_pre + 1) * sizeof(uint32_t));
    if (!idx || !wts || !off || !cur) {
        free(idx); free(wts); free(off); free(cur);
        return NEURO_E_IO;
    }
    memset(off, 0, ((size_t)n_pre + 1) * sizeof(uint32_t));

    for (uint64_t i = 0; i < n; i++)
        idx[i] = (uint32_t)(neuro_rng_uniform01(st) * (double)n_pre);
    for (uint64_t i = 0; i < n; i++)
        wts[i] = (float)(neuro_rng_uniform01(st) * (double)w_scale + (double)w_bias);

    for (uint64_t i = 0; i < n; i++) off[idx[i]]++;
    uint32_t acc = 0;
    for (uint32_t p = 0; p < n_pre; p++) { uint32_t c = off[p]; off[p] = acc; acc += c; }
    off[n_pre] = acc;
    memcpy(cur, off, ((size_t)n_pre + 1) * sizeof(uint32_t));

    int rc = NEURO_OK;
    if (csr) {
        csr->off = off;
        csr->post = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        csr->w = (float *)malloc((size_t)n * sizeof(float));
        if (!csr->post || !csr->w) {
            free(idx); free(wts); free(cur); csr_free(csr);
            return NEURO_E_IO;
        }
        off = NULL; /* ownership moved */
    }

    for (uint64_t i = 0; i < n && rc == NEURO_OK; i++) {
        uint32_t pre = idx[i];
        uint32_t pos = cur[pre]++;
        uint32_t post = (uint32_t)(i / fan);
        float wv = wts[i];
        if (csr) { csr->post[pos] = post; csr->w[pos] = wv; }
        if (dst) {
            SynapseHot *s = &dst[dst_base + pos];
            if (verify) {
                if (s->pre != pre || s->post != post || s->w != wv ||
                    s->flags != flags)
                    rc = NEURO_E_STATE_MISMATCH;
            } else {
                memset(s, 0, sizeof(*s));
                s->pre = pre;
                s->post = post;
                s->w = wv;
                s->flags = flags;
            }
        }
    }

    free(idx); free(wts); free(cur); free(off);
    if (rc != NEURO_OK) csr_free(csr);
    return rc;
}

/* --------------------------------------------------------------- building */

static int b3_write_skeleton(const char *path, uint64_t seed,
                             const uint64_t off[5], const uint64_t size[5],
                             uint64_t total) {
    NeuroHeader h;
    memset(&h, 0, sizeof(h));
    static const uint8_t magic[NEURO_MAGIC_SIZE] =
        { 'N', 'E', 'U', 'R', 'O', 0x00, 0x00, 0x01 };
    memcpy(h.magic, magic, NEURO_MAGIC_SIZE);
    h.bom = NEURO_BOM_LE;
    h.float_format = NEURO_FLOAT_IEEE754;
    h.format_version = NEURO_FORMAT_VERSION;
    h.min_runner_version = NEURO_MIN_RUNNER_VERSION;
    h.header_size = (uint16_t)sizeof(NeuroHeader);
    neuro_seed_bundle_init(&h.seed, seed);
    h.index_offset = (uint64_t)sizeof(NeuroHeader);
    h.block_count = 5;

    NeuroBlockEntry ents[5];
    memset(ents, 0, sizeof(ents));
    for (int i = 0; i < 5; i++) {
        ents[i].type = k_block_types[i];
        ents[i].flags = (k_block_types[i] == NEURO_BLOCK_WEIGHT)
                            ? NEURO_BLOCK_FLAG_HOT : 0u;
        ents[i].offset = off[i];
        ents[i].comp_size = size[i];
        ents[i].raw_size = size[i];
        if (k_block_types[i] == NEURO_BLOCK_WEIGHT) {
            ents[i].count = N_SYN;
            ents[i].elem_size = (uint32_t)sizeof(SynapseHot);
        } else if (k_block_types[i] == NEURO_BLOCK_PRIMITIVE_LIBRARY) {
            ents[i].count = NEURO_PRIM_COUNT;
            ents[i].elem_size = (uint32_t)sizeof(NeuroPrimRecord);
        }
        ents[i].crc32 = 0;
    }

    FILE *f = fopen(path, "wb");
    if (!f) return NEURO_E_IO;
    int ok = fwrite(&h, sizeof(h), 1, f) == 1;
    if (ok) ok = fwrite(ents, sizeof(NeuroBlockEntry), 5, f) == 5;
    if (ok) ok = fseek(f, (long)(total - 1ull), SEEK_SET) == 0;
    if (ok) ok = fputc(0, f) != EOF;
    if (fclose(f) != 0) ok = 0;
    return ok ? NEURO_OK : NEURO_E_IO;
}

int neuro_b3_build_container(const char *path, uint64_t master_seed) {
    if (!path) return NEURO_E_BAD_ARG;

    uint64_t off[5], size[5], total;
    b3_layout(off, size, &total);
    int rc = b3_write_skeleton(path, master_seed, off, size, total);
    if (rc != NEURO_OK) return rc;

    NeuroMapped m;
    rc = neuro_io_open(path, &m, NEURO_MIN_RUNNER_VERSION, NEURO_IO_WRITABLE);
    if (rc != NEURO_OK) return rc;

    NeuroSeedBundle sb;
    neuro_seed_bundle_init(&sb, master_seed);
    uint64_t st_weight = sb.weight;

    uint64_t bytes = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&m, NEURO_BLOCK_WEIGHT, &bytes);
    if (!syn || bytes < (uint64_t)N_SYN * sizeof(SynapseHot)) {
        neuro_io_close(&m);
        return NEURO_E_BAD_BLOCK;
    }

    rc = b3_make_group(&st_weight, E_NEU, FAN_IN, D_IN, 1.0f, 0.5f,
                       syn, 0, NEURO_SYN_FROZEN, NULL, 0);
    if (rc == NEURO_OK)
        rc = b3_make_group(&st_weight, I_NEU, FAN_EI, E_NEU,
                           2.0f / (float)FAN_EI, 0.0f,
                           syn, OFF_E_I, NEURO_SYN_FROZEN, NULL, 0);

    if (rc == NEURO_OK) {
        /* I→E：参考实现只用全局均值抑制，这 1024 条为计数占位，不参与计算。 */
        for (uint32_t i = 0; i < I_NEU; i++) {
            SynapseHot *s = &syn[OFF_I_E + i];
            memset(s, 0, sizeof(*s));
            s->pre = IDX_I + i;
            s->post = IDX_E + i * (E_NEU / I_NEU);
            s->w = 1.0f;
            s->flags = NEURO_SYN_FROZEN;
        }
        /* E→out：10 类行，初始 0，唯一可塑组。 */
        for (uint32_t k = 0; k < N_LAB; k++) {
            for (uint32_t j = 0; j < E_NEU; j++) {
                SynapseHot *s = &syn[OFF_E_OUT + (uint64_t)k * E_NEU + j];
                memset(s, 0, sizeof(*s));
                s->pre = IDX_E + j;
                s->post = IDX_LAB + k;
                s->w = 0.0f;
                s->flags = NEURO_SYN_ER_ELIGIBLE;
            }
        }
    }

    if (rc == NEURO_OK) {
        void *b6 = neuro_io_block_mut(&m, NEURO_BLOCK_MEMORY_SLOTS, &bytes);
        void *b7 = neuro_io_block_mut(&m, NEURO_BLOCK_DECODER_STATE, &bytes);
        void *b9 = neuro_io_block_mut(&m, NEURO_BLOCK_PRIMITIVE_LIBRARY, &bytes);
        if (!b6 || !b7 || !b9) rc = NEURO_E_BAD_BLOCK;
        if (rc == NEURO_OK)
            rc = neuro_mem_init_block(b6, size[2], N_PAIRS, E_NEU, T_STEPS, 1);
        if (rc == NEURO_OK)
            rc = neuro_dec_init_block(b7, size[3], E_NEU, N_LAB);
        if (rc == NEURO_OK)
            rc = neuro_prim_write(b9, size[4]);
    }

    if (rc == NEURO_OK) {
        uint8_t dg[8];
        rc = b3_cfg_digest(dg);
        if (rc == NEURO_OK) rc = neuro_io_set_config_digest(&m, dg);
    }
    if (rc == NEURO_OK) rc = neuro_io_refresh_crc(&m);
    if (rc == NEURO_OK) rc = neuro_io_flush(&m);
    neuro_io_close(&m);
    return rc;
}

/* ---------------------------------------------------------------- patterns */

static void b3_make_patterns(uint8_t *out, uint32_t n, uint64_t *st) {
    uint32_t *perm = (uint32_t *)malloc((size_t)D_IN * sizeof(uint32_t));
    if (!perm) return;
    for (uint32_t p = 0; p < n; p++) {
        uint8_t *row = out + (size_t)p * D_IN;
        for (uint32_t i = 0; i < D_IN; i++) perm[i] = i;
        memset(row, 0, D_IN);
        for (uint32_t k = 0; k < K_IN; k++) {
            uint32_t j = k + (uint32_t)(neuro_rng_uniform01(st) *
                                        (double)(D_IN - k));
            if (j >= D_IN) j = D_IN - 1;
            uint32_t t = perm[k]; perm[k] = perm[j]; perm[j] = t;
            row[perm[k]] = 1;
        }
    }
    free(perm);
}

static void b3_make_cues(const uint8_t *utt, const uint8_t *ctx, uint8_t *cues) {
    for (uint32_t u = 0; u < N_UTT; u++) {
        const uint8_t *urow = utt + (size_t)u * D_IN;
        for (uint32_t c = 0; c < N_CTX; c++) {
            const uint8_t *crow = ctx + (size_t)c * D_IN;
            uint8_t *dst = cues + ((size_t)u * N_CTX + c) * D_IN;
            uint32_t sh = (c * BIND_SHIFT) % D_IN;
            for (uint32_t i = 0; i < D_IN; i++) {
                uint32_t src = (i + D_IN - sh) % D_IN;
                dst[i] = (uint8_t)(urow[src] | crow[i]);
            }
        }
    }
}

/* --------------------------------------------------------------- dynamics */

static void b3_input_current(NeuroB3 *net, const uint8_t *x, float *cur) {
    memset(cur, 0, (size_t)E_NEU * sizeof(float));
    uint32_t nact = 0;
    for (uint32_t i = 0; i < D_IN; i++) {
        if (!x[i]) continue;
        net->act[nact++] = i;
        uint32_t s = net->csr_in.off[i], e = net->csr_in.off[i + 1];
        for (uint32_t k = s; k < e; k++)
            cur[net->csr_in.post[k]] += net->csr_in.w[k];
    }
    float f = REF_ACTIVE / (float)(nact ? nact : 1u);
    for (uint32_t j = 0; j < E_NEU; j++) cur[j] *= f;
}

static void b3_dropout(const uint8_t *cue, float keep, uint64_t *st, uint8_t *x) {
    uint32_t nact = 0;
    double kp = (double)keep;
    for (uint32_t i = 0; i < D_IN; i++) {
        double u = neuro_rng_uniform01(st);
        uint8_t k = (u < kp) ? 1u : 0u;
        x[i] = (uint8_t)(cue[i] & k);
        nact += x[i];
    }
    if (nact == 0) {
        uint32_t idx = (uint32_t)(neuro_rng_uniform01(st) * (double)D_IN);
        if (idx >= D_IN) idx = D_IN - 1;
        x[idx] = 1;
    }
}

static void b3_encode(NeuroB3 *net, const uint8_t *x, float *a) {
    b3_input_current(net, x, net->cur);

    float *v = net->v, *vi = net->vi, *ci = net->ci, *counts = net->counts;
    memset(v, 0, (size_t)E_NEU * sizeof(float));
    memset(vi, 0, (size_t)I_NEU * sizeof(float));
    memset(counts, 0, (size_t)E_NEU * sizeof(float));

    float inh = 0.0f;
    for (uint32_t t = 0; t < T_STEPS; t++) {
        uint32_t na = 0;
        for (uint32_t j = 0; j < E_NEU; j++) {
            float vv = DECAY * v[j] + net->cur[j] - inh;
            if (vv > net->theta_e[j]) {
                v[j] = 0.0f;
                counts[j] += 1.0f;
                net->act_e[na++] = j;
            } else {
                v[j] = vv;
            }
        }

        memset(ci, 0, (size_t)I_NEU * sizeof(float));
        for (uint32_t k = 0; k < na; k++) {
            uint32_t e = net->act_e[k];
            uint32_t s = net->csr_ei.off[e], en = net->csr_ei.off[e + 1];
            for (uint32_t q = s; q < en; q++)
                ci[net->csr_ei.post[q]] += net->csr_ei.w[q];
        }

        uint32_t nspi = 0;
        for (uint32_t j = 0; j < I_NEU; j++) {
            float vv = DECAY * vi[j] + ci[j];
            if (vv > net->theta_i) { vi[j] = 0.0f; nspi++; }
            else vi[j] = vv;
        }
        inh = INH_GAIN * (float)nspi / (float)I_NEU;
    }

    const float inv_t = 1.0f / (float)T_STEPS;
    for (uint32_t j = 0; j < E_NEU; j++) a[j] = counts[j] * inv_t;
}

/* ------------------------------------------------------------ calibration */

static int b3_calibrate(NeuroB3 *net) {
    uint32_t refs[16];
    for (uint32_t i = 0; i < 16; i++) {
        refs[i] = (uint32_t)(neuro_rng_uniform01(&net->st_weight) * (double)N_PAIRS);
        if (refs[i] >= N_PAIRS) refs[i] = N_PAIRS - 1;
    }

    float *cur16 = (float *)malloc((size_t)16 * E_NEU * sizeof(float));
    if (!cur16) return NEURO_E_IO;
    for (uint32_t i = 0; i < 16; i++)
        b3_input_current(net, net->cues + (size_t)refs[i] * D_IN,
                         cur16 + (size_t)i * E_NEU);

    /* theta_e：每单元 16 条参考线索 v_inf 的 0.9 分位。 */
    float vals[16];
    for (uint32_t j = 0; j < E_NEU; j++) {
        for (uint32_t i = 0; i < 16; i++)
            vals[i] = cur16[(size_t)i * E_NEU + j] / (1.0f - DECAY);
        sort_small(vals, 16);
        float th = quantile_sorted(vals, 16, 0.90);
        if (th < 1e-3f) th = 1e-3f;
        net->theta_e[j] = th;
    }

    /* theta_i：校准期抑制不回注，只积分 vi 并取 vmax 的 0.9 分位。 */
    float *vmax_all = (float *)malloc((size_t)16 * I_NEU * sizeof(float));
    float *vmax = (float *)malloc((size_t)I_NEU * sizeof(float));
    if (!vmax_all || !vmax) { free(cur16); free(vmax_all); free(vmax); return NEURO_E_IO; }

    for (uint32_t i = 0; i < 16; i++) {
        const float *cur = cur16 + (size_t)i * E_NEU;
        memset(net->v, 0, (size_t)E_NEU * sizeof(float));
        memset(net->vi, 0, (size_t)I_NEU * sizeof(float));
        memset(vmax, 0, (size_t)I_NEU * sizeof(float));
        for (uint32_t t = 0; t < T_STEPS; t++) {
            uint32_t na = 0;
            for (uint32_t j = 0; j < E_NEU; j++) {
                float vv = DECAY * net->v[j] + cur[j];
                if (vv > net->theta_e[j]) { net->v[j] = 0.0f; net->act_e[na++] = j; }
                else net->v[j] = vv;
            }
            memset(net->ci, 0, (size_t)I_NEU * sizeof(float));
            for (uint32_t k = 0; k < na; k++) {
                uint32_t e = net->act_e[k];
                uint32_t s = net->csr_ei.off[e], en = net->csr_ei.off[e + 1];
                for (uint32_t q = s; q < en; q++)
                    net->ci[net->csr_ei.post[q]] += net->csr_ei.w[q];
            }
            for (uint32_t j = 0; j < I_NEU; j++) {
                net->vi[j] = DECAY * net->vi[j] + net->ci[j];
                if (net->vi[j] > vmax[j]) vmax[j] = net->vi[j];
            }
        }
        memcpy(vmax_all + (size_t)i * I_NEU, vmax, (size_t)I_NEU * sizeof(float));
    }

    qsort(vmax_all, (size_t)16 * I_NEU, sizeof(float), cmp_float_asc);
    float thi = quantile_sorted(vmax_all, 16 * I_NEU, 0.90);
    if (thi < 1e-4f) thi = 1e-4f;
    net->theta_i = thi;

    free(cur16); free(vmax_all); free(vmax);
    return NEURO_OK;
}

/* --------------------------------------------------------------- net init */

static int b3_init_net(NeuroB3 *net) {
    int rc;

    uint8_t want[8], got[8];
    memset(got, 0, sizeof(got));
    rc = b3_cfg_digest(want);
    if (rc != NEURO_OK) return rc;
    neuro_io_get_config_digest(&net->map, got);
    if (memcmp(want, got, 8) != 0) return NEURO_E_STATE_MISMATCH;

    net->utt = (uint8_t *)malloc((size_t)N_UTT * D_IN);
    net->ctx = (uint8_t *)malloc((size_t)N_CTX * D_IN);
    net->cues = (uint8_t *)malloc((size_t)N_PAIRS * D_IN);
    if (!net->utt || !net->ctx || !net->cues) return NEURO_E_IO;
    b3_make_patterns(net->utt, N_UTT, &net->st_structure);
    b3_make_patterns(net->ctx, N_CTX, &net->st_structure);
    b3_make_cues(net->utt, net->ctx, net->cues);

    /* 重建连接并与块 3 逐条比对（同时得到 CSR 与校准参考流位置）。 */
    uint64_t bytes = 0;
    const SynapseHot *syn =
        (const SynapseHot *)neuro_io_block_data(&net->map, NEURO_BLOCK_WEIGHT, &bytes);
    if (!syn || bytes < (uint64_t)N_SYN * sizeof(SynapseHot)) return NEURO_E_BAD_BLOCK;

    rc = b3_make_group(&net->st_weight, E_NEU, FAN_IN, D_IN, 1.0f, 0.5f,
                       (SynapseHot *)(void *)syn, 0, NEURO_SYN_FROZEN,
                       &net->csr_in, 1);
    if (rc == NEURO_OK)
        rc = b3_make_group(&net->st_weight, I_NEU, FAN_EI, E_NEU,
                           2.0f / (float)FAN_EI, 0.0f,
                           (SynapseHot *)(void *)syn, OFF_E_I, NEURO_SYN_FROZEN,
                           &net->csr_ei, 1);
    if (rc != NEURO_OK) return rc;

    for (uint32_t i = 0; i < I_NEU; i++) {
        const SynapseHot *s = &syn[OFF_I_E + i];
        if (s->pre != IDX_I + i || s->post != IDX_E + i * (E_NEU / I_NEU) ||
            s->w != 1.0f || s->flags != NEURO_SYN_FROZEN)
            return NEURO_E_STATE_MISMATCH;
    }

    uint64_t b7bytes = 0;
    const void *b7 = neuro_io_block_data(&net->map, NEURO_BLOCK_DECODER_STATE, &b7bytes);
    if (!b7) return NEURO_E_BAD_BLOCK;
    const float *idf = NULL, *rows = NULL;
    float temp = 0.0f, ece = 0.0f;
    uint32_t stage = 0, idf_applied = 0;
    rc = neuro_dec_load(b7, b7bytes, E_NEU, N_LAB, &idf, &rows, &temp, &ece,
                        &stage, &idf_applied);
    if (rc != NEURO_OK) return rc;

    net->w = (float *)malloc((size_t)N_LAB * E_NEU * sizeof(float));
    net->idf = (float *)malloc((size_t)E_NEU * sizeof(float));
    if (!net->w || !net->idf) return NEURO_E_IO;
    memcpy(net->w, rows, (size_t)N_LAB * E_NEU * sizeof(float));
    memcpy(net->idf, idf, (size_t)E_NEU * sizeof(float));

    for (uint32_t k = 0; k < N_LAB; k++) {
        for (uint32_t j = 0; j < E_NEU; j++) {
            const SynapseHot *s = &syn[OFF_E_OUT + (uint64_t)k * E_NEU + j];
            if (s->pre != IDX_E + j || s->post != IDX_LAB + k ||
                s->flags != NEURO_SYN_ER_ELIGIBLE ||
                s->w != net->w[(size_t)k * E_NEU + j])
                return NEURO_E_STATE_MISMATCH;
        }
    }

    net->theta_e = (float *)malloc((size_t)E_NEU * sizeof(float));
    net->x = (uint8_t *)malloc((size_t)D_IN);
    net->cur = (float *)malloc((size_t)E_NEU * sizeof(float));
    net->v = (float *)malloc((size_t)E_NEU * sizeof(float));
    net->vi = (float *)malloc((size_t)I_NEU * sizeof(float));
    net->ci = (float *)malloc((size_t)I_NEU * sizeof(float));
    net->counts = (float *)malloc((size_t)E_NEU * sizeof(float));
    net->a = (float *)malloc((size_t)E_NEU * sizeof(float));
    net->act = (uint32_t *)malloc((size_t)D_IN * sizeof(uint32_t));
    net->act_e = (uint32_t *)malloc((size_t)E_NEU * sizeof(uint32_t));
    net->eval_scores = (double *)malloc((size_t)CALIB_TRIALS * N_LAB * sizeof(double));
    net->eval_correct = (uint8_t *)malloc((size_t)CALIB_TRIALS);
    if (!net->theta_e || !net->x || !net->cur || !net->v || !net->vi ||
        !net->ci || !net->counts || !net->a || !net->act || !net->act_e ||
        !net->eval_scores || !net->eval_correct)
        return NEURO_E_IO;

    return b3_calibrate(net);
}

/* PDc 只读旁路：准备表/计数/槽位缓存（D1/D2 的表内容在每次评估点重建）。
 * 只在 shadow=1 时调用；失败由调用方 b3_free 清理。 */
static int b3_pdc_attach(NeuroB3 *net) {
    /* 弱符号：未链接 neuro_b3_pdc.c 的构建不可启用 shadow。 */
    if (!neuro_b3_pdc_build_table || !neuro_b3_pdc_counts_from_rates ||
        !neuro_b3_pdc_decode)
        return NEURO_E_UNSUPPORTED;

    net->pdc_table = (NeuroPdcNeuron *)malloc(
        (size_t)NEURO_B3_PDC_TABLE_COUNT * sizeof(NeuroPdcNeuron));
    net->pdc_counts = (uint32_t *)malloc((size_t)E_NEU * sizeof(uint32_t));
    net->pdc_conf = (float *)malloc((size_t)5 * CALIB_TRIALS * sizeof(float));
    net->pdc_ok = (uint8_t *)malloc((size_t)5 * CALIB_TRIALS);
    if (!net->pdc_table || !net->pdc_counts || !net->pdc_conf || !net->pdc_ok)
        return NEURO_E_IO;

    net->pdc_m.abi_version = NEURO_B3_PDC_ABI_VERSION;
    net->pdc_m.class_count = N_LAB;
    net->pdc_m.table_count = NEURO_B3_PDC_TABLE_COUNT;
    net->pdc_m.T_dec = T_STEPS;
    return NEURO_OK;
}

static void b3_free(NeuroB3 *net) {
    free(net->utt); free(net->ctx); free(net->cues);
    csr_free(&net->csr_in); csr_free(&net->csr_ei);
    free(net->theta_e); free(net->w); free(net->idf);
    free(net->x); free(net->cur); free(net->v); free(net->vi);
    free(net->ci); free(net->counts); free(net->a);
    free(net->act); free(net->act_e);
    free(net->eval_scores); free(net->eval_correct);
    free(net->pdc_table); free(net->pdc_counts);
    free(net->pdc_conf); free(net->pdc_ok);
    neuro_io_close(&net->map);
    memset(net, 0, sizeof(*net));
}

static int b3_open(NeuroB3 *net, const char *path, int writable) {
    memset(net, 0, sizeof(*net));
    uint32_t flags = NEURO_IO_VERIFY_CRC | (writable ? NEURO_IO_WRITABLE : 0u);
    int rc = neuro_io_open(path, &net->map, NEURO_MIN_RUNNER_VERSION, flags);
    if (rc != NEURO_OK) return rc;
    net->seedb = net->map.header.seed;
    net->st_structure = net->seedb.structure;
    net->st_weight = net->seedb.weight;
    net->st_noise = net->seedb.noise;
    net->st_eval = net->seedb.trial_order;
    return NEURO_OK;
}

/* ---------------------------------------------------------------- online */

static int b3_online(NeuroB3 *net, NeuroB3Metrics *m) {
    uint32_t *visits = (uint32_t *)calloc(N_PAIRS, sizeof(uint32_t));
    uint32_t *errs = (uint32_t *)calloc(N_PAIRS, sizeof(uint32_t));
    if (!visits || !errs) { free(visits); free(errs); return NEURO_E_IO; }

    double score[N_LAB];
    uint32_t writes = 0;
    for (uint32_t r = 0; r < ONLINE_ROUNDS; r++) {
        uint32_t q = (uint32_t)(neuro_rng_uniform01(&net->st_noise) * (double)N_PAIRS);
        if (q >= N_PAIRS) q = N_PAIRS - 1;
        uint32_t target = q % N_LAB;

        b3_dropout(net->cues + (size_t)q * D_IN, 0.5f, &net->st_noise, net->x);
        b3_encode(net, net->x, net->a);

        double n2 = 0.0;
        for (uint32_t j = 0; j < E_NEU; j++) {
            double x = (double)net->a[j];
            n2 += x * x;
        }
        double nrm = sqrt(n2);
        if (nrm < 1e-8) nrm = 1e-8;
        float nrmf = (float)nrm;

        neuro_dec_score(net->w, N_LAB, E_NEU, net->a, score);
        uint32_t pred = (uint32_t)neuro_dec_argmax(score, N_LAB);

        if (pred != target) {
            float nov = (float)(1.0 / (1.0 + (double)visits[q]));
            float negk = (float)(0.5 + (double)errs[q] / (1.0 + (double)errs[q]));
            float *wt = net->w + (size_t)target * E_NEU;
            float *wp = net->w + (size_t)pred * E_NEU;
            for (uint32_t j = 0; j < E_NEU; j++) {
                float an = net->a[j] / nrmf;
                wt[j] += an * nov;
                wp[j] -= an * negk;
            }
            errs[q]++;
            writes++;
        }
        visits[q]++;
    }

    free(visits);
    free(errs);
    m->writes_online = writes;
    return NEURO_OK;
}

/* --------------------------------------------------------- clean / slots */

static void b3_clean_stats(NeuroB3 *net, const float *codes,
                           const uint32_t *labels, double *acc_out,
                           double *mean_rate_out, double *active_out) {
    double score[N_LAB];
    uint32_t correct = 0;
    double sum_rate = 0.0;
    uint64_t active = 0;
    for (uint32_t q = 0; q < N_PAIRS; q++) {
        const float *a = codes + (size_t)q * E_NEU;
        neuro_dec_score(net->w, N_LAB, E_NEU, a, score);
        if ((uint32_t)neuro_dec_argmax(score, N_LAB) == labels[q]) correct++;
        for (uint32_t j = 0; j < E_NEU; j++) {
            sum_rate += (double)a[j];
            if (a[j] > 0.0f) active++;
        }
    }
    if (acc_out) *acc_out = (double)correct / (double)N_PAIRS;
    if (mean_rate_out) *mean_rate_out = sum_rate / ((double)N_PAIRS * (double)K_WTA);
    if (active_out) *active_out = (double)active / (double)N_PAIRS;
}

static int b3_write_slots(NeuroB3 *net, NeuroB3Metrics *m) {
    uint64_t bytes = 0;
    void *b6 = neuro_io_block_mut(&net->map, NEURO_BLOCK_MEMORY_SLOTS, &bytes);
    if (!b6) return NEURO_E_BAD_BLOCK;
    uint32_t *labels = NULL;
    float *codes = NULL;
    int rc = neuro_mem_payload(b6, bytes, &labels, &codes);
    if (rc != NEURO_OK) return rc;

    for (uint32_t q = 0; q < N_PAIRS; q++) {
        labels[q] = q % N_LAB;
        b3_encode(net, net->cues + (size_t)q * D_IN, codes + (size_t)q * E_NEU);
    }
    b3_clean_stats(net, codes, labels, &m->clean_before,
                   &m->mean_rate_top, &m->active_units);
    return neuro_mem_commit(b6, bytes, NEURO_B3_STAGE_ONLINE);
}

/* ---------------------------------------------------------------- eval */

static int b3_make_eval(NeuroB3 *net, uint32_t trials, float keep) {
    if (trials > CALIB_TRIALS) return NEURO_E_BAD_ARG;

    /* PDc 旁路：每次调用占一个槽位；不影响下方既有打分与 RNG 消耗。 */
    uint32_t slot = 0;
    int shadow = net->pdc_shadow != 0;
    if (shadow) {
        /* D1/D2：评估点从当前内存 net->w 重建表（含在线/重放/idf 的最新权重）。 */
        int rc = neuro_b3_pdc_build_table(net->w, net->pdc_table);
        if (rc != NEURO_OK) return rc;
        slot = net->pdc_m.calls;
        if (slot < 5u) net->pdc_m.calls++;
    }
    uint32_t pdc_okn = 0;

    for (uint32_t t = 0; t < trials; t++) {
        uint32_t q = t % N_PAIRS;
        uint32_t target = q % N_LAB;
        b3_dropout(net->cues + (size_t)q * D_IN, keep, &net->st_eval, net->x);
        b3_encode(net, net->x, net->a);
        neuro_dec_score(net->w, N_LAB, E_NEU, net->a,
                        net->eval_scores + (size_t)t * N_LAB);
        net->eval_correct[t] =
            (uint8_t)(neuro_dec_argmax(net->eval_scores + (size_t)t * N_LAB,
                                       N_LAB) == (int)target);

        if (shadow) {
            uint32_t bad = 0;
            int rc = neuro_b3_pdc_counts_from_rates(net->a, E_NEU,
                                                    net->pdc_counts, &bad);
            if (rc != NEURO_OK) return rc;
            net->pdc_m.bad_counts += bad;

            float post[N_LAB];
            rc = neuro_b3_pdc_decode(net->pdc_table, NEURO_B3_PDC_TABLE_COUNT,
                                     net->pdc_counts, post);
            if (rc != NEURO_OK) return rc;
            net->pdc_m.crc_posterior =
                neuro_crc32(net->pdc_m.crc_posterior, post, sizeof(post));

            if (slot < 5u) {
                int ok = (b3_pdc_argmax(post, N_LAB) == (int)target);
                pdc_okn += (uint32_t)ok;
                if (slot == 0u || slot == 2u) {
                    float conf = post[0];
                    for (uint32_t c = 1; c < N_LAB; c++)
                        if (post[c] > conf) conf = post[c];
                    net->pdc_conf[(size_t)slot * CALIB_TRIALS + t] = conf;
                    net->pdc_ok[(size_t)slot * CALIB_TRIALS + t] = (uint8_t)ok;
                }
            }
        }
    }

    if (shadow && slot < 5u) {
        net->pdc_m.trials[slot] = trials;
        net->pdc_m.acc[slot] = (double)pdc_okn / (double)trials;
        if (slot == 0u) {
            net->pdc_m.ece_t1_pre_calib = neuro_dec_ece(
                net->pdc_conf, net->pdc_ok, trials, 10);
        } else if (slot == 2u) {
            net->pdc_m.ece_t1_post_calib = neuro_dec_ece(
                net->pdc_conf + (size_t)2 * CALIB_TRIALS,
                net->pdc_ok + (size_t)2 * CALIB_TRIALS, trials, 10);
        }
    }
    return NEURO_OK;
}

static double b3_eval_acc(const NeuroB3 *net, uint32_t trials) {
    uint32_t c = 0;
    for (uint32_t t = 0; t < trials; t++) c += net->eval_correct[t];
    return (double)c / (double)trials;
}

static float b3_eval_ece(const NeuroB3 *net, uint32_t trials, float temp) {
    float *conf = (float *)malloc((size_t)trials * sizeof(float));
    if (!conf) return 0.0f;
    for (uint32_t t = 0; t < trials; t++)
        conf[t] = neuro_dec_softmax_conf(net->eval_scores + (size_t)t * N_LAB,
                                         N_LAB, temp);
    float e = neuro_dec_ece(conf, net->eval_correct, trials, 10);
    free(conf);
    return e;
}

/* --------------------------------------------------------- interference */

static int b3_interference(NeuroB3 *net) {
    uint8_t *utt2 = (uint8_t *)malloc((size_t)N_UTT * D_IN);
    uint8_t *ctx2 = (uint8_t *)malloc((size_t)N_CTX * D_IN);
    uint8_t *cues2 = (uint8_t *)malloc((size_t)N_PAIRS * D_IN);
    if (!utt2 || !ctx2 || !cues2) {
        free(utt2); free(ctx2); free(cues2);
        return NEURO_E_IO;
    }
    b3_make_patterns(utt2, N_UTT, &net->st_structure);
    b3_make_patterns(ctx2, N_CTX, &net->st_structure);
    b3_make_cues(utt2, ctx2, cues2);

    double score[N_LAB];
    for (uint32_t r = 0; r < INTERFERENCE_ROUNDS; r++) {
        uint32_t q = (uint32_t)(neuro_rng_uniform01(&net->st_noise) * (double)N_PAIRS);
        if (q >= N_PAIRS) q = N_PAIRS - 1;
        uint32_t target = q % N_LAB;

        b3_dropout(cues2 + (size_t)q * D_IN, 0.5f, &net->st_noise, net->x);
        b3_encode(net, net->x, net->a);

        double n2 = 0.0;
        for (uint32_t j = 0; j < E_NEU; j++) {
            double x = (double)net->a[j];
            n2 += x * x;
        }
        double nrm = sqrt(n2);
        if (nrm < 1e-8) nrm = 1e-8;
        float nrmf = (float)nrm;

        neuro_dec_score(net->w, N_LAB, E_NEU, net->a, score);
        uint32_t pred = (uint32_t)neuro_dec_argmax(score, N_LAB);
        if (pred != target) {
            float *wt = net->w + (size_t)target * E_NEU;
            float *wp = net->w + (size_t)pred * E_NEU;
            for (uint32_t j = 0; j < E_NEU; j++) {
                float an = net->a[j] / nrmf;
                wt[j] += an;
                wp[j] -= an;
            }
        }
    }

    free(utt2); free(ctx2); free(cues2);
    return NEURO_OK;
}

/* 复现 resume：把 noise 流推进到在线结束的位置（只重放抽取，不跑网络）。 */
static void b3_replay_online_noise(NeuroB3 *net) {
    for (uint32_t r = 0; r < ONLINE_ROUNDS; r++) {
        uint32_t q = (uint32_t)(neuro_rng_uniform01(&net->st_noise) * (double)N_PAIRS);
        if (q >= N_PAIRS) q = N_PAIRS - 1;
        const uint8_t *cue = net->cues + (size_t)q * D_IN;
        uint32_t nact = 0;
        for (uint32_t i = 0; i < D_IN; i++) {
            double u = neuro_rng_uniform01(&net->st_noise);
            if (u < 0.5 && cue[i]) nact++;
        }
        if (nact == 0) (void)neuro_rng_uniform01(&net->st_noise);
    }
}

/* --------------------------------------------------------------- outputs */

static int b3_sync_w(NeuroB3 *net, float temp, float ece,
                     uint32_t stage, uint32_t idf_applied) {
    uint64_t bytes = 0;
    SynapseHot *syn = (SynapseHot *)neuro_io_block_mut(&net->map,
                                                       NEURO_BLOCK_WEIGHT, &bytes);
    if (!syn || bytes < (uint64_t)N_SYN * sizeof(SynapseHot)) return NEURO_E_BAD_BLOCK;
    for (uint32_t k = 0; k < N_LAB; k++)
        for (uint32_t j = 0; j < E_NEU; j++)
            syn[OFF_E_OUT + (uint64_t)k * E_NEU + j].w =
                net->w[(size_t)k * E_NEU + j];

    void *b7 = neuro_io_block_mut(&net->map, NEURO_BLOCK_DECODER_STATE, &bytes);
    if (!b7) return NEURO_E_BAD_BLOCK;
    int rc = neuro_dec_write(b7, bytes, net->idf, net->w, temp, ece,
                             stage, idf_applied);
    if (rc != NEURO_OK) return rc;
    rc = neuro_io_refresh_crc(&net->map);
    if (rc != NEURO_OK) return rc;
    return neuro_io_flush(&net->map);
}

static void b3_read_crcs(NeuroB3 *net, NeuroB3Metrics *m) {
    const NeuroBlockEntry *e;
    e = neuro_io_block(&net->map, NEURO_BLOCK_WEIGHT);
    m->crc_weight = e ? e->crc32 : 0;
    e = neuro_io_block(&net->map, NEURO_BLOCK_MEMORY_SLOTS);
    m->crc_slots = e ? e->crc32 : 0;
    e = neuro_io_block(&net->map, NEURO_BLOCK_DECODER_STATE);
    m->crc_decoder = e ? e->crc32 : 0;
    m->container_bytes = net->map.size;
}

/* ------------------------------------------------- M7.3 checkpoint state */

typedef struct {
    const char *ckpt_path;   /* 容器检查点目标；NULL = 不写 */
    const char *state_path;  /* 配对侧车目标；NULL = 只写容器（M7.1 口径） */
    const char *state_out;   /* DONE 终态侧车；NULL = 不写 */
    uint32_t    at_stage;    /* NEURO_B3_STAGE_ONLINE / _SLEPT */
} B3Ckpt;

static int b3_state_snapshot(NeuroB3 *net, const NeuroB3Metrics *m,
                             uint32_t stage, NeuroB3State *s) {
    memset(s, 0, sizeof(*s));
    s->stage = stage;
    s->n_pairs = N_PAIRS;
    s->n_units = E_NEU;
    s->n_lab = N_LAB;
    s->t_steps = T_STEPS;
    s->seed[0] = net->map.header.seed.structure;
    s->seed[1] = net->map.header.seed.weight;
    s->seed[2] = net->map.header.seed.noise;
    s->seed[3] = net->map.header.seed.trial_order;
    s->stream[0] = net->st_structure;
    s->stream[1] = net->st_weight;
    s->stream[2] = net->st_noise;
    s->stream[3] = net->st_eval;

    const NeuroBlockEntry *e;
    e = neuro_io_block(&net->map, NEURO_BLOCK_WEIGHT);
    if (!e) return NEURO_E_BAD_BLOCK;
    s->crc_weight = e->crc32;
    e = neuro_io_block(&net->map, NEURO_BLOCK_MEMORY_SLOTS);
    if (!e) return NEURO_E_BAD_BLOCK;
    s->crc_slots = e->crc32;
    e = neuro_io_block(&net->map, NEURO_BLOCK_DECODER_STATE);
    if (!e) return NEURO_E_BAD_BLOCK;
    s->crc_decoder = e->crc32;

    s->container_bytes = net->map.size;
    neuro_io_get_config_digest(&net->map, s->config_digest);

    s->before = m->before;
    s->ece_before = m->ece_before;
    s->clean_before = m->clean_before;
    s->mean_rate_top = m->mean_rate_top;
    s->active_units = m->active_units;
    s->temp_before = m->temp_before;
    s->writes_online = m->writes_online;
    s->writes_sleep = m->writes_sleep;
    s->writes_refresh = m->writes_refresh;
    memcpy(s->writes_round, m->writes_round, sizeof(s->writes_round));
    return NEURO_OK;
}

static int b3_write_state(NeuroB3 *net, const NeuroB3Metrics *m,
                          const char *path, uint32_t stage) {
    NeuroB3State s;
    int rc = b3_state_snapshot(net, m, stage, &s);
    if (rc != NEURO_OK) return rc;
    uint8_t *buf = NULL;
    size_t len = 0;
    rc = neuro_b3_state_encode(&s, &buf, &len);
    if (rc == NEURO_OK) rc = neuro_b3_state_write(path, buf, len);
    free(buf);
    return rc;
}

/* 容器检查点 + 配对侧车：先复制容器，再写侧车；错配由恢复侧拒绝。 */
static int b3_write_ckpt(const char *path, NeuroB3 *net,
                         const NeuroB3Metrics *m, const char *ckpt_path,
                         const char *state_path, uint32_t stage) {
    NeuroB3State s;
    int rc = b3_state_snapshot(net, m, stage, &s);
    if (rc != NEURO_OK) return rc;
    uint8_t *buf = NULL;
    size_t len = 0;
    rc = neuro_b3_state_encode(&s, &buf, &len);
    if (rc == NEURO_OK) rc = neuro_checkpoint_write(path, ckpt_path, NULL);
    if (rc == NEURO_OK) rc = neuro_b3_state_write(state_path, buf, len);
    free(buf);
    return rc;
}

/* 只读校验侧车与容器的绑定；不修改映射。 */
static int b3_check_state(const NeuroMapped *map, const NeuroB3State *s) {
    if (s->stage != NEURO_B3_STAGE_ONLINE && s->stage != NEURO_B3_STAGE_SLEPT)
        return NEURO_E_UNSUPPORTED;
    if (s->n_pairs != N_PAIRS || s->n_units != E_NEU ||
        s->n_lab != N_LAB || s->t_steps != T_STEPS)
        return NEURO_E_STATE_MISMATCH;
    if (s->container_bytes != map->size) return NEURO_E_STATE_MISMATCH;
    if (s->seed[0] != map->header.seed.structure ||
        s->seed[1] != map->header.seed.weight ||
        s->seed[2] != map->header.seed.noise ||
        s->seed[3] != map->header.seed.trial_order)
        return NEURO_E_STATE_MISMATCH;

    uint8_t dg[8];
    neuro_io_get_config_digest(map, dg);
    if (memcmp(s->config_digest, dg, 8) != 0) return NEURO_E_STATE_MISMATCH;

    const NeuroBlockEntry *e;
    e = neuro_io_block(map, NEURO_BLOCK_WEIGHT);
    if (!e || e->crc32 != s->crc_weight) return NEURO_E_STATE_MISMATCH;
    e = neuro_io_block(map, NEURO_BLOCK_MEMORY_SLOTS);
    if (!e || e->crc32 != s->crc_slots) return NEURO_E_STATE_MISMATCH;
    e = neuro_io_block(map, NEURO_BLOCK_DECODER_STATE);
    if (!e || e->crc32 != s->crc_decoder) return NEURO_E_STATE_MISMATCH;

    uint64_t b7bytes = 0;
    const void *b7 = neuro_io_block_data(map, NEURO_BLOCK_DECODER_STATE, &b7bytes);
    if (!b7) return NEURO_E_BAD_BLOCK;
    const float *idf = NULL, *rows = NULL;
    float temp = 0.0f, ece = 0.0f;
    uint32_t stage7 = 0, idf_applied = 0;
    int rc = neuro_dec_load(b7, b7bytes, E_NEU, N_LAB, &idf, &rows, &temp, &ece,
                            &stage7, &idf_applied);
    if (rc != NEURO_OK) return rc;
    if (stage7 != s->stage) return NEURO_E_STATE_MISMATCH;
    if (s->stage == NEURO_B3_STAGE_ONLINE && idf_applied != 0)
        return NEURO_E_STATE_MISMATCH;
    if (s->stage == NEURO_B3_STAGE_SLEPT && idf_applied != 1)
        return NEURO_E_STATE_MISMATCH;

    uint64_t b6bytes = 0;
    const void *b6 = neuro_io_block_data(map, NEURO_BLOCK_MEMORY_SLOTS, &b6bytes);
    if (!b6) return NEURO_E_BAD_BLOCK;
    const uint32_t *labels = NULL;
    const float *codes = NULL;
    uint32_t stage6 = 0;
    rc = neuro_mem_load(b6, b6bytes, N_PAIRS, E_NEU, T_STEPS,
                        &labels, &codes, &stage6);
    if (rc != NEURO_OK) return rc;
    if (stage6 != NEURO_B3_STAGE_ONLINE) return NEURO_E_STATE_MISMATCH;
    return NEURO_OK;
}

/* M9.2：只读绑定校验，供代目录 latest() 选择有效代。 */
int neuro_b3_state_bind_check(const char *container_path,
                              const char *state_path) {
    if (!container_path || !state_path) return NEURO_E_BAD_ARG;
    NeuroMapped m;
    int rc = neuro_io_open(container_path, &m, NEURO_MIN_RUNNER_VERSION, 0);
    if (rc != NEURO_OK) return rc;
    NeuroB3State s;
    rc = neuro_b3_state_read(state_path, &s);
    if (rc == NEURO_OK) rc = b3_check_state(&m, &s);
    neuro_io_close(&m);
    return rc;
}

/* ---------------------------------------------------- M7.3 phase helpers */

/* 预睡：600 条校准选温度，200 条留出测 before。 */
static int b3_pre_sleep(NeuroB3 *net, NeuroB3Metrics *m) {
    float temp_b = 1.0f, ece_cal = 0.0f;
    int rc = b3_make_eval(net, CALIB_TRIALS, 0.8f);
    if (rc == NEURO_OK)
        rc = neuro_dec_select_temp(net->eval_scores, net->eval_correct,
                                   CALIB_TRIALS, N_LAB, &temp_b, &ece_cal);
    if (rc == NEURO_OK) rc = b3_make_eval(net, HOLD_TRIALS, 0.8f);
    if (rc != NEURO_OK) return rc;
    m->temp_before = temp_b;
    m->before = b3_eval_acc(net, HOLD_TRIALS);
    m->ece_before = b3_eval_ece(net, HOLD_TRIALS, temp_b);
    return NEURO_OK;
}

/* 睡眠重放 + idf；labels/codes 指向块 6，容器关闭前有效。 */
static int b3_sleep_and_idf(NeuroB3 *net, NeuroB3Metrics *m,
                            const uint32_t **labels_out, const float **codes_out) {
    uint64_t b6bytes = 0;
    const void *b6 = neuro_io_block_data(&net->map, NEURO_BLOCK_MEMORY_SLOTS, &b6bytes);
    const uint32_t *labels = NULL;
    const float *codes = NULL;
    uint32_t stage = 0;
    int rc = b6 ? neuro_mem_load(b6, b6bytes, N_PAIRS, E_NEU, T_STEPS,
                                 &labels, &codes, &stage)
                : NEURO_E_BAD_BLOCK;
    if (rc != NEURO_OK) return rc;

    NeuroSleepStat st;
    rc = neuro_sleep_replay(net->w, N_LAB, E_NEU, codes, labels,
                            N_PAIRS, REPLAY_ROUNDS, &st);
    if (rc != NEURO_OK) return rc;
    m->writes_sleep = st.writes;
    memcpy(m->writes_round, st.writes_round, sizeof(m->writes_round));

    neuro_dec_idf_apply(net->w, N_LAB, E_NEU, codes, N_PAIRS, net->idf);
    *labels_out = labels;
    *codes_out = codes;
    return NEURO_OK;
}

/* 睡后：600 条校准选温度，200 条留出测 after；并用干净全表算 clean_after。 */
static int b3_post_sleep(NeuroB3 *net, NeuroB3Metrics *m,
                         const uint32_t *labels, const float *codes) {
    float temp_a = 1.0f, ece_cal2 = 0.0f;
    int rc = b3_make_eval(net, CALIB_TRIALS, 0.8f);
    if (rc == NEURO_OK)
        rc = neuro_dec_select_temp(net->eval_scores, net->eval_correct,
                                   CALIB_TRIALS, N_LAB, &temp_a, &ece_cal2);
    if (rc == NEURO_OK) rc = b3_make_eval(net, HOLD_TRIALS, 0.8f);
    if (rc != NEURO_OK) return rc;
    m->temp_after = temp_a;
    m->after = b3_eval_acc(net, HOLD_TRIALS);
    m->ece_after = b3_eval_ece(net, HOLD_TRIALS, temp_a);

    double tmp_acc = 0.0;
    b3_clean_stats(net, codes, labels, &tmp_acc, NULL, NULL);
    m->clean_after = tmp_acc;
    return NEURO_OK;
}

/* 干扰 -> 复诵 -> 干扰后留出；写数与阶段在此收尾。 */
static int b3_finish(NeuroB3 *net, NeuroB3Metrics *m,
                     const uint32_t *labels, const float *codes) {
    double tmp_acc = 0.0;
    int rc = b3_interference(net);
    if (rc != NEURO_OK) return rc;
    b3_clean_stats(net, codes, labels, &tmp_acc, NULL, NULL);
    m->clean_inter = tmp_acc;

    uint32_t writes_refresh = 0;
    rc = neuro_sleep_refresh(net->w, N_LAB, E_NEU, codes, labels,
                             N_PAIRS, REFRESH_ROUNDS, &writes_refresh);
    if (rc != NEURO_OK) return rc;
    m->writes_refresh = writes_refresh;
    b3_clean_stats(net, codes, labels, &tmp_acc, NULL, NULL);
    m->clean_inter = tmp_acc;

    rc = b3_make_eval(net, HOLD_TRIALS, 0.8f);
    if (rc != NEURO_OK) return rc;
    m->noisy_inter = b3_eval_acc(net, HOLD_TRIALS);

    m->writes_total = m->writes_online + m->writes_sleep + m->writes_refresh;
    m->stage = NEURO_B3_STAGE_DONE;
    return NEURO_OK;
}

/* 在线之后的完整流水线；ck 为 NULL 或 at_stage 不匹配时不写检查点。 */
static int b3_run_after_online(NeuroB3 *net, const char *path,
                               const B3Ckpt *ck, int online_only,
                               NeuroB3Metrics *m) {
    int rc = b3_online(net, m);
    if (rc == NEURO_OK) rc = b3_write_slots(net, m);
    if (rc == NEURO_OK)
        rc = b3_sync_w(net, 0.0f, 0.0f, NEURO_B3_STAGE_ONLINE, 0);
    if (rc != NEURO_OK) return rc;

    if (ck && ck->ckpt_path && ck->at_stage == NEURO_B3_STAGE_ONLINE) {
        rc = ck->state_path
                 ? b3_write_ckpt(path, net, m, ck->ckpt_path, ck->state_path,
                                 NEURO_B3_STAGE_ONLINE)
                 : neuro_checkpoint_write(path, ck->ckpt_path, NULL);
        if (rc != NEURO_OK) return rc;
    }

    if (online_only) {
        m->stage = NEURO_B3_STAGE_ONLINE;
        b3_read_crcs(net, m);
        return NEURO_OK;
    }

    rc = b3_pre_sleep(net, m);
    if (rc != NEURO_OK) return rc;

    const uint32_t *labels = NULL;
    const float *codes = NULL;
    rc = b3_sleep_and_idf(net, m, &labels, &codes);
    if (rc != NEURO_OK) return rc;

    if (ck && ck->ckpt_path && ck->at_stage == NEURO_B3_STAGE_SLEPT) {
        rc = b3_sync_w(net, 0.0f, 0.0f, NEURO_B3_STAGE_SLEPT, 1);
        if (rc == NEURO_OK)
            rc = b3_write_ckpt(path, net, m, ck->ckpt_path, ck->state_path,
                               NEURO_B3_STAGE_SLEPT);
        if (rc != NEURO_OK) return rc;
    }

    rc = b3_post_sleep(net, m, labels, codes);
    if (rc == NEURO_OK) rc = b3_finish(net, m, labels, codes);
    if (rc != NEURO_OK) return rc;

    rc = b3_sync_w(net, m->temp_after, m->ece_after, NEURO_B3_STAGE_DONE, 1);
    if (rc != NEURO_OK) return rc;
    b3_read_crcs(net, m);
    if (ck && ck->state_out)
        rc = b3_write_state(net, m, ck->state_out, NEURO_B3_STAGE_DONE);
    return rc;
}

/* ------------------------------------------------------------ main flows */

/* ------------------------------------------------------------ slots load */

static int b3_slots_load(NeuroB3 *net, const uint32_t **labels_out,
                         const float **codes_out) {
    uint64_t bytes = 0;
    const void *b6 = neuro_io_block_data(&net->map, NEURO_BLOCK_MEMORY_SLOTS, &bytes);
    if (!b6) return NEURO_E_BAD_BLOCK;
    uint32_t stage = 0;
    int rc = neuro_mem_load(b6, bytes, N_PAIRS, E_NEU, T_STEPS,
                            labels_out, codes_out, &stage);
    if (rc != NEURO_OK) return rc;
    if (stage != NEURO_B3_STAGE_ONLINE) return NEURO_E_STATE_MISMATCH;
    return NEURO_OK;
}

static int b3_run_impl(const char *path, const char *ckpt_path, int online_only,
                       uint32_t shadow, NeuroB3Metrics *m,
                       NeuroB3PdcMetrics *pm) {
    if (!path || !m) return NEURO_E_BAD_ARG;
    if (shadow && !pm) return NEURO_E_BAD_ARG;
    memset(m, 0, sizeof(*m));
    m->abi_version = NEURO_B3_ABI_VERSION;
    m->n_pairs = N_PAIRS;
    if (pm) {
        memset(pm, 0, sizeof(*pm));
        pm->abi_version = NEURO_B3_PDC_ABI_VERSION;
        pm->class_count = N_LAB;
        pm->table_count = NEURO_B3_PDC_TABLE_COUNT;
        pm->T_dec = T_STEPS;
    }

    NeuroB3 net;
    int rc = b3_open(&net, path, 1);
    if (rc != NEURO_OK) return rc;
    rc = b3_init_net(&net);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }

    if (shadow) {
        net.pdc_shadow = 1;
        rc = b3_pdc_attach(&net);
        if (rc != NEURO_OK) { b3_free(&net); return rc; }
    }

    B3Ckpt ck;
    memset(&ck, 0, sizeof(ck));
    ck.ckpt_path = ckpt_path;
    ck.at_stage = NEURO_B3_STAGE_ONLINE;

    rc = b3_run_after_online(&net, path, &ck, online_only, m);
    if (rc == NEURO_OK && pm) *pm = net.pdc_m;
    b3_free(&net);
    return rc;
}

int neuro_b3_run(const char *path, const char *ckpt_path, int online_only,
                 NeuroB3Metrics *m) {
    return b3_run_impl(path, ckpt_path, online_only, 0, m, NULL);
}

int neuro_b3_run_pdc_shadow(const char *path, const char *ckpt_path,
                            int online_only, NeuroB3Metrics *m,
                            NeuroB3PdcMetrics *pm) {
    return b3_run_impl(path, ckpt_path, online_only, 1, m, pm);
}

int neuro_b3_run_ckpt(const char *path, const char *ckpt_path,
                      const char *state_path, const char *state_out,
                      uint32_t at_stage, NeuroB3Metrics *m) {
    if (!path || !ckpt_path || !state_path || !m) return NEURO_E_BAD_ARG;
    if (at_stage != NEURO_B3_STAGE_ONLINE && at_stage != NEURO_B3_STAGE_SLEPT)
        return NEURO_E_BAD_ARG;
    memset(m, 0, sizeof(*m));
    m->abi_version = NEURO_B3_ABI_VERSION;
    m->n_pairs = N_PAIRS;

    NeuroB3 net;
    int rc = b3_open(&net, path, 1);
    if (rc != NEURO_OK) return rc;
    rc = b3_init_net(&net);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }

    B3Ckpt ck;
    memset(&ck, 0, sizeof(ck));
    ck.ckpt_path = ckpt_path;
    ck.state_path = state_path;
    ck.state_out = state_out;
    ck.at_stage = at_stage;

    rc = b3_run_after_online(&net, path, &ck, 0, m);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    b3_free(&net);
    return NEURO_OK;
}

int neuro_b3_resume_state(const char *path, const char *state_path,
                          const char *state_out, NeuroB3Metrics *m) {
    if (!path || !state_path || !m) return NEURO_E_BAD_ARG;
    memset(m, 0, sizeof(*m));
    m->abi_version = NEURO_B3_ABI_VERSION;
    m->n_pairs = N_PAIRS;

    NeuroB3 net;
    int rc = b3_open(&net, path, 1);
    if (rc != NEURO_OK) return rc;

    /* 先只读核对侧车与容器的绑定，再初始化运行体；不符时不写映射。 */
    NeuroB3State s;
    rc = neuro_b3_state_read(state_path, &s);
    if (rc == NEURO_OK) rc = b3_check_state(&net.map, &s);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }

    rc = b3_init_net(&net);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }

    /* structure/weight 由 init 重建，必须与侧车一致；noise/trial_order 直接采用。 */
    if (net.st_structure != s.stream[0] || net.st_weight != s.stream[1]) {
        b3_free(&net);
        return NEURO_E_STATE_MISMATCH;
    }
    net.st_noise = s.stream[2];
    net.st_eval = s.stream[3];

    m->before = s.before;
    m->ece_before = s.ece_before;
    m->clean_before = s.clean_before;
    m->mean_rate_top = s.mean_rate_top;
    m->active_units = s.active_units;
    m->temp_before = s.temp_before;
    m->writes_online = s.writes_online;
    m->writes_sleep = s.writes_sleep;
    m->writes_refresh = s.writes_refresh;
    memcpy(m->writes_round, s.writes_round, sizeof(m->writes_round));

    const uint32_t *labels = NULL;
    const float *codes = NULL;
    rc = b3_slots_load(&net, &labels, &codes);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }

    if (s.stage == NEURO_B3_STAGE_ONLINE) {
        rc = b3_pre_sleep(&net, m);
        if (rc == NEURO_OK) rc = b3_sleep_and_idf(&net, m, &labels, &codes);
    }
    if (rc == NEURO_OK) rc = b3_post_sleep(&net, m, labels, codes);
    if (rc == NEURO_OK) rc = b3_finish(&net, m, labels, codes);
    if (rc == NEURO_OK)
        rc = b3_sync_w(&net, m->temp_after, m->ece_after, NEURO_B3_STAGE_DONE, 1);
    if (rc == NEURO_OK) {
        b3_read_crcs(&net, m);
        if (state_out) rc = b3_write_state(&net, m, state_out, NEURO_B3_STAGE_DONE);
    }
    b3_free(&net);
    return rc;
}

int neuro_b3_resume(const char *path, NeuroB3Metrics *m) {
    if (!path || !m) return NEURO_E_BAD_ARG;
    memset(m, 0, sizeof(*m));
    m->abi_version = NEURO_B3_ABI_VERSION;
    m->n_pairs = N_PAIRS;

    NeuroB3 net;
    int rc = b3_open(&net, path, 1);
    if (rc != NEURO_OK) return rc;
    rc = b3_init_net(&net);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }

    uint64_t b6bytes = 0;
    const void *b6 = neuro_io_block_data(&net.map, NEURO_BLOCK_MEMORY_SLOTS, &b6bytes);
    if (!b6) { b3_free(&net); return NEURO_E_BAD_BLOCK; }

    const uint32_t *labels = NULL;
    const float *codes = NULL;
    uint32_t stage = 0;
    rc = neuro_mem_load(b6, b6bytes, N_PAIRS, E_NEU, T_STEPS,
                        &labels, &codes, &stage);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    if (stage != NEURO_B3_STAGE_ONLINE) { b3_free(&net); return NEURO_E_UNSUPPORTED; }

    b3_replay_online_noise(&net);

    float temp_b = 1.0f, ece_cal = 0.0f;
    rc = b3_make_eval(&net, CALIB_TRIALS, 0.8f);
    if (rc == NEURO_OK)
        rc = neuro_dec_select_temp(net.eval_scores, net.eval_correct,
                                   CALIB_TRIALS, N_LAB, &temp_b, &ece_cal);
    if (rc == NEURO_OK) rc = b3_make_eval(&net, HOLD_TRIALS, 0.8f);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    m->temp_before = temp_b;
    m->before = b3_eval_acc(&net, HOLD_TRIALS);
    m->ece_before = b3_eval_ece(&net, HOLD_TRIALS, temp_b);

    NeuroSleepStat st;
    rc = neuro_sleep_replay(net.w, N_LAB, E_NEU, codes, labels,
                            N_PAIRS, REPLAY_ROUNDS, &st);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    m->writes_sleep = st.writes;
    memcpy(m->writes_round, st.writes_round, sizeof(m->writes_round));

    neuro_dec_idf_apply(net.w, N_LAB, E_NEU, codes, N_PAIRS, net.idf);

    float temp_a = 1.0f, ece_cal2 = 0.0f;
    rc = b3_make_eval(&net, CALIB_TRIALS, 0.8f);
    if (rc == NEURO_OK)
        rc = neuro_dec_select_temp(net.eval_scores, net.eval_correct,
                                   CALIB_TRIALS, N_LAB, &temp_a, &ece_cal2);
    if (rc == NEURO_OK) rc = b3_make_eval(&net, HOLD_TRIALS, 0.8f);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    m->temp_after = temp_a;
    m->after = b3_eval_acc(&net, HOLD_TRIALS);
    m->ece_after = b3_eval_ece(&net, HOLD_TRIALS, temp_a);

    double tmp_acc = 0.0;
    b3_clean_stats(&net, codes, labels, &tmp_acc, NULL, NULL);
    m->clean_after = tmp_acc;
    m->clean_before = -1.0; /* resume 不重算在线镜像，此字段留空 */
    m->writes_online = 0;   /* 在线写入数只由内存内运行报告 */

    rc = b3_interference(&net);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    uint32_t writes_refresh = 0;
    rc = neuro_sleep_refresh(net.w, N_LAB, E_NEU, codes, labels,
                             N_PAIRS, REFRESH_ROUNDS, &writes_refresh);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    m->writes_refresh = writes_refresh;
    b3_clean_stats(&net, codes, labels, &tmp_acc, NULL, NULL);
    m->clean_inter = tmp_acc;

    rc = b3_make_eval(&net, HOLD_TRIALS, 0.8f);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    m->noisy_inter = b3_eval_acc(&net, HOLD_TRIALS);

    m->writes_total = m->writes_online + m->writes_sleep + m->writes_refresh;
    m->stage = NEURO_B3_STAGE_DONE;

    rc = b3_sync_w(&net, temp_a, m->ece_after, NEURO_B3_STAGE_DONE, 1);
    if (rc != NEURO_OK) { b3_free(&net); return rc; }
    b3_read_crcs(&net, m);
    b3_free(&net);
    return NEURO_OK;
}
