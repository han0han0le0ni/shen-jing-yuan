/* 运行时神经回路实现：逐 tick LIF + 事件驱动迹 + 奖励调制更新。
 * 规则与默认参数取自 brain/benchmark1_core.c（B1），不改动该文件。
 */
#include "neuro_dyn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <time.h>
#ifdef __AVX2__
#  include <immintrin.h>
#endif
#ifdef _OPENMP
#  include <omp.h>
#endif

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <io.h>
#else
#  include <unistd.h>
#endif

void ndyn_params_default(NeuroDynParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->decay = 0.95;
    p->rest = -65.0;
    p->threshold = -50.0;
    p->refractory_ticks = 3;
    p->psp = 10.0;
    p->a_plus = 0.1;
    p->a_minus = 0.12;
    p->tau_stdp = 20.0;
    p->trace_k = 3;
    p->tau_trace[0] = 20.0;
    p->tau_trace[1] = 100.0;
    p->tau_trace[2] = 500.0;
    for (int k = 0; k < 3; k++) {
        p->lambda_trace[k] = exp(-1.0 / p->tau_trace[k]);
        p->alpha[k] = 1.0 / 3.0;
    }
    p->lr = 0.005;
    p->w_min = 0.001;
    p->w_max = 5.0;
    p->baseline_window = 100;
}

void ndyn_profile_reset(NeuroDynProfile *p) {
    if (p) memset(p, 0, sizeof(*p));
}

void ndyn_set_profile(NeuroDyn *d, NeuroDynProfile *p) {
    if (d) d->prof = p;
}

static void sparse_free(NeuroDynSparse *sp) {
    if (!sp) return;
    free(sp->out_off);
    free(sp->out_idx);
    free(sp->in_off);
    free(sp->in_idx);
    free(sp->fired_list);
    free(sp);
}

static int csr_build(NeuroDyn *d);

int ndyn_sparse_active(const NeuroDyn *d) {
    return (d && d->sparse_mode) ? 1 : 0;
}

int ndyn_thread_count(const NeuroDyn *d) {
    return d ? d->threads : 0;
}

int ndyn_enable_threads(NeuroDyn *d, int n) {
    if (!d) return NEURO_E_BAD_ARG;
    if (n < 1) n = 1;
#ifndef _OPENMP
    if (n > 1) return NEURO_E_UNSUPPORTED;
#endif
    d->threads = n;
    if (n > 1 && !d->sparse) {
        int rc = csr_build(d);   /* 仅建表；sparse_mode 保持 0 */
        if (rc != NEURO_OK) return rc;
    }
    return NEURO_OK;
}

int ndyn_enable_sparse(NeuroDyn *d, int on) {
    if (!d) return NEURO_E_BAD_ARG;
    if (!on) {
        d->sparse_mode = 0;
        if (d->threads <= 1) { sparse_free(d->sparse); d->sparse = NULL; }
        return NEURO_OK;
    }
    int rc = csr_build(d);
    if (rc != NEURO_OK) return rc;
    d->sparse_mode = 1;
    return NEURO_OK;
}

static int csr_build(NeuroDyn *d) {
    if (!d) return NEURO_E_BAD_ARG;
    if (d->sparse) return NEURO_OK;

    const SynapseHot *syn = d->train ? d->syn : d->syn_const;
    if (!syn && d->syn_count > 0) return NEURO_E_BAD_ARG;

    uint32_t n = d->neuron_count;
    uint64_t s = d->syn_count;
    NeuroDynSparse *sp = (NeuroDynSparse *)calloc(1, sizeof(*sp));
    if (!sp) return NEURO_E_IO;
    sp->out_off = (uint32_t *)calloc((size_t)n + 1, sizeof(uint32_t));
    sp->in_off  = (uint32_t *)calloc((size_t)n + 1, sizeof(uint32_t));
    sp->out_idx = (uint32_t *)malloc((size_t)(s ? s : 1) * sizeof(uint32_t));
    sp->in_idx  = (uint32_t *)malloc((size_t)(s ? s : 1) * sizeof(uint32_t));
    sp->fired_list = (uint32_t *)malloc(((size_t)n ? (size_t)n : 1) *
                                        sizeof(uint32_t));
    uint32_t *cursor = (uint32_t *)malloc(((size_t)n ? (size_t)n : 1) *
                                          sizeof(uint32_t));
    if (!sp->out_off || !sp->in_off || !sp->out_idx || !sp->in_idx ||
        !sp->fired_list || !cursor) {
        free(cursor);
        sparse_free(sp);
        return NEURO_E_IO;
    }

    for (uint64_t i = 0; i < s; i++) {
        sp->out_off[syn[i].pre + 1]++;
        sp->in_off[syn[i].post + 1]++;
    }
    for (uint32_t k = 1; k <= n; k++) {
        sp->out_off[k] += sp->out_off[k - 1];
        sp->in_off[k] += sp->in_off[k - 1];
    }
    for (uint32_t k = 0; k < n; k++) {
        cursor[k] = sp->out_off[k];
    }
    for (uint64_t i = 0; i < s; i++) {
        sp->out_idx[cursor[syn[i].pre]++] = (uint32_t)i;
    }
    for (uint32_t k = 0; k < n; k++) {
        cursor[k] = sp->in_off[k];
    }
    for (uint64_t i = 0; i < s; i++) {
        sp->in_idx[cursor[syn[i].post]++] = (uint32_t)i;
    }
    free(cursor);

    sp->fired_n = 0;
    d->sparse = sp;
    return NEURO_OK;
}

static void kernel_free(NeuroDynKernel *k) {
    if (!k) return;
    free(k->decay);
    free(k->stdp);
    free(k);
}

/* 表中每一项都用与标量完全相同的表达式计算，查表只复用结果。 */
static int kernel_build(NeuroDyn *d) {
    size_t stride = (size_t)NDYN_KERNEL_MAX_DT + 1;
    NeuroDynKernel *k = (NeuroDynKernel *)calloc(1, sizeof(*k));
    if (!k) return NEURO_E_IO;
    k->decay = (double *)malloc(3 * stride * sizeof(double));
    k->stdp = (double *)malloc(stride * sizeof(double));
    if (!k->decay || !k->stdp) { kernel_free(k); return NEURO_E_IO; }
    k->max_dt = NDYN_KERNEL_MAX_DT;
    for (uint32_t x = 0; x <= k->max_dt; x++)
        k->stdp[x] = d->hp.a_plus * exp(-(double)x / d->hp.tau_stdp);
    for (int kk = 0; kk < 3; kk++) {
        for (uint32_t x = 0; x <= k->max_dt; x++)
            k->decay[(size_t)kk * stride + x] =
                pow(d->hp.lambda_trace[kk], (double)x - 1.0);
    }
    d->kern = k;
    return NEURO_OK;
}

int ndyn_kernel_table_active(const NeuroDyn *d) {
    return (d && d->kern) ? 1 : 0;
}

int ndyn_enable_kernel_table(NeuroDyn *d, int on) {
    if (!d) return NEURO_E_BAD_ARG;
    if (!on) {
        kernel_free(d->kern);
        d->kern = NULL;
        return NEURO_OK;
    }
    if (d->kern) return NEURO_OK;
    return kernel_build(d);
}

int ndyn_enable_psp_avx2(NeuroDyn *d, int on) {
    if (!d) return NEURO_E_BAD_ARG;
#ifdef __AVX2__
    if (on && !d->sparse) return NEURO_E_BAD_ARG;
    d->psp_avx2 = on ? 1 : 0;
    return NEURO_OK;
#else
    (void)on;
    return NEURO_E_UNSUPPORTED;
#endif
}

static double ndyn_now_sec(void) {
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

static uint32_t infer_neuron_count(const SynapseHot *s, uint64_t n) {
    uint32_t max_id = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (s[i].pre > max_id) max_id = s[i].pre;
        if (s[i].post > max_id) max_id = s[i].post;
    }
    return max_id + 1u;
}

int ndyn_init(NeuroDyn *d, SynapseHot *syn, const SynapseHot *syn_const,
              uint64_t syn_count, uint32_t neuron_count,
              const NeuroDynParams *p) {
    if (!d) return NEURO_E_BAD_ARG;
    memset(d, 0, sizeof(*d));

    if (syn_count > 0 && !syn && !syn_const) return NEURO_E_BAD_ARG;
    if (syn && syn_const) return NEURO_E_BAD_ARG;

    d->syn = syn;
    d->syn_const = syn_const;
    d->syn_count = syn_count;
    d->train = (syn != NULL);

    if (neuron_count == 0) {
        const SynapseHot *s = syn ? syn : syn_const;
        neuron_count = infer_neuron_count(s, syn_count);
    }
    if (neuron_count == 0) neuron_count = 1;
    d->neuron_count = neuron_count;

    {
        const SynapseHot *chk = syn ? syn : syn_const;
        for (uint64_t i = 0; i < syn_count; i++) {
            if (chk[i].pre >= neuron_count || chk[i].post >= neuron_count)
                return NEURO_E_BAD_ARG;
        }
    }

    ndyn_params_default(&d->hp);
    if (p) d->hp = *p;
    if (d->hp.trace_k < 1) d->hp.trace_k = 1;
    if (d->hp.trace_k > 3) d->hp.trace_k = 3;

    d->v = (double *)calloc(neuron_count, sizeof(double));
    d->last_spike = (int32_t *)malloc((size_t)neuron_count * sizeof(int32_t));
    d->refractory = (int32_t *)calloc(neuron_count, sizeof(int32_t));
    d->fired = (uint8_t *)calloc(neuron_count, sizeof(uint8_t));
    int win = d->hp.baseline_window > 0 ? d->hp.baseline_window : 100;
    d->reward_hist = (double *)calloc((size_t)win, sizeof(double));

    if (!d->v || !d->last_spike || !d->refractory || !d->fired || !d->reward_hist) {
        ndyn_free(d);
        return NEURO_E_IO;
    }
    for (uint32_t i = 0; i < neuron_count; i++) {
        d->v[i] = d->hp.rest;
        d->last_spike[i] = -1;
    }
    d->tick = 0;
    d->total_spikes = 0;
    d->reward_baseline = 0.0;
    d->delta_writes = 0;
    d->threads = 1;
    (void)kernel_build(d);   /* OOM 时保持标量参考 */
    return NEURO_OK;
}

void ndyn_free(NeuroDyn *d) {
    if (!d) return;
    sparse_free(d->sparse);
    kernel_free(d->kern);
    free(d->v);
    free(d->last_spike);
    free(d->refractory);
    free(d->fired);
    free(d->reward_hist);
    memset(d, 0, sizeof(*d));
}

void ndyn_reset_state(NeuroDyn *d) {
    if (!d || !d->v) return;
    for (uint32_t i = 0; i < d->neuron_count; i++) {
        d->v[i] = d->hp.rest;
        d->last_spike[i] = -1;
        d->refractory[i] = 0;
        d->fired[i] = 0;
    }
    d->tick = 0;
    d->total_spikes = 0;
    d->reward_baseline = 0.0;
    d->reward_hist_head = 0;
    d->reward_hist_count = 0;
    if (d->sparse) d->sparse->fired_n = 0;
    if (d->reward_hist)
        memset(d->reward_hist, 0,
               (size_t)(d->hp.baseline_window > 0 ? d->hp.baseline_window : 100) *
               sizeof(double));
}

void ndyn_clear_traces(NeuroDyn *d) {
    if (!d || !d->syn) return;
    for (uint64_t i = 0; i < d->syn_count; i++) {
        SynapseHot *s = &d->syn[i];
        s->e[0] = s->e[1] = s->e[2] = 0.0f;
        s->last_tick = 0;
    }
}

int ndyn_set_delta_log(NeuroDyn *d, const char *path) {
    if (!d) return NEURO_E_BAD_ARG;
    if (!path) { d->delta_path[0] = '\0'; return NEURO_OK; }
    if (strlen(path) >= sizeof(d->delta_path)) return NEURO_E_BAD_ARG;
    strcpy(d->delta_path, path);
    return NEURO_OK;
}

int ndyn_set_credit_scope(NeuroDyn *d, uint32_t lo, uint32_t hi) {
    if (!d || lo >= hi || hi > d->neuron_count) return NEURO_E_BAD_ARG;
    d->credit_scope = 1;
    d->credit_lo = lo;
    d->credit_hi = hi;
    return NEURO_OK;
}

void ndyn_clear_credit_scope(NeuroDyn *d) {
    if (!d) return;
    d->credit_scope = 0;
    d->credit_lo = 0;
    d->credit_hi = 0;
}

/* ------------------------------------------------------------- state file */

typedef struct {
    char     magic[8];          /* "NDYNST01" */
    uint32_t version;           /* 1 */
    uint32_t header_size;
    uint32_t neuron_count;
    uint32_t tick;
    uint32_t baseline_window;
    int32_t  hist_head;
    int32_t  hist_count;
    uint32_t reserved;
    uint64_t syn_count;
    uint64_t total_spikes;
    double   reward_baseline;
    NeuroDynParams hp;
} NeuroStateHeader;

static const char k_state_magic[8] = { 'N','D','Y','N','S','T','0','1' };

static int state_write_atomic(const char *path, const uint8_t *buf, size_t n) {
    size_t tlen = strlen(path) + 5;
    char *tmp = (char *)malloc(tlen);
    if (!tmp) return NEURO_E_IO;
    snprintf(tmp, tlen, "%s.tmp", path);

    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); return NEURO_E_IO; }
    int ok = fwrite(buf, 1, n, f) == n;
    if (ok) ok = fflush(f) == 0;
#ifdef _WIN32
    if (ok && _commit(_fileno(f)) != 0) ok = 0;
#else
    if (ok && fsync(fileno(f)) != 0) ok = 0;
#endif
    if (fclose(f) != 0) ok = 0;

    if (ok) {
#ifdef _WIN32
        if (!MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            ok = 0;
#else
        if (rename(tmp, path) != 0) ok = 0;
#endif
    }
    if (!ok) remove(tmp);
    free(tmp);
    return ok ? NEURO_OK : NEURO_E_IO;
}

static size_t state_bytes(size_t n, size_t win) {
    return sizeof(NeuroStateHeader) + n * (sizeof(double) + sizeof(int32_t) +
                                           sizeof(int32_t) + sizeof(uint8_t)) +
           win * sizeof(double) + sizeof(uint32_t);
}

int ndyn_state_encode(const NeuroDyn *d, uint8_t **out_buf, size_t *out_len) {
    if (!d || !out_buf || !out_len || !d->v) return NEURO_E_BAD_ARG;
    *out_buf = NULL;
    *out_len = 0;

    size_t n = d->neuron_count;
    size_t win = (size_t)(d->hp.baseline_window > 0 ? d->hp.baseline_window : 100);
    if (!d->reward_hist || (int)win != d->hp.baseline_window) return NEURO_E_BAD_ARG;

    size_t bytes = state_bytes(n, win);
    if (bytes > 0xFFFFFFFFu) return NEURO_E_BAD_ARG;
    uint8_t *buf = (uint8_t *)calloc(1, bytes);
    if (!buf) return NEURO_E_IO;

    NeuroStateHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, k_state_magic, 8);
    h.version = 1;
    h.header_size = (uint32_t)sizeof(NeuroStateHeader);
    h.neuron_count = d->neuron_count;
    h.tick = d->tick;
    h.baseline_window = (uint32_t)win;
    h.hist_head = d->reward_hist_head;
    h.hist_count = d->reward_hist_count;
    h.syn_count = d->syn_count;
    h.total_spikes = d->total_spikes;
    h.reward_baseline = d->reward_baseline;
    h.hp = d->hp;
    memcpy(buf, &h, sizeof(h));

    size_t off = sizeof(h);
    memcpy(buf + off, d->v, n * sizeof(double)); off += n * sizeof(double);
    memcpy(buf + off, d->last_spike, n * sizeof(int32_t)); off += n * sizeof(int32_t);
    memcpy(buf + off, d->refractory, n * sizeof(int32_t)); off += n * sizeof(int32_t);
    memcpy(buf + off, d->fired, n * sizeof(uint8_t)); off += n * sizeof(uint8_t);
    memcpy(buf + off, d->reward_hist, win * sizeof(double)); off += win * sizeof(double);

    uint32_t crc = neuro_crc32(0, buf, off);
    memcpy(buf + off, &crc, sizeof(crc));
    off += sizeof(crc);

    *out_buf = buf;
    *out_len = off;
    return NEURO_OK;
}

int ndyn_state_write(const char *path, const uint8_t *buf, size_t len) {
    if (!path || !buf || len == 0) return NEURO_E_BAD_ARG;
    return state_write_atomic(path, buf, len);
}

int ndyn_save_state(const NeuroDyn *d, const char *path) {
    if (!path) return NEURO_E_BAD_ARG;
    uint8_t *buf = NULL;
    size_t len = 0;
    int rc = ndyn_state_encode(d, &buf, &len);
    if (rc != NEURO_OK) return rc;
    rc = ndyn_state_write(path, buf, len);
    free(buf);
    return rc;
}

int ndyn_state_info(const char *path, NeuroStateInfo *out) {
    if (!path || !out) return NEURO_E_BAD_ARG;
    memset(out, 0, sizeof(*out));

    FILE *f = fopen(path, "rb");
    if (!f) return NEURO_E_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NEURO_E_IO; }
    long sz = ftell(f);
    if (sz < (long)(sizeof(NeuroStateHeader) + sizeof(uint32_t))) {
        fclose(f);
        return NEURO_E_STATE_CORRUPT;
    }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NEURO_E_IO; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NEURO_E_IO; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NEURO_E_IO;
    }
    fclose(f);

    NeuroStateHeader h;
    memcpy(&h, buf, sizeof(h));
    size_t expect = state_bytes(h.neuron_count, h.baseline_window);
    if (memcmp(h.magic, k_state_magic, 8) != 0 || h.version != 1 ||
        h.header_size != sizeof(NeuroStateHeader) || (size_t)sz != expect) {
        free(buf);
        return NEURO_E_STATE_CORRUPT;
    }
    uint32_t stored = 0;
    memcpy(&stored, buf + expect - sizeof(uint32_t), sizeof(uint32_t));
    if (neuro_crc32(0, buf, expect - sizeof(uint32_t)) != stored) {
        free(buf);
        return NEURO_E_STATE_CORRUPT;
    }

    out->version = h.version;
    out->neuron_count = h.neuron_count;
    out->tick = h.tick;
    out->baseline_window = h.baseline_window;
    out->syn_count = h.syn_count;
    out->total_spikes = h.total_spikes;
    out->state_bytes = (uint32_t)sz;
    out->state_crc = stored;
    free(buf);
    return NEURO_OK;
}

int ndyn_load_state(NeuroDyn *d, const char *path) {
    if (!d || !path || !d->v) return NEURO_E_BAD_ARG;

    FILE *f = fopen(path, "rb");
    if (!f) return NEURO_E_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NEURO_E_IO; }
    long sz = ftell(f);
    if (sz < (long)(sizeof(NeuroStateHeader) + sizeof(uint32_t))) {
        fclose(f);
        return NEURO_E_STATE_CORRUPT;
    }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NEURO_E_IO; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NEURO_E_IO; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NEURO_E_IO;
    }
    fclose(f);

    NeuroStateHeader h;
    memcpy(&h, buf, sizeof(h));
    size_t win = (size_t)(h.baseline_window ? h.baseline_window : 0);
    size_t n = h.neuron_count;
    size_t expect = state_bytes(n, win);

    if (memcmp(h.magic, k_state_magic, 8) != 0 || h.version != 1 ||
        h.header_size != sizeof(NeuroStateHeader) ||
        (size_t)sz != expect) {
        free(buf);
        return NEURO_E_STATE_CORRUPT;
    }
    if (n != d->neuron_count || h.syn_count != d->syn_count ||
        h.baseline_window != (uint32_t)(d->hp.baseline_window > 0 ?
                                        d->hp.baseline_window : 100) ||
        memcmp(&h.hp, &d->hp, sizeof(NeuroDynParams)) != 0 ||
        !d->reward_hist) {
        free(buf);
        return NEURO_E_STATE_MISMATCH;
    }

    uint32_t want = 0;
    memcpy(&want, buf + expect - sizeof(uint32_t), sizeof(uint32_t));
    if (neuro_crc32(0, buf, expect - sizeof(uint32_t)) != want) {
        free(buf);
        return NEURO_E_STATE_CORRUPT;
    }

    size_t off = sizeof(h);
    memcpy(d->v, buf + off, n * sizeof(double)); off += n * sizeof(double);
    memcpy(d->last_spike, buf + off, n * sizeof(int32_t)); off += n * sizeof(int32_t);
    memcpy(d->refractory, buf + off, n * sizeof(int32_t)); off += n * sizeof(int32_t);
    memcpy(d->fired, buf + off, n * sizeof(uint8_t)); off += n * sizeof(uint8_t);
    memcpy(d->reward_hist, buf + off, win * sizeof(double)); off += win * sizeof(double);

    d->tick = h.tick;
    d->total_spikes = h.total_spikes;
    d->reward_baseline = h.reward_baseline;
    d->reward_hist_head = h.hist_head;
    d->reward_hist_count = h.hist_count;

    free(buf);
    return NEURO_OK;
}

static double syn_credit(const NeuroDyn *d, const SynapseHot *s) {
    uint32_t dt = d->tick - s->last_tick;
    double total = 0.0;
    for (int k = 0; k < d->hp.trace_k; k++)
        total += d->hp.alpha[k] * (double)s->e[k] *
                 pow(d->hp.lambda_trace[k], (double)dt);
    return total;
}

static double stdp_value(const NeuroDyn *d, uint32_t delta) {
    if (d->kern && delta <= d->kern->max_dt) return d->kern->stdp[delta];
    return d->hp.a_plus * exp(-(double)delta / d->hp.tau_stdp);
}

static void trace_update_one(NeuroDyn *d, SynapseHot *s, int pre_f, int post_f) {
    uint32_t dt = d->tick - s->last_tick;
    if (dt > 1) {
        const NeuroDynKernel *kn = d->kern;
        if (kn && dt <= kn->max_dt) {
            size_t stride = (size_t)kn->max_dt + 1;
            for (int k = 0; k < d->hp.trace_k; k++)
                s->e[k] = (float)((double)s->e[k] *
                                  kn->decay[(size_t)k * stride + dt]);
        } else {
            for (int k = 0; k < d->hp.trace_k; k++)
                s->e[k] = (float)((double)s->e[k] *
                                  pow(d->hp.lambda_trace[k], (double)dt - 1.0));
        }
    }

    double val = 0.0;
    if (pre_f && d->last_spike[s->post] >= 0 &&
        (uint32_t)d->last_spike[s->post] < d->tick) {
        val += stdp_value(d, d->tick - (uint32_t)d->last_spike[s->post]);
    }
    if (post_f && d->last_spike[s->pre] >= 0 &&
        (uint32_t)d->last_spike[s->pre] < d->tick) {
        val += stdp_value(d, d->tick - (uint32_t)d->last_spike[s->pre]);
    }

    for (int k = 0; k < d->hp.trace_k; k++) {
        double e = (double)s->e[k] + val;
        if (e > 5.0) e = 5.0;
        if (e < -5.0) e = -5.0;
        s->e[k] = (float)e;
    }
    for (int k = d->hp.trace_k; k < 3; k++) s->e[k] = 0.0f;
    s->last_tick = d->tick;
}

static void update_traces(NeuroDyn *d) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(d->threads > 1) num_threads(d->threads)
#endif
    for (long long i = 0; i < (long long)d->syn_count; i++) {
        SynapseHot *s = &d->syn[i];
        int pre_f = d->fired[s->pre] != 0;
        int post_f = d->fired[s->post] != 0;
        if (!pre_f && !post_f) continue;
        trace_update_one(d, s, pre_f, post_f);
    }
}

/* 只访问本 tick 发放的 pre 的出边与发放 post 的入边；用 last_tick==tick 去重。
 * 出边/入边两阶段各自按发放者分片；阶段间有隐式栅栏，故跨阶段去重安全。 */
static void update_traces_sparse(NeuroDyn *d) {
    const NeuroDynSparse *sp = d->sparse;
    if (!sp) { update_traces(d); return; }
    const int64_t fn = (int64_t)sp->fired_n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(d->threads > 1) num_threads(d->threads)
#endif
    for (int64_t k = 0; k < fn; k++) {
        uint32_t pre = sp->fired_list[k];
        for (uint32_t j = sp->out_off[pre]; j < sp->out_off[pre + 1]; j++) {
            SynapseHot *s = &d->syn[sp->out_idx[j]];
            if (s->last_tick == d->tick) continue;
            trace_update_one(d, s, 1, d->fired[s->post] != 0);
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(d->threads > 1) num_threads(d->threads)
#endif
    for (int64_t k = 0; k < fn; k++) {
        uint32_t post = sp->fired_list[k];
        for (uint32_t j = sp->in_off[post]; j < sp->in_off[post + 1]; j++) {
            SynapseHot *s = &d->syn[sp->in_idx[j]];
            if (s->last_tick == d->tick) continue;
            trace_update_one(d, s, d->fired[s->pre] != 0, 1);
        }
    }
}

static void update_baseline(NeuroDyn *d, double reward) {
    int win = d->hp.baseline_window > 0 ? d->hp.baseline_window : 100;
    d->reward_hist[d->reward_hist_head] = reward;
    d->reward_hist_head = (d->reward_hist_head + 1) % win;
    if (d->reward_hist_count < win) d->reward_hist_count++;

    double sum = 0.0;
    for (int i = 0; i < d->reward_hist_count; i++) sum += d->reward_hist[i];
    d->reward_baseline = d->reward_hist_count > 0
                         ? sum / (double)d->reward_hist_count : 0.0;
}

int ndyn_apply_reward_error(NeuroDyn *d, double err) {
    if (!d || !d->syn) return NEURO_E_BAD_ARG;
    if (!d->train) return NEURO_E_READ_ONLY;

    int changed = 0;
    for (uint64_t i = 0; i < d->syn_count; i++) {
        SynapseHot *s = &d->syn[i];
        if (d->credit_scope &&
            (s->post < d->credit_lo || s->post >= d->credit_hi)) continue;
        if ((s->flags & NEURO_SYN_ER_ELIGIBLE) == 0) continue;
        if (s->flags & NEURO_SYN_FROZEN) continue;

        double credit = syn_credit(d, s);
        if (fabs(credit) <= 1e-8) continue;

        double old_w = (double)s->w;
        double new_w = old_w + d->hp.lr * err * credit;
        if (new_w < d->hp.w_min) new_w = d->hp.w_min;
        if (new_w > d->hp.w_max) new_w = d->hp.w_max;
        if (new_w == old_w) continue;

        if (d->delta_path[0]) {
            float ov = (float)old_w;
            float nv = (float)new_w;
            uint64_t off = i * sizeof(SynapseHot) + offsetof(SynapseHot, w);
            int rc = neuro_delta_append_value(d->delta_path, d->tick,
                                              NEURO_BLOCK_WEIGHT, off,
                                              &ov, &nv, (uint32_t)sizeof(float));
            if (rc != NEURO_OK) return rc;
            d->delta_writes++;
        }
        s->w = (float)new_w;
        changed++;
    }
    return changed;
}

#ifdef __AVX2__
/* 8 路 gather w/post，double 乘加按 lane 顺序写回，与标量逐位一致。 */
static void psp_sparse_avx2(NeuroDyn *d, const SynapseHot *syn) {
    const NeuroDynSparse *sp = d->sparse;
    const float *fbase = (const float *)(const void *)syn;
    const int   *ibase = (const int *)(const void *)syn;
    const __m256d pspv = _mm256_set1_pd(d->hp.psp);
    const __m256i lane_i = _mm256_set1_epi32(1);
    const __m256i lane_w = _mm256_set1_epi32(2);

    for (uint32_t k = 0; k < sp->fired_n; k++) {
        uint32_t pre = sp->fired_list[k];
        uint32_t j = sp->out_off[pre], end = sp->out_off[pre + 1];
        for (; j + 8 <= end; j += 8) {
            __m256i idx = _mm256_loadu_si256((const __m256i *)(const void *)(sp->out_idx + j));
            __m256i fidx = _mm256_add_epi32(_mm256_slli_epi32(idx, 3), lane_i);
            __m256i widx = _mm256_add_epi32(_mm256_slli_epi32(idx, 3), lane_w);
            __m256i post = _mm256_i32gather_epi32(ibase, fidx, 4);
            __m256  wf   = _mm256_i32gather_ps(fbase, widx, 4);
            __m256d w0 = _mm256_cvtps_pd(_mm256_castps256_ps128(wf));
            __m256d w1 = _mm256_cvtps_pd(_mm256_extractf128_ps(wf, 1));
            __m256d v0 = _mm256_mul_pd(w0, pspv);
            __m256d v1 = _mm256_mul_pd(w1, pspv);
            double tmp[8];
            int posts[8];
            _mm256_storeu_pd(tmp, v0);
            _mm256_storeu_pd(tmp + 4, v1);
            _mm256_storeu_si256((__m256i *)(void *)posts, post);
            for (int t = 0; t < 8; t++) d->v[posts[t]] += tmp[t];
        }
        for (; j < end; j++) {
            const SynapseHot *s = &syn[sp->out_idx[j]];
            d->v[s->post] += (double)s->w * d->hp.psp;
        }
    }
}
#endif

int ndyn_step(NeuroDyn *d, const float *external, double reward) {
    if (!d || !d->fired) return NEURO_E_BAD_ARG;
    const SynapseHot *syn = d->train ? d->syn : d->syn_const;
    if (!syn) return NEURO_E_BAD_ARG;

    d->tick++;

    double t0 = 0.0;
    if (d->prof) t0 = ndyn_now_sec();

    /* Step1: 上一个 tick 的发放累加突触电流。 */
    if (d->sparse_mode) {
        const NeuroDynSparse *sp = d->sparse;
#ifdef __AVX2__
        if (d->psp_avx2) {
            psp_sparse_avx2(d, syn);
        } else
#endif
        {
            for (uint32_t k = 0; k < sp->fired_n; k++) {
                uint32_t pre = sp->fired_list[k];
                for (uint32_t j = sp->out_off[pre]; j < sp->out_off[pre + 1]; j++) {
                    const SynapseHot *s = &syn[sp->out_idx[j]];
                    d->v[s->post] += (double)s->w * d->hp.psp;
                }
            }
        }
    } else if (d->threads > 1 && d->sparse) {
        /* 按 post 分片：in-CSR 组内下标升序 ⇒ 每个 v[post] 的加法次序与串行相同。 */
        const NeuroDynSparse *sp = d->sparse;
        const double psp = d->hp.psp;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(d->threads)
#endif
        for (long long p = 0; p < (long long)d->neuron_count; p++) {
            double acc = d->v[p];
            for (uint32_t j = sp->in_off[p]; j < sp->in_off[p + 1]; j++) {
                const SynapseHot *s = &syn[sp->in_idx[j]];
                if (d->fired[s->pre]) acc += (double)s->w * psp;
            }
            d->v[p] = acc;
        }
    } else {
        for (uint64_t i = 0; i < d->syn_count; i++) {
            const SynapseHot *s = &syn[i];
            if (d->fired[s->pre])
                d->v[s->post] += (double)s->w * d->hp.psp;
        }
    }
    if (d->prof) {
        double t = ndyn_now_sec();
        d->prof->psp_s += t - t0;
        t0 = t;
    }
    if (external) {
        for (uint32_t i = 0; i < d->neuron_count; i++)
            d->v[i] += (double)external[i];
    }
    if (d->prof) {
        double t = ndyn_now_sec();
        d->prof->input_s += t - t0;
        t0 = t;
    }

    /* Step2: 清零本 tick 发放标志。 */
    memset(d->fired, 0, (size_t)d->neuron_count);
    if (d->sparse_mode) d->sparse->fired_n = 0;

    /* Step3: 衰减 + 发放判定（按神经元分片；整数归约精确）。 */
    int spikes = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(d->threads > 1) num_threads(d->threads) reduction(+:spikes)
#endif
    for (long long i = 0; i < (long long)d->neuron_count; i++) {
        if (d->refractory[i] > 0) {
            d->refractory[i]--;
            d->v[i] = d->hp.rest;
            continue;
        }
        d->v[i] = d->v[i] * d->hp.decay + d->hp.rest * (1.0 - d->hp.decay);
        if (d->v[i] >= d->hp.threshold) {
            d->fired[i] = 1;
            d->last_spike[i] = (int32_t)d->tick;
            d->refractory[i] = d->hp.refractory_ticks;
            d->v[i] = d->hp.rest;
            spikes++;
        }
    }
    d->total_spikes += (uint64_t)spikes;
    if (d->sparse_mode) {
        /* 串行重建，保证 fired_list 严格升序（与串行路径一致）。 */
        uint32_t fn = 0;
        for (uint32_t i = 0; i < d->neuron_count; i++)
            if (d->fired[i]) d->sparse->fired_list[fn++] = i;
        d->sparse->fired_n = fn;
    }
    if (d->prof) {
        double t = ndyn_now_sec();
        d->prof->threshold_s += t - t0;
        t0 = t;
    }

    if (d->train) {
        if (d->sparse_mode) update_traces_sparse(d);
        else update_traces(d);
        if (d->prof) {
            double t = ndyn_now_sec();
            d->prof->trace_s += t - t0;
            t0 = t;
        }
        if (reward != 0.0) {
            double err = reward - d->reward_baseline;
            int rc = ndyn_apply_reward_error(d, err);
            if (rc < 0) return rc;
            update_baseline(d, reward);
            if (d->prof) {
                double t = ndyn_now_sec();
                d->prof->reward_s += t - t0;
                t0 = t;
            }
        }
    }
    if (d->prof) d->prof->ticks++;
    return spikes;
}

uint64_t ndyn_spike_count(const NeuroDyn *d) {
    return d ? d->total_spikes : 0;
}

/* M8.5：GPU 提供 fired/last_spike，CPU 只推进 trace 与 reward。
 * 与 ndyn_step 的 trace/reward 尾段逐位等价（同一批 static 函数）。 */
int ndyn_step_trace_only(NeuroDyn *d, const uint8_t *fired,
                         const int32_t *last_spike, uint32_t tick,
                         double reward) {
    if (!d || !d->fired) return NEURO_E_BAD_ARG;
    if (fired && fired != d->fired)
        memcpy(d->fired, fired, (size_t)d->neuron_count);
    if (last_spike && last_spike != d->last_spike)
        memcpy(d->last_spike, last_spike,
               (size_t)d->neuron_count * sizeof(int32_t));
    d->tick = tick;
    if (!d->train) return 0;

    update_traces(d);
    if (reward != 0.0) {
        double err = reward - d->reward_baseline;
        int rc = ndyn_apply_reward_error(d, err);
        if (rc < 0) return rc;
        update_baseline(d, reward);
    }
    return 0;
}