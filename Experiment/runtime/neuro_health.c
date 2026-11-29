#include "neuro_health.h"

#include <stdarg.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "neuro_io.h"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <io.h>
#endif

typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
    int    ok;
} JOut;

static void j_raw(JOut *j, const char *s) {
    size_t n = strlen(s);
    if (!j->ok || j->len + n + 1 > j->cap) { j->ok = 0; return; }
    memcpy(j->buf + j->len, s, n);
    j->len += n;
    j->buf[j->len] = '\0';
}

static void j_fmt(JOut *j, const char *fmt, ...) {
    if (!j->ok) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(j->buf + j->len, j->cap - j->len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= j->cap - j->len) { j->ok = 0; return; }
    j->len += (size_t)n;
}

static void j_escape(JOut *j, const char *s) {
    if (!s) s = "";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (c == '"')       j_raw(j, "\\\"");
        else if (c == '\\') j_raw(j, "\\\\");
        else if (c == '\n') j_raw(j, "\\n");
        else if (c == '\r') j_raw(j, "\\r");
        else if (c == '\t') j_raw(j, "\\t");
        else if (c < 0x20)  j_fmt(j, "\\u%04x", (unsigned)c);
        else {
            char one[2] = { (char)c, '\0' };
            j_raw(j, one);
        }
    }
}

static void j_str(JOut *j, const char *s) {
    j_raw(j, "\"");
    j_escape(j, s);
    j_raw(j, "\"");
}

int neuro_health_line(const NeuroHealth *h, uint32_t seq, char *buf, size_t cap) {
    if (!h || !h->cmd || !buf || cap == 0) return NEURO_E_BAD_ARG;
    JOut j = { buf, cap, 0, 1 };
    buf[0] = '\0';

    j_raw(&j, "{\"schema\":");
    j_str(&j, NEURO_HEALTH_SCHEMA);
    j_fmt(&j, ",\"seq\":%u,\"cmd\":", seq);
    j_str(&j, h->cmd);
    j_fmt(&j, ",\"ok\":%s,\"exit\":%d,\"seed\":%llu,\"stage\":%u,\"n_pairs\":%u",
          h->ok ? "true" : "false", h->exit_code,
          (unsigned long long)h->seed, h->stage, h->n_pairs);
    j_fmt(&j, ",\"before\":%.9f,\"after\":%.9f,\"ece_after\":%.9f",
          h->before, h->after, h->ece_after);
    j_fmt(&j, ",\"temp_after\":%.1f,\"clean_after\":%.9f,\"clean_inter\":%.9f",
          (double)h->temp_after, h->clean_after, h->clean_inter);
    j_fmt(&j, ",\"noisy_inter\":%.9f,\"writes\":%u,\"crc_w\":\"%08x\"",
          h->noisy_inter, h->writes, h->crc_weight);
    j_fmt(&j, ",\"container_bytes\":%llu,\"wall_ms\":%.0f,\"rss_peak_mb\":%.1f",
          (unsigned long long)h->container_bytes, h->wall_ms, h->rss_peak_mb);
    j_raw(&j, ",\"ckpt\":");
    j_str(&j, h->ckpt ? h->ckpt : "");
    j_raw(&j, ",\"state\":");
    j_str(&j, h->state ? h->state : "");
    j_fmt(&j, ",\"readonly\":%s,\"play_acc\":%.9f,\"note\":",
          h->readonly ? "true" : "false", h->play_acc);
    j_str(&j, h->note ? h->note : "");
    j_raw(&j, "}");

    if (!j.ok) { buf[0] = '\0'; return NEURO_E_BAD_ARG; }
    return NEURO_OK;
}

int neuro_health_count(const char *path) {
    if (!path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;   /* 不存在视为 0 行 */
    int lines = 0;
    int c;
    while ((c = fgetc(f)) != EOF)
        if (c == '\n') lines++;
    int err = ferror(f);
    fclose(f);
    return err ? -1 : lines;
}

int neuro_health_append(const char *path, const NeuroHealth *h,
                        uint32_t *seq_out) {
    if (!path || !h) return NEURO_E_BAD_ARG;
    int count = neuro_health_count(path);
    if (count < 0) return NEURO_E_IO;
    uint32_t seq = (uint32_t)count + 1u;

    char line[1024];
    int rc = neuro_health_line(h, seq, line, sizeof(line));
    if (rc != NEURO_OK) return rc;

    FILE *f = fopen(path, "ab");
    if (!f) return NEURO_E_IO;
    size_t n = strlen(line);
    int ok = fwrite(line, 1, n, f) == n;
    ok = ok && fputc('\n', f) != EOF;
    if (ok) ok = fflush(f) == 0;
#ifdef _WIN32
    if (ok && _commit(_fileno(f)) != 0) ok = 0;
#else
    if (ok && fsync(fileno(f)) != 0) ok = 0;
#endif
    if (fclose(f) != 0) ok = 0;
    if (!ok) return NEURO_E_IO;
    if (seq_out) *seq_out = seq;
    return NEURO_OK;
}

uint32_t neuro_health_abi_version(void) { return NEURO_HEALTH_ABI_VERSION; }

/* ---------------------------------------------------------------- v2 (M9.5) */

int neuro_weight_stats(const SynapseHot *syn, uint64_t count,
                       NeuroWeightStats *out) {
    if (!out) return NEURO_E_BAD_ARG;
    memset(out, 0, sizeof(*out));
    if (count == 0) return NEURO_OK;
    if (!syn) return NEURO_E_BAD_ARG;

    double sum = 0.0, sum2 = 0.0;
    float mn = syn[0].w, mx = syn[0].w;
    for (uint64_t i = 0; i < count; i++) {
        double w = (double)syn[i].w;
        sum += w;
        sum2 += w * w;
        if (syn[i].w < mn) mn = syn[i].w;
        if (syn[i].w > mx) mx = syn[i].w;
    }
    double mean = sum / (double)count;
    double var = sum2 / (double)count - mean * mean;
    if (var < 0.0) var = 0.0;
    out->n = count;
    out->mean = mean;
    out->sd = sqrt(var);
    out->min = (double)mn;
    out->max = (double)mx;
    return NEURO_OK;
}

int neuro_health_line_v2(const NeuroHealthV2 *h, uint32_t seq,
                         char *buf, size_t cap) {
    if (!h || !buf || cap == 0) return NEURO_E_BAD_ARG;
    JOut j = { buf, cap, 0, 1 };
    buf[0] = '\0';

    j_raw(&j, "{\"schema\":");
    j_str(&j, NEURO_HEALTH_SCHEMA_V2);
    j_fmt(&j, ",\"seq\":%u,\"op\":", seq);
    j_str(&j, h->op ? h->op : "stats");
    j_fmt(&j, ",\"ok\":%s,\"path\":", h->ok ? "true" : "false");
    j_str(&j, h->path ? h->path : "");
    j_fmt(&j, ",\"stage\":%u,\"readonly\":%s",
          h->stage, h->readonly ? "true" : "false");
    j_fmt(&j, ",\"container_bytes\":%llu,\"crc_weight\":\"%08x\"",
          (unsigned long long)h->container_bytes, h->crc_weight);
    j_fmt(&j, ",\"synapses\":%llu,\"w_mean\":%.6f,\"w_sd\":%.6f,"
              "\"w_min\":%.6f,\"w_max\":%.6f",
          (unsigned long long)h->synapses, h->w_mean, h->w_sd,
          h->w_min, h->w_max);
    j_fmt(&j, ",\"elapsed_ms\":%.1f,\"rss_peak_mb\":%.1f",
          h->elapsed_ms, h->rss_peak_mb);
    j_raw(&j, "}");

    if (!j.ok) { buf[0] = '\0'; return NEURO_E_BAD_ARG; }
    return NEURO_OK;
}

int neuro_health_append_v2(const char *path, const NeuroHealthV2 *h,
                           uint32_t *seq_out) {
    if (!path || !h) return NEURO_E_BAD_ARG;
    int count = neuro_health_count(path);
    if (count < 0) return NEURO_E_IO;
    uint32_t seq = (uint32_t)count + 1u;

    char line[1024];
    int rc = neuro_health_line_v2(h, seq, line, sizeof(line));
    if (rc != NEURO_OK) return rc;

    FILE *f = fopen(path, "ab");
    if (!f) return NEURO_E_IO;
    size_t n = strlen(line);
    int ok = fwrite(line, 1, n, f) == n;
    ok = ok && fputc('\n', f) != EOF;
    if (ok) ok = fflush(f) == 0;
#ifdef _WIN32
    if (ok && _commit(_fileno(f)) != 0) ok = 0;
#else
    if (ok && fsync(fileno(f)) != 0) ok = 0;
#endif
    if (fclose(f) != 0) ok = 0;
    if (!ok) return NEURO_E_IO;
    if (seq_out) *seq_out = seq;
    return NEURO_OK;
}
