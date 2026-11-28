/* config_digest 实现。 */
#include "config_digest.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

void neuro_cfg_init(NeuroConfigDigest *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
}

static int key_valid(const char *k) {
    if (!k) return 0;
    size_t n = strlen(k);
    if (n == 0 || n >= NEURO_CFG_KEY_MAX) return 0;
    for (size_t i = 0; i < n; i++) {
        char ch = k[i];
        int ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
                 ch == '_' || ch == '.';
        if (!ok) return 0;
    }
    return 1;
}

static NeuroCfgEntry *cfg_slot(NeuroConfigDigest *c, const char *key) {
    if (!c || c->error) return NULL;
    if (!key_valid(key)) { c->error = -1; return NULL; }
    for (uint32_t i = 0; i < c->n; i++)
        if (strcmp(c->e[i].key, key) == 0) { c->error = -2; return NULL; }
    if (c->n >= NEURO_CFG_MAX_ENTRIES) { c->error = -3; return NULL; }
    NeuroCfgEntry *s = &c->e[c->n++];
    memset(s, 0, sizeof(*s));
    strcpy(s->key, key);
    return s;
}

/* 本地错误码：与容器错误码解耦，统一返回负值即可。 */
#define NEURO_CFG_E (-1)

static int cfg_add(NeuroConfigDigest *c, const char *key, NeuroCfgKind kind,
                   int64_t i, uint64_t u, double r, const char *str) {
    NeuroCfgEntry *s = cfg_slot(c, key);
    if (!s) return NEURO_CFG_E;
    s->kind = kind;
    s->i = i;
    s->u = u;
    s->r = r;
    if (str) {
        size_t n = strlen(str);
        if (n >= NEURO_CFG_STR_MAX) { c->error = -4; return NEURO_CFG_E; }
        memcpy(s->s, str, n + 1);
    }
    return 0;
}

int neuro_cfg_add_int(NeuroConfigDigest *c, const char *key, int64_t v) {
    return cfg_add(c, key, NEURO_CFG_INT, v, 0, 0.0, NULL);
}

int neuro_cfg_add_uint(NeuroConfigDigest *c, const char *key, uint64_t v) {
    return cfg_add(c, key, NEURO_CFG_UINT, 0, v, 0.0, NULL);
}

int neuro_cfg_add_real(NeuroConfigDigest *c, const char *key, double v) {
    return cfg_add(c, key, NEURO_CFG_REAL, 0, 0, v, NULL);
}

int neuro_cfg_add_str(NeuroConfigDigest *c, const char *key, const char *v) {
    if (!v) return NEURO_CFG_E;
    /* 字符串只允许可打印 ASCII，避免换行破坏行格式。 */
    for (const char *p = v; *p; p++) {
        unsigned char ch = (unsigned char)*p;
        if (ch < 0x20 || ch > 0x7E) return NEURO_CFG_E;
    }
    return cfg_add(c, key, NEURO_CFG_STR, 0, 0, 0.0, v);
}

static int entry_line(const NeuroCfgEntry *s, char *buf, size_t cap) {
    int n = 0;
    switch (s->kind) {
    case NEURO_CFG_INT:
        n = snprintf(buf, cap, "%s=i:%lld\n", s->key, (long long)s->i);
        break;
    case NEURO_CFG_UINT:
        n = snprintf(buf, cap, "%s=u:%llu\n", s->key, (unsigned long long)s->u);
        break;
    case NEURO_CFG_REAL: {
        char tmp[64];
        snprintf(tmp, sizeof(tmp), "%.17g", s->r);
        for (char *p = tmp; *p; p++) if (*p == ',') *p = '.';  /* 区域设置保护 */
        n = snprintf(buf, cap, "%s=r:%s\n", s->key, tmp);
        break;
    }
    case NEURO_CFG_STR:
        n = snprintf(buf, cap, "%s=s:%s\n", s->key, s->s);
        break;
    default:
        return -1;
    }
    if (n < 0 || (size_t)n >= cap) return -1;
    return n;
}

int neuro_cfg_serialize(const NeuroConfigDigest *c, char *buf, size_t cap) {
    if (!c || !buf || cap == 0) return -1;
    if (c->error) return -1;

    const NeuroCfgEntry *order[NEURO_CFG_MAX_ENTRIES];
    for (uint32_t i = 0; i < c->n; i++) order[i] = &c->e[i];
    /* 小规模插入排序，避免 qsort 对指针数组的类型转换依赖。 */
    for (uint32_t i = 1; i < c->n; i++) {
        const NeuroCfgEntry *cur = order[i];
        uint32_t j = i;
        while (j > 0 && strcmp(order[j - 1]->key, cur->key) > 0) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = cur;
    }

    size_t off = 0;
    for (uint32_t i = 0; i < c->n; i++) {
        int n = entry_line(order[i], buf + off, cap - off);
        if (n < 0) return -1;
        off += (size_t)n;
    }
    return (int)off;
}

int neuro_cfg_final(const NeuroConfigDigest *c, uint8_t out[8]) {
    if (!c || !out) return NEURO_CFG_E;
    char buf[NEURO_CFG_MAX_ENTRIES * 260];
    int n = neuro_cfg_serialize(c, buf, sizeof(buf));
    if (n < 0) return NEURO_CFG_E;

    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < n; i++) {
        h ^= (uint64_t)(unsigned char)buf[i];
        h *= 0x100000001b3ULL;
    }
    for (int i = 0; i < 8; i++) out[i] = (uint8_t)(h >> (8 * i));
    return 0;
}