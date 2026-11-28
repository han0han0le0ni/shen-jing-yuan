/* config_digest：配置摘要（参数 + 宏 + 编译器/选项）的规范化哈希。
 *
 * 规范见 spec/neuro_header.md §9 / audit/m5b_prereg_2026-11-29.md §2：
 * 每项序列化为 "<key>=<kind>:<value>\n"，按 key 升序后做 FNV-1a 64，
 * 输出 8 字节小端。加入顺序不影响结果；重复键拒绝。
 */
#ifndef NEURO_CONFIG_DIGEST_H
#define NEURO_CONFIG_DIGEST_H

#include <stdint.h>
#include <stddef.h>

#define NEURO_CFG_MAX_ENTRIES 64
#define NEURO_CFG_KEY_MAX     32
#define NEURO_CFG_STR_MAX     192

typedef enum {
    NEURO_CFG_INT  = 0,
    NEURO_CFG_UINT = 1,
    NEURO_CFG_REAL = 2,
    NEURO_CFG_STR  = 3
} NeuroCfgKind;

typedef struct {
    char         key[NEURO_CFG_KEY_MAX];
    NeuroCfgKind kind;
    int64_t      i;
    uint64_t     u;
    double       r;
    char         s[NEURO_CFG_STR_MAX];
} NeuroCfgEntry;

typedef struct {
    NeuroCfgEntry e[NEURO_CFG_MAX_ENTRIES];
    uint32_t      n;
    int           error;   /* 非 0 后 final 一律失败 */
} NeuroConfigDigest;

void neuro_cfg_init(NeuroConfigDigest *c);
int  neuro_cfg_add_int(NeuroConfigDigest *c, const char *key, int64_t v);
int  neuro_cfg_add_uint(NeuroConfigDigest *c, const char *key, uint64_t v);
int  neuro_cfg_add_real(NeuroConfigDigest *c, const char *key, double v);
int  neuro_cfg_add_str(NeuroConfigDigest *c, const char *key, const char *v);

/* 序列化后的规范化文本长度（不含 NUL），失败返回负错误码。 */
int  neuro_cfg_serialize(const NeuroConfigDigest *c, char *buf, size_t cap);
/* 8 字节摘要，成功返回 NEURO_OK。 */
int  neuro_cfg_final(const NeuroConfigDigest *c, uint8_t out[8]);

#endif /* NEURO_CONFIG_DIGEST_H */