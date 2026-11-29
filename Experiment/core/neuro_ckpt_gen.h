/* M9.2：检查点代目录轮转（单次目录 rename 提交）。
 *
 * 布局：<root>/g%08u/{container.neuro, state.b3s}
 * 提交：两文件写入 gNNNNNNNN.tmp/ 并 fsync，随后单次 rename 目录；
 *       成功后删除超出 keep 的旧代。因此不存在可见的「容器新、侧车旧」半代。
 * 选择：latest() 从高到低调用调用方提供的绑定校验，第一个通过者即当前代。
 */
#ifndef NEURO_CKPT_GEN_H
#define NEURO_CKPT_GEN_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 返回 NEURO_OK 表示容器/侧车可配对。 */
typedef int (*NeuroPairCheck)(const char *container, const char *state,
                              void *ctx);

#define NEURO_CKPT_NAMES 64

int neuro_ckpt_commit(const char *root, uint32_t tag,
                      const char *src_container, const char *src_state,
                      int keep, char *out_dir, size_t out_len);

int neuro_ckpt_latest(const char *root, NeuroPairCheck check, void *ctx,
                      char *container_out, size_t c_len,
                      char *state_out, size_t s_len,
                      uint32_t *tag_out);

int neuro_ckpt_prune(const char *root, int keep);

#ifdef __cplusplus
}
#endif

#endif /* NEURO_CKPT_GEN_H */
