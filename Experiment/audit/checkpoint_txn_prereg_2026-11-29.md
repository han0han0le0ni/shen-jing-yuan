# 检查点事务化预注册：metadata 摘要 + CRC 刷新（2026-11-29）

> 承接 `audit/m6_prep_2026-11-29.md` §4 第 2、4 条。
> **阈值零变更**；`format_version` 仍 1；**不新增块类型、不改头部布局**；冻结代码零改动。
> 本文件先于实现写定。

## 1. 方案

容器已有 `metadata` 冷块（类型 2，通用字节块），本轮在其中写一段固定摘要，把
「容器 ↔ 侧车」绑定为可检测的一对：

| 偏移 | 字段 | 说明 |
|---|---|---|
| 0 | `magic[8]` | `NDMETA01` |
| 8 | `meta_version` u32 | 1 |
| 12 | `state_version` u32 | 1 |
| 16 | `state_crc32` u32 | 侧车 CRC（即侧车末尾 4 B 的值） |
| 20 | `state_bytes` u32 | 侧车文件长度 |
| 24 | `tick` u32 | 侧车对应 tick |
| 28 | `reserved0` u32 | 0 |
| 32 | `syn_count` u64 | 突触数 |
| 40 | `neuron_count` u32 | 神经元数 |
| 44 | `reserved1` u32 | 0 |

共 48 B；要求 metadata 块 `raw_size ≥ 48` 且未压缩，否则
`forge_checkpoint_state` 返回 `NEURO_E_UNSUPPORTED`（不静默降级）。

**检查点顺序**：

1. 编码侧车到内存 → 得到 `state_crc32/state_bytes/tick/syn/neuron`；
2. 写 metadata 摘要；
3. `neuro_io_refresh_crc`：重算所有未压缩块的 CRC32 并回写区块表项；
4. `FlushViewOfFile` + `FlushFileBuffers`；
5. 容器原子复制到检查点；
6. 侧车原子写入。

**恢复顺序**：原子恢复容器 → 以 `VERIFY_CRC` 重新打开 → 读 metadata 摘要 →
读侧车头部（`ndyn_state_info`）→ 逐字段比对（tick/CRC/bytes/syn/neuron/版本）→
重绑突触 → 加载侧车。任一不符返回 `NEURO_E_STATE_MISMATCH`。

**事务性**：容器与侧车是两次 rename；若中间崩溃，二者摘要不一致，恢复时必然被拒绝，
不会「悄悄用错状态」。这是本轮的保证边界（检测并拒绝），不是跨文件原子提交。

## 2. 验收项（全部必须通过）

| 编号 | 项 | 通过口径 |
|---|---|---|
| E1 | 摘要一致 | 正确检查点+侧车恢复成功；metadata 中 tick/CRC/bytes/syn/neuron 与侧车头部逐字段相等 |
| E2 | 错配拒绝 | 新容器+旧侧车、旧容器+新侧车两种组合均返回 `NEURO_E_STATE_MISMATCH`，且不修改当前运行体 |
| E3 | 检查点自洽 | 检查点容器直接以 `VERIFY_CRC` 打开成功（所有未压缩块 CRC 已刷新） |
| E4 | 全状态回滚 | 带 metadata 的检查点→跑 20 tick→恢复→再跑 20 tick：权重与神经元状态逐位相等，`max|Δ|=0` |
| E5 | 无 metadata 拒绝 | 无 metadata 块（或 <48 B/压缩）时 `forge_checkpoint_state` 返回 `NEURO_E_UNSUPPORTED` |
| E6 | 回归 | M0 96/0、M5a 128/0、M5b 42/0、M5c 48/0、M6-prep 46/0；6 个冻结哈希不变 |

## 3. 失败动作

任一项不通过：登记「检查点事务化未闭环」与失败项，不调参、不放宽口径；
M6 前置件及其之前结论不变；B1/B2/B3 判据与状态不变。

## 4. 边界

- 仅检测并拒绝错配，**不提供**跨文件原子提交；要做到「要么全旧要么全新」需容器内嵌状态或日志。
- metadata 摘要占用容器 metadata 块前 48 B；调用方自定义 metadata 时必须保留这段前缀。
- CRC 刷新会改变检查点内区块表项的 `crc32`，这是检查点语义的一部分；工作容器的块 CRC 也随之更新。
- B3 Python 栈仍未移植；Zstd 仍未实现。