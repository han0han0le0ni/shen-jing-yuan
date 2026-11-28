# 检查点事务化报告：metadata 摘要 + CRC 刷新（2026-11-29）

> 承接预注册 `audit/checkpoint_txn_prereg_2026-11-29.md`（E1–E6）。
> **阈值零变更**；`format_version` 仍 1；**未新增块类型、未改头部布局**；冻结文件零改动。
> 复算入口：`build_m6_txn.ps1`（**55 checks / 0 failed**）。

## 1. 结论

E1–E6 全部通过。容器 metadata 冷块前 48 B 写入 `"NDMETA01"` 摘要，检查点前刷新所有未压缩块
CRC，恢复时先只读比对摘要再替换容器。M6 前置件登记的两条决策点（容器不存 tick、恢复不校验
块 CRC）**关闭**：现在「同参数、不同 tick」的错配会被明确拒绝，而不是悄悄用错状态。

边界不变：这是**检测并拒绝**，不是跨文件原子提交。

## 2. 实现

### 2.1 摘要布局（48 B，metadata 冷块前缀）

| 偏移 | 字段 | 值/含义 |
|---|---|---|
| 0 | `magic[8]` | `NDMETA01` |
| 8 | `meta_version` | 1 |
| 12 | `state_version` | 侧车版本（1） |
| 16 | `state_crc32` | 侧车末尾 CRC32 |
| 20 | `state_bytes` | 侧车文件长度 |
| 24 | `tick` | 侧车对应 tick |
| 28 | `reserved0` | 0 |
| 32 | `syn_count` | u64 突触数 |
| 40 | `neuron_count` | 神经元数 |
| 44 | `reserved1` | 0 |

`_Static_assert(sizeof(NeuroMetaSummary) == 48)`。要求 metadata `raw_size ≥ 48` 且未压缩，
否则 `NEURO_E_UNSUPPORTED`。

### 2.2 保存

`forge_checkpoint_state`：先 `meta_probe`（容量不足直接失败，避免部分写入）→ `ndyn_state_encode`
到内存 → 写摘要 → `neuro_io_refresh_crc` → `neuro_io_flush` → `neuro_checkpoint_write` →
`ndyn_state_write`。

### 2.3 恢复

`forge_restore_state`：以只读 + `VERIFY_CRC` 打开检查点 → `meta_read` → `ndyn_state_info` →
逐字段比对（`state_version/state_crc32/state_bytes/tick/syn_count/neuron_count`）→ 不符即
`NEURO_E_STATE_MISMATCH`（**此时尚未触碰当前映射与运行体**）→ 替换容器 → 以
`WRITABLE|VERIFY_CRC` 重新映射 → 复核摘要 → 校验 `syn_count/neuron_count` → 重绑 → `ndyn_load_state`。

注：预注册写的是「恢复容器后再读摘要」，实现改为「先只读探测检查点再恢复」，以满足 E2 的
「不修改当前运行体」；比对字段与失败码不变。

## 3. 验收结果

| 编号 | 项 | 实测 |
|---|---|---|
| E1 | 摘要一致 | `tick=20 / crc=c1c3f905 / bytes=5396 / syn=4096 / neuron=256`，与侧车头逐字段相等 |
| E2 | 错配拒绝 | 新容器+旧侧车、旧容器+新侧车均 `NEURO_E_STATE_MISMATCH`；tick=40 与 `v[]` 逐位不变；正确对恢复 tick=20 |
| E3 | 检查点自洽 | 检查点容器 `VERIFY_CRC` 打开成功；工作容器全部块 `neuro_io_verify_crc` 通过 |
| E4 | 全状态回滚 | 恢复→再跑 20 tick：`diff_parts=0`、`max|Δw|=0`、tick=40、spikes=2126 |
| E5 | 无 metadata | 0 B（无块）与 16 B（过短）均 `NEURO_E_UNSUPPORTED`，检查点/侧车均未生成 |
| E6 | 回归 | M0 96/0、M5a 128/0、M5b 42/0、M5c 48/0、M6-prep 46/0；6 个冻结哈希不变 |

E1 摘要中的 `crc=c1c3f905` 与侧车文件末尾 CRC 相同，说明摘要绑定的是实际落盘字节；E4 两次
20 tick 重放逐位相等，说明 tick/`v/last_spike/refractory/fired/基线` 与权重全部被侧车+容器覆盖。

## 4. 冻结哈希（前后一致）

```
827C7083E2E44131  brain_b2/benchmark2_core.c
B83D69EB557F2147  brain_b2/benchmark2_core.h
5F55F2DB97FF748D  host_b2/benchmark2_host.cpp
F36110F6D7A66BD1  core/container_neuro.h
10423E94417F3D0E  core/neuro_types.h
8660D004EF21A093  core/seed_bundle.c
```

`forge_tool.exe` 的 `forge_*` 导出符号由 6 增至 8（新增 `forge_checkpoint_state` /
`forge_restore_state`），`play.exe` 仍为 0；B4 符号隔离仍通过（预注册要求 ≥1）。

## 5. 改动文件

- `runtime/neuro_forge.c`：48 B 摘要读写、事务化保存/恢复。
- `runtime/neuro_forge.h`：上一轮已声明两个入口（本轮无接口变化）。
- `runtime/neuro_dyn.{h,c}`：上一轮新增 `ndyn_state_encode/write/info`，本轮沿用。
- `core/neuro_io.{h,c}`：上一轮新增 `neuro_io_flush` / `neuro_io_refresh_crc` 与状态错误码。
- `core/test_m6_prep.c`：容器构造加入 64 B metadata 冷块（否则新保存路径会拒绝）。
- `core/test_m6_txn.c`、`build_m6_txn.ps1`：新增 E1–E5 验收。
- `spec/judgments.md` §6.133 / v1.132；`spec/neuro_header.md` §6/§7/§10.1。

## 6. 限制（与预注册一致）

1. 仅检测并拒绝错配；容器与侧车两次 rename 之间崩溃仍会留下错配（但下次恢复必然被拒）。
2. metadata 前 48 B 被摘要占用；调用方自定义 metadata 必须保留该前缀。
3. CRC 刷新会改变检查点与工作容器的区块表 `crc32`，属检查点语义的一部分。
4. 侧车仍为同构建/同架构原生字节，约 21 B/神经元，无压缩/认证。
5. B3 Python 栈未移植；Zstd 冷数据分块未实现（压缩块仍明确返回 `NEURO_E_UNSUPPORTED`）。
