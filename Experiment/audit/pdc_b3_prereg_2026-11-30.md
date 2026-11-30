# PDc 接入 B3 预注册（2026-11-30）

> 承接 `audit/pdc_runtime_prereg_2026-11-29.md`（模块已运行时化，未接入 B3）。
> 基线 `main@9db7515`（v1.161）。**判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；
> 不新增块类型、不改头部布局、不破 ABI v1。B3 默认路径（rate + idf）必须逐位不变。

## 1. 目标

把 `runtime/neuro_pdc.*` 接到 `runtime/neuro_b3.c` 的**读出路径**，作为默认关闭的编译期开关
`NEURO_B3_PDC`（缺省 0）。开关关闭时，生成的二进制与改动前逐位一致；开关打开时，B3 的
评估/统计读出改用 PDc 后验，但训练、睡眠、idf、容器写入路径不变。

## 2. PDc 表来源（接入前必须写清）

| PDc 字段 | 来源 | 说明 |
|---|---|---|
| `neuron` | 块 7 类行 `W_out[k][j]` 的列下标 j | 与 B3 E 群神经元全局下标一致 |
| `class_id` | k（0..N_LAB-1） | N_LAB=10 |
| `weight` | `W_out[k][j] / (‖W_out[k]‖₂ · T_STEPS)` | 行归一化与 `neuro_dec_score` 同口径；除 `T_STEPS` 把「计数」换算回「速率」 |
| `baseline` | `0.0f` | `b3_encode` 从 v=0 起、仅由输入电流驱动，无自发放电；基线按 0 登记 |
| `T_dec` | `T_STEPS = 40` | 与 `b3_encode` 的积分窗一致 |
| `class_count` | `N_LAB = 10` | 与块 7 类行数一致 |
| `table_count` | `N_LAB · E_NEU = 81,920` | 全表展开，不使用装箱 |

**计数来源**：`b3_encode` 在 `net->counts[j]` 中累积整 tick 脉冲数（0..40），
`net->a[j] = counts[j]/T_STEPS`。读出侧由 `a` 精确还原计数：
`counts[j] = (uint32_t)(a[j] * T_STEPS + 0.5f)`（a 为整数除以 40 的浮点商，还原无歧义）。

**派生结论**：`weight·counts = W_out/‖W_out‖ · a`，即 PDc 打分与 rate 打分在数学上同值；
实现层用 float 累加（PDc）对 double 累加（rate），只允许末位浮点差，不允许 argmax 分歧。

## 3. 开关与边界

- 编译期宏 `NEURO_B3_PDC`，默认 0；打开时新增符号 `neuro_b3_set_decode_mode(uint32_t)`：
  0=rate（默认）、1=PDc、其余 `NEURO_E_BAD_ARG`。新符号只增不改，ABI v1 不变。
- 开关只作用于 `b3_clean_stats` 与 `b3_make_eval`（评估/统计读出）；
  `b3_online`、`b3_interference`、`b3_sleep_and_idf`、`b3_sync_w`、容器写入**不动**。
- 表在每次读出前由内存 `net->w` 同步（O(N_LAB·E_NEU)），不落盘、不进容器、不进 config digest。
- 不改 `b3_cfg_digest`：解码模式是读出期选项，不改变容器架构参数；开启态生成的容器仅作诊断，
  不得与 rate 态容器混用或用于既有判据。
- `tools/b3_play.c` 不接 PDc（只读 play 保持 rate 口径）。

## 4. 验收项（Q1–Q6）

| 编号 | 项 | 通过口径 |
|---|---|---|
| Q1 | 默认路径逐位不变 | 不定义宏时，`build_pdc.ps1` 全过：M7.2 PASS、M0 96/0、M5 128/0、M5b 42/0、M5c 48/0、M6-prep 46/0、M6-txn 55/0；6 冻结哈希不变 |
| Q2 | 模块级等价 | `tests/pdc.c` 的 `CHECKS 42 FAIL 0` 与 `mismatch=0` 保持；PDc 后验与 `core/decode_pdc.h` 逐位相等 |
| Q3 | 开关可构建 | `-DNEURO_B3_PDC=1` 时 `b3_m71` 可编译链接（新增 `runtime/neuro_pdc.c`），rate 模式行为不受影响 |
| Q4 | 开启态读数 | PDc 态 train 到 stage=3；`clean_before/after`、`before/after` 与 rate 态逐项相等（容差 1e-6）；`crc_w` 相等（训练路径未改） |
| Q5 | 改动面 | 只改 `runtime/neuro_b3.c`、`runtime/neuro_b3.h`、`tools/b3_m71.c`，新增 `tests/`、`build_pdc_b3.ps1`、`audit/*`；`core/`、`ref/b3/`、冻结文件零改动 |
| Q6 | 容器 | `format_version=1`、块类型 {2,3,6,7,9}、块数 5；不新增块、不改头部；PDc 态容器 SHA 允许因校准温度/ECE 不同而不同，须如实登记 |

## 5. 失败动作

| 情形 | 动作 |
|---|---|
| Q4 出现 argmax 分歧 | 判「派生有歧义」，撤掉开关默认关闭，报告差异样本；不得调阈值 |
| 开启态无法编译/链接 | 保留宏与测试，登记 BLOCKED，不改其他构建脚本 |
| 默认路径任一回归失败 | 立即回退读出改动，只保留预注册与报告 |
| 容器格式/哈希变化 | 判失败；恢复冻结，不提交 |

## 6. 复现

```
# 默认（宏关闭）：既有全量回归
powershell -ExecutionPolicy Bypass -File build_pdc.ps1

# 开关打开：PDc 读出路径验收
powershell -ExecutionPolicy Bypass -File build_pdc_b3.ps1
```

*本文件只定义接入口径与验收项，不改任何既有判据、阈值与容器格式。*
