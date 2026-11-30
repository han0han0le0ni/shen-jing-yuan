# PDc 接入 B3 读出路径报告（2026-11-30）

> 预注册/验收项：`audit/pdc_b3_prereg_2026-11-30.md`（Q1–Q6）。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；未新增块类型、未改头部、ABI v1 只增不改。

## 1. 结论

PDc 已按**编译期开关**接入 `runtime/neuro_b3.c` 的评估/统计读出路径，缺省关闭：

- 不定义 `NEURO_B3_PDC` 时，B3 仍走 rate + idf，二进制与改动前一致（Q1 见 §3）；
- 定义 `NEURO_B3_PDC=1` 时，新增符号 `neuro_b3_set_decode_mode(0|1)`，评估与统计改用 PDc 后验；
  训练、睡眠、idf、权重同步与容器写入路径不变；
- 开启态实测：准确率、`crc_w`、写入计数与 rate 态**逐项相等**；仅校准温度/ECE 末位不同，
  导致容器 SHA 不同（如实登记，未断言相同）。

## 2. 表来源（与预注册 §2 一致）

| PDc 字段 | 来源 |
|---|---|
| `neuron` / `class_id` | 块 7 类行 `W_out[k][j]` 的列下标 / 行号 |
| `weight` | `W_out[k][j] / (‖W_out[k]‖₂ · T_STEPS)`（行归一化与 `neuro_dec_score` 同口径） |
| `baseline` | `0.0f`：`b3_encode` 从 v=0 起、仅由输入电流驱动，无自发放电 |
| `T_dec` | `T_STEPS = 40` |
| 计数 | `net->counts[j]`（整 tick 脉冲数），读出时由 `a[j]·T_STEPS` 精确还原 |

表在每次读出前由内存 `net->w` 同步，不落盘、不进容器、不进 `b3_cfg_digest`。

## 3. 验收实测

| 编号 | 项 | 实测 |
|---|---|---|
| Q1 | 默认路径逐位不变 | `build_pdc.ps1` 全过：M7.2 PASS；M0 96/0、M5 128/0、M5b 42/0、M5c 48/0、M6-prep 46/0、M6-txn 55/0；PDc 42/0；6 哈希不变；P6 改动面 0 |
| Q2 | 模块级等价 | `tests/pdc.c`：`CHECKS 42 FAIL 0`，`mismatch=0`，`core_errors==rt_errors` |
| Q3 | 开关可构建 | `-DNEURO_B3_PDC=1` 编译链接通过（新增 `runtime/neuro_pdc.c`）；非法模式 `--decode bogus` 返回 `ERROR -1`（`NEURO_E_BAD_ARG`） |
| Q4 | 开启态读数 | rate vs PDc：`clean_before=0.571856` 相同、`clean_after=0.998004` 相同、`before/after` 相同、`crc_w=d59de2aa` 相同、写入计数相同 |
| Q5 | 改动面 | 只改 `runtime/neuro_b3.{c,h}`、`tools/b3_m71.c`；新增 `build_pdc_b3.ps1`、`audit/pdc_b3_*`；`core/`、`ref/b3/`、冻结文件零改动 |
| Q6 | 容器 | `format_version=1`、块类型 {2,3,6,7,9}、块数 5 未变；开启态容器 SHA 与 rate 不同（见下），已如实登记 |

**Q6 差异明细**：

| 指标 | rate 态 | PDc 态 |
|---|---|---|
| `temp_before → after` | 32.0 → 256.0 | 32.0 → 256.0 |
| `ece_before → after` | 0.127955 → 0.022986 | 0.127955 → 0.022985 |
| 容器 SHA-256 | `1F3EBBDDD380950C72EEE0EE213B26D99DE897BAA6526C893AE7F0D1E3ACF9E5` | `9A0F6E1FC0FF164C2BFAF88DAB1D7271F14986517229B883A5F2E1B97C924883` |

差异来自 ECE 末位（float 存储），不是权重或训练路径差异；PDc 态容器仅作诊断，不用于既有判据。

## 4. 产物

| 文件 | 大小 | SHA-256（前 16） |
|---|---|---|
| `runtime/neuro_b3.c` | 58,774 | `5875E05F05A69C61` |
| `runtime/neuro_b3.h` | 3,899 | `5C8A0F697BC65A3E` |
| `tools/b3_m71.c` | 11,270 | `E5B4625A082C5412` |
| `build_pdc_b3.ps1` | 4,550 | `3A7B8CD7E819042E` |

## 5. 复现

```
# 默认（宏关闭）全量回归
powershell -ExecutionPolicy Bypass -File build_pdc.ps1

# 开关打开态对照
powershell -ExecutionPolicy Bypass -File build_pdc_b3.ps1
```

## 6. 环境

| 项 | 值 |
|---|---|
| 主机名 | DESKTOP-CJ5IBP9 |
| CPU | AMD Ryzen 9 8945HX with Radeon Graphics |
| gcc | `gcc.exe (MinGW-W64 x86_64-ucrt-posix-seh, built by Brecht Sanders, r3) 16.2.0` |
| Python | 3.13.14（本任务未用 torch） |

## 7. 边界与未决

1. **编译期开关**，不是运行时配置；默认构建不含 PDc 符号，生产二进制不会误开。
2. `tools/b3_play.c` 仍只读 rate；PDc 未进 play 路径。
3. PDc 态容器与 rate 态容器不可混用；`b3_cfg_digest` 未纳入解码模式（读出期选项，见预注册 §3）。
4. `baseline=0` 基于 `b3_encode` 无自发放电这一实现事实；若未来引入噪声/自发放电，须重做表来源预注册。
5. 本轮未做 PPm 运行时化、未做 WSL2/M9.6 评估（交接 P2/可选）。
6. 未提交远程：本地分支提交，推送需仓库写权限。

*本报告只新增 PDc 接入 B3 的工程结论，不改任何既有判据与阈值。*
