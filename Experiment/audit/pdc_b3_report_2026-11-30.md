# PDc 接入 B3 只读旁路报告（2026-11-30）

> 预注册：[`pdc_b3_prereg_2026-11-30.md`](pdc_b3_prereg_2026-11-30.md)（签字版，冻结 D1–D4、Q1–Q6、
> 失败动作与改动面）。本报告只记录实现与验收证据，不写 `§6.x` / `v1.x` 编号，不改任何阈值与判据。

## 0. 结论

- **Q1–Q6 全部通过**：默认路径逐位不变、表来源唯一、解码逐位等价、计数可还原、
  shadow 只读、全回归与改动面通过。
- PDc 作为**独立读出**可正常运行，但精度显著低于 rate+idf（见第 5 节）。
  按预注册 §2.3 登记为「集成可用、读出质量不足」：**不调参、不改阈值、不影响默认路径**。

## 1. 基线与改动面

| 项 | 值 |
|---|---|
| 基线 | `main@31e1330`（v1.163） |
| 分支 | `feat/pdc-b3` |
| 提交 | `12bf114` 预注册；`aa3b7a8` 实现；后续提交为验收脚本加固与本报告 |
| 改动文件 | `runtime/neuro_b3.c`、`runtime/neuro_b3.h`（追加）、新增 `runtime/neuro_b3_pdc.{h,c}`、新增 `tests/pdc_b3.c`、新增 `build_pdc_b3.ps1`、`audit/pdc_b3_*`；`tools/b3_m71.c` 恢复为基线（移除 main 上被取代的旧 opt-in PDc 开关） |

冻结项零改动：`core/*`、`ref/b3/*`、`brain_b2/*`、`host_b2/*`；6 个冻结哈希不变；
`format_version=1`、块类型 {2,3,6,7,9}、头部布局、`NeuroB3Metrics` 布局均不变；
`NEURO_B3_ABI_VERSION` 仍为 1，新增 `NEURO_B3_PDC_ABI_VERSION=1` 与只增符号
`neuro_b3_run_pdc_shadow`。

## 2. 实现摘要

- 新模块 `runtime/neuro_b3_pdc.{h,c}` 提供三个纯函数（无容器、无 IO、仅 libm）：
  - `neuro_b3_pdc_build_table`：按 D2 展开 `k*E_NEU+j → {neuron=j,class=k,weight=w[k][j],baseline=0}`；
  - `neuro_b3_pdc_counts_from_rates`：按 D3 还原 `lround(a*40)`，容差 `1e-4`、上界 40，违例计数；
  - `neuro_b3_pdc_decode`：薄封装 `neuro_pdc_rt_decode_counts`（ABI v1），同运算顺序。
- `neuro_b3.c`：抽 `b3_run_impl(..., shadow, pm)`；`b3_make_eval` 内加 `if (net->pdc_shadow)`
  旁路块，**不触碰** `eval_scores` / `eval_correct` / `st_eval` / RNG；
  表在**每个评估点**由当前内存 `net->w` 重建（含在线/重放/idf 后的最新权重，符合 D2「w 已含 idf」）。
- 链接形态：PDc 三个入口在 `neuro_b3.c` 中以 `#pragma weak` 声明。
  默认运行体（M7.1/M7.2/M7.3、`b3_m71` 等）不链接新模块也能正常构建与运行，
  `shadow=0` 路径无任何新增分支副作用；只有显式链接 `neuro_b3_pdc.c` 的构建才可启用 shadow。
  因此**无需改动任何既有 build_m7_* 脚本**，改动面保持在预注册允许范围内。
- `neuro_b3_run_ckpt` / `neuro_b3_resume_state` / `neuro_b3_resume` 不接 PDc。

## 3. 环境

| 项 | 值 |
|---|---|
| host | DIANNIAO |
| CPU | AMD Ryzen 9 7845HX with Radeon Graphics |
| 编译器 | gcc 16.1.0（MinGW-W64 x86_64-ucrt-posix-seh, r4） |
| Shell | Windows PowerShell 5 |

## 4. 验收证据（Q1–Q6）

| 编号 | 结果 | 证据 |
|---|---|---|
| Q1 | PASS | 10 种子（2001–2010）`shadow=0` 的 `before/after/ece_before/ece_after/temp_*/clean_*/writes_*/writes_round/mean_rate_top/active_units/三 CRC/container_bytes` 与仓库内接入前基线 `data/b3/spiking/m71_c_s10.jsonl`（SHA-256 `3395AC85…CAC8`）逐字段相同；M7.2 PASS；M7.3 PASS |
| Q2 | PASS | `table_count=81920`；首行 `(0,0,w[0],0)`、末行 `(8191,9,w[81919],0)`；每 997 行抽样 83 行全字段一致，`bad=0` |
| Q3 | PASS | 300 组计数向量（全 0/全 40/单点/随机）下，`neuro_b3_pdc_decode` 与 `core/decode_pdc.h`、`neuro_pdc_rt_decode_counts` 的后验 `memcmp` 逐位相等（`mismatch_core=0`、`mismatch_rt=0`） |
| Q4 | PASS | 600 试次 × 8192 单元 `bad_counts=0`、计数值全等；容差边界（5e-5 不报、5e-4 报）与上界 41 越界（报 1）均符合 D3 |
| Q5 | PASS | 同 seed 2001 两份容器分别 `shadow=0/1`：容器 SHA-256 相同（`1F3EBBDDD380950C…`），全部 `NeuroB3Metrics` 字段相同；`calls=5`、`trials=[600,200,600,200,200]`、`bad_counts=0`；差异只在 `NeuroB3PdcMetrics` |
| Q6 | PASS | M0/M5/M5b/M5c/M6-prep/M6-txn 全 PASS；M7.2 PASS；PDc 运行时 PASS；`build_pdc.ps1` P6 scoped status=0；6 个冻结哈希不变；提交范围内改动（含预注册与本报告）全部在 allowlist |

> 合并说明：`origin/main` 上曾有一版 opt-in PDc 读出（`03ead28`），与本实现同文件冲突。经确认以本分支
> 的 shadow 旁路为准：冲突文件取本实现，`tools/b3_m71.c` 恢复为基线以移除旧开关。该取代是 `tools/b3_m71.c`
> 出现在改动面的唯一原因；默认路径与既有回归口径未变。

单测汇总：`CHECKS 30 FAIL 0`。

## 5. PDc 诊断读数（seed 2001，仅报告，不设门槛）

| 槽位 | 试次数 | PDc acc |
|---|---|---|
| pre_calib | 600 | 0.416667 |
| pre_hold | 200 | 0.440000 |
| post_calib | 600 | 0.573333 |
| post_hold | 200 | 0.560000 |
| final_hold | 200 | 0.625000 |

- `ece_t1_pre_calib = 0.535896`，`ece_t1_post_calib = 0.416790`（temp=1，未校准）；
- `crc_posterior = ab2c7ed6`（同 seed 可确定性复现）；
- 同试验 rate+idf 对照：`after = 0.960000`，`ece_after = 0.022986`。

解读：PDc 使用**原始有符号权重 + baseline=0 + temp=1**，不做行归一化、不做温度校准，
因此概率过度自信且精度明显低于 rate+idf。该差异符合预注册 §2.3 的预期，
本轮**不调参、不改阈值**，也不把 PDc 设为默认读出。

## 6. 失败动作检查

预注册 §5 的任一失败情形均未触发（Q1–Q6 全通过）；未放宽或删除 `build_pdc.ps1` 的任何判据。

## 7. 复现

```powershell
cd Experiment
powershell -ExecutionPolicy Bypass -File build_pdc_b3.ps1
```

**必须先提交**实现再运行：`build_pdc.ps1` 的 P6 比较工作区与 HEAD，未提交的 `runtime/neuro_b3.c`
会被判为越界（预注册 §6 已注明，不得放宽）。

## 8. 边界

- PDc 仅在评估点旁路计算，不参与在线学习、睡眠重放、idf、温度选择与写盘；ckpt/resume 不接。
- `baseline=0` 为冻结决定；不引入新块或新状态。
- 只在 `CALIB_TRIALS=600` / `HOLD_TRIALS=200`（keep=0.8）上报告，不覆盖干扰轮与多噪声档。
- 不承诺跨平台逐位；同平台同编译器同参数逐位（沿用 `spec/neuro_header.md` §11.4）。
