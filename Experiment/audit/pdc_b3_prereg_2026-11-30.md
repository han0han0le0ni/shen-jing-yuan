# PDc 接入 B3 预注册（2026-11-30）

> 承接 `handover_b_2026-11-30.md` §7.3 与 `collab_plan_2026-11-30.md` §7（B 线 P1）：
> PDc 已有运行时模块（`runtime/neuro_pdc.*`，ABI v1），但**未接入 B3**。
> 本轮只做**只读旁路接入**：PDc 不参与校准、不写容器、不改温度、不改任何默认指标。
> **阈值零变更**；`format_version=1`；不新增块类型、不改头部布局；冻结文件零改动。
> 本文件先于实现与运行写定；下文决策、验收项与失败动作不得事后修改。

## 0. 定位

| 项 | 决定 |
|---|---|
| 目标 | 在 B3 全流水线的评估点旁路计算 PDc 后验与准确率，供对照诊断 |
| 非目标 | 不把 PDc 设为 B3 默认读出；不替换 rate+idf；不做训练/写盘；不做 ckpt/resume 路径的 PDc |
| 默认行为 | 开关默认关；`neuro_b3_run` 的指标、容器字节、CRC、温度、写次数与接入前逐位一致 |

## 1. 已拍板决策（生效前提）

| 编号 | 决策 | 冻结内容 |
|---|---|---|
| D1 | **表来源** | 由内存 `net->w` 派生（N_LAB × E_NEU = 10 × 8192）；`w` 在加载时已与块 7 `rows` 逐位断言相等（`neuro_b3.c` 现有校验）。**不读块 3**、不新增块、不引入新状态 |
| D2 | **表行定义** | 行号 `k * E_NEU + j` → `{neuron=j, class_id=k, weight=w[k][j], baseline=0.0f}`；`table_count=81920`、`class_count=10`、`T_dec=40`；**baseline 恒为 0**（不做静息先验扣除，不引入新参数） |
| D3 | **计数来源** | `b3_encode` 的 `a[j] = counts[j] / T_STEPS`，故 `counts[j] = lround(a[j] * 40)`；要求 `|a[j]*40 − counts[j]| ≤ 1e-4` 且 `counts[j] ≤ 40`，违例计入 `bad_counts`，**不得静默截断或四舍五入掩盖** |
| D4 | **接入形态** | 新增独立模块 `runtime/neuro_b3_pdc.{h,c}` 承载派生/计数/解码三个纯函数；`neuro_b3.c` 仅在 `b3_make_eval` 内加一个 `if (net->pdc_shadow)` 旁路块，不改既有打分与 RNG 消耗 |

## 2. 方案

### 2.1 新模块（独立可链接）

| 函数 | 语义 |
|---|---|
| `neuro_b3_pdc_build_table(const float *w, NeuroPdcNeuron *table)` | 纯函数：按 D2 展开 81920 行；不做 idf 二次缩放（`w` 已含 idf） |
| `neuro_b3_pdc_counts_from_rates(const float *a, uint32_t n, uint32_t *counts, uint32_t *bad)` | 按 D3 还原整数计数并统计违例 |
| `neuro_b3_pdc_decode(const NeuroPdcNeuron *table, uint32_t n, const uint32_t *counts, float *posterior)` | 薄封装，直接调 `neuro_pdc_rt_decode_counts`（ABI v1），保证与 M0 头同一运算顺序 |

依赖：`runtime/neuro_pdc.h`、`neuro_types.h`、libm；无容器、无 IO、无线程。

### 2.2 B3 侧（additive）

- `NeuroB3`（不透明）新增字段：`pdc_shadow`（默认 0）、`pdc_table`（延迟分配 1.31 MB）、`pdc_m`（指标累加）。
- `b3_make_eval` 在既有打分之后，若 `pdc_shadow` 为真：还原计数 → PDc 后验 → argmax 判对，写入对应槽位；**不碰 `eval_scores`/`eval_correct`/`st_eval`**。
- 新增公开入口（ABI v1 只增不改，`NEURO_B3_ABI_VERSION` 仍为 1）：

```c
#define NEURO_B3_PDC_ABI_VERSION 1u
typedef struct {
    uint32_t abi_version;
    uint32_t class_count, table_count, T_dec;
    uint32_t calls;                 /* 实际槽位数，期望 5 */
    uint32_t trials[5];             /* 按调用顺序：pre_calib/pre_hold/post_calib/post_hold/final_hold */
    double   acc[5];
    double   ece_t1_pre_calib, ece_t1_post_calib;  /* temp=1，仅诊断 */
    uint32_t bad_counts;            /* D3 违例数，必须 0 */
    uint32_t crc_posterior;         /* 所有 shadow 后验字节的 CRC32（确定性复现） */
} NeuroB3PdcMetrics;

int neuro_b3_run_pdc_shadow(const char *path, const char *ckpt_path,
                            int online_only, NeuroB3Metrics *m,
                            NeuroB3PdcMetrics *pm);
```

- 内部实现：把现有 `neuro_b3_run` 主体抽成 `static int b3_run_impl(..., uint32_t shadow, NeuroB3PdcMetrics *pm)`；
  `neuro_b3_run` 以 `shadow=0, pm=NULL` 调用，`neuro_b3_run_pdc_shadow` 以 `shadow=1` 调用。
  `shadow=0` 时不分配表、不计算、不新增分支副作用。
- `neuro_b3_run_ckpt` / `neuro_b3_resume_state` / `neuro_b3_resume` **不接 PDc**，`pdc_shadow` 恒 0。

### 2.3 质量口径

PDc 与 rate+idf 是**不同读出**：前者用原始有符号权重 + 基线扣除 + softmax，后者用行归一化点积 + 温度。
故本轮**不要求两者精度接近**，只如实记录 5 个槽位的 acc 与两个 ECE（temp=1）。
若 PDc acc 低于随机水平，登记「集成可用、读出质量不足」，**不调参、不改阈值、不阻断默认路径**。

## 3. 冻结不变项

- `core/*`（含 `decode_pdc.h`、`container_neuro.h`、`neuro_types.h`、`seed_bundle.c`）零改动；
  `ref/b3/*`（含 `spiking_dialogue.py`）零改动；`brain_b2/*`、`host_b2/*` 零改动。
- `NeuroB3Metrics` 布局不变；`NeuroB3` 仍不透明；ABI v1 只增符号。
- 容器：`format_version=1`、块类型 {2,3,6,7,9}、头部布局、CRC 语义不变；不写入任何 PDc 状态。
- B1/B2/B3 判据与状态不变；不产生新的 B3 结论。

## 4. 验收项（全部必须通过）

| 编号 | 项 | 通过口径 |
|---|---|---|
| Q1 | 默认路径逐位不变 | `shadow=0` 时 M7.1 全部指标（`before/after/ece_before/ece_after/temp_*/clean_*/writes_*/`三 CRC/`container_bytes`）与接入前记录逐位相同；M7.2 PASS；M7.3 检查通过 |
| Q2 | 表来源唯一 | `table_count=81920`、首行 `(neuron=0,class=0,weight=w[0][0],baseline=0)`、末行 `(neuron=8191,class=9,weight=w[9][8191],baseline=0)`；单测逐行核对采样（每 997 行抽 1 行全字段比对） |
| Q3 | 解码等价 | 同一 table/counts 下，`neuro_b3_pdc_decode` 的后验与 `core/decode_pdc.h` 的 `neuro_pdc_decode_counts` **memcmp 逐位相等**（300 组计数向量，含全 0、全 40、单点、随机）；与 `neuro_pdc_rt_decode_counts` 亦逐位相等 |
| Q4 | 计数整数性 | 600 试次 × 8192 单元上 `bad_counts == 0`；违例定义与 D3 完全一致（容差 1e-4、上界 40） |
| Q5 | 只读 | `shadow=1` 与 `shadow=0` 用同一 master seed 各跑一次：容器文件 SHA-256 相同、`crc_weight/crc_slots/crc_decoder` 相同、`temp_after/ece_after` 相同、`writes_*` 相同；差异只出现在 `NeuroB3PdcMetrics` |
| Q6 | 回归与改动面 | M0 96/0、M5 128/0、M5b 42/0、M5c 48/0、M6-prep 46/0、M6-txn 55/0、PDc 42/0 全过；6 个冻结哈希不变；改动面仅 `runtime/neuro_b3.{c,h}`、新增 `runtime/neuro_b3_pdc.{h,c}`、`tests/pdc_b3.c`、`build_pdc_b3.ps1`、`audit/pdc_b3_*` |

补充（不设门槛、只报告）：5 个槽位 PDc acc、两个 temp=1 ECE、`crc_posterior`，并与同试验的 rate+idf 正确数并列给出。

## 5. 失败动作（不得调阈值/不得改判据）

| 情形 | 判定与动作 |
|---|---|
| Q1 不成立 | 阻断合并；回退旁路改动，默认路径优先 |
| Q2 或 Q4 不成立（表来源有歧义 / 计数不可还原） | 判「缺表来源或计数不可还原」，**不硬接**；保留默认路径，报告给出建议 |
| Q3 不成立 | 判「解码不等价」；不接生产路径，只留纯函数与单测 |
| Q5 不成立（shadow 写盘） | 判定接入违反只读约束，回退；不改容器语义 |
| Q6 任一回归失败 | 阻断合并；不改阈值、不改既有测试口径 |
| PDc 质量差（acc 低） | **不是本轮失败**；如实登记，不调参 |

## 6. 产物与改动面

| 文件 | 变更 |
|---|---|
| `runtime/neuro_b3_pdc.h` / `.c` | 新增：派生/计数/解码三个纯函数 + `NeuroB3PdcMetrics` |
| `runtime/neuro_b3.h` | 仅追加：`NEURO_B3_PDC_ABI_VERSION`、`NeuroB3PdcMetrics`、`neuro_b3_run_pdc_shadow` 声明 |
| `runtime/neuro_b3.c` | `b3_run_impl` 抽取、`b3_make_eval` 旁路块、`pdc_free` 清理；`shadow=0` 路径语义不变 |
| `tests/pdc_b3.c` | Q2/Q3/Q4 单测（独立链接 `neuro_b3_pdc.c` + `neuro_pdc.c`） |
| `build_pdc_b3.ps1` | 编译/运行单测、Q1/Q5 端到端对比、Q6 回归编排、自有改动面 allowlist |
| `audit/pdc_b3_report_2026-12-01.md`（按实际日期） | 报告：证据、SHA、复现命令；不写 `§6.x`/`v1.x` 编号 |

**注意**：开发期间 `build_pdc.ps1` 的 P6 变更面检查会把 `runtime/neuro_b3.c` 的未提交改动判为越界。
处理方式：完成后**先提交**再跑 `build_pdc.ps1`（其 P6 比较的是工作区与 HEAD）；
**不得**为了通过而放宽或删除 `build_pdc.ps1` 的任何判据。

## 7. 构建与复现（草案，签字后执行；工作目录 `Experiment/`）

```
powershell -ExecutionPolicy Bypass -File build_pdc_b3.ps1
```

脚本须完整记录：hostname、CPU 型号、`gcc --version` 首行、`py -3 --version`（若用到）。
Q1/Q5 的端到端对比使用同一 `master_seed` 构建的容器副本，两个可执行分别以 `shadow=0/1` 运行，
对比容器 SHA-256、三个 CRC、温度/ECE 与写次数。

## 8. 边界与未决

- PDc 仅在**评估点**旁路计算，不参与在线学习、睡眠重放、idf、温度选择与写盘；ckpt/resume 不接。
- `baseline=0` 是冻结决定：B3 容器无静息发放字段，若改用经验基线需新块或新状态，本轮不做。
- 只在评估集（`CALIB_TRIALS=600`/`HOLD_TRIALS`，keep=0.8）上报告；不覆盖干扰轮与多噪声档。
- 不承诺跨平台逐位；同平台同编译器同参数逐位（沿用 `spec/neuro_header.md` §11.4）。
- PDc 质量结论不构成 B3 验收，也不改变 B2 停止状态；若后续要把 PDc 设为可选正式读出，须新预注册并单列质量门槛。

## 9. 映射

| 来源 | 对应 |
|---|---|
| `audit/pdc_runtime_prereg_2026-11-29.md` / 报告 | PDc 运行时 ABI v1 与逐位等价既有结论（Q3 的前置） |
| `audit/m7_1_prereg_2026-11-29.md` | 默认路径指标与 CRC 的比对基线（Q1） |
| `handover_b_2026-11-30.md` §7.3 | 任务范围、表来源必须写清、默认路径逐位不变 |
| `collab_plan_2026-11-30.md` §2/§3 | 文件所有权、分支 `feat/pdc-b3`、合并前回归 |
| `spec/link*` 与 M9 系列 | 本轮不涉及 |

---

*基线：`main@31e1330`（v1.163）。本文件只新增 PDc 接入预注册，不改任何既有判据与阈值；签字前不实现、不运行、不 commit。*
