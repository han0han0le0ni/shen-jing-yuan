# PDc 运行时化预注册（2026-11-29）

> 承接 `audit/outline_gap_2026-11-29.md` §1.6/§7 第 3 条：`core/decode_pdc.h` 只有头文件与
> M0 离线测试，未接入运行时。本轮只做**运行时化**，不改 B3 默认的 rate + idf 路径。
> **阈值零变更**；`format_version=1`；不新增块类型、不改头部布局；冻结文件零改动。
> 本文件先于实现与运行写定。

## 1. 方案

把 `core/decode_pdc.h` 的语义原样搬成可独立链接的运行时模块：

| 项 | 决定 |
|---|---|
| 新文件 | `runtime/neuro_pdc.{h,c}` |
| ABI | `NEURO_PDC_ABI_VERSION = 1`，`neuro_pdc_abi_version()` 返回 1 |
| 公开结构 | `NeuroPdcNeuron`（16 B：neuron/class_id/weight/baseline）、`NeuroPdc`（与 M0 同字段顺序） |
| API | `neuro_pdc_init` / `neuro_pdc_count_spikes` / `neuro_pdc_decode_counts` / `neuro_pdc_decode_spikes` / `neuro_pdc_argmax` |
| 依赖 | 仅 `neuro_types.h`（错误码）+ libm；无线程、无容器、无 IO |
| 判断 | 与 M0 头文件**逐位等价**（同一 float 运算顺序）；不改变任何既有调用方 |

**明确不做**：不把 PDc 接入 B3（B3 保持 rate + idf）；不新增块类型；不改 `core/decode_pdc.h`；
不改 `neuro_b3.*`、`neuro_decode.*`、`neuro_mem/sleep/prim`；不做 SIMD/OpenMP/GPU。

## 2. 验收项（全部必须通过）

| 编号 | 项 | 通过口径 |
|---|---|---|
| P1 | ABI 与独立链接 | `neuro_pdc_abi_version()==1`；`sizeof(NeuroPdcNeuron)==16`；测试只链接 `runtime/neuro_pdc.c` + libm，无未解析符号 |
| P2 | 数值等价 | M0 PDc 任务（C=10、每类 20 神经元、T_dec=50、300 试次、seed 20261129）：运行时与头文件的后验 `memcmp` 逐位相等；两实现错误数相同且 <5% |
| P3 | 语义 | 基线扣除（计数低于基线 → 均匀 0.5/0.5）；温度 ≤0 视为 1；argmax 平局取最小下标；非法参数返回 `NEURO_E_BAD_ARG` |
| P4 | 默认路径不变 | `runtime/neuro_b3.c` 与 `ref/b3/*` 未改；M7.2 构建通过（容器 SHA 前后不变、`play` 只读、`acc==clean_inter`） |
| P5 | 回归 | M0 96/0、M5 128/0、M5b 42/0、M5c 48/0、M6-prep 46/0、M6-txn 55/0；6 个冻结哈希不变 |
| P6 | 改动面 | 仅新增 `runtime/neuro_pdc.{h,c}`、`tests/pdc.c`、`build_pdc.ps1` 与审计文档；`format_version=1`、块类型集合不变 |

## 3. 失败动作

任一项不通过：登记「PDc 运行时化未闭环」与失败项，**不调阈值、不放宽等价性、不改 ABI**；
B3 仍用 rate + idf；M0 及其之前结论不变；B1/B2/B3 判据与状态不变。

## 4. 边界

- 等价性只承诺**当前编译器/架构/同一运算顺序**下的逐位一致；换编译器或开 `-ffast-math` 须重测。
- 模块不含训练/写路径，不读写容器；接入 B3 或容器块仍是后续独立任务。
- 不承诺跨平台逐位（沿用 `spec/neuro_header.md` §11.4）。

## 5. 产物

| 文件 | 说明 |
|---|---|
| `runtime/neuro_pdc.h` | 公开 ABI v1 与 API |
| `runtime/neuro_pdc.c` | 实现（与 `core/decode_pdc.h` 同语义） |
| `tests/pdc.c` | P1–P3 验收（独立链接，含本地 SplitMix64 副本） |
| `build_pdc.ps1` | 编译/运行 `tests/pdc.c` + 冻结哈希 + P5 回归编排 |
| `audit/pdc_runtime_report_2026-11-29.md` | 报告 |

## 补充 1（实现前，2026-11-29）：运行时符号加 `_rt`

`core/decode_pdc.h` 已冻结且以 `static inline` 占用 `neuro_pdc_init` 等名字；运行时模块若同名，
任何同时包含两个头的 TU 会重定义。故运行时 API 统一改为 `neuro_pdc_rt_*`
（`init / count_spikes / decode_counts / decode_spikes / argmax / abi_version`），
结构名 `NeuroPdc` / `NeuroPdcNeuron` 不变。语义、验收项与阈值不变；
P2 的逐位等价正是通过**同时包含两个头**直接对比后验。

*基线：v1.158。本文件只新增 PDc 运行时化预注册，不改任何既有判据与阈值。*
