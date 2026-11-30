# PDc 运行时化报告（2026-11-29）

> 依据：`audit/pdc_runtime_prereg_2026-11-29.md`（P1–P6）。**阈值零变更**；`format_version=1`；
> 未新增块类型、未改头部布局；6 个冻结文件零改动；未改 B3 默认 rate + idf 路径。
> 复算入口：`build_pdc.ps1`（P1–P6 全过）。

## 1. 结论

P1–P6 全部通过。`core/decode_pdc.h` 的语义已落成可独立链接的运行时模块 `runtime/neuro_pdc.{h,c}`，
在 M0 的 PDc 任务上与头文件实现**后验逐位相等**（300 试次、0 错、`memcmp` 无差异）。
B3 仍走 rate + idf；本轮只补齐「PDc 仅 header」的模块缺口，不改变任何既有行为。

## 2. 实现

| 项 | 值 |
|---|---|
| 新文件 | `runtime/neuro_pdc.h`（96 行）、`runtime/neuro_pdc.c`（112 行） |
| ABI | `NEURO_PDC_ABI_VERSION = 1`，`neuro_pdc_rt_abi_version()` |
| 结构 | `NeuroPdcNeuron`（16 B）、`NeuroPdc`（class_count/table_count/T_dec/temperature/table） |
| API | `neuro_pdc_rt_init / count_spikes / decode_counts / decode_spikes / argmax` |
| 依赖 | `neuro_types.h` + libm；无线程、无容器、无 IO |

**命名调整（实现前登记）**：`core/decode_pdc.h` 已冻结并以 `static inline` 占用 `neuro_pdc_*`，
运行时符号统一加 `_rt` 后缀，避免同时包含两个头时重定义（见预注册补充 1）。语义与验收项不变。

数值路径与 M0 头逐项相同：计数 → `counts - baseline*T_dec` 整流 → 有符号投影累加 → softmax；
温度 `<=0` 视为 1；非法参数返回 `NEURO_E_BAD_ARG`。

## 3. 验收结果

| 编号 | 项 | 实测 |
|---|---|---|
| P1 | ABI 与独立链接 | `CHECKS 42 FAIL 0`；`abi_version()==1`、`sizeof(NeuroPdcNeuron)==16`；测试只链接 `runtime/neuro_pdc.c` + `-lm` |
| P2 | 数值等价 | 300 试次：`core_errors=0 rt_errors=0 mismatch=0 err_rate=0.0000`（后验与 counts `memcmp` 逐位相等） |
| P3 | 语义 | 基线扣除 → 0.5/0.5；温度 ≤0 与 1 逐位一致；温度 0.25 改变后验；argmax 平局取小下标；6 类非法参数均 `NEURO_E_BAD_ARG` |
| P4 | 默认路径不变 | `build_m7_2.ps1` PASS：容器 SHA 前后不变、`play` 只读、`acc=1.000000==clean_inter`、写符号 0、读符号 8/8 |
| P5 | 回归 | M0 **96/0**、M5 **128/0**、M5b **42/0**、M5c **48/0**、M6-prep **46/0**、M6-txn **55/0**；6 哈希不变 |
| P6 | 改动面 | `core/runtime/ref` 作用域内仅 2 条未跟踪新文件（`runtime/neuro_pdc.{c,h}`）；无 tracked 修改 |

`build_m7_2` 同时确认容器仍为 `format_version=1 block_count=5`，块类型 {2,3,6,7,9} 未变。

## 4. 冻结哈希（前后一致）

```
827C7083E2E44131  brain_b2/benchmark2_core.c
B83D69EB557F2147  brain_b2/benchmark2_core.h
5F55F2DB97FF748D  host_b2/benchmark2_host.cpp
F36110F6D7A66BD1  core/container_neuro.h
10423E94417F3D0E  core/neuro_types.h
8660D004EF21A093  core/seed_bundle.c
```

## 5. 产物

| 文件 | 大小 | SHA-256（前 16） |
|---|---|---|
| `runtime/neuro_pdc.h` | 2,883 | `79901F8025A6E406` |
| `runtime/neuro_pdc.c` | 3,391 | `8453F59DD1589516` |
| `tests/pdc.c` | 8,193 | `38A8FBD3F23B79E9` |
| `build_pdc.ps1` | 4,079 | `5ED39EF6F378D642` |

复现（`Experiment/`）：

```
powershell -ExecutionPolicy Bypass -File build_pdc.ps1
```

## 6. 限制

1. 逐位等价只承诺当前编译器/架构/运算顺序；换编译器或开 `-ffast-math` 须重测。
2. 模块只做解码（读计数/脉冲），不含训练、容器读写或块布局；接入 B3 或容器块仍是后续独立任务。
3. `NeuroPdc` 为公开布局（ABI v1 冻结），新增字段必须升 ABI 版本。
4. 不承诺跨平台逐位（沿用 `spec/neuro_header.md` §11.4）。
5. 本轮未实现 SIMD/OpenMP/GPU；PDc 未接入 B3 默认路径。

## 7. 映射

| 来源 | 对应 |
|---|---|
| `pdc_runtime_prereg_2026-11-29.md` | P1–P6 与失败动作 |
| `outline_gap_2026-11-29.md` §1.6/§7 | 「PDc 仅 header 未接入运行时」缺口 |
| `core/decode_pdc.h` / `core/test_m0.c` | 语义与 M0 离线用例 |
| `judgments.md` §6.128 / v1.127 | M0 PDc 基线 |

*基线：v1.158。本报告只新增 PDc 运行时化结论，不改任何既有判据与阈值。*
