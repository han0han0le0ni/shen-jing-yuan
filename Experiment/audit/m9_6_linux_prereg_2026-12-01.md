# M9.6 Linux 正式支持预注册（2026-12-01）

> 承接 `audit/m9_6_wsl2_eval_2026-11-30.md`（WSL2 环境评估：可构建、可读侧车）。
> 依据：`spec/neuro_header.md` §11.4（新后端最低要求、非逐位等价口径）、`collab_plan` §6。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；不改 `core/` 既有源码。

## 1. 支持等级（本轮只申请 L0）

| 等级 | 范围 | 本轮 |
|---|---|---|
| **L0 逻辑/单元层** | M0、M5、M5c、M6-prep、M6-txn、PDc、PPm、ABI decode/sleep/prim/mem 在 Linux 原生构建并跑通 | **交付** |
| L1 运行时容器/B3 | `neuro_io` 容器读写、B3 编排、`b3_m71` 工具（含 psapi） | 不在本轮，需单独预注册 |
| L2 判据级 | 以 Linux 结果替代/复用 Windows 判据、哈希与吞吐 | **永不**：按 §11.4 非逐位口径，需新预注册重判 |

L0 的含义是「同一份源码在 Linux 能用同一套 gcc 编译并通过逻辑/计数验收」，
不包含任何跨平台逐位、哈希或性能结论。

## 2. 交付物

| 文件 | 内容 |
|---|---|
| `build_linux.sh` | 原生 bash 构建 + 运行 11 个 L0 用例；不依赖 PowerShell |
| `audit/m9_6_linux_report_2026-12-01.md` | 实测计数、环境、失败项 |
| `audit/m9_6_linux_prereg_2026-12-01.md` | 本文件 |

不改任何 `build_*.ps1`、不改 `core/`/`runtime/`/`ref/b3/` 源码。

## 3. L0 用例与期望计数（与 Windows 一致）

| 用例 | 编译源 | 期望 |
|---|---|---|
| M0 | `core/test_m0.c` + `neuro_id.c` + `seed_bundle.c` | `checks=96 failed=0` |
| M5 | `core/test_m5.c` + `neuro_io.c` + `seed_bundle.c` | `checks=128 failed=0` |
| M5c | `core/test_runtime.c` + `runtime/neuro_dyn.c` + `neuro_io.c` + `seed_bundle.c` | `checks=48 failed=0` |
| M6-prep | `core/test_m6_prep.c` + `neuro_dyn.c` + `neuro_forge.c` + `neuro_io.c` + `seed_bundle.c` | `checks=46 failed=0` |
| M6-txn | `core/test_m6_txn.c` + 同上 | `checks=55 failed=0` |
| PDc | `tests/pdc.c` + `runtime/neuro_pdc.c` | `CHECKS 42 FAIL 0` |
| PPm | `tests/ppm.c` + `runtime/neuro_ppm.c` | `CHECKS 3109 FAIL 0` |
| ABI decode | `tests/abi_decode.c` + `runtime/neuro_decode.c` | `CHECKS 18 FAIL 0` |
| ABI sleep | `tests/abi_sleep.c` + `neuro_sleep.c` + `neuro_decode.c` | `CHECKS 16 FAIL 0` |
| ABI prim | `tests/abi_prim.c` + `runtime/neuro_prim.c` | `CHECKS 8 FAIL 0` |
| ABI mem | `tests/abi_mem.c` + `neuro_mem.c` + `core/neuro_io.c` | `CHECKS 20 FAIL 0` |

所有产物写入 `mktemp -d`，退出时删除；不写仓库、不写用户目录。

## 4. 验收项（X1–X6）

| 编号 | 项 | 通过口径 |
|---|---|---|
| X1 | 工具链 | Ubuntu `gcc 15.2.0`；脚本只要求 `gcc`/`bash` |
| X2 | 构建 | 11 个用例全部编译成功，`-Wall -Wextra` 无新增错误 |
| X3 | 运行 | 11 个用例退出码 0，计数与 §3 完全一致 |
| X4 | 零源码改动 | 只新增 `build_linux.sh` 与 `audit/m9_6_linux_*`；6 冻结哈希不变 |
| X5 | Windows 不受影响 | `build_pdc.ps1`、`build_ppm.ps1`、`build_link.ps1` 在 Windows 仍全过 |
| X6 | 口径 | 报告中不出现跨平台逐位/哈希/吞吐结论；侧车只读，不重编码 |

## 5. 失败动作

| 情形 | 动作 |
|---|---|
| 某用例编译失败（平台 API） | 登记 FAIL 与该用例，不修改 `core/` 源码；L0 仅保留通过的用例 |
| 计数与 Windows 不一致 | 判 L0 失败，附差异；不得调阈值或改测试 |
| 需要改源码才能通过 | 停止，另立预注册（L1 端口工作） |
| 有人要求用 Linux 结果替代判据 | 拒绝，引用 §11.4 与 L2 |

## 6. 复现

```
# Windows 下进入 WSL
wsl -d Ubuntu -e bash /mnt/d/git项目/shen-jing-yuan/Experiment/build_linux.sh
```

*本文件只定义 Linux L0 支持口径与验收项，不改任何既有判据、阈值与容器格式。*
