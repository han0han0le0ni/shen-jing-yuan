# 双人协作计划（2026-11-30 · 基线 v1.161）

> 定位：分工与协作规则，**不是验收判据**。阈值零变更；冻结文件与 `.neuro` v1 布局不动。
> 已确认：科学/工程二分；feature 分支 + 合并前回归；合作者另一台 Windows；
> `spec/judgments.md` 由项目负责人统一回填。

## 1. 角色

| 角色 | 负责 | 不负责 |
|---|---|---|
| **A｜科学线** | 实验预注册、`ref/b3` 实现、数据与报告、机制归因 | 运行时 C 代码、Link、构建脚本 |
| **B｜工程线** | 运行时/模块、测试、构建脚本、Link、M9 收尾 | `ref/b3`、`data/b3`、科学结论 |
| **负责人（你）** | `judgments.md` 回填、`dev_plan`/`outline_gap` 维护、合并裁决、soak 重跑批准 | 不直接改两人的 feature 分支 |

## 2. 文件所有权

| 路径 | 所有者 | 说明 |
|---|---|---|
| `Experiment/ref/b3/**`、`Experiment/data/b3/**` | A | 含 `primitive_chain.py`、`s1c_*` 数据 |
| `Experiment/audit/s1c_*`、新科学报告 | A | 只写内容，不写 `judgments` 编号 |
| `Experiment/core/**`、`Experiment/runtime/**` | B | 含 `neuro_pdc`、`neuro_b3` 接入 |
| `Experiment/tests/**`、`Experiment/build_*.ps1` | B | 含新单测与回归脚本 |
| `Experiment/spec/link*`、`Experiment/spec/neuro_header.md` | B | Link 契约与边界文档 |
| `Experiment/audit/pdc_*`、`m9_*`、`link_*` | B | 工程预注册/报告 |
| `Experiment/tools/**`（非 b3） | B | 构建/诊断工具 |
| `Experiment/spec/judgments.md` | **负责人独占** | 两条线都只读；合并后统一追加 |
| `Experiment/audit/dev_plan_*`、`outline_gap_*` | **负责人独占** | 阶段快照由负责人更新 |
| 冻结文件与 `data/b3/s1_*` | 只读 | 见 §5 |

同一文件任何时刻只有一个所有者；跨线需求走 issue/消息，不直接改对方文件。

## 3. 分支与合并

| 线 | 分支 | 合并闸门 |
|---|---|---|
| A | `exp/s1c` | F0 协议复现 + 本线报告 + 冻结文件零改动 |
| B | `feat/pdc-b3` | B3 默认 rate+idf 逐位不变：M7.1/M7.2/M7.3 + M0/M5/M6 回归 |
| B | `feat/link-codegen` | `flatc` 版本固定、生成物入库、校验单测过、默认路径不变 |
| B | `fix/m9-4c`（如需） | 只改报告/诊断脚本，不改判据与容器 |

流程：`main` → feature 分支 → 本线回归 → rebase `main` → 合并 → **在 main 上再跑一次全量回归**。
提交用 conventional commits；一次提交一个逻辑变更；**不 force push、不跳 hook**。

## 4. 预注册与回填

1. 每个任务先写预注册/验收项（A：科学预注册；B：验收项 P1–Pn），再实现。
2. 报告只写证据、表格、SHA、复现命令；**不写 `§6.x` / `v1.x` 编号**。
3. 负责人按完成顺序统一回填 `judgments.md` 与版本号，避免编号冲突。
4. 任一失败按预注册的失败动作登记；不调阈值、不换 seed/图、不重跑刷过。

## 5. 冻结与禁止

- 冻结：`core/container_neuro.h`、`core/neuro_types.h`、`core/seed_bundle.c`、
  `brain_b2/*`、`host_b2/*`、`ref/b3/spiking_dialogue.py`；`format_version=1`、块类型 {2,3,6,7,9}。
- 禁止：新增块类型、改头部布局、把 PDc 设为 B3 默认、安装未知版本工具链、
  在 soak/基准运行时跑重负载、自动重跑 24h soak。
- 已结案不重开：B2/M2/M3（除非 S1c 出现新机制并新预注册）、SNC/结构可塑、Body UI。

## 6. 环境与可复现

- 两台 Windows：所有性能/逐位比较**只在本机对比**，不跨机比较吞吐或浮点逐位。
- 报告 meta 必须含：主机名、CPU 型号、`gcc --version` 首行、Python/torch 版本。
- 机器 1（当前）是 soak/基准机；soak 结束前不跑基准。机器 2 可跑功能回归与科学实验。
- M9.6 Linux 仍 BLOCKED；若机器 2 可用 WSL2，只作为候选环境评估，不改「同平台逐位」口径。

## 7. 任务分配

### A｜科学线

| 优先级 | 任务 | 交付 | 验收 |
|---|---|---|---|
| P0 | **S1c：状态槽 + 进度/终止控制** | `audit/s1c_prereg_*`、`ref/b3/*`、`data/b3/s1c_*`、报告 | F0 协议复现；主判据先写死；失败照登 |
| P2 | S4 重开条件备忘（仅当 S1c 出新机制） | 一页备忘 | 不重开 B2，只给条件 |
| — | S2/S3 不重开 | — | 维持已结案 |

S1c 约束建议：沿用 D=1024/k=64、P=80/G_a+G_b、新 seed 621–630；
机制只加「朝 END 的进度信号 + 终止条件」，不改存储与 λ；阈值先写死。

### B｜工程线

| 优先级 | 任务 | 交付 | 验收 |
|---|---|---|---|
| P0 | **M9.4c 收窗判定**（21:29 后） | 报告追加判定 | 按预注册 S1–S8；失败照登，不自动重跑 |
| P0 | soak 吞吐归因：同容器冷启动 60 s 对照 | `audit/m9_4c_*` 附注 | 只报告，不设新阈值 |
| P1 | **PDc 接入 B3**（默认关） | 预注册 + 代码 + parity 报告 | 默认路径逐位不变；开关打开后与 header 等价 |
| P1 | **Link codegen + 校验** | `flatc` 版本记录、生成物、校验单测 | 8 端口/权限/版本/`E_SLEEPING` 单测；仍无 Body |
| P2 | PPm/工作记忆运行时化 | `runtime/neuro_ppm.*` + 单测 | 独立链接、默认路径不接 |
| P2 | WSL2/M9.6 环境评估（可选） | 一页评估 | 不改判据；结论可 BLOCKED |

## 8. 首轮交接清单

**A 开工前**：读 `s1b_prereg/report`、`judgments.md` §6.161、`primitive_chain.py`；
确认 F0（seed 601/G_b/P80/both=0.365）可复现；建 `exp/s1c`。

**B 开工前（新机器）**：
1. `gcc --version`、CPU 型号、Python/torch 版本记入交接记录。
2. 跑 `build_m0.ps1`、`build_m5.ps1`、`build_m5_layers.ps1`、`build_runtime.ps1`、
   `build_m6_prep.ps1`、`build_m6_txn.ps1`、`build_pdc.ps1`，核对已知计数。
3. 读 `spec/neuro_header.md` §11、冻结文件清单、本文件 §2/§5。
4. 建 `feat/pdc-b3` 或 `feat/link-codegen`。

**共同**：每轮结束提交并推分支；合并前在分支留回归日志；每周一次文件所有权核对。

## 9. 冲突仲裁

| 冲突点 | 规则 |
|---|---|
| `judgments.md` 编号/版本 | 负责人独占；按合并顺序追加 |
| 科学结论 vs 工程实现 | 科学报告只给机制结论；工程报告只给验收；不互相改写 |
| 同一文件被两人需要 | 拆接口/新增文件，不双改 |
| 性能数据不一致 | 以同机同编译器同参数为准；跨机数据只作趋势 |
| soak 是否重跑 | 仅负责人批准；须新预注册 + 机器独占 |

---

*本文件只定协作方式，不改任何判据、阈值与容器格式。*
