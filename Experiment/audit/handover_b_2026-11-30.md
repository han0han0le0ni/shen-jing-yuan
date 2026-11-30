# B 线交接文档（工程/运行时）

> 给 B 线负责人。基线 `main@9db7515`（v1.161，2026-11-30）。
> 本文只定交接与验收方式，不改任何判据、阈值与容器格式。
> 完整分工见 `audit/collab_plan_2026-11-30.md`；科学结论以 `spec/judgments.md` 为准。

## 0. 一分钟速览

- 仓库：`https://github.com/han0han0le0ni/shen-jing-yuan`，主干 `main`。
- 现状：M0/M1/M5/M7/M8 完成；B3 研究侧通过；PDc 已有运行时模块但未接入 B3；
  Link 契约已定形但未 codegen；**M9.4c 24h soak PENDING（约 2026-11-30 21:29 收窗）**；M9.6 Linux BLOCKED。
- 你的范围：`core/`、`runtime/`、`tests/`、`build_*.ps1`、`tools/`、`spec/link*`、工程类 `audit/*`。
- 你不碰：`ref/b3/`、`data/b3/`、`spec/judgments.md`、`audit/dev_plan_*`、`audit/outline_gap_*`。
- 纪律：先预注册/先写验收项 → 实现 → 回归 → 报告；阈值零变更；冻结文件零改动；不自动重跑 soak。

## 1. 你的范围与边界

| 做 | 不做 |
|---|---|
| 运行时模块、单测、构建/回归脚本 | `ref/b3` 实验代码与 `data/b3` 数据 |
| Link codegen、权限/版本校验 | 科学结论、`judgments.md` 回填 |
| M9 收尾（soak 判定、Linux 评估） | 新增块类型、改头部布局、改 `format_version` |
| PDc 接入 B3（开关默认关） | 把 PDc 设为 B3 默认路径 |
| PPm/工作记忆模块（默认不接） | SNC/结构可塑、Body UI（未批准） |

## 2. 环境与开箱验证

Windows 10/11 + PowerShell 5 + MinGW gcc。记录并回传：

```
gcc --version
py -3 --version
py -3 -c "import torch; print(torch.__version__)"
hostname
wmic cpu get name
```

期望：MinGW-w64 gcc、Python 3.14.x、torch 2.15.0+cpu（B 线不强制 torch）。

克隆后在 `Experiment/` 依次跑，核对计数：

| 命令 | 期望 |
|---|---|
| `powershell -ExecutionPolicy Bypass -File build_m0.ps1` | `checks=96 fail=0` |
| `... build_m5.ps1` | 128/0 |
| `... build_m5_layers.ps1` | 42/0 |
| `... build_runtime.ps1` | 48/0（M5c） |
| `... build_m6_prep.ps1` | 46/0 |
| `... build_m6_txn.ps1` | 55/0 |
| `... build_pdc.ps1` | PDc **42/0** + M7.2 PASS + 上述回归 |

`build_pdc.ps1` 还会检查 6 个冻结哈希，并断言 `core/runtime/ref` 下除 `runtime/neuro_pdc.*` 外无改动。

**装 `flatc`（Link 任务用）**：仓库未带工具链。优先 `winget install Google.FlatBuffers`（或官方 release），
记录 `flatc --version`。**flatc 没有 C 后端**：Link 的 codegen 目标是 host 侧 C++ 或 Python 测试，
不得把 C++ 引入 `core/`。

## 3. 仓库、分支、提交

- 从 `main` 建分支：`feat/pdc-b3`、`feat/link-codegen`、`fix/m9-4c`。
- 合并前：本线回归 + `git rebase main`；合并后在 `main` 再跑一次全量回归。
- conventional commits；一次提交一个逻辑变更；不 force push、不跳 hook、不提交密钥。
- **不要 `git add -A`**：`Experiment/soak/` 与 `Experiment/rust/neuro_probe/target/` 故意未跟踪；
  `*.log`、`*.json` 在 `.gitignore` 中；JSONL 数据会入库。
- 只提交明确列出的文件；提交前 `git status --short` 自查。

## 4. 当前基线

| 项 | 状态 |
|---|---|
| 容器格式 | `format_version=1`，块类型 {2,3,6,7,9}，头部布局冻结 |
| B3 | Python 0.874 / ECE 0.057；C 化 0.9475 vs Py 0.9500；默认 rate+idf |
| 模块 ABI | v1 冻结：`neuro_decode/sleep/prim/mem`；新增用新符号，不改旧结构 |
| PDc | `runtime/neuro_pdc.{h,c}`，ABI v1，与 M0 头逐位等价；**未接入 B3** |
| Link | `spec/link.fbs` + `spec/link_contract_v1.md`；未 codegen、未校验、无 Body |
| M9 | 9.1/9.2/9.3/9.5/9.4b 过；9.4c PENDING；9.6 BLOCKED |
| 已知坑 | 吞吐跨机不可比；B 多线程 2× 不可达（保留 M8.4 FAIL / 8.4c 修订两级结论） |

## 5. 代码地图

| 路径 | 内容 |
|---|---|
| `core/container_neuro.h` | **冻结**：容器头部/块布局 |
| `core/neuro_io.*` | 读写、CRC、mmap |
| `core/seed_bundle.*` | **冻结**：SplitMix64 四流 |
| `core/decode_pdc.h` | **冻结**：M0 PDc 头（`static inline`，占用 `neuro_pdc_*`） |
| `runtime/neuro_dyn.*` | LIF/突触动力学 |
| `runtime/neuro_b3.*` | B3 编排与 rate+idf 读出（PDc 接入点） |
| `runtime/neuro_pdc.*` | PDc 运行时模块（`neuro_pdc_rt_*`） |
| `runtime/neuro_mem/sleep/prim/decode/health.*` | 记忆/睡眠/基元/解码/健康 |
| `tests/` | `test_m0.c`、`test_m5*.c`、`test_m6_*.c`、`abi_decode.c`、`pdc.c` |
| `build_*.ps1` | 各里程碑构建与回归入口 |
| `spec/` | `judgments.md`（只读）、`neuro_header.md`、`link*` |
| `audit/` | 预注册/报告；工程类由你新增 |
| `tools/` | `m9_4.c` 等测试工具（非生产路径） |
| `host/`、`vis/` | 旧 PySide6 宿主/可视化，未接新运行时 |

## 6. 冻结与硬约束

- 冻结文件：`core/container_neuro.h`、`core/neuro_types.h`、`core/seed_bundle.c`、
  `brain_b2/*`、`host_b2/*`、`ref/b3/spiking_dialogue.py`。
- 6 个哈希：`827C7083E2E44131` / `B83D69EB557F2147` / `5F55F2DB97FF748D` /
  `F36110F6D7A66BD1` / `10423E94417F3D0E` / `8660D004EF21A093`。
- 不新增块类型、不改头部、不升 `format_version`；ABI v1 只增不改。
- 不把 PDc/PPm 设为默认路径；默认路径必须逐位不变。
- 性能基准只在机器空载时跑；soak 运行期间不跑重负载。

## 7. 首轮任务

### 7.1 M9.4c 收窗判定（P0）

- 时间：2026-11-30 21:29 后（144×600 s）。
- 日志：`Experiment/soak/m9_4c_task.log`（**只在机器 1，未入库**）。
- 命令（在 `Experiment/`）：

```
powershell -ExecutionPolicy Bypass -File check_m9_4c.ps1 -Log soak\m9_4c_task.log
```

- 判据 S1–S8 见 `audit/m9_4c_prereg_2026-11-29.md`；判据与阈值零变更。
- 20:55 快照：140/144 窗，末/首吞吐 **0.602**，S4 很可能 FAIL。**如实登记，不删日志、不补窗、不自动重跑。**
- 交付：`audit/m9_4c_report_2026-11-29.md` 追加「判定」小节 + 每窗 tps 表；日志前 3 行与末 3 行。

### 7.2 soak 吞吐归因：冷启动 60 s 对照（P0）

只在机器 1 做；先确认计划任务已结束并删除：

```
schtasks /Query /TN NeuroSoakM94c
schtasks /End /TN NeuroSoakM94c
schtasks /Delete /TN NeuroSoakM94c /F
Get-Process m9_4 -ErrorAction SilentlyContinue
```

同容器、同机器、空载跑 60 s：

```
soak\m9_4.exe run soak\soak.neuro --seconds 60 --window-sec 60 --warmup 1000
```

记录：主机名、CPU 型号、`% Processor Performance`、后台负载、tps。与 soak 首/末窗只作趋势比较，
不设新阈值、不改 S4。交付：`audit/m9_4c_report_2026-11-29.md` 附注。
**是否重跑 24h 由负责人批准，且须新预注册 + 机器独占。**

### 7.3 PDc 接入 B3（P1，默认关）

先写预注册/验收项，再动代码。建议验收：

1. 默认路径（rate+idf）在 M7.1/M7.2/M7.3 + M0/M5/M6 回归下**逐位不变**；
2. 开关打开时，PDc 与 `core/decode_pdc.h` 在相同计数/脉冲输入上后验逐位相等；
3. 不新增块类型、不改 `format_version`、不破 ABI v1（需要新入口就新增符号）；
4. 失败动作：默认路径回退，不改阈值、不改容器。

接入点：`runtime/neuro_b3.c` 的读出路径；PDc 表来源需在预注册里写清楚（复用块 3/7 还是内存派生）；
若现有块无法无歧义派生，**不要硬接**，报告「缺表来源」并给建议。

### 7.4 Link codegen + 校验（P1）

1. 固定并记录 `flatc --version`；`spec/link.fbs` 原样编译。
2. codegen 目标：host 侧 C++ / Python 测试；**core 保持纯 C，不链接 C++**。
3. 写校验测试：`schema_version` 不匹配即拒绝、权限位、`E_SLEEPING`、`caps/quota`、
   未知追加字段可忽略。
4. 不实现 Body、不改运行时、不新增容器块。
5. 失败动作：只保留 schema/test，不接生产路径；在报告里登记未覆盖项。

### 7.5 PPm/工作记忆运行时化（P2）

先接口后实现：`runtime/neuro_ppm.*`，ABI v1 风格（版本函数、纯函数、只依赖 libm），
独立单测；默认路径不接。机制定义以大纲/预注册为准，不在本轮自由发明。

### 7.6 WSL2 / M9.6 环境评估（P2，可选）

只评估：WSL2 + gcc 能否重建、侧车是否可读、哪些用例必须同平台。结论可为 BLOCKED；
跨平台沿用 `neuro_header.md` §11.4 非逐位口径，不改判据。

## 8. 报告与回填

报告模板：

```
# <任务> 报告（YYYY-MM-DD）
> 预注册/验收项：<路径>
## 1. 结论
## 2. 验收实测（P1..Pn 表）
## 3. 产物（大小 + SHA-256）
## 4. 复现命令
## 5. 边界与未决
```

- **报告不写 `§6.x` / `v1.x`**；由负责人按合并顺序回填 `judgments.md`。
- 报告必须含：主机名、CPU、`gcc --version` 首行、Python/torch（如用）。
- 失败就写失败；不调阈值、不换参数重跑刷过。

## 9. 常见坑

| 坑 | 处理 |
|---|---|
| PowerShell 5 不支持 `&&`、三元 | 用 `;` 与 `$LASTEXITCODE` |
| `git -C` 输出带 `Experiment/` 前缀 | 路径比较时归一化 |
| `pdc.c` 用 `_Static_assert` | 必须 `-std=c11` |
| M7.2 脚本会查 `ref/b3/spiking_dialogue.py` 的 git 状态 | 不要动该文件 |
| `.gitignore` 忽略 `*.json`、`*.log` | 指标用 `.jsonl`/`.md` |
| 两台 Windows 数据混比 | 只同机同编译器同参数比较 |
| soak 结束前跑基准 | 等判定与冷启动对照完成 |
| 同时改 A 的文件 | 只提接口需求，不直接改 |

## 10. 回传清单（开工后第一轮）

1. 主机名、CPU、`gcc --version` 首行、Python/torch 版本。
2. 7 个构建/回归的计数日志（M0/M5/M5b/M5c/M6-prep/M6-txn/PDc）。
3. 选定分支与首轮任务预注册/验收项路径。
4. M9.4c 判定与冷启动对照结果（若由你执行）。

---

*本文件只定交接方式，不改任何判据、阈值与容器格式。*
