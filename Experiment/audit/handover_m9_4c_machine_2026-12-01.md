# 本机交接文档：M9.4c §7.1 收窗判定 + §7.2 冷启动 60 s 归因

> 执行对象：拿到本运行包的机器（优先机器 1，即跑 24h soak 的那台）。
> 基线：仓库 `main@15f40f2`（v1.161 → v1.162）；判据见 `audit/m9_4c_prereg_2026-11-29.md`（S1–S8，含补充 1–4）。
> **判据与阈值零变更**；不删日志、不补窗、不自动重跑 soak。

## 0. 一分钟速览

- 包位置：`D:\m9_4c_run_package`，本文件在 `Experiment\audit\`。
- 两项任务：
  1. §7.1 用 `check_m9_4c.ps1` 对 `soak\m9_4c_task.log` 做 S1–S8 判定；
  2. §7.2 清理计划任务、空载，用 `soak\m9_4.exe` + `soak\soak.neuro` 跑 60 s 冷启动对照。
- 前置：`soak\` 下需有机器 1 的 `m9_4c_task.log` / `soak.neuro` / `m9_4.exe`；
  缺二进制时先用 `build_m9_4_only.ps1` 重建（同参数 1,024 × 4）。
- 交付：`audit\m9_4c_report_TEMPLATE.md` 填好的报告（或按本文件 §5 模板），写明主机名、CPU、gcc 版本、每窗 tps、冷启动原始输出。

## 1. 范围与边界

| 做 | 不做 |
|---|---|
| 在本机跑 §7.1 判定、§7.2 冷启动 | 重跑 24h soak |
| 记录主机名/CPU/负载/tps | 改阈值、改 S4、改容器格式 |
| 缺材料时如实登记 BLOCKED | 删除或篡改日志、补窗、跨机混比 |

## 2. 材料与前置

`Experiment\soak\` 应存在：

| 文件 | 用途 | 来源 |
|---|---|---|
| `m9_4c_task.log` | §7.1 判定输入 | 机器 1 的 `Experiment/soak/` |
| `soak.neuro` | §7.2 同容器冷启动 | 机器 1 的 `Experiment/soak/` |
| `m9_4.exe` | §7.2 同二进制冷启动 | 机器 1 的 `Experiment/soak/` |

缺二进制/容器时构建（不启动 soak）：

```
cd D:\m9_4c_run_package\Experiment
powershell -ExecutionPolicy Bypass -File build_m9_4_only.ps1
```

环境记录（回填报告）：

```
hostname
wmic cpu get name
gcc --version
```

## 3. §7.1 收窗判定（P0）

在 `Experiment\` 目录：

```
powershell -ExecutionPolicy Bypass -File check_m9_4c.ps1 -Log soak\m9_4c_task.log
```

通过输出示例：

```
PASS windows=144 ticks=... hours=24.00 rss=...MB grow=...MB fd=.. .. decay=...
```

判据（阈值零变更）：

| 编号 | 项 | 通过口径 |
|---|---|---|
| S1 | 完成与有限 | 144 窗；`finite=1`；脉冲 >0；`step_ok=1` |
| S2 | 内存 | `max_grow ≤ 8 MB` 且 `max_rss ≤ base×1.10` |
| S3 | 句柄 | `fd_max − fd_min ≤ 2` |
| S4 | 吞吐 | `decay = tps_last/tps_first ≥ 0.90` |
| S5 | 确定性 | `crc_w = 33d58316`；`crc_trace` 只报告 |
| S6 | 无回归 | 本项不改运行时 |
| S7 | 窗口完整 | 144 条 `WINDOW`，序号 0..143 连续 |
| S8 | 墙钟 | 总墙钟 ≥ 23.5 h |

失败动作：任一不满足即不通过；S4 失败记「吞吐退化」并附每窗 tps；窗口缺失/乱序判 S7 失败；
机器休眠/重启判无效运行，**不补跑、不重跑刷过**。

记录：完整命令输出、日志首 3 行、末 3 行、144 窗 `ticks/tps/rss/fd/spk/elapsed`。

## 4. §7.2 cold start 60 s 对照（P0）

先在机器 1 确认计划任务已结束并删除：

```
schtasks /Query  /TN NeuroSoakM94c
schtasks /End    /TN NeuroSoakM94c
schtasks /Delete /TN NeuroSoakM94c /F
Get-Process m9_4 -ErrorAction SilentlyContinue
```

（`/Query` 报「系统找不到指定的文件」= 任务本就不存在；`Get-Process` 无输出 = 无残留进程。）

空载确认后（关闭重负载，记录 `% Processor Performance`、后台负载、可用内存），同机同容器同二进制：

```
cd D:\m9_4c_run_package\Experiment
soak\m9_4.exe run soak\soak.neuro --seconds 60 --window-sec 60 --warmup 1000
```

- `--window-sec 60` 输出 1 窗；报告 §4 样例用 2 窗 × 30 s，可改 `--window-sec 30` 对齐。
- 记录 `WINDOW` / `METRIC` 的 `tps_first`、`tps_last`、`decay`、`crc_w`、`crc_trace`、`finite`、`step_ok`。
- 与 soak 首/末窗**只作趋势比较**：不设新阈值、不改 S4。

## 5. 报告模板（写入 `audit\m9_4c_machine_report_<日期>.md`）

```
# M9.4c 机上任务报告（YYYY-MM-DD）
> 预注册：audit/m9_4c_prereg_2026-11-29.md
> 交接：audit/handover_m9_4c_machine_2026-12-01.md
## 0. 环境（主机名 / CPU / gcc / 时间 / 是否机器 1）
## 1. §7.1 判定（命令输出 + S1–S8 表 + 日志首末 3 行 + 每窗 tps 表）
## 2. §7.2 冷启动（schtasks 清理输出 + 空载证据 + WINDOW/METRIC + 趋势对比）
## 3. 产物（大小 + SHA-256）
## 4. 边界与未决（是否重跑 24h：须负责人批准 + 新预注册 + 机器独占）
```

## 6. 纪律与常见坑

| 项 | 要求 |
|---|---|
| 日志 | 不删、不改、不补窗 |
| 重跑 | 不自动重跑 soak；重跑须负责人批准 + 新预注册 + 机器独占 |
| 判据 | S1–S8 与阈值零变更；S5 只断言 `crc_w=33d58316` |
| 冷启动 | 必须同机、同容器、同二进制；跨机不比较绝对吞吐 |
| 空载 | 冷启动前关闭后台重负载，否则 tps 偏低会被误判为退化 |
| PowerShell 5 | 不支持 `&&`/三元，用 `;` 与 `$LASTEXITCODE` |
| 目录 | 判定脚本依赖相对路径 `soak\`，务必先 `cd Experiment` |
| 误用 | `run_m9_4c.ps1` 会启动 24h soak，本两项任务都不要用它 |

## 7. 回传清单

1. 主机名、CPU 型号、`gcc --version` 首行。
2. §7.1：`check_m9_4c.ps1` 完整输出（或 BLOCKED 原因）+ 日志首末 3 行 + 每窗 tps。
3. §7.2：schtasks 清理输出、空载证据、`WINDOW`/`METRIC` 原始行。
4. 产物大小与 SHA-256。

*本文件只定执行方式，不改任何判据、阈值与容器格式。*
