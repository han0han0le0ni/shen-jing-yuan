# M9.4c 收窗判定与冷启动对照：本机状态（2026-11-30）

> 依据：`audit/m9_4c_prereg_2026-11-29.md`（S1–S8）、交接文档 §7.1/§7.2。
> **判据与阈值零变更**；不删日志、不补窗、不自动重跑。

## 1. 结论

**P0 两项在本机 BLOCKED，未在本机产生判定。** 本机不是运行 24h soak 的「机器 1」：

> 后续同步：远程 `main` 已由负责人在机器 1 完成判定并回填
> `audit/m9_4c_report_2026-11-29.md`（提交 `11912d6`）：
> `PASS windows=144 ticks=4607643654 hours=24.00 ... decay=0.9264`，S1–S8 全过。
> 本文件只保留「本机无日志」的交接阻断记录，不构成新的科学结论。

| 检查 | 结果 |
|---|---|
| 主机名 | `DESKTOP-CJ5IBP9`（交接未给出机器 1 主机名，无法对号） |
| `Experiment/soak/` 目录 | 不存在 |
| `soak/m9_4c_task.log` | 全盘搜索 `C:\`、`D:\` 未找到 |
| `soak/soak.neuro` | 全盘搜索未找到 |
| 计划任务 `NeuroSoakM94c` | `schtasks /Query` 报「系统找不到指定的文件」 |
| 进程 `m9_4` | 无 |

因此：

- §7.1 收窗判定**无法执行**（`check_m9_4c.ps1` 需要机器 1 的日志）；
- §7.2 冷启动 60 s 对照**无法执行**（需要同容器 `soak/soak.neuro` 与同一台机器，才可与首/末窗作趋势比较）。

## 2. 需要机器 1 提供的最小材料

1. `Experiment/soak/m9_4c_task.log` 全文（或至少前 3 行 + 末 3 行 + 144 条 `WINDOW` 行）；
2. 该机 `hostname`、CPU 型号；
3. 20:55 快照之后的现场信息（若需归因）。

材料到位后在本机或机器 1 执行：

```
cd Experiment
powershell -ExecutionPolicy Bypass -File check_m9_4c.ps1 -Log soak\m9_4c_task.log
```

并按预注册 S1–S8 登记判定；S4 若失败，如实记为「吞吐退化」，附每窗 tps。

## 3. 冷启动对照（已由机器 1 完成）

`audit/m9_4c_report_2026-11-29.md` §4 已记录机器 1 在 2026-11-30 21:30 完成的同容器冷启动对照；
本机没有 `soak/soak.neuro`，未重复执行。若需复核，材料与命令如下：

```
schtasks /Query /TN NeuroSoakM94c
schtasks /End /TN NeuroSoakM94c
schtasks /Delete /TN NeuroSoakM94c /F
Get-Process m9_4 -ErrorAction SilentlyContinue
soak\m9_4.exe run soak\soak.neuro --seconds 60 --window-sec 60 --warmup 1000
```

记录：主机名、CPU、`% Processor Performance`、后台负载、tps；只作趋势比较，不设新阈值、不改 S4。
是否重跑 24h 由负责人批准，且须新预注册 + 机器独占。

## 4. 边界

- 本文件不产生任何通过/不通过结论，不修改 `m9_4c_report_2026-11-29.md` 的运行中记录；
- 未改 `tools/m9_4.c`、`run_m9_4c.ps1`、`check_m9_4c.ps1`；
- 未触碰 `Experiment/soak/`（本机不存在）。

*本文件只登记 P0 交接阻断与所需材料，不改任何判据、阈值与容器格式。*
