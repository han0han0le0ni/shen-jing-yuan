# M9.4c 机上任务报告（2026-12-01）

> 预注册：`audit/m9_4c_prereg_2026-11-29.md`（S1–S8，含补充 1–4）
> 交接：`audit/handover_m9_4c_machine_2026-12-01.md`（§7.1 / §7.2）、`audit/handover_b_2026-11-30.md`
> **判据与阈值零变更**；未删日志、未补窗、未重跑 soak。

## 0. 环境

| 项 | 值 |
|---|---|
| 主机名 | `DESKTOP-CJ5IBP9` |
| CPU 型号 | AMD Ryzen 9 8945HX（基准 2501 MHz） |
| 内存 | 总 15,584 MB；空闲 2,524 MB |
| 操作系统 | Windows 11 专业工作站版 10.0.26300 |
| `gcc --version` 首行 | `gcc.exe (MinGW-W64 x86_64-ucrt-posix-seh, built by Brecht Sanders, r3) 16.2.0` |
| 执行时间 | 2026-12-01 17:35（Asia/Shanghai） |
| 是否机器 1（soak 机） | **否**：本机无 24h soak 日志与原始容器 |

## 1. §7.1 收窗判定（S1–S8）

- 命令（在 `Experiment\`）：

```
check_m9_4c.ps1 -Log soak\m9_4c_task.log
```

- 结果：**BLOCKED（未判定）**

```
BLOCKED: FAIL: log not found: soak\m9_4c_task.log
```

原因：本机不是机器 1，`Experiment\soak\` 下只有 `run_m9_4c.cmd`，
没有 `m9_4c_task.log`。全盘亦未找到该日志。没有日志无法做 S1–S8 判定，
**不伪造、不用报告里的数字代替日志**。

| 编号 | 项 | 实测 | 结果 |
|---|---|---|---|
| S1 | 完成与有限 | — | 未判定（BLOCKED） |
| S2 | 内存 | — | 未判定（BLOCKED） |
| S3 | 句柄 | — | 未判定（BLOCKED） |
| S4 | 吞吐 | — | 未判定（BLOCKED） |
| S5 | 确定性 | — | 未判定（BLOCKED） |
| S6 | 无回归 | — | 未判定（BLOCKED） |
| S7 | 窗口完整 | — | 未判定（BLOCKED） |
| S8 | 墙钟 | — | 未判定（BLOCKED） |

- 日志首 3 行 / 末 3 行：无（文件不存在）。
- 每窗 tps 表：无（文件不存在）。

**解除阻断所需最小材料**：机器 1 的 `Experiment/soak/m9_4c_task.log` 全文
（或至少首 3 行 + 末 3 行 + 144 条 `WINDOW`）。拷入本包 `Experiment\soak\` 后重跑上面的命令即可。

## 2. §7.2 冷启动 60 s 对照

### 2.1 计划任务清理

```
schtasks /Query  /TN NeuroSoakM94c   → ERROR: The system cannot find the file specified.
schtasks /End    /TN NeuroSoakM94c   → ERROR: The system cannot find the file specified.
schtasks /Delete /TN NeuroSoakM94c /F→ ERROR: The system cannot find the file specified.
Get-Process m9_4                     → 无输出（无残留进程）
```

结论：本机从不存在 `NeuroSoakM94c` 任务，也无 `m9_4` 残留进程，无争用。

### 2.2 构建（同参数重建容器与二进制）

```
build_m9_4_only.ps1
→ OK built ...\soak\soak.neuro neurons=1024 fan_in=4 syn=4096 bytes=131192 crc=c554cf87
→ built m9_4.exe / bench_dyn.exe
```

> 说明：本机没有机器 1 soak 后的原容器，故用同一参数（1,024 × 4）确定性重建。
> 容器字节与本机重建一致，但**无法证明**与机器 1 原件逐字节相同（原件不在本机）。

### 2.3 空载情况

| 时点 | `% Processor Performance` | `% Processor Time(_Total)` | 空闲内存 |
|---|---|---|---|
| 运行前 | 151.9% | 11.3% | 1,669 MB |
| 运行后 | 164.6% | 11.8% | 2,524 MB |

> 机器**并非真正空载**：总内存 15.2 GB、仅约 1.7–2.5 GB 空闲，仍有后台进程。
> 记录在此，供解读时打折。

### 2.4 实测

命令（在 `Experiment\`）：

```
soak\m9_4.exe run soak\soak.neuro --seconds 60 --window-sec 60 --warmup 1000
```

原始输出：

```
START seconds=60 window_sec=60 windows=1
WINDOW i=0 ticks=4110678 tps=68511.3 rss=5.07 fd=63 spk=841866920 elapsed=60
METRIC {"ticks":4110678,"windows":1,"neurons":1024,"syn":4096,"base_rss_mb":4.98,"max_rss_mb":5.07,"max_grow_mb":0.09,"fd_min":63,"fd_max":63,"tps_first":68511.3,"tps_last":68511.3,"decay":1.0000,"spikes":841866920,"crc_w":"33d58316","crc_trace":"46b9ea97","finite":1,"step_ok":1,"rss":[5.07],"fds":[63],"tps":[68511.3],"spk_per_window":[841866920]}
CHECKS 1 FAIL 0
EXITCODE=0 WALL_SEC=60.57
```

| 项 | 实测 |
|---|---|
| tps | 68,511.3 |
| tps_first / tps_last | 68,511.3 / 68,511.3（单窗，`--window-sec 60`） |
| decay | 1.0000（单窗无趋势含义） |
| crc_w | `33d58316`（与预注册一致，权重未变） |
| crc_trace | `46b9ea97`（只报告；随机器速度变，见预注册补充 1） |
| finite / step_ok | 1 / 1 |
| max_grow | 0.09 MB |
| fd | 63 |

### 2.5 解读与边界（重要）

- 本机**不是机器 1**，容器是**同参数重建**而非 soak 后原件，且机器**非空载**；
- 本机也没有 soak 的 `WINDOW` 首/末窗，**无可比对象**；
- 因此本次 60 s 结果**只能作为本机冷启动基线参考，不能用于 §7.2 的吞吐归因结论**；
- 真正的 §7.2 归因必须在机器 1：同机、同 `soak.neuro`、同 `m9_4.exe`、空载重做，
  再与 soak 首/末窗只作趋势比较；不设新阈值、不改 S4。

## 3. 产物（大小 + SHA-256）

| 文件 | 大小 (B) | SHA-256 |
|---|---|---|
| `soak/soak.neuro` | 131,192 | `DFEA50289FABEE74F25E1BE7DABD1E454079B8112B9D086BC28E21C7A891CD2B` |
| `soak/m9_4.exe` | 110,280 | `DB8C3EDCD55740410E4D61A1C7668BD87CB534C63217277E2249487316D77990` |
| `soak/bench_dyn.exe` | 111,944 | `245B62029591064D60F726AD27C0CA491D6C290EDB15446A1B7B3359DB8C2804` |
| `soak/m9_4c_task.log` | 不存在 | — |

## 4. 复现命令

```
cd D:\m9_4c_run_package\Experiment

# §7.1（需先放入机器 1 的 soak\m9_4c_task.log）
check_m9_4c.ps1 -Log soak\m9_4c_task.log

# §7.2
schtasks /Query /TN NeuroSoakM94c
schtasks /End   /TN NeuroSoakM94c
schtasks /Delete /TN NeuroSoakM94c /F
Get-Process m9_4 -ErrorAction SilentlyContinue
build_m9_4_only.ps1
soak\m9_4.exe run soak\soak.neuro --seconds 60 --window-sec 60 --warmup 1000
```

## 5. 边界与未决

1. **§7.1 BLOCKED**：缺机器 1 的 `soak\m9_4c_task.log`；材料到位后重跑即可出 S1–S8 判定。
2. **§7.2 未成立**：本机非机器 1、容器为重建、机器非空载；结果仅为本机基线，不作归因。
3. 是否重跑 24h：须负责人批准，且**新预注册 + 机器独占**；本包不提供重跑命令。
4. 未修改任何判据、阈值、容器格式；未改 `tools/m9_4.c`、`check_m9_4c.ps1`、`run_m9_4c.ps1`。
