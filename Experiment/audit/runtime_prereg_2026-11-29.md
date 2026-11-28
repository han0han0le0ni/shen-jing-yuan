# M5c 预注册：完整运行时接入（LIF + 多尺度迹 + R-STDP）（2026-11-29）

> 承接 `audit/m5b_layers_2026-11-29.md` §5 第 1 条与 `spec/neuro_header.md` §7 遗留项。
> **阈值零变更**；`format_version` 仍 1；M0 接口与 B1/B2 冻结代码零改动。
> 本文件先于实现写定；下文 C1–C7 不得事后放宽。

## 1. 范围与来源

| 做 | 不做 |
|---|---|
| 把 B1 核心动力学接入容器运行时：LIF 膜电位、不应期、多尺度资格迹、R-STDP 更新 | 不移植 B1 的全部实验变体（fwd/ssp/psel/sym/t1 等） |
| 保留 B1 的 `er_eligible` / `frozen` 隔离语义 | 不改容器格式、不新增头部字段 |
| `play` 只读推理（N tick，零写入） | 不把 B3 的 Python 对话栈（SNC/记忆槽/基元链）移植到 C |
| `forge` 可写训练（N tick + delta 日志 + 回滚） | 不宣称 B1/B2 能力提升 |
| T10：回滚后 100 tick 漂移 | 不重跑 B1/B2/B3 判据 |
| 跨进程共享只读映射 | 跨进程共享可写映射 |

**B1 来源**：`brain/benchmark1_core.c`（`update_neurons` / `update_eligibility_traces` /
`compute_stdp_kernel` / `process_reward_queue`）与 `brain/benchmark1_core.h` 默认参数：
`MEMBRANE_DECAY=0.95`、`MEMBRANE_REST=-65`、`SPIKE_THRESHOLD=-50`、`REFRACTORY_TICKS=3`、
`trace_k=3`、`tau_trace_k={20,100,500}`、`trace_alpha=1/3`、`stdp_a_plus=0.1`、
`stdp_a_minus=0.12`、`tau_stdp=20`、`learning_rate=0.005`、`psp_factor=10.0`、
`weight∈[0.001,5.0]`、`reward_baseline_window=100`、迹截断 ±5.0。

**忠实性说明**：`compute_stdp_kernel` 在 B1 中对两个方向都传入正 `delta_t`，实际只产生 LTP；
运行时按 B1 实现原样移植（不擅自改成标准 STDP 符号），并在报告中登记该已知偏差。

**B3 边界**：B3 的对话/基元/记忆层在 `ref/b3/*.py`，与容器运行时不同层；本轮只提供 C 侧
`neuro-core/forge/play` 可调用回路，不移植 Python 栈，B3 判据（§6.122）不变。

## 2. 运行时接口（新增）

`runtime/neuro_dyn.h` / `runtime/neuro_dyn.c`：

- `NeuroDynParams`：B1 默认参数（可由调用方覆盖）。
- `NeuroDyn`：容器突触指针（只读或可写）、神经元状态数组（`v/last_spike/refractory/fired`）、
  tick、奖励基线环形窗、可选 delta 日志路径。
- `ndyn_step(dyn, external_current[], reward)`：一个 tick；返回本 tick 发放数。
- `ndyn_apply_reward_error(dyn, err)`：按 `lr * err * Σαe` 更新，只作用于
  `ER_ELIGIBLE && !FROZEN`；clamp `[0.001,5.0]`；可写模式逐条写 delta。
- `ndyn_clear_traces(dyn)`：`e=0`、`last_tick=0`（回滚后运行时级迹结算）。
- `ndyn_reset_state(dyn)`：神经元状态与 tick 归零（用于重放）。

## 3. 验收项（全部必须通过）

| 编号 | 项 | 通过口径 |
|---|---|---|
| C1 | 确定性 | 同容器副本、同输入、同奖励序列，两次独立运行后 weight 热块 **逐位相等**；发放总数相等 |
| C2 | 隔离与方向 | 手工置 `e=1` 后 `err=+0.5`：仅 `ER_ELIGIBLE && !FROZEN` 的 w 增加；`FROZEN` 与非 eligible **逐位不变**；`err=-0.5` 使该突触 w 减少；clamp 到 `[0.001,5.0]` |
| C3 | play 只读 | `play --ticks 100` 退出 0；文件 SHA-256 前后一致；`digest_ok=1` |
| C4 | T10 回滚漂移 | 检查点→100 tick（tick 50 奖励 +1）→回滚（间隔未知→迹清零）→重放同 100 tick：两次末态权重 **逐位相等**，`max|Δw| = 0`（阈值 0）；`trace_action=cleared`；报告回放 delta 条数 |
| C5 | 跨进程共享只读 | 同一容器被两个 `play` 进程同时启动、均退出 0；文件 SHA-256 前后一致 |
| C6 | 性能 | 256 神经元 / 4096 突触 / 100 tick 的 tick/s 与突触更新/s（报告值，不设门槛） |
| C7 | 冻结零改动 | `827C7083…` / `B83D69EB…` / `5F55F2DB…` / `F36110F6…` / `10423E94…` / `8660D004…` 不变 |

## 4. 失败动作

任一项不通过：如实登记「运行时接入未闭环」与失败项，不调参、不放宽口径；
M5a/M5b 结论不受影响；B1/B2/B3 判据与状态不变。

## 5. 口径说明

- C4 的「漂移 0」是**确定性重放口径**：检查点保存权重与迹（全 0）；回滚清迹后重放相同输入，
  必须逐位复现；它不是「不同轨迹间的统计漂移」。
- 运行时是工程回路，不用于能力评估；B1 的 80%/30pp 与 B2 的 medR 判据仍以原基准二进制为准。