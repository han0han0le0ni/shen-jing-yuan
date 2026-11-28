# M6 前置件预注册：神经元状态落盘 + 选择性信用（2026-11-29）

> 承接 `audit/runtime_2026-11-29.md` §4 第 3 条（神经元状态不落盘）与 §4 第 5 条（信用分配全局）。
> **阈值零变更**；`format_version` 仍 1；不改 `container_neuro.h` / `neuro_types.h`；
> B1/B2 冻结代码零改动。本文件先于实现写定。

## 1. 方案

| 做 | 不做 |
|---|---|
| 新增**状态侧车**（sidecar）文件：`v/last_spike/refractory/fired/tick/total_spikes/奖励基线/奖励窗` | 不改 `.neuro` 容器格式，不新增块类型 |
| 侧车 CRC32 + 尺寸/参数/突触数校验 + 临时文件→flush→rename 原子替换 | 不把侧车塞进 `metadata` 冷块 |
| `forge_checkpoint_state` / `forge_restore_state`：容器检查点 + 侧车一起存取 | 不实现跨机器状态迁移（同一构建内使用） |
| 全状态回滚：恢复容器（含迹）+ 侧车，继续运行与原轨迹逐位一致 | 不改变 M5 的 delta 模式回滚语义（仍只回放 weight + 迹结算） |
| 选择性信用：`post ∈ [lo, hi)` 过滤，叠加 `ER_ELIGIBLE && !FROZEN` | 不实现 B1 的完整动作/赢家选择链 |

**为什么用侧车**：容器类型枚举属于 M0 冻结接口，新增块类型必须升 `format_version`；
本轮不授权改格式，因此运行时状态放在旁路文件。侧车与容器检查点同代（同一 tick），
由调用方成对保存/恢复。

## 2. 侧车格式（v1）

```
magic[8] = "NDYNST01"
u32 version = 1
u32 header_size = sizeof(NeuroStateHeader)
u32 neuron_count
u32 tick
u32 baseline_window
i32 hist_head
i32 hist_count
u32 reserved = 0
u64 syn_count
u64 total_spikes
f64 reward_baseline
NeuroDynParams hp            // 原始结构，同构建内比对
--- 紧随其后 ---
f64 v[n]
i32 last_spike[n]
i32 refractory[n]
u8  fired[n]
f64 reward_hist[window]
u32 crc32                     // 覆盖以上全部字节
```

读取时校验：magic/version/`header_size`/`neuron_count`/`syn_count`/`baseline_window`/
`hp` 与当前运行体一致；文件长度精确匹配；CRC32 通过。任一不符即拒绝。

## 3. 验收项（全部必须通过）

| 编号 | 项 | 通过口径 |
|---|---|---|
| D1 | 侧车往返 | 保存→加载到同尺寸新运行体：`v/last_spike/refractory/fired/tick/total_spikes/reward_baseline/reward_hist` **逐位相等**；单字节损坏 → `NEURO_E_STATE_CORRUPT`；neuron_count 不符 → `NEURO_E_STATE_MISMATCH` |
| D2 | 全状态回滚 | tick 50 保存容器+侧车 → 跑到 tick 100（A）→ `forge_restore_state` → 再跑 50 tick（B）：A/B 的权重、`v`、`last_spike`、`refractory`、`fired`、`tick`、`total_spikes` **逐位相等**，`max|Δ|=0` |
| D3 | 对照（证明侧车必需） | 只恢复容器、`ndyn_init` 后手工置 `tick=50`（不带侧车）→ 跑 50 tick（C）：C 与 A **必须不同** |
| D4 | 选择性信用 | 置 `e=1`、scope `[64,128)`、`err=+0.5`：仅 `post∈[64,128)` 且 `ER_ELIGIBLE && !FROZEN` 的 w 变化；范围外逐位不变；清除 scope 后恢复全局更新 |
| D5 | 回归 | M0 96/0、M5a 128/0、M5b 42/0、M5c 48/0；6 个冻结哈希不变 |
| D6 | 开销 | 侧车字节数、保存/加载耗时（报告值，不设门槛） |

## 4. 失败动作

任一项不通过：登记「M6 前置件未闭环」与失败项，不调参、不放宽口径；
M5c 及其之前结论不变；B1/B2/B3 判据与状态不变。

## 5. 边界

- B3 的 Python 对话/SNC/记忆栈仍未移植；本轮只解决运行时状态的持久化与信用范围。
- 侧车与容器必须成对使用；单独恢复容器或单独恢复侧车均视为不完整回滚。
- `neuro_io_rollback`（delta 模式）行为不变：只回放 weight 并结算迹，**不**恢复神经元状态；
  需要全状态一致性时必须用 `forge_restore_state`。