# Link 端口契约 v1 · 一页说明

> 配套 schema：`spec/link.fbs`；权威字段表：`spec/link_schema.md`（本页不新增字段，只解释）。
> **状态**：`flatc` 未安装，`.fbs` 未经编译器验证；本轮**未生成绑定、未实现权限/版本校验、无 Body 实现**。

## 1. 端口与消息体（8/8 覆盖）

| # | 端口 | 方向 | 消息体（`.fbs` 表） | 一句话 |
|---|---|---|---|---|
| 1 | BRAIN.IN | Body→Brain | `BrainIn` | 送模态特征句柄 + 长度 + 上下文位（执行期/试次间/睡眠） |
| 2 | BRAIN.IN.MODULATION | Body→Brain | `BrainInModulation` | 送奖励、新颖性、误差向量与来源；`reward_valid=0` 时整条奖励丢弃 |
| 3 | BRAIN.OUT.PROPOSE | Brain→Body | `BrainOutPropose` | 回意图 id、类型、置信度、Top-K 后验句柄 |
| 4 | BRAIN.IN.EXECUTE | Body→Brain | `BrainInExecute` | 请求执行某意图，附基元链最大长度 |
| 5 | BRAIN.HEALTH | Brain→Body | `BrainHealth` | 结构完好度、越界权重/异常迹 ppm、降级标志 |
| 6 | BRAIN.REPAIR | Body→Brain | `BrainRepair` | 请求回到指定检查点并指定迹策略 |
| 7 | BRAIN.SLEEP | Body→Brain | `BrainSleep` | 请求进入睡眠（触发条件 + 重放预算） |
| 8 | CAPS / QUOTA | 双向 | `CapsQuota` | 能力位与配额的协商 |

信封 `Envelope{schema_version, msg_type, tick, payload}`；`msg_type` = 端口号 1..8。
`payload` 为 `PortPayload` union，8 个成员与上表一一对应；未识别的 `msg_type` 视为 `E_BAD_ARG`，
不得按端口 1 兜底解析。

所有消息体都是定长句柄/标量（最大 512 B），真实特征、后验、标签、检查点数据都在消息体之外，
由句柄指向共享内存；因此本契约不规定这些外部块的内容格式（分别由容器区块与 Body 侧管理）。

## 2. 版本协商

- `schema_version` 当前为 1。**不匹配即拒绝，不做降级解析、不尽力解析**，并写 `health.jsonl`
  （含 `schema_version`、`msg_type`、`tick`、错误码）。
- 错误映射：`schema_version` 高于本端支持 → `E_FORMAT_TOO_NEW`；低于本端最低支持或无法识别 → `E_BAD_ARG`。
  容器版本门控仍按 `neuro_header.md` §4 的 `E_RUNNER_TOO_OLD`，不在信封层重复判定。
- 演进规则：只允许**表尾追加**字段，新字段必须可默认（标量 0 / bool false / 向量空）；
  禁止重排、改名、收窄类型、改语义。改语义或删除 = 升 `schema_version` 主版本；
  union 只能追加成员（新端口消息），移除成员视为破坏性变更。

## 3. 权限矩阵（谁可以做什么）

| 主体 | 读权重 | 写权重 | 写调质 | 触发睡眠 | 结构裁决 |
|---|---|---|---|---|---|
| Body（UI/调度） | 否 | 否 | 是（经端口 2） | 是（经端口 7） | 否 |
| Body-SNC | 否 | 否 | 否 | 否 | 否 |
| Brain（core） | 是 | 是 | 只读 | 执行 | 只读运行 |
| Brain-SNC（forge） | 是 | 是 | 只读 | 调度 | 是 |
| neuro-play | 是 | 否 | 否 | 否 | 否 |

端口层只授予矩阵的子集：

| port_id | direction | principal（授权发起方） | max_payload | 授予位 |
|---|---|---|---|---|
| 1 | 1 | PRINCIPAL_BODY | 256 | 无 |
| 2 | 1 | PRINCIPAL_BODY | 256 | `can_write_modulation` |
| 3 | 2 | PRINCIPAL_BRAIN_CORE | 512 | 无 |
| 4 | 1 | PRINCIPAL_BODY | 64 | 无（执行权在 Brain） |
| 5 | 2 | PRINCIPAL_BRAIN_CORE | 64 | 无 |
| 6 | 1 | PRINCIPAL_BODY | 64 | 无（只是请求，不直接写权重） |
| 7 | 1 | PRINCIPAL_BODY | 64 | `can_trigger_sleep` |
| 8 | 0 | PRINCIPAL_BODY | 128 | 无 |

`direction`：0 双向 / 1 Body→Brain / 2 Brain→Body。**权重读写与结构裁决不经 Link 暴露**，
因此 8 个端口的 `can_read_weights` / `can_write_weights` / `can_decide_structure` 全为 false；
Brain-SNC 的结构裁决在其内部路径完成，不占用端口。`max_payload` 为本版默认，可按 `CapsQuota` 收紧，
不得放宽超过字段类型上限。

## 4. 错误语义

- `E_SLEEPING`：睡眠态收到 `BrainInExecute`。**不执行、不排队到醒后**，只回错误；调用方需等 HEALTH 报
  非睡眠或自行重试。
- `E_NO_INTENT`：`intent_id` 不在意图缓冲或已超时（EXECUTE 与 PROPOSE 的时间窗不重叠也归此类）。
- `E_QUOTA`：新增神经元/连接会突破 `CapsQuota` 硬上限。**拒绝而非截断**，且不产生部分写入。
- `E_DEGRADED`：调质处于降级模式，MODULATION 被降权/丢弃时回写；`E_FORMAT_TOO_NEW` 见 §2、
  `E_RUNNER_TOO_OLD` 属容器门控（`neuro_header.md` §4）；`E_BAD_ARG` 覆盖枚举越界、
  `er_dim∉[1,4]`、`top_k>16`、`m_er` 长度≠4、`feature_len` 与句柄区间不符等。

## 5. caps / quota 默认值与上限

- `caps` 位：bit0 文本、bit1 图像、bit2 音频、bit3 关节、bit4 记忆；未定义位写 0、读时忽略。
- 默认值：`max_links_per_n=12`、`burst_tick_hz=60`、`idle_tick_hz=5`、`compete_tick_hz=30`。
- `max_neurons` 不在端口层设隐式常数，由运行体配置给出；端口只做透传与比较。
- 硬上限即字段可表示范围：`max_neurons`/`caps` ≤ 2³²−1，`max_links_per_n`/各 `*_tick_hz` ≤ 65535；
  超出按 `E_BAD_ARG`，配额不足按 `E_QUOTA`。

## 6. 非目标与边界

- **不传裸指针、不传宿主地址**；跨进程只传「句柄 + 长度 + 偏移」，句柄指向共享内存/映射，
  生命周期与可读性由 Body 侧保证，接收方不得越界读。
- `BrainIn` 不得携带奖励或权重；奖励只走端口 2，权重不经过任何端口。
- 句柄不可跨机器传输；跨进程仅限同机只读共享（与 `neuro_header.md` §7 口径一致）。
- 跨后端/跨编译器的浮点结果按 `neuro_header.md` §11.4 采用**非逐位等价**口径；`f32` 字段按 IEEE754
  编码，但不承诺不同执行器逐位一致，也不得据此复用 B1/B2/B3 哈希。
- 本轮范围仅 schema 与契约文本：**未 codegen、未实现校验、无 Body/运行时改动**，
  `spec/link_schema.md` 保持原样。

## 7. 状态标注（如实登记）

- `flatc` **未安装**，`link.fbs` **未经任何 FlatBuffers 编译器验证**；语法正确性仅来自逐行人工自查。
- 未生成 C/Python 绑定，未跑编译期/运行期兼容性回归，未与 `link_schema.md` 做自动化字段比对。
- 权限矩阵、版本门控、`max_payload` 目前**只是声明**，没有任何代码执行这些检查。
- 无 Body 实现，无 `core/*`、`runtime/*` 改动；`Experiment/soak/` 未触碰。

## 8. 后续（未完成，列入 M5 落地）

1. 安装 `flatc` 后编译 `link.fbs`，逐行核对生成代码与本文表名/字段名；
2. 生成 C 头与 Python 绑定，并加「旧消息新 runner / 新消息旧 runner」兼容性回归；
3. 权限矩阵与版本门控的运行时校验（当前仅为声明）；
4. 用 `neuro-core` 空桩跑通 PROPOSE→EXECUTE 往返。
