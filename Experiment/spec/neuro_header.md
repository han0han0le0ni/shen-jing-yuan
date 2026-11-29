# `.neuro` 容器头 · 定稿 v1（M0 冻结）

> 依据：设计定稿 §9.1 / §9.2；实现：`core/container_neuro.h`
> 验收：`build_m0.ps1`

## 1. 头部布局（72 B，小端，packed）

| 偏移 | 字段 | 类型 | 值 / 说明 |
|---|---|---|---|
| 0 | `magic[8]` | u8×8 | `NEURO\0\0\1` |
| 8 | `bom` | u8 | `0x01` = 小端 |
| 9 | `float_format` | u8 | `0x01` = IEEE 754 |
| 10 | `format_version` | u16 | 当前 1 |
| 12 | `min_runner_version` | u16 | 当前 1 |
| 14 | `header_size` | u16 | 必须等于 72 |
| 16 | `seed.structure` | u64 | 结构初始化流 |
| 24 | `seed.weight` | u64 | 权重初始化流 |
| 32 | `seed.noise` | u64 | 噪声流 |
| 40 | `seed.trial_order` | u64 | 试次顺序流 |
| 48 | `config_digest[8]` | u8×8 | 配置摘要（参数+宏+编译选项） |
| 56 | `index_offset` | u64 | 区块表起始偏移，≥ 72 |
| 64 | `block_count` | u32 | 1..9 |
| 68 | `reserved` | u32 | 0 |

## 2. 区块表项（48 B）

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | u32 | 见 §3 |
| `flags` | u32 | HOT / COMPRESSED / ZERO_COPY |
| `offset` | u64 | 文件绝对偏移 |
| `comp_size` | u64 | 磁盘字节数 |
| `raw_size` | u64 | 解压后字节数 |
| `count` | u64 | 元素数（不透明块为 0） |
| `elem_size` | u32 | 单元素字节（不透明块为 0） |
| `crc32` | u32 | 压缩后字节的 CRC32 |

## 3. 区块类型

| 值 | 类型 | 冷热 | 内容 |
|---|---|---|---|
| 1 | `string_pool` | 冷 | ID 字符串、`display_name` |
| 2 | `metadata` | 冷 | 能力向量、统计摘要、版本 |
| 3 | `weight` | 热 | float32 权重数组 |
| 4 | `eligibility_trace` | 热 | float32 ×3/突触 |
| 5 | `metaplasticity` | 热 | float16/突触，与迹连续 |
| 6 | `memory_slots` | 冷 | 痕迹槽签名 |
| 7 | `decoder_state` | 冷 | PDc 权重/后验 |
| 8 | `snc_records` | 冷 | 分化/竞争/修剪记录 |
| 9 | `primitive_library` | 冷 | PPm 基元与链权重 |

## 4. 校验顺序（强制）

```
1. 读前 10 字节 → neuro_magic_probe()      # 只比较 magic/bom/float
2. 读完整 72 字节 → neuro_header_validate() # header_size/block_count/index_offset
3. neuro_header_check_runner(h, runner)     # 版本门控，双向拒绝
4. 之后才允许 mmap 并强转热数据指针
```

- 版本规则：`runner < min_runner_version` → `E_RUNNER_TOO_OLD`；`format_version > 支持版本` → `E_FORMAT_TOO_NEW`。**不降级读取、不尽力解析。**
- `neuro_magic_probe()` 可在只有 10 字节可用时调用（网络/管道头）。

## 5. 热数据布局

`SynapseHot`（32 B）：

| 偏移 | 字段 | 类型 |
|---|---|---|
| 0 | `pre` | u32 |
| 4 | `post` | u32 |
| 8 | `w` | f32 |
| 12 | `e[3]` | f32×3 |
| 24 | `p_half` | f16 |
| 26 | `flags` | u16 |
| 28 | `last_tick` | u32 |

- 600 万突触 ≈ 192 MB；5000 万 ≈ 1.6 GB。
- `p_half` 在更新时提升为 float32，落盘保持 f16。
- `last_tick` 用于惰性衰减：结算时才按 `Δt` 批量衰减 `w/e`，不做全局扫描。

### 5.1 `flags` 位定义（M0 定稿）

| 位 | 名称 | 含义 |
|---|---|---|
| 0 | `NEURO_SYN_ER_ELIGIBLE` | 允许接收 `m_Er`（误差/攀爬纤维）更新；非动作簇默认为 0 |
| 1 | `NEURO_SYN_INHIBITORY` | 抑制性突触（Dale 约束），不参与兴奋性读出 |
| 2 | `NEURO_SYN_FROZEN` | 冻结：任何可塑性通道都不写 |
| 3 | `NEURO_SYN_PLASTIC_LOCK` | 运行期临时锁定，检查点不持久化其语义 |
| 4–15 | 保留 | 必须写 0，读取时忽略 |

隔离规则（`core/neuro_types.h`）：`neuro_er_allowed = (flags & ER_ELIGIBLE) && !(flags & FROZEN)`；
`neuro_apply_er(w, dw, flags)` 只对允许的突触返回 `w+dw`，其余原样返回。
`core/test_m0.c::test_er_isolation` 覆盖：无标志、仅 eligible、eligible+frozen、仅 inhibitory 四种情形权重不变/变化。
注意：位含义是**语义定义**，`SynapseHot` 布局未变，无需升 `format_version`。

### 5.2 PDc 解码器（`decoder_state`）

实现：`core/decode_pdc.h`（header-only，M0 接口冻结）。

- 神经元表 `PdcNeuron { neuron, class_id, weight, baseline }`：`neuron` 为全局神经元索引，`weight` 有符号，
  `baseline` 为该神经元静息发放率（spikes/tick）。
- 解码器 `PdcDecoder { class_count, table_count, T_dec, temperature, table }`；
  `class_count ≤ 64`，`T_dec` 为决策窗口（tick）。
- 类得分：`score_c = Σ_r weight_r · max(0, count[neuron_r] − baseline_r · T_dec)`，
  后验为 `softmax(score / temperature)`（`temperature ≤ 0` 视为 1）。
- **基线扣除 + 整流**：防止群规模或静息活动形成类别先验；`neuro_pdc_decode_spikes` 要求
  `ticks == T_dec`，保证统计窗口与扣除窗口一致。
- `decoder_state` 区块（类型 7，冷）存放上述标量与表；不参与热数据惰性衰减。

## 6. 检查点、增量与回滚

- 检查点：临时文件 → `fsync` → `rename` 原子替换。
- `.delta` 记录 `{tick, block_type, offset, old_value, new_value}`；回滚 = 最近检查点 + 反向应用增量。
- **资格迹不回滚。** 回滚后必须对迹做时间轴结算，否则旧信用会与新权重错配（幽灵更新）。v1 规则：
  - 已知回滚间隔 `Δticks` 且单 tick 衰减系数 `λ`：`e *= λ^Δticks`；
  - 间隔未知或 `Δticks > 5τe`：直接清零。
  - 实现：`neuro_trace_after_rollback(e, decay_per_tick, delta_ticks)`。
- 回滚事件写 `health.jsonl`，字段含 `checkpoint_id`、`delta_count`、`trace_action`（decayed/cleared）。
- 全状态检查点：容器 metadata 冷块前 48 B 写 `"NDMETA01"` 摘要（tick/侧车 CRC/长度/突触数/神经元数），
  保存前刷新所有未压缩块 CRC；恢复时先比对摘要再替换容器（见 §10.1）。

## 7. 遗留

- ~~CRC32 校验~~（M5a 已实现：`core/neuro_io.c`，加载时可选；验收见 `audit/m5_io_2026-11-29.md`）；
- ~~只读 mmap 加载~~（M5a 已实现：`neuro_io_open()` 零拷贝、只读映射；容器级裁剪已验证）；
- ~~`config_digest` 计算范围~~（M5b 定稿，见 §9；实现 `core/config_digest.c`）；
- ~~`forge/play` 三层拆分~~（M5b 已落地：`runtime/neuro_core.*` / `runtime/neuro_forge.*` /
  `runtime/play_main.c` / `runtime/forge_main.c`；`play.exe` 中 `forge_*` 符号 0，见
  `audit/m5b_layers_2026-11-29.md`）；
- ~~`migrate` 工具~~（M5b 已落地：`tools/neuro_migrate.c`；v1 无历史版本，语义为版本门控 + CRC 校验）；
- ~~完整运行时接入~~（M5c 已落地：`runtime/neuro_dyn.*` 的 LIF + K=3 迹 + R-STDP，
  `play --ticks` 只读推理、`forge --train/--rollback`；T10 确定性重放 0 漂移，见
  `audit/runtime_2026-11-29.md`）；
- ~~神经元状态落盘~~（M6 前置件已落地：`runtime/neuro_dyn.*` 的 `ndyn_save_state/load_state`
  侧车 + `forge_checkpoint_state/forge_restore_state`；全状态回滚 0 漂移，见
  `audit/m6_prep_2026-11-29.md`）；
- **侧车与容器成对且可检测错配**（M6 事务化已落地：metadata 冷块前 48 B 写 `"NDMETA01"` 摘要，
  检查点前 `neuro_io_refresh_crc` 刷新未压缩块 CRC，恢复先比对摘要再替换容器；边界仍是
  **检测并拒绝**而非跨文件原子提交，见 §10.1 与 `audit/checkpoint_txn_2026-11-29.md`）；
- **delta 模式不回放神经元状态**：`neuro_io_rollback` 仍只回放 weight + 结算迹；
  全状态一致必须用 `forge_restore_state`；
- ~~选择性信用~~（M6 前置件已落地：`ndyn_set_credit_scope(lo,hi)` 过滤 `post ∈ [lo,hi)`；
  仍是区间过滤，不是 B1 的完整动作/赢家信用）；
- **侧车为同构建/同架构原生字节**：跨编译器/大小端不可移植；约 21 B/神经元，无压缩、无认证；
- **B3 Python 栈未移植**：`ref/b3/*.py` 的对话/SNC/记忆/基元链与 C 运行时不同层；
  B3 判据仍以原实现为准（§6.122 不变）；
- **Zstd 冷数据分块仍未实现**；遇到 `COMPRESSED` 块明确返回 `NEURO_E_UNSUPPORTED`，不做尽力解析；
- **跨进程只读共享**：已验证两个 `play` 进程并发只读映射同一文件；未实现单份共享内存计数；
- **多后端未实现**：当前只有 C11 单线程 CPU；GPU / SNN 专用芯片需移植层与等价性验收，
  格式中立不等于「已验证可跑」（口径见 §11）；
- **T10 口径**：0 漂移为确定性重放（同检查点/同输入/同奖励），不是统计漂移；
- **delta 日志无压缩/合并**：长训练需分段检查点与日志轮转。

## 8. 变更规则

改字段/枚举/热布局必须：升 `format_version` + 更新 `min_runner_version` + 提供迁移工具 + 在 `build_info.json` 记录新哈希。禁止静默修改。

## 9. `config_digest` 定稿（M5b）

实现：`core/config_digest.c` / `core/config_digest.h`；写入与读回：`neuro_io_set_config_digest()` /
`neuro_io_get_config_digest()`（头部 offset 48，写入需 `NEURO_IO_WRITABLE`）。

**输入**：键值项，最多 64 项；键限 `a–z0–9_.`、长度 1–31、重复键拒绝；字符串仅可打印 ASCII。

**规范化**（每项一行，LF）：

```
<key>=<kind>:<value>\n          kind ∈ {i, u, r, s}
```

整数十进制、实数 `%.17g`（小数点强制 `.`）、字符串原样；序列化前按 key 字节序升序 ⇒ 加入顺序无关。

**摘要**：FNV-1a 64（basis `0xcbf29ce484222325`，prime `0x100000001b3`），8 字节小端。

**必须入项**（调用方负责，测试覆盖三类）：格式/布局（`fmt.version`、`layout.*`）、
数值参数（`lr`、`tau_e` 等）、编译宏（`build.*`）、编译器与选项（`cc.name`、`cc.opt`、`cc.fp`）。
未入项的宏/参数视为不参与 digest —— 新增影响数值的开关时必须同步加项，否则属静默漏项。

## 10. 运行时状态侧车（M6 前置件）

实现：`runtime/neuro_dyn.c` 的 `ndyn_save_state/load_state`；容器侧配合
`forge_checkpoint_state/forge_restore_state`（先 `FlushViewOfFile`，再原子复制容器，最后写侧车）。

**布局**：

```
"NDYNST01" | version=1 | header_size | neuron_count | tick | baseline_window
hist_head | hist_count | reserved | syn_count | total_spikes | reward_baseline
NeuroDynParams (原始结构)
v[double n] | last_spike[int32 n] | refractory[int32 n] | fired[u8 n]
reward_hist[double window] | crc32
```

**规则**：

- 侧车与容器检查点**必须成对**使用；单独恢复任一侧视为不完整回滚。
- 加载校验：magic/version/header_size/neuron_count/syn_count/baseline_window/参数逐字节一致，
  文件长度精确匹配，CRC32 通过；否则返回 `NEURO_E_STATE_MISMATCH` / `NEURO_E_STATE_CORRUPT`。
- 侧车为同构建/同架构原生字节，不做跨平台承诺；`NeuroDynParams` 布局变更必须升侧车版本。
- 全状态回滚路径：恢复容器（含迹）→ 重新映射 → 重绑定 `dyn.syn` → 加载侧车。
  `neuro_io_rollback`（delta 模式）不恢复神经元状态。

### 10.1 检查点事务化（M6，v1.132）

metadata 冷块（类型 2）前 48 B 存放摘要：

```
"NDMETA01" | meta_version=1 | state_version | state_crc32 | state_bytes
tick | reserved0 | syn_count(u64) | neuron_count | reserved1
```

共 48 B；要求 metadata `raw_size ≥ 48` 且未压缩，否则返回 `NEURO_E_UNSUPPORTED`（不静默降级）。

- **保存顺序**：编码侧车到内存 → 写摘要 → `neuro_io_refresh_crc`（重算所有未压缩块 CRC 并回写
  区块表项）→ `neuro_io_flush`（FlushViewOfFile + FlushFileBuffers）→ 容器原子复制 → 侧车原子写入。
- **恢复顺序**：只读 + `NEURO_IO_VERIFY_CRC` 打开检查点 → 读摘要 → `ndyn_state_info` 读侧车头 →
  逐字段比对 → 替换容器 → 重新映射（`WRITABLE|VERIFY_CRC`）→ 重绑 `dyn.syn` → `ndyn_load_state`。
- **错配**：`tick / state_crc32 / state_bytes / syn_count / neuron_count / version` 任一不符返回
  `NEURO_E_STATE_MISMATCH`，且不修改当前映射与运行体；侧车损坏或长度不符返回 `NEURO_E_STATE_CORRUPT`。
- **边界**：仅检测并拒绝错配，不提供跨文件原子提交；metadata 前 48 B 被摘要占用，调用方自定义
  metadata 必须保留该前缀；CRC 刷新会改变检查点与工作容器的区块表 `crc32`，属检查点语义的一部分。

## 11. 执行后端与可移植性边界（2026-11-29）

> 本条是口径澄清，不是新的验收结论。目的：避免把「格式后端中立」误读为「多后端已验证」。

### 11.1 格式层（后端中立，已成立）

- 容器不含指针/宿主地址；头部、区块表项、热块均为固定字节布局（72 / 48 / 32 B）。
- `bom`、`float_format`、`format_version`、`min_runner_version` 显式门控，加载时先校验再转指针（§4）。
- 热块未压缩且连续存放，可 mmap 零拷贝，也可整体复制到设备内存；冷块允许压缩（当前未实现）。
- 因此格式本身不绑定 CPU 指令集、操作系统或线程模型。

### 11.2 当前实现（仅 CPU）

- `runtime/neuro_dyn.c`：C11、单线程、主机小端 + IEEE754，无 SIMD、无 GPU/加速器后端。
- `core/neuro_io.c` 只接受小端与 IEEE754；大端容器在 `neuro_magic_probe` / `neuro_header_validate` 即拒绝。
- `format_version = 1` 的冻结哈希与 B1/B2/B3 判据绑定当前 C 构建。

### 11.3 GPU / SNN 专用运算器（需移植层，未验收）

- 「CPU / GPU / SNN 芯片均可运行」指同一格式与语义可被不同执行器实现，**不是同一二进制直接运行**。
- GPU：需把热块复制到设备、按 SoA/分块布局重排，并自行保证浮点归约顺序；不承诺与 CPU 逐位一致。
- SNN 专用芯片（Loihi / SpiNNaker / TrueNorth 等）：通常要求事件驱动 CSR、定点/量化权重、片上学习
  规则与固定时间步语义；`SynapseHot` 的 32 B AoS 布局不能直接映射，必须有编译/映射层与等价性验收。
- 现有证据仅限早期可视化栈：CPU/CUDA/numpy 三后端轨迹差约 1e-8（非逐位），不属于 `.neuro` 运行时验收。
- `spec/judgments.md` 已记录「线程数不同 → 浮点归约顺序不同 → 轨迹分岔」，故跨后端默认不承诺逐位复现。

### 11.4 扩展新后端的最低要求

1. 以 `.neuro` 格式为唯一接口，不依赖侧车以外的宿主私有状态。
2. 提供与 CPU 参考实现的等价性测试（同输入下的脉冲数、权重 CRC、T10 重放）。
3. 若改变浮点求值顺序，必须新预注册并按「非逐位等价」口径重判，不得沿用现有 B1/B2/B3 哈希。
4. 侧车（§10）为同构建原生字节，跨后端须重新编码或定义规范化格式。
