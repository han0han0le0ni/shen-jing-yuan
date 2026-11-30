# PPm / 工作记忆运行时化预注册（2026-11-30）

> 交接依据：`audit/handover_b_2026-11-30.md` §7.5（P2）、`audit/collab_plan_2026-11-30.md` §7。
> 机制依据：`audit/b3_chain_prereg_2026-11-28.md`（R2.3 / 大纲 T7），**不新增机制、不改阈值**。
> 基线：本地 `main`（含 `d369e7e`）。`format_version=1`；6 个冻结哈希零改动；
> 不接入任何默认路径、不改 `neuro_b3.c`、不新增容器块。

## 1. 目标

把 R2.3 已预注册的「基元链 + 异联想生成」落成独立 C 运行时模块：

- 新文件 `runtime/neuro_ppm.{h,c}`，ABI v1 风格：版本函数、纯函数、无全局状态、只依赖 libm；
- 图合法性（前驱/后继、终止基元、链校验）与生成（`h=Wξ`、argmax 解码）逐项对齐预注册；
- 独立单测 `tests/ppm.c` + `build_ppm.ps1`；默认路径不引用。

## 2. 机制（完全取自 b3_chain_prereg，不自由发明）

| 项 | 定义 |
|---|---|
| 状态 | 6 个：`1..5` + `END=6` |
| 基元 | 10 条有向边（e0–e9），见预注册表 |
| 合法链 | `post(e_i)==pre(e_{i+1})`；出现 `post==END` 必须停止；长度 ≤ 视界 |
| 后继集 | `S(p)={q: pre(q)==post(p)}`，由边表自动导出 |
| 签名 | `D=1024, k=64` 随机 k-hot；10 条互不重复（由调用方给出） |
| 存储 | `W=(1/k)·Σ_p m_p ξ_pᵀ`，`m_p=mean_{q∈S(p)} ξ_q`（S 为空则 `m_p=0`） |
| 生成 | 起点随机；`h=Wξ_cur`；`next=argmax_q ξ_q·h`（并列取小下标）；遇 END 停止 |

## 3. 接口与 ABI

```c
#define NEURO_PPM_ABI_VERSION 1u
#define NEURO_PPM_MAX_PRIMITIVES 64u
#define NEURO_PPM_MAX_STATES 32u
#define NEURO_PPM_MAX_CHAIN 64u

typedef struct { uint32_t pre, post; } NeuroPpmEdge;          /* 8 B */
typedef struct { uint32_t primitive_count, state_count, end_state;
                 const NeuroPpmEdge *edges; } NeuroPpmGraph;
typedef struct { uint32_t dim, k, count; const uint8_t *sig; } NeuroPpmSignatures;

int neuro_ppm_graph_validate(const NeuroPpmGraph *g);
int neuro_ppm_is_terminal(const NeuroPpmGraph *g, uint32_t primitive);
int neuro_ppm_successors(const NeuroPpmGraph *g, uint32_t primitive,
                         uint32_t *out, uint32_t cap, uint32_t *count);
int neuro_ppm_chain_valid(const NeuroPpmGraph *g, const uint32_t *chain,
                          uint32_t len, uint32_t max_len);
int neuro_ppm_signatures_validate(const NeuroPpmSignatures *s);
int neuro_ppm_build_assoc(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                          float *w, float *m_scratch);
int neuro_ppm_step(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                   const float *w, uint32_t current, float *h_scratch,
                   uint32_t *next);
int neuro_ppm_generate(const NeuroPpmGraph *g, const NeuroPpmSignatures *s,
                       const float *w, uint32_t start, uint32_t max_len,
                       uint32_t *chain, uint32_t *chain_len, float *h_scratch);
uint32_t neuro_ppm_abi_version(void);
```

约定：

- 所有缓冲由调用方提供：`w` 长度 `dim*dim`（row-major），`m_scratch` 长度 `dim`，
  `h_scratch` 长度 `dim`，`chain` 长度 `max_len`；
- `neuro_ppm_step` 在 `current` 为终止基元时返回 `NEURO_E_BAD_ARG`（不隐式多走一步，
  对齐预注册补充 1.1 的修正）；
- 非法参数统一 `NEURO_E_BAD_ARG`；无新增错误码、无 malloc、无 IO。

## 4. 验收项（R1–R8）

| 编号 | 项 | 通过口径 |
|---|---|---|
| R1 | ABI 与独立链接 | `neuro_ppm_abi_version()==1`；`sizeof(NeuroPpmEdge)==8`；测试只链接 `runtime/neuro_ppm.c` + `-lm` |
| R2 | 图合法性 | 预注册 10 边表逐项校验；`S(e0)={e1,e6,e9}`、`S(e2)={e3}`、终止基元 `{e4,e8,e9}`；非法边/越界状态被拒 |
| R3 | 链校验 | 合法 `[e0,e1,e2,e3,e4]`；邻接错误、END 后继续、长度超视界、空链均拒绝 |
| R4 | 签名校验 | D=1024/k=64 的 10 条 k-hot 通过；非 0/1、k 不符、重复签名、维度不符被拒 |
| R5 | W 构建 | 小例子（D=8,k=2,3 基元）与手算逐元素一致（容差 1e-6）；S 为空的基元贡献 0 |
| R6 | 生成复现 | 5 seed（501–505）× 200 链：转移合法率、链合法率、终止率 = 1.000，循环率 = 0.000；链长 ≤5 |
| R7 | 默认路径零影响 | `build_pdc.ps1` 全过；6 冻结哈希不变；`runtime/neuro_b3.*`、`core/`、`ref/b3/` 零改动 |
| R8 | 意图缓冲 | **不实现**：大纲只命名「意图缓冲」与 PROPOSE/EXECUTE 消息形状，无冻结的槽位/过期/配额细则；按「不自由发明」登记未覆盖，待新预注册 |

## 5. 失败动作

| 情形 | 动作 |
|---|---|
| R6 任一比例 < 1.000 | 按预注册失败动作登记，不调视界/不换 seed 刷过；报告差异链样本 |
| 手算 W 不一致 | 判实现失败，只保留接口与测试，不接任何路径 |
| 默认路径回归失败 | 删除模块引用（本就不接），保留单测并登记 |
| 需要意图缓冲行为 | 停止，交负责人补预注册后再做 |

## 6. 复现

```
powershell -ExecutionPolicy Bypass -File build_ppm.ps1
powershell -ExecutionPolicy Bypass -File build_pdc.ps1
```

## 补充 1（意图缓冲实现，2026-11-30）

R8 原文按「无冻结细则」不实现；复核 `spec/link_contract_v1.md` 后确认存在足够依据，按原文补实现：

| 规则 | 依据 |
|---|---|
| PROPOSE 写意图、EXECUTE 按 `intent_id` 读 | 契约 §1 端口 3/4 与 `BrainOutPropose/BrainInExecute` 字段 |
| id 不存在或已超时 → `E_NO_INTENT` | 契约 §4 |
| 时间窗长度由调用方给 `ttl_ticks` | 契约未定具体数值，模块不设默认值 |
| 容量由调用方给；满时**不写入、不驱逐** | 契约未定驱逐策略，模块不发明 |
| 一次性消费 `consume` 与只读 `get` 并存 | 契约未规定 EXECUTE 是否可重读，调用方选择 |
| 睡眠态 `E_SLEEPING` 不进入模块 | 契约 §4 明确为端口层语义 |

新增接口：`neuro_ppm_intent_put/get/consume`；`NeuroPpmIntent` 40 B；
窗口 `[created, created+ttl)`；时间回退按未命中；模块层未命中返回 `NEURO_E_BAD_ARG`，
由端口层按契约映射为 `E_NO_INTENT`。

验收补充：

| 编号 | 项 | 通过口径 |
|---|---|---|
| I1 | 存取往返 | 字段逐项一致；右开窗口边界（`now=created+ttl-1` 命中、`+ttl` 未命中） |
| I2 | 刷新与过期 | 同 id 覆盖；过期槽可复用；时间回退未命中 |
| I3 | 容量 | 满时第三次写入失败，前两条不被修改；不驱逐 |
| I4 | 消费 | `consume` 后 `get` 未命中；重复 `consume` 失败 |
| I5 | 参数 | NULL/容量 0/超上限均 `NEURO_E_BAD_ARG` |

*本补充只新增意图缓冲实现与验收，不改任何既有判据、阈值与容器格式。*
