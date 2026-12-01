# Link 生产运行时预注册（2026-12-01）

> 承接 `audit/link_codegen_prereg_2026-11-30.md`（schema 已编译、仅测试侧校验）。
> 依据：`spec/link_contract_v1.md` §1–§8、`spec/link.fbs`。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；`core/` 保持纯 C、不链接 C++；
> 不实现 Body、不接 B3、不改任何容器块。

## 1. 目标

把 Link 契约从「声明 + 测试」推进到**可被宿主引用的 Python 端口运行时**：

- `tools/link_runtime/link_runtime.py`：信封解析、版本门控、`msg_type`/payload 对应、
  权限矩阵、睡眠态、caps/quota、意图缓冲（PROPOSE→EXECUTE 往返）；
- 生成绑定从 `tests/link/gen` 迁移到 `tools/link_runtime/gen`，避免生产代码依赖测试目录；
- 校验单测 `tests/link/test_link_runtime.py`，覆盖契约 §2–§5 的运行时行为。

**明确不做**：Brain 侧 C ABI、FlatBuffers C 绑定、Body UI、真实 B3 接入、跨进程共享内存。
这些仍属契约 §8 后续项；本轮只交付 host 侧参考运行时。

## 2. 运行时语义（逐条取自契约，不新增规则）

| 项 | 规则 |
|---|---|
| 版本 | `schema_version==1` 接受；`>1` → `E_FORMAT_TOO_NEW(5)`；`<1` → `E_BAD_ARG(7)`；不降级解析 |
| 信封 | `msg_type` 1..8；`payload_type` 必须等于 `msg_type`，否则 `E_BAD_ARG`；缺失 payload 同 |
| 权限 | 端口 1/2/4/6/7/8 仅 `PRINCIPAL_BODY`；3/5 为 `PRINCIPAL_BRAIN_CORE`；权重/结构位全 false |
| EXECUTE | 睡眠态 → `E_SLEEPING(1)`，不执行、不排队；`intent_id` 不存在或超窗 → `E_NO_INTENT(2)` |
| 意图窗口 | 由运行时构造参数 `intent_ttl_ticks` 给出；窗口 `[created_tick, created_tick+ttl)`；不设默认值 |
| MODULATION | `reward_valid=0` 丢弃整条奖励；`er_dim` 必须 1..4；`m_er` 长度必须 4 |
| CAPS/QUOTA | 数值域校验；`max_neurons/caps ≤ 2³²−1`，`max_links_per_n/*_tick_hz ≤ 65535`；越界 `E_BAD_ARG` |
| SLEEP | `mode` 1..3、`replay_budget>0`；设置睡眠态 |
| REPAIR/HEALTH | 只做字段校验与返回；无真实回滚/诊断 |
| 唤醒 | 契约无端口；运行时提供宿主 API `wake()`，仅供测试与宿主调度 |

未知追加字段按 FlatBuffers 前向兼容忽略；未知 `msg_type` 不兜底。

## 3. 接口

```python
class LinkRuntime:
    def __init__(self, intent_ttl_ticks: int): ...
    def dispatch(self, buf: bytes, principal: int = PRINCIPAL_BODY) -> int: ...
    def wake(self) -> None: ...
    def health(self) -> dict: ...
    def last_response(self) -> Optional[bytes]: ...
```

`dispatch` 返回 `ErrorCode`；对 PROPOSE 生成 `BrainOutPropose` 回执时写入 `last_response()`。
状态只存在内存，不落盘、不跨进程。

## 4. 验收项（R1–R8）

| 编号 | 项 | 通过口径 |
|---|---|---|
| R1 | 生成物迁移 | `flatc` 临时生成与 `tools/link_runtime/gen` 逐文件一致（L0）；旧 `tests/link/gen` 移除 |
| R2 | 版本/信封 | v1 接受；v2 `E_FORMAT_TOO_NEW`；v0 `E_BAD_ARG`；msg_type 0/9、payload 不匹配 `E_BAD_ARG` |
| R3 | 权限 | 8 端口 principal 逐项匹配；错误 principal `E_BAD_ARG`；权重/结构位全 false |
| R4 | PROPOSE→EXECUTE | 先 PROPOSE 再 EXECUTE 同 id → `E_OK`；未知 id → `E_NO_INTENT` |
| R5 | 睡眠态 | SLEEP 后 EXECUTE → `E_SLEEPING` 且不执行；`wake()` 后同请求可执行 |
| R6 | 过期 | `now=created+ttl-1` 可执行；`+ttl` → `E_NO_INTENT`；时间回退按未命中 |
| R7 | MODULATION / CAPS | `reward_valid=0` 丢弃；`er_dim∉[1,4]`、`m_er` 长度≠4、`uint16` 越界 → `E_BAD_ARG` |
| R8 | 兼容/边界 | 未知追加字段可忽略；`core/`、`runtime/`、`ref/b3/` 零改动；默认路径回归不变 |

## 5. 失败动作

| 情形 | 动作 |
|---|---|
| 契约未定义的策略（驱逐/默认 TTL/唤醒端口） | 不实现，登记未决 |
| FlatBuffers Python 行为与 v1 绑定冲突 | 停止，保留测试并报告 |
| 任何默认路径回归失败 | 回退运行时改动，只保留预注册与测试 |
| 需要真实 Brain/Body 对接 | 另立预注册，不在本轮扩展 |

## 6. 复现

```
powershell -ExecutionPolicy Bypass -File build_link.ps1
```

*本文件只定义 Link 生产运行时口径与验收项，不改任何既有判据、阈值与容器格式。*
