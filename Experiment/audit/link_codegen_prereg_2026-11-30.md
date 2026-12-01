# Link codegen + 校验预注册（2026-11-30）

> 承接 `spec/link_contract_v1.md`（schema 未编译、未 codegen、无校验）。
> 基线 `main@9db7515`（v1.161）。**判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；
> 不新增块类型、不改头部、不动 `core/`（core 保持纯 C）、不实现 Body、不改运行时。

## 1. 目标

1. 用固定版本 `flatc` 原样编译 `spec/link.fbs`，记录版本号；
2. 生成 **host 侧 Python 绑定**，写契约校验测试；
3. 校验项：`schema_version` 不匹配即拒绝、权限位、`E_SLEEPING`、`caps/quota`、
   未知追加字段可忽略、未知 `msg_type` 不兜底；
4. `core/` 保持纯 C（不引入 C++、不链接 FlatBuffers C++ 运行时），不接生产路径。

## 2. 工具与产物

| 项 | 值 |
|---|---|
| `flatc` | winget `Google.flatbuffers` 25.12.19（构建时记录 `flatc --version`） |
| Python | 3.13.14 + `flatbuffers` 25.12.19（仅测试侧运行时） |
| 生成目录 | `tools/link_runtime/gen/`（**生成物入库**，见补充 1；原 `tests/link/gen` 已迁移） |
| 入库产物 | `tools/link_runtime/gen/**`、`tests/link/link_check.py`（参考校验器）、`tests/link/test_link_contract.py`、`build_link.ps1` |
| 报告 | `audit/link_codegen_report_2026-11-30.md` |

`tests/link/link_check.py` 是**测试侧参考实现**，只用于证明契约可校验，不是生产运行时；
报告中必须如实登记「尚未接入生产路径」。

## 3. 校验口径（L1–L8）

| 编号 | 项 | 通过口径 |
|---|---|---|
| L1 | schema 编译 | `flatc --python spec/link.fbs` 退出码 0；根类型 `Envelope`、`file_identifier "NRLK"` 生成成功 |
| L2 | 8 端口往返 | 8 个消息体各构造一次，序列化→反序列化后字段逐一相等 |
| L3 | 版本门控 | `schema_version=1` 接受；`>1` → `E_FORMAT_TOO_NEW(5)`；`0` → `E_BAD_ARG(7)`；不做降级解析 |
| L4 | 权限位 | `PortCatalog` 8 条：`can_read_weights/can_write_weights/can_decide_structure` 全 false；`can_write_modulation` 仅端口 2；`can_trigger_sleep` 仅端口 7；`max_payload` 与契约表一致 |
| L5 | `E_SLEEPING` | 睡眠态收到 EXECUTE → `E_SLEEPING(1)`，不执行、不排队；醒来后同一请求可执行 |
| L6 | `caps/quota` | 未定义 caps 位读时忽略；`max_neurons`/`caps` 超 2³²−1、`max_links_per_n`/`*_tick_hz` 超 65535 → `E_BAD_ARG`；超配额 → `E_QUOTA(3)`，不产生部分写入 |
| L7 | 未知追加字段 | 用低层 Builder 在 `Envelope` 尾部追加一个 vtable 槽位，v1 绑定仍能读出全部已知字段（不报错、不串位） |
| L8 | 未知 msg_type | `msg_type=9` → `E_BAD_ARG(7)`，不得按端口 1 兜底解析 |

**失败动作**：任一 L 项失败 → 只保留 schema 与测试，不接生产路径；在报告「未覆盖项」登记，
不改 schema、不改契约文本、不新增字段。

## 4. 边界（不做）

- 不实现 Body、不改 `runtime/*`、不新增容器块、不改 `spec/link_schema.md` 与 `link_contract_v1.md`；
- 不引入 C++ 到 `core/`，不把 FlatBuffers 编译进任何生产二进制；
- 不改 `tool`/`build_*.ps1` 既有验收项；只新增 `build_link.ps1`；
- `soak/` 不触碰。

## 5. 复现

```
powershell -ExecutionPolicy Bypass -File build_link.ps1
```

## 补充 1（生成物入库，2026-11-30）

`audit/collab_plan_2026-11-30.md` §3 对 `feat/link-codegen` 的合并闸门要求「生成物入库」。
据此调整：`flatc --python -o tools/link_runtime/gen spec/link.fbs` 的 21 个文件入库
（Link 运行时任务中从 `tests/link/gen` 迁移）；
`build_link.ps1` 每次先在临时目录重新生成，再与入库文件逐文件 SHA-256 比对（L0），
不一致即失败。测试仍从临时目录导入，避免运行期污染入库生成物。

*本文件只定义 codegen 与校验口径，不改任何既有判据、阈值与容器格式。*
