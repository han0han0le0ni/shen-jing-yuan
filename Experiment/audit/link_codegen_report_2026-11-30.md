# Link codegen + 校验报告（2026-11-30）

> 预注册/验收项：`audit/link_codegen_prereg_2026-11-30.md`（L1–L8）。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；`core/`/`runtime/`/`ref/b3/` 零改动；
> 不实现 Body、不接生产路径、不新增容器块。

## 1. 结论

**L1–L8 全部通过（`CHECKS 99 FAIL 0`）。** `spec/link.fbs` 已由 `flatc 25.12.19` 原样编译为
Python 绑定；8 个端口消息体往返、版本门控、权限矩阵、`E_SLEEPING`、`caps/quota`、
未知追加字段、未知 `msg_type` 均按契约文本验证通过。

本文只证明 schema 与契约文本可被机器校验；**尚未生成 C 绑定、未接生产路径、无 Body 实现**。

## 2. 验收实测

| 编号 | 项 | 实测 |
|---|---|---|
| L0 | 生成物入库 | `tools/link_runtime/gen/` 共 21 个文件；构建时临时重新生成并逐文件 SHA-256 比对，`missing=0 extra=0 diff=0` |
| L1 | schema 编译 | `flatc --python spec/link.fbs` 退出码 0；生成 `neuro/link/{Envelope,PortPayload,PortCatalog,...}.py`；`NRLK` 标识可识别 |
| L2 | 8 端口往返 | BrainIn / BrainInModulation / BrainOutPropose / BrainInExecute / BrainHealth / BrainRepair / BrainSleep / CapsQuota 字段逐一相等（含 `m_er` 向量） |
| L3 | 版本门控 | `1` → `E_OK`；`>1` → `E_FORMAT_TOO_NEW`；`0` → `E_BAD_ARG`；缓冲区内的 `schema_version=2` 同样被拒绝，无降级解析 |
| L4 | 权限矩阵 | 8 条 `PortMeta` 全部核对：权重位/结构位全 false；`can_write_modulation` 仅端口 2、`can_trigger_sleep` 仅端口 7；`direction`/`principal`/`max_payload` 与契约表一致 |
| L5 | `E_SLEEPING` | 睡眠态 EXECUTE 返回 `E_SLEEPING`，未执行、未排队；`wake()` 后同一请求执行且只执行一次 |
| L6 | caps/quota | 未定义 caps 位被掩掉；`max_neurons>2³²−1`、`max_links_per_n>65535` → `E_BAD_ARG`；神经元/连接超配额 → `E_QUOTA`，拒绝时无部分写入 |
| L7 | 未知追加字段 | 低层 Builder 在 `Envelope` 追加第 6 槽（模拟 v2 字段），v1 绑定读出已知字段无串位、无报错 |
| L8 | 未知 msg_type | `0`/`9` → `E_BAD_ARG`；`payload_type` 与 `msg_type` 不一致 → `E_BAD_ARG`，不按端口 1 兜底 |

## 3. 产物

| 文件 | 大小 | SHA-256（前 16） |
|---|---|---|
| `tests/link/link_check.py` | 5,108 | `E21BCF2EB2196CCC` |
| `tests/link/test_link_contract.py` | 13,449 | `7A7A9B4C4257592B` |
| `build_link.ps1` | 4,220 | `29A12023FE929688` |
| `tools/link_runtime/gen/**` | 21 个文件 | 逐文件比对由 L0 负责 |

生成物已按 `collab_plan_2026-11-30.md` §3 入库；L0 保证入库文件与 `flatc 25.12.19` 输出一致。
生成目录在 Link 运行时任务中从 `tests/link/gen` 迁移到 `tools/link_runtime/gen`，见
`audit/link_runtime_report_2026-12-01.md`。测试仍从临时目录导入，运行期不修改入库生成物。

## 4. 复现

```
powershell -ExecutionPolicy Bypass -File build_link.ps1
```

期望末段：

```
CHECKS 99 FAIL 0
==> Link PASS
```

## 5. 环境

| 项 | 值 |
|---|---|
| 主机名 | DESKTOP-CJ5IBP9 |
| CPU | AMD Ryzen 9 8945HX with Radeon Graphics |
| flatc | 25.12.19（winget `Google.flatbuffers`） |
| Python | 3.13.14；`flatbuffers` 25.12.19（仅测试侧） |
| gcc | 未参与本任务 |

## 6. 边界与未决

1. **未接生产路径**：`tests/link/link_check.py` 是测试侧参考实现，不是运行时校验器；
   `runtime/*` 无 Link 代码，`core/` 保持纯 C。
2. 未生成 C/C++ 绑定：契约 §8 的「C 头 + 兼容性回归」仍待后续；如做 C++，也不得进入 `core/`。
3. 未实现 Body，未跑 PROPOSE→EXECUTE 往返（无宿主）。
4. `spec/link_schema.md` 与 `link_contract_v1.md` 未改；schema 未加字段。
5. 生成代码依赖 `flatbuffers` Python 运行时；换 flatc 版本需重跑 `build_link.ps1` 并重记版本。

*本报告只新增 Link codegen 与校验结论，不改任何既有判据与阈值。*
