# Link 生产运行时报告（2026-12-01）

> 预注册/验收项：`audit/link_runtime_prereg_2026-12-01.md`（R1–R8）。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；
> `core/` 保持纯 C、不链接 C++；不实现 Body、不接 B3、不改容器块。

## 1. 结论

Link 契约已从「schema + 测试」推进到**可被宿主引用的 Python 端口运行时**：
`tools/link_runtime/link_runtime.py` 实现了版本门控、`msg_type`/payload 对应、权限矩阵、
睡眠态、意图窗、MODULATION/CAPS/SLEEP/REPAIR/HEALTH 字段校验与 PROPOSE→EXECUTE 往返。

- 契约测试 **99/99** 保持通过；
- 运行时测试 **42/42** 通过；
- 生成绑定迁移到 `tools/link_runtime/gen`（21 个文件），L0 逐文件一致；
- 默认路径与 `core/`、`runtime/`、`ref/b3/` 零改动。

**未实现（明确边界）**：Brain 侧 C ABI 与 FlatBuffers C 绑定、Body UI、真实 B3 接入、
跨进程共享内存、`E_QUOTA` 的实际分配路径（当前无分配端口，只有数值域校验）。

## 2. 验收实测

| 编号 | 项 | 实测 |
|---|---|---|
| R1 | 生成物迁移 | `flatc 25.12.19` 临时生成与 `tools/link_runtime/gen` 比对：`generated=21 committed=21 missing=0 extra=0 diff=0`；`tests/link/gen` 已移除 |
| R2 | 版本/信封 | v1 `E_OK`；v2 `E_FORMAT_TOO_NEW`；v0 `E_BAD_ARG`；msg_type 9、payload 不匹配、缺失 payload、非 FlatBuffer 均 `E_BAD_ARG` |
| R3 | 权限 | 端口 1 仅 BODY；端口 3 仅 BRAIN_CORE；`PORT_PRINCIPAL` 8 条与契约一致；`max_payload` 表一致；权重/结构位常量全 false |
| R4 | PROPOSE→EXECUTE | 同 id 执行 `E_OK`；`last_response` 记录回执；未知 id `E_NO_INTENT` |
| R5 | 睡眠态 | SLEEP 后 EXECUTE `E_SLEEPING`；`wake()` 后同请求 `E_OK` |
| R6 | 过期 | `+ttl−1` 可执行；`+ttl` `E_NO_INTENT`；时间回退 `E_NO_INTENT` |
| R7 | 字段校验 | `reward_valid=0` 丢弃；`er_dim=5`、`m_er` 长度 3、`source=4`、sleep mode 0、budget 0、trace_policy 0、struct_ok 2 均 `E_BAD_ARG`；caps 接受并更新 quota；uint16/uint32 越界 `E_BAD_ARG` |
| R8 | 兼容/边界 | 未知追加字段可忽略；health 快照正确；`build_link.ps1` 作用域检查 `core/runtime/ref` 0 行改动 |

## 3. 产物

| 文件 | 大小 | SHA-256（前 16） |
|---|---|---|
| `tools/link_runtime/link_runtime.py` | 8,721 | `956015D07B98E4DA` |
| `tools/link_runtime/gen/**` | 21 个文件 | L0 逐文件校验 |
| `tests/link/test_link_runtime.py` | 10,410 | `80C581953FF646B6` |
| `build_link.ps1` | 4,220 | `29A12023FE929688` |

以上为 Windows 工作区（CRLF）实测；Git 存储为 LF。

## 4. 复现

```
powershell -ExecutionPolicy Bypass -File build_link.ps1
```

期望：`CHECKS 99 FAIL 0`、`CHECKS 42 FAIL 0`、`==> Link PASS`。

## 5. 环境

| 项 | 值 |
|---|---|
| 主机名 | DESKTOP-CJ5IBP9 |
| CPU | AMD Ryzen 9 8945HX with Radeon Graphics |
| flatc | 25.12.19 |
| Python | 3.13.14；`flatbuffers` 25.12.19 |

## 6. 边界与未决

1. 运行时是 **host 侧 Python 参考实现**，不是 Brain 内 C 运行时；`core/` 未引入任何依赖。
2. 意图缓冲在本模块内用 Python 字典实现，与 C 的 `neuro_ppm_intent_*` 语义一致但**未互相调用**；
   后续接 Body 时需明确唯一权威实现。
3. `E_QUOTA` 目前不可达：契约没有「新增神经元/连接」端口，只有 CAPS/QUOTA 数值校验。
4. 契约没有唤醒端口，`wake()` 是宿主 API；睡眠中的输入/MODULATION 不拒绝（契约只对 EXECUTE 规定 `E_SLEEPING`）。
5. 未做 C 绑定：官方 `flatc` 的 C 输出依赖第三方 flatcc；本轮按「core 纯 C」边界不引入。
6. 未做真实 PROPOSE→EXECUTE 链路（无 Body、无 B3 接入），只验证端口状态机。

*本报告只新增 Link 运行时结论，不改任何既有判据与阈值。*
