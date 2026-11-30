# PPm / 工作记忆运行时化报告（2026-11-30）

> 预注册/验收项：`audit/ppm_runtime_prereg_2026-11-30.md`（R1–R8）。
> 机制来源：`audit/b3_chain_prereg_2026-11-28.md`（R2.3 / 大纲 T7）。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；未接任何默认路径、未改 `neuro_b3.*`。

## 1. 结论

R2.3 的「基元链 + 异联想生成」已落成独立 C 运行时模块 `runtime/neuro_ppm.{h,c}`，
按 ABI v1 风格（版本函数、纯函数、调用方提供缓冲、无全局状态、无 malloc、无 IO）：

- 图合法性、后继集、链校验、签名校验、W 构建、单步与整链生成全部可独立调用；
- 单测 5 seed × 200 链：转移合法率 / 链合法率 / 终止率 = **1.000**，循环率 = **0.000**，
  与 R2.3 修正后的参考结果一致；
- 默认路径零引用（`neuro_b3.*` 无 `neuro_ppm` 符号），不参与任何生产流程。

**R8 已补做**：意图缓冲按 `spec/link_contract_v1.md` 的 PROPOSE/EXECUTE、`E_NO_INTENT` 与
`E_SLEEPING` 边界落成 `neuro_ppm_intent_put/get/consume`（见预注册补充 1），
窗口与容量由调用方给出，模块不设默认值、不驱逐、不处理睡眠态。

## 2. 验收实测

| 编号 | 项 | 实测 |
|---|---|---|
| R1 | ABI 与独立链接 | `abi_version()==1`、`sizeof(NeuroPpmEdge)==8`；只链接 `neuro_ppm.c` + `-lm` |
| R2 | 图合法性 | 10 边表通过；`S(e0)={e1,e6,e9}`、`S(e6)={e3}`、`S(e2)={e3}`；终止 `{e4,e8,e9}`；越界/非法边被拒 |
| R3 | 链校验 | `[e0,e1,e2,e3,e4]` 合法；邻接错、END 后续、超视界、空链、越界下标均拒绝 |
| R4 | 签名校验 | 1024/64 的 10 条 k-hot 通过；非 0/1、k 不符、重复、维度非法被拒 |
| R5 | W 构建 | D=8/k=2/3 基元手算逐元素一致（8×8 全表）；S 为空贡献 0；`m_scratch=NULL`、计数不符被拒 |
| R6 | 生成复现 | 501–505 五个 seed 各 200 链：trans 306/306、242/242、241/241、236/236、276/276；chain 200/200；term 200/200；loop 0 |
| R7 | 默认路径零影响 | `build_ppm.ps1` 内静态检查 `neuro_b3.*` 无 `neuro_ppm` 引用；`build_pdc.ps1` 全过（见 §3） |
| R8 | 意图缓冲 | 已实现（预注册补充 1）：`put/get/consume`；右开窗口、同 id 刷新、满时不写不驱逐、消费一次性；未命中返回 `NEURO_E_BAD_ARG`（端口映射 `E_NO_INTENT`） |

意图缓冲专项（I1–I5）：

| 编号 | 实测 |
|---|---|
| I1 | 字段往返一致；`now=created+ttl-1` 命中，`+ttl` 未命中 |
| I2 | 同 id 覆盖；过期槽复用；时间回退按未命中 |
| I3 | 容量 2 满时第三次写入失败，前两条 id 保持 1/2 |
| I4 | `consume` 后 `get` 未命中；重复 `consume` 失败 |
| I5 | NULL、容量 0、超上限均 `NEURO_E_BAD_ARG` |

单测汇总：`CHECKS 3109 FAIL 0`。

## 3. 产物

| 文件 | 大小 | SHA-256（前 16） |
|---|---|---|
| `runtime/neuro_ppm.h` | 5,642 | `872EE93664579A81` |
| `runtime/neuro_ppm.c` | 9,731 | `6910C6CEDAB368C8` |
| `tests/ppm.c` | 13,706 | `113A16CA8FFB6024` |
| `build_ppm.ps1` | 1,789 | `0290B47FB25C7FA6` |

以上为 Windows 工作区（CRLF）实测；Git 存储为 LF，`autocrlf=true` 下重新检出会得到相同字节。

## 4. 复现

```
powershell -ExecutionPolicy Bypass -File build_ppm.ps1
powershell -ExecutionPolicy Bypass -File build_pdc.ps1
```

## 5. 环境

| 项 | 值 |
|---|---|
| 主机名 | DESKTOP-CJ5IBP9 |
| CPU | AMD Ryzen 9 8945HX with Radeon Graphics |
| gcc | `16.2.0`（MinGW-W64 x86_64-ucrt-posix-seh, Brecht Sanders r3） |
| Python | 3.13.14（本任务未用） |

## 6. 边界与未决

1. 签名与 W 由调用方提供；模块不生成随机数、不读写容器、不持久化（对齐「接口先于实现」）。
2. W 为 `dim×dim` 稠密矩阵：D=1024 时约 4 MB；大 D 需由调用方评估内存，不改本模块 ABI。
3. `neuro_ppm_step` 在终止基元上返回 `NEURO_E_BAD_ARG`，显式防止「END 后多走一步」。
4. 生成不主动抑制循环；P=10 的边表天然严格递增故循环率为 0。更大图需新预注册再评估循环预算。
5. 意图缓冲已实现，但未接 Link 端口层：`E_NO_INTENT` 映射、`E_SLEEPING` 拒绝与
   top_k/posterior 句柄仍属端口/Body 职责，尚无运行时代码。
6. 未接 B3、未新增容器块、未改 `b3_cfg_digest`。

*本报告只新增 PPm 运行时化结论，不改任何既有判据与阈值。*
