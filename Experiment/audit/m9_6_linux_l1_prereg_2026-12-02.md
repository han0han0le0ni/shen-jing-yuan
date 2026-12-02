# M9.6 Linux L1（容器/B3 运行时）预注册（2026-12-02）

> 承接 `audit/m9_6_linux_prereg_2026-12-01.md`（L0 已通过）与 `m9_6_linux_report_2026-12-01.md`。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；不改 `core/`/`runtime/`/`ref/b3/` 源码。
> 跨平台仍按 `spec/neuro_header.md` §11.4 **非逐位等价**；本层只验证「能构建、能运行、逻辑自洽」。

## 1. L1 范围

| 包含 | 不包含 |
|---|---|
| M5b 容器层：`test_m5b`、`play`、`forge_tool`、`neuro_migrate` | PE 符号隔离审计（`objdump` 节区，Windows 专用） |
| B3：`b3_m71` 的 build/inspect/train、`b3_play` 只读播放 | soak/M9 计时、GPU 后端、M7.3/M7.4 检查点全链路 |
| 容器 CRC/格式/ABI 行的逻辑检查 | 跨平台哈希/浮点逐位比较、吞吐比较 |
| `b3_m71` 的 POSIX 时钟与 RSS=0 回退 | 修改任何生产源码 |

## 2. 运行方式

新增 `build_linux_l1.sh`：bash + gcc（无 PowerShell），全部产物写 `mktemp -d`。
编译参数沿用 L0：`-D_POSIX_C_SOURCE=200809L`、`-include time.h`；B3 工具不链接 `-lpsapi`。

## 3. 验收项（Y1–Y7）

| 编号 | 项 | 通过口径 |
|---|---|---|
| Y1 | 构建 | `test_m5b`、`play`、`forge_tool`、`neuro_migrate`、`b3_m71`、`b3_play` 六个二进制在 Linux 编译成功 |
| Y2 | M5b 逻辑 | `test_m5b` 输出 `M5b checks=42 failed=0`；生成 `layers.neuro` |
| Y3 | 容器只读/回滚/迁移 | `play` 输出 `synapses=2048`、`digest_ok=1`、`readonly=1`；`forge_tool` 输出 `restored=1`；`neuro_migrate` 接受合法容器、拒绝篡改版本/CRC |
| Y4 | B3 构建/检查 | `b3_m71 build <path> 2001` 成功；`inspect` 输出 `format_version=1 block_count=5` 与 `INFO abi b3=1 mem=1 dec=1 sleep=1 prim=1` |
| Y5 | B3 训练 | `b3_m71 train --seed 2001` 输出 `METRIC`，`stage=3`，`n_pairs=1002`，`writes_total>0`，准确率/ECE 为有限值 |
| Y6 | B3 只读播放 | `b3_play` 输出 `PLAY`，`readonly=1`，`stage=1`、`decoder_stage=3`，`acc` 与同容器 `METRIC.clean_inter` 相差 <1e-9；播放前后容器 SHA-256 相同 |
| Y7 | 零源码改动/Windows 不受影响 | 只新增脚本与 audit 文档；6 冻结哈希不变；`build_pdc.ps1`/`build_ppm.ps1`/`build_link.ps1` 在 Windows 仍全过 |

**不做跨平台数值等价断言**：Y5/Y6 只记录 Linux 实测值；不与 Windows 哈希、CRC 或吞吐比较。
`crc_w/crc_dec` 只要求非零并记录，不作为通过条件（逐位口径不适用）。

## 4. 失败动作

| 情形 | 动作 |
|---|---|
| 某二进制编译失败 | 登记 FAIL 与缺失符号/头文件；不改生产源码，另立端口预注册 |
| M5b 计数不一致 | 判 Y2 失败，附输出；不调测试 |
| B3 train 无法到 stage=3 | 判 Y5 失败，保留日志；不改阈值/seed |
| `play` 修改容器 | 判 Y6 失败并停止，保留差异；不得继续 |
| 要求用 Linux 数值替代 Windows 判据 | 拒绝，引用 §11.4 与 L2 禁令 |

## 5. 复现

```
wsl -d Ubuntu -e bash "/mnt/d/git项目/shen-jing-yuan/Experiment/build_linux_l1.sh"
```

*本文件只定义 Linux L1 验收口径，不改任何既有判据、阈值与容器格式。*
