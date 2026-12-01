# M9.6 Linux L0 支持报告（2026-12-01）

> 预注册/验收项：`audit/m9_6_linux_prereg_2026-12-01.md`（X1–X6）。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；未改 `core/`/`runtime/`/`ref/b3/` 源码。

## 1. 结论

**Linux L0（逻辑/单元层）支持建立：11 个用例全部通过，计数与 Windows 完全一致。**

- 只新增 `build_linux.sh` 与两份 audit 文档；不改任何既有源码或构建脚本；
- 平台适配只在编译命令行：`-D_POSIX_C_SOURCE=200809L`（`pread/fileno/mmap`）与
  `-include time.h`（`test_runtime.c` 未显式包含 `<time.h>`，Windows 下由 `windows.h` 间接引入）；
- **不构成** L1（容器/B3 运行时）或 L2（判据级）支持；跨平台仍按 `neuro_header.md` §11.4 非逐位口径。

## 2. 实测（Ubuntu 26.04.1 LTS / WSL2）

```
==> environment
gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0
6.18.58.1-microsoft-standard-WSL2
==> run
PASS M0 / M5 / M5c / M6-prep / M6-txn / PDc / PPm / ABI-dec / ABI-sleep / ABI-prim / ABI-mem
L0 RESULT pass=11 fail=0
==> M9.6 L0 PASS
```

| 用例 | 期望计数 | 结果 |
|---|---|---|
| M0 | `checks=96 failed=0` | PASS |
| M5 | `checks=128 failed=0` | PASS |
| M5c | `checks=48 failed=0` | PASS |
| M6-prep | `checks=46 failed=0` | PASS |
| M6-txn | `checks=55 failed=0` | PASS |
| PDc | `CHECKS 42 FAIL 0` | PASS |
| PPm | `CHECKS 3109 FAIL 0` | PASS |
| ABI decode | `CHECKS 18 FAIL 0` | PASS |
| ABI sleep | `CHECKS 16 FAIL 0` | PASS |
| ABI prim | `CHECKS 8 FAIL 0` | PASS |
| ABI mem | `CHECKS 20 FAIL 0` | PASS |

## 3. 产物

| 文件 | 大小 | SHA-256（前 16） |
|---|---|---|
| `build_linux.sh` | 2,865 | `972044C5D9F9EEDC` |
| `audit/m9_6_linux_prereg_2026-12-01.md` | 3,833 | `17EACAF79621F4B5` |

## 4. 复现

```
wsl -d Ubuntu -e bash "/mnt/d/git项目/shen-jing-yuan/Experiment/build_linux.sh"
```

Windows 侧回归（X5）：

```
powershell -ExecutionPolicy Bypass -File build_pdc.ps1
powershell -ExecutionPolicy Bypass -File build_ppm.ps1
powershell -ExecutionPolicy Bypass -File build_link.ps1
```

## 5. 边界与未决

1. **L1 未做**：`neuro_io` 容器读写虽在 M5/M6 用例中通过，但 B3 编排、`b3_m71`（psapi）、
   soak 工具未做 Linux 构建；`neuro_b3_state` 仍有 Windows 分支。
2. **L2 永不做**：不得用 Linux 的计数/浮点结果替代 Windows 判据、哈希或吞吐。
3. `test_runtime.c` 缺 `<time.h>`、`neuro_io.c` 需 POSIX 特性宏，属于源码层面的可移植性小缺口；
   本轮用编译参数规避，未改源码。若后续要求「零特殊参数」，需新预注册再改源码。
4. M5b（含 `nm` 符号隔离）与 M7.2（objdump 审计）未纳入 L0；它们依赖 PE 符号工具链。
5. Link Python 运行时未在 Linux 重跑（需要 WSL 内 `flatbuffers` 包）；其依赖为纯 Python，
   不在 L0 C 用例范围。
6. 侧车只读、不重编码；跨平台检查点仍按 §11.4-4 处理。

*本报告只新增 Linux L0 支持结论，不改任何既有判据与阈值。*
