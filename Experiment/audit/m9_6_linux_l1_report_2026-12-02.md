# M9.6 Linux L1（容器/B3 运行时）报告（2026-12-02）

> 预注册/验收项：`audit/m9_6_linux_l1_prereg_2026-12-02.md`（Y1–Y7）。
> **判据/阈值零变更**；`format_version=1`；6 个冻结哈希零改动；未改 `core/`/`runtime/`/`ref/b3/` 源码。
> 跨平台按 `spec/neuro_header.md` §11.4 非逐位口径；本报告不构成 L2 判据级结论。

## 1. 结论

**Linux L1（容器 + B3 运行时）可用：18 项检查全部通过。**

- M5b 容器层：`test_m5b` 42/0、`layers.neuro` 生成、只读 play（`readonly=1`、`synapses=2048`、`digest_ok=1`）、
  forge 回滚（`restored=1`）、migrate 接受合法容器并拒绝篡改版本/CRC；
- B3：`b3_m71` build/inspect/train 到 stage=3，`b3_play` 只读播放；播放前后容器 SHA-256 不变，
  `acc == clean_inter`（同一次运行内自洽）；
- 只新增 `build_linux_l1.sh` 与两份 audit 文档，未改任何生产源码。

## 2. 实测输出

```
PASS build 6 binaries
PASS M5b checks / layers.neuro / play read-only / play synapses/digest / forge rollback
PASS migrate valid / bad version / bad crc
PASS b3 build / inspect format / inspect ABI / train METRIC / train n_pairs
PASS b3 play / stage/readonly / acc == clean_inter / container unchanged by play
L1 RESULT pass=18 fail=0
```

B3 关键读数（Linux，仅作记录）：

| 项 | 值 |
|---|---|
| stage / n_pairs | 3 / 1002 |
| clean_before / clean_after | 0.571856 / 0.998004 |
| clean_inter / noisy_inter | 1.000000 / 0.965000 |
| temp_before → after | 32.0 → 256.0 |
| ece_before → after | 0.127955 → 0.022986 |
| writes（online/sleep/refresh） | 1374（734/611/29） |
| crc_w / crc_slots / crc_dec | `d59de2aa` / `a68fe8f3` / `165b259d` |
| wall_ms / rss_peak_mb | 3959 / 0.0（POSIX 未实现 RSS） |

这些值与 Windows 同 seed 的历史记录观察一致，但本报告**不据此主张逐位等价**；`crc_*` 不作为通过条件。

## 3. 产物

| 文件 | 大小 | SHA-256（前 16） |
|---|---|---|
| `build_linux_l1.sh` | 5,338 | `1BE0BAFD62414C62` |
| `audit/m9_6_linux_l1_prereg_2026-12-02.md` | 3,201 | `368D674CD73750D4` |

## 4. 复现

```
wsl -d Ubuntu -e bash "/mnt/d/git项目/shen-jing-yuan/Experiment/build_linux_l1.sh"
```

Windows 回归（Y7）：

```
powershell -ExecutionPolicy Bypass -File build_pdc.ps1
powershell -ExecutionPolicy Bypass -File build_ppm.ps1
powershell -ExecutionPolicy Bypass -File build_link.ps1
```

## 5. 边界与未决

1. **PE 符号隔离审计未做**：`build_m5_layers.ps1` 使用 `objdump` 节区索引检查 `forge_*` 符号，
   属于 Windows PE 专用；Linux ELF 未建立等价审计，登记为未覆盖。
2. `b3_m71` 的 POSIX `rss_peak_mb()` 返回 0；Linux 内存指标不可用，不作比较。
3. `wall_ms` 只是本机参考，跨平台/跨机不可比。
4. 未覆盖 M7.3/M7.4 检查点事务、M9.1–M9.5、soak 与 GPU；这些仍属后续层级。
5. 侧车只读、不重编码；跨平台检查点仍按 §11.4-4。
6. **L2 禁令**：不得用本报告的 Linux 数值替代 Windows 判据、哈希或吞吐。

*本报告只新增 Linux L1 支持结论，不改任何既有判据与阈值。*
