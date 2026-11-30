# PDc 接入 B3 只读旁路：编译、单测（Q2/Q3/Q4）、端到端（Q1/Q5）、回归（Q6）。
# 用法：powershell -ExecutionPolicy Bypass -File build_pdc_b3.ps1
# 预注册：audit/pdc_b3_prereg_2026-11-30.md
#
# 注意：build_pdc.ps1 的 P6 会检查工作区相对 HEAD 的 core/runtime/ref 改动，
# 因此本脚本要求实现已提交后再运行（预注册 §6）。本脚本不放宽该判据。
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tests = Join-Path $Root 'tests'
$Work  = Join-Path $env:TEMP ("neuro_pdc_b3_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }
function Parse-Metric($lines) {
    $line = @($lines | Where-Object { $_ -match '^METRIC ' }) | Select-Object -Last 1
    if (-not $line) { throw "no METRIC line: $($lines -join ' | ')" }
    return ($line.Substring(7) | ConvertFrom-Json)
}
function Parse-Pdc($lines) {
    $line = @($lines | Where-Object { $_ -match '^PDCMETRIC ' }) | Select-Object -Last 1
    if (-not $line) { throw "no PDCMETRIC line: $($lines -join ' | ')" }
    return ($line.Substring(10) | ConvertFrom-Json)
}
function Invoke-Gcc([string[]]$GccArgs) {
    & gcc @GccArgs
    if ($LASTEXITCODE -ne 0) { throw "gcc failed ($LASTEXITCODE)" }
}

Write-Host '==> environment' -ForegroundColor DarkGray
$cpu = ''
try { $cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name } catch { }
Write-Host ("  host={0}  cpu={1}" -f $env:COMPUTERNAME, $cpu)
Write-Host ("  gcc={0}" -f ((& gcc --version | Select-Object -First 1)))

Write-Host '==> Q6 frozen input hashes' -ForegroundColor DarkGray
$frozen = [ordered]@{
    'brain_b2\benchmark2_core.c' = '827C7083E2E44131'
    'brain_b2\benchmark2_core.h' = 'B83D69EB557F2147'
    'host_b2\benchmark2_host.cpp'= '5F55F2DB97FF748D'
    'core\container_neuro.h'     = 'F36110F6D7A66BD1'
    'core\neuro_types.h'         = '10423E94417F3D0E'
    'core\seed_bundle.c'         = '8660D004EF21A093'
}
foreach ($k in $frozen.Keys) {
    $p = Join-Path $Root $k
    Assert (Test-Path $p) "missing frozen file: $k"
    $h = (Get-FileHash -Algorithm SHA256 $p).Hash
    Assert ($h.Substring(0,16) -eq $frozen[$k]) "frozen hash changed: $k = $($h.Substring(0,16))"
    Write-Host ("  {0}  {1}" -f $h.Substring(0,16), $k)
}

Write-Host '==> Q6 change surface allowlist (checked before any build/run)' -ForegroundColor Cyan
# 已提交范围内的改动必须只落在预注册允许的文件上。
$base = (& git -C $Root merge-base main HEAD | Out-String).Trim()
Assert ($base -match '^[0-9a-f]{40}$') ("cannot resolve merge-base main..HEAD: root=[{0}] exit={1} base=[{2}]" -f $Root, $LASTEXITCODE, $base)
$diffText = (& git -C $Root diff --name-only $base HEAD | Out-String)
$diff = @($diffText -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
Assert ($diff.Count -ge 1) 'no committed changes vs main; run this on feat/pdc-b3 before merge'
$allowed = '^(Experiment/)?(runtime/neuro_b3\.(c|h)|runtime/neuro_b3_pdc\.(c|h)|tests/pdc_b3\.c|build_pdc_b3\.ps1|audit/pdc_b3_.*|tools/b3_m71\.c)$'
# tools/b3_m71.c 恢复为基线：main 上旧的 opt-in PDc 开关被本 shadow 实现取代，
# 该文件改动是取代旧实现的必要结果。
$unexpected = @()
foreach ($p in $diff) {
    $norm = ($p.Trim() -replace '\\','/')
    if ([string]::IsNullOrWhiteSpace($norm)) { continue }
    if ($norm -notmatch $allowed) { $unexpected += $norm }
}
Write-Host ("  merge-base = {0}" -f $base)
Write-Host ("  committed changes = {0}, unexpected = {1}" -f $diff.Count, $unexpected.Count)
foreach ($p in $diff) { Write-Host ("    {0}" -f $p.Trim()) }
Assert ($unexpected.Count -eq 0) ("unexpected committed change: " + ($unexpected -join ' | '))

# 工作区在 core/runtime/tests 下除允许文件外不得有改动或新增。
$scopedText = (& git -C $Root status --porcelain -- core runtime tests ref/b3/spiking_dialogue.py brain_b2 host_b2 | Out-String)
$scoped = @($scopedText -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
$scopedBad = @()
foreach ($line in $scoped) {
    $norm = ($line.Trim() -replace '\\','/')
    if ([string]::IsNullOrWhiteSpace($norm)) { continue }
    if ($norm -match ' (.+/)?runtime/neuro_b3\.(c|h)$') { continue }
    if ($norm -match ' (.+/)?runtime/neuro_b3_pdc\.(c|h)$') { continue }
    if ($norm -match ' (.+/)?tests/pdc_b3\.c$') { continue }
    $scopedBad += $norm
}
Write-Host ("  scoped status lines = {0}, unexpected = {1}" -f $scoped.Count, $scopedBad.Count)
Assert ($scopedBad.Count -eq 0) ("unexpected working-tree change: " + ($scopedBad -join ' | '))

Write-Host '==> Q2/Q3/Q4 unit test (standalone link)' -ForegroundColor Cyan
$unitExe = Join-Path $Work 'pdc_b3_unit.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tests 'pdc_b3.c'),
    (Join-Path $Rt 'neuro_b3_pdc.c'),
    (Join-Path $Rt 'neuro_pdc.c'),
    '-o',$unitExe,'-lm')
$uout = @(& $unitExe 2>&1)
$ucode = $LASTEXITCODE
$uout | ForEach-Object { Write-Host "  $_" }
Assert ($ucode -eq 0) "unit test failed (exit=$ucode)"
Assert (@($uout | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' }).Count -eq 1) 'unit test did not report CHECKS n FAIL 0'

Write-Host '==> E2E driver (Q1/Q5)' -ForegroundColor Cyan
$e2e = Join-Path $Work 'pdc_b3_e2e.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-DPDC_B3_E2E','-I',$Core,'-I',$Rt,
    (Join-Path $Tests 'pdc_b3.c'),
    (Join-Path $Rt 'neuro_b3.c'),
    (Join-Path $Rt 'neuro_b3_pdc.c'),
    (Join-Path $Rt 'neuro_pdc.c'),
    (Join-Path $Rt 'neuro_mem.c'),
    (Join-Path $Rt 'neuro_decode.c'),
    (Join-Path $Rt 'neuro_sleep.c'),
    (Join-Path $Rt 'neuro_prim.c'),
    (Join-Path $Rt 'neuro_b3_state.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$e2e,'-lm','-lpsapi')

Write-Host '==> Q1 default path bitwise unchanged (10 seeds vs committed M7.1 baseline)' -ForegroundColor Cyan
$baselinePath = Join-Path $Root 'data\b3\spiking\m71_c_s10.jsonl'
Assert (Test-Path $baselinePath) "missing M7.1 baseline: $baselinePath"
$baseline = @{}
foreach ($rec in (Get-Content $baselinePath | ForEach-Object { $_ | ConvertFrom-Json })) {
    $baseline[[int]$rec.seed] = $rec
}
Assert ($baseline.Count -eq 10) "baseline final records != 10 ($($baseline.Count))"
$cmpFields = @('before','after','ece_before','ece_after','temp_before','temp_after',
               'clean_before','clean_after','clean_inter','noisy_inter',
               'writes','writes_online','writes_sleep','writes_refresh',
               'mean_rate_top','active_units','crc_w','crc_slots','crc_dec',
               'container_bytes')
foreach ($seed in 2001..2010) {
    $ct = Join-Path $Work ("q1_$seed.neuro")
    & $e2e build $ct $seed | Out-Null
    Assert ($LASTEXITCODE -eq 0) "Q1 build failed for seed $seed"
    $m = Parse-Metric (& $e2e train $ct 0 $seed)
    $ref = $baseline[$seed]
    foreach ($f in $cmpFields) {
        Assert ($m.$f -eq $ref.$f) "Q1 seed $seed field $f : $($m.$f) vs $($ref.$f)"
    }
    Assert ((($m.writes_round -join ',') -eq ($ref.writes_round -join ','))) "Q1 seed $seed writes_round"
    Remove-Item -Force $ct -ErrorAction SilentlyContinue
    Write-Host ("  seed {0}  after={1}  clean_after={2}  crc_w={3}  ok" -f `
        $seed, $m.after, $m.clean_after, $m.crc_w)
}

Write-Host '==> Q5 read-only shadow (same seed, shadow 0 vs 1)' -ForegroundColor Cyan
$qa = Join-Path $Work 'q5_default.neuro'
$qb = Join-Path $Work 'q5_shadow.neuro'
& $e2e build $qa 2001 | Out-Null
Assert ($LASTEXITCODE -eq 0) 'Q5 build failed'
Copy-Item $qa $qb -Force
$md = Parse-Metric (& $e2e train $qa 0 2001)
$sLines = @(& $e2e train $qb 1 2001)
Assert ($LASTEXITCODE -eq 0) 'Q5 shadow train failed'
$ms = Parse-Metric $sLines
$pdc = Parse-Pdc $sLines
foreach ($f in $cmpFields) {
    Assert ($md.$f -eq $ms.$f) "Q5 metric $f differs: $($md.$f) vs $($ms.$f)"
}
Assert ((($md.writes_round -join ',') -eq ($ms.writes_round -join ','))) 'Q5 writes_round differs'
$ha = (Get-FileHash -Algorithm SHA256 $qa).Hash
$hb = (Get-FileHash -Algorithm SHA256 $qb).Hash
Assert ($ha -eq $hb) "Q5 container SHA differs: $ha vs $hb"
Assert ($pdc.calls -eq 5) "Q5 pdc calls != 5 ($($pdc.calls))"
Assert ((($pdc.trials -join ',') -eq '600,200,600,200,200')) "Q5 pdc trials: $($pdc.trials -join ',')"
Assert ($pdc.bad_counts -eq 0) "Q5 pdc bad_counts != 0 ($($pdc.bad_counts))"
Assert ($pdc.abi_version -eq 1) "Q5 pdc abi != 1"
Assert ($pdc.class_count -eq 10 -and $pdc.table_count -eq 81920 -and $pdc.T_dec -eq 40) 'Q5 pdc header mismatch'
Write-Host ("  sha ok ({0})  metrics identical" -f $ha.Substring(0,16))
Write-Host ("  pdc calls={0} trials=[{1}] bad={2}" -f $pdc.calls, ($pdc.trials -join ','), $pdc.bad_counts)
Write-Host ("  pdc acc=[{0}]" -f ($pdc.acc -join ','))
Write-Host ("  pdc ece_t1 pre={0} post={1}  crc_posterior={2}" -f `
    $pdc.ece_t1_pre_calib, $pdc.ece_t1_post_calib, $pdc.crc_posterior)
Write-Host ("  rate+idf after={0}  ece_after={1}" -f $ms.after, $ms.ece_after)
Remove-Item -Force $qa, $qb -ErrorAction SilentlyContinue

Write-Host '==> Q1 M7.3 full-state checkpoint' -ForegroundColor Cyan
$o = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m7_3.ps1') 2>&1)
$rc = $LASTEXITCODE
$o | Select-Object -Last 6 | ForEach-Object { Write-Host "  $_" }
Assert ($rc -eq 0 -and @($o | Where-Object { $_ -match 'M7\.3 PASS' }).Count -ge 1) 'build_m7_3 failed'

Write-Host '==> Q6 regression via build_pdc.ps1 (M7.2 + M0/M5/M5b/M5c/M6-prep/M6-txn + PDc)' -ForegroundColor Cyan
$o = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root 'build_pdc.ps1') 2>&1)
$rc = $LASTEXITCODE
$o | Select-Object -Last 12 | ForEach-Object { Write-Host "  $_" }
Assert ($rc -eq 0 -and @($o | Where-Object { $_ -match 'PDc runtime PASS' }).Count -ge 1) 'build_pdc.ps1 failed'

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host ''
Write-Host '==> PDc -> B3 shadow PASS' -ForegroundColor Green
