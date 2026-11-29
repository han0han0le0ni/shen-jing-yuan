# M8.1 build + profile: 1M-synapse staged timing, reproducibility, hotspot table.
# Usage: powershell -ExecutionPolicy Bypass -File build_m8_1.ps1
# Pre-registration: audit/m8_1_prereg_2026-11-29.md (P1-P5).
# Runs pin --kernel scalar to reproduce the numbers recorded before M8.3.
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m81_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }
function Parse-Metric($lines) {
    $line = @($lines | Where-Object { $_ -match '^METRIC ' }) | Select-Object -Last 1
    if (-not $line) { throw "no METRIC line: $($lines -join ' | ')" }
    return ($line.Substring(7) | ConvertFrom-Json)
}
function Median([double[]]$v) {
    $s = @($v | Sort-Object)
    $n = $s.Count
    if ($n -eq 0) { return 0.0 }
    if ($n % 2 -eq 1) { return [double]$s[[int](($n - 1) / 2)] }
    return ([double]$s[[int]($n / 2) - 1] + [double]$s[[int]($n / 2)]) / 2.0
}

Write-Host '==> P5 frozen input hashes' -ForegroundColor DarkGray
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

Write-Host '==> build bench_dyn' -ForegroundColor Cyan
$bench = Join-Path $Work 'bench_dyn.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Tools 'bench_dyn.c') `
    (Join-Path $Rt 'neuro_dyn.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    -o $bench -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw "build bench_dyn failed ($LASTEXITCODE)" }

Write-Host '==> build 1M-synapse container (20k neurons x fan-in 50)' -ForegroundColor Cyan
$base = Join-Path $Work 'base.neuro'
$buildOut = @(& $bench build $base --neurons 20000 --fan-in 50)
$buildOut | ForEach-Object { Write-Host "  $_" }
Assert ($LASTEXITCODE -eq 0) 'container build failed'
Assert (@($buildOut | Where-Object { $_ -match '^OK built .* syn=1000000 ' }).Count -eq 1) 'unexpected synapse count'
$baseHash0 = (Get-FileHash -Algorithm SHA256 $base).Hash

# format_version at header offset 10 (u16 LE) must stay 1.
$bytes = [System.IO.File]::ReadAllBytes($base)
$formatVersion = [int]$bytes[10] + 256 * [int]$bytes[11]
$blockCount = [BitConverter]::ToUInt32($bytes, 64)
Write-Host ("  format_version={0} block_count={1}" -f $formatVersion, $blockCount)
Assert ($formatVersion -eq 1) "format_version != 1 ($formatVersion)"
Assert ($blockCount -eq 1) "block_count != 1 ($blockCount)"

$runs = @{}
foreach ($mode in @('train','infer')) {
    # infer tick is ~0.7 ms, so 200 ticks is only ~130 ms; timing noise breaks the
    # 10% reproducibility band. Pre-registered revision: train 200 / infer 2000 ticks.
    if ($mode -eq 'infer') { $nTicks = 2000 } else { $nTicks = 200 }
    Write-Host "==> profile ($mode, 5 repeats, $nTicks ticks)" -ForegroundColor Cyan
    $ms = @()
    for ($i = 1; $i -le 5; $i++) {
        $ct = Join-Path $Work ("run_{0}_{1}.neuro" -f $mode, $i)
        Copy-Item $base $ct -Force
        $m = Parse-Metric (& $bench run $ct --ticks $nTicks --warmup 50 --mode $mode --profile 1 --verify-crc 1 --kernel scalar)
        Assert ($LASTEXITCODE -eq 0) "bench run failed ($mode #$i)"
        $ms += $m
        Write-Host ("  #{0} ticks/s={1,8:F1}  spikes={2,7}  crc_w={3}  wall={4,7:F1} ms  open={5,5:F1} ms  rss={6:F1} MB" -f `
            $i, $m.ticks_per_s, $m.spikes, $m.crc_w, $m.wall_ms, $m.open_ms, $m.rss_peak_mb)
    }
    $runs[$mode] = $ms

    # P1: 5 runs; spikes/crc identical; |max - median| <= 10% of median.
    $tps = @($ms | ForEach-Object { [double]$_.ticks_per_s })
    $med = Median $tps
    $maxTps = ($tps | Measure-Object -Maximum).Maximum
    $dev = [math]::Abs($maxTps - $med) / $med
    $spk = @($ms | ForEach-Object { [int64]$_.spikes } | Sort-Object -Unique)
    $crc = @($ms | ForEach-Object { $_.crc_w } | Sort-Object -Unique)
    Write-Host ("  max={0:F1} ticks/s  median={1:F1}  |max-med|={2:P1}  spikes={3}  crc_w={4}" -f `
        $maxTps, $med, $dev, ($spk -join '/'), ($crc -join '/'))
    Assert ($dev -le 0.10) "P1: |max-median| $dev > 10% ($mode)"
    Assert ($spk.Count -eq 1) "P1: spikes not reproducible ($mode)"
    Assert ($crc.Count -eq 1) "P1: crc_w not reproducible ($mode)"

    # P2: tick stages cover >=90% of measured wall (train only; infer has no trace/reward).
    $m0 = $ms[0]
    $stage = [double]$m0.prof.psp_ms + [double]$m0.prof.input_ms +
             [double]$m0.prof.threshold_ms + [double]$m0.prof.trace_ms +
             [double]$m0.prof.reward_ms
    $cover = $stage / [double]$m0.wall_ms
    Write-Host ("  stage sum={0:F1} ms / wall={1:F1} ms = {2:P1}" -f $stage, $m0.wall_ms, $cover)
    Assert ($cover -ge 0.90) "P2: staged coverage $cover < 90% ($mode)"
    if ($mode -eq 'train') {
        foreach ($f in @('psp_ms','input_ms','threshold_ms','trace_ms','reward_ms')) {
            Assert ([double]$m0.prof.$f -gt 0.0) "P2: train stage $f is zero"
        }
    }

    # P4: profile on/off must not change results.
    $ct2 = Join-Path $Work ("profoff_{0}.neuro" -f $mode)
    Copy-Item $base $ct2 -Force
    $mOff = Parse-Metric (& $bench run $ct2 --ticks $nTicks --warmup 50 --mode $mode --profile 0 --verify-crc 1 --kernel scalar)
    Assert ($LASTEXITCODE -eq 0) "bench run (profile off) failed ($mode)"
    Write-Host ("  profile off: ticks/s={0:F1} spikes={1} crc_w={2}" -f $mOff.ticks_per_s, $mOff.spikes, $mOff.crc_w)
    Assert ($mOff.spikes -eq $ms[0].spikes) "P4: profile changed spikes ($mode)"
    Assert ($mOff.crc_w -eq $ms[0].crc_w) "P4: profile changed crc_w ($mode)"
}

Write-Host '==> open cost: mmap only vs mmap+CRC' -ForegroundColor Cyan
$ct = Join-Path $Work 'open_infer.neuro'
Copy-Item $base $ct -Force
$mNoCrc = Parse-Metric (& $bench run $ct --ticks 50 --warmup 0 --mode infer --profile 0 --verify-crc 0 --kernel scalar)
$mCrc   = Parse-Metric (& $bench run $ct --ticks 50 --warmup 0 --mode infer --profile 0 --verify-crc 1 --kernel scalar)
Write-Host ("  open(mmap only)={0:F1} ms   open(+CRC32)={1:F1} ms" -f $mNoCrc.open_ms, $mCrc.open_ms)
Assert ($mNoCrc.spikes -eq $mCrc.spikes) 'open verification changed spikes'
Assert ($mNoCrc.crc_w -eq $mCrc.crc_w) 'open verification changed crc_w'

Write-Host '==> P3 hotspot table (train, median of 5)' -ForegroundColor Cyan
$tr = $runs['train']
$medProf = @{}
foreach ($f in @('psp_ms','input_ms','threshold_ms','trace_ms','reward_ms')) {
    $medProf[$f] = Median @($tr | ForEach-Object { [double]$_.prof.$f })
}
$wallMed = Median @($tr | ForEach-Object { [double]$_.wall_ms })
$names = @{ psp_ms='psp'; input_ms='input'; threshold_ms='threshold'; trace_ms='trace'; reward_ms='reward' }
$rows = @()
foreach ($f in $medProf.Keys) {
    $rows += [pscustomobject]@{
        Stage = $names[$f]
        Ms    = [double]$medProf[$f]
        Share = [double]$medProf[$f] / $wallMed
        PerTickUs = [double]$medProf[$f] * 1000.0 / 200.0
    }
}
$rows = @($rows | Sort-Object -Property Ms -Descending)
$rank = 0
foreach ($r in $rows) {
    $rank++
    Write-Host ("  #{0} {1,-10} {2,8:F1} ms  {3,6:P1}  {4,8:F2} us/tick" -f `
        $rank, $r.Stage, $r.Ms, $r.Share, $r.PerTickUs)
}
Assert ($rows[0].Ms -gt 0 -and $rows[1].Ms -gt 0 -and $rows[2].Ms -gt 0) 'P3: fewer than 3 non-zero hotspots'
$hot = @($rows | Select-Object -First 3 | ForEach-Object { $_.Stage })
Write-Host ("  top-3 = {0}" -f ($hot -join ' > '))

Write-Host '==> P4 regression: M5c runtime integration' -ForegroundColor Cyan
$rtOut = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root 'build_runtime.ps1') 2>&1)
$rtCode = $LASTEXITCODE
$rtTail = @($rtOut | Where-Object { $_ -match 'runtime checks=|M5c OK' })
$rtTail | ForEach-Object { Write-Host "  $_" }
Assert ($rtCode -eq 0) "build_runtime failed ($rtCode)"
Assert (@($rtOut | Where-Object { $_ -match 'runtime checks=48 failed=0' }).Count -eq 1) 'M5c checks != 48/0'

Write-Host '==> P5 container unchanged by read-only runs' -ForegroundColor DarkGray
$h = (Get-FileHash -Algorithm SHA256 (Join-Path $Work 'run_infer_1.neuro')).Hash
Assert ($h -eq $baseHash0) 'infer mode modified the container'

Write-Host ''
Write-Host '==> M8.1 PASS' -ForegroundColor Green
Write-Host ("  dense baseline (train): {0:F1} ticks/s (best-of-5), {1:F1} M syn-updates/s" -f `
    (($tr | ForEach-Object { [double]$_.ticks_per_s } | Measure-Object -Maximum).Maximum),
    ((Median @($tr | ForEach-Object { [double]$_.syn_updates_per_s })) / 1e6))
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
