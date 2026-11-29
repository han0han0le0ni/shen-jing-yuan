# M8.2 build + acceptance: pre->outgoing CSR event-driven sparse updates.
# Usage: powershell -ExecutionPolicy Bypass -File build_m8_2.ps1
# Pre-registration: audit/m8_2_prereg_2026-11-29.md (S1-S7).
# Runs pin --kernel scalar to reproduce the numbers recorded before M8.3.
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m82_" + $PID)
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
function Run-Bench([string]$exe, [string]$tpl, [string]$tag, [string]$mode, [int]$sparse) {
    $ct = Join-Path $Work ("{0}_{1}_{2}.neuro" -f $tpl, $mode, $sparse)
    Copy-Item $Paths[$tpl] $ct -Force
    $nTicks = if ($tpl -eq 'B') { if ($mode -eq 'infer') { '20000' } else { '600' } } else { '200' }
    $benchArgs = @('run', $ct, '--ticks', $nTicks, '--warmup', '50', '--mode', $mode,
              '--profile', '1', '--verify-crc', '1', '--sparse', "$sparse", '--kernel', 'scalar')
    if ($tpl -eq 'B') { $benchArgs += @('--drive-mod', '200', '--reward-at', '25') }
    $m = Parse-Metric (& $exe @benchArgs)
    Assert ($LASTEXITCODE -eq 0) "bench run failed ($tpl/$mode/sparse=$sparse)"
    return $m
}

Write-Host '==> S6 frozen input hashes' -ForegroundColor DarkGray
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

$Paths = @{ A = (Join-Path $Work 'baseA.neuro'); B = (Join-Path $Work 'baseB.neuro') }

Write-Host '==> build workload A (saturated stress) and B (low activity, gate)' -ForegroundColor Cyan
$outA = @(& $bench build $Paths.A --neurons 20000 --fan-in 50)
$outA | ForEach-Object { Write-Host "  $_" }
Assert ($LASTEXITCODE -eq 0) 'build A failed'
Assert (@($outA | Where-Object { $_ -match 'crc=5d5b2908' }).Count -eq 1) 'workload A CRC != M8.1 (5d5b2908)'

$outB = @(& $bench build $Paths.B --neurons 20000 --fan-in 50 --w-base 0.001 --w-span 0.002 --eligible 1)
$outB | ForEach-Object { Write-Host "  $_" }
Assert ($LASTEXITCODE -eq 0) 'build B failed'
Assert (@($outB | Where-Object { $_ -match 'syn=1000000 ' }).Count -eq 1) 'workload B synapse count'

# S7: header layout unchanged.
$bytes = [System.IO.File]::ReadAllBytes($Paths.B)
$formatVersion = [int]$bytes[10] + 256 * [int]$bytes[11]
$blockCount = [BitConverter]::ToUInt32($bytes, 64)
Write-Host ("  format_version={0} block_count={1}" -f $formatVersion, $blockCount)
Assert ($formatVersion -eq 1) "format_version != 1"
Assert ($blockCount -eq 1) "block_count != 1"

foreach ($mode in @('train','infer')) {
    Write-Host "==> workload B ($mode): dense x5 vs sparse x5" -ForegroundColor Cyan
    $dense = @(); $sparseRuns = @()
    for ($i = 1; $i -le 5; $i++) { $dense += Run-Bench $bench 'B' "d$i" $mode 0 }
    for ($i = 1; $i -le 5; $i++) { $sparseRuns += Run-Bench $bench 'B' "s$i" $mode 1 }

    foreach ($arm in @(@{n='dense';v=$dense}, @{n='sparse';v=$sparseRuns})) {
        $t = @($arm.v | ForEach-Object { [double]$_.ticks_per_s })
        $med = Median $t
        $maxTps = ($t | Measure-Object -Maximum).Maximum
        $dev = [math]::Abs($maxTps - $med) / $med
        $spk = @($arm.v | ForEach-Object { [int64]$_.spikes } | Sort-Object -Unique)
        $cw  = @($arm.v | ForEach-Object { $_.crc_w } | Sort-Object -Unique)
        $ct  = @($arm.v | ForEach-Object { $_.crc_trace } | Sort-Object -Unique)
        Write-Host ("  {0,-6} max={1,8:F1} median={2,8:F1} ticks/s  |max-med|={3,5:P1}  spikes={4}  crc_w={5}  crc_trace={6}" -f `
            $arm.n, $maxTps, $med, $dev, ($spk -join '/'), ($cw -join '/'), ($ct -join '/'))
        Assert ($dev -le 0.10) "S3: $($arm.n) |max-median| $dev > 10% ($mode)"
        Assert ($spk.Count -eq 1 -and $cw.Count -eq 1 -and $ct.Count -eq 1) "S3: $($arm.n) not reproducible ($mode)"
    }

    $d0 = $dense[0]; $s0 = $sparseRuns[0]
    Assert ($d0.spikes -eq $s0.spikes) "S2: spikes differ ($mode)"
    Assert ($d0.crc_w -eq $s0.crc_w) "S2: crc_w differs ($mode)"
    Assert ($d0.crc_trace -eq $s0.crc_trace) "S2: crc_trace differs ($mode)"
    Write-Host ("  equivalence: spikes={0} crc_w={1} crc_trace={2} (bitwise equal)" -f `
        $d0.spikes, $d0.crc_w, $d0.crc_trace)

    $dMax = ($dense | ForEach-Object { [double]$_.ticks_per_s } | Measure-Object -Maximum).Maximum
    $sMax = ($sparseRuns | ForEach-Object { [double]$_.ticks_per_s } | Measure-Object -Maximum).Maximum
    $dMed = Median @($dense | ForEach-Object { [double]$_.ticks_per_s })
    $sMed = Median @($sparseRuns | ForEach-Object { [double]$_.ticks_per_s })
    $ratio = $sMax / $dMax
    Write-Host ("  speedup best-of-5 = {0:F2}x   median ratio = {1:F2}x   (csr_ms={2:F1})" -f `
        $ratio, ($sMed / $dMed), $s0.csr_ms)
    Assert ($ratio -ge 2.0) "S1: speedup $ratio < 2.0x ($mode)"
    if ($mode -eq 'train') {
        Write-Host ("  stage dense: psp={0:F1} trace={1:F1} ms | sparse: psp={2:F1} trace={3:F1} ms" -f `
            $d0.prof.psp_ms, $d0.prof.trace_ms, $s0.prof.psp_ms, $s0.prof.trace_ms)
    }
}

Write-Host '==> S4/S5 workload A (saturated): dense reference vs sparse stress' -ForegroundColor Cyan
$aDense = Run-Bench $bench 'A' 'dA' 'train' 0
$aSp = Run-Bench $bench 'A' 'sA' 'train' 1
Write-Host ("  dense={0:F1} ticks/s  sparse={1:F1} ticks/s  ratio={2:F2}x  spikes={3}/{4}  crc_w={5}/{6}" -f `
    $aDense.ticks_per_s, $aSp.ticks_per_s, ($aSp.ticks_per_s / $aDense.ticks_per_s), `
    $aDense.spikes, $aSp.spikes, $aDense.crc_w, $aSp.crc_w)
Assert ($aDense.spikes -eq $aSp.spikes) 'stress A: spikes differ'
Assert ($aDense.crc_w -eq $aSp.crc_w) 'stress A: crc_w differs'
Assert ($aDense.crc_trace -eq $aSp.crc_trace) 'stress A: crc_trace differs'
$refA = 110.2   # audit/m8_1_report_2026-11-29.md: train best-of-5
$devA = [math]::Abs($aDense.ticks_per_s - $refA) / $refA
Write-Host ("  S4: dense A vs M8.1 baseline {0:F1} -> deviation {1:P1}" -f $refA, $devA)
Assert ($devA -le 0.15) "S4: dense A deviated $devA from M8.1"

Write-Host '==> S7 read-only run does not modify the container' -ForegroundColor DarkGray
$hBefore = (Get-FileHash -Algorithm SHA256 (Join-Path $Work 'B_infer_0.neuro')).Hash
$hBase = (Get-FileHash -Algorithm SHA256 $Paths.B).Hash
Assert ($hBefore -eq $hBase) 'infer mode modified the container'

Write-Host '==> S6 regression' -ForegroundColor Cyan
$reg = @(
    @{ File='build_m0.ps1';       Marker='M0 OK' },
    @{ File='build_m5.ps1';       Marker='M5 OK' },
    @{ File='build_runtime.ps1';  Marker='M5c OK' },
    @{ File='build_m6_prep.ps1';  Marker='M6-prep OK' },
    @{ File='build_m6_txn.ps1';   Marker='M6-txn OK' }
)
foreach ($r in $reg) {
    $o = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root $r.File) 2>&1)
    $code = $LASTEXITCODE
    $tail = @($o | Where-Object { $_ -match 'checks=|OK$|failed' }) | Select-Object -Last 2
    $tail | ForEach-Object { Write-Host ("  [{0}] {1}" -f $r.File, $_) }
    Assert ($code -eq 0) "$($r.File) failed ($code)"
    Assert (@($o | Where-Object { $_ -match $r.Marker }).Count -ge 1) "$($r.File) missing '$($r.Marker)'"
    if ($r.File -eq 'build_runtime.ps1') {
        Assert (@($o | Where-Object { $_ -match 'runtime checks=48 failed=0' }).Count -eq 1) 'M5c checks != 48/0'
    }
}

Write-Host ''
Write-Host '==> M8.2 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
