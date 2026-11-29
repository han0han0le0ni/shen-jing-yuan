# M8.3 build + acceptance: integer-dt kernel table (main) + AVX2 PSP (appendix).
# Usage: powershell -ExecutionPolicy Bypass -File build_m8_3.ps1
# Pre-registration: audit/m8_3_prereg_2026-11-29.md (T1-T7).
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m83_" + $PID)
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
function Run-Once([string]$exe, [string]$tag, [string]$mode, [string[]]$extra, [int]$sparse = 1) {
    $ct = Join-Path $Work ("{0}_{1}.neuro" -f $tag, $mode)
    Copy-Item $Paths[$tag.Substring(0,1)] $ct -Force
    $nTicks = if ($mode -eq 'infer') { '20000' } else { '600' }
    $a = @('run', $ct, '--ticks', $nTicks, '--warmup', '50', '--mode', $mode,
           '--profile', '1', '--verify-crc', '1', '--sparse', "$sparse")
    if ($tag.StartsWith('B')) { $a += @('--drive-mod', '200', '--reward-at', '25') }
    $a += $extra
    $m = Parse-Metric (& $exe @a)
    Assert ($LASTEXITCODE -eq 0) "bench run failed ($tag/$mode)"
    return $m
}

Write-Host '==> T6 frozen input hashes' -ForegroundColor DarkGray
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

Write-Host '==> build bench_dyn (default flags) and bench_avx2 (-mavx2 -mno-fma)' -ForegroundColor Cyan
$bench = Join-Path $Work 'bench_dyn.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Tools 'bench_dyn.c') `
    (Join-Path $Rt 'neuro_dyn.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    -o $bench -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw "build bench_dyn failed ($LASTEXITCODE)" }

$benchAvx = Join-Path $Work 'bench_avx2.exe'
& gcc -O2 -Wall -Wextra -std=c11 -mavx2 -mno-fma -ffp-contract=off -I $Core -I $Rt `
    (Join-Path $Tools 'bench_dyn.c') `
    (Join-Path $Rt 'neuro_dyn.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    -o $benchAvx -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw "build bench_avx2 failed ($LASTEXITCODE)" }

$Paths = @{ A = (Join-Path $Work 'baseA.neuro'); B = (Join-Path $Work 'baseB.neuro') }
Write-Host '==> build workloads A/B' -ForegroundColor Cyan
$outA = @(& $bench build $Paths.A --neurons 20000 --fan-in 50)
$outB = @(& $bench build $Paths.B --neurons 20000 --fan-in 50 --w-base 0.001 --w-span 0.002 --eligible 1)
$outA | ForEach-Object { Write-Host "  $_" }
$outB | ForEach-Object { Write-Host "  $_" }
Assert (@($outA | Where-Object { $_ -match 'crc=5d5b2908' }).Count -eq 1) 'workload A CRC changed'
Assert (@($outB | Where-Object { $_ -match 'crc=d045a60e' }).Count -eq 1) 'workload B CRC changed'

# T6: header layout.
$bytes = [System.IO.File]::ReadAllBytes($Paths.B)
$formatVersion = [int]$bytes[10] + 256 * [int]$bytes[11]
$blockCount = [BitConverter]::ToUInt32($bytes, 64)
Write-Host ("  format_version={0} block_count={1}" -f $formatVersion, $blockCount)
Assert ($formatVersion -eq 1) 'format_version != 1'
Assert ($blockCount -eq 1) 'block_count != 1'

Write-Host '==> T4 default == table; scalar dense A baseline (best-of-3, before long runs)' -ForegroundColor Cyan
$dflt = Run-Once $bench 'B' 'train' @()
$tab  = Run-Once $bench 'B' 'train' @('--kernel','table')
Write-Host ("  default: kernel={0} avx2={1} ticks/s={2:F1}" -f $dflt.kernel, $dflt.avx2, $dflt.ticks_per_s)
Assert ($dflt.kernel -eq 'table') 'T4: default kernel is not table'
Assert ($dflt.spikes -eq $tab.spikes -and $dflt.crc_w -eq $tab.crc_w -and $dflt.crc_trace -eq $tab.crc_trace) 'T4: default != table'

$aScalarRuns = @(); $aTableRuns = @()
for ($i = 0; $i -lt 3; $i++) {
    $aScalarRuns += Run-Once $bench 'A' 'train' @('--kernel','scalar') 0
    $aTableRuns  += Run-Once $bench 'A' 'train' @('--kernel','table') 0
}
$aScalar = ($aScalarRuns | ForEach-Object { [double]$_.ticks_per_s } | Measure-Object -Maximum).Maximum
$aTable  = ($aTableRuns  | ForEach-Object { [double]$_.ticks_per_s } | Measure-Object -Maximum).Maximum
foreach ($x in @($aScalarRuns + $aTableRuns)) {
    Assert ($x.spikes -eq $aScalarRuns[0].spikes -and $x.crc_w -eq $aScalarRuns[0].crc_w -and $x.crc_trace -eq $aScalarRuns[0].crc_trace) 'T2: workload A differs'
}
$aDev = [math]::Abs($aScalar - 110.2) / 110.2
Write-Host ("  A scalar={0:F1} table={1:F1} ticks/s (best-of-3); scalar vs 110.2 -> {2:P1}" -f $aScalar, $aTable, $aDev)
Assert ($aDev -le 0.15) "T4: scalar A deviated $aDev"

$best = @{}
foreach ($mode in @('train','infer')) {
    Write-Host "==> workload B ($mode): scalar vs table, 5 paired runs" -ForegroundColor Cyan
    $sc = @(); $tb = @()
    for ($i = 1; $i -le 5; $i++) {
        $s = Run-Once $bench 'B' $mode @('--kernel','scalar')
        $t = Run-Once $bench 'B' $mode @('--kernel','table')
        $sc += $s; $tb += $t
        Assert ($s.spikes -eq $t.spikes) "T2: spikes differ ($mode #$i)"
        Assert ($s.crc_w -eq $t.crc_w) "T2: crc_w differs ($mode #$i)"
        Assert ($s.crc_trace -eq $t.crc_trace) "T2: crc_trace differs ($mode #$i)"
    }
    foreach ($arm in @(@{n='scalar';v=$sc}, @{n='table';v=$tb})) {
        $tps = @($arm.v | ForEach-Object { [double]$_.ticks_per_s })
        $med = Median $tps
        $mx  = ($tps | Measure-Object -Maximum).Maximum
        $dev = [math]::Abs($mx - $med) / $med
        $spk = @($arm.v | ForEach-Object { [int64]$_.spikes } | Sort-Object -Unique)
        $cw  = @($arm.v | ForEach-Object { $_.crc_w } | Sort-Object -Unique)
        $ct  = @($arm.v | ForEach-Object { $_.crc_trace } | Sort-Object -Unique)
        Write-Host ("  {0,-6} max={1,8:F1} median={2,8:F1} ticks/s  |max-med|={3,5:P1}  spikes={4}  crc_w={5}  crc_trace={6}" -f `
            $arm.n, $mx, $med, $dev, ($spk -join '/'), ($cw -join '/'), ($ct -join '/'))
        Assert ($dev -le 0.10) "T3: $($arm.n) |max-median| $dev > 10% ($mode)"
        Assert ($spk.Count -eq 1 -and $cw.Count -eq 1 -and $ct.Count -eq 1) "T3: $($arm.n) not reproducible ($mode)"
        $best["$mode-$($arm.n)"] = $mx
    }
    $ratio = $best["$($mode)-table"] / $best["$($mode)-scalar"]
    Write-Host ("  speedup best-of-5 = {0:F2}x   (kernel_ms={1:F2})" -f $ratio, $tb[0].kernel_ms)
    if ($mode -eq 'train') {
        Assert ($ratio -ge 1.5) "T1: train speedup $ratio < 1.5x"
        Write-Host ("  trace: scalar={0:F1} ms -> table={1:F1} ms" -f $sc[0].prof.trace_ms, $tb[0].prof.trace_ms)
    } else {
        Write-Host '  (infer: no trace stage; ratio is report-only per T1)'
    }
}

Write-Host '==> T7 AVX2 PSP appendix (report only, AVX2 build)' -ForegroundColor Cyan
$ref = Run-Once $benchAvx 'B' 'train' @('--kernel','table')
$avx = Run-Once $benchAvx 'B' 'train' @('--kernel','table','--psp-avx2','1')
Write-Host ("  table={0:F1}  table+avx2={1:F1} ticks/s  ratio={2:F2}x  avx2={3}" -f `
    $ref.ticks_per_s, $avx.ticks_per_s, ($avx.ticks_per_s / $ref.ticks_per_s), $avx.avx2)
Assert ($avx.avx2 -eq 1) 'T7: avx2 path not enabled'
Assert ($avx.spikes -eq $ref.spikes -and $avx.crc_w -eq $ref.crc_w -and $avx.crc_trace -eq $ref.crc_trace) 'T7: avx2 changed results'

Write-Host '==> T6 read-only run does not modify the container' -ForegroundColor DarkGray
Assert ((Get-FileHash -Algorithm SHA256 (Join-Path $Work 'B_infer.neuro')).Hash -eq (Get-FileHash -Algorithm SHA256 $Paths.B).Hash) 'infer modified the container'

Write-Host '==> T5 regression' -ForegroundColor Cyan
$reg = @(
    @{ File='build_m0.ps1';       Marker='M0 OK' },
    @{ File='build_m5.ps1';       Marker='M5 OK' },
    @{ File='build_runtime.ps1';  Marker='M5c OK' },
    @{ File='build_m6_prep.ps1';  Marker='M6-prep OK' },
    @{ File='build_m6_txn.ps1';   Marker='M6-txn OK' },
    @{ File='build_m7_2.ps1';     Marker='M7.2 PASS' }
)
foreach ($r in $reg) {
    $o = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root $r.File) 2>&1)
    $code = $LASTEXITCODE
    @($o | Where-Object { $_ -match 'checks=|OK$|failed' }) | Select-Object -Last 2 |
        ForEach-Object { Write-Host ("  [{0}] {1}" -f $r.File, $_) }
    Assert ($code -eq 0) "$($r.File) failed ($code)"
    Assert (@($o | Where-Object { $_ -match $r.Marker }).Count -ge 1) "$($r.File) missing '$($r.Marker)'"
    if ($r.File -eq 'build_runtime.ps1') {
        Assert (@($o | Where-Object { $_ -match 'runtime checks=48 failed=0' }).Count -eq 1) 'M5c checks != 48/0'
    }
}

Write-Host ''
Write-Host '==> M8.3 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
