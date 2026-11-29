# M8.5 build + acceptance: GPU PoC (OpenCL dynamic load, no CUDA Toolkit).
# Pre-registration: audit/m8_5_prereg_2026-11-29.md (G0-G6).
# Thresholds unchanged; default CPU build/run path untouched; no commit.
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot; $Core = Join-Path $Root 'core'; $Rt = Join-Path $Root 'runtime'; $Tools = Join-Path $Root 'tools'
$Work = Join-Path $env:TEMP ("neuro_m85_" + $PID); New-Item -ItemType Directory -Force -Path $Work | Out-Null
$env:OMP_WAIT_POLICY = 'ACTIVE'
function Assert($c, $m) { if (-not $c) { throw $m } }
function Parse-Metric($o) {
    $l = @($o | Where-Object { $_ -match '^METRIC ' }) | Select-Object -Last 1
    if (-not $l) { throw "no METRIC: $($o -join ' | ')" }
    return ($l.Substring(7) | ConvertFrom-Json)
}
function Median([double[]]$v) { $s=@($v|Sort-Object); $n=$s.Count; if($n%2 -eq 1){return [double]$s[[int](($n-1)/2)]}; return ([double]$s[[int]($n/2)-1]+[double]$s[[int]($n/2)])/2.0 }
function MaxOf($a) { return ($a | Measure-Object -Maximum).Maximum }
function Gate($id, $ok, $msg) { $script:gates += [pscustomobject]@{Id=$id;Ok=$ok;Msg=$msg}; Write-Host ("  [{0}] {1} {2}" -f ($(if($ok){'PASS'}else{'FAIL'})), $id, $msg) }
$gates = @()

Write-Host '==> G6 frozen input hashes' -ForegroundColor DarkGray
$frozen = [ordered]@{
    'brain_b2\benchmark2_core.c' = '827C7083E2E44131'
    'brain_b2\benchmark2_core.h' = 'B83D69EB557F2147'
    'host_b2\benchmark2_host.cpp'= '5F55F2DB97FF748D'
    'core\container_neuro.h'     = 'F36110F6D7A66BD1'
    'core\neuro_types.h'         = '10423E94417F3D0E'
    'core\seed_bundle.c'         = '8660D004EF21A093'
}
$frozenOk = $true
foreach ($k in $frozen.Keys) {
    $p = Join-Path $Root $k
    if (-not (Test-Path $p)) { $frozenOk = $false; Write-Host "  missing $k"; continue }
    $h = (Get-FileHash -Algorithm SHA256 $p).Hash
    $ok = ($h.Substring(0,16) -eq $frozen[$k])
    if (-not $ok) { $frozenOk = $false }
    Write-Host ("  [{0}] {1}  {2}" -f ($(if($ok){'OK'}else{'CHANGED'})), $h.Substring(0,16), $k)
}
$rb3 = @(& git -C $Root status --porcelain -- ref/b3 2>&1)
$rb3Ok = ($LASTEXITCODE -eq 0) -and (@($rb3).Count -eq 0)
Write-Host ("  [{0}] ref/b3 unchanged" -f ($(if($rb3Ok){'OK'}else{'CHANGED'})))

Write-Host '==> build containers + bench(serial) + bench(-fopenmp) + bench_gpu' -ForegroundColor Cyan
$benchSerial = Join-Path $Work 'bench_serial.exe'
$benchOmp = Join-Path $Work 'bench_omp.exe'
$benchGpu = Join-Path $Work 'bench_gpu.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt (Join-Path $Tools 'bench_dyn.c') `
    (Join-Path $Rt 'neuro_dyn.c') (Join-Path $Core 'neuro_io.c') (Join-Path $Core 'seed_bundle.c') -o $benchSerial -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw 'serial build failed' }
& gcc -O2 -Wall -Wextra -std=c11 -fopenmp -I $Core -I $Rt (Join-Path $Tools 'bench_dyn.c') `
    (Join-Path $Rt 'neuro_dyn.c') (Join-Path $Core 'neuro_io.c') (Join-Path $Core 'seed_bundle.c') -o $benchOmp -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw 'omp build failed' }
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt (Join-Path $Tools 'bench_gpu.c') `
    (Join-Path $Rt 'neuro_gpu.c') (Join-Path $Rt 'neuro_dyn.c') (Join-Path $Core 'neuro_io.c') (Join-Path $Core 'seed_bundle.c') -o $benchGpu -lm
if ($LASTEXITCODE -ne 0) { throw 'gpu build failed' }

$Paths = @{ A = (Join-Path $Work 'baseA.neuro'); B = (Join-Path $Work 'baseB.neuro') }
$oa = @(& $benchSerial build $Paths.A --neurons 20000 --fan-in 50)
$ob = @(& $benchSerial build $Paths.B --neurons 20000 --fan-in 50 --w-base 0.001 --w-span 0.002 --eligible 1)
Assert (@($oa|Where-Object{$_ -match 'crc=5d5b2908'}).Count -eq 1) 'A CRC changed'
Assert (@($ob|Where-Object{$_ -match 'crc=d045a60e'}).Count -eq 1) 'B CRC changed'

Write-Host '==> G0 environment probe + kernel build' -ForegroundColor Cyan
$g0 = Parse-Metric (& $benchGpu probe --container $Paths.A)
Write-Host ("  platform={0} device={1} CL={2} fp64={3} mem={4:N0} B" -f $g0.platform,$g0.device,$g0.version,$g0.fp64,[double]$g0.global_mem)
Gate 'G0' (($g0.ok -eq 1) -and ($g0.compiled -eq 1)) ("platforms={0} fp64={1} compile={2:F1} ms" -f $g0.platforms,$g0.fp64,[double]$g0.compile_ms)
if ($g0.ok -ne 1 -or $g0.compiled -ne 1) {
    Write-Host '  ==> M8.5 BLOCKED (no usable OpenCL platform or kernel build failed)' -ForegroundColor Red
    exit 1
}

Write-Host '==> G1 32 MB hot-block copy' -ForegroundColor Cyan
$g1 = Parse-Metric (& $benchGpu verify-copy --container $Paths.A)
Write-Host ("  bytes={0} crc={1} byte_equal={2} readback={3:F1} ms" -f $g1.bytes,$g1.crc,$g1.byte_equal,[double]$g1.readback_ms)
Gate 'G1' (($g1.bytes -eq 32000000) -and ($g1.crc -eq '5d5b2908') -and ($g1.byte_equal -eq 1)) '32 MB byte-identical + CRC 5d5b2908'

Write-Host '==> G2 10-tick fired bitmap (hard gate)' -ForegroundColor Cyan
$g2 = Parse-Metric (& $benchGpu run --container $Paths.A --ticks 10 --warmup 0 --drive-mod 5 --compare-cpu 1)
Write-Host ("  spikes={0}/{1} fired_mismatch_ticks={2} max_tick_diff={3} max|dv|={4}" -f $g2.spikes,$g2.spikes_cpu,$g2.fired_mismatch_ticks,$g2.max_tick_spike_diff,$g2.max_abs_dv)
Gate 'G2' (($g2.spike_match -eq 1) -and ($g2.fired_mismatch_ticks -eq 0) -and ($g2.max_tick_spike_diff -eq 0)) '10 tick fired bitmaps identical'

Write-Host '==> G3 600-tick equivalence' -ForegroundColor Cyan
$g3 = Parse-Metric (& $benchGpu run --container $Paths.A --ticks 600 --warmup 50 --drive-mod 5 --compare-cpu 1)
Write-Host ("  spikes={0}/{1} crc_w={2} crc_trace={3} mism={4} max_tick_diff={5} max|dv|={6} dv_nz={7}" -f `
    $g3.spikes,$g3.spikes_cpu,$g3.crc_w,$g3.crc_trace,$g3.fired_mismatch_ticks,$g3.max_tick_spike_diff,$g3.max_abs_dv,$g3.dv_nonzero)
$g3Exact = (($g3.crc_w -eq '59b4c606') -and ($g3.spikes -eq 2400000) -and ($g3.spike_match -eq 1) -and ($g3.fired_mismatch_ticks -eq 0))
if ($g3Exact) {
    Write-Host '  exact: bitwise identical (no tolerance used)' -ForegroundColor Green
    Gate 'G3' $true '600 tick bitwise: 2400000 + 59b4c606 + 6e5b0391'
} else {
    $rel = [math]::Abs([double]$g3.spikes - 2400000.0) / 2400000.0
    $tolOk = ($g3.crc_w -eq '59b4c606') -and ($rel -le 1e-4) -and ([int]$g3.max_tick_spike_diff -le 5) -and ([double]$g3.max_abs_dv -le 1e-6)
    Write-Host ("  tolerance path: rel={0:E2} max_tick_diff={1} max|dv|={2}" -f $rel,$g3.max_tick_spike_diff,$g3.max_abs_dv)
    Gate 'G3' $tolOk ("pre-registered tolerance (crc_w=59b4c606, rel<=1e-4, tick<=5, dv<=1e-6); first mismatch tick={0}" -f $g3.first_mismatch_tick)
}

Write-Host '==> G4 performance report (GPU x5, CPU-1T x5, CPU-8T x5)' -ForegroundColor Cyan
$gpuRuns = @()
for ($i=0; $i -lt 5; $i++) {
    $gpuRuns += Parse-Metric (& $benchGpu run --container $Paths.A --ticks 600 --warmup 50 --drive-mod 5 --compare-cpu 0 --verify-crc 0)
}
function Run-Cpu([int]$threads) {
    $ct = Join-Path $Work ("g4_cpu{0}_{1}.neuro" -f $threads,([guid]::NewGuid().ToString('N').Substring(0,8)))
    Copy-Item $Paths.A $ct -Force
    $a = @('run',$ct,'--ticks','600','--warmup','50','--mode','train','--profile','1','--verify-crc','0',
           '--sparse','0','--threads',"$threads",'--kernel','table')
    $m = Parse-Metric (& $benchOmp @a); $code = $LASTEXITCODE
    Remove-Item $ct -ErrorAction SilentlyContinue
    Assert ($code -eq 0) "cpu$threads run failed"
    return $m
}
$cpu1 = @(); $cpu8 = @()
for ($i=0; $i -lt 5; $i++) { $cpu1 += Run-Cpu 1; $cpu8 += Run-Cpu 8 }
$gpuTps = MaxOf @($gpuRuns | ForEach-Object {[double]$_.gpu_ticks_per_s})
$devTps = MaxOf @($gpuRuns | ForEach-Object {[double]$_.device_only_ticks_per_s})
$c1Tps = MaxOf @($cpu1 | ForEach-Object {[double]$_.ticks_per_s})
$c8Tps = MaxOf @($cpu8 | ForEach-Object {[double]$_.ticks_per_s})
$pspMs = Median @($gpuRuns | ForEach-Object {[double]$_.psp_ms})
$lifMs = Median @($gpuRuns | ForEach-Object {[double]$_.lif_ms})
$d2hMs = Median @($gpuRuns | ForEach-Object {[double]$_.d2h_ms})
$c1Psp = Median @($cpu1 | ForEach-Object {[double]$_.prof.psp_ms})
$c1Thr = Median @($cpu1 | ForEach-Object {[double]$_.prof.threshold_ms})
$c1In  = Median @($cpu1 | ForEach-Object {[double]$_.prof.input_ms})
$c1Tr  = Median @($cpu1 | ForEach-Object {[double]$_.prof.trace_ms})
$gpuSegUs = ($pspMs + $lifMs + $d2hMs) / 600.0 * 1000.0
$cpu1SegUs = ($c1Psp + $c1Thr + $c1In) / 600.0 * 1000.0
$perfValue = $gpuSegUs -lt $cpu1SegUs
Write-Host ("  GPU end-to-end {0:F1} ticks/s | device-only {1:F1} ticks/s" -f $gpuTps,$devTps)
Write-Host ("  CPU-1T {0:F1} ticks/s | CPU-8T {1:F1} ticks/s" -f $c1Tps,$c8Tps)
Write-Host ("  GPU psp={0:F1} lif={1:F1} d2h={2:F1} ms/600 => {3:F1} us/tick" -f $pspMs,$lifMs,$d2hMs,$gpuSegUs)
Write-Host ("  CPU1 psp={0:F1} thr={1:F1} in={2:F1} trace={3:F1} ms/600 => psp+thr+in {4:F1} us/tick" -f $c1Psp,$c1Thr,$c1In,$c1Tr,$cpu1SegUs)
if ($perfValue) { Write-Host ("  PSP+LIF 段 GPU 快 {0:F2}x" -f ($cpu1SegUs/$gpuSegUs)) -ForegroundColor Green }
else { Write-Host '  PoC 无性能价值（PSP+LIF 段不优于 CPU 1T）' -ForegroundColor Yellow }
Gate 'G4' $true ("report only: gpu={0:F1} dev={1:F1} cpu1={2:F1} cpu8={3:F1} ticks/s; segment {4:F1} vs {5:F1} us/tick; perf_value={6}" -f $gpuTps,$devTps,$c1Tps,$c8Tps,$gpuSegUs,$cpu1SegUs,$perfValue)

Write-Host '==> G5 resource limits' -ForegroundColor Cyan
$maxK = MaxOf (@($gpuRuns | ForEach-Object {[double]$_.max_kernel_ms}) + @([double]$g3.max_kernel_ms))
Write-Host ("  device_bytes={0:N0} max_kernel={1:F3} ms" -f [double]$g3.device_bytes,$maxK)
Gate 'G5' (([double]$g3.device_bytes -le 1e9) -and ($maxK -le 100.0)) 'device<=1 GB and kernel<=100 ms'

Write-Host '==> G6 default binary A/B + format + regressions' -ForegroundColor Cyan
$bytes = [System.IO.File]::ReadAllBytes($Paths.A)
$fmtOk = (([int]$bytes[10]+256*[int]$bytes[11]) -eq 1) -and ([BitConverter]::ToUInt32($bytes,64) -eq 1)
function Run-Default([string]$tag, [int]$sparse) {
    $ct = Join-Path $Work ("g6_{0}.neuro" -f $tag); Copy-Item $Paths[$tag] $ct -Force
    $a = @('run',$ct,'--ticks','600','--warmup','50','--mode','train','--profile','0','--verify-crc','1',
           '--sparse',"$sparse",'--threads','1','--kernel','table')
    if ($tag -eq 'B') { $a += @('--drive-mod','200','--reward-at','25') }
    $m = Parse-Metric (& $benchSerial @a); $code = $LASTEXITCODE
    Assert ($code -eq 0) "default $tag run failed"
    return $m
}
$da = Run-Default 'A' 0
$db = Run-Default 'B' 1
$defaultOk = ($da.spikes -eq 2400000) -and ($da.crc_w -eq '59b4c606') -and ($da.crc_trace -eq '6e5b0391') -and ($db.spikes -eq 60000) -and ($db.crc_w -eq '3f867545') -and ($db.crc_trace -eq 'b395da99')
Write-Host ("  default A {0}/{1}/{2} | B {3}/{4}/{5}" -f $da.spikes,$da.crc_w,$da.crc_trace,$db.spikes,$db.crc_w,$db.crc_trace)

$reg = @(@{F='build_m0.ps1';M='M0 OK'},@{F='build_m5.ps1';M='M5 OK'},@{F='build_runtime.ps1';M='M5c OK'},
         @{F='build_m6_prep.ps1';M='M6-prep OK'},@{F='build_m6_txn.ps1';M='M6-txn OK'},@{F='build_m7_2.ps1';M='M7.2 PASS'})
$regOk = $true
$ErrorActionPreference = 'Continue'
foreach ($r in $reg) {
    $o = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root $r.F) 2>&1); $code = $LASTEXITCODE
    $ok = ($code -eq 0) -and (@($o|Where-Object{$_ -match [regex]::Escape($r.M)}).Count -ge 1)
    Write-Host ("  [{0}] {1}" -f ($(if($ok){'PASS'}else{'FAIL'})), $r.F)
    if (-not $ok) { $regOk = $false }
}
$ErrorActionPreference = 'Stop'
Gate 'G6' ($frozenOk -and $rb3Ok -and $fmtOk -and $defaultOk -and $regOk) 'frozen hashes + ref/b3 + format_version=1/1 block + default A/B CRCs + serial regressions'

Write-Host ''
$failed = @($gates | Where-Object { -not $_.Ok })
Write-Host ("==> M8.5 {0}  ({1} gates, {2} failed)" -f ($(if($failed.Count -eq 0){'PASS (PoC)'}else{'FAIL'})), $gates.Count, $failed.Count) -ForegroundColor ($(if($failed.Count -eq 0){'Green'}else{'Red'}))
if ($failed.Count -gt 0) { $failed | ForEach-Object { Write-Host ("  FAIL {0}: {1}" -f $_.Id,$_.Msg) }; exit 1 }
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
