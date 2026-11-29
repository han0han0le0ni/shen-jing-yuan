# M8.4c build + acceptance: protocol correction only (7 reps, same-session serial control).
# Performance thresholds are unchanged from M8.4b; M8.4 original U1/U2 stay FAILED.
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot; $Core = Join-Path $Root 'core'; $Rt = Join-Path $Root 'runtime'; $Tools = Join-Path $Root 'tools'
$Work = Join-Path $env:TEMP ("neuro_m84c_" + $PID); New-Item -ItemType Directory -Force -Path $Work | Out-Null
$env:OMP_WAIT_POLICY = 'ACTIVE'
function Assert($c, $m) { if (-not $c) { throw $m } }
function Parse-Metric($o) {
    $l = @($o | Where-Object { $_ -match '^METRIC ' }) | Select-Object -Last 1
    if (-not $l) { throw "no METRIC: $($o -join ' | ')" }
    return ($l.Substring(7) | ConvertFrom-Json)
}
function Median([double[]]$v) { $s=@($v|Sort-Object); $n=$s.Count; if($n%2 -eq 1){return [double]$s[[int](($n-1)/2)]}; return ([double]$s[[int]($n/2)-1]+[double]$s[[int]($n/2)])/2.0 }
function MaxOf($a) { return ($a | Measure-Object -Maximum).Maximum }
function Run-One([string]$tag,[string]$mode,[int]$sparse,[int]$threads,[string]$exe='omp',[string]$suffix='') {
    $ct = Join-Path $Work ("$tag`_$mode`_$threads$suffix.neuro"); Copy-Item $Paths[$tag] $ct -Force
    $nt = if ($mode -eq 'infer') { '20000' } else { '600' }
    $a = @('run',$ct,'--ticks',$nt,'--warmup','50','--mode',$mode,'--profile','1','--verify-crc','1',
           '--sparse',"$sparse",'--threads',"$threads",'--kernel','table')
    if ($tag -eq 'B') { $a += @('--drive-mod','200','--reward-at','25') }
    $bin = if ($exe -eq 'serial') { $benchSerial } else { $bench }
    $m = Parse-Metric (& $bin @a); Assert ($LASTEXITCODE -eq 0) "run failed($tag/$mode/$threads/$exe)"; return $m
}

Write-Host '==> build containers + bench(-fopenmp) + bench(serial control)' -ForegroundColor Cyan
$bench = Join-Path $Work 'bench_omp.exe'
$benchSerial = Join-Path $Work 'bench_serial.exe'
& gcc -O2 -Wall -Wextra -std=c11 -fopenmp -I $Core -I $Rt (Join-Path $Tools 'bench_dyn.c') `
    (Join-Path $Rt 'neuro_dyn.c') (Join-Path $Core 'neuro_io.c') (Join-Path $Core 'seed_bundle.c') -o $bench -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw 'omp build failed' }
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt (Join-Path $Tools 'bench_dyn.c') `
    (Join-Path $Rt 'neuro_dyn.c') (Join-Path $Core 'neuro_io.c') (Join-Path $Core 'seed_bundle.c') -o $benchSerial -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw 'serial build failed' }
$Paths = @{ A = (Join-Path $Work 'baseA.neuro'); B = (Join-Path $Work 'baseB.neuro') }
$oa = @(& $bench build $Paths.A --neurons 20000 --fan-in 50); $ob = @(& $bench build $Paths.B --neurons 20000 --fan-in 50 --w-base 0.001 --w-span 0.002 --eligible 1)
Assert (@($oa|Where-Object{$_ -match 'crc=5d5b2908'}).Count -eq 1) 'A CRC changed'
Assert (@($ob|Where-Object{$_ -match 'crc=d045a60e'}).Count -eq 1) 'B CRC changed'

$gates = @()
function Gate($id, $ok, $msg) { $script:gates += [pscustomobject]@{Id=$id;Ok=$ok;Msg=$msg}; Write-Host ("  [{0}] {1} {2}" -f ($(if($ok){'PASS'}else{'FAIL'})), $id, $msg) }

foreach ($cfg in @(
    @{Name='A';Tag='A';Mode='train';Sparse=0},
    @{Name='B';Tag='B';Mode='train';Sparse=1})) {
    Write-Host ("==> {0} {1}: threads 1 vs 8 x7 + serial control x5" -f $cfg.Name,$cfg.Mode) -ForegroundColor Cyan
    $one=@(); $eight=@()
    for ($i=0;$i -lt 7;$i++) {
        $s1 = Run-One $cfg.Tag $cfg.Mode $cfg.Sparse 1
        $s8 = Run-One $cfg.Tag $cfg.Mode $cfg.Sparse 8
        $one += $s1; $eight += $s8
        Assert ($s1.spikes -eq $s8.spikes -and $s1.crc_w -eq $s8.crc_w -and $s1.crc_trace -eq $s8.crc_trace) "U3 differ ($($cfg.Name) #$i)"
    }
    $ser=@()
    for ($i=0;$i -lt 5;$i++) { $ser += Run-One $cfg.Tag $cfg.Mode $cfg.Sparse 1 'serial' '_ser' }
    Assert (@($ser|Where-Object{ $_.spikes -ne $one[0].spikes -or $_.crc_w -ne $one[0].crc_w -or $_.crc_trace -ne $one[0].crc_trace }).Count -eq 0) "U4' bitwise differ ($($cfg.Name))"

    $t1 = @($one|ForEach-Object{[double]$_.ticks_per_s}); $t8 = @($eight|ForEach-Object{[double]$_.ticks_per_s})
    $ts = @($ser|ForEach-Object{[double]$_.ticks_per_s})
    $m1 = Median $t1; $m8 = Median $t8; $x1 = MaxOf $t1; $x8 = MaxOf $t8; $xs = MaxOf $ts
    $d1 = [math]::Abs($x1-$m1)/$m1; $d8 = [math]::Abs($x8-$m8)/$m8
    $ratio = $x8/$x1
    $u4 = [math]::Abs($x1-$xs)/$xs
    $tr1 = @($one|ForEach-Object{[double]$_.prof.trace_ms}); $tr8 = @($eight|ForEach-Object{[double]$_.prof.trace_ms})
    $trRatio = (Median $tr1)/(Median $tr8)
    Write-Host ("  threads1 max={0:F1} med={1:F1} |max-med|={2:P1}; threads8 max={3:F1} med={4:F1} |max-med|={5:P1}; ratio={6:F2}x" -f $x1,$m1,$d1,$x8,$m8,$d8,$ratio)
    Write-Host ("  serial   max={0:F1} med={1:F1}; U4' |t1-serial|={2:P1}" -f $xs,(Median $ts),$u4)
    Write-Host ("  spikes={0} crc_w={1} crc_trace={2} (bitwise equal incl. serial)" -f $one[0].spikes,$one[0].crc_w,$one[0].crc_trace)
    Write-Host ("  prof t1 psp={0:F1} trace={1:F1} thr={2:F1} ms | t8 psp={3:F1} trace={4:F1} thr={5:F1} ms | trace ratio={6:F2}x" -f `
        [double]$one[0].prof.psp_ms,[double]$one[0].prof.trace_ms,[double]$one[0].prof.threshold_ms, `
        [double]$eight[0].prof.psp_ms,[double]$eight[0].prof.trace_ms,[double]$eight[0].prof.threshold_ms,$trRatio)
    if ($cfg.Name -eq 'A') { Gate "U1'" ($ratio -ge 1.5) ("A dense speedup {0:F2}x (need 1.5x; M8.4 3.0x stayed FAIL)" -f $ratio) }
    else { Gate "U2'" (($ratio -ge 0.95) -and ($trRatio -ge 1.25)) ("B sparse ratio {0:F2}x (need >=0.95x) + trace {1:F2}x (need >=1.25x); M8.4 2.0x stayed FAIL" -f $ratio,$trRatio) }
    Gate ('U3-'+$cfg.Name) $true '7/7 pairs bitwise equal'
    Gate ('U4-'+$cfg.Name) ($u4 -le 0.05) ("threads=1 {0:F1} vs same-session serial {1:F1} = {2:P1} (need <=5%)" -f $x1,$xs,$u4)
    Gate ('U5-'+$cfg.Name) (($d1 -le 0.10) -and ($d8 -le 0.10)) ("7 runs |max-median| {0:P1}/{1:P1}" -f $d1,$d8)
}

# A infer bitwise (U3 coverage)
$ai1 = Run-One 'A' 'infer' 0 1; $ai8 = Run-One 'A' 'infer' 0 8
Assert ($ai1.spikes -eq $ai8.spikes -and $ai1.crc_w -eq $ai8.crc_w -and $ai1.crc_trace -eq $ai8.crc_trace) 'U3: A infer differs'
Gate 'U3-A-infer' $true 'A infer bitwise equal'

# U7
$bytes = [System.IO.File]::ReadAllBytes($Paths.B)
Assert (([int]$bytes[10]+256*[int]$bytes[11]) -eq 1) 'format_version != 1'
Assert ([BitConverter]::ToUInt32($bytes,64) -eq 1) 'block_count != 1'
$h0 = (Get-FileHash -Algorithm SHA256 $Paths.B).Hash
$ro = Run-One 'B' 'infer' 1 8
Assert ((Get-FileHash -Algorithm SHA256 (Join-Path $Work 'B_infer_8.neuro')).Hash -eq $h0) 'infer modified container'
Gate 'U7' $true 'format_version=1 / block_count=1 / read-only unchanged'

# U6 regressions use serial builds (no -fopenmp)
Write-Host '==> U6 serial-build regression' -ForegroundColor Cyan
$reg = @(@{F='build_m0.ps1';M='M0 OK'},@{F='build_m5.ps1';M='M5 OK'},@{F='build_runtime.ps1';M='M5c OK'},
         @{F='build_m6_prep.ps1';M='M6-prep OK'},@{F='build_m6_txn.ps1';M='M6-txn OK'},@{F='build_m7_2.ps1';M='M7.2 PASS'})
$regOk = $true
$ErrorActionPreference = 'Continue'
foreach ($r in $reg) {
    $o = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root $r.F) 2>&1); $code = $LASTEXITCODE
    $ok = ($code -eq 0) -and (@($o|Where-Object{$_ -match $r.M}).Count -ge 1)
    Write-Host ("  [{0}] {1}" -f ($(if($ok){'PASS'}else{'FAIL'})), $r.F)
    if (-not $ok) { $regOk = $false }
}
Gate 'U6' $regOk 'serial-build regressions'

Write-Host ''
$failed = @($gates | Where-Object { -not $_.Ok })
Write-Host ("==> M8.4c {0}  ({1} gates, {2} failed)  [M8.4 original U1/U2 remain FAILED]" -f ($(if($failed.Count -eq 0){'PASS'}else{'FAIL'})), $gates.Count, $failed.Count) -ForegroundColor ($(if($failed.Count -eq 0){'Green'}else{'Red'}))
if ($failed.Count -gt 0) { $failed | ForEach-Object { Write-Host ("  FAIL {0}: {1}" -f $_.Id,$_.Msg) }; exit 1 }
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
