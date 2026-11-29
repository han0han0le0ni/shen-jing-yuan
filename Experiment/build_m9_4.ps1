# M9.4 short-window soak rehearsal: 100k ticks, RSS/FD/throughput.
# Usage: powershell -ExecutionPolicy Bypass -File build_m9_4.ps1
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m94_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }
function Assert($cond, $msg) { if (-not $cond) { throw $msg } }

$frozen = [ordered]@{
    'brain_b2\benchmark2_core.c' = '827C7083E2E44131'
    'brain_b2\benchmark2_core.h' = 'B83D69EB557F2147'
    'host_b2\benchmark2_host.cpp'= '5F55F2DB97FF748D'
    'core\container_neuro.h'     = 'F36110F6D7A66BD1'
    'core\neuro_types.h'         = '10423E94417F3D0E'
    'core\seed_bundle.c'         = '8660D004EF21A093'
}
foreach ($k in $frozen.Keys) {
    $h = (Get-FileHash -Algorithm SHA256 (Join-Path $Root $k)).Hash
    Assert ($h.Substring(0,16) -eq $frozen[$k]) "frozen hash changed: $k"
}

Write-Host '==> build m9_4 + bench_dyn' -ForegroundColor Cyan
$m94 = Join-Path $Work 'm9_4.exe'
$bd  = Join-Path $Work 'bench_dyn.exe'
$common = @((Join-Path $Rt 'neuro_dyn.c'), (Join-Path $Core 'neuro_io.c'),
            (Join-Path $Core 'seed_bundle.c'), (Join-Path $Core 'config_digest.c'))
$a1 = @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
        (Join-Path $Tools 'm9_4.c')) + $common + @('-o',$m94,'-lm')
& gcc $a1
Assert ($LASTEXITCODE -eq 0) 'gcc m9_4 failed'
$a2 = @('-O2','-std=c11','-I',$Core,'-I',$Rt,
        (Join-Path $Tools 'bench_dyn.c')) + $common + @('-o',$bd,'-lm')
& gcc $a2
Assert ($LASTEXITCODE -eq 0) 'gcc bench_dyn failed'

$ct = Join-Path $Work 'soak.neuro'
Write-Host '==> build soak container (1024 neurons x 4)' -ForegroundColor Cyan
$b = (& $bd build $ct --neurons 1024 --fan-in 4 2>&1 | Select-Object -Last 1)
Write-Host "  $b"

Write-Host '==> run 1' -ForegroundColor Cyan
$o1 = @(& $m94 run $ct --ticks 100000 --windows 10 --warmup 1000 2>&1 | ForEach-Object { "$_" })
$o1 | ForEach-Object { Write-Host "  $_" }
Assert ($LASTEXITCODE -eq 0) 'run 1 failed'

Write-Host '==> run 2 (determinism)' -ForegroundColor Cyan
$o2 = @(& $m94 run $ct --ticks 100000 --windows 10 --warmup 1000 2>&1 | ForEach-Object { "$_" })
$c2 = $LASTEXITCODE
$o2 | Where-Object { $_ -match '^CHECKS' } | ForEach-Object { Write-Host "  $_" }
Assert ($c2 -eq 0) 'run 2 failed'

$m1 = ($o1 | Where-Object { $_ -match '^METRIC ' } | Select-Object -First 1).Substring(7) | ConvertFrom-Json
$m2 = ($o2 | Where-Object { $_ -match '^METRIC ' } | Select-Object -First 1).Substring(7) | ConvertFrom-Json
Assert ($m1.crc_w -eq $m2.crc_w) 'crc_w differs between runs'
Assert ($m1.crc_trace -eq $m2.crc_trace) 'crc_trace differs between runs'
Assert ($m1.spikes -eq $m2.spikes) 'spikes differ between runs'
$same = $true
for ($i = 0; $i -lt $m1.spk_per_window.Count; $i++) {
    if ($m1.spk_per_window[$i] -ne $m2.spk_per_window[$i]) { $same = $false }
}
Assert $same 'per-window spikes differ'
Write-Host ('  S5 deterministic: crc_w={0} crc_trace={1} spikes={2}' -f $m1.crc_w, $m1.crc_trace, $m1.spikes)

Write-Host '==> S6 regression (M9.3 chain)' -ForegroundColor Cyan
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m9_3.ps1')
Assert ($LASTEXITCODE -eq 0) 'build_m9_3.ps1 failed'

Write-Host ''
Write-Host '==> M9.4 rehearsal PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
