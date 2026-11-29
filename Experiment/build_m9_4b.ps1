# M9.4b: 1e6-tick soak + 1M-synapse probe (24h not in scope).
# Usage: powershell -ExecutionPolicy Bypass -File build_m9_4b.ps1
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m94b_" + $PID)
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

Write-Host '==> build tools' -ForegroundColor Cyan
$m94 = Join-Path $Work 'm9_4.exe'
$bd  = Join-Path $Work 'bench_dyn.exe'
$common = @((Join-Path $Rt 'neuro_dyn.c'), (Join-Path $Core 'neuro_io.c'),
            (Join-Path $Core 'seed_bundle.c'), (Join-Path $Core 'config_digest.c'))
$a1 = @('-O2','-std=c11','-I',$Core,'-I',$Rt,(Join-Path $Tools 'm9_4.c')) + $common + @('-o',$m94,'-lm')
& gcc $a1
Assert ($LASTEXITCODE -eq 0) 'gcc m9_4 failed'
$a2 = @('-O2','-std=c11','-I',$Core,'-I',$Rt,(Join-Path $Tools 'bench_dyn.c')) + $common + @('-o',$bd,'-lm')
& gcc $a2
Assert ($LASTEXITCODE -eq 0) 'gcc bench_dyn failed'

# ---------------- A: 1e6 ticks ----------------
$ca = Join-Path $Work 'a.neuro'
Write-Host '==> A container 1024x4' -ForegroundColor Cyan
& $bd build $ca --neurons 1024 --fan-in 4 | Select-Object -Last 1

Write-Host '==> A run 1 (1,000,000 ticks)' -ForegroundColor Cyan
$o1 = @(& $m94 run $ca --ticks 1000000 --windows 20 --warmup 1000 2>&1 | ForEach-Object { "$_" })
$c1 = $LASTEXITCODE
$o1 | Where-Object { $_ -match '^METRIC ' } | ForEach-Object { Write-Host "  $_" }
Assert ($c1 -eq 0) 'A run 1 failed'

Write-Host '==> A run 2 (determinism)' -ForegroundColor Cyan
$o2 = @(& $m94 run $ca --ticks 1000000 --windows 20 --warmup 1000 2>&1 | ForEach-Object { "$_" })
$c2 = $LASTEXITCODE
Assert ($c2 -eq 0) 'A run 2 failed'

$m1 = ($o1 | Where-Object { $_ -match '^METRIC ' } | Select-Object -First 1).Substring(7) | ConvertFrom-Json
$m2 = ($o2 | Where-Object { $_ -match '^METRIC ' } | Select-Object -First 1).Substring(7) | ConvertFrom-Json
Assert ($m1.crc_w -eq $m2.crc_w) 'A crc_w differs'
Assert ($m1.crc_trace -eq $m2.crc_trace) 'A crc_trace differs'
Assert ($m1.spikes -eq $m2.spikes) 'A spikes differ'
for ($i = 0; $i -lt $m1.spk_per_window.Count; $i++) {
    Assert ($m1.spk_per_window[$i] -eq $m2.spk_per_window[$i]) 'A per-window spikes differ'
}
Write-Host ('  S5 A: crc_w={0} crc_trace={1} spikes={2}' -f $m1.crc_w, $m1.crc_trace, $m1.spikes)

# ---------------- B: 1M synapses ----------------
$cb = Join-Path $Work 'b.neuro'
Write-Host '==> B container 20000x50 (1M synapses)' -ForegroundColor Cyan
& $bd build $cb --neurons 20000 --fan-in 50 | Select-Object -Last 1

Write-Host '==> B run (20,000 ticks)' -ForegroundColor Cyan
$o3 = @(& $m94 run $cb --ticks 20000 --windows 10 --warmup 1000 2>&1 | ForEach-Object { "$_" })
$c3 = $LASTEXITCODE
$o3 | Where-Object { $_ -match '^METRIC ' } | ForEach-Object { Write-Host "  $_" }
Assert ($c3 -eq 0) 'B run failed'

Write-Host '==> S6 regression (M9.4 chain)' -ForegroundColor Cyan
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m9_4.ps1')
Assert ($LASTEXITCODE -eq 0) 'build_m9_4.ps1 failed'

Write-Host ''
Write-Host '==> M9.4b PASS (1e6 tick; 24h not run)' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
