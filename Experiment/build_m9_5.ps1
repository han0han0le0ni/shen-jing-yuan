# M9.5 build + acceptance: health v2 stats (G1-G6).
# Usage: powershell -ExecutionPolicy Bypass -File build_m9_5.ps1
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m95_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }
function Assert($cond, $msg) { if (-not $cond) { throw $msg } }
function Invoke-Gcc([string[]]$GccArgs) {
    & gcc @GccArgs
    if ($LASTEXITCODE -ne 0) { throw "gcc failed ($LASTEXITCODE)" }
}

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

Write-Host '==> build m9_5' -ForegroundColor Cyan
$exe = Join-Path $Work 'm9_5.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'm9_5.c'),
    (Join-Path $Rt 'neuro_health.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$exe,'-lm')

Write-Host '==> G1-G4' -ForegroundColor Cyan
$out = @(& $exe $Work 2>&1 | ForEach-Object { "$_" })
$out | ForEach-Object { Write-Host "  $_" }
Assert ($LASTEXITCODE -eq 0) 'm9_5 failed'
Assert (@($out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' }).Count -eq 1) `
    'm9_5 did not report CHECKS n FAIL 0'

Write-Host '==> build neuro_run' -ForegroundColor Cyan
$nr = Join-Path $Work 'neuro_run.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'neuro_run.c'),
    (Join-Path $Rt 'neuro_b3.c'),
    (Join-Path $Rt 'neuro_mem.c'),
    (Join-Path $Rt 'neuro_decode.c'),
    (Join-Path $Rt 'neuro_sleep.c'),
    (Join-Path $Rt 'neuro_prim.c'),
    (Join-Path $Rt 'neuro_b3_state.c'),
    (Join-Path $Rt 'neuro_health.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$nr,'-lm')

$small = Join-Path $Work 'small.neuro'
$health = Join-Path $Work 'health.jsonl'
Write-Host '==> neuro_run stats (v2 lines)' -ForegroundColor Cyan
$line1 = (& $nr stats $small --health $health | Select-Object -Last 1)
$line2 = (& $nr stats $small --health $health | Select-Object -Last 1)
Write-Host "  $line1"
Write-Host "  $line2"
$j1 = $line1 | ConvertFrom-Json
$j2 = $line2 | ConvertFrom-Json
Assert ($j1.schema -eq 'neuro.health.v2' -and $j2.schema -eq 'neuro.health.v2') 'v2 schema'
Assert ($j1.seq -eq 4 -and $j2.seq -eq 5) 'v2 seq continues after 3 lines'
Assert ($j1.synapses -eq 1000 -and $j1.readonly -eq $true) 'v2 fields'
Assert ($j1.w_mean -eq $j2.w_mean -and $j1.w_sd -eq $j2.w_sd) 'v2 deterministic'

Write-Host '==> G5 regression (M7.4 + M9.2 chain)' -ForegroundColor Cyan
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m7_4.ps1')
Assert ($LASTEXITCODE -eq 0) 'build_m7_4.ps1 failed'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m9_2.ps1')
Assert ($LASTEXITCODE -eq 0) 'build_m9_2.ps1 failed'

Write-Host ''
Write-Host '==> M9.5 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
