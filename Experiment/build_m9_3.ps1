# M9.3 build + acceptance: compressed blocks are rejected; hot block stays zero-copy.
# Usage: powershell -ExecutionPolicy Bypass -File build_m9_3.ps1
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m93_" + $PID)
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

Write-Host '==> build m9_3' -ForegroundColor Cyan
$exe = Join-Path $Work 'm9_3.exe'
& gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'm9_3.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$exe,'-lm')
Assert ($LASTEXITCODE -eq 0) 'gcc failed'

Write-Host '==> F1-F5' -ForegroundColor Cyan
$out = @(& $exe $Work 2>&1 | ForEach-Object { "$_" })
$out | ForEach-Object { Write-Host "  $_" }
Assert ($LASTEXITCODE -eq 0) 'm9_3 failed'
Assert (@($out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' }).Count -eq 1) `
    'm9_3 did not report CHECKS n FAIL 0'

Write-Host '==> F6 regression (M9.5 chain: M9.2/M9.1/M7.4/M7.3 + earlier)' -ForegroundColor Cyan
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m9_5.ps1')
Assert ($LASTEXITCODE -eq 0) 'build_m9_5.ps1 failed'

Write-Host ''
Write-Host '==> M9.3 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
