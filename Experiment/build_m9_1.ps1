# M9.1 build + acceptance: crash injection between checkpoint renames (D1-D7).
# Usage: powershell -ExecutionPolicy Bypass -File build_m9_1.ps1
# Pre-registration: audit/m9_1_prereg_2026-11-29.md
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m91_" + $PID)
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

Write-Host '==> build m9_1' -ForegroundColor Cyan
$exe = Join-Path $Work 'm9_1.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'm9_1.c'),
    (Join-Path $Rt 'neuro_b3.c'),
    (Join-Path $Rt 'neuro_mem.c'),
    (Join-Path $Rt 'neuro_decode.c'),
    (Join-Path $Rt 'neuro_sleep.c'),
    (Join-Path $Rt 'neuro_prim.c'),
    (Join-Path $Rt 'neuro_b3_state.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$exe,'-lm')

Write-Host '==> D2-D7 fault injection' -ForegroundColor Cyan
$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$out = @(& $exe $Work 2>&1 | ForEach-Object { "$_" })
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
$out | ForEach-Object { Write-Host "  $_" }
Assert ($code -eq 0) "m9_1 failed (exit=$code)"
$summary = @($out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' })
Assert ($summary.Count -eq 1) 'm9_1 did not report CHECKS n FAIL 0'

$refBefore = @{}
Get-ChildItem (Join-Path $Root 'ref\b3') -Filter *.py | ForEach-Object {
    $refBefore[$_.Name] = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash
}

Write-Host '==> D1 default-path regression (M7.3 C1-C7 + earlier milestones)' -ForegroundColor Cyan
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m7_3.ps1')
Assert ($LASTEXITCODE -eq 0) "build_m7_3.ps1 failed (exit=$LASTEXITCODE)"

Get-ChildItem (Join-Path $Root 'ref\b3') -Filter *.py | ForEach-Object {
    Assert ($refBefore[$_.Name] -eq (Get-FileHash -Algorithm SHA256 $_.FullName).Hash) `
        "ref/b3 changed during M9.1: $($_.Name)"
}

Write-Host ''
Write-Host '==> M9.1 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
