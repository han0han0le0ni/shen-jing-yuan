# M5 build + acceptance test. Does not touch benchmark binaries or M0 files.
# Usage: powershell -ExecutionPolicy Bypass -File build_m5.ps1
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$Out  = Join-Path $env:TEMP 'neuro_m5_build'
New-Item -ItemType Directory -Force -Path $Out | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) {
    throw 'Missing compiler: gcc'
}

Write-Host '==> frozen input hashes (must be unchanged)' -ForegroundColor DarkGray
foreach ($f in @(
    'brain_b2\benchmark2_core.c',
    'brain_b2\benchmark2_core.h',
    'host_b2\benchmark2_host.cpp',
    'core\container_neuro.h',
    'core\neuro_types.h',
    'core\seed_bundle.c')) {
    $p = Join-Path $Root $f
    if (Test-Path $p) {
        $h = (Get-FileHash -Algorithm SHA256 $p).Hash
        Write-Host ("  {0}  {1}" -f $h.Substring(0,16), $f)
    }
}

$exe = Join-Path $Out 'test_m5.exe'
Write-Host '==> build test_m5' -ForegroundColor Cyan
& gcc -O2 -Wall -Wextra -std=c11 -I (Join-Path $Root 'core') `
    (Join-Path $Root 'core\test_m5.c') `
    (Join-Path $Root 'core\neuro_io.c') `
    (Join-Path $Root 'core\seed_bundle.c') `
    -o $exe -lm
if ($LASTEXITCODE -ne 0) { throw "build failed (exit=$LASTEXITCODE)" }

Write-Host '==> run test_m5' -ForegroundColor Cyan
& $exe
if ($LASTEXITCODE -ne 0) { throw "M5 test failed (exit=$LASTEXITCODE)" }

Write-Host '==> M5 OK' -ForegroundColor Green
