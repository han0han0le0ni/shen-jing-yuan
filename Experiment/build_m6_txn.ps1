# M6 检查点事务化 build + acceptance: E1-E5.
# Usage: powershell -ExecutionPolicy Bypass -File build_m6_txn.ps1
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$Core = Join-Path $Root 'core'
$Rt   = Join-Path $Root 'runtime'
$Work = Join-Path $env:TEMP ("neuro_m6txn_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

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

Write-Host '==> build' -ForegroundColor Cyan
$testExe = Join-Path $Work 'test_m6_txn.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Core 'test_m6_txn.c') `
    (Join-Path $Rt 'neuro_dyn.c') `
    (Join-Path $Rt 'neuro_forge.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    -o $testExe -lm
if ($LASTEXITCODE -ne 0) { throw "build test_m6_txn failed ($LASTEXITCODE)" }

Write-Host '==> E1-E5 test_m6_txn' -ForegroundColor Cyan
& $testExe $Work
if ($LASTEXITCODE -ne 0) { throw "test_m6_txn failed ($LASTEXITCODE)" }

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host '==> M6-txn OK' -ForegroundColor Green
