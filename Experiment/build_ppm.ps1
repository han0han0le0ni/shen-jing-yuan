# PPm 运行时模块 build + 验收（R1–R7，默认路径不接）。
# Usage: powershell -ExecutionPolicy Bypass -File build_ppm.ps1
# 预注册：audit/ppm_runtime_prereg_2026-11-30.md
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tests = Join-Path $Root 'tests'
$Work  = Join-Path $env:TEMP ("neuro_ppm_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }

Write-Host '==> R1 build + standalone link (module + libm only)' -ForegroundColor Cyan
$exe = Join-Path $Work 'ppm.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Tests 'ppm.c') `
    (Join-Path $Rt 'neuro_ppm.c') `
    -o $exe -lm
Assert ($LASTEXITCODE -eq 0) "gcc failed ($LASTEXITCODE)"

Write-Host '==> R2-R6 run acceptance' -ForegroundColor Cyan
$out = @(& $exe 2>&1)
$code = $LASTEXITCODE
$out | ForEach-Object { Write-Host "  $_" }
Assert ($code -eq 0) "ppm test failed (exit=$code)"
Assert (@($out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' }).Count -eq 1) `
    'ppm test did not report CHECKS n FAIL 0'

Write-Host '==> R7 default path untouched (module is not referenced)' -ForegroundColor DarkGray
$refs = @(Select-String -Path (Join-Path $Rt 'neuro_b3.c'), (Join-Path $Rt 'neuro_b3.h') -Pattern 'neuro_ppm' -ErrorAction SilentlyContinue)
Assert ($refs.Count -eq 0) 'neuro_ppm referenced from B3 default path'
Write-Host '  neuro_b3.* has no neuro_ppm reference'

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host ''
Write-Host '==> PPm PASS' -ForegroundColor Green
