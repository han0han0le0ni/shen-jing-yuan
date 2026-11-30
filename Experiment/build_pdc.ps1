# PDc 运行时化 build + acceptance: ABI v1, bitwise equivalence with core/decode_pdc.h,
# semantics, untouched B3 default path, full regression.
# Usage: powershell -ExecutionPolicy Bypass -File build_pdc.ps1
# Pre-registration: audit/pdc_runtime_prereg_2026-11-29.md (P1-P6).
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tests = Join-Path $Root 'tests'
$Work  = Join-Path $env:TEMP ("neuro_pdc_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }

Write-Host '==> P5 frozen input hashes' -ForegroundColor DarkGray
$frozen = [ordered]@{
    'brain_b2\benchmark2_core.c' = '827C7083E2E44131'
    'brain_b2\benchmark2_core.h' = 'B83D69EB557F2147'
    'host_b2\benchmark2_host.cpp'= '5F55F2DB97FF748D'
    'core\container_neuro.h'     = 'F36110F6D7A66BD1'
    'core\neuro_types.h'         = '10423E94417F3D0E'
    'core\seed_bundle.c'         = '8660D004EF21A093'
}
foreach ($k in $frozen.Keys) {
    $p = Join-Path $Root $k
    Assert (Test-Path $p) "missing frozen file: $k"
    $h = (Get-FileHash -Algorithm SHA256 $p).Hash
    Assert ($h.Substring(0,16) -eq $frozen[$k]) "frozen hash changed: $k = $($h.Substring(0,16))"
    Write-Host ("  {0}  {1}" -f $h.Substring(0,16), $k)
}

Write-Host '==> P1-P3 PDc runtime module test (standalone link)' -ForegroundColor Cyan
$exe = Join-Path $Work 'pdc.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Tests 'pdc.c') `
    (Join-Path $Rt 'neuro_pdc.c') `
    -o $exe -lm
Assert ($LASTEXITCODE -eq 0) "gcc failed ($LASTEXITCODE)"
$out = @(& $exe 2>&1)
$code = $LASTEXITCODE
$out | ForEach-Object { Write-Host "  $_" }
Assert ($code -eq 0) "pdc test failed (exit=$code)"
Assert (@($out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' }).Count -eq 1) 'pdc test did not report CHECKS n FAIL 0'

Write-Host '==> P4 B3 default path unchanged (build_m7_2)' -ForegroundColor Cyan
$o = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m7_2.ps1') 2>&1)
$code = $LASTEXITCODE
$o | ForEach-Object { Write-Host "  $_" }
Assert ($code -eq 0 -and @($o | Where-Object { $_ -match 'M7\.2 PASS' }).Count -ge 1) 'build_m7_2 failed'

Write-Host '==> P5 regression (M0/M5/M5b/M5c/M6-prep/M6-txn)' -ForegroundColor Cyan
$reg = @(
    @{F='build_m0.ps1';            M='M0 OK'},
    @{F='build_m5.ps1';            M='M5 OK'},
    @{F='build_m5_layers.ps1';     M='M5b OK'},
    @{F='build_runtime.ps1';       M='M5c OK'},
    @{F='build_m6_prep.ps1';       M='M6-prep OK'},
    @{F='build_m6_txn.ps1';        M='M6-txn OK'}
)
$ErrorActionPreference = 'Continue'
foreach ($r in $reg) {
    $ro = @(& powershell -ExecutionPolicy Bypass -File (Join-Path $Root $r.F) 2>&1)
    $rc = $LASTEXITCODE
    $ok = ($rc -eq 0) -and (@($ro | Where-Object { $_ -match $r.M }).Count -ge 1)
    Write-Host ("  [{0}] {1}" -f ($(if ($ok) {'PASS'} else {'FAIL'})), $r.F)
    if (-not $ok) { $ro | Select-Object -Last 15 | ForEach-Object { Write-Host "    $_" } }
    Assert $ok "$($r.F) failed (exit=$rc)"
}
$ErrorActionPreference = 'Stop'

Write-Host '==> P6 change surface (core/runtime/ref untouched except the new module)' -ForegroundColor Cyan
$scoped = @(& git -C $Root status --porcelain -- core runtime ref/b3/spiking_dialogue.py 2>$null)
$bad = @()
foreach ($line in $scoped) {
    $norm = $line.Trim() -replace '\\', '/'
    if ([string]::IsNullOrWhiteSpace($norm)) { continue }
    # git -C 仓库根输出带 Experiment/ 前缀，两种形式都放行
    if ($norm -match '^\?\? (.+/)?runtime/neuro_pdc\.(c|h)$') { continue }
    $bad += $norm
}
Write-Host ("  scoped status lines = {0}, unexpected = {1}" -f $scoped.Count, $bad.Count)
Assert ($bad.Count -eq 0) ("unexpected change under core/runtime/ref: " + ($bad -join ' | '))

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host ''
Write-Host '==> PDc runtime PASS' -ForegroundColor Green
