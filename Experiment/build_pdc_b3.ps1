# PDc 接入 B3 读出路径（编译期开关，默认关闭）。
# Usage: powershell -ExecutionPolicy Bypass -File build_pdc_b3.ps1
# 预注册：audit/pdc_b3_prereg_2026-11-30.md（Q3-Q6）
# 默认构建不定义 NEURO_B3_PDC，B3 仍走 rate + idf；本脚本只构建开关打开态做对照。
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_pdc_b3_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }
function Parse-Metric($lines) {
    $line = @($lines | Where-Object { $_ -match '^METRIC ' }) | Select-Object -Last 1
    if (-not $line) { throw "no METRIC line: $($lines -join ' | ')" }
    return ($line.Substring(7) | ConvertFrom-Json)
}

Write-Host '==> build b3_pdc (NEURO_B3_PDC=1)' -ForegroundColor Cyan
$exe = Join-Path $Work 'b3_pdc.exe'
& gcc -O2 -Wall -Wextra -std=c11 -DNEURO_B3_PDC=1 -I $Core -I $Rt `
    (Join-Path $Tools 'b3_m71.c') `
    (Join-Path $Rt 'neuro_b3.c') `
    (Join-Path $Rt 'neuro_mem.c') `
    (Join-Path $Rt 'neuro_decode.c') `
    (Join-Path $Rt 'neuro_sleep.c') `
    (Join-Path $Rt 'neuro_prim.c') `
    (Join-Path $Rt 'neuro_b3_state.c') `
    (Join-Path $Rt 'neuro_pdc.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    (Join-Path $Core 'config_digest.c') `
    -o $exe -lm -lpsapi
Assert ($LASTEXITCODE -eq 0) "gcc failed ($LASTEXITCODE)"

Write-Host '==> invalid decode mode rejected' -ForegroundColor Cyan
$probe = Join-Path $Work 'probe.neuro'
& $exe build $probe 2001 | Out-Null
Assert ($LASTEXITCODE -eq 0) 'container build failed'
$badCode = 0
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$bad = @(& $exe train $probe --decode bogus 2>&1)
$badCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap
$bad | ForEach-Object { Write-Host "  $_" }
Assert ($badCode -ne 0) 'invalid decode mode was accepted'
Assert (@($bad | Where-Object { $_ -match 'ERROR -1' }).Count -ge 1) 'expected NEURO_E_BAD_ARG (-1)'

Write-Host '==> rate run (default path)' -ForegroundColor Cyan
$rateC = Join-Path $Work 'rate.neuro'
& $exe build $rateC 2001 | Out-Null
Assert ($LASTEXITCODE -eq 0) 'rate container build failed'
$mRate = Parse-Metric (& $exe train $rateC)
Assert ($mRate.stage -eq 3) "rate stage != 3 ($($mRate.stage))"
$shaRate = (Get-FileHash -Algorithm SHA256 $rateC).Hash
Write-Host ("  clean_before={0:F6} clean_after={1:F6} crc_w={2}" -f `
    $mRate.clean_before, $mRate.clean_after, $mRate.crc_w)
Write-Host ("  temp={0:F1}->{1:F1} ece={2:F6}->{3:F6}" -f `
    $mRate.temp_before, $mRate.temp_after, $mRate.ece_before, $mRate.ece_after)

Write-Host '==> PDc run (--decode pdc)' -ForegroundColor Cyan
$pdcC = Join-Path $Work 'pdc.neuro'
& $exe build $pdcC 2001 | Out-Null
Assert ($LASTEXITCODE -eq 0) 'pdc container build failed'
$mPdc = Parse-Metric (& $exe train $pdcC --decode pdc)
Assert ($mPdc.stage -eq 3) "pdc stage != 3 ($($mPdc.stage))"
$shaPdc = (Get-FileHash -Algorithm SHA256 $pdcC).Hash
Write-Host ("  clean_before={0:F6} clean_after={1:F6} crc_w={2}" -f `
    $mPdc.clean_before, $mPdc.clean_after, $mPdc.crc_w)
Write-Host ("  temp={0:F1}->{1:F1} ece={2:F6}->{3:F6}" -f `
    $mPdc.temp_before, $mPdc.temp_after, $mPdc.ece_before, $mPdc.ece_after)

Write-Host '==> Q4 readout equivalence' -ForegroundColor Cyan
Assert ([math]::Abs($mPdc.clean_before - $mRate.clean_before) -lt 1e-6) 'clean_before differs'
Assert ([math]::Abs($mPdc.clean_after - $mRate.clean_after) -lt 1e-6) 'clean_after differs'
Assert ([math]::Abs($mPdc.before - $mRate.before) -lt 1e-6) 'before differs'
Assert ([math]::Abs($mPdc.after - $mRate.after) -lt 1e-6) 'after differs'
Assert ($mPdc.crc_w -eq $mRate.crc_w) "crc_w differs ($($mPdc.crc_w) vs $($mRate.crc_w))"
Assert ($mPdc.writes -eq $mRate.writes) 'write counts differ'
Write-Host '  acc/crc_w/writes equal'

Write-Host '==> Q6 container hashes (recorded, not asserted)' -ForegroundColor DarkGray
Write-Host ("  rate sha256 = {0}" -f $shaRate)
Write-Host ("  pdc  sha256 = {0}" -f $shaPdc)
Write-Host ("  identical   = {0}" -f ($shaRate -eq $shaPdc))

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host ''
Write-Host '==> PDc-B3 PASS' -ForegroundColor Green
