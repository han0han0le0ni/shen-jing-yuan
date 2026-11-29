# M9.4c: build and launch the 24h soak in a detached process.
# Usage: powershell -ExecutionPolicy Bypass -File run_m9_4c.ps1 [-Seconds 86400] [-WindowSec 600]
param(
    [int]$Seconds = 86400,
    [int]$WindowSec = 600
)
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $Root 'soak'
New-Item -ItemType Directory -Force -Path $Work | Out-Null

$exe = Join-Path $Work 'm9_4.exe'
$bd  = Join-Path $Work 'bench_dyn.exe'
$ct  = Join-Path $Work 'soak.neuro'
$log = Join-Path $Work ("m9_4c_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))

$common = @((Join-Path $Rt 'neuro_dyn.c'), (Join-Path $Core 'neuro_io.c'),
            (Join-Path $Core 'seed_bundle.c'), (Join-Path $Core 'config_digest.c'))
& gcc (@('-O2','-std=c11','-I',$Core,'-I',$Rt,(Join-Path $Tools 'm9_4.c')) + $common + @('-o',$exe,'-lm'))
if ($LASTEXITCODE -ne 0) { throw 'gcc m9_4 failed' }

if (-not (Test-Path $ct)) {
    & gcc (@('-O2','-std=c11','-I',$Core,'-I',$Rt,(Join-Path $Tools 'bench_dyn.c')) + $common + @('-o',$bd,'-lm'))
    if ($LASTEXITCODE -ne 0) { throw 'gcc bench_dyn failed' }
    & $bd build $ct --neurons 1024 --fan-in 4 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'build soak container failed' }
}

$p = Start-Process -FilePath $exe -PassThru -WindowStyle Hidden `
    -ArgumentList @('run', $ct, '--seconds', "$Seconds", '--window-sec', "$WindowSec", '--warmup', '1000') `
    -RedirectStandardOutput $log -RedirectStandardError ($log + '.err')

$info = Join-Path $Work 'run_m9_4c.txt'
@(
    "PID=$($p.Id)",
    "LOG=$log",
    "CONTAINER=$ct",
    "SECONDS=$Seconds",
    "WINDOW_SEC=$WindowSec",
    "START=$(Get-Date -Format o)"
) | Set-Content -Path $info -Encoding ASCII

Write-Host "started pid=$($p.Id)"
Write-Host "log=$log"
Write-Host "info=$info"
Write-Host "stop: Stop-Process -Id $($p.Id)"
