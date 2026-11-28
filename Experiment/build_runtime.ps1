# M5c build + acceptance: runtime integration (LIF + traces + R-STDP),
# T10 rollback drift, cross-process read-only mapping.
# Usage: powershell -ExecutionPolicy Bypass -File build_runtime.ps1
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$Core = Join-Path $Root 'core'
$Rt   = Join-Path $Root 'runtime'
$Work = Join-Path $env:TEMP ("neuro_rt_" + $PID)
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
$testExe = Join-Path $Work 'test_runtime.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Core 'test_runtime.c') `
    (Join-Path $Rt 'neuro_dyn.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    -o $testExe -lm
if ($LASTEXITCODE -ne 0) { throw "build test_runtime failed ($LASTEXITCODE)" }

$playExe = Join-Path $Work 'play.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Rt 'play_main.c') `
    (Join-Path $Rt 'neuro_core.c') `
    (Join-Path $Rt 'neuro_dyn.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    -o $playExe -lm
if ($LASTEXITCODE -ne 0) { throw "build play failed ($LASTEXITCODE)" }

$forgeExe = Join-Path $Work 'forge_tool.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Rt 'forge_main.c') `
    (Join-Path $Rt 'neuro_forge.c') `
    (Join-Path $Rt 'neuro_dyn.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    -o $forgeExe -lm
if ($LASTEXITCODE -ne 0) { throw "build forge_tool failed ($LASTEXITCODE)" }

Write-Host '==> C1/C2/C4/C6 test_runtime' -ForegroundColor Cyan
& $testExe $Work
if ($LASTEXITCODE -ne 0) { throw "test_runtime failed ($LASTEXITCODE)" }

$container = Join-Path $Work 'det_a.neuro'
if (-not (Test-Path $container)) { throw 'test container missing' }

Write-Host '==> C3 play read-only + zero writes' -ForegroundColor Cyan
$hashBefore = (Get-FileHash -Algorithm SHA256 $container).Hash
$out1 = & $playExe $container --ticks 100
$out1 | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { throw "play failed ($LASTEXITCODE)" }
$m = [regex]::Match(($out1 -join "`n"), 'digest=([0-9a-f]{16})')
if (-not $m.Success) { throw 'play digest line missing' }
$digestHex = $m.Groups[1].Value
Set-Content -Path ($container + '.digest') -Value $digestHex -NoNewline
$out2 = & $playExe $container --ticks 100
$out2 | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { throw "play (with digest) failed ($LASTEXITCODE)" }
if (-not (($out2 -join "`n") -match 'digest_ok=1')) { throw 'play digest mismatch' }
if (-not (($out2 -join "`n") -match 'readonly=1')) { throw 'play mapping not read-only' }
$hashAfter = (Get-FileHash -Algorithm SHA256 $container).Hash
if ($hashBefore -ne $hashAfter) { throw 'play modified the container' }
Write-Host '  container hash unchanged after play' -ForegroundColor DarkGray

Write-Host '==> C5 two concurrent read-only processes' -ForegroundColor Cyan
function Start-Play([string]$exe, [string]$file, [string]$ticks) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe
    $psi.Arguments = '"' + $file + '" --ticks ' + $ticks
    $psi.UseShellExecute = $false
    return [System.Diagnostics.Process]::Start($psi)
}
$p1 = Start-Play $playExe $container '2000'
$p2 = Start-Play $playExe $container '2000'
$p1.WaitForExit()
$p2.WaitForExit()
$c1 = $p1.ExitCode
$c2 = $p2.ExitCode
Write-Host ("  exit codes = {0}, {1}" -f $c1, $c2)
if ($c1 -ne 0 -or $c2 -ne 0) { throw 'concurrent read-only open failed' }
$hashAfter2 = (Get-FileHash -Algorithm SHA256 $container).Hash
if ($hashBefore -ne $hashAfter2) { throw 'concurrent play modified the container' }

Write-Host '==> forge train + rollback replay' -ForegroundColor Cyan
$forgeSrc = Join-Path $Work 'forge_src.neuro'
& $testExe --build $forgeSrc
if ($LASTEXITCODE -ne 0) { throw 'build forge source failed' }
$forgeOut = & $forgeExe $forgeSrc --train 100 --reward 1 --rollback $Work
$forgeOut | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { throw "forge train/rollback failed ($LASTEXITCODE)" }
if (-not (($forgeOut -join "`n") -match 'replay_equal=1')) { throw 'forge replay mismatch' }

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host '==> M5c OK' -ForegroundColor Green