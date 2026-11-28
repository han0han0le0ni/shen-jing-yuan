# M5b build + acceptance: config_digest, three-layer split, migrate.
# Usage: powershell -ExecutionPolicy Bypass -File build_m5_layers.ps1
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m5b_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }
if (-not (Get-Command nm  -ErrorAction SilentlyContinue)) { throw 'Missing tool: nm' }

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

Write-Host '==> build object files for symbol audit' -ForegroundColor Cyan
Push-Location $Work
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt -c (Join-Path $Rt 'neuro_core.c') -o 'neuro_core.o'
$codeCore = $LASTEXITCODE
Pop-Location
if ($codeCore -ne 0) { throw 'build neuro_core.o failed' }
if (-not (Test-Path (Join-Path $Work 'neuro_core.o'))) { throw 'neuro_core.o missing' }
Push-Location $Work
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt -c (Join-Path $Rt 'neuro_forge.c') -o 'neuro_forge.o'
$codeForge = $LASTEXITCODE
Pop-Location
if ($codeForge -ne 0) { throw 'build neuro_forge.o failed' }
if (-not (Test-Path (Join-Path $Work 'neuro_forge.o'))) { throw 'neuro_forge.o missing' }

function Build-Exe {
    param([string]$Name, [string[]]$Sources)
    $out = Join-Path $Work $Name
    & gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt @Sources -o $out -lm
    if ($LASTEXITCODE -ne 0) { throw "build $Name failed (exit=$LASTEXITCODE)" }
    Write-Host ("  built {0}" -f $Name) -ForegroundColor DarkGray
    return $out
}

Write-Host '==> build layer binaries' -ForegroundColor Cyan
$testExe  = Build-Exe 'test_m5b.exe' @(
    (Join-Path $Core 'test_m5b.c'),
    (Join-Path $Core 'config_digest.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'))
$playExe  = Build-Exe 'play.exe' @(
    (Join-Path $Rt 'play_main.c'),
    (Join-Path $Rt 'neuro_core.c'),
    (Join-Path $Rt 'neuro_dyn.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'))
$forgeExe = Build-Exe 'forge_tool.exe' @(
    (Join-Path $Rt 'forge_main.c'),
    (Join-Path $Rt 'neuro_forge.c'),
    (Join-Path $Rt 'neuro_dyn.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'))
$migExe   = Build-Exe 'neuro_migrate.exe' @(
    (Join-Path $Tools 'neuro_migrate.c'),
    (Join-Path $Core 'neuro_io.c'))

Write-Host '==> B4 symbol isolation' -ForegroundColor Cyan
function Get-ForgeSyms([string]$Path) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $text = (& nm -g $Path 2>&1 | Out-String)
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "nm failed on $Path`n$text" }
    return @(($text -split "`r?`n") | Select-String -Pattern 'forge_')
}
$playForge  = Get-ForgeSyms $playExe
$forgeForge = Get-ForgeSyms $forgeExe
$coreForge  = Get-ForgeSyms (Join-Path $Work 'neuro_core.o')
Write-Host ("  play.exe forge_ symbols      = {0}" -f $playForge.Count)
Write-Host ("  forge_tool.exe forge_ symbols= {0}" -f $forgeForge.Count)
Write-Host ("  neuro_core.o forge_ symbols  = {0}" -f $coreForge.Count)
if ($playForge.Count -ne 0) { throw 'play.exe references forge_* symbols' }
if ($coreForge.Count -ne 0) { throw 'neuro_core.o references forge_* symbols' }
if ($forgeForge.Count -lt 1) { throw 'forge_tool.exe has no forge_* symbols' }

Write-Host '==> B1/B2/B3/B6 test_m5b' -ForegroundColor Cyan
$log1 = Join-Path $Work 'run1.txt'
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $testExe $Work 2>&1 | Out-File -FilePath $log1 -Encoding UTF8
$code1 = $LASTEXITCODE
$ErrorActionPreference = $prevEap
Get-Content $log1 | ForEach-Object { Write-Host $_ }
if ($code1 -ne 0) { throw "test_m5b failed (exit=$code1)" }
$text1 = (Get-Content -Raw $log1)
$m1 = [regex]::Match($text1, 'CFGDIGEST=([0-9a-f]{16})')
if (-not $m1.Success) { throw 'CFGDIGEST line missing' }
Write-Host ("  config_digest = {0} (cross-process check inside test_m5b)" -f $m1.Groups[1].Value) -ForegroundColor DarkGray

Write-Host '==> B5 play (read-only)' -ForegroundColor Cyan
$layers = Join-Path $Work 'layers.neuro'
$playOut = & $playExe $layers
$playOut | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { throw "play failed (exit=$LASTEXITCODE)" }
if (-not ($playOut -match 'synapses=2048')) { throw 'play synapse count mismatch' }
if (-not ($playOut -match 'digest_ok=1')) { throw 'play digest mismatch' }
if (-not ($playOut -match 'readonly=1')) { throw 'play mapping is not read-only' }

Write-Host '==> forge layer demo' -ForegroundColor Cyan
$forgeFile = Join-Path $Work 'forge.neuro'
$forgeOut = & $forgeExe $forgeFile $Work
$forgeOut | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { throw "forge_tool failed (exit=$LASTEXITCODE)" }
if (-not ($forgeOut -match 'restored=1')) { throw 'forge rollback did not restore' }

Write-Host '==> B6 migrate' -ForegroundColor Cyan
$mig1 = & $migExe $layers
$mig1 | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { throw 'migrate rejected a valid container' }

$ErrorActionPreference = 'Continue'
$null = & $migExe (Join-Path $Work 'bad_version.neuro') 2>&1
$codeFuture = $LASTEXITCODE
$null = & $migExe (Join-Path $Work 'bad_crc.neuro') 2>&1
$codeCrc = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
Write-Host ("  future version exit = {0}" -f $codeFuture)
if ($codeFuture -eq 0) { throw 'migrate accepted a future format version' }
Write-Host ("  corrupted crc exit   = {0}" -f $codeCrc)
if ($codeCrc -eq 0) { throw 'migrate accepted a CRC-corrupted container' }

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host '==> M5b OK' -ForegroundColor Green