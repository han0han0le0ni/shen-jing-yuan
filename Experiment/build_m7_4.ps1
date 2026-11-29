# M7.4 build + acceptance: neuro_run CLI + JSONL health (H1-H7).
# Usage: powershell -ExecutionPolicy Bypass -File build_m7_4.ps1
# Pre-registration: audit/m7_4_prereg_2026-11-29.md
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Tests = Join-Path $Root 'tests'
$Work  = Join-Path $env:TEMP ("neuro_m74_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }
function Invoke-Gcc([string[]]$GccArgs) {
    & gcc @GccArgs
    if ($LASTEXITCODE -ne 0) { throw "gcc failed ($LASTEXITCODE)" }
}
function Invoke-Native([string]$Exe, [string[]]$ExeArgs) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = @(& $Exe @ExeArgs 2>&1 | ForEach-Object { "$_" })
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return [pscustomobject]@{ Code = $code; Out = $out }
}
function Get-Sha([string]$p) { return (Get-FileHash -Algorithm SHA256 $p).Hash }
function Get-Health([string]$p) {
    $lines = @(Get-Content $p)
    $objs = @()
    foreach ($l in $lines) {
        if ([string]::IsNullOrWhiteSpace($l)) { continue }
        try { $objs += ($l | ConvertFrom-Json) }
        catch { throw "health line is not JSON: $l" }
    }
    return $objs
}

$frozen = [ordered]@{
    'brain_b2\benchmark2_core.c'  = '827C7083E2E44131'
    'brain_b2\benchmark2_core.h'  = 'B83D69EB557F2147'
    'host_b2\benchmark2_host.cpp' = '5F55F2DB97FF748D'
    'core\container_neuro.h'      = 'F36110F6D7A66BD1'
    'core\neuro_types.h'          = '10423E94417F3D0E'
    'core\seed_bundle.c'          = '8660D004EF21A093'
}
function Check-Frozen {
    foreach ($k in $frozen.Keys) {
        $p = Join-Path $Root $k
        Assert (Test-Path $p) "missing frozen file: $k"
        $h = (Get-FileHash -Algorithm SHA256 $p).Hash
        Assert ($h.Substring(0,16) -eq $frozen[$k]) "frozen hash changed: $k = $($h.Substring(0,16))"
    }
}

Write-Host '==> H6/H7 pre-check: frozen hashes' -ForegroundColor DarkGray
Check-Frozen

Write-Host '==> H7 health unit test (standalone link)' -ForegroundColor Cyan
$ht = Join-Path $Work 'health_test.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tests 'neuro_health.c'),
    (Join-Path $Rt 'neuro_health.c'),
    (Join-Path $Core 'neuro_io.c'),
    '-o',$ht)
$r = Invoke-Native $ht @()
$r.Out | ForEach-Object { Write-Host "  $_" }
Assert ($r.Code -eq 0) "H7 unit test failed (exit=$($r.Code))"
$chk = @($r.Out | Where-Object { $_ -match '^CHECKS (\d+) FAIL 0$' })
Assert ($chk.Count -eq 1) 'H7 did not report CHECKS n FAIL 0'
$nChecks = [int]([regex]::Match($chk[0], 'CHECKS (\d+)').Groups[1].Value)
Assert ($nChecks -ge 20) "H7 checks too few: $nChecks"

Write-Host '==> build neuro_run' -ForegroundColor Cyan
$script:nr = Join-Path $Work 'neuro_run.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'neuro_run.c'),
    (Join-Path $Rt 'neuro_b3.c'),
    (Join-Path $Rt 'neuro_mem.c'),
    (Join-Path $Rt 'neuro_decode.c'),
    (Join-Path $Rt 'neuro_sleep.c'),
    (Join-Path $Rt 'neuro_prim.c'),
    (Join-Path $Rt 'neuro_b3_state.c'),
    (Join-Path $Rt 'neuro_health.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$script:nr,'-lm','-lpsapi')

function Invoke-Nr([string[]]$a) { return Invoke-Native $script:nr $a }
function Assert-Exit([string[]]$a, [int]$expect, [string]$tag) {
    $r = Invoke-Nr $a
    Assert ($r.Code -eq $expect) "${tag}: expected exit $expect, got $($r.Code): $($r.Out -join ' | ')"
    return $r
}

Write-Host '==> H1 CLI surface' -ForegroundColor Cyan
Assert-Exit @() 2 'noargs' | Out-Null
Assert-Exit @('--help') 2 'help' | Out-Null
Assert-Exit @('bogus') 2 'unknown-verb' | Out-Null
Assert-Exit @('play') 2 'play-missing' | Out-Null
Assert-Exit @('restore','a','b') 2 'restore-missing' | Out-Null
$ct = Join-Path $Work 'h1.neuro'
Assert-Exit @('build',$ct,'--seed','2001','--bogus','1') 2 'unknown-option' | Out-Null
Assert-Exit @('train',$ct) 2 'train-no-seed' | Out-Null
Assert-Exit @('run',$ct) 2 'run-no-seed' | Out-Null
Write-Host '  usage/unknown/missing -> exit 2'

Write-Host '==> H2 one-command recompute (seed 2001)' -ForegroundColor Cyan
$H  = Join-Path $Work 'health.jsonl'
$ct = Join-Path $Work 'run.neuro'
Remove-Item $H -ErrorAction SilentlyContinue
$r = Assert-Exit @('run',$ct,'--seed','2001','--health',$H) 0 'run'
$r.Out | ForEach-Object { Write-Host "  $_" }
$shaRun = Get-Sha $ct
Assert ($shaRun -eq '1F3EBBDDD380950C72EEE0EE213B26D99DE897BAA6526C893AE7F0D1E3ACF9E5') `
    "H2 container sha mismatch: $shaRun"
$hl = Get-Health $H
$runLine = @($hl | Where-Object { $_.cmd -eq 'run' }) | Select-Object -Last 1
Assert ($null -ne $runLine) 'H2 missing run health line'
Assert ([double]$runLine.after -eq 0.96) "H2 after=$($runLine.after)"
Assert ([double]$runLine.clean_after -eq 0.998003992) "H2 clean_after=$($runLine.clean_after)"
Assert ([double]$runLine.play_acc -eq 1.0) "H2 play_acc=$($runLine.play_acc)"
Assert ($runLine.exit -eq 0 -and $runLine.ok -eq $true) 'H2 run health exit/ok'
Write-Host ("  after=0.960000000 clean_after=0.998003992 play_acc=1.000000000 sha={0}" -f $shaRun.Substring(0,16))

Write-Host '==> H4 play is read-only' -ForegroundColor Cyan
$h0 = Get-Sha $ct
$r = Assert-Exit @('play',$ct,'--health',$H) 0 'play'
$r.Out | ForEach-Object { Write-Host "  $_" }
Assert ((Get-Sha $ct) -eq $h0) 'H4 play modified the container'
$hl = Get-Health $H
$pl = @($hl | Where-Object { $_.cmd -eq 'play' -and $_.ok -eq $true }) | Select-Object -Last 1
Assert ($null -ne $pl) 'H4 missing successful play line'
Assert ($pl.readonly -eq $true) 'H4 play health readonly != true'
Assert ([double]$pl.play_acc -eq 1.0) "H4 play_acc=$($pl.play_acc)"
Assert ($pl.stage -eq 3) "H4 play stage=$($pl.stage)"

Write-Host '==> build online checkpoint for play negative case' -ForegroundColor Cyan
$ot  = Join-Path $Work 'h4_online.neuro'
$ock = Join-Path $Work 'h4_online.ck.neuro'
$ost = Join-Path $Work 'h4_online.b3s'
Assert-Exit @('build',$ot,'--seed','2001') 0 'build-online' | Out-Null
Assert-Exit @('train',$ot,'--seed','2001','--at','online','--ckpt',$ock,'--state',$ost) 0 'train-online' | Out-Null
$r = Invoke-Nr @('play',$ock,'--health',$H)
Assert ($r.Code -eq 4) "H4 online play expected exit 4, got $($r.Code)"
$hl = Get-Health $H
$bad = @($hl | Where-Object { $_.cmd -eq 'play' -and $_.ok -eq $false }) | Select-Object -Last 1
Assert ($null -ne $bad) 'H4 missing failed play line'
Assert ($bad.exit -eq 4 -and $bad.note -eq 'not_done') "H4 failed play note/exit: $($bad.note)/$($bad.exit)"
Write-Host '  online container play -> exit 4, note=not_done'

Write-Host '==> H3 health JSONL' -ForegroundColor Cyan
$hl = Get-Health $H
Assert ($hl.Count -ge 6) "H3 too few health lines: $($hl.Count)"
for ($i = 0; $i -lt $hl.Count; $i++) {
    $o = $hl[$i]
    Assert ($o.schema -eq 'neuro.health.v1') "H3 line $($i+1): schema=$($o.schema)"
    Assert ($o.seq -eq ($i + 1)) "H3 line $($i+1): seq=$($o.seq)"
    $consistent = ($o.ok -eq $true -and $o.exit -eq 0) -or ($o.ok -eq $false -and $o.exit -ne 0)
    Assert $consistent "H3 line $($i+1): ok/exit inconsistent ($($o.ok)/$($o.exit))"
    Assert ($null -ne $o.cmd -and $o.cmd.Length -gt 0) "H3 line $($i+1): empty cmd"
}
$bytes = [System.IO.File]::ReadAllBytes($H)
Assert ($bytes.Length -gt 0 -and $bytes[$bytes.Length - 1] -eq 10) 'H3 file does not end with newline'
Write-Host ("  lines={0} seq=1..{1} schema ok, ends with newline" -f $hl.Count, $hl.Count)

Write-Host '==> H5 checkpoint / restore via CLI' -ForegroundColor Cyan
$tct  = Join-Path $Work 'h5.neuro'
$tck  = Join-Path $Work 'h5.ck.neuro'
$tst  = Join-Path $Work 'h5.b3s'
$wct  = Join-Path $Work 'h5.restored.neuro'
Assert-Exit @('build',$tct,'--seed','2001') 0 'h5-build' | Out-Null
Assert-Exit @('train',$tct,'--seed','2001','--at','slept','--ckpt',$tck,'--state',$tst,'--health',$H) 0 'h5-train' | Out-Null
$r = Assert-Exit @('restore',$tck,$tst,$wct,'--health',$H) 0 'h5-restore'
$r.Out | ForEach-Object { Write-Host "  $_" }
Assert ((Get-Sha $tct) -eq (Get-Sha $wct)) 'H5 restored container differs'
$hl = Get-Health $H
$rs = @($hl | Where-Object { $_.cmd -eq 'restore' -and $_.ok -eq $true }) | Select-Object -Last 1
Assert ($null -ne $rs) 'H5 missing successful restore line'
Assert ($rs.stage -eq 3) "H5 restore stage=$($rs.stage)"
Write-Host ("  restore sha == train sha ({0})" -f (Get-Sha $tct).Substring(0,16))

Write-Host '==> H7 overhead / health size' -ForegroundColor Cyan
$hl = Get-Health $H
$sum = @($hl | Where-Object { $_.cmd -eq 'run' }) | Select-Object -Last 1
$hbytes = (Get-Item $H).Length
Write-Host ("  run wall={0} ms rss={1} MB health_lines={2} health_bytes={3}" -f `
    $sum.wall_ms, $sum.rss_peak_mb, $hl.Count, $hbytes)

Write-Host '==> H6 regression (build_m7_3 covers M7.1/M7.2/M0/M5/M5b/M5c/M6)' -ForegroundColor Cyan
$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'build_m7_3.ps1') | Out-Null
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
Assert ($code -eq 0) "build_m7_3.ps1 failed (exit=$code)"
Check-Frozen
Write-Host '  build_m7_3.ps1 PASS; frozen hashes unchanged'

Write-Host ''
Write-Host '==> M7.4 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
