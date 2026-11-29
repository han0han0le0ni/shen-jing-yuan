# M7.3 build + acceptance: module full-state checkpoint (sidecar v2) and
# post-sleep resume.
# Usage: powershell -ExecutionPolicy Bypass -File build_m7_3.ps1
# Pre-registration: audit/m7_3_prereg_2026-11-29.md (C1-C7).
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Tests = Join-Path $Root 'tests'
$Work  = Join-Path $env:TEMP ("neuro_m73_" + $PID)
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
function Get-Text($lines) { return ($lines -join "`n") }
function Get-JsonLine([string[]]$lines, [string]$prefix) {
    $line = @($lines | Where-Object { $_.StartsWith($prefix) }) | Select-Object -Last 1
    if (-not $line) { throw "missing $prefix line: $($lines -join ' | ')" }
    return ($line.Substring($prefix.Length) | ConvertFrom-Json)
}
function Get-Sha([string]$p) { return (Get-FileHash -Algorithm SHA256 $p).Hash }
function Get-BlockCrc([string[]]$lines, [int]$type) {
    $line = @($lines | Where-Object { $_ -match "^INFO block type=$type crc=[0-9a-f]{8}$" }) |
            Select-Object -Last 1
    if (-not $line) { throw "missing block $type crc line" }
    return ([regex]::Match($line, 'crc=([0-9a-f]{8})').Groups[1].Value)
}

$script:exe = $null
function Invoke-Ok([string[]]$a) {
    $r = Invoke-Native $script:exe $a
    if ($r.Code -ne 0) {
        throw ("b3_m73 " + ($a -join ' ') + " failed: " + (Get-Text $r.Out))
    }
    return $r
}
function Get-Metric([string[]]$a) {
    $r = Invoke-Ok $a
    return Get-JsonLine $r.Out 'METRIC '
}
function Get-State([string]$p) {
    $r = Invoke-Ok @('state-info', $p)
    return Get-JsonLine $r.Out 'STATE '
}

# 24 项的 diff_parts：4 流 + 16 指标 + 3 块 CRC + 1 容器 SHA-256。
function Compare-RunParts($a, $b) {
    $parts = 0
    $keys = @('before','ece_before','temp_before','clean_before','mean_rate_top',
              'active_units','after','ece_after','temp_after','clean_after',
              'clean_inter','noisy_inter','writes_online','writes_sleep',
              'writes_refresh')
    foreach ($k in $keys) {
        if ($a.$k -ne $b.$k) {
            $parts++
            Write-Host ("  DIFF {0}: A={1} B={2}" -f $k, $a.$k, $b.$k)
        }
    }
    if (($a.writes_round -join ',') -ne ($b.writes_round -join ',')) {
        $parts++; Write-Host '  DIFF writes_round'
    }
    foreach ($k in @('crc_w','crc_slots','crc_dec')) {
        if ($a.$k -ne $b.$k) { $parts++; Write-Host "  DIFF $k" }
    }
    return $parts
}
function Compare-StreamParts($sa, $sb, [string]$sha_a, [string]$sha_b) {
    $parts = 0
    for ($i = 0; $i -lt 4; $i++) {
        if ($sa.stream[$i] -ne $sb.stream[$i]) {
            $parts++; Write-Host "  DIFF stream[$i]"
        }
    }
    if ($sha_a -ne $sha_b) { $parts++; Write-Host '  DIFF container sha256' }
    return $parts
}

Write-Host '==> C7 frozen input hashes (pre-check)' -ForegroundColor DarkGray
$frozen = [ordered]@{
    'brain_b2\benchmark2_core.c' = '827C7083E2E44131'
    'brain_b2\benchmark2_core.h' = 'B83D69EB557F2147'
    'host_b2\benchmark2_host.cpp'= '5F55F2DB97FF748D'
    'core\container_neuro.h'     = 'F36110F6D7A66BD1'
    'core\neuro_types.h'         = '10423E94417F3D0E'
    'core\seed_bundle.c'         = '8660D004EF21A093'
}
function Check-Frozen {
    foreach ($k in $frozen.Keys) {
        $p = Join-Path $Root $k
        Assert (Test-Path $p) "missing frozen file: $k"
        $h = (Get-FileHash -Algorithm SHA256 $p).Hash
        Assert ($h.Substring(0,16) -eq $frozen[$k]) "frozen hash changed: $k = $($h.Substring(0,16))"
        Write-Host ("  {0}  {1}" -f $h.Substring(0,16), $k)
    }
}
Check-Frozen

Write-Host '==> C1 sidecar unit test (standalone link)' -ForegroundColor Cyan
$stateTest = Join-Path $Work 'b3_state_test.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tests 'b3_state.c'),
    (Join-Path $Rt 'neuro_b3_state.c'),
    (Join-Path $Core 'neuro_io.c'),
    '-o',$stateTest)
$r1 = Invoke-Native $stateTest @()
$r1.Out | ForEach-Object { Write-Host "  $_" }
Assert ($r1.Code -eq 0) "C1 unit test failed (exit=$($r1.Code))"
Assert (@($r1.Out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' }).Count -eq 1) `
    'C1 did not report CHECKS n FAIL 0'

Write-Host '==> build b3_m73' -ForegroundColor Cyan
$script:exe = Join-Path $Work 'b3_m73.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'b3_m73.c'),
    (Join-Path $Rt 'neuro_b3.c'),
    (Join-Path $Rt 'neuro_mem.c'),
    (Join-Path $Rt 'neuro_decode.c'),
    (Join-Path $Rt 'neuro_sleep.c'),
    (Join-Path $Rt 'neuro_prim.c'),
    (Join-Path $Rt 'neuro_b3_state.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$script:exe,'-lm','-lpsapi')

function Assert-Bad([string[]]$a, [int]$expect, [string]$tag) {
    $r = Invoke-Native $script:exe $a
    Assert ($r.Code -ne 0) "${tag}: expected failure, got exit 0"
    $txt = Get-Text $r.Out
    Assert ($txt -match ("ERROR " + $expect)) "${tag}: expected ERROR $expect, got $txt"
}

Write-Host '==> C2 post-sleep full-state resume (seed 2001, 2010)' -ForegroundColor Cyan
$firstRun = @{}
foreach ($seed in @(2001, 2010)) {
    $ct   = Join-Path $Work "c2_$seed.neuro"
    $ck   = Join-Path $Work "c2_$seed.ck.neuro"
    $st   = Join-Path $Work "c2_$seed.b3s"
    $da   = Join-Path $Work "c2_$seed.doneA.b3s"
    $rest = Join-Path $Work "c2_$seed.rest.neuro"
    $db   = Join-Path $Work "c2_$seed.doneB.b3s"

    Invoke-Ok @('build',$ct,"$seed") | Out-Null
    $A = Get-Metric @('train',$ct,'--seed',"$seed",'--at','slept',
                      '--ckpt',$ck,'--state',$st,'--state-out',$da)
    Assert ($A.stage -eq 3) "C2 seed ${seed}: train-slept stage=$($A.stage)"
    Assert ((Get-Item $st).Length -eq 264) "C2 seed ${seed}: sidecar is not 264 B"

    Copy-Item $ck $rest -Force
    $B = Get-Metric @('resume',$rest,$st,'--state-out',$db)
    Assert ($B.stage -eq 3) "C2 seed ${seed}: resume stage=$($B.stage)"

    $sa = Get-State $da
    $sb = Get-State $db
    $parts = Compare-RunParts $A $B
    $parts += Compare-StreamParts $sa $sb (Get-Sha $ct) (Get-Sha $rest)
    Assert ($parts -eq 0) "C2 seed ${seed}: diff_parts=$parts"
    Assert ((Get-Sha $da) -eq (Get-Sha $db)) "C2 seed ${seed}: DONE sidecars differ"
    Assert ((Get-Sha $ct) -eq (Get-Sha $rest)) "C2 seed ${seed}: final containers differ"

    $info = Get-State $st
    Assert ($info.stage -eq 2) "C2 seed ${seed}: checkpoint sidecar stage=$($info.stage)"
    Assert ($info.bytes -eq 264) "C2 seed ${seed}: state bytes != 264"
    $ckIns = Invoke-Ok @('inspect',$ck)
    Assert ($info.crc_w -eq (Get-BlockCrc $ckIns.Out 3) -and
            $info.crc_slots -eq (Get-BlockCrc $ckIns.Out 6) -and
            $info.crc_dec -eq (Get-BlockCrc $ckIns.Out 7)) `
        "C2 seed ${seed}: sidecar block CRC does not bind the checkpoint container"
    Assert (($info.before -eq $A.before) -and
            ($info.clean_before -eq $A.clean_before) -and
            ($info.mean_rate_top -eq $A.mean_rate_top) -and
            ($info.active_units -eq $A.active_units)) `
        "C2 seed ${seed}: pre-sleep snapshot mismatch"
    Assert ($info.writes_online -eq $A.writes_online -and
            $info.writes_sleep -eq $A.writes_sleep) `
        "C2 seed ${seed}: sidecar write counts mismatch"

    $firstRun[$seed] = @{
        st = (Get-Sha $st); da = (Get-Sha $da); ct = (Get-Sha $ct)
    }
    Write-Host ("  seed {0}: diff_parts=0  after={1:F6}  container={2}  sidecar={3}" -f `
        $seed, $A.after, (Get-Sha $ct).Substring(0,16), (Get-Sha $st).Substring(0,16))
    Write-Host ("  train-slept {0} ms  resume {1} ms  sidecar 264 B" -f `
        $A.wall_ms, $B.wall_ms)
}

Write-Host '==> C3 ONLINE state resume vs legacy resume (seed 2001, 2010)' -ForegroundColor Cyan
foreach ($seed in @(2001, 2010)) {
    $ct = Join-Path $Work "c3_$seed.neuro"
    $ck = Join-Path $Work "c3_$seed.ck.neuro"
    $st = Join-Path $Work "c3_$seed.b3s"
    $da = Join-Path $Work "c3_$seed.doneA.b3s"
    $r1 = Join-Path $Work "c3_$seed.new.neuro"
    $r2 = Join-Path $Work "c3_$seed.old.neuro"
    $db = Join-Path $Work "c3_$seed.doneB.b3s"

    Invoke-Ok @('build',$ct,"$seed") | Out-Null
    $A = Get-Metric @('train',$ct,'--seed',"$seed",'--at','online',
                      '--ckpt',$ck,'--state',$st,'--state-out',$da)
    Assert ($A.stage -eq 3) "C3 seed ${seed}: train-online stage=$($A.stage)"
    $info = Get-State $st
    Assert ($info.stage -eq 1) "C3 seed ${seed}: online sidecar stage=$($info.stage)"

    Copy-Item $ck $r1 -Force
    Copy-Item $ck $r2 -Force
    $B = Get-Metric @('resume',$r1,$st,'--state-out',$db)
    $C = Get-Metric @('resume-legacy',$r2)
    Assert ($B.stage -eq 3 -and $C.stage -eq 3) "C3 seed ${seed}: resume stage mismatch"

    $shaA = Get-Sha $ct
    Assert ($shaA -eq (Get-Sha $r1)) "C3 seed ${seed}: new state resume container differs"
    Assert ($shaA -eq (Get-Sha $r2)) "C3 seed ${seed}: legacy resume container differs"
    Assert ((Get-Sha $da) -eq (Get-Sha $db)) "C3 seed ${seed}: DONE sidecars differ"

    $parts = Compare-RunParts $A $B
    $sa = Get-State $da
    $sb = Get-State $db
    $parts += Compare-StreamParts $sa $sb $shaA $shaA
    Assert ($parts -eq 0) "C3 seed ${seed}: A vs B diff_parts=$parts"

    # 旧 resume 有意留空 clean_before/mean_rate/active/writes_online；只比对重叠项。
    foreach ($k in @('before','after','ece_before','ece_after','temp_before',
                     'temp_after','clean_after','clean_inter','noisy_inter',
                     'writes_sleep','writes_refresh','crc_w','crc_slots','crc_dec')) {
        Assert ($A.$k -eq $C.$k) "C3 seed ${seed}: legacy $k mismatch ($($A.$k) vs $($C.$k))"
    }
    Assert (($A.writes_round -join ',') -eq ($C.writes_round -join ',')) `
        "C3 seed ${seed}: legacy writes_round mismatch"

    Write-Host ("  seed {0}: online state resume == legacy resume == in-memory ({1})" -f `
        $seed, $shaA.Substring(0,16))
}

Write-Host '==> C4 mismatch rejection (working container untouched)' -ForegroundColor Cyan
$ck01 = Join-Path $Work 'c2_2001.ck.neuro'
$st01 = Join-Path $Work 'c2_2001.b3s'
$da01 = Join-Path $Work 'c2_2001.doneA.b3s'
$ct02 = Join-Path $Work 'c4_2002.neuro'
$ck02 = Join-Path $Work 'c4_2002.ck.neuro'
$st02 = Join-Path $Work 'c4_2002.b3s'
Invoke-Ok @('build',$ct02,'2002') | Out-Null
Invoke-Ok @('train',$ct02,'--seed','2002','--at','slept',
            '--ckpt',$ck02,'--state',$st02) | Out-Null

function Assert-Rejected([string]$statePath, [int]$expect, [string]$tag) {
    $neg = Join-Path $Work ("neg_" + $tag + ".neuro")
    Copy-Item $ck01 $neg -Force
    if ($tag -eq 'block7-poke') { Invoke-Ok @('dec-poke',$neg) | Out-Null }
    $h0 = Get-Sha $neg
    Assert-Bad @('resume',$neg,$statePath) $expect $tag
    Assert ((Get-Sha $neg) -eq $h0) "${tag}: working container was modified"
    Write-Host ("  {0}: rejected with ERROR {1}, container hash unchanged" -f $tag, $expect)
}
Assert-Rejected $st02 (-110) 'seed-mismatch'
Assert-Rejected $st01 (-110) 'block7-poke'
Assert-Rejected $da01 (-109) 'done-stage'
Assert-Rejected (Join-Path $Work 'missing.b3s') (-101) 'missing-state'

Write-Host '==> C5 determinism (seed 2001 repeated in fresh processes)' -ForegroundColor Cyan
$ctD = Join-Path $Work 'c5.neuro'
$ckD = Join-Path $Work 'c5.ck.neuro'
$stD = Join-Path $Work 'c5.b3s'
$daD = Join-Path $Work 'c5.doneA.b3s'
Invoke-Ok @('build',$ctD,'2001') | Out-Null
Invoke-Ok @('train',$ctD,'--seed','2001','--at','slept',
            '--ckpt',$ckD,'--state',$stD,'--state-out',$daD) | Out-Null
Assert ((Get-Sha $stD) -eq $firstRun[2001].st) 'C5: checkpoint sidecar bytes differ'
Assert ((Get-Sha $daD) -eq $firstRun[2001].da) 'C5: DONE sidecar bytes differ'
Assert ((Get-Sha $ctD) -eq $firstRun[2001].ct) 'C5: final container bytes differ'
Write-Host '  sidecar / DONE sidecar / final container all byte-identical'

Write-Host '==> C7 format, freeze and overhead' -ForegroundColor Cyan
$ins = Invoke-Ok @('inspect',$ck01)
$ins.Out | ForEach-Object { Write-Host "  $_" }
$insText = Get-Text $ins.Out
Assert ($insText -match 'format_version=1 block_count=5') 'C7: format/block_count mismatch'
Assert ($insText -match 'types=2,3,6,7,9') 'C7: block type set mismatch'
Assert ($insText -match 'abi b3=1 state=1') 'C7: ABI line mismatch'
Assert ((Get-Item $st01).Length -eq 264) 'C7: sidecar size != 264 B'
# M7.1 的唯一 Python 参考实现；S1 对 primitive_chain.py 的改动不影响 B3 口径。
$gitRef = & git -C $Root status --porcelain -- ref/b3/spiking_dialogue.py 2>$null
Assert ([string]::IsNullOrWhiteSpace(($gitRef -join ''))) 'C7: ref/b3/spiking_dialogue.py modified'
Write-Host '  format_version=1  block_count=5  types={2,3,6,7,9}  sidecar=264 B'
Check-Frozen

Write-Host '==> C6 regression (M7.1, M7.2 and earlier milestones)' -ForegroundColor Cyan
foreach ($s in @('build_m7_1.ps1','build_m7_2.ps1','build_m0.ps1','build_m5.ps1',
                 'build_m5_layers.ps1','build_runtime.ps1','build_m6_prep.ps1',
                 'build_m6_txn.ps1')) {
    Write-Host ("  -> {0}" -f $s)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root $s) | Out-Null
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    Assert ($code -eq 0) "$s failed (exit=$code)"
}

Write-Host ''
Write-Host '==> M7.3 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
