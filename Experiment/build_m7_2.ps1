# M7.2 build + acceptance: module ABI freeze, standalone module links,
# read-only play with no write symbols.
# Usage: powershell -ExecutionPolicy Bypass -File build_m7_2.ps1
# Pre-registration: audit/m7_2_prereg_2026-11-29.md (B1-B6).
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Tests = Join-Path $Root 'tests'
$Work  = Join-Path $env:TEMP ("neuro_m72_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }
if (-not (Get-Command objdump -ErrorAction SilentlyContinue)) { throw 'Missing tool: objdump' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }
function Parse-Metric($lines) {
    $line = @($lines | Where-Object { $_ -match '^METRIC ' }) | Select-Object -Last 1
    if (-not $line) { throw "no METRIC line: $($lines -join ' | ')" }
    return ($line.Substring(7) | ConvertFrom-Json)
}
function Invoke-Gcc([string[]]$GccArgs) {
    & gcc @GccArgs
    if ($LASTEXITCODE -ne 0) { throw "gcc failed ($LASTEXITCODE)" }
}

Write-Host '==> B6 frozen input hashes' -ForegroundColor DarkGray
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

Write-Host '==> B2 standalone module link tests' -ForegroundColor Cyan
$abiCases = @(
    @{ Name='decode'; Src=@('abi_decode.c'); Mods=@('neuro_decode.c'); Libs=@('-lm') },
    @{ Name='sleep';  Src=@('abi_sleep.c');  Mods=@('neuro_sleep.c','neuro_decode.c'); Libs=@('-lm') },
    @{ Name='prim';   Src=@('abi_prim.c');   Mods=@('neuro_prim.c'); Libs=@() },
    @{ Name='mem';    Src=@('abi_mem.c');    Mods=@('neuro_mem.c'); Libs=@() }
)
foreach ($c in $abiCases) {
    $exe = Join-Path $Work ("abi_{0}.exe" -f $c.Name)
    $gargs = @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt)
    foreach ($s in $c.Src)  { $gargs += (Join-Path $Tests $s) }
    foreach ($m in $c.Mods) { $gargs += (Join-Path $Rt $m) }
    if ($c.Name -eq 'mem') { $gargs += (Join-Path $Core 'neuro_io.c') }
    $gargs += @('-o',$exe) + $c.Libs
    Invoke-Gcc $gargs
    $out = @(& $exe 2>&1)
    $code = $LASTEXITCODE
    $out | ForEach-Object { Write-Host ("  [{0}] {1}" -f $c.Name, $_) }
    Assert ($code -eq 0) "abi_$($c.Name) failed (exit=$code)"
    $line = @($out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' })
    Assert ($line.Count -eq 1) "abi_$($c.Name) did not report CHECKS n FAIL 0"
}

Write-Host '==> build b3_m71 (train side, write path)' -ForegroundColor Cyan
$m71 = Join-Path $Work 'b3_m71.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11','-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'b3_m71.c'),
    (Join-Path $Rt 'neuro_b3.c'),
    (Join-Path $Rt 'neuro_mem.c'),
    (Join-Path $Rt 'neuro_decode.c'),
    (Join-Path $Rt 'neuro_sleep.c'),
    (Join-Path $Rt 'neuro_prim.c'),
    (Join-Path $Rt 'neuro_b3_state.c'),
    (Join-Path $Core 'neuro_io.c'),
    (Join-Path $Core 'seed_bundle.c'),
    (Join-Path $Core 'config_digest.c'),
    '-o',$m71,'-lm','-lpsapi')

Write-Host '==> B1 ABI versions via inspect' -ForegroundColor Cyan
$ct = Join-Path $Work 'b72.neuro'
& $m71 build $ct 2001 | Out-Null
Assert ($LASTEXITCODE -eq 0) 'container build failed'
$ins = @(& $m71 inspect $ct)
$ins | ForEach-Object { Write-Host "  $_" }
Assert (@($ins | Where-Object { $_ -match 'INFO abi b3=1 mem=1 dec=1 sleep=1 prim=1' }).Count -eq 1) 'ABI version line mismatch'
Assert (@($ins | Where-Object { $_ -match 'format_version=1 block_count=5' }).Count -eq 1) 'format_version/block_count mismatch'

Write-Host '==> train seed 2001 (stage=3) for read-only play' -ForegroundColor Cyan
$metric = Parse-Metric (& $m71 train $ct --seed 2001)
Assert ($metric.stage -eq 3) "train did not reach stage 3 ($($metric.stage))"
Assert ($metric.abi_version -eq 1) "metrics abi_version != 1 ($($metric.abi_version))"
Write-Host ("  clean_inter={0:F6}  mean_rate_top={1:F6}  active_units={2:F3}" -f `
    $metric.clean_inter, $metric.mean_rate_top, $metric.active_units)

Write-Host '==> B3 build read-only play (dead-code elimination)' -ForegroundColor Cyan
$play = Join-Path $Work 'b3_play.exe'
Invoke-Gcc @('-O2','-Wall','-Wextra','-std=c11',
    '-ffunction-sections','-fdata-sections',
    '-fno-asynchronous-unwind-tables','-fno-unwind-tables',
    '-I',$Core,'-I',$Rt,
    (Join-Path $Tools 'b3_play.c'),
    (Join-Path $Rt 'neuro_mem.c'),
    (Join-Path $Rt 'neuro_decode.c'),
    (Join-Path $Rt 'neuro_prim.c'),
    (Join-Path $Core 'neuro_io.c'),
    '-o',$play,'-Wl,--gc-sections','-lm')

$hashBefore = (Get-FileHash -Algorithm SHA256 $ct).Hash
$playLines = @(& $play $ct)
$playCode = $LASTEXITCODE
$playLines | ForEach-Object { Write-Host "  $_" }
Assert ($playCode -eq 0) "b3_play failed (exit=$playCode)"
$playLine = @($playLines | Where-Object { $_ -match '^PLAY ' }) | Select-Object -Last 1
Assert ($playLine -and $playLine) 'no PLAY line'
$pm = ($playLine.Substring(5) | ConvertFrom-Json)
Assert ($pm.readonly -eq 1) 'play mapping is not read-only'
# 块 6 保持在 stage=online（resume 的锚点），整体完成态由块 7 的 stage=DONE 表示。
Assert ($pm.stage -eq 1 -and $pm.decoder_stage -eq 3) "play stage mismatch ($($pm.stage)/$($pm.decoder_stage))"
Assert ($pm.idf_applied -eq 1) "play idf_applied != 1 ($($pm.idf_applied))"
Assert ($pm.prim_ok -eq 1) 'play primitive block invalid'
Assert ($pm.abi.mem -eq 1 -and $pm.abi.dec -eq 1 -and $pm.abi.prim -eq 1) 'play ABI versions mismatch'
Assert ([math]::Abs($pm.acc - $metric.clean_inter) -lt 1e-6) "play acc $($pm.acc) != clean_inter $($metric.clean_inter)"
Assert ([math]::Abs($pm.mean_rate_top - $metric.mean_rate_top) -lt 1e-6) "play mean_rate_top mismatch"
Assert ([math]::Abs($pm.active_units - $metric.active_units) -lt 1e-3) "play active_units mismatch"
$hashAfter = (Get-FileHash -Algorithm SHA256 $ct).Hash
Assert ($hashBefore -eq $hashAfter) 'play modified the container'
Write-Host ("  acc={0:F6} (== clean_inter), container hash unchanged" -f $pm.acc)

Write-Host '==> B4 symbol audit (objdump section index)' -ForegroundColor Cyan
function Get-SymbolSections([string]$Path) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $text = (& objdump -t $Path 2>&1 | Out-String)
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    if ($code -ne 0) { throw "objdump failed on $Path`n$text" }
    $map = @{}
    foreach ($line in ($text -split "`r?`n")) {
        $m = [regex]::Match($line, '^\[\d+\]\(sec\s+(\d+)\).*\s([A-Za-z_][A-Za-z0-9_]*)$')
        if (-not $m.Success) { continue }
        $sec = [int]$m.Groups[1].Value
        $name = $m.Groups[2].Value
        if (-not $map.ContainsKey($name) -or $sec -gt $map[$name]) { $map[$name] = $sec }
    }
    return $map
}

$writeSyms = @(
    'neuro_mem_init_block','neuro_mem_payload','neuro_mem_commit',
    'neuro_dec_init_block','neuro_dec_write',
    'neuro_sleep_replay','neuro_sleep_refresh',
    'neuro_prim_write',
    'neuro_b3_build_container','neuro_b3_run','neuro_b3_resume',
    'neuro_io_block_mut','neuro_io_refresh_crc','neuro_io_flush',
    'neuro_io_set_config_digest',
    'neuro_checkpoint_write','neuro_checkpoint_restore',
    'neuro_io_rollback','neuro_health_log_rollback',
    'neuro_delta_create','neuro_delta_append','neuro_delta_append_value',
    'neuro_delta_reverse_apply','neuro_trace_settle')
$playSyms = Get-SymbolSections $play
$leaks = @()
foreach ($s in $writeSyms) {
    if ($playSyms.ContainsKey($s) -and $playSyms[$s] -ge 1) { $leaks += $s }
}
Write-Host ("  b3_play.exe write symbols in image = {0}" -f $leaks.Count)
Assert ($leaks.Count -eq 0) "write symbols leaked into b3_play.exe: $($leaks -join ', ')"

$needRead = @('neuro_io_open','neuro_io_block_data','neuro_io_mapping_is_read_only',
              'neuro_mem_load','neuro_dec_load','neuro_dec_score',
              'neuro_dec_argmax','neuro_prim_load')
$missingRead = @()
foreach ($s in $needRead) {
    if (-not ($playSyms.ContainsKey($s) -and $playSyms[$s] -ge 1)) { $missingRead += $s }
}
Write-Host ("  b3_play.exe read symbols present = {0}/{1}" -f ($needRead.Count - $missingRead.Count), $needRead.Count)
Assert ($missingRead.Count -eq 0) "read symbols missing from b3_play.exe: $($missingRead -join ', ')"

$trainSyms = Get-SymbolSections $m71
foreach ($s in @('neuro_mem_commit','neuro_b3_run','neuro_io_block_mut','neuro_dec_write','neuro_prim_write')) {
    Assert ($trainSyms.ContainsKey($s) -and $trainSyms[$s] -ge 1) "control: $s missing from b3_m71.exe"
}
Write-Host '  control: b3_m71.exe contains the write path' -ForegroundColor DarkGray

Write-Host '==> B4 source audit (play calls no write API)' -ForegroundColor Cyan
$playSrc = Get-Content -Raw (Join-Path $Tools 'b3_play.c')
$srcLeaks = @()
foreach ($s in $writeSyms) {
    if ($playSrc -match ('\b' + [regex]::Escape($s) + '\b')) { $srcLeaks += $s }
}
Write-Host ("  b3_play.c write API mentions = {0}" -f $srcLeaks.Count)
Assert ($srcLeaks.Count -eq 0) "b3_play.c references write API: $($srcLeaks -join ', ')"

Write-Host '==> B6 ref/b3 untouched' -ForegroundColor DarkGray
# 只锁定 B3 参考实现；S1 的 primitive_chain.py 改动不影响 M7.2 的 ABI。
$gitRef = & git -C $Root status --porcelain -- ref/b3/spiking_dialogue.py 2>$null
Assert ([string]::IsNullOrWhiteSpace(($gitRef -join ''))) 'ref/b3/spiking_dialogue.py modified'

Write-Host ''
Write-Host '==> M7.2 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
