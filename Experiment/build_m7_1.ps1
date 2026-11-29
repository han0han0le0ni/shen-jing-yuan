# M7.1 build + acceptance: B3 memory slots + sleep replay + idf readout in C.
# Usage: powershell -ExecutionPolicy Bypass -File build_m7_1.ps1
# Pre-registration: audit/m7_1_prereg_2026-11-29.md (A0-A7).
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Work  = Join-Path $env:TEMP ("neuro_m71_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$OutDir = Join-Path $Root 'data\b3\spiking'
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }
function Parse-Metric($lines) {
    $line = @($lines | Where-Object { $_ -match '^METRIC ' }) | Select-Object -Last 1
    if (-not $line) { throw "no METRIC line: $($lines -join ' | ')" }
    return ($line.Substring(7) | ConvertFrom-Json)
}

Write-Host '==> A6 frozen input hashes' -ForegroundColor DarkGray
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

Write-Host '==> build' -ForegroundColor Cyan
$exe = Join-Path $Work 'b3_m71.exe'
& gcc -O2 -Wall -Wextra -std=c11 -I $Core -I $Rt `
    (Join-Path $Tools 'b3_m71.c') `
    (Join-Path $Rt 'neuro_b3.c') `
    (Join-Path $Rt 'neuro_mem.c') `
    (Join-Path $Rt 'neuro_decode.c') `
    (Join-Path $Rt 'neuro_sleep.c') `
    (Join-Path $Rt 'neuro_prim.c') `
    (Join-Path $Rt 'neuro_b3_state.c') `
    (Join-Path $Core 'neuro_io.c') `
    (Join-Path $Core 'seed_bundle.c') `
    (Join-Path $Core 'config_digest.c') `
    -o $exe -lm -lpsapi
if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }

Write-Host '==> A6 container layout + format_version' -ForegroundColor Cyan
$probe = Join-Path $Work 'probe.neuro'
& $exe build $probe 2001 | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'probe build failed' }
$ins = & $exe inspect $probe
$ins | ForEach-Object { Write-Host "  $_" }
Assert (@($ins | Where-Object { $_ -match 'format_version=1 block_count=5' }).Count -eq 1) 'format_version/block_count mismatch'
$types = @($ins | Where-Object { $_ -match 'INFO block type=' } | ForEach-Object {
    [int]([regex]::Match($_, 'type=(\d+)').Groups[1].Value) })
$types = @($types | Sort-Object)
Assert (($types -join ',') -eq '2,3,6,7,9') "unexpected block types: $($types -join ',')"
# 只锁定 M7.1 的 Python 参考实现；S1 对 primitive_chain.py 的改动不影响 B3 口径。
$gitRef = & git -C $Root status --porcelain -- ref/b3/spiking_dialogue.py 2>$null
Assert ([string]::IsNullOrWhiteSpace(($gitRef -join ''))) 'ref/b3/spiking_dialogue.py modified'

Write-Host '==> A3 determinism (same seed, two independent processes)' -ForegroundColor Cyan
$c1 = Join-Path $Work 'c1.neuro'
$c2 = Join-Path $Work 'c2.neuro'
& $exe build $c1 2001 | Out-Null
& $exe build $c2 2001 | Out-Null
$h1 = (Get-FileHash -Algorithm SHA256 $c1).Hash
$h2 = (Get-FileHash -Algorithm SHA256 $c2).Hash
Assert ($h1 -eq $h2) 'container build is not deterministic'
Write-Host "  build sha256 identical ($($h1.Substring(0,16)))"

$a3a = Join-Path $Work 'a3a.neuro'
$a3b = Join-Path $Work 'a3b.neuro'
Copy-Item $c1 $a3a
Copy-Item $c1 $a3b
$m_a = Parse-Metric (& $exe train $a3a --seed 2001)
$m_b = Parse-Metric (& $exe train $a3b --seed 2001)
$cmpFields = @('before','after','ece_before','ece_after','temp_before','temp_after',
               'clean_before','clean_after','clean_inter','noisy_inter',
               'writes','writes_online','writes_sleep','writes_refresh',
               'mean_rate_top','active_units','crc_w','crc_slots','crc_dec')
foreach ($f in $cmpFields) {
    Assert ($m_a.$f -eq $m_b.$f) "A3 mismatch in $f : $($m_a.$f) vs $($m_b.$f)"
}
Assert ((($m_a.writes_round -join ',') -eq ($m_b.writes_round -join ','))) 'A3 writes_round mismatch'
Write-Host "  metrics + block CRCs identical (after=$($m_a.after) crc_w=$($m_a.crc_w))"

Write-Host '==> A4 memory-slot sufficiency (checkpoint -> resume)' -ForegroundColor Cyan
$full = Join-Path $Work 'a4full.neuro'
Copy-Item $c1 $full
$m_full = Parse-Metric (& $exe train $full --seed 2001)

$onl = Join-Path $Work 'a4online.neuro'
$ckpt = Join-Path $Work 'a4ckpt.neuro'
Copy-Item $c1 $onl
$m_onl = Parse-Metric (& $exe train $onl --seed 2001 --online-only --ckpt $ckpt)
Assert ($m_onl.stage -eq 1) "online checkpoint stage != 1 ($($m_onl.stage))"

$res = Join-Path $Work 'a4resume.neuro'
Copy-Item $ckpt $res
$m_res = Parse-Metric (& $exe resume $res --seed 2001)
$cmpA4 = @('before','after','ece_before','ece_after','temp_before','temp_after',
           'clean_after','clean_inter','noisy_inter',
           'writes_sleep','writes_refresh','crc_w','crc_slots','crc_dec')
foreach ($f in $cmpA4) {
    Assert ($m_full.$f -eq $m_res.$f) "A4 mismatch in $f : $($m_full.$f) vs $($m_res.$f)"
}
Assert ((($m_full.writes_round -join ',') -eq ($m_res.writes_round -join ','))) 'A4 writes_round mismatch'
Write-Host "  resume == in-memory (after=$($m_res.after) crc_w=$($m_res.crc_w))"

$bad1 = Join-Path $Work 'bad_zeroed.neuro'
Copy-Item $ckpt $bad1
& $exe corrupt-slots $bad1 | Out-Null
$savedEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$null = & $exe resume $bad1 --seed 2001 2>$null
$rcZero = $LASTEXITCODE
$ErrorActionPreference = $savedEap
Assert ($rcZero -ne 0) 'resume accepted a zeroed memory-slot block'
Write-Host "  zeroed slots rejected (exit=$rcZero)"

$bad2 = Join-Path $Work 'bad_stripped.neuro'
& $exe strip $ckpt $bad2 | Out-Null
$ErrorActionPreference = 'Continue'
$null = & $exe resume $bad2 --seed 2001 2>$null
$rcStrip = $LASTEXITCODE
$ErrorActionPreference = $savedEap
Assert ($rcStrip -ne 0) 'resume accepted a container without memory slots'
Write-Host "  missing slots rejected (exit=$rcStrip)"

Write-Host '==> A0 anchor integrity' -ForegroundColor Cyan
$anchorPath = Join-Path $OutDir 'm71_anchor_s10.jsonl'
Assert (Test-Path $anchorPath) 'anchor JSONL missing'
$anchorHash = (Get-FileHash -Algorithm SHA256 $anchorPath).Hash.ToLower()
Assert ($anchorHash -eq 'fe6d4b5f5ff98a3fcedf88e37d918590cb7d71f2d688b03c7d833766420cfee7') "anchor SHA-256 changed: $anchorHash"
Write-Host "  anchor sha256 ok ($($anchorHash.Substring(0,16)))"
$anchor = @{}
foreach ($rec in (Get-Content $anchorPath | ForEach-Object { $_ | ConvertFrom-Json })) {
    if ($rec.kind -eq 'final') { $anchor[[int]$rec.seed] = $rec }
}
Assert ($anchor.Count -eq 10) "anchor final records != 10 ($($anchor.Count))"

Write-Host '==> A1/A2/A5/A7 10 seeds (2001-2010)' -ForegroundColor Cyan
$rows = New-Object System.Collections.ArrayList
$cPath = Join-Path $OutDir 'm71_c_s10.jsonl'
Remove-Item -Force $cPath -ErrorAction SilentlyContinue
foreach ($seed in 2001..2010) {
    $ct = Join-Path $Work ("s$seed.neuro")
    & $exe build $ct $seed | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "build failed for seed $seed" }
    $m = Parse-Metric (& $exe train $ct --seed $seed)
    Assert ($m.stage -eq 3) "seed $seed did not reach stage 3"
    [void]$rows.Add($m)
    ($m | ConvertTo-Json -Compress -Depth 5) | Add-Content -Path $cPath
    Write-Host ("  seed {0}  after={1:N4}  clean_bf={2:N4}  clean_af={3:N4}  ece={4:N4}  writes={5}" -f `
        $seed, $m.after, $m.clean_before, $m.clean_after, $m.ece_after, $m.writes)
    Remove-Item -Force $ct -ErrorAction SilentlyContinue
}

$meanC = ($rows | Measure-Object -Property after -Average).Average
$minC  = ($rows | Measure-Object -Property after -Minimum).Minimum
$maxC  = ($rows | Measure-Object -Property after -Maximum).Maximum
$meanPy = 0.0
foreach ($seed in 2001..2010) { $meanPy += $anchor[$seed].after }
$meanPy = $meanPy / 10.0

$diffs = @()
foreach ($seed in 2001..2010) {
    $c = $rows | Where-Object { $_.seed -eq $seed } | Select-Object -First 1
    $diffs += [double]$c.after - [double]$anchor[$seed].after
}
$meanD = ($diffs | Measure-Object -Average).Average
$ss = 0.0
foreach ($d in $diffs) { $ss += ($d - $meanD) * ($d - $meanD) }
$sd = [math]::Sqrt($ss / 9.0)
$ciHalf = 2.262157 * $sd / [math]::Sqrt(10.0)

Write-Host '--- paired per-seed (C - Python) ---'
for ($i = 0; $i -lt 10; $i++) {
    $seed = 2001 + $i
    $c = $rows | Where-Object { $_.seed -eq $seed } | Select-Object -First 1
    Write-Host ("  {0}  C={1:N3}  Py={2:N3}  diff={3:+0.000;-0.000;0.000}" -f `
        $seed, $c.after, $anchor[$seed].after, $diffs[$i])
}

$a1 = [math]::Abs($meanD) -le 0.02
$a2 = ($meanC -ge 0.85) -and (@($rows | Where-Object { $_.after -ge 0.70 }).Count -eq 10)
$meanEce = ($rows | Measure-Object -Property ece_after -Average).Average
$meanCb  = ($rows | Measure-Object -Property clean_before -Average).Average
$meanCa  = ($rows | Measure-Object -Property clean_after -Average).Average
$meanCi  = ($rows | Measure-Object -Property clean_inter -Average).Average
$meanNi  = ($rows | Measure-Object -Property noisy_inter -Average).Average
$meanWr  = ($rows | Measure-Object -Property writes -Average).Average
$meanWall= ($rows | Measure-Object -Property wall_ms -Average).Average
$meanRss = ($rows | Measure-Object -Property rss_peak_mb -Average).Average
$containerBytes = $rows[0].container_bytes

Write-Host ''
Write-Host '--- A1/A2 ---'
Write-Host ("  C mean  = {0:N4}  (min {1:N3}, max {2:N3})" -f $meanC, $minC, $maxC)
Write-Host ("  Py mean = {0:N4}" -f $meanPy)
Write-Host ("  mean diff = {0:+0.0000;-0.0000;0.0000}  95% CI [{1:+0.0000;-0.0000;0.0000}, {2:+0.0000;-0.0000;0.0000}]" -f $meanD, ($meanD-$ciHalf), ($meanD+$ciHalf))
Write-Host ("  A1 |mean diff| <= 0.02 : {0}" -f $(if ($a1) { 'PASS' } else { 'FAIL' }))
Write-Host ("  A2 mean >= 0.85, 10/10 >= 0.70 : {0}" -f $(if ($a2) { 'PASS' } else { 'FAIL' }))
Write-Host '--- A5 mechanism readout (means) ---'
Write-Host ("  ece_after={0:N4}  clean_before={1:N4}  clean_after={2:N4}  clean_inter={3:N4}  noisy_inter={4:N4}" -f $meanEce,$meanCb,$meanCa,$meanCi,$meanNi)
Write-Host ("  writes={0:N1}  mean_rate_top={1:N4}  active_units={2:N1}" -f $meanWr, (($rows | Measure-Object -Property mean_rate_top -Average).Average), (($rows | Measure-Object -Property active_units -Average).Average))
Write-Host '--- A7 cost (report only) ---'
Write-Host ("  train wall={0:N0} ms/seed   container={1:N0} bytes   peak RSS={2:N1} MB" -f $meanWall, $containerBytes, $meanRss)
Write-Host ("  C JSONL -> {0}" -f $cPath)

if (-not ($a1 -and $a2)) { Write-Host '==> M7.1 FAIL' -ForegroundColor Red; exit 1 }
Write-Host '==> M7.1 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
