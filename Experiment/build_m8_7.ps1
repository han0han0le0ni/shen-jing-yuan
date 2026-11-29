# M8.7: Rust .neuro probe PoC acceptance (R1-R6).
# Usage: powershell -ExecutionPolicy Bypass -File build_m8_7.ps1
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Core  = Join-Path $Root 'core'
$Rt    = Join-Path $Root 'runtime'
$Tools = Join-Path $Root 'tools'
$Rust  = Join-Path $Root 'rust\neuro_probe'
$Work  = Join-Path $env:TEMP ("neuro_m87_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

if (-not (Get-Command gcc -ErrorAction SilentlyContinue)) { throw 'Missing compiler: gcc' }
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw 'Missing cargo' }
function Assert($cond, $msg) { if (-not $cond) { throw $msg } }

$frozen = [ordered]@{
    'brain_b2\benchmark2_core.c' = '827C7083E2E44131'
    'brain_b2\benchmark2_core.h' = 'B83D69EB557F2147'
    'host_b2\benchmark2_host.cpp'= '5F55F2DB97FF748D'
    'core\container_neuro.h'     = 'F36110F6D7A66BD1'
    'core\neuro_types.h'         = '10423E94417F3D0E'
    'core\seed_bundle.c'         = '8660D004EF21A093'
}
foreach ($k in $frozen.Keys) {
    $h = (Get-FileHash -Algorithm SHA256 (Join-Path $Root $k)).Hash
    Assert ($h.Substring(0,16) -eq $frozen[$k]) "frozen hash changed: $k"
}

Write-Host '==> R1 cargo build (offline)' -ForegroundColor Cyan
Push-Location $Rust
& cargo build --release --offline
$rc = $LASTEXITCODE
Pop-Location
Assert ($rc -eq 0) 'cargo build failed'
$probe = Join-Path $Rust 'target\release\neuro_probe.exe'
Assert (Test-Path $probe) 'probe binary missing'

Write-Host '==> build C tools' -ForegroundColor Cyan
$bd = Join-Path $Work 'bench_dyn.exe'
$nr = Join-Path $Work 'neuro_run.exe'
$common = @((Join-Path $Rt 'neuro_dyn.c'), (Join-Path $Core 'neuro_io.c'),
            (Join-Path $Core 'seed_bundle.c'), (Join-Path $Core 'config_digest.c'))
$ca = @('-O2','-std=c11','-I',$Core,'-I',$Rt,(Join-Path $Tools 'bench_dyn.c')) + $common + @('-o',$bd,'-lm')
& gcc $ca
Assert ($LASTEXITCODE -eq 0) 'gcc bench_dyn failed'
$nrSrc = @((Join-Path $Tools 'neuro_run.c'),
           (Join-Path $Rt 'neuro_b3.c'), (Join-Path $Rt 'neuro_b3_state.c'),
           (Join-Path $Rt 'neuro_mem.c'), (Join-Path $Rt 'neuro_sleep.c'),
           (Join-Path $Rt 'neuro_decode.c'), (Join-Path $Rt 'neuro_prim.c'),
           (Join-Path $Rt 'neuro_health.c'), (Join-Path $Rt 'neuro_dyn.c'),
           (Join-Path $Core 'neuro_io.c'), (Join-Path $Core 'seed_bundle.c'),
           (Join-Path $Core 'config_digest.c'), (Join-Path $Core 'neuro_ckpt_gen.c'))
$cb = @('-O2','-std=c11','-I',$Core,'-I',$Rt) + $nrSrc + @('-o',$nr,'-lm')
& gcc $cb
Assert ($LASTEXITCODE -eq 0) 'gcc neuro_run failed'

function Get-RustLines($path, [ref]$code) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $out = @(& $probe $path 2>&1 | ForEach-Object { "$_" })
    $code.Value = $LASTEXITCODE
    $ErrorActionPreference = $old
    return $out
}

# ---------------- R2: small container ----------------
Write-Host '==> R2 small container' -ForegroundColor Cyan
$small = Join-Path $Work 'small.neuro'
$bout = (& $bd build $small --neurons 1024 --fan-in 4 2>&1 | ForEach-Object { "$_" })
Assert ($LASTEXITCODE -eq 0) "bench_dyn build failed: $bout"
$built = ($bout | Where-Object { $_ -match '^OK built ' } | Select-Object -First 1)
Assert ($built) 'no built line'
if ($built -notmatch 'bytes=(\d+) crc=([0-9a-f]{8})') { throw 'parse built line failed' }
$bytes = [int64]$Matches[1]; $ccrc = $Matches[2]

$code = 0
$rl = Get-RustLines $small ([ref]$code)
Assert ($code -eq 0) "R2 probe failed: $($rl -join ' ')"

$okLine = ($rl | Where-Object { $_ -match '^OK ' } | Select-Object -First 1)
$blk    = ($rl | Where-Object { $_ -match '^BLK type=3 ' } | Select-Object -First 1)
Assert ($okLine -and $blk) 'R2 missing OK/BLK'
if ($okLine -notmatch 'size=(\d+)') { throw 'parse size failed' }
$rustSize = [int64]$Matches[1]
Assert ($rustSize -eq $bytes) 'R2 total size != C bytes'
if ($blk -notmatch 'offset=(\d+) comp=(\d+) raw=(\d+) count=(\d+) elem=(\d+) crc=([0-9a-f]{8})') { throw 'parse blk failed' }
$roff = [int64]$Matches[1]; $rraw = [int64]$Matches[3]
Assert ($rraw -eq ($rustSize - $roff)) 'R2 block raw != size-offset'
Assert ($Matches[6] -eq $ccrc) 'R2 crc != C crc'
Write-Host ("  R2 pass: bytes={0} crc={1}" -f $bytes, $ccrc)

# ---------------- R3: B3 container ----------------
Write-Host '==> R3 B3 container' -ForegroundColor Cyan
$b3 = Join-Path $Work 'b3.neuro'
& $nr build $b3 --seed 2001 | Select-Object -Last 1
Assert ($LASTEXITCODE -eq 0) 'neuro_run build failed'

$code = 0
$rl3 = Get-RustLines $b3 ([ref]$code)
Assert ($code -eq 0) "R3 probe failed: $($rl3 -join ' ')"
$blocks = @{}
foreach ($l in $rl3) {
    if ($l -match '^BLK type=(\d+) flags=(\d+) offset=(\d+) comp=(\d+) raw=(\d+)') {
        $blocks[[int]$Matches[1]] = @{ off=[int64]$Matches[3]; comp=[int64]$Matches[4]; raw=[int64]$Matches[5] }
    }
}
Assert ($blocks.Count -eq 5) 'R3 block count != 5'
$expect = @{ 2=64; 3=138969088; 6=32837588; 7=360496; 9=320 }
foreach ($t in $expect.Keys) {
    Assert ($blocks.ContainsKey($t)) "R3 missing block $t"
    Assert ($blocks[$t].comp -eq $expect[$t]) ("R3 block {0} size {1} != {2}" -f $t, $blocks[$t].comp, $expect[$t])
}
Write-Host '  R3 pass: 5 blocks, sizes match M7.1'

# ---------------- R4: corruption rejected ----------------
Write-Host '==> R4 corruption' -ForegroundColor Cyan
$bad = Join-Path $Work 'bad.neuro'
Copy-Item $b3 $bad
$bOffset = $blocks[3].off + 1000
$fs = [System.IO.File]::Open($bad, 'Open', 'ReadWrite')
$fs.Position = $bOffset
$b = $fs.ReadByte()
$fs.Position = $bOffset
$fs.WriteByte(($b -bxor 0xFF))
$fs.Close()

$code = 0
$null = Get-RustLines $bad ([ref]$code)
Assert ($code -eq 5) "R4 rust exit $code != 5"
$old = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $nr stats $bad 2>&1 | Out-Null
$statsRc = $LASTEXITCODE
$ErrorActionPreference = $old
Assert ($statsRc -ne 0) 'R4 C stats accepted corrupt container'
Write-Host '  R4 pass: rust=5, C stats=nonzero'

# ---------------- R5: read-only ----------------
$shaBefore = (Get-FileHash -Algorithm SHA256 $b3).Hash
$null = Get-RustLines $b3 ([ref]$code)
Assert ($code -eq 0) 'R5 probe failed'
$shaAfter = (Get-FileHash -Algorithm SHA256 $b3).Hash
Assert ($shaBefore -eq $shaAfter) 'R5 container modified'
Write-Host "  R5 pass: sha=$($shaBefore.Substring(0,16))"

Write-Host ''
Write-Host '==> M8.7 PASS' -ForegroundColor Green
Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
