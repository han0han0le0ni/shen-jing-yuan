# Link 契约 v1 codegen + 校验（L1-L8）。
# Usage: powershell -ExecutionPolicy Bypass -File build_link.ps1
# 预注册：audit/link_codegen_prereg_2026-11-30.md
# 边界：只生成临时 Python 绑定，不接生产路径；core/ 保持纯 C；不改运行时。
$ErrorActionPreference = 'Stop'

$Root  = $PSScriptRoot
$Spec  = Join-Path $Root 'spec\link.fbs'
$Tests = Join-Path $Root 'tests\link'
$Work  = Join-Path $env:TEMP ("neuro_link_" + $PID)
New-Item -ItemType Directory -Force -Path $Work | Out-Null

function Assert($cond, $msg) { if (-not $cond) { throw $msg } }

Write-Host '==> toolchain' -ForegroundColor DarkGray
$flatc = (Get-Command flatc -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $flatc) {
    $flatc = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter 'flatc.exe' -Recurse -ErrorAction SilentlyContinue |
              Select-Object -First 1).FullName
}
Assert ($flatc -and (Test-Path $flatc)) 'missing tool: flatc (install Google.flatbuffers)'
$py = (Get-Command python -ErrorAction SilentlyContinue | Select-Object -First 1).Source
Assert ($py) 'missing tool: python'
$flatcVer = (& $flatc --version | Out-String).Trim()
Write-Host ("  {0}" -f $flatcVer)
Write-Host ("  python {0}" -f (& $py --version))

Write-Host '==> L1 compile spec/link.fbs (python bindings, temp only)' -ForegroundColor Cyan
& $flatc --python -o $Work $Spec
Assert ($LASTEXITCODE -eq 0) "flatc failed ($LASTEXITCODE)"
$envFile = Join-Path $Work 'neuro\link\Envelope.py'
Assert (Test-Path $envFile) 'Envelope.py not generated'
Assert (Test-Path (Join-Path $Work 'neuro\link\PortCatalog.py')) 'PortCatalog.py not generated'
Write-Host '  generated neuro/link/*.py'

Write-Host '==> L0 committed bindings match flatc output' -ForegroundColor Cyan
$Gen = Join-Path $Root 'tools\link_runtime\gen'
Assert (Test-Path $Gen) 'missing committed bindings: tools/link_runtime/gen'
$workMap = @{}
Get-ChildItem $Work -Recurse -File | ForEach-Object {
    $workMap[$_.FullName.Substring($Work.Length).TrimStart('\')] = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash
}
$genMap = @{}
Get-ChildItem $Gen -Recurse -File | ForEach-Object {
    $genMap[$_.FullName.Substring($Gen.Length).TrimStart('\')] = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash
}
$missing = @($workMap.Keys | Where-Object { -not $genMap.ContainsKey($_) })
$extra   = @($genMap.Keys | Where-Object { -not $workMap.ContainsKey($_) })
$diff    = @($workMap.Keys | Where-Object { $genMap.ContainsKey($_) -and $workMap[$_] -ne $genMap[$_] })
Write-Host ("  generated={0} committed={1} missing={2} extra={3} diff={4}" -f `
    $workMap.Count, $genMap.Count, $missing.Count, $extra.Count, $diff.Count)
Assert (($missing.Count + $extra.Count + $diff.Count) -eq 0) 'committed bindings out of sync with flatc output'

Write-Host '==> L2-L8 contract tests' -ForegroundColor Cyan
$env:LINK_GEN = $Work
$env:PYTHONDONTWRITEBYTECODE = '1'
$out = @(& $py (Join-Path $Tests 'test_link_contract.py') 2>&1)
$code = $LASTEXITCODE
$out | ForEach-Object { Write-Host "  $_" }
Assert ($code -eq 0) "link contract tests failed (exit=$code)"
$summary = @($out | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' })
Assert ($summary.Count -eq 1) 'link tests did not report CHECKS n FAIL 0'

Write-Host '==> R1-R8 runtime semantics' -ForegroundColor Cyan
$out2 = @(& $py (Join-Path $Tests 'test_link_runtime.py') 2>&1)
$code2 = $LASTEXITCODE
$out2 | ForEach-Object { Write-Host "  $_" }
Assert ($code2 -eq 0) "link runtime tests failed (exit=$code2)"
$summary2 = @($out2 | Where-Object { $_ -match '^CHECKS \d+ FAIL 0$' })
Assert ($summary2.Count -eq 1) 'runtime tests did not report CHECKS n FAIL 0'

Write-Host '==> boundary (core runtime ref untouched)' -ForegroundColor DarkGray
$git = (Get-Command git -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if ($git) {
    $scoped = @(& $git -C $Root status --porcelain -- core runtime ref 2>$null)
    Write-Host ("  scoped status lines = {0}" -f $scoped.Count)
}

Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
Write-Host ''
Write-Host '==> Link PASS' -ForegroundColor Green
