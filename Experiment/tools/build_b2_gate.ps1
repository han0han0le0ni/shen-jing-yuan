# R4（2026-11-28）：独立副本核心的构建入口。
# 只编译 gate 副本；冻结文件 brain_b2/benchmark2_core.c/h、host_b2/benchmark2_host.cpp
# 与 benchmark2.exe 一行不改（见 audit/b2_r4_prereg_2026-11-28.md §1）。
# 用法：powershell -ExecutionPolicy Bypass -File tools\build_b2_gate.ps1
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$obj  = Join-Path $env:TEMP 'snn_audit\obj'
New-Item -ItemType Directory -Force -Path $obj | Out-Null

foreach ($tool in @('gcc', 'g++')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Missing compiler: $tool"
    }
}

$cc = @('-O2', '-Wall', '-Wextra')
Write-Host '==> R4 gate core (C)' -ForegroundColor Cyan
& gcc @cc '-c' (Join-Path $root 'brain_b2\benchmark2_gate_core.c') '-o' (Join-Path $obj 'b2_gate_core.o')
if ($LASTEXITCODE -ne 0) { throw "gate core compile failed ($LASTEXITCODE)" }

Write-Host '==> R4 gate host (C++)' -ForegroundColor Cyan
& g++ @cc '-c' (Join-Path $root 'host_b2\benchmark2_gate_host.cpp') '-o' (Join-Path $obj 'b2_gate_host.o')
if ($LASTEXITCODE -ne 0) { throw "gate host compile failed ($LASTEXITCODE)" }

Write-Host '==> R4 gate link' -ForegroundColor Cyan
& g++ (Join-Path $obj 'b2_gate_core.o') (Join-Path $obj 'b2_gate_host.o') '-o' (Join-Path $root 'benchmark2_gate.exe') '-lm'
if ($LASTEXITCODE -ne 0) { throw "gate link failed ($LASTEXITCODE)" }

Write-Host 'Build OK: benchmark2_gate.exe' -ForegroundColor Green
Get-Item (Join-Path $root 'benchmark2_gate.exe') | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
