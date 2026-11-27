# B2-RSC/HER screening batch (2026-11-26, prereg audit/b2_rsc_her_prereg_2026-11-26.md)
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\tools\run_b2_rscher.ps1 -Rsc 1 -Her 0 -OutDir data_b2/rscher/c
#   powershell -ExecutionPolicy Bypass -File .\tools\run_b2_rscher.ps1 -Rsc 0 -Her 1 -OutDir data_b2/rscher/h
#   powershell -ExecutionPolicy Bypass -File .\tools\run_b2_rscher.ps1 -Rsc 1 -Her 1 -OutDir data_b2/rscher/ch
# Single-variable: everything except --rsc/--her matches the official e-prop B arm.
# Eval 20 episodes still use official targets and official start pose.
param(
    [int]$Rsc = 1,
    [int]$Her = 0,
    [string]$Seeds = '303,404,707,808',
    [int]$Episodes = 320,
    [int]$EvalEpisodes = 20,
    [string]$OutDir = 'data_b2/rscher/run'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$exe = Join-Path $root 'benchmark2.exe'
$dir = Join-Path $root $OutDir
New-Item -ItemType Directory -Force -Path $dir | Out-Null

foreach ($s in $Seeds.Split(',')) {
    $tag = "r${Rsc}h${Her}_s$s"
    $a = @('--preset', 'm2', '--decode-mode', 'wta', '--wta-k', '1', '--reward-mode', 'potential',
           '--episodes', "$Episodes", '--eval-episodes', "$EvalEpisodes", '--seed', "$s",
           '--eprop', '--eprop-scope', 'all', '--eprop-alpha', '0.3', '--eprop-lr', '1e-5',
           '--trace-stride', '20')
    if ($Rsc -eq 1) { $a += @('--rsc', '--rsc-anneal', '240', '--rsc-offset', '0.5', '--rsc-near-frac', '0.5') }
    if ($Her -eq 1) { $a += @('--her', '--her-p', '0.5', '--her-buf', '32') }
    $a += @('--out', (Join-Path $dir "$tag.csv"))
    Start-Process -FilePath $exe -ArgumentList $a -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $dir "log_$tag.txt") `
        -RedirectStandardError  (Join-Path $dir "err_$tag.txt")
    Write-Host "launched $tag"
}

$n = 0
while ($n -lt 600) {
    $running = (Get-Process benchmark2 -ErrorAction SilentlyContinue | Measure-Object).Count
    if ($running -eq 0) { break }
    Start-Sleep -Seconds 5
    $n++
}
Write-Host ("waited ~{0}s" -f ($n * 5))
Write-Host "== medR(eval) / medD(eval) / near-origin arrivals per seed =="
Get-ChildItem (Join-Path $dir '*.csv') | Sort-Object Name | ForEach-Object {
    $rows = @(Import-Csv $_.FullName | Where-Object { $_.is_eval -eq '1' })
    $ev = @($rows | ForEach-Object { [double]$_.dist_ratio } | Sort-Object)
    if ($ev.Count -gt 0) {
        $med = [math]::Round(($ev[[int][math]::Floor(($ev.Count-1)/2)] + $ev[[int][math]::Ceiling(($ev.Count-1)/2)])/2, 4)
        $dd = @($rows | ForEach-Object { [double]$_.final_dist } | Sort-Object)
        $medD = [math]::Round(($dd[[int][math]::Floor(($dd.Count-1)/2)] + $dd[[int][math]::Ceiling(($dd.Count-1)/2)])/2, 4)
        $arr = @($rows | Where-Object { $_.arrived -eq '1' }).Count
        $near = @($rows | Where-Object { [math]::Sqrt([double]$_.target_x*[double]$_.target_x + [double]$_.target_y*[double]$_.target_y) -lt 0.5 })
        $nearArr = @($near | Where-Object { $_.arrived -eq '1' }).Count
        Write-Host ("{0}: medR={1} medD={2} arrived={3}/{4} near(|t|<0.5)={5}/{6}" -f $_.Name, $med, $medD, $arr, $ev.Count, $nearArr, $near.Count)
    }
}
