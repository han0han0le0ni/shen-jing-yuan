# R4（2026-11-28）：10 seed × 4 臂批跑（冻结协议 + 门控副本）。
# 用法：powershell -ExecutionPolicy Bypass -File tools\run_r4_gate.ps1
#       [-Arms b0,g1,g2,g3] [-Seeds 101,202,...] [-Parallel 8]
param(
    [string]$Arms = 'b0,g1,g2,g3',
    [string]$Seeds = '101,202,303,404,505,606,707,808,909,1010',
    [int]$Parallel = 8,
    [int]$Episodes = 320,
    [int]$EvalEpisodes = 20,
    [int]$GateRec = 0,
    [int]$Fwd = 0,
    [string]$Base = 'data_b2\r4_gate'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe  = Join-Path $root 'benchmark2_gate.exe'
$base = Join-Path $root $Base
if (-not (Test-Path $exe)) { throw "missing $exe (run tools\build_b2_gate.ps1)" }

$armList  = @($Arms.Split(',')  | Where-Object { $_.Trim() -ne '' } | ForEach-Object { $_.Trim() })
$seedList = @($Seeds.Split(',') | Where-Object { $_.Trim() -ne '' } | ForEach-Object { [int]$_.Trim() })
$mode = @{ b0 = 0; g1 = 1; g2 = 2; g3 = 3; g3r = 3; fwd = 0 }

$queue = @()
foreach ($a in $armList) {
    $dir = Join-Path $base $a
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($s in $seedList) { $queue += [pscustomobject]@{ Arm = $a; Seed = $s; Dir = $dir } }
}

$i = 0
while ($i -lt $queue.Count) {
    $batch = $queue[$i..([Math]::Min($i + $Parallel - 1, $queue.Count - 1))]
    $procs = @()
    foreach ($j in $batch) {
        $gm = $mode[$j.Arm]
        $out = Join-Path $j.Dir ("r4_{0}_s{1}.csv" -f $j.Arm, $j.Seed)
        $gs  = Join-Path $j.Dir ("gate_stats_{0}_s{1}.json" -f $j.Arm, $j.Seed)
        $fs  = Join-Path $j.Dir ("fwd_stats_{0}_s{1}.json" -f $j.Arm, $j.Seed)
        $log = Join-Path $j.Dir ("log_{0}_s{1}.txt" -f $j.Arm, $j.Seed)
        $err = Join-Path $j.Dir ("err_{0}_s{1}.txt" -f $j.Arm, $j.Seed)
        if (Test-Path $out) {
            Write-Host ("skip {0} s{1} (exists)" -f $j.Arm, $j.Seed)
            continue
        }
        $args = @('--preset','m2','--decode-mode','wta','--wta-k','1','--reward-mode','potential',
                  '--episodes',"$Episodes",'--eval-episodes',"$EvalEpisodes",'--seed',"$($j.Seed)",
                  '--eprop','--eprop-scope','all','--eprop-alpha','0.3','--eprop-lr','1e-5',
                  '--gate-mode',"$gm",'--gate-lr','1e-5',
                  '--gate-stats',$gs,'--out',$out)
        if ($GateRec -ne 0) { $args += @('--gate-rec', "$GateRec") }
        if ($Fwd -ne 0) { $args += @('--fwd-mode', "$Fwd", '--fwd-stats', $fs) }
        $p = Start-Process -FilePath $exe -ArgumentList $args -WindowStyle Hidden -PassThru `
             -RedirectStandardOutput $log -RedirectStandardError $err
        $procs += $p
        Write-Host ("launched {0} s{1} pid={2}" -f $j.Arm, $j.Seed, $p.Id)
    }
    if ($procs.Count -gt 0) { $procs | Wait-Process }
    $i += $Parallel
}
Write-Host "ALL DONE"
