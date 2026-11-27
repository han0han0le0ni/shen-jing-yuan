param(
    [int]$Steps = 360000,
    [string]$Seeds = "303,404,707,808",
    [string]$OutRoot = "ref\sac_her\runs",
    [int]$Threads = 2,
    [string]$RewardMode = "dense"
)

$ErrorActionPreference = "Stop"
$py = "E:\python\python.exe"
$script = "ref\sac_her\train_eval.py"
$procs = @()

foreach ($s in $Seeds.Split(",")) {
    $out = Join-Path $OutRoot $s.Trim()
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $log = Join-Path $out "train.log"
    $err = Join-Path $out "train.err.log"
    $argList = @($script, "--seed", $s.Trim(), "--steps", $Steps, "--out", $out, "--threads", $Threads, "--reward-mode", $RewardMode)
    Write-Host "launch seed $($s.Trim()) -> $out"
    $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory (Get-Location) `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
    $procs += $p
}

foreach ($p in $procs) { $p.WaitForExit() }
Write-Host "all training processes exited"

& $py ref\sac_her\summarize.py --root $OutRoot
