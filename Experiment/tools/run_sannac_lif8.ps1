param(
    [int]$Steps = 360000,
    [string]$Seeds = "111,222,555,999",
    [string]$OutRoot = "ref\sannac\runs_lif8",
    [int]$Threads = 4
)

$ErrorActionPreference = "Stop"
$py = "E:\python\python.exe"
$script = "ref\sannac\train_eval.py"

$procs = @()
foreach ($s in $Seeds.Split(",")) {
    $seed = $s.Trim()
    $out = Join-Path $OutRoot $seed
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $log = Join-Path $out "train.log"
    $err = Join-Path $out "train.err.log"
    $argList = @($script, "--seed", $seed, "--steps", $Steps, "--out", $out,
        "--threads", $Threads, "--actor", "spiking")
    Write-Host "launch lif/$seed -> $out"
    $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory (Get-Location) `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
    $procs += $p
}

foreach ($p in $procs) { $p.WaitForExit() }
Write-Host "all lif8 processes exited"
& $py ref\sannac\summarize_lif8.py