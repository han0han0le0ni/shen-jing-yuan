param(
    [int]$Steps = 120000,
    [string]$Seeds = "303,808",
    [string]$OutRoot = "ref\sannac\runs_ablation",
    [int]$Threads = 3
)

$ErrorActionPreference = "Stop"
$py = "E:\python\python.exe"
$script = "ref\sannac\train_eval.py"

$configs = @(
    @{ name = "T1";   extra = @("--spike-steps", "1") },
    @{ name = "T4";   extra = @("--spike-steps", "4") },
    @{ name = "T8d8"; extra = @("--spike-steps", "8", "--decay", "0.8") }
)

$procs = @()
foreach ($cfg in $configs) {
    foreach ($s in $Seeds.Split(",")) {
        $seed = $s.Trim()
        $out = Join-Path (Join-Path $OutRoot $cfg.name) $seed
        New-Item -ItemType Directory -Force -Path $out | Out-Null
        $log = Join-Path $out "train.log"
        $err = Join-Path $out "train.err.log"
        $argList = @($script, "--seed", $seed, "--steps", $Steps, "--out", $out,
            "--threads", $Threads) + $cfg.extra
        Write-Host "launch $($cfg.name)/$seed -> $out"
        $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory (Get-Location) `
            -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
        $procs += $p
    }
}

foreach ($p in $procs) { $p.WaitForExit() }
Write-Host "all ablation processes exited"
& $py ref\sannac\summarize_ablation.py --root $OutRoot