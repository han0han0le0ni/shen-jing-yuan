param(
    [int]$Steps = 120000,
    [string]$Seeds = "303,808",
    [string]$OutRoot = "ref\sannac\runs_smooth",
    [int]$Threads = 3
)

$ErrorActionPreference = "Stop"
$py = "E:\python\python.exe"
$script = "ref\sannac\train_eval.py"

$configs = @(
    @{ name = "HARD"; extra = @("--actor", "mlp", "--act", "hardtanh") },
    @{ name = "SIG";  extra = @("--actor", "mlp", "--act", "sigmoid") }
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
Write-Host "all smoothness processes exited"
& $py ref\sannac\summarize_ablation.py --root $OutRoot