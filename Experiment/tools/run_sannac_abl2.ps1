param(
    [int]$Steps = 120000,
    [string]$Seeds = "303,808",
    [string]$OutRoot = "ref\sannac\runs_abl2",
    [int]$Threads = 2
)

$ErrorActionPreference = "Stop"
$py = "E:\python\python.exe"
$script = "ref\sannac\train_eval.py"

$configs = @(
    @{ name = "MLP"; extra = @("--actor", "mlp") },
    @{ name = "A2";  extra = @("--spike-steps", "8", "--decay", "0.5", "--alpha", "2") },
    @{ name = "A8";  extra = @("--spike-steps", "8", "--decay", "0.5", "--alpha", "8") },
    @{ name = "A16"; extra = @("--spike-steps", "8", "--decay", "0.5", "--alpha", "16") }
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
Write-Host "all abl2 processes exited"
& $py ref\sannac\summarize_ablation.py --root $OutRoot