param(
    [int]$Steps = 360000,
    [string]$OutRoot = "ref\sannac\runs_360",
    [int]$Threads = 2
)

$ErrorActionPreference = "Stop"
$py = "E:\python\python.exe"
$script = "ref\sannac\train_eval.py"

$jobs = @(
    @{ arm = "tanh"; seed = 404 },
    @{ arm = "tanh"; seed = 707 },
    @{ arm = "tanh"; seed = 111 },
    @{ arm = "tanh"; seed = 222 },
    @{ arm = "tanh"; seed = 555 },
    @{ arm = "tanh"; seed = 999 },
    @{ arm = "relu"; seed = 111 },
    @{ arm = "relu"; seed = 222 },
    @{ arm = "relu"; seed = 555 },
    @{ arm = "relu"; seed = 999 }
)

$procs = @()
foreach ($j in $jobs) {
    $out = Join-Path (Join-Path $OutRoot $j.arm) $j.seed
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $log = Join-Path $out "train.log"
    $err = Join-Path $out "train.err.log"
    $argList = @($script, "--seed", $j.seed, "--steps", $Steps, "--out", $out,
        "--threads", $Threads, "--actor", "mlp", "--act", $j.arm)
    Write-Host "launch $($j.arm)/$($j.seed) -> $out"
    $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory (Get-Location) `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -NoNewWindow
    $procs += $p
}

foreach ($p in $procs) { $p.WaitForExit() }
Write-Host "all 360k repro processes exited"
& $py ref\sannac\summarize_360.py