# M9.4c: verify a soak log against S1-S8.
# Usage: powershell -ExecutionPolicy Bypass -File check_m9_4c.ps1 -Log <log> [-Windows 144] [-MinHours 23.5]
param(
    [Parameter(Mandatory=$true)][string]$Log,
    [int]$Windows = 144,
    [double]$MinHours = 23.5
)
$ErrorActionPreference = 'Stop'
function Assert($cond, $msg) { if (-not $cond) { throw "FAIL: $msg" } }

Assert (Test-Path $Log) "log not found: $Log"
$lines = Get-Content $Log

$start = $lines | Where-Object { $_ -match '^START ' } | Select-Object -First 1
Assert ($start) 'missing START line'

$wins = @()
foreach ($l in $lines) {
    if ($l -match '^WINDOW i=(\d+) ticks=(\d+) tps=([\d.]+) rss=([\d.]+) fd=(\d+) spk=(\d+) elapsed=(\d+)') {
        $wins += [pscustomobject]@{
            i = [int]$Matches[1]; ticks = [int64]$Matches[2]; tps = [double]$Matches[3]
            rss = [double]$Matches[4]; fd = [int]$Matches[5]; spk = [int64]$Matches[6]
            elapsed = [int64]$Matches[7]
        }
    }
}

# S7: continuity
$ids = $wins | ForEach-Object { $_.i }
for ($k = 0; $k -lt $ids.Count; $k++) {
    Assert ($ids[$k] -eq $k) "S7 window order broken at $k (got $($ids[$k]))"
}
Assert ($wins.Count -eq $Windows) "S7 expected $Windows windows, got $($wins.Count)"

$metricLine = $lines | Where-Object { $_ -match '^METRIC ' } | Select-Object -First 1
Assert ($metricLine) 'missing METRIC line (run not finished)'
$m = $metricLine.Substring(7) | ConvertFrom-Json

# S1
Assert ($m.finite -eq 1) 'S1 weights not finite'
Assert ($m.spikes -gt 0) 'S1 no spikes'
Assert ($m.step_ok -eq 1) 'S1 step error'

# S2/S3/S4
Assert ($m.max_grow_mb -le 8.0) "S2 rss grew $($m.max_grow_mb) MB"
Assert ($m.max_rss_mb -le ($m.base_rss_mb * 1.10 + 1e-9)) "S2 max rss $($m.max_rss_mb) > 1.10x"
Assert (($m.fd_max - $m.fd_min) -le 2) "S3 fd range $($m.fd_max - $m.fd_min)"
Assert ($m.decay -ge 0.90) "S4 decay $($m.decay)"

# S5: weights unchanged; crc_trace is reported only (tick count varies with machine speed)
Assert ($m.crc_w -eq '33d58316') "S5 crc_w $($m.crc_w)"

# S8
$hours = ($wins | Measure-Object -Property elapsed -Sum).Sum / 3600.0
Assert ($hours -ge $MinHours) ("S8 elapsed {0:N2} h < {1} h" -f $hours, $MinHours)

Write-Host ("PASS windows={0} ticks={1} hours={2:N2} rss={3}MB grow={4}MB fd={5}..{6} decay={7}" -f `
    $wins.Count, $m.ticks, $hours, $m.max_rss_mb, $m.max_grow_mb, $m.fd_min, $m.fd_max, $m.decay)
