# Background GPU telemetry for a live session.
#
#   .\host\gpu_log.ps1                        # 32 min, every 30 s -> logs\gpu_30min.csv
#   .\host\gpu_log.ps1 -Minutes 10 -Interval 5
#
# Runs nvidia-smi as a hidden process and redirects its stdout straight to a
# CSV file. Verified: the file grows while the process is still running, so a
# closed window or a crash still leaves all samples written so far. Stops by
# itself after the requested duration.
param(
    [string]$Out = "",
    [double]$Minutes = 32,
    [int]$Interval = 30
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $Out) { $Out = Join-Path $root "logs\gpu_30min.csv" }
$outDir = Split-Path -Parent $Out
if ($outDir) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }
if (Test-Path $Out) { Remove-Item $Out -Force }

$nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvsmi) {
    Write-Host "nvidia-smi not found in PATH" -ForegroundColor Red
    exit 1
}

$nvsArgs = @(
    "--query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used",
    "--format=csv",
    "-l", "$Interval"
)
$p = Start-Process -FilePath $nvsmi.Source -ArgumentList $nvsArgs `
    -RedirectStandardOutput $Out -PassThru -WindowStyle Hidden
Write-Host "GPU log -> $Out (every $Interval s, $Minutes min, pid $($p.Id))"
Write-Host "Leave this window open; it stops by itself."

$deadline = (Get-Date).AddMinutes($Minutes)
while (-not $p.HasExited -and (Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 500
}
if (-not $p.HasExited) {
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
}
$lines = 0
if (Test-Path $Out) { $lines = @(Get-Content $Out).Count - 1 }
Write-Host "GPU log stopped: $lines sample(s) in $Out"
