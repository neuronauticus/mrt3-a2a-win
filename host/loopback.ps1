# Cable loopback in one command.
#
#   .\host\loopback.ps1                        # 29 -> 25, 15 seconds, --shared
#   .\host\loopback.ps1 -Out 29 -In 30 -Seconds 15   # WDM-KS line input
#   .\host\loopback.ps1 -Out 29 -In 25 -Exclusive    # WASAPI exclusive (not
#                                                    # for the Realtek mic: 25
#                                                    # needs shared mode)
#   .\host\loopback.ps1 -SimulateMs 100        # self-test without a cable
#
# List devices first:  python -m host.app list --all
param(
    [string]$Out = "29",
    [string]$In = "25",
    [double]$Seconds = 15,
    [double]$SimulateMs = 0,
    [switch]$Exclusive
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

$py = $env:MRT3_PY
if (-not $py) {
    $py = Join-Path (Split-Path -Parent $root) "mrt3-probe-cu130\.venv\Scripts\python.exe"
}
if (-not (Test-Path $py)) {
    Write-Host "python not found: $py" -ForegroundColor Red
    Write-Host "set MRT3_PY to the venv python, e.g. `$env:MRT3_PY='C:\...\mrt3-probe-cu130\.venv\Scripts\python.exe'"
    exit 1
}

$env:PYTHONPATH = $root
$cmd = @("-m", "host.app", "latency", "--out", "$Out", "--in", "$In",
         "--seconds", "$Seconds")
if (-not $Exclusive) { $cmd += @("--shared") }
if ($SimulateMs -gt 0) { $cmd += @("--simulate-ms", "$SimulateMs") }

Push-Location $root
try {
    & $py @cmd
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}

if ($code -eq 0) {
    Write-Host ""
    Write-Host "JSON: results\results_host_loopback.json" -ForegroundColor Green
}
exit $code
