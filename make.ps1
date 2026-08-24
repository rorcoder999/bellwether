# PowerShell mirror of the Makefile, for machines without GNU make.
#   .\make.ps1 test
param([string]$Target = "help")

$py = ".\.venv\Scripts\python.exe"

switch ($Target) {
    "venv" {
        py -3.12 -m venv .venv
        & $py -m pip install --upgrade pip
        & $py -m pip install -e ".[dev]"
    }
    "test"  { & $py -m pytest -q }
    "testv" { & $py -m pytest -v -s }
    "plots" { & $py dev_plots/plot_gasdynamics.py }
    "clean" {
        Remove-Item -Recurse -Force .pytest_cache -ErrorAction SilentlyContinue
        Get-ChildItem -Recurse -Directory -Filter __pycache__ |
            Remove-Item -Recurse -Force
        Remove-Item dev_plots\*.png -ErrorAction SilentlyContinue
    }
    default {
        Write-Output "venv   - create .venv and install dev dependencies"
        Write-Output "test   - pytest -q"
        Write-Output "testv  - pytest -v, no capture"
        Write-Output "plots  - regenerate dev_plots/ eyeball checks"
        Write-Output "clean  - drop caches and generated plots"
    }
}
