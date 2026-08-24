# BELLWETHER build tasks.
#
# `make` is not installed on the development machine this repo was scaffolded
# on; make.ps1 mirrors every target below for PowerShell.  Keep the two in step.

PY := .venv/Scripts/python.exe

.PHONY: help venv test testv plots clean

help:
	@echo "venv   - create .venv and install dev dependencies"
	@echo "test   - pytest -q"
	@echo "testv  - pytest -v, no capture"
	@echo "plots  - regenerate dev_plots/ eyeball checks"
	@echo "clean  - drop caches and generated plots"

venv:
	py -3.12 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

testv:
	$(PY) -m pytest -v -s

plots:
	$(PY) dev_plots/plot_gasdynamics.py

clean:
	rm -rf .pytest_cache **/__pycache__ dev_plots/*.png
