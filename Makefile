# Reproduction-Loop simulation — one target per figure. Uses the uv-managed venv.
# Override FAST=1 to run the smoke (fast_overrides) variant.

PY := .venv/bin/python
FAST ?=
FASTFLAG := $(if $(FAST),--fast,)

.PHONY: help install fig1 fig2 test smoke clean

help:
	@echo "make install   - create .venv and install (uv)"
	@echo "make fig1      - E1 hysteresis / irreversible collapse (R1)"
	@echo "make fig2      - E2 detection contrast (R2, headline)"
	@echo "make test      - run the test suite"
	@echo "make smoke     - fast end-to-end smoke of E1 + E2 (FAST)"
	@echo "  add FAST=1 to fig1/fig2 for the smoke variant"

install:
	uv venv --python 3.11
	uv pip install -e ".[dev]"

fig1:
	$(PY) -m reploop.run --config configs/e1.yaml $(FASTFLAG)

fig2:
	$(PY) -m reploop.run --config configs/e2.yaml $(FASTFLAG)

test:
	$(PY) -m pytest

smoke:
	$(PY) -m reploop.run --config configs/e1.yaml --fast
	$(PY) -m reploop.run --config configs/e2.yaml --fast

clean:
	rm -rf results/*/ .pytest_cache __pycache__ src/reploop/__pycache__
