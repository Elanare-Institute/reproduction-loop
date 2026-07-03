# Reproduction-Loop simulation — one target per figure. Uses the uv-managed venv.
# Override FAST=1 to run the smoke (fast_overrides) variant.

PY := .venv/bin/python
FAST ?=
FASTFLAG := $(if $(FAST),--fast,)

.PHONY: help install fig1 fig2 fig3 fig4 fig5 fig6 test smoke clean

help:
	@echo "make install   - create .venv and install (uv)"
	@echo "make fig1      - E1 hysteresis / irreversible collapse (R1)"
	@echo "make fig2      - E2 detection contrast (R2, headline)"
	@echo "make fig3      - E3 coupled cascade + aggregate threshold (R3)"
	@echo "make fig4      - E4 education seed-node asymmetry (R4)"
	@echo "make fig5      - E5 robustness region + topology controls"
	@echo "make fig6      - E6 reseeding vs R-restoration + restart cost (R5)"
	@echo "make test      - run the test suite"
	@echo "make smoke     - fast end-to-end smoke of every experiment (FAST)"
	@echo "  add FAST=1 to any fig target for the smoke variant"

install:
	uv venv --python 3.11
	uv pip install -e ".[dev]"

fig1:
	$(PY) -m reploop.run --config configs/e1.yaml $(FASTFLAG)

fig2:
	$(PY) -m reploop.run --config configs/e2.yaml $(FASTFLAG)

fig3:
	$(PY) -m reploop.run --config configs/e3.yaml $(FASTFLAG)

fig4:
	$(PY) -m reploop.run --config configs/e4.yaml $(FASTFLAG)

fig5:
	$(PY) -m reploop.run --config configs/e5.yaml $(FASTFLAG)

fig6:
	$(PY) -m reploop.run --config configs/e6.yaml $(FASTFLAG)

test:
	$(PY) -m pytest

smoke:
	$(PY) -m reploop.run --config configs/e1.yaml --fast
	$(PY) -m reploop.run --config configs/e2.yaml --fast
	$(PY) -m reploop.run --config configs/e3.yaml --fast
	$(PY) -m reploop.run --config configs/e4.yaml --fast
	$(PY) -m reploop.run --config configs/e5.yaml --fast
	$(PY) -m reploop.run --config configs/e6.yaml --fast

clean:
	rm -rf results/*/ .pytest_cache __pycache__ src/reploop/__pycache__
