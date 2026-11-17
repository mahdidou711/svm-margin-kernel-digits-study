SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
PYTHON ?= python3
export MPLCONFIGDIR := $(CURDIR)/.mplconfig
export PYTHONPATH := $(CURDIR)/src
.PHONY: all linear polynomial digits figures test repro clean

# Run the three experiments (training, selection, figures).
all: linear polynomial digits

linear:
	mkdir -p results/linear_svm
	$(PYTHON) src/linear_svm.py 2>&1 | tee results/linear_svm/execution.log
polynomial:
	mkdir -p results/polynomial_svm
	$(PYTHON) src/polynomial_svm.py 2>&1 | tee results/polynomial_svm/execution.log
digits:
	mkdir -p results/digits
	$(PYTHON) src/digits_classification.py 2>&1 | tee results/digits/execution.log

# Redraw every figure from the saved numerical archives (no training).
figures:
	$(PYTHON) src/plotting.py

# Unit tests; they read the archives produced by `make all`.
test: all
	$(PYTHON) -m pytest -q tests

# Re-run every experiment and compare it exactly with the saved archives.
repro: all
	$(PYTHON) tests/verify_reproducibility.py

clean:
	rm -rf results .mplconfig .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
