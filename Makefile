.PHONY: all lib test cpp-test python-test bench clean check

# Prefer the project virtualenv when present (created via
# `uv venv && uv pip install numpy pytest`), otherwise use python3 on PATH.
PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

all: lib

lib:
	$(PYTHON) tools/build_native.py

cpp-test:
	$(PYTHON) tools/build_native.py --test

cpp-bench:
	$(PYTHON) tools/build_native.py --bench

test: cpp-test python-test

python-test: lib
	$(PYTHON) -m pytest tests -q

bench: lib
	$(PYTHON) bench/bench.py

check: lib cpp-test python-test bench

clean:
	$(PYTHON) tools/build_native.py --clean
