.PHONY: help test bench compile clean

PYTHON ?= python3

help:
	@echo "make test    - run unittest suite"
	@echo "make bench   - run requirement validation and write artifacts/weighted_validation.json"
	@echo "make compile - byte-compile all Python sources"
	@echo "make clean   - remove Python cache files"

test:
	$(PYTHON) -m unittest discover -s tests -v

bench:
	$(PYTHON) bench/validate_weighted.py

compile:
	$(PYTHON) -m compileall -q weightedstats bench tests

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
