BUILD_DIR ?= build
CMAKE ?= cmake
PYTHON ?= python3

.PHONY: all build test bench bench-cpp bench-python clean

all: build

build:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release \
		-DFASTLEX_BUILD_TESTS=ON -DFASTLEX_BUILD_BENCH=ON
	$(CMAKE) --build $(BUILD_DIR) --parallel

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure
	$(PYTHON) -m unittest discover -s tests -v

bench: bench-cpp bench-python

bench-cpp: build
	./$(BUILD_DIR)/fastlex_bench

bench-python: build
	$(PYTHON) benchmarks/bench_python.py

clean:
	rm -rf $(BUILD_DIR)
