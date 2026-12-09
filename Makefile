.PHONY: all build cpptest asan python test pytest bench memory check clean

CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -fPIC -ffp-contract=off -Wall -Wextra -Wpedantic
export TMPDIR := $(CURDIR)/build/tmp

all: build

build:
	@mkdir -p $(TMPDIR)
	./build.sh

build/test_kernel: tests/cpp/test_kernel.cpp src/kernel.cpp src/linear_post.h
	@mkdir -p build $(TMPDIR)
	$(CXX) -std=c++17 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic \
		-Isrc tests/cpp/test_kernel.cpp src/kernel.cpp -o $@

cpptest: build/test_kernel
	./build/test_kernel

asan:
	@mkdir -p build_asan $(TMPDIR)
	$(CXX) -std=c++17 -O1 -g -fsanitize=address,undefined \
		-fno-omit-frame-pointer -ffp-contract=off -Isrc \
		tests/cpp/test_kernel.cpp src/kernel.cpp -o build_asan/test_kernel
	./build_asan/test_kernel

python: build
	python3 -m unittest discover -s tests -p 'test_*.py'

pytest: build
	python3 -m pytest tests/ -q

bench: build
	python3 bench/benchmark.py

memory: build
	python3 bench/memory_probe.py

check:
	./scripts/check.sh

clean:
	rm -rf build build_asan src/*.so
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache *.egg-info
