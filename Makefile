.PHONY: build test bench clean asan

build:
	./build.sh

test: build
	python3 -m pytest tests/

bench: build
	python3 bench/run_benchmark.py

asan:
	mkdir -p build_asan
	g++ -std=c++17 -O1 -g -fsanitize=address,undefined \
	    -fno-omit-frame-pointer -ffp-contract=off -Isrc \
	    tests/cpp/asan_test.cpp src/resize.cpp -o build_asan/asan_test
	./build_asan/asan_test

clean:
	rm -rf build build_asan src/*.so src/*.o
	find . -name __pycache__ -type d -exec rm -rf {} +
