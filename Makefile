CC      ?= cc
CFLAGS  ?= -std=c11 -O2 -Wall -Wextra
SAN      = -fsanitize=address,undefined -g

all: build/test build/bench

build:
	mkdir -p build

build/test: src/xml.c src/xml.h tests/test_xml.c | build
	$(CC) $(CFLAGS) src/xml.c tests/test_xml.c -o $@

build/bench: src/xml.c src/xml.h bench/bench.c | build
	$(CC) $(CFLAGS) src/xml.c bench/bench.c -o $@

build/fuzz: src/xml.c src/xml.h tests/fuzz_xml.c | build
	$(CC) $(CFLAGS) $(SAN) src/xml.c tests/fuzz_xml.c -o $@

build/test-asan: src/xml.c src/xml.h tests/test_xml.c | build
	$(CC) $(CFLAGS) $(SAN) src/xml.c tests/test_xml.c -o $@

test: build/test build/test-asan build/fuzz
	./build/test
	./build/test-asan
	./build/fuzz

bench: build/bench
	./build/bench

clean:
	rm -rf build

.PHONY: all test bench clean
