CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -pthread -Wall -Wextra

csvnum: src/csvnum.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

.PHONY: test bench clean

test: csvnum
	python3 tests/test_edge.py

bench: csvnum
	bash bench/bench.sh

clean:
	rm -f csvnum
