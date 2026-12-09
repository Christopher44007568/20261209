CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -pthread
NATIVE ?= -march=native

.PHONY: all clean test bench

all: test_sort float_bench float_membench

test_sort: test_sort.cpp float_sort.h
	$(CXX) $(CXXFLAGS) $(NATIVE) test_sort.cpp -o test_sort

float_bench: float_bench.cpp float_sort.h
	$(CXX) $(CXXFLAGS) $(NATIVE) float_bench.cpp -o float_bench

float_membench: float_membench.cpp float_sort.h
	$(CXX) $(CXXFLAGS) $(NATIVE) float_membench.cpp -o float_membench

test: test_sort
	./test_sort

bench: float_bench
	./float_bench 100000000

clean:
	rm -f test_sort float_bench float_membench
