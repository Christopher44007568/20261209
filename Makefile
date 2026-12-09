CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

all: test_topk bench_topk

test_topk: test_topk.cpp topk.cpp topk.hpp
	$(CXX) $(CXXFLAGS) test_topk.cpp topk.cpp -o $@

bench_topk: bench_topk.cpp topk.cpp topk.hpp
	$(CXX) $(CXXFLAGS) bench_topk.cpp topk.cpp -o $@

check: test_topk bench_topk
	./test_topk && ./bench_topk

clean:
	rm -f test_topk bench_topk

.PHONY: all check clean
