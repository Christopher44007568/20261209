CXX ?= g++
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude

LIB_SRCS := src/cosdist.cc src/kernels.cc
LIB_OBJS := $(LIB_SRCS:.cc=.o)

.PHONY: all clean test bench
all: build/cosdist_bench build/cosdist_test

build:
	mkdir -p build

$(LIB_OBJS): %.o: %.cc
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -c $< -o $@

build/cosdist_bench: bench/bench.cc $(LIB_OBJS) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@ -pthread

build/cosdist_test: tests/test.cc $(LIB_OBJS) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc $^ -o $@ -pthread

test: build/cosdist_test
	./build/cosdist_test

bench: build/cosdist_bench
	./build/cosdist_bench

clean:
	rm -rf build $(LIB_OBJS)
