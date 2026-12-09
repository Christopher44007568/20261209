CC ?= cc
CFLAGS ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic -Wshadow -Wconversion
CPPFLAGS := -Iinclude

BUILD := build
SRC := src/tls_stream_parser.c

.PHONY: all test clean bench fuzz

all: $(BUILD)/libtlsparser.a

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/tls_stream_parser.o: $(SRC) include/tls_stream_parser.h | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $(SRC) -o $@

$(BUILD)/libtlsparser.a: $(BUILD)/tls_stream_parser.o
	ar rcs $@ $<

$(BUILD)/test_parser: tests/test_parser.c $(BUILD)/libtlsparser.a | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(BUILD)/libtlsparser.a -o $@

$(BUILD)/bench: tests/bench.c $(BUILD)/libtlsparser.a | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(BUILD)/libtlsparser.a -lpthread -o $@

$(BUILD)/fuzz_diff: tests/fuzz_diff.c $(BUILD)/libtlsparser.a | $(BUILD)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(BUILD)/libtlsparser.a -o $@

test: $(BUILD)/test_parser
	$(BUILD)/test_parser

bench: $(BUILD)/bench
	$(BUILD)/bench

fuzz: $(BUILD)/fuzz_diff
	$(BUILD)/fuzz_diff

clean:
	rm -rf $(BUILD)
