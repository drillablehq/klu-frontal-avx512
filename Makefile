CC ?= cc
CFLAGS_STRICT = -std=c11 -ffp-contract=off -Wall -Wextra -Werror -pedantic -Wconversion -Wshadow -Wundef -Wstrict-prototypes
CFLAGS_OPT = $(CFLAGS_STRICT) -O3
CFLAGS_SAN = $(CFLAGS_STRICT) -O2 -g -fsanitize=undefined,address -fno-sanitize-recover=all

.PHONY: all test test-ubsan clean

all: build/libklu_frontal.a

build:
	mkdir -p build

build/klu_frontal.o: src/klu_frontal.c include/klu_frontal.h | build
	$(CC) $(CFLAGS_OPT) -Iinclude -c src/klu_frontal.c -o $@

build/libklu_frontal.a: build/klu_frontal.o
	ar rcs $@ $<

build/test_klu_frontal_ubsan: src/klu_frontal.c tests/test_klu_frontal.c include/klu_frontal.h | build
	$(CC) $(CFLAGS_SAN) -Iinclude src/klu_frontal.c tests/test_klu_frontal.c -o $@

test-ubsan: build/test_klu_frontal_ubsan
	./build/test_klu_frontal_ubsan

test: test-ubsan

clean:
	rm -rf build
