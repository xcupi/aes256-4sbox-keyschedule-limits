CC      = gcc
CXX     = g++
CFLAGS  = -O3 -march=native -maes -msse4.1 -mssse3 -fopenmp
CXXFLAGS= -O3 -march=native -mavx2 -fopenmp -std=c++17

.PHONY: all verify bench exact clean

all: bench_ks_aesni ks_part3_exact

bench_ks_aesni: bench_ks_aesni.c
	$(CC) $(CFLAGS) $< -o $@

ks_part3_exact: ks_part3_exact.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

verify: bench_ks_aesni
	python3 verify_all.py
	./bench_ks_aesni --verify-only

bench: bench_ks_aesni
	./bench_ks_aesni

exact: ks_part3_exact
	./ks_part3_exact

clean:
	rm -f bench_ks_aesni ks_part3_exact
