# aes256-4sbox-keyschedule-limits

Code, collision vectors, and AES-NI benchmarks for *"Limits of 4-S-Box/Round AES-256 Key Schedules: Breaking ACISP'25 KSF_POT and tAES, a Rank-Nullity Barrier, and an AES-NI Drop-In"*.

## Verify everything

```bash
cd code
make verify
```

Runs `verify_all.py` (kernel bounds, 14-round `KSF_POT` invariant, 6-round collisions on `KSF_POT` and `tAES-256`, 8-round DM collision on `tAES-256`, `OptKS-C` bijectivity) and cross-checks all vectors on AES-NI (`./bench_ks_aesni --verify-only`).

## Benchmarks and exact bounds

```bash
cd code
make bench     # AES-NI benchmark (use `taskset -c 3 ./bench_ks_aesni` for pinned core)
make exact     # Exact active S-box solver (requires AVX2 + OpenMP)
```
