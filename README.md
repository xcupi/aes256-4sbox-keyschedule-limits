# Limits of 4-S-Box/Round AES-256 Key Schedules

This folder contains the LaTeX manuscript (`paper2.tex`), bibliography (`refs.bib`), and self-contained verification and benchmark code (`code/`) for Paper 2:

> *Limits of 4-S-Box/Round AES-256 Key Schedules: Breaking ACISP'25 `KSF_POT` and `tAES`, a Rank-Nullity Barrier, and an AES-NI Drop-In*

## Directory Structure

- `paper2.tex` — Complete Overleaf / IACR ePrint LaTeX manuscript using standard TeXLive packages only.
- `refs.bib` — Complete BibTeX bibliography.
- `code/aes_core.py` — Pure-Python FIPS-197 AES-256 reference implementation and S-box DDT helpers.
- `code/verify_all.py` — One-command verification script checking:
  1. Rank-nullity kernel dimensions `dim(ker_0(R))` for `R = 2..14` and `[144, 4]` code distances (`minW(9RK)`, `minW(7RK)`).
  2. The 14-round 8-byte zero-KS invariant `{col 0 = 0, col 1 = 0}` on `KSF_POT` across all four variants: literal x86 `(0x00, 0xEA)`, exact Figure 10 `(0x00, 0xAB)`, `(0xEA, 0x00)`, and `(0xAB, 0x00)`.
  3. Concrete 6-round key-committing collisions on `KSF_POT` for both literal x86 `(0x00, 0xEA)` and exact Figure 10 `(0x00, 0xAB)`.
  4. Concrete 6-round key-committing and 8-round Davies-Meyer free-start collisions on `tAES-256` (`KSF_HL`).
  5. Forward and backward 14-round bijectivity of `OptKS-C` and `OptKS-A` on 10,000 random keys, reference `RK[14]`, and the exact `R = 4` lower bound check.
- `code/bench_ks_aesni.c` — x86 AES-NI hardware verifier and 9-trial interleaved benchmark comparing `FIPS-197`, `tAES-256`, `KSF_POT`, `KSF_NEX`, and `OptKS-C`.
- `code/ks_part3_exact.cpp` — AVX2 + OpenMP exact active S-box solver (`KS >= 0` over `F_2` and full `F_{2^8}` linear-matroid flat enumeration on `R = 8`).
- `code/Makefile` — Build and verification targets.

## Quick Verification

Run all Python and x86 AES-NI correctness checks (finishes in under 2 seconds):

```bash
cd code
make verify
```

To reproduce the AES-NI hardware benchmarks (requires an x86-64 CPU with AES-NI, SSE4.1, and SSSE3):

```bash
cd code
make bench
# For pinned single-core results without P/E-core migration:
taskset -c 3 ./bench_ks_aesni
```

To reproduce all exact active S-box tables (requires an x86-64 CPU with AVX2):

```bash
cd code
make exact
```

## Building the PDF

Compile `paper2.tex` with standard `pdflatex` and `bibtex`:

```bash
pdflatex paper2.tex
bibtex paper2
pdflatex paper2.tex
pdflatex paper2.tex
```
