# Verification Audit

**Package:** `klu-frontal-avx512`
**Attribution:** Drillable (AI-Assisted Research)
**License:** MIT

## 1. Formal Proof Scope (`lean/KluFrontal.lean`)

The Lean 4 module `KluFrontal` uses `Init` only. It contains no Mathlib imports, zero `sorry`, zero `admit`, zero `native_decide`, and zero warnings. It proves five headline theorems (`6` total theorem declarations including helper `panel_partition_covers_aux`):

- `KluFrontal.panel_slot_injective`: For `l1 < w` and `l2 < w`, `panelSlot base w i1 l1 = panelSlot base w i2 l2` implies `i1 = i2` and `l1 = l2`.
- `KluFrontal.panel_partition_covers`: For any width list `ws` and `c < totalWidth ws`, `CoveredBy 0 c ws` holds.
- `KluFrontal.compiled_step_tape_exact`: Over `Int`, `runSteps acc steps = acc - sumProducts steps`.
- `KluFrontal.intra_panel_broadcast_sound`: Over `Int`, when `y_act = f * p`, `stepUpdate y_prior f 0 = y_prior` and `stepUpdate y_act f p = 0`.
- `KluFrontal.permuted_lu_solve_exact`: Under `Pinv (P v) = v`, `P (A (Q v)) = L (U v)`, `L y = P b`, and `U z = y`, `A (Q z) = b`.

**Transitive Axiom Audit (`#print axioms`):**
- `permuted_lu_solve_exact` depends on zero axioms.
- `panel_slot_injective`, `compiled_step_tape_exact`, and `intra_panel_broadcast_sound` depend only on `[propext, Quot.sound]`.
- `panel_partition_covers` depends only on `[propext, Classical.choice, Quot.sound]`.

**Explicit Proof Boundary:** The Lean 4 module formalizes abstract `Nat`, `Int`, and operator identities only. It does not formalize IEEE-754 floating-point rounding, `AVX-512F` intrinsics, C11 semantics, or memory safety. The C11 implementation (`src/klu_frontal.c`) is verified empirically via UBSan/ASan differential tests and `PGLib-OPF` benchmarks.

## 2. C11 Build, Sanitizer, and Differential Test Audit

- **Compiler flags:** `-std=c11 -ffp-contract=off -Wall -Wextra -Werror -pedantic -Wconversion -Wshadow -Wundef -Wstrict-prototypes` (scalar portable fallback plus compile-time `SSE2+FMA`, `AVX2+FMA`, and `AVX-512F` kernels).
- **External symbols (`nm -u klu_frontal.o`):** `calloc`, `free`, `malloc`, `memcpy`, `memset`, `qsort`, `realloc` (plus platform buffer-check or stack-canary helpers). Zero `libm` calls, zero VLAs, and zero mutable global state.
- **Sanitizer verification (`tests/test_klu_frontal.c`) under `-fsanitize=undefined,address -fno-sanitize-recover=all`:**
  - Tests `15` sparse matrices (`n = 1..128`, identity and permuted `P, Q`, exercising widths `1/2/4/8`). All `60` numeric refactors and solves achieve max relative residual `7.15e-16`.
  - Verifies exact agreement between `klu_frontal_solve` and `klu_frontal_solve_with_work`, plus `7/7` negative controls (`NULL` args, singular zero pivot, invalid permutation) on `ARM64` and Zen 4 (`-mavx512f -mfma`).

## 3. Hardware Benchmark Audit

- **CPU:** Ryzen 9 7950X3D (Zen 4, `AVX-512F` + `FMA`), pinned single core (`taskset -c 26`), `gcc 13.3.0`, `-O3 -march=znver4`.
- **Corpus:** `6` real `PGLib-OPF` power-flow Jacobians (`3` Newton iterates per grid, `18` solves total): `3` dev grids (`n = 2,708..6,024`) and `3` heldout grids (`n = 4,766..18,482`).
- **Incumbent:** Live linked `SuiteSparse KLU` (`libklu.a`, `klu_refactor`, `common.scale = 0`), compiled with identical `-O3 -march=znver4` flags.
- **Results (`bench/zen4_klu_results.txt`):** All `18` Newton solves pass residual `<= 1e-11`. Geometric-mean refactor speedup is `2.47x` on dev (`2.26x` to `2.63x`) and `2.74x` on heldout (`2.44x`, `2.79x`, `3.03x` on `case9241_pegase`).

## 4. Reproducible Verification Command

Run `python3 verify.py` from the repository root. It checks `MANIFEST.sha256`, hygiene, the Lean 4 proof, strict C11 compilation, external symbols, and all UBSan/ASan differential LU tests.
