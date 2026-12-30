# klu-frontal-avx512

Compiled adaptive-width (`1/2/4/8`) sparse `LU` refactorization and triangular solver in ISO C11 for fixed-pattern systems `P * A * Q = L * U`. Uses `AVX-512F`, `AVX2+FMA`, or `SSE2+FMA` when compiled on `x86_64`, with portable scalar C11 fallbacks. Includes an `Init`-only Lean 4 proof of its panel indexing, step-tape elimination, and solve model.

**Attribution:** Drillable (AI-Assisted Research)

## Overview

Circuit and power-grid Newton loops refactor sparse matrices with the same symbolic pattern across every iterate. Standard `SuiteSparse KLU` `klu_refactor` processes one column at a time using a dense workspace `work[n]`, indirect scatter/gather, and scalar updates.

`klu-frontal-avx512` compiles the fixed symbolic pattern once into a flat panel schedule:

1. **Adaptive width-1/2/4/8 panel grouping**: A cost heuristic groups adjacent columns with overlapping `U` patterns into row-interleaved super-panels (`v[base + rowIdx * w + lane]`).
2. **Pre-compiled direct scatter**: Each nonzero `Ax[j]` maps directly to one slot `dst[j]`, avoiding binary search and sparse workspace scatter.
3. **Compiled `AVX-512F` / `AVX2` / `SSE2` step tape**: Preceding pivots run unmasked `FMA` updates across `2`, `4`, or `8` lanes. Portable scalar loops handle `ARM64` and generic `x86_64`.
4. **Thread-safe caller-workspace solves**: `klu_frontal_solve_with_work` accepts caller-owned scratch memory so concurrent solves share one immutable plan safely.

## Benchmark Summary (Zen 4, PGLib-OPF Grids)

Benchmarks run single-threaded on a pinned Zen 4 core against live linked `SuiteSparse KLU` (`libklu.a`, `klu_refactor`, `common.scale = 0`, `-O3 -march=znver4`). All `6` real `PGLib-OPF` power-flow Jacobians (`3` Newton iterates each, `18` solves total) achieve relative residual `<= 1e-11`:

| Split / Grid (`PGLib-OPF`) | Dimension `n` | `nnz(A)` | `klu-frontal` | `SuiteSparse KLU` | Speedup |
|---|---:|---:|---:|---:|---:|
| Dev: `case1354_pegase` | `2,708` | `19,096` | `0.041 ms` | `0.092 ms` | **2.26x** |
| Dev: `case2869_pegase` | `5,738` | `43,220` | `0.109 ms` | `0.287 ms` | **2.63x** |
| Dev: `case3012wp_k` | `6,024` | `40,576` | `0.132 ms` | `0.337 ms` | **2.55x** |
| **Dev geom-mean (`3` grids)** | `2,708..6,024` | `19k..43k` | `0.041..0.132 ms` | `0.092..0.337 ms` | **2.47x** |
| Heldout: `case2383wp_k` | `4,766` | `32,620` | `0.104 ms` | `0.255 ms` | **2.44x** |
| Heldout: `case6470_rte` | `12,940` | `90,408` | `0.270 ms` | `0.754 ms` | **2.79x** |
| Heldout: `case9241_pegase` | `18,482` | `150,620` | `0.477 ms` | `1.446 ms` | **3.03x** |
| **Heldout geom-mean (`3` grids)** | `4,766..18,482` | `33k..151k` | `0.104..0.477 ms` | `0.255..1.446 ms` | **2.74x** |

Full raw transcripts are archived in `bench/zen4_klu_results.txt`.

**Scope note:** `klu-frontal-avx512` performs fixed-pattern numeric refactorization without pivoting (`P` and `Q` fixed by an initial symbolic factorization such as `KLU`). It returns `KLU_FRONTAL_ERR_SINGULAR` on exact zero pivots. Callers should fall back to full pivoted factorization when pivot growth or singularity occurs.

## API and Usage

Include `include/klu_frontal.h` and link `src/klu_frontal.c`.

```c
#include "klu_frontal.h"

klu_frontal_plan_t *plan = klu_frontal_plan_new(&sym);
int rc = klu_frontal_refactor(plan, Ax);
rc = klu_frontal_solve_with_work(plan, b, x, work);
klu_frontal_plan_free(plan);
```

### Build and Verify

```bash
# Strict C11 build + UBSan/ASan differential LU residual tests
make test-ubsan

# Full verification (manifest + Lean 4 proof + strict C11 + UBSan/ASan)
python3 verify.py
```

## Formal Verification

`lean/KluFrontal.lean` uses `Init`-only Lean 4 with zero `sorry`, zero `native_decide`, and zero warnings. It proves five headline theorems (`6` total theorem declarations including one helper `panel_partition_covers_aux`) using only standard Lean axioms (`[propext, Classical.choice, Quot.sound]`).

`panel_slot_injective` proves non-aliasing of row-interleaved slots `base + rowIdx * w + lane` for `lane < w`. `panel_partition_covers` proves that positive panel widths summing to `n` cover every column `c < n`. `compiled_step_tape_exact` proves that executing a step list over `Int` subtracts the exact dot product `sum L_ir * U_rc`. `intra_panel_broadcast_sound` proves why unmasked full-width broadcasts leave zeroed prior lanes invariant while eliminating the active pivot lane. `permuted_lu_solve_exact` proves `A (Q z) = b` from `P A Q = L U`, `L y = P b`, `U z = y`, and `Pinv (P v) = v` with zero axioms.

The Lean proofs cover abstract `Nat`, `Int`, and operator models only, not IEEE-754 rounding, `FMA` contraction, C11 semantics, or memory safety. The C11 code is verified via UBSan/ASan differential tests (`60` refactors/solves, max residual `7.15e-16`) and `18` `PGLib-OPF` Newton solves.

See `AUDIT.md` for full verification details.
