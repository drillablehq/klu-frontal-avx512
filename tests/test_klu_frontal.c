/*
 * Independent dense LU symbolic-extraction + exact residual differential test suite
 * and negative controls for klu-frontal-avx512.
 * Attribution: Drillable (AI-Assisted Research)
 * License: MIT
 */
#include "klu_frontal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double abs_d(double x) {
    return x < 0.0 ? -x : x;
}

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * UINT64_C(0x2545F4914F6CDD1D);
}

static double rel_residual(int n, const int *Ap, const int *Ai, const double *Ax,
                           const double *x, const double *b) {
    double *r = (double *)calloc((size_t)n, sizeof(double));
    double norm_a = 0.0, norm_x = 0.0, norm_b = 0.0, norm_r = 0.0;
    for (int col = 0; col < n; col++) {
        const double xc = x[col];
        if (abs_d(xc) > norm_x) norm_x = abs_d(xc);
        double csum = 0.0;
        for (int p = Ap[col]; p < Ap[col + 1]; p++) {
            const double v = Ax[p];
            r[Ai[p]] += v * xc;
            csum += abs_d(v);
        }
        if (csum > norm_a) norm_a = csum;
    }
    for (int i = 0; i < n; i++) {
        if (abs_d(b[i]) > norm_b) norm_b = abs_d(b[i]);
        const double d = abs_d(r[i] - b[i]);
        if (d > norm_r) norm_r = d;
    }
    free(r);
    return norm_r / (norm_a * norm_x + norm_b + 1e-30);
}

/* Compute exact symbolic L, U pattern of P * A * Q via dense numeric elimination on pattern. */
static int test_matrix_family(int n, int mode, uint64_t *rng, double *max_res_out) {
    /* Build sparse CSC A with strong diagonal + dense/banded/block coupling (exercises w=1,2,4,8). */
    unsigned char *pat = (unsigned char *)calloc((size_t)n * (size_t)n, 1u);
    int *P = (int *)malloc((size_t)n * sizeof(int));
    int *Q = (int *)malloc((size_t)n * sizeof(int));
    if (!pat || !P || !Q) return 1;

    for (int i = 0; i < n; i++) {
        P[i] = i;
        Q[i] = i;
    }
    if (mode == 1) {
        /* Random row/column permutations P, Q. */
        for (int i = n - 1; i > 0; i--) {
            int j = (int)(rng_next(rng) % (uint64_t)(i + 1));
            int tmp = P[i]; P[i] = P[j]; P[j] = tmp;
            j = (int)(rng_next(rng) % (uint64_t)(i + 1));
            tmp = Q[i]; Q[i] = Q[j]; Q[j] = tmp;
        }
    }
    /* Populate pattern in permuted coordinates M = P * A * Q so M is diagonally dominant. */
    unsigned char *mpat = (unsigned char *)calloc((size_t)n * (size_t)n, 1u);
    for (int c = 0; c < n; c++) {
        mpat[(size_t)c * (size_t)n + (size_t)c] = 1u;
        /* Banded + block-dense coupling to exercise widths 1, 2, 4, and 8. */
        int bw = (mode == 2) ? 10 : ((c % 16 < 8) ? 8 : 3);
        for (int r = c - bw; r <= c + bw; r++) {
            if (r >= 0 && r < n && (r == c || (rng_next(rng) % 100u) < (mode == 2 ? 85u : 55u))) {
                mpat[(size_t)r * (size_t)n + (size_t)c] = 1u;
            }
        }
        /* Sparse long-range links (power-grid tie lines). */
        for (int k = 0; k < 2; k++) {
            int r = (int)(rng_next(rng) % (uint64_t)n);
            mpat[(size_t)r * (size_t)n + (size_t)c] = 1u;
        }
    }
    /* Compute exact symbolic fill-in of M = L * U in dense mask. */
    unsigned char *fpat = (unsigned char *)malloc((size_t)n * (size_t)n);
    memcpy(fpat, mpat, (size_t)n * (size_t)n);
    for (int k = 0; k < n; k++) {
        for (int i = k + 1; i < n; i++) {
            if (!fpat[(size_t)i * (size_t)n + (size_t)k]) continue;
            for (int j = k + 1; j < n; j++) {
                if (fpat[(size_t)k * (size_t)n + (size_t)j]) {
                    fpat[(size_t)i * (size_t)n + (size_t)j] = 1u;
                }
            }
        }
    }
    /* Map M pattern back to original A(P[r], Q[c]). */
    int nnz = 0;
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) {
            if (mpat[(size_t)r * (size_t)n + (size_t)c]) {
                pat[(size_t)P[r] * (size_t)n + (size_t)Q[c]] = 1u;
                nnz++;
            }
        }
    }
    int *Ap = (int *)malloc(((size_t)n + 1u) * sizeof(int));
    int *Ai = (int *)malloc((size_t)nnz * sizeof(int));
    double *Ax = (double *)malloc((size_t)nnz * sizeof(double));
    int pos = 0;
    for (int col = 0; col < n; col++) {
        Ap[col] = pos;
        for (int row = 0; row < n; row++) {
            if (pat[(size_t)row * (size_t)n + (size_t)col]) {
                Ai[pos++] = row;
            }
        }
    }
    Ap[n] = pos;

    int lnz = 0, unz = 0;
    for (int c = 0; c < n; c++) {
        for (int r = 0; r < n; r++) {
            if (!fpat[(size_t)r * (size_t)n + (size_t)c]) continue;
            if (r > c) lnz++;
            else unz++;
        }
    }
    int *Lp = (int *)malloc(((size_t)n + 1u) * sizeof(int));
    int *Li = (int *)malloc(((size_t)lnz + 1u) * sizeof(int));
    int *Up = (int *)malloc(((size_t)n + 1u) * sizeof(int));
    int *Ui = (int *)malloc(((size_t)unz + 1u) * sizeof(int));
    int lp = 0, up = 0;
    for (int c = 0; c < n; c++) {
        Lp[c] = lp;
        Up[c] = up;
        for (int r = 0; r < n; r++) {
            if (!fpat[(size_t)r * (size_t)n + (size_t)c]) continue;
            if (r > c) Li[lp++] = r;
            else Ui[up++] = r;
        }
    }
    Lp[n] = lp;
    Up[n] = up;

    klu_frontal_symbolic_t sym = { n, nnz, Ap, Ai, P, Q, Lp, Li, Up, Ui };
    klu_frontal_plan_t *plan = klu_frontal_plan_new(&sym);
    if (!plan || klu_frontal_plan_dim(plan) != n) {
        fprintf(stderr, "FAIL klu_frontal_plan_new n=%d mode=%d\n", n, mode);
        return 1;
    }

    int *invP = (int *)malloc((size_t)n * sizeof(int));
    int *invQ = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) {
        invP[P[i]] = i;
        invQ[Q[i]] = i;
    }
    double *b = (double *)malloc((size_t)n * sizeof(double));
    double *x = (double *)malloc((size_t)n * sizeof(double));
    double *x2 = (double *)malloc((size_t)n * sizeof(double));
    double *work = (double *)malloc((size_t)n * sizeof(double));

    int err = 0;
    /* Run 4 numeric refactorizations with fresh values on the same fixed pattern. */
    for (int iter = 0; iter < 4; iter++) {
        for (int col = 0; col < n; col++) {
            for (int p = Ap[col]; p < Ap[col + 1]; p++) {
                const int row = Ai[p];
                const double rv = ((double)((int)(rng_next(rng) % 2001u) - 1000)) * 0.001;
                if (invP[row] == invQ[col]) {
                    Ax[p] = 25.0 + abs_d(rv) * 4.0 + (double)iter * 0.5;
                } else {
                    Ax[p] = rv * 0.25;
                }
            }
        }
        if (klu_frontal_refactor(plan, Ax) != KLU_FRONTAL_OK) {
            fprintf(stderr, "FAIL refactor n=%d mode=%d iter=%d\n", n, mode, iter);
            err = 1;
            break;
        }
        for (int i = 0; i < n; i++) {
            b[i] = ((double)((int)(rng_next(rng) % 2001u) - 1000)) * 0.01;
        }
        if (klu_frontal_solve(plan, b, x) != KLU_FRONTAL_OK ||
            klu_frontal_solve_with_work(plan, b, x2, work) != KLU_FRONTAL_OK) {
            fprintf(stderr, "FAIL solve n=%d mode=%d iter=%d\n", n, mode, iter);
            err = 1;
            break;
        }
        for (int i = 0; i < n; i++) {
            if (x[i] != x2[i]) {
                fprintf(stderr, "FAIL solve vs solve_with_work mismatch\n");
                err = 1;
                break;
            }
        }
        const double res = rel_residual(n, Ap, Ai, Ax, x, b);
        if (res > *max_res_out) *max_res_out = res;
        if (!(res < 1e-12)) {
            fprintf(stderr, "FAIL residual %.3e >= 1e-12 (n=%d mode=%d iter=%d)\n", res, n, mode, iter);
            err = 1;
            break;
        }
    }

    klu_frontal_plan_free(plan);
    free(pat); free(mpat); free(fpat); free(P); free(Q);
    free(Ap); free(Ai); free(Ax); free(Lp); free(Li); free(Up); free(Ui);
    free(invP); free(invQ); free(b); free(x); free(x2); free(work);
    return err;
}

static int test_negative_controls(void) {
    if (klu_frontal_plan_new(NULL) != NULL) return 1;
    if (klu_frontal_plan_dim(NULL) != 0) return 1;
    if (klu_frontal_refactor(NULL, NULL) != KLU_FRONTAL_ERR_INVALID) return 1;
    if (klu_frontal_solve(NULL, NULL, NULL) != KLU_FRONTAL_ERR_INVALID) return 1;

    /* Valid 2x2 identity pattern to test singular zero-pivot detection. */
    int Ap[3] = { 0, 1, 2 };
    int Ai[2] = { 0, 1 };
    int P[2]  = { 0, 1 };
    int Q[2]  = { 0, 1 };
    int Lp[3] = { 0, 0, 0 };
    int Up[3] = { 0, 1, 2 };
    int Ui[2] = { 0, 1 };
    klu_frontal_symbolic_t sym = { 2, 2, Ap, Ai, P, Q, Lp, NULL, Up, Ui };
    klu_frontal_plan_t *plan = klu_frontal_plan_new(&sym);
    if (!plan) return 1;

    double Ax_zero[2] = { 1.0, 0.0 };
    if (klu_frontal_refactor(plan, Ax_zero) != KLU_FRONTAL_ERR_SINGULAR) {
        klu_frontal_plan_free(plan);
        return 1;
    }
    double b[2] = { 1.0, 2.0 }, x[2] = { 0.0, 0.0 };
    if (klu_frontal_solve_with_work(plan, b, x, NULL) != KLU_FRONTAL_ERR_INVALID) {
        klu_frontal_plan_free(plan);
        return 1;
    }
    klu_frontal_plan_free(plan);

    /* Invalid non-bijective permutation P must be rejected cleanly. */
    int P_bad[2] = { 0, 0 };
    klu_frontal_symbolic_t sym_bad = { 2, 2, Ap, Ai, P_bad, Q, Lp, NULL, Up, Ui };
    if (klu_frontal_plan_new(&sym_bad) != NULL) return 1;

    printf("PASS negative_controls (7/7 invalid & singular checks)\n");
    return 0;
}

int main(void) {
    if (test_negative_controls() != 0) {
        fprintf(stderr, "FAIL negative_controls\n");
        return 1;
    }
    uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
    const int sizes[5] = { 1, 8, 25, 64, 128 };
    double max_res = 0.0;
    int total_solves = 0;
    for (int si = 0; si < 5; si++) {
        for (int mode = 0; mode < 3; mode++) {
            if (test_matrix_family(sizes[si], mode, &rng, &max_res) != 0) {
                return 1;
            }
            total_solves += 4;
        }
    }
    printf("PASS differential_lu matrices=15 refactors_and_solves=%d max_rel_residual=%.3e\n",
           total_solves, max_res);
    return 0;
}
