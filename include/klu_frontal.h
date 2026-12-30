/*
 * klu-frontal-avx512: Compiled adaptive-width (1/2/4/8) sparse LU refactorization
 * and triangular solver for fixed-pattern systems P * A * Q = L * U.
 * Attribution: Drillable (AI-Assisted Research)
 * License: MIT
 */
#ifndef KLU_FRONTAL_H
#define KLU_FRONTAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes. */
#define KLU_FRONTAL_OK           0
#define KLU_FRONTAL_ERR_INVALID -1
#define KLU_FRONTAL_ERR_SINGULAR -2

typedef struct klu_frontal_plan klu_frontal_plan_t;

/*
 * Fixed-pattern symbolic structure (e.g. extracted from an initial KLU analysis):
 *   P[k] = original row placed at pivoted position k (0 <= k < n)
 *   Q[k] = original column placed at pivoted position k (0 <= k < n)
 *   Ap, Ai: original matrix A in CSC format (nnz = Ap[n])
 *   Lp, Li: unit-lower factor L in CSC over P*A*Q (strictly lower entries, Li[j] > col)
 *   Up, Ui: upper factor U in CSC over P*A*Q (entries with Ui[j] <= col, diagonal present,
 *           with diagonal entry placed last in each column or sorted ascending)
 */
typedef struct {
    int        n;
    int        nnz;
    const int *Ap;
    const int *Ai;
    const int *P;
    const int *Q;
    const int *Lp;
    const int *Li;
    const int *Up;
    const int *Ui;
} klu_frontal_symbolic_t;

/* Compile fixed-pattern elimination schedule. Returns NULL on invalid input or OOM. */
klu_frontal_plan_t *klu_frontal_plan_new(const klu_frontal_symbolic_t *sym);
void                klu_frontal_plan_free(klu_frontal_plan_t *plan);

/* Return matrix dimension n (0 if plan is NULL). */
int klu_frontal_plan_dim(const klu_frontal_plan_t *plan);

/*
 * Numeric fixed-pattern LU refactorization for updated CSC values Ax[0..nnz).
 * Factors P * A(Ax) * Q = L * U without pivoting.
 * Returns KLU_FRONTAL_OK (0), KLU_FRONTAL_ERR_INVALID (-1), or KLU_FRONTAL_ERR_SINGULAR (-2).
 */
int klu_frontal_refactor(klu_frontal_plan_t *plan, const double *Ax);

/*
 * Solve A(Ax) * x = b using the most recently refactored factors and the plan's
 * internal work vector (not reentrant on the same plan).
 */
int klu_frontal_solve(klu_frontal_plan_t *plan, const double *b, double *x);

/*
 * Thread-safe solve using caller-provided scratch work[0..n).
 */
int klu_frontal_solve_with_work(const klu_frontal_plan_t *plan,
                                const double *b,
                                double *x,
                                double *work);

#ifdef __cplusplus
}
#endif

#endif /* KLU_FRONTAL_H */
