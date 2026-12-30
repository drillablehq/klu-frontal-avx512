/*
 * klu-frontal-avx512: Compiled adaptive-width (1/2/4/8) sparse LU refactorizer.
 * Uses AVX-512F / AVX2+FMA / SSE2+FMA when enabled at compile time, with portable
 * ISO C11 scalar fallbacks (zero libm, zero VLAs, zero mutable global state).
 * Attribution: Drillable (AI-Assisted Research)
 * License: MIT
 */
#include "klu_frontal.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__)) || (defined(__SSE2__) && defined(__FMA__))
#include <immintrin.h>
#endif
#endif

typedef struct {
    int k;
    int w;
    int base;
    int first;
    int last;
} kf_panel_t;

typedef struct {
    int row;
    int lo;
    int len;
    int ix;
} kf_step_t;

struct klu_frontal_plan {
    int         n;
    int         nnz;
    int         np;
    int         nv;
    int         ns;
    int        *p;
    int        *q;
    int        *lp;
    int        *li;
    int        *up;
    int        *ui;
    int        *us;
    int        *dst;
    int        *diag;
    int        *ix;
    double     *v;
    double     *l;
    double     *work;
    kf_panel_t *pan;
    kf_step_t  *step;
};

static int kf_icmp(const void *a, const void *b) {
    const int x = *(const int *)a;
    const int y = *(const int *)b;
    return (x > y) - (x < y);
}

void klu_frontal_plan_free(klu_frontal_plan_t *t) {
    if (!t) {
        return;
    }
    free(t->p);
    free(t->q);
    free(t->lp);
    free(t->li);
    free(t->up);
    free(t->ui);
    free(t->us);
    free(t->dst);
    free(t->diag);
    free(t->ix);
    free(t->v);
    free(t->l);
    free(t->work);
    free(t->pan);
    free(t->step);
    free(t);
}

int klu_frontal_plan_dim(const klu_frontal_plan_t *plan) {
    return plan ? plan->n : 0;
}

static int kf_choose_width(const klu_frontal_plan_t *t, int k, int *mark, int *stamp) {
    int best = 1;
    long long bestgain = 0;
    int limit = t->n - k;
    if (limit > 8) {
        limit = 8;
    }
    const int tag = ++(*stamp);
    long long scalar = 0;
    long long combined = 0;
    int unique = 0;
    int total = 0;
    for (int c = 0; c < limit; c++) {
        const int col = k + c;
        for (int j = t->up[col]; j < t->up[col + 1]; j++) {
            const int r = t->ui[j];
            const int len = t->lp[r + 1] - t->lp[r];
            scalar += (long long)len + 5LL;
            total++;
            if (mark[r] != tag) {
                mark[r] = tag;
                combined += (long long)len + 5LL;
                unique++;
            }
        }
        const int w = c + 1;
        if (w != 2 && w != 4 && w != 8) {
            continue;
        }
        long long cost = combined + (long long)unique * (w == 8 ? 3LL : 1LL);
        if (w == 8) {
            cost += combined / 4LL;
        }
        const long long gain = scalar - cost;
        if (total * 2 < unique * w && w > 2) {
            continue;
        }
        if (gain > bestgain) {
            bestgain = gain;
            best = w;
        }
    }
    return best;
}

#define KF_ALLOC(field, count)                                                          \
    do {                                                                                \
        const size_t _cnt = (size_t)(count) + 1u;                                       \
        if (_cnt > SIZE_MAX / sizeof(*t->field)) {                                      \
            goto bad;                                                                   \
        }                                                                               \
        t->field = malloc(_cnt * sizeof(*t->field));                                    \
        if (!t->field) {                                                                \
            goto bad;                                                                   \
        }                                                                               \
    } while (0)

klu_frontal_plan_t *klu_frontal_plan_new(const klu_frontal_symbolic_t *s) {
    if (!s || s->n <= 0 || s->nnz < 0 ||
        !s->Ap || !s->P || !s->Q || !s->Lp || !s->Up || !s->Ui) {
        return NULL;
    }
    if (s->nnz > 0 && !s->Ai) {
        return NULL;
    }
    const int n = s->n;
    if (s->Ap[0] != 0 || s->Ap[n] != s->nnz || s->Lp[0] != 0 || s->Up[0] != 0) {
        return NULL;
    }
    const int ln = s->Lp[n];
    const int un = s->Up[n];
    if (ln < 0 || un < n || (ln > 0 && !s->Li)) {
        return NULL;
    }
    for (int col = 0; col < n; col++) {
        if (s->Ap[col] > s->Ap[col + 1] || s->Lp[col] > s->Lp[col + 1] || s->Up[col] >= s->Up[col + 1]) {
            return NULL;
        }
    }

    klu_frontal_plan_t *t = (klu_frontal_plan_t *)calloc(1u, sizeof(*t));
    int *map = NULL;
    int *inv = NULL;
    int *invq = NULL;
    int *rows = NULL;
    int *mark = NULL;
    if (!t) {
        return NULL;
    }

    t->n = n;
    t->nnz = s->nnz;
    KF_ALLOC(p, n);
    KF_ALLOC(q, n);
    KF_ALLOC(lp, n);
    KF_ALLOC(li, ln);
    KF_ALLOC(up, n);
    KF_ALLOC(ui, un);
    KF_ALLOC(us, un);
    KF_ALLOC(dst, s->nnz);
    KF_ALLOC(diag, n);
    KF_ALLOC(l, ln);
    KF_ALLOC(work, n);
    KF_ALLOC(pan, n);
    KF_ALLOC(step, un);

    map = (int *)malloc((size_t)n * sizeof(int));
    inv = (int *)malloc((size_t)n * sizeof(int));
    invq = (int *)malloc((size_t)n * sizeof(int));
    rows = (int *)malloc((size_t)n * sizeof(int));
    mark = (int *)calloc((size_t)n, sizeof(int));
    if (!map || !inv || !invq || !rows || !mark) {
        goto bad;
    }

    memcpy(t->p, s->P, (size_t)n * sizeof(int));
    memcpy(t->q, s->Q, (size_t)n * sizeof(int));
    memcpy(t->lp, s->Lp, ((size_t)n + 1u) * sizeof(int));
    memcpy(t->up, s->Up, ((size_t)n + 1u) * sizeof(int));
    if (ln > 0) {
        memcpy(t->li, s->Li, (size_t)ln * sizeof(int));
    }
    memcpy(t->ui, s->Ui, (size_t)un * sizeof(int));

    for (int i = 0; i < n; i++) {
        inv[i] = -1;
        invq[i] = -1;
        map[i] = -1;
    }
    for (int i = 0; i < n; i++) {
        const int pi = t->p[i];
        const int qi = t->q[i];
        if (pi < 0 || pi >= n || qi < 0 || qi >= n || inv[pi] >= 0 || invq[qi] >= 0) {
            goto bad;
        }
        inv[pi] = i;
        invq[qi] = i;
    }
    for (int col = 0; col < n; col++) {
        const int lstart = t->lp[col];
        const int lend = t->lp[col + 1];
        const int llen = lend - lstart;
        for (int j = lstart; j < lend; j++) {
            if (t->li[j] <= col || t->li[j] >= n) {
                goto bad;
            }
        }
        if (llen > 1) {
            qsort(t->li + lstart, (size_t)llen, sizeof(int), kf_icmp);
        }
        const int ustart = t->up[col];
        const int uend = t->up[col + 1];
        const int ulen = uend - ustart;
        for (int j = ustart; j < uend; j++) {
            if (t->ui[j] < 0 || t->ui[j] > col) {
                goto bad;
            }
        }
        if (ulen > 1) {
            qsort(t->ui + ustart, (size_t)ulen, sizeof(int), kf_icmp);
        }
        /* Diagonal entry must exist and sit last in sorted column U(:, col). */
        if (t->ui[uend - 1] != col) {
            goto bad;
        }
    }

    size_t cap = 4096u;
    size_t used = 0u;
    t->ix = (int *)malloc(cap * sizeof(int));
    if (!t->ix) {
        goto bad;
    }
    int stamp = 0;
    for (int k = 0; k < n;) {
        const int w = kf_choose_width(t, k, mark, &stamp);
        int nr = 0;
        for (int c = k; c < k + w; c++) {
            for (int j = t->up[c]; j < t->up[c + 1]; j++) {
                const int r = t->ui[j];
                if (map[r] < 0) {
                    map[r] = 0;
                    rows[nr++] = r;
                }
            }
            for (int j = t->lp[c]; j < t->lp[c + 1]; j++) {
                const int r = t->li[j];
                if (map[r] < 0) {
                    map[r] = 0;
                    rows[nr++] = r;
                }
            }
        }
        if (nr > 1) {
            qsort(rows, (size_t)nr, sizeof(int), kf_icmp);
        }
        const int base = t->nv;
        if ((size_t)base + (size_t)nr * (size_t)w > (size_t)(INT_MAX - 1)) {
            goto bad;
        }
        t->nv += nr * w;
        for (int i = 0; i < nr; i++) {
            map[rows[i]] = base + i * w;
        }
        kf_panel_t *pn = t->pan + t->np++;
        pn->k = k;
        pn->w = w;
        pn->base = base;
        pn->first = t->ns;
        for (int c = k; c < k + w; c++) {
            const int lane = c - k;
            if (map[c] < 0) {
                goto bad;
            }
            t->diag[c] = map[c] + lane;
            for (int j = t->up[c]; j < t->up[c + 1]; j++) {
                t->us[j] = map[t->ui[j]] + lane;
            }
            const int col = t->q[c];
            for (int j = s->Ap[col]; j < s->Ap[col + 1]; j++) {
                const int raw_r = s->Ai[j];
                if (raw_r < 0 || raw_r >= n) {
                    goto bad;
                }
                const int d = map[inv[raw_r]];
                if (d < 0) {
                    goto bad;
                }
                t->dst[j] = d + lane;
            }
        }
        const int tag = ++stamp;
        for (int c = k; c < k + w; c++) {
            for (int j = t->up[c]; j < t->up[c + 1]; j++) {
                mark[t->ui[j]] = tag;
            }
        }
        for (int i = 0; i < nr && rows[i] < k + w; i++) {
            const int r = rows[i];
            if (mark[r] != tag) {
                continue;
            }
            const int lo = t->lp[r];
            const int len = t->lp[r + 1] - lo;
            if (used + (size_t)len > (size_t)(INT_MAX - 1)) {
                goto bad;
            }
            if (used + (size_t)len > cap) {
                while (cap < used + (size_t)len) {
                    if (cap > SIZE_MAX / 2u) {
                        goto bad;
                    }
                    cap *= 2u;
                }
                int *tmp = (int *)realloc(t->ix, cap * sizeof(int));
                if (!tmp) {
                    goto bad;
                }
                t->ix = tmp;
            }
            kf_step_t *op = t->step + t->ns++;
            op->row = map[r];
            op->lo = lo;
            op->len = len;
            op->ix = (int)used;
            for (int j = 0; j < len; j++) {
                const int d = map[t->li[lo + j]];
                if (d < 0) {
                    goto bad;
                }
                t->ix[used++] = d;
            }
        }
        pn->last = t->ns;
        for (int i = 0; i < nr; i++) {
            map[rows[i]] = -1;
        }
        k += w;
    }

    KF_ALLOC(v, t->nv);
    memset(t->v, 0, ((size_t)t->nv + 1u) * sizeof(double));
    memset(t->l, 0, ((size_t)ln + 1u) * sizeof(double));
    free(map);
    free(inv);
    free(invq);
    free(rows);
    free(mark);
    return t;

bad:
    free(map);
    free(inv);
    free(invq);
    free(rows);
    free(mark);
    klu_frontal_plan_free(t);
    return NULL;
}
#undef KF_ALLOC

#define KF_PANEL_SCALAR(NAME, W)                                           \
static inline int NAME(klu_frontal_plan_t *t, const kf_panel_t *pn) {      \
    double *restrict v = t->v;                                             \
    double *restrict l = t->l;                                             \
    const int *restrict ix = t->ix;                                        \
    const int split = pn->last - (W);                                      \
    for (int a = pn->first; a < split; a++) {                              \
        const kf_step_t o = t->step[a];                                    \
        const double *x = v + o.row;                                       \
        const int *d = ix + o.ix;                                          \
        const double *b = l + o.lo;                                        \
        for (int i = 0; i < o.len; i++) {                                  \
            double *y = v + d[i];                                          \
            const double bv = b[i];                                        \
            for (int lane = 0; lane < (W); lane++) {                       \
                y[lane] -= x[lane] * bv;                                   \
            }                                                              \
        }                                                                  \
    }                                                                      \
    for (int c = 0; c < (W); c++) {                                        \
        const kf_step_t o = t->step[split + c];                            \
        const double pivot = v[o.row + c];                                 \
        if (pivot == 0.0) {                                                \
            return KLU_FRONTAL_ERR_SINGULAR;                               \
        }                                                                  \
        const double inv = 1.0 / pivot;                                    \
        const int *d = ix + o.ix;                                          \
        double *b = l + o.lo;                                              \
        if (c + 1 == (W)) {                                                \
            for (int i = 0; i < o.len; i++) {                              \
                b[i] = v[d[i] + c] * inv;                                  \
            }                                                              \
        } else {                                                           \
            const double *x = v + o.row;                                   \
            for (int i = 0; i < o.len; i++) {                              \
                double *y = v + d[i];                                      \
                const double f = y[c] * inv;                               \
                b[i] = f;                                                  \
                for (int lane = 0; lane < (W); lane++) {                   \
                    y[lane] -= x[lane] * f;                                \
                }                                                          \
            }                                                              \
        }                                                                  \
    }                                                                      \
    return KLU_FRONTAL_OK;                                                 \
}

#define KF_PANEL_SIMD(NAME, W, VEC, LOAD, STORE, SET, FNMADD)              \
static inline int NAME(klu_frontal_plan_t *t, const kf_panel_t *pn) {      \
    double *restrict v = t->v;                                             \
    double *restrict l = t->l;                                             \
    const int *restrict ix = t->ix;                                        \
    const int split = pn->last - (W);                                      \
    for (int a = pn->first; a < split; a++) {                              \
        const kf_step_t o = t->step[a];                                    \
        const VEC x = LOAD(v + o.row);                                     \
        const int *d = ix + o.ix;                                          \
        const double *b = l + o.lo;                                        \
        for (int i = 0; i < o.len; i++) {                                  \
            double *y = v + d[i];                                          \
            STORE(y, FNMADD(x, SET(b[i]), LOAD(y)));                       \
        }                                                                  \
    }                                                                      \
    for (int c = 0; c < (W); c++) {                                        \
        const kf_step_t o = t->step[split + c];                            \
        const double pivot = v[o.row + c];                                 \
        if (pivot == 0.0) {                                                \
            return KLU_FRONTAL_ERR_SINGULAR;                               \
        }                                                                  \
        const double inv = 1.0 / pivot;                                    \
        const int *d = ix + o.ix;                                          \
        double *b = l + o.lo;                                              \
        if (c + 1 == (W)) {                                                \
            for (int i = 0; i < o.len; i++) {                              \
                b[i] = v[d[i] + c] * inv;                                  \
            }                                                              \
        } else {                                                           \
            const VEC x = LOAD(v + o.row);                                 \
            for (int i = 0; i < o.len; i++) {                              \
                double *y = v + d[i];                                      \
                const double f = y[c] * inv;                               \
                b[i] = f;                                                  \
                STORE(y, FNMADD(x, SET(f), LOAD(y)));                      \
            }                                                              \
        }                                                                  \
    }                                                                      \
    return KLU_FRONTAL_OK;                                                 \
}

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && defined(__SSE2__) && defined(__FMA__)
KF_PANEL_SIMD(kf_panel2, 2, __m128d, _mm_loadu_pd, _mm_storeu_pd, _mm_set1_pd, _mm_fnmadd_pd)
#else
KF_PANEL_SCALAR(kf_panel2, 2)
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && defined(__AVX2__) && defined(__FMA__)
KF_PANEL_SIMD(kf_panel4, 4, __m256d, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd, _mm256_fnmadd_pd)
#else
KF_PANEL_SCALAR(kf_panel4, 4)
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && defined(__AVX512F__)
KF_PANEL_SIMD(kf_panel8, 8, __m512d, _mm512_loadu_pd, _mm512_storeu_pd, _mm512_set1_pd, _mm512_fnmadd_pd)
#else
KF_PANEL_SCALAR(kf_panel8, 8)
#endif

#undef KF_PANEL_SIMD
#undef KF_PANEL_SCALAR

static inline int kf_panel1(klu_frontal_plan_t *t, const kf_panel_t *pn) {
    double *restrict v = t->v;
    double *restrict l = t->l;
    for (int a = pn->first; a < pn->last - 1; a++) {
        const kf_step_t o = t->step[a];
        const int *d = t->ix + o.ix;
        const double x = v[o.row];
        const double *b = l + o.lo;
        for (int j = 0; j < o.len; j++) {
            v[d[j]] -= x * b[j];
        }
    }
    const kf_step_t o = t->step[pn->last - 1];
    const double p = v[o.row];
    if (p == 0.0) {
        return KLU_FRONTAL_ERR_SINGULAR;
    }
    const double inv = 1.0 / p;
    const int *d = t->ix + o.ix;
    for (int i = 0; i < o.len; i++) {
        l[o.lo + i] = v[d[i]] * inv;
    }
    return KLU_FRONTAL_OK;
}

int klu_frontal_refactor(klu_frontal_plan_t *t, const double *Ax) {
    if (!t || (!Ax && t->nnz > 0)) {
        return KLU_FRONTAL_ERR_INVALID;
    }
    double *restrict v = t->v;
    if (t->nv > 0) {
        memset(v, 0, (size_t)t->nv * sizeof(double));
    }
    const int *restrict dst = t->dst;
    for (int j = 0; j < t->nnz; j++) {
        v[dst[j]] = Ax[j];
    }
    for (int i = 0; i < t->np; i++) {
        const kf_panel_t *pn = t->pan + i;
        int rc;
        switch (pn->w) {
            case 2:  rc = kf_panel2(t, pn); break;
            case 4:  rc = kf_panel4(t, pn); break;
            case 8:  rc = kf_panel8(t, pn); break;
            default: rc = kf_panel1(t, pn); break;
        }
        if (rc != KLU_FRONTAL_OK) {
            return rc;
        }
    }
    return KLU_FRONTAL_OK;
}

int klu_frontal_solve_with_work(const klu_frontal_plan_t *t,
                                const double *b,
                                double *x,
                                double *w) {
    if (!t || !b || !x || !w) {
        return KLU_FRONTAL_ERR_INVALID;
    }
    const int n = t->n;
    for (int k = 0; k < n; k++) {
        w[k] = b[t->p[k]];
    }
    for (int k = 0; k < n; k++) {
        const double y = w[k];
        for (int j = t->lp[k]; j < t->lp[k + 1]; j++) {
            w[t->li[j]] -= t->l[j] * y;
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        const double p = t->v[t->diag[k]];
        if (p == 0.0) {
            return KLU_FRONTAL_ERR_SINGULAR;
        }
        const double y = w[k] / p;
        w[k] = y;
        for (int j = t->up[k]; j < t->up[k + 1] - 1; j++) {
            w[t->ui[j]] -= t->v[t->us[j]] * y;
        }
    }
    for (int k = 0; k < n; k++) {
        x[t->q[k]] = w[k];
    }
    return KLU_FRONTAL_OK;
}

int klu_frontal_solve(klu_frontal_plan_t *t, const double *b, double *x) {
    if (!t) {
        return KLU_FRONTAL_ERR_INVALID;
    }
    return klu_frontal_solve_with_work(t, b, x, t->work);
}
