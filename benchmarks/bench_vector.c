/* bench_vector.c: fused multi-row multi-tier SIMD scan benchmark across all 3 tiers
 * (AVX2+FMA3, SSSE3+SSE3, scalar) for both f32 and square-lattice int8 codes.
 * usage: bench_vector [N=100000] [dim=128] [queries=100] [k=10] [rerank=100] [clusters=1000] */
#define _POSIX_C_SOURCE 200809L
#include "../src/vector/kernels.h"
#include "../src/vector/search.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static uint64_t rng = 0x9e3779b97f4a7c15u;
static double uni(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return ((double)(rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static float gauss(void)
{
    return (float)(sqrt(-2.0 * log(uni())) * cos(6.283185307179586 * uni()));
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int has(const xksm_hit *h, size_t n, uint32_t i)
{
    for (size_t k = 0; k < n; ++k)
        if (h[k].index == i)
            return 1;
    return 0;
}

int main(int argc, char **argv)
{
    size_t N = argc > 1 ? strtoul(argv[1], NULL, 10) : 100000;
    size_t D = argc > 2 ? strtoul(argv[2], NULL, 10) : 128;
    size_t Q = argc > 3 ? strtoul(argv[3], NULL, 10) : 100;
    size_t K = argc > 4 ? strtoul(argv[4], NULL, 10) : 10;
    size_t R = argc > 5 ? strtoul(argv[5], NULL, 10) : 100;
    size_t C = argc > 6 ? strtoul(argv[6], NULL, 10) : 1000;
    if (!N || !D || !Q || !K || R < K || R > 1024 || !C || N > UINT32_MAX)
        return 2;

    float *v = malloc(N * D * sizeof(float)), *cen = malloc(C * D * sizeof(float));
    float *q = malloc(Q * D * sizeof(float)), *vs = malloc(N * sizeof(float));
    int8_t *code = malloc(N * D), *qc = malloc(D);
    xksm_hit *truth = malloc(Q * K * sizeof(xksm_hit)), *cand = malloc(R * sizeof(xksm_hit));
    xksm_hit *rr = malloc(K * sizeof(xksm_hit));
    double *t = malloc(Q * sizeof(double));
    if (!v || !cen || !q || !vs || !code || !qc || !truth || !cand || !rr || !t)
        return 1;

    for (size_t i = 0; i < C * D; ++i)
        cen[i] = gauss();
    for (size_t c = 0; c < C; ++c)
        xksm__normalize(cen + c * D, D);
    const float spread = 0.5f;
    for (size_t i = 0; i < N; ++i) {
        const float *c = cen + (size_t)(uni() * (double)C) * D;
        for (size_t j = 0; j < D; ++j)
            v[i * D + j] = c[j] + spread * gauss() / sqrtf((float)D);
        xksm__normalize(v + i * D, D);
        vs[i] = xksm__lattice_encode(v + i * D, D, code + i * D);
    }
    for (size_t i = 0; i < Q; ++i) {
        const float *c = cen + (size_t)(uni() * (double)C) * D;
        for (size_t j = 0; j < D; ++j)
            q[i * D + j] = c[j] + spread * gauss() / sqrtf((float)D);
        xksm__normalize(q + i * D, D);
    }

    printf("N %zu, dim %zu, %zu queries, k %zu, rerank %zu, default simd %s\n", N, D, Q, K, R,
           xksm_simd_name());
    printf("f32 data %.1f MB, lattice codes %.1f MB (+ %.1f MB scales)\n",
           (double)(N * D * 4) / 1e6, (double)(N * D) / 1e6, (double)(N * 4) / 1e6);

    /* Ground truth with exact f32 topk */
    for (size_t qi = 0; qi < Q; ++qi)
        (void)xksm__f32_topk(NULL, v, N, D, q + qi * D, K, truth + qi * K);

    static const int tiers[3] = {XKSM_SIMD_AVX2, XKSM_SIMD_SSSE3, XKSM_SIMD_SCALAR};
    for (int ti = 0; ti < 3; ++ti) {
        xksm__simd_force_tier(tiers[ti]);
        const char *tname = xksm_simd_name();

        /* Fused f32 scan */
        for (size_t qi = 0; qi < Q; ++qi) {
            double a = now_s();
            (void)xksm__f32_topk(NULL, v, N, D, q + qi * D, K, rr);
            t[qi] = now_s() - a;
        }
        qsort(t, Q, sizeof(double), cmp_d);
        double med_f32 = t[Q / 2];

        /* Fused lattice i8 + exact f32 rerank */
        size_t found = 0;
        for (size_t qi = 0; qi < Q; ++qi) {
            const float *qq = q + qi * D;
            double a = now_s();
            (void)xksm__lattice_encode(qq, D, qc);
            size_t nc = xksm__lattice_topk(NULL, code, vs, N, D, qc, R, cand);
            size_t nr = xksm__f32_rerank(v, D, qq, cand, nc, K, rr);
            t[qi] = now_s() - a;
            for (size_t k = 0; k < nr; ++k)
                found += (size_t)has(truth + qi * K, K, rr[k].index);
        }
        qsort(t, Q, sizeof(double), cmp_d);
        double med_i8 = t[Q / 2];
        double gb_f32 = (double)(N * D * 4) / med_f32 / 1e9;
        double gb_i8 = (double)(N * D + N * 4) / med_i8 / 1e9;
        printf("tier %-10s | f32 %7.3f ms (%5.2f GB/s) | lattice+rerank %6.3f ms (%5.2f GB/s) | recall@%zu %.4f\n",
               tname, med_f32 * 1e3, gb_f32, med_i8 * 1e3, gb_i8, K,
               (double)found / (double)(Q * K));
    }
    xksm__simd_force_tier(XKSM_SIMD_AUTO);
    free(v);
    free(cen);
    free(q);
    free(vs);
    free(code);
    free(qc);
    free(truth);
    free(cand);
    free(rr);
    free(t);
    return 0;
}
