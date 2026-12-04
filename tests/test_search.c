/* test_search.c: parallel top-k equals brute-force across ALL 3 SIMD tiers (avx2+fma,
 * ssse3+sse3, scalar), inline ns/cat filter parity, pool sizes 1..128, and rerank k==0 guard. */
#include "test.h"

#include "../src/core/pool.h"
#include "../src/vector/kernels.h"
#include "../src/vector/search.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0x9e3779b97f4a7c15u;
static float uni(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)((double)(rng >> 11) * (1.0 / 9007199254740992.0)) - 0.5f;
}

static int cmp_desc(const void *a, const void *b)
{
    const xksm_hit *x = a, *y = b;
    if (x->score != y->score)
        return x->score < y->score ? 1 : -1;
    return x->index > y->index ? 1 : x->index < y->index ? -1 : 0;
}

static int same(const xksm_hit *a, const xksm_hit *b, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        if (a[i].index != b[i].index || a[i].score != b[i].score)
            return 0;
    return 1;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    enum { N = 5003, D = 128, K = 10 };
    float *v = malloc(sizeof(float) * N * D), *sc = malloc(sizeof(float) * N), q[D];
    int8_t *code = malloc((size_t)N * D), qc[D];
    uint32_t *nsh = malloc(sizeof(uint32_t) * N);
    uint8_t *cat = malloc(N);
    xksm_hit *all = malloc(sizeof(xksm_hit) * N), ref[K], refl[K], got[K + 8];
    for (size_t i = 0; i < (size_t)N * D; ++i)
        v[i] = uni();
    for (size_t i = 0; i < N; ++i) {
        sc[i] = xksm__lattice_encode(v + i * D, D, code + i * D);
        nsh[i] = (uint32_t)(i % 5);
        cat[i] = (uint8_t)(i % 6);
    }
    for (size_t i = 0; i < D; ++i)
        q[i] = uni();
    (void)xksm__lattice_encode(q, D, qc);

    /* Verify ALL 3 SIMD tiers produce identical lattice results & exact f32 parity */
    xksm_hit ref_scalar_l[K], ref_filt_scalar[K];
    size_t nf_scalar = 0;
    xksm__simd_force_tier(XKSM_SIMD_SCALAR);
    CHECK(xksm__lattice_topk(NULL, code, sc, N, D, qc, K, ref_scalar_l) == K);
    CHECK(xksm__lattice_topk_filtered(NULL, code, sc, nsh, cat, 3u, 1, 1u << 2, N, D, qc, K,
                                      ref_filt_scalar, &nf_scalar) == XKSM_OK &&
          nf_scalar == K);

    static const int tiers[3] = {XKSM_SIMD_SCALAR, XKSM_SIMD_SSSE3, XKSM_SIMD_AVX2};
    for (int ti = 0; ti < 3; ++ti) {
        xksm__simd_force_tier(tiers[ti]);
        for (size_t i = 0; i < N; ++i)
            all[i] = (xksm_hit){xksm__dot_f32(q, v + i * D, D), (uint32_t)i};
        qsort(all, N, sizeof *all, cmp_desc);
        CHECK(xksm__f32_topk(NULL, v, N, D, q, K, ref) == K);
        CHECK(same(ref, all, K));

        for (size_t i = 0; i < N; ++i)
            all[i] = (xksm_hit){sc[i] * (float)xksm__dot_i8(qc, code + i * D, D), (uint32_t)i};
        qsort(all, N, sizeof *all, cmp_desc);
        CHECK(xksm__lattice_topk(NULL, code, sc, N, D, qc, K, refl) == K);
        CHECK(same(refl, all, K));
        CHECK(same(refl, ref_scalar_l, K));

        /* Inline filtered lattice scan parity across all 3 SIMD tiers */
        xksm_hit fgot[K];
        size_t nf = 0;
        CHECK(xksm__lattice_topk_filtered(NULL, code, sc, nsh, cat, 3u, 1, 1u << 2, N, D, qc, K,
                                          fgot, &nf) == XKSM_OK &&
              nf == K && same(fgot, ref_filt_scalar, K));
    }
    xksm__simd_force_tier(XKSM_SIMD_AUTO);

    /* Recompute reference for default tier */
    CHECK(xksm__f32_topk(NULL, v, N, D, q, K, ref) == K);
    CHECK(xksm__lattice_topk(NULL, code, sc, N, D, qc, K, refl) == K);

    /* every pool size gives the same answer */
    static const unsigned sizes[] = {1, 2, 3, 7, 8, 16, 64, 128};
    int mismatch = 0;
    for (size_t s = 0; s < sizeof sizes / sizeof *sizes; ++s) {
        xksm_pool *p = xksm__pool_create(sizes[s]);
        CHECK(p != NULL && xksm__pool_size(p) == sizes[s]);
        for (int rep = 0; rep < 3; ++rep) {
            mismatch += xksm__f32_topk(p, v, N, D, q, K, got) != K || !same(got, ref, K);
            mismatch += xksm__lattice_topk(p, code, sc, N, D, qc, K, got) != K ||
                        !same(got, refl, K);
        }
        size_t m = xksm__f32_topk(p, v, 5, D, q, K, got);
        xksm_hit small[5];
        size_t ms = xksm__f32_topk(NULL, v, 5, D, q, K, small);
        mismatch += m != 5 || ms != 5 || !same(got, small, 5);
        xksm__pool_destroy(p);
    }
    printf("pool sizes 1..128: %d mismatches\n", mismatch);
    CHECK(mismatch == 0);

    /* rerank: exact rescoring + k==0 guard */
    xksm_hit cand[100], rr[K];
    size_t nc = xksm__lattice_topk(NULL, code, sc, N, D, qc, 100, cand);
    CHECK(nc == 100 && xksm__f32_rerank(v, D, q, cand, nc, K, rr) == K);
    CHECK(xksm__f32_rerank(v, D, q, cand, nc, 0, rr) == 0);
    CHECK(rr[0].score >= rr[K - 1].score);

    /* handle setting (auto-core scaling up to 64 cores / 128 threads) */
    xksm *x = NULL;
    test_remove_db(argv[1]);
    int auto_r = 0, auto_e = 0;
    xksm_auto_threads(&auto_r, &auto_e);
    CHECK(auto_r >= 1 && auto_r <= 64 && auto_e >= 1 && auto_e <= XKSM_THREADS_MAX);
    CHECK(xksm_open(argv[1], &x) == XKSM_OK);
    CHECK(xksm_get_threads(x) >= 1 && xksm_get_threads(x) <= XKSM_THREADS_MAX);
    CHECK(xksm_get_embed_threads(x) >= 1 && xksm_get_embed_threads(x) <= XKSM_THREADS_MAX);
    int orig_r = xksm_get_threads(x);
    CHECK(xksm_set_embed_threads(x, 2) == 2 && xksm_get_embed_threads(x) == 2);
    CHECK(xksm_set_embed_threads(x, 0) == 1 && xksm_set_embed_threads(x, 999) == XKSM_THREADS_MAX);
    CHECK(xksm_set_embed_threads(x, 4) == 4 && xksm_get_threads(x) == orig_r);
    CHECK(xksm_set_threads(x, 0) == 1 && xksm_set_threads(x, 1000) == 128);
    CHECK(xksm_set_threads(x, 16) == 16 && xksm_get_threads(x) == 16);
    xksm_close(x);
    test_remove_db(argv[1]);

    free(v);
    free(sc);
    free(code);
    free(nsh);
    free(cat);
    free(all);
    return test_report("search");
}
