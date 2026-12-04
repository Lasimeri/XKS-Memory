/* test_vector.c: multi-tier SIMD kernels (AVX2+FMA3, SSSE3+SSE3, scalar) against references
 * for every length 0..1100 (all tail paths), int8 saturation worst case, lattice encoding bounds. */
#include "test.h"

#include "../src/vector/kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng = 0x9e3779b97f4a7c15u;
static double uni(void) /* [0, 1) */
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (double)(rng >> 11) * (1.0 / 9007199254740992.0);
}

int main(void)
{
    printf("default simd tier: %s\n", xksm_simd_name());
    CHECK(strcmp(xksm_simd_name(), xksm__vector_kernel()) == 0);

    enum { MAXN = 1100 };
    static float a[MAXN], b[MAXN], r[MAXN];
    static int8_t qa[MAXN], qb[MAXN];

    /* Test all 3 host-CPU SIMD tiers: scalar (0), ssse3+sse3 (1), avx2+fma (2). */
    static const int tiers[3] = {XKSM_SIMD_SCALAR, XKSM_SIMD_SSSE3, XKSM_SIMD_AVX2};
    for (int ti = 0; ti < 3; ++ti) {
        xksm__simd_force_tier(tiers[ti]);
        printf("testing tier %d -> %s\n", tiers[ti], xksm_simd_name());
        rng = 0x9e3779b97f4a7c15u;
        int f32_bad = 0, i8_bad = 0, enc_bad = 0;
        double worst_rel = 0.0;

        for (size_t n = 0; n <= MAXN; ++n) {
            for (size_t i = 0; i < n; ++i) {
                a[i] = (float)(uni() * 2.0 - 1.0);
                b[i] = (float)(uni() * 2.0 - 1.0);
            }
            double ref = 0.0, mag = 0.0;
            for (size_t i = 0; i < n; ++i) {
                ref += (double)a[i] * (double)b[i];
                mag += fabs((double)a[i] * (double)b[i]);
            }
            double got = (double)xksm__dot_f32(a, b, n);
            double rel = mag > 0 ? fabs(got - ref) / mag : fabs(got);
            if (rel > worst_rel)
                worst_rel = rel;
            f32_bad += rel > 1e-5;

            float sa = xksm__lattice_encode(a, n, qa);
            (void)xksm__lattice_encode(b, n, qb);
            int maxc = 0;
            for (size_t i = 0; i < n; ++i) {
                int c = qa[i] < 0 ? -qa[i] : qa[i];
                maxc = c > maxc ? c : maxc;
                enc_bad += qa[i] == -128 || fabsf(a[i] - sa * (float)qa[i]) > sa * 0.5f * 1.0001f;
            }
            enc_bad += n > 0 && maxc != 127;
            /* int8 must be bit-exact against scalar across all 3 tiers */
            i8_bad += xksm__dot_i8(qa, qb, n) != xksm__dot_i8_scalar(qa, qb, n);
        }
        printf("  tier %-10s f32 worst rel %.3g\n", xksm_simd_name(), worst_rel);
        CHECK(f32_bad == 0);
        CHECK(i8_bad == 0);
        CHECK(enc_bad == 0);

        /* saturation worst case */
        for (size_t i = 0; i < MAXN; ++i) {
            qa[i] = (int8_t)(i & 1 ? -127 : 127);
            qb[i] = qa[i];
        }
        CHECK(xksm__dot_i8(qa, qb, MAXN) == 127 * 127 * MAXN);
        for (size_t i = 0; i < MAXN; ++i)
            qb[i] = (int8_t)-qa[i];
        CHECK(xksm__dot_i8(qa, qb, MAXN) == -127 * 127 * MAXN);
    }
    xksm__simd_force_tier(XKSM_SIMD_AUTO);

    /* zero vector, normalization */
    for (size_t i = 0; i < 64; ++i)
        r[i] = 0.0f;
    CHECK(xksm__lattice_encode(r, 64, qa) == 0.0f && qa[0] == 0 && qa[63] == 0);
    for (size_t i = 0; i < 768; ++i)
        r[i] = (float)(uni() - 0.5);
    xksm__normalize(r, 768);
    CHECK(fabs((double)xksm__dot_f32_scalar(r, r, 768) - 1.0) < 1e-5);
    return test_report("vector");
}
