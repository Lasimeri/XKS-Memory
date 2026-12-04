/* kernels.c: multi-tier host-CPU vector kernels (AVX2+FMA3 -> SSSE3+SSE3 -> scalar).
 * Includes fused multi-row top-k slice scanners with precomputed |q|, inline namespace/category
 * filtering, and fast-path min-heap threshold checks. */
#include "kernels.h"
#include "search.h"
#include "xksm.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>

static inline void heap_push_inline(xksm_hit *h, size_t *n, size_t K, float s, uint32_t idx)
{
    if (*n < K) {
        size_t c = (*n)++;
        h[c] = (xksm_hit){s, idx};
        while (c && h[(c - 1) / 2].score > h[c].score) {
            xksm_hit t = h[c];
            h[c] = h[(c - 1) / 2];
            h[(c - 1) / 2] = t;
            c = (c - 1) / 2;
        }
        return;
    }
    if (s <= h[0].score)
        return;
    h[0] = (xksm_hit){s, idx};
    size_t c = 0;
    for (;;) {
        size_t l = 2 * c + 1, r = l + 1, m = c;
        if (l < K && h[l].score < h[m].score)
            m = l;
        if (r < K && h[r].score < h[m].score)
            m = r;
        if (m == c)
            break;
        xksm_hit t = h[c];
        h[c] = h[m];
        h[m] = t;
        c = m;
    }
}

static inline int row_passes(const uint32_t *ns_hash, const uint8_t *cat, uint32_t want_ns,
                             int filter_ns, uint32_t cat_mask, size_t i)
{
    if (filter_ns && ns_hash && ns_hash[i] != want_ns)
        return 0;
    if (cat_mask && cat) {
        unsigned c = cat[i];
        if (c >= 32u || !((cat_mask >> c) & 1u))
            return 0;
    }
    return 1;
}

float xksm__dot_f32_scalar(const float *a, const float *b, size_t n)
{
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i)
        s += a[i] * b[i];
    return s;
}

int32_t xksm__dot_i8_scalar(const int8_t *a, const int8_t *b, size_t n)
{
    int32_t s = 0;
    for (size_t i = 0; i < n; ++i)
        s += (int32_t)a[i] * (int32_t)b[i];
    return s;
}

float xksm__lattice_encode(const float *x, size_t n, int8_t *code)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i)
        m = fmaxf(m, fabsf(x[i]));
    if (m == 0.0f) {
        for (size_t i = 0; i < n; ++i)
            code[i] = 0;
        return 0.0f;
    }
    float scale = m / 127.0f, inv = 127.0f / m;
    for (size_t i = 0; i < n; ++i) {
        long q = lrintf(x[i] * inv);
        code[i] = (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
    }
    return scale;
}

void xksm__normalize(float *x, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; ++i)
        s += (double)x[i] * (double)x[i];
    if (s == 0.0)
        return;
    float inv = (float)(1.0 / sqrt(s));
    for (size_t i = 0; i < n; ++i)
        x[i] *= inv;
}

static void scan_f32_scalar(const float *vec, size_t lo, size_t hi, size_t D, const float *q,
                            size_t K, xksm_hit *h, size_t *count_out)
{
    size_t c = 0;
    float thr = -INFINITY;
    for (size_t i = lo; i < hi; ++i) {
        float s = xksm__dot_f32_scalar(q, vec + i * D, D);
        if (c < K || s > thr) {
            heap_push_inline(h, &c, K, s, (uint32_t)i);
            if (c == K)
                thr = h[0].score;
        }
    }
    *count_out = c;
}

static void scan_lattice_scalar(const int8_t *code, const float *scale,
                                const uint32_t *ns_hash, const uint8_t *cat,
                                uint32_t want_ns, int filter_ns, uint32_t cat_mask,
                                size_t lo, size_t hi, size_t D, const int8_t *qcode,
                                size_t K, xksm_hit *h, size_t *count_out)
{
    size_t c = 0;
    float thr = -INFINITY;
    int filtered = filter_ns || cat_mask != 0;
    for (size_t i = lo; i < hi; ++i) {
        if (filtered && !row_passes(ns_hash, cat, want_ns, filter_ns, cat_mask, i))
            continue;
        float s = scale[i] * (float)xksm__dot_i8_scalar(qcode, code + i * D, D);
        if (c < K || s > thr) {
            heap_push_inline(h, &c, K, s, (uint32_t)i);
            if (c == K)
                thr = h[0].score;
        }
    }
    *count_out = c;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define XKSM_HAVE_X86_SIMD 1

/* ---- Tier 2: SSSE3 + SSE3 (128-bit) -------------------------------------------------- */
__attribute__((target("ssse3,sse3"))) static float dot_f32_sse3(const float *a, const float *b,
                                                                size_t n)
{
    __m128 s0 = _mm_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
        s2 = _mm_add_ps(s2, _mm_mul_ps(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8)));
        s3 = _mm_add_ps(s3, _mm_mul_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12)));
    }
    for (; i + 4 <= n; i += 4)
        s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    __m128 s = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float r = _mm_cvtss_f32(s);
    for (; i < n; ++i)
        r += a[i] * b[i];
    return r;
}

__attribute__((target("ssse3,sse3"))) static int32_t dot_i8_ssse3(const int8_t *a, const int8_t *b,
                                                                  size_t n)
{
    const __m128i ones = _mm_set1_epi16(1);
    __m128i acc0 = _mm_setzero_si128(), acc1 = acc0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m128i a0 = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i b0 = _mm_loadu_si128((const __m128i *)(b + i));
        __m128i a1 = _mm_loadu_si128((const __m128i *)(a + i + 16));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(b + i + 16));
        __m128i p0 = _mm_maddubs_epi16(_mm_sign_epi8(a0, a0), _mm_sign_epi8(b0, a0));
        __m128i p1 = _mm_maddubs_epi16(_mm_sign_epi8(a1, a1), _mm_sign_epi8(b1, a1));
        acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(p0, ones));
        acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(p1, ones));
    }
    for (; i + 16 <= n; i += 16) {
        __m128i a0 = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i b0 = _mm_loadu_si128((const __m128i *)(b + i));
        __m128i p0 = _mm_maddubs_epi16(_mm_sign_epi8(a0, a0), _mm_sign_epi8(b0, a0));
        acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(p0, ones));
    }
    __m128i acc = _mm_add_epi32(acc0, acc1);
    acc = _mm_hadd_epi32(acc, acc);
    acc = _mm_hadd_epi32(acc, acc);
    int32_t r = _mm_cvtsi128_si32(acc);
    for (; i < n; ++i)
        r += (int32_t)a[i] * (int32_t)b[i];
    return r;
}

/* Fused 2-row SSE3 f32 scanner: exact same 4-chain reduction order as dot_f32_sse3. */
__attribute__((target("ssse3,sse3"))) static void
scan_f32_sse3(const float *vec, size_t lo, size_t hi, size_t D, const float *q, size_t K,
              xksm_hit *h, size_t *count_out)
{
    size_t c = 0;
    float thr = -INFINITY;
    size_t i = lo;
    for (; i + 2 <= hi; i += 2) {
        const float *r0 = vec + i * D;
        const float *r1 = r0 + D;
        __m128 a0 = _mm_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m128 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        size_t d = 0;
        for (; d + 16 <= D; d += 16) {
            __m128 q0 = _mm_loadu_ps(q + d);
            __m128 q1 = _mm_loadu_ps(q + d + 4);
            __m128 q2 = _mm_loadu_ps(q + d + 8);
            __m128 q3 = _mm_loadu_ps(q + d + 12);
            a0 = _mm_add_ps(a0, _mm_mul_ps(q0, _mm_loadu_ps(r0 + d)));
            a1 = _mm_add_ps(a1, _mm_mul_ps(q1, _mm_loadu_ps(r0 + d + 4)));
            a2 = _mm_add_ps(a2, _mm_mul_ps(q2, _mm_loadu_ps(r0 + d + 8)));
            a3 = _mm_add_ps(a3, _mm_mul_ps(q3, _mm_loadu_ps(r0 + d + 12)));
            b0 = _mm_add_ps(b0, _mm_mul_ps(q0, _mm_loadu_ps(r1 + d)));
            b1 = _mm_add_ps(b1, _mm_mul_ps(q1, _mm_loadu_ps(r1 + d + 4)));
            b2 = _mm_add_ps(b2, _mm_mul_ps(q2, _mm_loadu_ps(r1 + d + 8)));
            b3 = _mm_add_ps(b3, _mm_mul_ps(q3, _mm_loadu_ps(r1 + d + 12)));
        }
        for (; d + 4 <= D; d += 4) {
            __m128 q0 = _mm_loadu_ps(q + d);
            a0 = _mm_add_ps(a0, _mm_mul_ps(q0, _mm_loadu_ps(r0 + d)));
            b0 = _mm_add_ps(b0, _mm_mul_ps(q0, _mm_loadu_ps(r1 + d)));
        }
        __m128 sa = _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3));
        sa = _mm_hadd_ps(sa, sa);
        sa = _mm_hadd_ps(sa, sa);
        float s0 = _mm_cvtss_f32(sa);
        __m128 sb = _mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3));
        sb = _mm_hadd_ps(sb, sb);
        sb = _mm_hadd_ps(sb, sb);
        float s1 = _mm_cvtss_f32(sb);
        for (; d < D; ++d) {
            s0 += q[d] * r0[d];
            s1 += q[d] * r1[d];
        }
        if (c < K || s0 > thr) {
            heap_push_inline(h, &c, K, s0, (uint32_t)i);
            if (c == K)
                thr = h[0].score;
        }
        if (c < K || s1 > thr) {
            heap_push_inline(h, &c, K, s1, (uint32_t)(i + 1));
            if (c == K)
                thr = h[0].score;
        }
    }
    for (; i < hi; ++i) {
        float s = dot_f32_sse3(q, vec + i * D, D);
        if (c < K || s > thr) {
            heap_push_inline(h, &c, K, s, (uint32_t)i);
            if (c == K)
                thr = h[0].score;
        }
    }
    *count_out = c;
}

__attribute__((target("ssse3,sse3"))) static inline int32_t
hsum_i32_128(__m128i v)
{
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}

/* Fused 4-row SSSE3 lattice scanner with precomputed |q|. */
__attribute__((target("ssse3,sse3"))) static void
scan_lattice_ssse3(const int8_t *code, const float *scale,
                   const uint32_t *ns_hash, const uint8_t *cat,
                   uint32_t want_ns, int filter_ns, uint32_t cat_mask,
                   size_t lo, size_t hi, size_t D, const int8_t *qcode,
                   size_t K, xksm_hit *h, size_t *count_out)
{
    int8_t qabs_stk[1024];
    int8_t *qabs_heap = D > sizeof qabs_stk ? malloc(D) : NULL;
    int8_t *qabs = qabs_heap ? qabs_heap : qabs_stk;
    if (D > sizeof qabs_stk && !qabs_heap) {
        scan_lattice_scalar(code, scale, ns_hash, cat, want_ns, filter_ns, cat_mask, lo, hi, D,
                            qcode, K, h, count_out);
        return;
    }
    for (size_t d = 0; d < D; ++d)
        qabs[d] = (int8_t)(qcode[d] < 0 ? -qcode[d] : qcode[d]);

    const __m128i ones = _mm_set1_epi16(1);
    size_t c = 0;
    float thr = -INFINITY;
    int filtered = filter_ns || cat_mask != 0;
    uint32_t batch[4];
    size_t nb = 0;

    for (size_t i = lo; i < hi; ++i) {
        if (filtered && !row_passes(ns_hash, cat, want_ns, filter_ns, cat_mask, i))
            continue;
        batch[nb++] = (uint32_t)i;
        if (nb < 4)
            continue;
        const int8_t *r0 = code + (size_t)batch[0] * D;
        const int8_t *r1 = code + (size_t)batch[1] * D;
        const int8_t *r2 = code + (size_t)batch[2] * D;
        const int8_t *r3 = code + (size_t)batch[3] * D;
        __m128i acc0 = _mm_setzero_si128(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        size_t d = 0;
        for (; d + 16 <= D; d += 16) {
            __m128i qa = _mm_loadu_si128((const __m128i *)(qabs + d));
            __m128i qs = _mm_loadu_si128((const __m128i *)(qcode + d));
            __m128i p0 = _mm_maddubs_epi16(qa, _mm_sign_epi8(_mm_loadu_si128((const __m128i *)(r0 + d)), qs));
            __m128i p1 = _mm_maddubs_epi16(qa, _mm_sign_epi8(_mm_loadu_si128((const __m128i *)(r1 + d)), qs));
            __m128i p2 = _mm_maddubs_epi16(qa, _mm_sign_epi8(_mm_loadu_si128((const __m128i *)(r2 + d)), qs));
            __m128i p3 = _mm_maddubs_epi16(qa, _mm_sign_epi8(_mm_loadu_si128((const __m128i *)(r3 + d)), qs));
            acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(p0, ones));
            acc1 = _mm_add_epi32(acc1, _mm_madd_epi16(p1, ones));
            acc2 = _mm_add_epi32(acc2, _mm_madd_epi16(p2, ones));
            acc3 = _mm_add_epi32(acc3, _mm_madd_epi16(p3, ones));
        }
        int32_t d0 = hsum_i32_128(acc0);
        int32_t d1 = hsum_i32_128(acc1);
        int32_t d2 = hsum_i32_128(acc2);
        int32_t d3 = hsum_i32_128(acc3);
        for (; d < D; ++d) {
            int32_t qv = (int32_t)qcode[d];
            d0 += qv * (int32_t)r0[d];
            d1 += qv * (int32_t)r1[d];
            d2 += qv * (int32_t)r2[d];
            d3 += qv * (int32_t)r3[d];
        }
        float scores[4] = {
            scale[batch[0]] * (float)d0,
            scale[batch[1]] * (float)d1,
            scale[batch[2]] * (float)d2,
            scale[batch[3]] * (float)d3,
        };
        for (int b = 0; b < 4; ++b) {
            if (c < K || scores[b] > thr) {
                heap_push_inline(h, &c, K, scores[b], batch[b]);
                if (c == K)
                    thr = h[0].score;
            }
        }
        nb = 0;
    }
    for (size_t b = 0; b < nb; ++b) {
        uint32_t idx = batch[b];
        const int8_t *r0 = code + (size_t)idx * D;
        __m128i acc0 = _mm_setzero_si128();
        size_t d = 0;
        for (; d + 16 <= D; d += 16) {
            __m128i qa = _mm_loadu_si128((const __m128i *)(qabs + d));
            __m128i qs = _mm_loadu_si128((const __m128i *)(qcode + d));
            __m128i p0 = _mm_maddubs_epi16(qa, _mm_sign_epi8(_mm_loadu_si128((const __m128i *)(r0 + d)), qs));
            acc0 = _mm_add_epi32(acc0, _mm_madd_epi16(p0, ones));
        }
        int32_t d0 = hsum_i32_128(acc0);
        for (; d < D; ++d)
            d0 += (int32_t)qcode[d] * (int32_t)r0[d];
        float s = scale[idx] * (float)d0;
        if (c < K || s > thr) {
            heap_push_inline(h, &c, K, s, idx);
            if (c == K)
                thr = h[0].score;
        }
    }
    free(qabs_heap);
    *count_out = c;
}

/* ---- Tier 1: AVX2 + FMA3 (256-bit) --------------------------------------------------- */
__attribute__((target("avx2,fma"))) static inline float hsum_f32_256(__m256 s)
{
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_movehdup_ps(h));
    return _mm_cvtss_f32(h);
}

__attribute__((target("avx2,fma"))) static inline int32_t hsum_i32_256(__m256i acc)
{
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
    return _mm_cvtsi128_si32(h);
}

__attribute__((target("avx2,fma"))) static float dot_f32_avx2(const float *a, const float *b,
                                                              size_t n)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) { /* 4 independent chains hide the 4-cycle FMA latency */
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    float r = hsum_f32_256(s);
    for (; i < n; ++i)
        r += a[i] * b[i];
    return r;
}

/* |a| * (b * sign(a)) turns signed x signed into the unsigned x signed form vpmaddubsw
 * takes; pair sums peak at 2 * 127 * 127 = 32258 < 32767, so no saturation. */
__attribute__((target("avx2,fma"))) static int32_t dot_i8_avx2(const int8_t *a, const int8_t *b,
                                                               size_t n)
{
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = acc0;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + i + 32));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(b + i + 32));
        __m256i p0 = _mm256_maddubs_epi16(_mm256_sign_epi8(a0, a0), _mm256_sign_epi8(b0, a0));
        __m256i p1 = _mm256_maddubs_epi16(_mm256_sign_epi8(a1, a1), _mm256_sign_epi8(b1, a1));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
    }
    for (; i + 32 <= n; i += 32) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(b + i));
        __m256i p0 = _mm256_maddubs_epi16(_mm256_sign_epi8(a0, a0), _mm256_sign_epi8(b0, a0));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
    }
    int32_t r = hsum_i32_256(_mm256_add_epi32(acc0, acc1));
    for (; i < n; ++i)
        r += (int32_t)a[i] * (int32_t)b[i];
    return r;
}

/* Fused 2-row AVX2+FMA3 f32 scanner: exact same 4-chain reduction order as dot_f32_avx2
 * (zero YMM spills, shared query loads, bit-exact parity with dot_f32_avx2). */
__attribute__((target("avx2,fma"))) static void
scan_f32_avx2(const float *vec, size_t lo, size_t hi, size_t D, const float *q, size_t K,
              xksm_hit *h, size_t *count_out)
{
    size_t c = 0;
    float thr = -INFINITY;
    size_t i = lo;
    for (; i + 2 <= hi; i += 2) {
        const float *r0 = vec + i * D;
        const float *r1 = r0 + D;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m256 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        size_t d = 0;
        for (; d + 32 <= D; d += 32) {
            __m256 q0 = _mm256_loadu_ps(q + d);
            __m256 q1 = _mm256_loadu_ps(q + d + 8);
            __m256 q2 = _mm256_loadu_ps(q + d + 16);
            __m256 q3 = _mm256_loadu_ps(q + d + 24);
            a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(r0 + d), a0);
            a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(r0 + d + 8), a1);
            a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(r0 + d + 16), a2);
            a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(r0 + d + 24), a3);
            b0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(r1 + d), b0);
            b1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(r1 + d + 8), b1);
            b2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(r1 + d + 16), b2);
            b3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(r1 + d + 24), b3);
        }
        for (; d + 8 <= D; d += 8) {
            __m256 q0 = _mm256_loadu_ps(q + d);
            a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(r0 + d), a0);
            b0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(r1 + d), b0);
        }
        float s0 = hsum_f32_256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        float s1 = hsum_f32_256(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
        for (; d < D; ++d) {
            s0 += q[d] * r0[d];
            s1 += q[d] * r1[d];
        }
        if (c < K || s0 > thr) {
            heap_push_inline(h, &c, K, s0, (uint32_t)i);
            if (c == K)
                thr = h[0].score;
        }
        if (c < K || s1 > thr) {
            heap_push_inline(h, &c, K, s1, (uint32_t)(i + 1));
            if (c == K)
                thr = h[0].score;
        }
    }
    for (; i < hi; ++i) {
        float s = dot_f32_avx2(q, vec + i * D, D);
        if (c < K || s > thr) {
            heap_push_inline(h, &c, K, s, (uint32_t)i);
            if (c == K)
                thr = h[0].score;
        }
    }
    *count_out = c;
}

/* Fused 4-row AVX2+FMA3 lattice scanner:
 * - Precomputes |q| once outside the row loop (halves vpsignb count)
 * - Scores 4 rows in parallel per loop iteration (even under inline ns/cat filter)
 * - Eliminates per-row call, atomic load, and vzeroupper transition
 * - Inline threshold check skips heap sift-down for >99% of rows. */
__attribute__((target("avx2,fma"))) static void
scan_lattice_avx2(const int8_t *code, const float *scale,
                  const uint32_t *ns_hash, const uint8_t *cat,
                  uint32_t want_ns, int filter_ns, uint32_t cat_mask,
                  size_t lo, size_t hi, size_t D, const int8_t *qcode,
                  size_t K, xksm_hit *h, size_t *count_out)
{
    int8_t qabs_stk[1024];
    int8_t *qabs_heap = D > sizeof qabs_stk ? malloc(D) : NULL;
    int8_t *qabs = qabs_heap ? qabs_heap : qabs_stk;
    if (D > sizeof qabs_stk && !qabs_heap) {
        scan_lattice_scalar(code, scale, ns_hash, cat, want_ns, filter_ns, cat_mask, lo, hi, D,
                            qcode, K, h, count_out);
        return;
    }
    for (size_t d = 0; d < D; ++d)
        qabs[d] = (int8_t)(qcode[d] < 0 ? -qcode[d] : qcode[d]);

    const __m256i ones = _mm256_set1_epi16(1);
    size_t c = 0;
    float thr = -INFINITY;
    int filtered = filter_ns || cat_mask != 0;
    uint32_t batch[4];
    size_t nb = 0;

    for (size_t i = lo; i < hi; ++i) {
        if (filtered && !row_passes(ns_hash, cat, want_ns, filter_ns, cat_mask, i))
            continue;
        batch[nb++] = (uint32_t)i;
        if (nb < 4)
            continue;
        const int8_t *r0 = code + (size_t)batch[0] * D;
        const int8_t *r1 = code + (size_t)batch[1] * D;
        const int8_t *r2 = code + (size_t)batch[2] * D;
        const int8_t *r3 = code + (size_t)batch[3] * D;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        size_t d = 0;
        for (; d + 32 <= D; d += 32) {
            __m256i qa = _mm256_loadu_si256((const __m256i *)(qabs + d));
            __m256i qs = _mm256_loadu_si256((const __m256i *)(qcode + d));
            __m256i p0 = _mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(r0 + d)), qs));
            __m256i p1 = _mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(r1 + d)), qs));
            __m256i p2 = _mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(r2 + d)), qs));
            __m256i p3 = _mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(r3 + d)), qs));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2, ones));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3, ones));
        }
        int32_t d0 = hsum_i32_256(acc0);
        int32_t d1 = hsum_i32_256(acc1);
        int32_t d2 = hsum_i32_256(acc2);
        int32_t d3 = hsum_i32_256(acc3);
        for (; d < D; ++d) {
            int32_t qv = (int32_t)qcode[d];
            d0 += qv * (int32_t)r0[d];
            d1 += qv * (int32_t)r1[d];
            d2 += qv * (int32_t)r2[d];
            d3 += qv * (int32_t)r3[d];
        }
        float scores[4] = {
            scale[batch[0]] * (float)d0,
            scale[batch[1]] * (float)d1,
            scale[batch[2]] * (float)d2,
            scale[batch[3]] * (float)d3,
        };
        for (int b = 0; b < 4; ++b) {
            if (c < K || scores[b] > thr) {
                heap_push_inline(h, &c, K, scores[b], batch[b]);
                if (c == K)
                    thr = h[0].score;
            }
        }
        nb = 0;
    }
    for (size_t b = 0; b < nb; ++b) {
        uint32_t idx = batch[b];
        const int8_t *r0 = code + (size_t)idx * D;
        __m256i acc0 = _mm256_setzero_si256();
        size_t d = 0;
        for (; d + 32 <= D; d += 32) {
            __m256i qa = _mm256_loadu_si256((const __m256i *)(qabs + d));
            __m256i qs = _mm256_loadu_si256((const __m256i *)(qcode + d));
            __m256i p0 = _mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(r0 + d)), qs));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
        }
        int32_t d0 = hsum_i32_256(acc0);
        for (; d < D; ++d)
            d0 += (int32_t)qcode[d] * (int32_t)r0[d];
        float s = scale[idx] * (float)d0;
        if (c < K || s > thr) {
            heap_push_inline(h, &c, K, s, idx);
            if (c == K)
                thr = h[0].score;
        }
    }
    free(qabs_heap);
    *count_out = c;
}
#endif

static _Atomic int g_simd_tier = XKSM_SIMD_AUTO;

static int detect_tier(void)
{
#ifdef XKSM_HAVE_X86_SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return XKSM_SIMD_AVX2;
    if (__builtin_cpu_supports("ssse3") && __builtin_cpu_supports("sse3"))
        return XKSM_SIMD_SSSE3;
#endif
    return XKSM_SIMD_SCALAR;
}

int xksm__simd_tier(void)
{
    int v = atomic_load_explicit(&g_simd_tier, memory_order_relaxed);
    if (v < 0) {
        v = detect_tier();
        atomic_store_explicit(&g_simd_tier, v, memory_order_relaxed);
    }
    return v;
}

void xksm__simd_force_tier(int tier)
{
    if (tier < XKSM_SIMD_AUTO)
        tier = XKSM_SIMD_AUTO;
    if (tier > XKSM_SIMD_AVX2)
        tier = XKSM_SIMD_AVX2;
    if (tier > XKSM_SIMD_SCALAR) {
        int hw = detect_tier();
        if (tier > hw)
            tier = hw;
    }
    atomic_store_explicit(&g_simd_tier, tier, memory_order_relaxed);
}

const char *xksm_simd_name(void)
{
    switch (xksm__simd_tier()) {
    case XKSM_SIMD_AVX2:
        return "avx2+fma";
    case XKSM_SIMD_SSSE3:
        return "ssse3+sse3";
    default:
        return "scalar";
    }
}

const char *xksm__vector_kernel(void)
{
    return xksm_simd_name();
}

float xksm__dot_f32(const float *a, const float *b, size_t n)
{
#ifdef XKSM_HAVE_X86_SIMD
    int t = xksm__simd_tier();
    if (t == XKSM_SIMD_AVX2)
        return dot_f32_avx2(a, b, n);
    if (t == XKSM_SIMD_SSSE3)
        return dot_f32_sse3(a, b, n);
#endif
    return xksm__dot_f32_scalar(a, b, n);
}

int32_t xksm__dot_i8(const int8_t *a, const int8_t *b, size_t n)
{
#ifdef XKSM_HAVE_X86_SIMD
    int t = xksm__simd_tier();
    if (t == XKSM_SIMD_AVX2)
        return dot_i8_avx2(a, b, n);
    if (t == XKSM_SIMD_SSSE3)
        return dot_i8_ssse3(a, b, n);
#endif
    return xksm__dot_i8_scalar(a, b, n);
}

void xksm__scan_f32_slice(const float *vec, size_t lo, size_t hi, size_t D, const float *q,
                          size_t K, xksm_hit *h, size_t *count_out)
{
#ifdef XKSM_HAVE_X86_SIMD
    int t = xksm__simd_tier();
    if (t == XKSM_SIMD_AVX2) {
        scan_f32_avx2(vec, lo, hi, D, q, K, h, count_out);
        return;
    }
    if (t == XKSM_SIMD_SSSE3) {
        scan_f32_sse3(vec, lo, hi, D, q, K, h, count_out);
        return;
    }
#endif
    scan_f32_scalar(vec, lo, hi, D, q, K, h, count_out);
}

void xksm__scan_lattice_slice(const int8_t *code, const float *scale,
                              const uint32_t *ns_hash, const uint8_t *cat,
                              uint32_t want_ns, int filter_ns, uint32_t cat_mask,
                              size_t lo, size_t hi, size_t D, const int8_t *qcode,
                              size_t K, xksm_hit *h, size_t *count_out)
{
#ifdef XKSM_HAVE_X86_SIMD
    int t = xksm__simd_tier();
    if (t == XKSM_SIMD_AVX2) {
        scan_lattice_avx2(code, scale, ns_hash, cat, want_ns, filter_ns, cat_mask, lo, hi, D,
                          qcode, K, h, count_out);
        return;
    }
    if (t == XKSM_SIMD_SSSE3) {
        scan_lattice_ssse3(code, scale, ns_hash, cat, want_ns, filter_ns, cat_mask, lo, hi, D,
                           qcode, K, h, count_out);
        return;
    }
#endif
    scan_lattice_scalar(code, scale, ns_hash, cat, want_ns, filter_ns, cat_mask, lo, hi, D, qcode,
                        K, h, count_out);
}
