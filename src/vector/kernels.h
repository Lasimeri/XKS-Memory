/* kernels.h: private vector kernels (CPU). Multi-tier runtime dispatch:
 * AVX2+FMA3 -> SSSE3+SSE3 -> portable scalar C17. */
#ifndef XKSM_VECTOR_KERNELS_H
#define XKSM_VECTOR_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct xksm_hit xksm_hit;

enum xksm_simd_tier {
    XKSM_SIMD_AUTO = -1,
    XKSM_SIMD_SCALAR = 0,
    XKSM_SIMD_SSSE3 = 1,
    XKSM_SIMD_AVX2 = 2
};

/* Active runtime SIMD tier (XKSM_SIMD_SCALAR / XKSM_SIMD_SSSE3 / XKSM_SIMD_AVX2). */
int xksm__simd_tier(void);

/* Force a specific tier for verification tests; pass XKSM_SIMD_AUTO (-1) to restore CPUID. */
void xksm__simd_force_tier(int tier);

/* f32 dot product: plain C reference and the run-time selected best kernel */
float xksm__dot_f32_scalar(const float *a, const float *b, size_t n);
float xksm__dot_f32(const float *a, const float *b, size_t n);

/* int8 lattice dot product (codes in [-127, 127]) */
int32_t xksm__dot_i8_scalar(const int8_t *a, const int8_t *b, size_t n);
int32_t xksm__dot_i8(const int8_t *a, const int8_t *b, size_t n);

/* Fused multi-row top-k slice scanners (eliminate per-row call, atomic load, and vzeroupper). */
void xksm__scan_f32_slice(const float *vec, size_t lo, size_t hi, size_t D, const float *q,
                          size_t K, xksm_hit *h, size_t *count_out);

void xksm__scan_lattice_slice(const int8_t *code, const float *scale,
                              const uint32_t *ns_hash, const uint8_t *cat,
                              uint32_t want_ns, int filter_ns, uint32_t cat_mask,
                              size_t lo, size_t hi, size_t D, const int8_t *qcode,
                              size_t K, xksm_hit *h, size_t *count_out);

/* Square-lattice quantization: scale = max|x| / 127, code = round(x / scale) in
 * [-127, 127]. Returns the scale; x ~= scale * code. */
float xksm__lattice_encode(const float *x, size_t n, int8_t *code);

/* Normalize x to unit length in place (no-op for the zero vector). */
void xksm__normalize(float *x, size_t n);

/* Name of the selected kernels: "avx2+fma", "ssse3+sse3", or "scalar". */
const char *xksm__vector_kernel(void);

#ifdef __cplusplus
}
#endif
#endif
