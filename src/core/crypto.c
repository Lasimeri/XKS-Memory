/* crypto.c: Post-quantum cryptography in zero-dependency C17:
 *   - NIST FIPS 202: Keccak-f[1600] (SHA3-256, SHA3-512, SHAKE128, SHAKE256,
 *     HMAC-SHA3-512, PBKDF2-HMAC-SHA3-512)
 *   - RFC 8439: ChaCha20-Poly1305 AEAD (runtime AVX2 8-block SIMD + constant-time scalar)
 *   - NIST FIPS 203: ML-KEM-1024 (Category 5) KeyGen, Encaps, Decaps (implicit rejection)
 *   - XKSMENC3 authenticated streaming file encryption container */
#define _POSIX_C_SOURCE 200809L
#include "crypto.h"
#include "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define XKSM_HAVE_X86_AVX2 1
#else
#define XKSM_HAVE_X86_AVX2 0
#endif

void xksm__memzero(void *p, size_t n)
{
    volatile uint8_t *vp = (volatile uint8_t *)p;
    for (size_t i = 0; i < n; ++i)
        vp[i] = 0;
}

int xksm__ct_eq(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint32_t diff = 0;
    for (size_t i = 0; i < n; ++i)
        diff |= (uint32_t)(a[i] ^ b[i]);
    return (int)((diff - 1u) >> 31);
}

static inline uint32_t load32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint32_t load32_be(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline void store32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static inline void store32_be(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline void store64_le(uint8_t *p, uint64_t v)
{
    store32_le(p, (uint32_t)(v & 0xffffffffu));
    store32_le(p + 4, (uint32_t)(v >> 32));
}

static inline void store64_be(uint8_t *p, uint64_t v)
{
    store32_be(p, (uint32_t)(v >> 32));
    store32_be(p + 4, (uint32_t)(v & 0xffffffffu));
}

static inline uint64_t rotl64(uint64_t x, unsigned n)
{
    return (x << n) | (x >> (64u - n));
}

/* ---- CSPRNG (/dev/urandom) -------------------------------------------------------------- */
xksm_status xksm_random_bytes(uint8_t *buf, size_t len)
{
    if (!buf && len)
        return XKSM_EINVAL;
    if (!len)
        return XKSM_OK;
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return XKSM_EIO;
    size_t got = 0;
    while (got < len) {
        ssize_t r = read(fd, buf + got, len - got);
        if (r < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            xksm__memzero(buf, got);
            return XKSM_EIO;
        }
        if (r == 0) {
            close(fd);
            xksm__memzero(buf, got);
            return XKSM_EIO;
        }
        got += (size_t)r;
    }
    close(fd);
    return XKSM_OK;
}

/* ==== 1. NIST FIPS 202: Keccak-f[1600], SHA3-256, SHA3-512, SHAKE128, SHAKE256 ========== */
static const uint64_t k_keccak_rc[24] = {
    0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull, 0x8000000080008000ull,
    0x000000000000808bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
    0x000000000000008aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
    0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull, 0x8000000000008003ull,
    0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800aull, 0x800000008000000aull,
    0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull};

static const unsigned k_keccak_rho[24] = {1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
                                          27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44};
static const unsigned k_keccak_pi[24] = {10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
                                         15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1};

static void keccak_f1600(uint64_t st[25])
{
    uint64_t bc[5];
    for (int r = 0; r < 24; ++r) {
        /* Theta */
        for (int i = 0; i < 5; ++i)
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        for (int i = 0; i < 5; ++i) {
            uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1u);
            for (int j = 0; j < 25; j += 5)
                st[j + i] ^= t;
        }
        /* Rho + Pi */
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            unsigned j = k_keccak_pi[i];
            bc[0] = st[j];
            st[j] = rotl64(t, k_keccak_rho[i]);
            t = bc[0];
        }
        /* Chi */
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i)
                bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i)
                st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        /* Iota */
        st[0] ^= k_keccak_rc[r];
    }
}

static inline void xor_byte(uint64_t st[25], size_t idx, uint8_t b)
{
    st[idx >> 3] ^= (uint64_t)b << ((idx & 7u) * 8u);
}

static inline uint8_t get_byte(const uint64_t st[25], size_t idx)
{
    return (uint8_t)((st[idx >> 3] >> ((idx & 7u) * 8u)) & 0xffu);
}

void xksm__sha3_init(xksm_sha3_ctx *c, size_t rate, uint8_t ds)
{
    memset(c->st, 0, sizeof c->st);
    c->rate = rate;
    c->pos = 0;
    c->ds = ds;
}

void xksm__sha3_update(xksm_sha3_ctx *c, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        if (c->pos == 0 && len >= c->rate) {
            size_t words = c->rate >> 3;
            for (size_t i = 0; i < words; ++i) {
                uint64_t w = (uint64_t)load32_le(p + i * 8) |
                             ((uint64_t)load32_le(p + i * 8 + 4) << 32);
                c->st[i] ^= w;
            }
            keccak_f1600(c->st);
            p += c->rate;
            len -= c->rate;
        } else {
            size_t take = c->rate - c->pos;
            if (take > len)
                take = len;
            for (size_t i = 0; i < take; ++i)
                xor_byte(c->st, c->pos + i, p[i]);
            c->pos += take;
            p += take;
            len -= take;
            if (c->pos == c->rate) {
                keccak_f1600(c->st);
                c->pos = 0;
            }
        }
    }
}

void xksm__shake_absorb_final(xksm_sha3_ctx *c)
{
    xor_byte(c->st, c->pos, c->ds);
    xor_byte(c->st, c->rate - 1, 0x80u);
    keccak_f1600(c->st);
    c->pos = 0;
}

void xksm__shake_squeeze(xksm_sha3_ctx *c, uint8_t *out, size_t out_len)
{
    while (out_len > 0) {
        if (c->pos == c->rate) {
            keccak_f1600(c->st);
            c->pos = 0;
        }
        size_t take = c->rate - c->pos;
        if (take > out_len)
            take = out_len;
        for (size_t i = 0; i < take; ++i)
            out[i] = get_byte(c->st, c->pos + i);
        c->pos += take;
        out += take;
        out_len -= take;
    }
}

void xksm__sha3_final(xksm_sha3_ctx *c, uint8_t *out, size_t out_len)
{
    xksm__shake_absorb_final(c);
    xksm__shake_squeeze(c, out, out_len);
    xksm__memzero(c, sizeof *c);
}

void xksm__sha3_256(const void *data, size_t len, uint8_t out[32])
{
    xksm_sha3_ctx c;
    xksm__sha3_init(&c, 136, 0x06u);
    if (len)
        xksm__sha3_update(&c, data, len);
    xksm__sha3_final(&c, out, 32);
}

void xksm__sha3_512(const void *data, size_t len, uint8_t out[64])
{
    xksm_sha3_ctx c;
    xksm__sha3_init(&c, 72, 0x06u);
    if (len)
        xksm__sha3_update(&c, data, len);
    xksm__sha3_final(&c, out, 64);
}

void xksm__shake128(const void *data, size_t len, uint8_t *out, size_t out_len)
{
    xksm_sha3_ctx c;
    xksm__sha3_init(&c, 168, 0x1fu);
    if (len)
        xksm__sha3_update(&c, data, len);
    xksm__sha3_final(&c, out, out_len);
}

void xksm__shake256(const void *data, size_t len, uint8_t *out, size_t out_len)
{
    xksm_sha3_ctx c;
    xksm__sha3_init(&c, 136, 0x1fu);
    if (len)
        xksm__sha3_update(&c, data, len);
    xksm__sha3_final(&c, out, out_len);
}

void xksm_sha3_512_digest(const void *data, size_t n, uint8_t out[64])
{
    if (!out)
        return;
    xksm__sha3_512(data ? data : "", data ? n : 0, out);
}

xksm_status xksm_file_sha3_512(const char *path, uint8_t out[64])
{
    if (!path || !*path || !out)
        return XKSM_EINVAL;
    FILE *f = fopen(path, "rb");
    if (!f)
        return XKSM_ENOTFOUND;
    uint8_t stack_buf[4096];
    uint8_t *heap_buf = malloc(1u << 16);
    uint8_t *buf = heap_buf ? heap_buf : stack_buf;
    size_t cap = heap_buf ? (1u << 16) : sizeof stack_buf;
    xksm_sha3_ctx c;
    xksm__sha3_init(&c, 72, 0x06u);
    size_t n;
    while ((n = fread(buf, 1, cap, f)) > 0)
        xksm__sha3_update(&c, buf, n);
    int ok = !ferror(f);
    fclose(f);
    free(heap_buf);
    xksm__sha3_final(&c, out, 64);
    return ok ? XKSM_OK : XKSM_EIO;
}

xksm_status xksm_file_matches_sha3_512(const char *path, const uint8_t sha3[64])
{
    uint8_t h[64];
    if (!path || !sha3)
        return XKSM_EINVAL;
    xksm_status s = xksm_file_sha3_512(path, h);
    if (s != XKSM_OK)
        return s;
    return xksm__ct_eq(h, sha3, 64) ? XKSM_OK : XKSM_ECORRUPT;
}

/* ---- HMAC-SHA3-512 & PBKDF2-HMAC-SHA3-512 (block size = rate = 72 bytes) --------------- */
void xksm__hmac_sha3_512(const uint8_t *key, size_t key_len, const uint8_t *msg, size_t msg_len,
                         uint8_t out[64])
{
    uint8_t kblk[72];
    memset(kblk, 0, sizeof kblk);
    if (key_len > 72)
        xksm__sha3_512(key, key_len, kblk);
    else if (key_len > 0)
        memcpy(kblk, key, key_len);

    uint8_t ipad[72], opad[72];
    for (size_t i = 0; i < 72; ++i) {
        ipad[i] = (uint8_t)(kblk[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblk[i] ^ 0x5cu);
    }

    uint8_t inner[64];
    xksm_sha3_ctx c;
    xksm__sha3_init(&c, 72, 0x06u);
    xksm__sha3_update(&c, ipad, 72);
    if (msg_len > 0)
        xksm__sha3_update(&c, msg, msg_len);
    xksm__sha3_final(&c, inner, 64);

    xksm__sha3_init(&c, 72, 0x06u);
    xksm__sha3_update(&c, opad, 72);
    xksm__sha3_update(&c, inner, 64);
    xksm__sha3_final(&c, out, 64);

    xksm__memzero(kblk, sizeof kblk);
    xksm__memzero(ipad, sizeof ipad);
    xksm__memzero(opad, sizeof opad);
    xksm__memzero(inner, sizeof inner);
}

void xksm__pbkdf2_sha3_512(const uint8_t *pass, size_t pass_len, const uint8_t *salt,
                           size_t salt_len, uint32_t iters, uint8_t *out, size_t out_len)
{
    uint8_t kblk[72];
    memset(kblk, 0, sizeof kblk);
    if (pass_len > 72)
        xksm__sha3_512(pass, pass_len, kblk);
    else if (pass_len > 0)
        memcpy(kblk, pass, pass_len);

    uint8_t ipad[72], opad[72];
    for (size_t i = 0; i < 72; ++i) {
        ipad[i] = (uint8_t)(kblk[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblk[i] ^ 0x5cu);
    }
    xksm_sha3_ctx ip_base, op_base;
    xksm__sha3_init(&ip_base, 72, 0x06u);
    xksm__sha3_update(&ip_base, ipad, 72);
    xksm__sha3_init(&op_base, 72, 0x06u);
    xksm__sha3_update(&op_base, opad, 72);

    size_t produced = 0;
    uint32_t blk = 1;
    while (produced < out_len) {
        uint8_t be[4] = {(uint8_t)(blk >> 24), (uint8_t)(blk >> 16), (uint8_t)(blk >> 8),
                         (uint8_t)blk};
        uint8_t u[64], t[64];
        xksm_sha3_ctx ic = ip_base, oc = op_base;
        if (salt_len > 0)
            xksm__sha3_update(&ic, salt, salt_len);
        xksm__sha3_update(&ic, be, 4);
        xksm__sha3_final(&ic, u, 64);
        xksm__sha3_update(&oc, u, 64);
        xksm__sha3_final(&oc, u, 64);
        memcpy(t, u, 64);

        for (uint32_t it = 1; it < iters; ++it) {
            ic = ip_base;
            xksm__sha3_update(&ic, u, 64);
            xksm__sha3_final(&ic, u, 64);
            oc = op_base;
            xksm__sha3_update(&oc, u, 64);
            xksm__sha3_final(&oc, u, 64);
            for (size_t j = 0; j < 64; ++j)
                t[j] ^= u[j];
        }
        size_t take = out_len - produced;
        if (take > 64)
            take = 64;
        memcpy(out + produced, t, take);
        produced += take;
        ++blk;
        xksm__memzero(u, sizeof u);
        xksm__memzero(t, sizeof t);
    }
    xksm__memzero(kblk, sizeof kblk);
    xksm__memzero(ipad, sizeof ipad);
    xksm__memzero(opad, sizeof opad);
    xksm__memzero(&ip_base, sizeof ip_base);
    xksm__memzero(&op_base, sizeof op_base);
}

/* ==== 2. RFC 8439: ChaCha20-Poly1305 AEAD (AVX2 8-block SIMD + constant-time scalar) == */
static inline uint32_t rotl32(uint32_t x, unsigned n)
{
    return (x << n) | (x >> (32u - n));
}

#define CHACHA_QR(a, b, c, d)            \
    do {                                 \
        (a) += (b); (d) ^= (a); (d) = rotl32((d), 16u); \
        (c) += (d); (b) ^= (c); (b) = rotl32((b), 12u); \
        (a) += (b); (d) ^= (a); (d) = rotl32((d), 8u);  \
        (c) += (d); (b) ^= (c); (b) = rotl32((b), 7u);  \
    } while (0)

static void chacha20_block_scalar(const uint32_t s[16], uint8_t out[64])
{
    uint32_t x[16];
    memcpy(x, s, sizeof x);
    for (int r = 0; r < 10; ++r) {
        CHACHA_QR(x[0], x[4], x[8], x[12]);
        CHACHA_QR(x[1], x[5], x[9], x[13]);
        CHACHA_QR(x[2], x[6], x[10], x[14]);
        CHACHA_QR(x[3], x[7], x[11], x[15]);
        CHACHA_QR(x[0], x[5], x[10], x[15]);
        CHACHA_QR(x[1], x[6], x[11], x[12]);
        CHACHA_QR(x[2], x[7], x[8], x[13]);
        CHACHA_QR(x[3], x[4], x[9], x[14]);
    }
    for (int i = 0; i < 16; ++i)
        store32_le(out + i * 4, x[i] + s[i]);
    xksm__memzero(x, sizeof x);
}

static void chacha20_init_state(uint32_t s[16], const uint8_t key[32], uint32_t ctr,
                                const uint8_t nonce[12])
{
    s[0] = 0x61707865u;
    s[1] = 0x3320646eu;
    s[2] = 0x79622d32u;
    s[3] = 0x6b206574u;
    for (int i = 0; i < 8; ++i)
        s[4 + i] = load32_le(key + i * 4);
    s[12] = ctr;
    s[13] = load32_le(nonce + 0);
    s[14] = load32_le(nonce + 4);
    s[15] = load32_le(nonce + 8);
}

#if XKSM_HAVE_X86_AVX2
static int cpu_has_avx2_chacha(void)
{
    static int cached = -1;
    if (cached < 0)
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    return cached;
}

__attribute__((target("avx2")))
static void chacha20_xor_avx2(const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12],
                              const uint8_t *in, uint8_t *out, size_t len)
{
    uint32_t st[16];
    chacha20_init_state(st, key, ctr, nonce);

    const __m256i rot16 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i rot8 = _mm256_setr_epi8(
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14,
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    const __m256i s0 = _mm256_set1_epi32((int)st[0]);
    const __m256i s1 = _mm256_set1_epi32((int)st[1]);
    const __m256i s2 = _mm256_set1_epi32((int)st[2]);
    const __m256i s3 = _mm256_set1_epi32((int)st[3]);
    const __m256i s4 = _mm256_set1_epi32((int)st[4]);
    const __m256i s5 = _mm256_set1_epi32((int)st[5]);
    const __m256i s6 = _mm256_set1_epi32((int)st[6]);
    const __m256i s7 = _mm256_set1_epi32((int)st[7]);
    const __m256i s8 = _mm256_set1_epi32((int)st[8]);
    const __m256i s9 = _mm256_set1_epi32((int)st[9]);
    const __m256i s10 = _mm256_set1_epi32((int)st[10]);
    const __m256i s11 = _mm256_set1_epi32((int)st[11]);
    const __m256i s13 = _mm256_set1_epi32((int)st[13]);
    const __m256i s14 = _mm256_set1_epi32((int)st[14]);
    const __m256i s15 = _mm256_set1_epi32((int)st[15]);

#define AVX2_QR(a, b, c, d)                                                             \
    do {                                                                                \
        (a) = _mm256_add_epi32((a), (b));                                               \
        (d) = _mm256_shuffle_epi8(_mm256_xor_si256((d), (a)), rot16);                   \
        (c) = _mm256_add_epi32((c), (d));                                               \
        (b) = _mm256_xor_si256((b), (c));                                               \
        (b) = _mm256_or_si256(_mm256_slli_epi32((b), 12), _mm256_srli_epi32((b), 20));  \
        (a) = _mm256_add_epi32((a), (b));                                               \
        (d) = _mm256_shuffle_epi8(_mm256_xor_si256((d), (a)), rot8);                    \
        (c) = _mm256_add_epi32((c), (d));                                               \
        (b) = _mm256_xor_si256((b), (c));                                               \
        (b) = _mm256_or_si256(_mm256_slli_epi32((b), 7), _mm256_srli_epi32((b), 25));   \
    } while (0)

#define AVX2_XOR_ROW(a, b, c, d, g_off)                                                 \
    do {                                                                                \
        __m256i t0 = _mm256_unpacklo_epi32((a), (b));                                   \
        __m256i t1 = _mm256_unpackhi_epi32((a), (b));                                   \
        __m256i t2 = _mm256_unpacklo_epi32((c), (d));                                   \
        __m256i t3 = _mm256_unpackhi_epi32((c), (d));                                   \
        __m256i r0 = _mm256_unpacklo_epi64(t0, t2);                                     \
        __m256i r1 = _mm256_unpackhi_epi64(t0, t2);                                     \
        __m256i r2 = _mm256_unpacklo_epi64(t1, t3);                                     \
        __m256i r3 = _mm256_unpackhi_epi64(t1, t3);                                     \
        _mm_storeu_si128((__m128i *)(out + off + 0 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 0 * 64 + (g_off))), _mm256_castsi256_si128(r0))); \
        _mm_storeu_si128((__m128i *)(out + off + 1 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 1 * 64 + (g_off))), _mm256_castsi256_si128(r1))); \
        _mm_storeu_si128((__m128i *)(out + off + 2 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 2 * 64 + (g_off))), _mm256_castsi256_si128(r2))); \
        _mm_storeu_si128((__m128i *)(out + off + 3 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 3 * 64 + (g_off))), _mm256_castsi256_si128(r3))); \
        _mm_storeu_si128((__m128i *)(out + off + 4 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 4 * 64 + (g_off))), _mm256_extracti128_si256(r0, 1))); \
        _mm_storeu_si128((__m128i *)(out + off + 5 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 5 * 64 + (g_off))), _mm256_extracti128_si256(r1, 1))); \
        _mm_storeu_si128((__m128i *)(out + off + 6 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 6 * 64 + (g_off))), _mm256_extracti128_si256(r2, 1))); \
        _mm_storeu_si128((__m128i *)(out + off + 7 * 64 + (g_off)),                     \
                         _mm_xor_si128(_mm_loadu_si128((const __m128i *)(in + off + 7 * 64 + (g_off))), _mm256_extracti128_si256(r3, 1))); \
    } while (0)

    size_t off = 0;
    while (len - off >= 512u) {
        __m256i s12 = _mm256_add_epi32(_mm256_set1_epi32((int)st[12]), lanes);
        __m256i x0 = s0, x1 = s1, x2 = s2, x3 = s3;
        __m256i x4 = s4, x5 = s5, x6 = s6, x7 = s7;
        __m256i x8 = s8, x9 = s9, x10 = s10, x11 = s11;
        __m256i x12 = s12, x13 = s13, x14 = s14, x15 = s15;
        for (int r = 0; r < 10; ++r) {
            AVX2_QR(x0, x4, x8, x12);
            AVX2_QR(x1, x5, x9, x13);
            AVX2_QR(x2, x6, x10, x14);
            AVX2_QR(x3, x7, x11, x15);
            AVX2_QR(x0, x5, x10, x15);
            AVX2_QR(x1, x6, x11, x12);
            AVX2_QR(x2, x7, x8, x13);
            AVX2_QR(x3, x4, x9, x14);
        }
        x0 = _mm256_add_epi32(x0, s0);   x1 = _mm256_add_epi32(x1, s1);
        x2 = _mm256_add_epi32(x2, s2);   x3 = _mm256_add_epi32(x3, s3);
        x4 = _mm256_add_epi32(x4, s4);   x5 = _mm256_add_epi32(x5, s5);
        x6 = _mm256_add_epi32(x6, s6);   x7 = _mm256_add_epi32(x7, s7);
        x8 = _mm256_add_epi32(x8, s8);   x9 = _mm256_add_epi32(x9, s9);
        x10 = _mm256_add_epi32(x10, s10); x11 = _mm256_add_epi32(x11, s11);
        x12 = _mm256_add_epi32(x12, s12); x13 = _mm256_add_epi32(x13, s13);
        x14 = _mm256_add_epi32(x14, s14); x15 = _mm256_add_epi32(x15, s15);

        AVX2_XOR_ROW(x0, x1, x2, x3, 0);
        AVX2_XOR_ROW(x4, x5, x6, x7, 16);
        AVX2_XOR_ROW(x8, x9, x10, x11, 32);
        AVX2_XOR_ROW(x12, x13, x14, x15, 48);

        st[12] += 8u;
        off += 512u;
    }
#undef AVX2_XOR_ROW
#undef AVX2_QR

    uint8_t ks[64];
    while (off < len) {
        chacha20_block_scalar(st, ks);
        st[12] += 1u;
        size_t take = len - off;
        if (take > 64u)
            take = 64u;
        for (size_t i = 0; i < take; ++i)
            out[off + i] = (uint8_t)(in[off + i] ^ ks[i]);
        off += take;
    }
    xksm__memzero(ks, sizeof ks);
    xksm__memzero(st, sizeof st);
}
#endif

static void chacha20_xor_scalar(const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12],
                                const uint8_t *in, uint8_t *out, size_t len)
{
    uint32_t st[16];
    chacha20_init_state(st, key, ctr, nonce);
    uint8_t ks[64];
    size_t off = 0;
    while (off < len) {
        chacha20_block_scalar(st, ks);
        st[12] += 1u;
        size_t take = len - off;
        if (take > 64u)
            take = 64u;
        for (size_t i = 0; i < take; ++i)
            out[off + i] = (uint8_t)(in[off + i] ^ ks[i]);
        off += take;
    }
    xksm__memzero(ks, sizeof ks);
    xksm__memzero(st, sizeof st);
}

static void chacha20_xor(const uint8_t key[32], uint32_t ctr, const uint8_t nonce[12],
                         const uint8_t *in, uint8_t *out, size_t len)
{
    if (!len)
        return;
#if XKSM_HAVE_X86_AVX2
    if (len >= 512u && cpu_has_avx2_chacha()) {
        chacha20_xor_avx2(key, ctr, nonce, in, out, len);
        return;
    }
#endif
    chacha20_xor_scalar(key, ctr, nonce, in, out, len);
}

/* Constant-time Poly1305 (radix-2^26, zero lookup tables, RFC 8439) */
typedef struct poly1305_ctx {
    uint32_t r[5];
    uint32_t h[5];
    uint32_t pad[4];
    uint8_t buf[16];
    size_t leftover;
} poly1305_ctx;

static void poly1305_init(poly1305_ctx *st, const uint8_t key[32])
{
    st->r[0] = load32_le(key + 0) & 0x3ffffffu;
    st->r[1] = (load32_le(key + 3) >> 2) & 0x3ffff03u;
    st->r[2] = (load32_le(key + 6) >> 4) & 0x3ffc0ffu;
    st->r[3] = (load32_le(key + 9) >> 6) & 0x3f03fffu;
    st->r[4] = (load32_le(key + 12) >> 8) & 0x00fffffu;
    st->h[0] = st->h[1] = st->h[2] = st->h[3] = st->h[4] = 0u;
    st->pad[0] = load32_le(key + 16);
    st->pad[1] = load32_le(key + 20);
    st->pad[2] = load32_le(key + 24);
    st->pad[3] = load32_le(key + 28);
    st->leftover = 0;
}

static void poly1305_blocks(poly1305_ctx *st, const uint8_t *m, size_t bytes, uint32_t hibit)
{
    const uint32_t r0 = st->r[0], r1 = st->r[1], r2 = st->r[2], r3 = st->r[3], r4 = st->r[4];
    const uint32_t s1 = r1 * 5u, s2 = r2 * 5u, s3 = r3 * 5u, s4 = r4 * 5u;
    uint32_t h0 = st->h[0], h1 = st->h[1], h2 = st->h[2], h3 = st->h[3], h4 = st->h[4];

    while (bytes >= 16u) {
        h0 += load32_le(m + 0) & 0x3ffffffu;
        h1 += (load32_le(m + 3) >> 2) & 0x3ffffffu;
        h2 += (load32_le(m + 6) >> 4) & 0x3ffffffu;
        h3 += (load32_le(m + 9) >> 6) & 0x3ffffffu;
        h4 += (load32_le(m + 12) >> 8) | hibit;

        uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 +
                      (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
        uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 +
                      (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
        uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 +
                      (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
        uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 +
                      (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
        uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 +
                      (uint64_t)h3 * r1 + (uint64_t)h4 * r0;

        uint32_t c;
        c = (uint32_t)(d0 >> 26); h0 = (uint32_t)d0 & 0x3ffffffu;
        d1 += c; c = (uint32_t)(d1 >> 26); h1 = (uint32_t)d1 & 0x3ffffffu;
        d2 += c; c = (uint32_t)(d2 >> 26); h2 = (uint32_t)d2 & 0x3ffffffu;
        d3 += c; c = (uint32_t)(d3 >> 26); h3 = (uint32_t)d3 & 0x3ffffffu;
        d4 += c; c = (uint32_t)(d4 >> 26); h4 = (uint32_t)d4 & 0x3ffffffu;
        h0 += c * 5u; c = h0 >> 26; h0 &= 0x3ffffffu;
        h1 += c;

        m += 16;
        bytes -= 16u;
    }
    st->h[0] = h0; st->h[1] = h1; st->h[2] = h2; st->h[3] = h3; st->h[4] = h4;
}

static void poly1305_update(poly1305_ctx *st, const uint8_t *m, size_t bytes)
{
    if (st->leftover) {
        size_t want = 16u - st->leftover;
        if (want > bytes)
            want = bytes;
        memcpy(st->buf + st->leftover, m, want);
        bytes -= want;
        m += want;
        st->leftover += want;
        if (st->leftover < 16u)
            return;
        poly1305_blocks(st, st->buf, 16u, 1u << 24);
        st->leftover = 0;
    }
    if (bytes >= 16u) {
        size_t full = bytes & ~(size_t)15u;
        poly1305_blocks(st, m, full, 1u << 24);
        m += full;
        bytes -= full;
    }
    if (bytes) {
        memcpy(st->buf, m, bytes);
        st->leftover = bytes;
    }
}

static void poly1305_pad16(poly1305_ctx *st)
{
    if (st->leftover) {
        static const uint8_t zeros[16] = {0};
        poly1305_update(st, zeros, 16u - st->leftover);
    }
}

static void poly1305_finish(poly1305_ctx *st, uint8_t mac[16])
{
    if (st->leftover) {
        st->buf[st->leftover++] = 1u;
        while (st->leftover < 16u)
            st->buf[st->leftover++] = 0u;
        poly1305_blocks(st, st->buf, 16u, 0u);
    }
    uint32_t h0 = st->h[0], h1 = st->h[1], h2 = st->h[2], h3 = st->h[3], h4 = st->h[4];
    uint32_t c;
    c = h1 >> 26; h1 &= 0x3ffffffu;
    h2 += c; c = h2 >> 26; h2 &= 0x3ffffffu;
    h3 += c; c = h3 >> 26; h3 &= 0x3ffffffu;
    h4 += c; c = h4 >> 26; h4 &= 0x3ffffffu;
    h0 += c * 5u; c = h0 >> 26; h0 &= 0x3ffffffu;
    h1 += c;

    /* Constant-time conditional subtraction of p = 2^130 - 5 */
    uint32_t g0 = h0 + 5u; c = g0 >> 26; g0 &= 0x3ffffffu;
    uint32_t g1 = h1 + c;  c = g1 >> 26; g1 &= 0x3ffffffu;
    uint32_t g2 = h2 + c;  c = g2 >> 26; g2 &= 0x3ffffffu;
    uint32_t g3 = h3 + c;  c = g3 >> 26; g3 &= 0x3ffffffu;
    uint32_t g4 = h4 + c - (1u << 26);
    uint32_t mask = (g4 >> 31) - 1u;
    g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0;
    h1 = (h1 & mask) | g1;
    h2 = (h2 & mask) | g2;
    h3 = (h3 & mask) | g3;
    h4 = (h4 & mask) | g4;

    h0 = (h0 | (h1 << 26)) & 0xffffffffu;
    h1 = ((h1 >> 6) | (h2 << 20)) & 0xffffffffu;
    h2 = ((h2 >> 12) | (h3 << 14)) & 0xffffffffu;
    h3 = ((h3 >> 18) | (h4 << 8)) & 0xffffffffu;

    uint64_t f;
    f = (uint64_t)h0 + st->pad[0];                h0 = (uint32_t)f;
    f = (uint64_t)h1 + st->pad[1] + (f >> 32);    h1 = (uint32_t)f;
    f = (uint64_t)h2 + st->pad[2] + (f >> 32);    h2 = (uint32_t)f;
    f = (uint64_t)h3 + st->pad[3] + (f >> 32);    h3 = (uint32_t)f;

    store32_le(mac + 0, h0);
    store32_le(mac + 4, h1);
    store32_le(mac + 8, h2);
    store32_le(mac + 12, h3);
    xksm__memzero(st, sizeof *st);
}

static void poly1305_aead_tag(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *aad,
                              size_t aad_len, const uint8_t *ct, size_t ct_len, uint8_t tag[16])
{
    uint32_t s0[16];
    uint8_t otk[64];
    chacha20_init_state(s0, key, 0u, nonce);
    chacha20_block_scalar(s0, otk);

    poly1305_ctx p;
    poly1305_init(&p, otk);
    if (aad && aad_len) {
        poly1305_update(&p, aad, aad_len);
        poly1305_pad16(&p);
    }
    if (ct && ct_len) {
        poly1305_update(&p, ct, ct_len);
        poly1305_pad16(&p);
    }
    uint8_t lens[16];
    store64_le(lens, (uint64_t)aad_len);
    store64_le(lens + 8, (uint64_t)ct_len);
    poly1305_update(&p, lens, 16u);
    poly1305_finish(&p, tag);
    xksm__memzero(otk, sizeof otk);
    xksm__memzero(s0, sizeof s0);
}

const char *xksm__aead_kernel(void)
{
#if XKSM_HAVE_X86_AVX2
    return cpu_has_avx2_chacha() ? "chacha20-poly1305-avx2" : "chacha20-poly1305-scalar";
#else
    return "chacha20-poly1305-scalar";
#endif
}

void xksm__chacha20_poly1305_seal(const uint8_t key[32], const uint8_t nonce[12],
                                  const uint8_t *aad, size_t aad_len, const uint8_t *pt,
                                  size_t pt_len, uint8_t *ct, uint8_t tag[16])
{
    if (pt && ct && pt_len)
        chacha20_xor(key, 1u, nonce, pt, ct, pt_len);
    poly1305_aead_tag(key, nonce, aad, aad_len, ct, pt_len, tag);
}

int xksm__chacha20_poly1305_open(const uint8_t key[32], const uint8_t nonce[12],
                                 const uint8_t *aad, size_t aad_len, const uint8_t *ct,
                                 size_t ct_len, const uint8_t tag[16], uint8_t *pt)
{
    uint8_t expected[16];
    poly1305_aead_tag(key, nonce, aad, aad_len, ct, ct_len, expected);
    int ok = xksm__ct_eq(expected, tag, 16u);
    xksm__memzero(expected, sizeof expected);
    if (!ok) {
        if (pt && ct_len)
            xksm__memzero(pt, ct_len);
        return 0;
    }
    if (ct && pt && ct_len)
        chacha20_xor(key, 1u, nonce, ct, pt, ct_len);
    return 1;
}

/* ==== 3. NIST FIPS 203: ML-KEM-1024 (Category 5, k=4, q=3329, eta1=eta2=2, du=11, dv=5) = */
#define MLK_K 4
#define MLK_N 256
#define MLK_Q 3329

/* Exact FIPS 203 bit-reversed powers of zeta = 17 mod 3329 */
static const int16_t k_mlk_zetas[128] = {
    1,    1729, 2580, 3289, 2642, 630,  1897, 848,  1062, 1919, 193,  797,  2786, 3260, 569,  1746,
    296,  2447, 1339, 1476, 3046, 56,   2240, 1333, 1426, 2094, 535,  2882, 2393, 2879, 1974, 821,
    289,  331,  3253, 1756, 1197, 2304, 2277, 2055, 650,  1977, 2513, 632,  2865, 33,   1320, 1915,
    2319, 1435, 807,  452,  1438, 2868, 1534, 2402, 2647, 2617, 1481, 648,  2474, 3110, 1227, 910,
    17,   2761, 583,  2649, 1637, 723,  2288, 1100, 1409, 2662, 3281, 233,  756,  2156, 3015, 3050,
    1703, 1651, 2789, 1789, 1847, 952,  1461, 2687, 939,  2308, 2437, 2388, 733,  2337, 268,  641,
    1584, 2298, 2037, 3220, 375,  2549, 2090, 1645, 1063, 319,  2773, 757,  2099, 561,  2466, 2594,
    2804, 1092, 403,  1026, 1143, 2150, 2775, 886,  1722, 1212, 1874, 1029, 2110, 2935, 885,  2154};

static inline int16_t mod_q(int32_t a)
{
    int32_t r = a % MLK_Q;
    if (r < 0)
        r += MLK_Q;
    return (int16_t)r;
}

/* FIPS 203 Algorithm 9: NTT (in-place, standard representation [0..q-1]) */
static void mlk_ntt(int16_t f[MLK_N])
{
    size_t i = 1;
    for (size_t len = 128; len >= 2; len >>= 1) {
        for (size_t start = 0; start < MLK_N; start += 2 * len) {
            int32_t zeta = k_mlk_zetas[i++];
            for (size_t j = start; j < start + len; ++j) {
                int32_t t = (zeta * (int32_t)f[j + len]) % MLK_Q;
                int32_t a = (int32_t)f[j];
                f[j + len] = mod_q(a - t);
                f[j] = mod_q(a + t);
            }
        }
    }
}

/* FIPS 203 Algorithm 10: NTT^-1 (in-place, standard representation [0..q-1]) */
static void mlk_inv_ntt(int16_t f[MLK_N])
{
    size_t i = 127;
    for (size_t len = 2; len <= 128; len <<= 1) {
        for (size_t start = 0; start < MLK_N; start += 2 * len) {
            int32_t zeta = k_mlk_zetas[i--];
            for (size_t j = start; j < start + len; ++j) {
                int32_t t = (int32_t)f[j];
                int32_t b = (int32_t)f[j + len];
                f[j] = mod_q(t + b);
                f[j + len] = mod_q((b - t) * zeta);
            }
        }
    }
    /* Multiply by 128^-1 mod 3329 = 3303 */
    for (size_t j = 0; j < MLK_N; ++j)
        f[j] = mod_q((int32_t)f[j] * 3303);
}

/* FIPS 203 Algorithms 11 & 12: MultiplyNTTs(f, g) added into acc */
static void mlk_mul_ntt_acc(const int16_t f[MLK_N], const int16_t g[MLK_N], int16_t acc[MLK_N])
{
    for (size_t i = 0; i < 128; ++i) {
        int32_t gamma = k_mlk_zetas[64 + (i >> 1)];
        if (i & 1u)
            gamma = MLK_Q - gamma;
        int32_t a0 = f[2 * i], a1 = f[2 * i + 1];
        int32_t b0 = g[2 * i], b1 = g[2 * i + 1];
        int32_t c0 = (a0 * b0 + ((a1 * b1) % MLK_Q) * gamma) % MLK_Q;
        int32_t c1 = (a0 * b1 + a1 * b0) % MLK_Q;
        acc[2 * i] = mod_q((int32_t)acc[2 * i] + c0);
        acc[2 * i + 1] = mod_q((int32_t)acc[2 * i + 1] + c1);
    }
}

/* FIPS 203 Algorithm 7: SampleNTT(rho || j || i) */
static void mlk_sample_ntt(const uint8_t rho[32], uint8_t j_idx, uint8_t i_idx, int16_t a[MLK_N])
{
    uint8_t seed[34];
    memcpy(seed, rho, 32);
    seed[32] = j_idx;
    seed[33] = i_idx;
    xksm_sha3_ctx ctx;
    xksm__sha3_init(&ctx, 168, 0x1fu);
    xksm__sha3_update(&ctx, seed, 34);
    xksm__shake_absorb_final(&ctx);
    size_t pos = 0;
    uint8_t buf[3];
    while (pos < MLK_N) {
        xksm__shake_squeeze(&ctx, buf, 3);
        uint16_t d1 = (uint16_t)(buf[0] | ((uint16_t)(buf[1] & 0x0fu) << 8));
        uint16_t d2 = (uint16_t)((buf[1] >> 4) | ((uint16_t)buf[2] << 4));
        if (d1 < MLK_Q)
            a[pos++] = (int16_t)d1;
        if (d2 < MLK_Q && pos < MLK_N)
            a[pos++] = (int16_t)d2;
    }
    xksm__memzero(&ctx, sizeof ctx);
}

/* FIPS 203 Algorithm 8: SamplePolyCBD_2(PRF_2(sigma, N)) */
static void mlk_sample_cbd2(const uint8_t sigma[32], uint8_t nonce, int16_t f[MLK_N])
{
    uint8_t in[33], b[128];
    memcpy(in, sigma, 32);
    in[32] = nonce;
    xksm__shake256(in, 33, b, 128);
    for (size_t i = 0; i < 32; ++i) {
        uint32_t t = load32_le(b + 4 * i);
        uint32_t d = (t & 0x55555555u) + ((t >> 1) & 0x55555555u);
        for (size_t j = 0; j < 8; ++j) {
            int32_t a = (int32_t)((d >> (4 * j)) & 0x3u);
            int32_t c = (int32_t)((d >> (4 * j + 2)) & 0x3u);
            f[8 * i + j] = mod_q(a - c);
        }
    }
    xksm__memzero(in, sizeof in);
    xksm__memzero(b, sizeof b);
}

/* Compress_d(x) = round((2^d / q) * x) mod 2^d; Decompress_d(y) = round((q / 2^d) * y) */
static inline uint16_t mlk_compress(int16_t x, unsigned d)
{
    uint32_t mask = (1u << d) - 1u;
    return (uint16_t)(((((uint32_t)x << d) + 1664u) / 3329u) & mask);
}

static inline int16_t mlk_decompress(uint16_t y, unsigned d)
{
    return (int16_t)((((uint32_t)y * 3329u) + (1u << (d - 1u))) >> d);
}

/* FIPS 203 Algorithms 5 & 6: ByteEncode_d / ByteDecode_d for d in {1, 5, 11, 12} */
static void mlk_byte_encode(const uint16_t f[MLK_N], unsigned d, uint8_t *out)
{
    size_t out_bytes = 32u * d;
    memset(out, 0, out_bytes);
    size_t bitpos = 0;
    for (size_t i = 0; i < MLK_N; ++i) {
        uint32_t v = f[i];
        for (unsigned j = 0; j < d; ++j) {
            out[bitpos >> 3] |= (uint8_t)(((v >> j) & 1u) << (bitpos & 7u));
            ++bitpos;
        }
    }
}

static void mlk_byte_decode(const uint8_t *in, unsigned d, uint16_t f[MLK_N])
{
    size_t bitpos = 0;
    for (size_t i = 0; i < MLK_N; ++i) {
        uint16_t v = 0;
        for (unsigned j = 0; j < d; ++j) {
            v |= (uint16_t)(((((unsigned)in[bitpos >> 3]) >> (bitpos & 7u)) & 1u) << j);
            ++bitpos;
        }
        f[i] = d == 12 ? (uint16_t)(v % MLK_Q) : v;
    }
}

static int mlk_ek_modulus_check(const uint8_t ek[1568])
{
    for (size_t k = 0; k < MLK_K; ++k) {
        const uint8_t *p = ek + k * 384;
        for (size_t i = 0; i < 128; ++i) {
            uint16_t c0 = (uint16_t)(p[3 * i] | ((uint16_t)(p[3 * i + 1] & 0x0fu) << 8));
            uint16_t c1 = (uint16_t)((p[3 * i + 1] >> 4) | ((uint16_t)p[3 * i + 2] << 4));
            if (c0 >= MLK_Q || c1 >= MLK_Q)
                return 0;
        }
    }
    return 1;
}

static void mlk_pke_encrypt(const uint8_t ek[1568], const uint8_t m[32], const uint8_t r[32],
                            uint8_t c[1568])
{
    int16_t t_hat[MLK_K][MLK_N], y[MLK_K][MLK_N], e1[MLK_K][MLK_N], e2[MLK_N];
    const uint8_t *rho = ek + 384 * MLK_K;
    for (size_t i = 0; i < MLK_K; ++i) {
        uint16_t u[MLK_N];
        mlk_byte_decode(ek + i * 384, 12, u);
        for (size_t j = 0; j < MLK_N; ++j)
            t_hat[i][j] = (int16_t)u[j];
    }
    uint8_t nonce = 0;
    for (size_t i = 0; i < MLK_K; ++i) {
        mlk_sample_cbd2(r, nonce++, y[i]);
        mlk_ntt(y[i]);
    }
    for (size_t i = 0; i < MLK_K; ++i)
        mlk_sample_cbd2(r, nonce++, e1[i]);
    mlk_sample_cbd2(r, nonce++, e2);

    /* u = NTT^-1(A^T * y) + e1  (Note: A^T[i][j] = A[j][i] = SampleNTT(rho || i || j)) */
    int16_t a_ji[MLK_N], u_poly[MLK_K][MLK_N];
    for (size_t i = 0; i < MLK_K; ++i) {
        memset(u_poly[i], 0, sizeof u_poly[i]);
        for (size_t j = 0; j < MLK_K; ++j) {
            mlk_sample_ntt(rho, (uint8_t)i, (uint8_t)j, a_ji);
            mlk_mul_ntt_acc(a_ji, y[j], u_poly[i]);
        }
        mlk_inv_ntt(u_poly[i]);
        for (size_t l = 0; l < MLK_N; ++l)
            u_poly[i][l] = mod_q((int32_t)u_poly[i][l] + (int32_t)e1[i][l]);
    }

    /* v = NTT^-1(t_hat^T * y) + e2 + Decompress_1(ByteDecode_1(m)) */
    int16_t v_poly[MLK_N];
    memset(v_poly, 0, sizeof v_poly);
    for (size_t i = 0; i < MLK_K; ++i)
        mlk_mul_ntt_acc(t_hat[i], y[i], v_poly);
    mlk_inv_ntt(v_poly);
    uint16_t mbits[MLK_N];
    mlk_byte_decode(m, 1, mbits);
    for (size_t l = 0; l < MLK_N; ++l)
        v_poly[l] = mod_q((int32_t)v_poly[l] + (int32_t)e2[l] + (int32_t)mlk_decompress(mbits[l], 1));

    /* Encode c = c1 (du=11 per poly: 352 B * 4 = 1408 B) || c2 (dv=5: 160 B) = 1568 B */
    for (size_t i = 0; i < MLK_K; ++i) {
        uint16_t cu[MLK_N];
        for (size_t l = 0; l < MLK_N; ++l)
            cu[l] = mlk_compress(u_poly[i][l], 11);
        mlk_byte_encode(cu, 11, c + i * 352);
    }
    uint16_t cv[MLK_N];
    for (size_t l = 0; l < MLK_N; ++l)
        cv[l] = mlk_compress(v_poly[l], 5);
    mlk_byte_encode(cv, 5, c + 352 * MLK_K);

    xksm__memzero(y, sizeof y);
    xksm__memzero(e1, sizeof e1);
    xksm__memzero(e2, sizeof e2);
    xksm__memzero(mbits, sizeof mbits);
}

static void mlk_pke_decrypt(const uint8_t dk_pke[1536], const uint8_t c[1568], uint8_t m[32])
{
    int16_t s_hat[MLK_K][MLK_N], u_hat[MLK_K][MLK_N], v_poly[MLK_N];
    for (size_t i = 0; i < MLK_K; ++i) {
        uint16_t tmp[MLK_N];
        mlk_byte_decode(dk_pke + i * 384, 12, tmp);
        for (size_t l = 0; l < MLK_N; ++l)
            s_hat[i][l] = (int16_t)tmp[l];
        mlk_byte_decode(c + i * 352, 11, tmp);
        for (size_t l = 0; l < MLK_N; ++l)
            u_hat[i][l] = mlk_decompress(tmp[l], 11);
        mlk_ntt(u_hat[i]);
    }
    uint16_t cv[MLK_N];
    mlk_byte_decode(c + 352 * MLK_K, 5, cv);
    for (size_t l = 0; l < MLK_N; ++l)
        v_poly[l] = mlk_decompress(cv[l], 5);

    int16_t su[MLK_N];
    memset(su, 0, sizeof su);
    for (size_t i = 0; i < MLK_K; ++i)
        mlk_mul_ntt_acc(s_hat[i], u_hat[i], su);
    mlk_inv_ntt(su);

    uint16_t wbits[MLK_N];
    for (size_t l = 0; l < MLK_N; ++l)
        wbits[l] = mlk_compress(mod_q((int32_t)v_poly[l] - (int32_t)su[l]), 1);
    mlk_byte_encode(wbits, 1, m);

    xksm__memzero(s_hat, sizeof s_hat);
    xksm__memzero(su, sizeof su);
    xksm__memzero(wbits, sizeof wbits);
}

/* FIPS 203 Algorithm 16: ML-KEM.KeyGen_internal(d, z) */
void xksm__mlkem1024_keygen_derand(const uint8_t d[32], const uint8_t z[32], uint8_t ek[1568],
                                   uint8_t dk[3168])
{
    uint8_t dk_in[33], g_out[64];
    memcpy(dk_in, d, 32);
    dk_in[32] = MLK_K; /* FIPS 203 domain separation byte k=4 */
    xksm__sha3_512(dk_in, 33, g_out);
    const uint8_t *rho = g_out;
    const uint8_t *sigma = g_out + 32;

    int16_t s_hat[MLK_K][MLK_N], e_hat[MLK_K][MLK_N];
    uint8_t nonce = 0;
    for (size_t i = 0; i < MLK_K; ++i) {
        mlk_sample_cbd2(sigma, nonce++, s_hat[i]);
        mlk_ntt(s_hat[i]);
    }
    for (size_t i = 0; i < MLK_K; ++i) {
        mlk_sample_cbd2(sigma, nonce++, e_hat[i]);
        mlk_ntt(e_hat[i]);
    }

    int16_t a_ij[MLK_N], t_hat[MLK_K][MLK_N];
    for (size_t i = 0; i < MLK_K; ++i) {
        memset(t_hat[i], 0, sizeof t_hat[i]);
        for (size_t j = 0; j < MLK_K; ++j) {
            mlk_sample_ntt(rho, (uint8_t)j, (uint8_t)i, a_ij);
            mlk_mul_ntt_acc(a_ij, s_hat[j], t_hat[i]);
        }
        for (size_t l = 0; l < MLK_N; ++l)
            t_hat[i][l] = mod_q((int32_t)t_hat[i][l] + (int32_t)e_hat[i][l]);
    }

    for (size_t i = 0; i < MLK_K; ++i) {
        uint16_t tu[MLK_N], su[MLK_N];
        for (size_t l = 0; l < MLK_N; ++l) {
            tu[l] = (uint16_t)t_hat[i][l];
            su[l] = (uint16_t)s_hat[i][l];
        }
        mlk_byte_encode(tu, 12, ek + i * 384);
        mlk_byte_encode(su, 12, dk + i * 384);
    }
    memcpy(ek + 384 * MLK_K, rho, 32);

    /* dk = dk_pke[1536] || ek[1568] || H(ek)[32] || z[32] = 3168 bytes */
    memcpy(dk + 1536, ek, 1568);
    xksm__sha3_256(ek, 1568, dk + 1536 + 1568);
    memcpy(dk + 1536 + 1568 + 32, z, 32);

    xksm__memzero(dk_in, sizeof dk_in);
    xksm__memzero(g_out, sizeof g_out);
    xksm__memzero(s_hat, sizeof s_hat);
    xksm__memzero(e_hat, sizeof e_hat);
}

/* FIPS 203 Algorithm 17: ML-KEM.Encaps_internal(ek, m) */
int xksm__mlkem1024_encaps_derand(const uint8_t ek[1568], const uint8_t m[32], uint8_t ct[1568],
                                  uint8_t ss[32])
{
    if (!mlk_ek_modulus_check(ek))
        return 0;
    uint8_t buf[64], kr[64];
    memcpy(buf, m, 32);
    xksm__sha3_256(ek, 1568, buf + 32);
    xksm__sha3_512(buf, 64, kr);
    mlk_pke_encrypt(ek, m, kr + 32, ct);
    memcpy(ss, kr, 32);
    xksm__memzero(buf, sizeof buf);
    xksm__memzero(kr, sizeof kr);
    return 1;
}

/* FIPS 203 Algorithm 18: ML-KEM.Decaps_internal(dk, c) with constant-time implicit rejection */
int xksm__mlkem1024_decaps_internal(const uint8_t dk[3168], const uint8_t ct[1568],
                                    uint8_t ss[32])
{
    const uint8_t *dk_pke = dk;
    const uint8_t *ek = dk + 1536;
    const uint8_t *h_ek = dk + 1536 + 1568;
    const uint8_t *z = dk + 1536 + 1568 + 32;

    uint8_t h_check[32];
    xksm__sha3_256(ek, 1568, h_check);
    int h_ok = xksm__ct_eq(h_check, h_ek, 32);
    xksm__memzero(h_check, sizeof h_check);
    if (!h_ok)
        return 0;

    uint8_t mp[32], buf[64], kr[64], c_prime[1568], k_bar[32];
    mlk_pke_decrypt(dk_pke, ct, mp);
    memcpy(buf, mp, 32);
    memcpy(buf + 32, h_ek, 32);
    xksm__sha3_512(buf, 64, kr);

    /* Implicit rejection key K_bar = SHAKE256(z || c, 32) */
    {
        xksm_sha3_ctx jc;
        xksm__sha3_init(&jc, 136, 0x1fu);
        xksm__sha3_update(&jc, z, 32);
        xksm__sha3_update(&jc, ct, 1568);
        xksm__sha3_final(&jc, k_bar, 32);
    }

    mlk_pke_encrypt(ek, mp, kr + 32, c_prime);
    uint8_t match = (uint8_t)xksm__ct_eq(ct, c_prime, 1568);
    uint8_t mask = (uint8_t)-(int8_t)match; /* 0xff if match, 0x00 if mismatch */
    for (size_t i = 0; i < 32; ++i)
        ss[i] = (uint8_t)((kr[i] & mask) | (k_bar[i] & (uint8_t)~mask));

    xksm__memzero(mp, sizeof mp);
    xksm__memzero(buf, sizeof buf);
    xksm__memzero(kr, sizeof kr);
    xksm__memzero(c_prime, sizeof c_prime);
    xksm__memzero(k_bar, sizeof k_bar);
    return 1;
}

xksm_status xksm_mlkem1024_keygen(uint8_t ek[1568], uint8_t dk[3168])
{
    if (!ek || !dk)
        return XKSM_EINVAL;
    uint8_t seed[64];
    xksm_status s = xksm_random_bytes(seed, 64);
    if (s != XKSM_OK)
        return s;
    xksm__mlkem1024_keygen_derand(seed, seed + 32, ek, dk);
    xksm__memzero(seed, sizeof seed);
    return XKSM_OK;
}

xksm_status xksm_mlkem1024_encaps(const uint8_t ek[1568], uint8_t ct[1568], uint8_t ss[32])
{
    if (!ek || !ct || !ss)
        return XKSM_EINVAL;
    uint8_t m[32];
    xksm_status s = xksm_random_bytes(m, 32);
    if (s != XKSM_OK)
        return s;
    int ok = xksm__mlkem1024_encaps_derand(ek, m, ct, ss);
    xksm__memzero(m, sizeof m);
    return ok ? XKSM_OK : XKSM_EINVAL;
}

xksm_status xksm_mlkem1024_decaps(const uint8_t dk[3168], const uint8_t ct[1568], uint8_t ss[32])
{
    if (!dk || !ct || !ss)
        return XKSM_EINVAL;
    return xksm__mlkem1024_decaps_internal(dk, ct, ss) ? XKSM_OK : XKSM_EINVAL;
}

/* ==== 4. XKSMENC3 CNSA 2.0 Streaming Authenticated File Encryption ====================== */
static void make_chunk_nonce(const uint8_t base[12], uint64_t idx, uint8_t out[12])
{
    memcpy(out, base, 12);
    uint8_t ib[8];
    store64_le(ib, idx);
    for (size_t i = 0; i < 8; ++i)
        out[4 + i] ^= ib[i];
}

static void make_chunk_aad(const uint8_t hdr_hash[64], uint64_t idx, uint32_t pt_len,
                           uint8_t is_final, uint8_t out[77])
{
    memcpy(out, hdr_hash, 64);
    store64_le(out + 64, idx);
    store32_le(out + 72, pt_len);
    out[76] = is_final;
}

static void derive_pq_aead_key(const uint8_t ss[32], const uint8_t kem_ct[1568],
                              const uint8_t salt[32], uint8_t out_key[32])
{
    static const char k_dom[] = "XKSM-PQC-MLKEM1024-CHACHA20POLY1305";
    uint8_t digest[64];
    xksm_sha3_ctx c;
    xksm__sha3_init(&c, 72, 0x06u);
    xksm__sha3_update(&c, k_dom, sizeof k_dom - 1);
    xksm__sha3_update(&c, ss, 32);
    xksm__sha3_update(&c, kem_ct, 1568);
    xksm__sha3_update(&c, salt, 32);
    xksm__sha3_final(&c, digest, 64);
    memcpy(out_key, digest, 32);
    xksm__memzero(digest, sizeof digest);
}

int xksm_file_enc_mode(const char *path)
{
    if (!path || !*path)
        return -1;
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    uint8_t hdr[12];
    int mode = -1;
    if (fread(hdr, 1, sizeof hdr, f) == sizeof hdr &&
        memcmp(hdr, XKSM_ENC_MAGIC, XKSM_ENC_MAGIC_LEN) == 0) {
        uint32_t m = load32_le(hdr + 8);
        if (m <= XKSM_ENC_MODE_RAWKEY)
            mode = (int)m;
    }
    fclose(f);
    return mode;
}

int xksm_file_is_encrypted(const char *path)
{
    return xksm_file_enc_mode(path) >= 0;
}

static xksm_status encrypt_stream(const char *src_path, const char *dst_path, const uint8_t *hdr,
                                  size_t hdr_len, const uint8_t base_nonce[12],
                                  const uint8_t key[32])
{
    FILE *in = fopen(src_path, "rb");
    if (!in)
        return XKSM_EIO;

    char tmp[4200];
    int fd = xksm__open_temp(dst_path, tmp, sizeof tmp);
    if (fd < 0) {
        fclose(in);
        return XKSM_EIO;
    }
    FILE *out = fdopen(fd, "wb");
    if (!out) {
        close(fd);
        unlink(tmp);
        fclose(in);
        return XKSM_EIO;
    }

    uint8_t hdr_hash[64];
    xksm__sha3_512(hdr, hdr_len, hdr_hash);

    uint8_t *pt = malloc(XKSM_ENC_CHUNK_MAX);
    uint8_t *ct = malloc(XKSM_ENC_CHUNK_MAX);
    xksm_status rc = XKSM_OK;
    if (!pt || !ct) {
        rc = XKSM_ENOMEM;
        goto fail;
    }
    if (fwrite(hdr, 1, hdr_len, out) != hdr_len) {
        rc = XKSM_EIO;
        goto fail;
    }

    uint64_t idx = 0;
    for (;;) {
        size_t n = fread(pt, 1, XKSM_ENC_CHUNK_MAX, in);
        if (ferror(in)) {
            rc = XKSM_EIO;
            goto fail;
        }
        int is_final = 0;
        if (n < XKSM_ENC_CHUNK_MAX) {
            is_final = 1;
        } else {
            int c = fgetc(in);
            if (c == EOF) {
                if (ferror(in)) {
                    rc = XKSM_EIO;
                    goto fail;
                }
                is_final = 1;
            } else {
                ungetc(c, in);
            }
        }
        uint8_t nonce[12], aad[77], tag[16], len_le[4];
        make_chunk_nonce(base_nonce, idx, nonce);
        make_chunk_aad(hdr_hash, idx, (uint32_t)n, (uint8_t)is_final, aad);
        xksm__chacha20_poly1305_seal(key, nonce, aad, sizeof aad, pt, n, ct, tag);
        store32_le(len_le, (uint32_t)n);
        if (fwrite(len_le, 1, 4, out) != 4 || (n && fwrite(ct, 1, n, out) != n) ||
            fwrite(tag, 1, 16, out) != 16) {
            rc = XKSM_EIO;
            goto fail;
        }
        ++idx;
        if (is_final)
            break;
    }

    if (fflush(out) != 0 || ferror(out)) {
        rc = XKSM_EIO;
        goto fail;
    }
    fclose(out);
    out = NULL;
    fclose(in);
    in = NULL;
    (void)chmod(tmp, 0600);
    if (rename(tmp, dst_path) != 0) {
        unlink(tmp);
        rc = XKSM_EIO;
    }

fail:
    if (pt) {
        xksm__memzero(pt, XKSM_ENC_CHUNK_MAX);
        free(pt);
    }
    free(ct);
    if (in)
        fclose(in);
    if (out) {
        fclose(out);
        unlink(tmp);
    }
    return rc;
}

static xksm_status decrypt_stream(FILE *in, const char *dst_path, const uint8_t hdr_hash[64],
                                  const uint8_t base_nonce[12], const uint8_t key[32])
{
    char tmp[4200];
    int fd = xksm__open_temp(dst_path, tmp, sizeof tmp);
    if (fd < 0)
        return XKSM_EIO;
    FILE *out = fdopen(fd, "wb");
    if (!out) {
        close(fd);
        unlink(tmp);
        return XKSM_EIO;
    }

    uint8_t *ct = malloc(XKSM_ENC_CHUNK_MAX);
    uint8_t *pt = malloc(XKSM_ENC_CHUNK_MAX);
    xksm_status rc = XKSM_OK;
    if (!ct || !pt) {
        rc = XKSM_ENOMEM;
        goto fail;
    }

    uint64_t idx = 0;
    int saw_final = 0;
    for (;;) {
        uint8_t len_le[4], tag[16];
        size_t rn = fread(len_le, 1, 4, in);
        if (rn == 0)
            break;
        if (rn != 4) {
            rc = XKSM_ECORRUPT;
            goto fail;
        }
        uint32_t clen = load32_le(len_le);
        if (clen > XKSM_ENC_CHUNK_MAX) {
            rc = XKSM_ECORRUPT;
            goto fail;
        }
        if ((clen && fread(ct, 1, clen, in) != clen) || fread(tag, 1, 16, in) != 16) {
            rc = XKSM_ECORRUPT;
            goto fail;
        }
        int next_c = fgetc(in);
        int is_final = 0;
        if (next_c == EOF) {
            if (ferror(in)) {
                rc = XKSM_EIO;
                goto fail;
            }
            is_final = 1;
        } else {
            ungetc(next_c, in);
        }

        uint8_t nonce[12], aad[77];
        make_chunk_nonce(base_nonce, idx, nonce);
        make_chunk_aad(hdr_hash, idx, clen, (uint8_t)is_final, aad);
        if (!xksm__chacha20_poly1305_open(key, nonce, aad, sizeof aad, ct, clen, tag, pt)) {
            rc = XKSM_ECORRUPT;
            goto fail;
        }
        if (clen && fwrite(pt, 1, clen, out) != clen) {
            rc = XKSM_EIO;
            goto fail;
        }
        ++idx;
        if (is_final) {
            saw_final = 1;
            break;
        }
    }

    if (!saw_final || fflush(out) != 0 || ferror(out)) {
        rc = saw_final ? XKSM_EIO : XKSM_ECORRUPT;
        goto fail;
    }
    fclose(out);
    out = NULL;
    (void)chmod(tmp, 0600);
    if (rename(tmp, dst_path) != 0) {
        unlink(tmp);
        rc = XKSM_EIO;
    }

fail:
    if (pt) {
        xksm__memzero(pt, XKSM_ENC_CHUNK_MAX);
        free(pt);
    }
    free(ct);
    if (out) {
        fclose(out);
        unlink(tmp);
    }
    return rc;
}

xksm_status xksm_encrypt_file_pq(const char *src_path, const char *dst_path,
                                 const uint8_t ek[1568])
{
    if (!src_path || !*src_path || !dst_path || !*dst_path || !ek)
        return XKSM_EINVAL;
    uint8_t hdr[XKSM_ENC_BASE_HDR_LEN + 1568];
    memset(hdr, 0, sizeof hdr);
    memcpy(hdr, XKSM_ENC_MAGIC, XKSM_ENC_MAGIC_LEN);
    store32_le(hdr + 8, XKSM_ENC_MODE_MLKEM1024);
    store32_le(hdr + 12, 0u);
    if (xksm_random_bytes(hdr + 16, 44) != XKSM_OK) /* 32B salt + 12B base_nonce */
        return XKSM_EIO;
    uint8_t ss[32], key[32];
    xksm_status s = xksm_mlkem1024_encaps(ek, hdr + XKSM_ENC_BASE_HDR_LEN, ss);
    if (s != XKSM_OK)
        return s;
    derive_pq_aead_key(ss, hdr + XKSM_ENC_BASE_HDR_LEN, hdr + 16, key);
    xksm__memzero(ss, sizeof ss);
    s = encrypt_stream(src_path, dst_path, hdr, sizeof hdr, hdr + 48, key);
    xksm__memzero(key, sizeof key);
    return s;
}

xksm_status xksm_decrypt_file_pq(const char *src_path, const char *dst_path,
                                 const uint8_t dk[3168])
{
    if (!src_path || !*src_path || !dst_path || !*dst_path || !dk)
        return XKSM_EINVAL;
    FILE *in = fopen(src_path, "rb");
    if (!in)
        return XKSM_EIO;
    uint8_t hdr[XKSM_ENC_BASE_HDR_LEN + 1568];
    if (fread(hdr, 1, sizeof hdr, in) != sizeof hdr ||
        memcmp(hdr, XKSM_ENC_MAGIC, XKSM_ENC_MAGIC_LEN) != 0) {
        fclose(in);
        return XKSM_ECORRUPT;
    }
    if (load32_le(hdr + 8) != XKSM_ENC_MODE_MLKEM1024) {
        fclose(in);
        return XKSM_EINVAL;
    }
    uint8_t ss[32], key[32], hdr_hash[64];
    if (xksm_mlkem1024_decaps(dk, hdr + XKSM_ENC_BASE_HDR_LEN, ss) != XKSM_OK) {
        fclose(in);
        return XKSM_EINVAL;
    }
    derive_pq_aead_key(ss, hdr + XKSM_ENC_BASE_HDR_LEN, hdr + 16, key);
    xksm__memzero(ss, sizeof ss);
    xksm__sha3_512(hdr, sizeof hdr, hdr_hash);
    xksm_status s = decrypt_stream(in, dst_path, hdr_hash, hdr + 48, key);
    xksm__memzero(key, sizeof key);
    fclose(in);
    return s;
}

xksm_status xksm_encrypt_file(const char *src_path, const char *dst_path, const uint8_t *secret,
                              size_t secret_len, int is_raw_key)
{
    if (!src_path || !*src_path || !dst_path || !*dst_path || !secret || !secret_len)
        return XKSM_EINVAL;
    if (is_raw_key && secret_len != 32)
        return XKSM_EINVAL;

    uint8_t hdr[XKSM_ENC_BASE_HDR_LEN];
    memset(hdr, 0, sizeof hdr);
    memcpy(hdr, XKSM_ENC_MAGIC, XKSM_ENC_MAGIC_LEN);
    store32_le(hdr + 8, is_raw_key ? XKSM_ENC_MODE_RAWKEY : XKSM_ENC_MODE_PASSPHRASE);
    store32_le(hdr + 12, is_raw_key ? 0u : XKSM_PBKDF2_ITERS);
    if (xksm_random_bytes(hdr + 16, 44) != XKSM_OK)
        return XKSM_EIO;

    uint8_t key[32];
    if (is_raw_key)
        memcpy(key, secret, 32);
    else
        xksm__pbkdf2_sha3_512(secret, secret_len, hdr + 16, 32, XKSM_PBKDF2_ITERS, key, 32);

    xksm_status s = encrypt_stream(src_path, dst_path, hdr, sizeof hdr, hdr + 48, key);
    xksm__memzero(key, sizeof key);
    return s;
}

xksm_status xksm_decrypt_file(const char *src_path, const char *dst_path, const uint8_t *secret,
                              size_t secret_len, int is_raw_key)
{
    if (!src_path || !*src_path || !dst_path || !*dst_path || !secret || !secret_len)
        return XKSM_EINVAL;
    if (is_raw_key && secret_len != 32)
        return XKSM_EINVAL;

    FILE *in = fopen(src_path, "rb");
    if (!in)
        return XKSM_EIO;
    uint8_t hdr[XKSM_ENC_BASE_HDR_LEN];
    if (fread(hdr, 1, sizeof hdr, in) != sizeof hdr ||
        memcmp(hdr, XKSM_ENC_MAGIC, XKSM_ENC_MAGIC_LEN) != 0) {
        fclose(in);
        return XKSM_ECORRUPT;
    }
    uint32_t mode = load32_le(hdr + 8);
    uint32_t iters = load32_le(hdr + 12);
    if (mode == XKSM_ENC_MODE_PASSPHRASE) {
        if (is_raw_key) {
            fclose(in);
            return XKSM_EINVAL;
        }
        if (iters < 1000u || iters > 10000000u) {
            fclose(in);
            return XKSM_ECORRUPT;
        }
    } else if (mode == XKSM_ENC_MODE_RAWKEY) {
        if (!is_raw_key) {
            fclose(in);
            return XKSM_EINVAL;
        }
    } else {
        fclose(in);
        return XKSM_EINVAL;
    }

    uint8_t key[32], hdr_hash[64];
    if (is_raw_key)
        memcpy(key, secret, 32);
    else
        xksm__pbkdf2_sha3_512(secret, secret_len, hdr + 16, 32, iters, key, 32);

    xksm__sha3_512(hdr, sizeof hdr, hdr_hash);
    xksm_status s = decrypt_stream(in, dst_path, hdr_hash, hdr + 48, key);
    xksm__memzero(key, sizeof key);
    fclose(in);
    return s;
}
