/* crypto.c: NSA CNSA 2.0 post-quantum cryptography in zero-dependency C17:
 *   - NIST FIPS 202: Keccak-f[1600] (SHA3-256, SHA3-512, SHAKE128, SHAKE256,
 *     HMAC-SHA3-512, PBKDF2-HMAC-SHA3-512)
 *   - NIST SP 800-38D: AES-256-GCM (runtime AES-NI + PCLMULQDQ fast path + scalar fallback)
 *   - NIST FIPS 203: ML-KEM-1024 (Category 5) KeyGen, Encaps, Decaps (implicit rejection)
 *   - XKSMENC2 authenticated streaming file encryption container */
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
#include <wmmintrin.h>
#include <smmintrin.h>
#define XKSM_HAVE_X86_AESNI 1
#else
#define XKSM_HAVE_X86_AESNI 0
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

/* ==== 2. NIST SP 800-38D: AES-256-GCM (AES-NI + PCLMULQDQ fast path + scalar) =========== */
static const uint8_t k_aes_sbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16};

static inline uint8_t xtime(uint8_t x)
{
    return (uint8_t)((((unsigned)x) << 1) ^ ((((unsigned)x) >> 7) * 0x1bu));
}

static void aes256_expand_scalar(const uint8_t key[32], uint8_t rk[240])
{
    memcpy(rk, key, 32);
    uint8_t rcon = 1;
    for (size_t i = 32; i < 240; i += 4) {
        uint8_t t[4] = {rk[i - 4], rk[i - 3], rk[i - 2], rk[i - 1]};
        if ((i & 31u) == 0) {
            uint8_t tmp = t[0];
            t[0] = (uint8_t)(k_aes_sbox[t[1]] ^ rcon);
            t[1] = k_aes_sbox[t[2]];
            t[2] = k_aes_sbox[t[3]];
            t[3] = k_aes_sbox[tmp];
            rcon = xtime(rcon);
        } else if ((i & 31u) == 16) {
            t[0] = k_aes_sbox[t[0]];
            t[1] = k_aes_sbox[t[1]];
            t[2] = k_aes_sbox[t[2]];
            t[3] = k_aes_sbox[t[3]];
        }
        for (size_t j = 0; j < 4; ++j)
            rk[i + j] = (uint8_t)(rk[i - 32 + j] ^ t[j]);
    }
}

static void aes256_enc_block_scalar(const uint8_t rk[240], const uint8_t in[16], uint8_t out[16])
{
    uint8_t s[16];
    for (int i = 0; i < 16; ++i)
        s[i] = (uint8_t)(in[i] ^ rk[i]);
    for (int r = 1; r <= 14; ++r) {
        uint8_t t[16];
        /* SubBytes + ShiftRows */
        t[0] = k_aes_sbox[s[0]];   t[1] = k_aes_sbox[s[5]];
        t[2] = k_aes_sbox[s[10]];  t[3] = k_aes_sbox[s[15]];
        t[4] = k_aes_sbox[s[4]];   t[5] = k_aes_sbox[s[9]];
        t[6] = k_aes_sbox[s[14]];  t[7] = k_aes_sbox[s[3]];
        t[8] = k_aes_sbox[s[8]];   t[9] = k_aes_sbox[s[13]];
        t[10] = k_aes_sbox[s[2]];  t[11] = k_aes_sbox[s[7]];
        t[12] = k_aes_sbox[s[12]]; t[13] = k_aes_sbox[s[1]];
        t[14] = k_aes_sbox[s[6]];  t[15] = k_aes_sbox[s[11]];
        if (r < 14) {
            for (int c = 0; c < 16; c += 4) {
                uint8_t a0 = t[c], a1 = t[c + 1], a2 = t[c + 2], a3 = t[c + 3];
                uint8_t u = (uint8_t)(a0 ^ a1 ^ a2 ^ a3);
                s[c + 0] = (uint8_t)(a0 ^ u ^ xtime((uint8_t)(a0 ^ a1)));
                s[c + 1] = (uint8_t)(a1 ^ u ^ xtime((uint8_t)(a1 ^ a2)));
                s[c + 2] = (uint8_t)(a2 ^ u ^ xtime((uint8_t)(a2 ^ a3)));
                s[c + 3] = (uint8_t)(a3 ^ u ^ xtime((uint8_t)(a3 ^ a0)));
            }
        } else {
            memcpy(s, t, 16);
        }
        const uint8_t *kr = rk + r * 16;
        for (int i = 0; i < 16; ++i)
            s[i] ^= kr[i];
    }
    memcpy(out, s, 16);
    xksm__memzero(s, sizeof s);
}

/* Constant-time scalar GF(2^128) GHASH multiplication (NIST SP 800-38D Algorithm 1) */
static void ghash_mul_scalar(uint8_t x[16], const uint8_t h[16])
{
    uint64_t zh = 0, zl = 0;
    uint64_t vh = ((uint64_t)load32_be(h) << 32) | (uint64_t)load32_be(h + 4);
    uint64_t vl = ((uint64_t)load32_be(h + 8) << 32) | (uint64_t)load32_be(h + 12);
    for (int i = 0; i < 16; ++i) {
        uint8_t xb = x[i];
        for (int b = 7; b >= 0; --b) {
            uint64_t mask = (uint64_t)-(int64_t)((((unsigned)xb) >> b) & 1u);
            zh ^= vh & mask;
            zl ^= vl & mask;
            uint64_t lsb = (uint64_t)-(int64_t)(vl & 1ull);
            vl = (vl >> 1) | (vh << 63);
            vh = (vh >> 1) ^ (0xe100000000000000ull & lsb);
        }
    }
    store64_be(x, zh);
    store64_be(x + 8, zl);
}

static void ghash_update_scalar(uint8_t y[16], const uint8_t h[16], const uint8_t *data, size_t len)
{
    while (len >= 16) {
        for (int i = 0; i < 16; ++i)
            y[i] ^= data[i];
        ghash_mul_scalar(y, h);
        data += 16;
        len -= 16;
    }
    if (len > 0) {
        for (size_t i = 0; i < len; ++i)
            y[i] ^= data[i];
        ghash_mul_scalar(y, h);
    }
}

#if XKSM_HAVE_X86_AESNI
static int cpu_has_aesni_pclmul(void)
{
    static int cached = -1;
    if (cached < 0)
        cached = (__builtin_cpu_supports("aes") && __builtin_cpu_supports("pclmul") &&
                  __builtin_cpu_supports("sse4.1"))
                     ? 1
                     : 0;
    return cached;
}

__attribute__((target("aes,pclmul,sse4.1")))
static inline __m128i aes_assist1(__m128i a, __m128i b)
{
    b = _mm_shuffle_epi32(b, 0xff);
    a = _mm_xor_si128(a, _mm_slli_si128(a, 4));
    a = _mm_xor_si128(a, _mm_slli_si128(a, 4));
    a = _mm_xor_si128(a, _mm_slli_si128(a, 4));
    return _mm_xor_si128(a, b);
}

__attribute__((target("aes,pclmul,sse4.1")))
static inline __m128i aes_assist2(__m128i a, __m128i b)
{
    __m128i t = _mm_aeskeygenassist_si128(a, 0x00);
    t = _mm_shuffle_epi32(t, 0xaa);
    b = _mm_xor_si128(b, _mm_slli_si128(b, 4));
    b = _mm_xor_si128(b, _mm_slli_si128(b, 4));
    b = _mm_xor_si128(b, _mm_slli_si128(b, 4));
    return _mm_xor_si128(b, t);
}

__attribute__((target("aes,pclmul,sse4.1")))
static void aes256_expand_ni(const uint8_t key[32], __m128i rk[15])
{
    rk[0] = _mm_loadu_si128((const __m128i *)(key));
    rk[1] = _mm_loadu_si128((const __m128i *)(key + 16));
    rk[2] = aes_assist1(rk[0], _mm_aeskeygenassist_si128(rk[1], 0x01));
    rk[3] = aes_assist2(rk[2], rk[1]);
    rk[4] = aes_assist1(rk[2], _mm_aeskeygenassist_si128(rk[3], 0x02));
    rk[5] = aes_assist2(rk[4], rk[3]);
    rk[6] = aes_assist1(rk[4], _mm_aeskeygenassist_si128(rk[5], 0x04));
    rk[7] = aes_assist2(rk[6], rk[5]);
    rk[8] = aes_assist1(rk[6], _mm_aeskeygenassist_si128(rk[7], 0x08));
    rk[9] = aes_assist2(rk[8], rk[7]);
    rk[10] = aes_assist1(rk[8], _mm_aeskeygenassist_si128(rk[9], 0x10));
    rk[11] = aes_assist2(rk[10], rk[9]);
    rk[12] = aes_assist1(rk[10], _mm_aeskeygenassist_si128(rk[11], 0x20));
    rk[13] = aes_assist2(rk[12], rk[11]);
    rk[14] = aes_assist1(rk[12], _mm_aeskeygenassist_si128(rk[13], 0x40));
}

__attribute__((target("aes,pclmul,sse4.1")))
static inline __m128i aes256_enc_ni(const __m128i rk[15], __m128i m)
{
    m = _mm_xor_si128(m, rk[0]);
    for (int r = 1; r < 14; ++r)
        m = _mm_aesenc_si128(m, rk[r]);
    return _mm_aesenclast_si128(m, rk[14]);
}

/* Intel carry-less GHASH multiply in reflected domain (Gueron & Kounavis) */
__attribute__((target("aes,pclmul,sse4.1")))
static inline __m128i ghash_mul_ni(__m128i a, __m128i b)
{
    __m128i t3 = _mm_clmulepi64_si128(a, b, 0x00);
    __m128i t4 = _mm_clmulepi64_si128(a, b, 0x10);
    __m128i t5 = _mm_clmulepi64_si128(a, b, 0x01);
    __m128i t6 = _mm_clmulepi64_si128(a, b, 0x11);
    t4 = _mm_xor_si128(t4, t5);
    t5 = _mm_slli_si128(t4, 8);
    t4 = _mm_srli_si128(t4, 8);
    t3 = _mm_xor_si128(t3, t5);
    t6 = _mm_xor_si128(t6, t4);

    /* Shift product left by 1 bit to compensate for GCM bit-reflection */
    __m128i t7 = _mm_srli_epi32(t3, 31);
    __m128i t8 = _mm_srli_epi32(t6, 31);
    t3 = _mm_slli_epi32(t3, 1);
    t6 = _mm_slli_epi32(t6, 1);
    __m128i t9 = _mm_srli_si128(t7, 12);
    t8 = _mm_slli_si128(t8, 4);
    t7 = _mm_slli_si128(t7, 4);
    t3 = _mm_or_si128(t3, t7);
    t6 = _mm_or_si128(t6, t8);
    t6 = _mm_or_si128(t6, t9);

    /* Reduce modulo x^128 + x^7 + x^2 + x + 1 */
    t7 = _mm_slli_epi32(t3, 31);
    t8 = _mm_slli_epi32(t3, 30);
    t9 = _mm_slli_epi32(t3, 25);
    t7 = _mm_xor_si128(t7, t8);
    t7 = _mm_xor_si128(t7, t9);
    t8 = _mm_srli_si128(t7, 4);
    t7 = _mm_slli_si128(t7, 12);
    t3 = _mm_xor_si128(t3, t7);

    __m128i t2 = _mm_srli_epi32(t3, 1);
    t4 = _mm_srli_epi32(t3, 2);
    t5 = _mm_srli_epi32(t3, 7);
    t2 = _mm_xor_si128(t2, t4);
    t2 = _mm_xor_si128(t2, t5);
    t2 = _mm_xor_si128(t2, t8);
    t3 = _mm_xor_si128(t3, t2);
    return _mm_xor_si128(t6, t3);
}

__attribute__((target("aes,pclmul,sse4.1")))
static void ghash_update_ni(__m128i *y, __m128i h, __m128i bswap, const uint8_t *data, size_t len)
{
    while (len >= 16) {
        __m128i blk = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)data), bswap);
        *y = ghash_mul_ni(_mm_xor_si128(*y, blk), h);
        data += 16;
        len -= 16;
    }
    if (len > 0) {
        uint8_t tail[16] = {0};
        memcpy(tail, data, len);
        __m128i blk = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)tail), bswap);
        *y = ghash_mul_ni(_mm_xor_si128(*y, blk), h);
    }
}

__attribute__((target("aes,pclmul,sse4.1")))
static void aes256_gcm_crypt_ni(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *aad,
                                size_t aad_len, const uint8_t *in, size_t len, uint8_t *out,
                                uint8_t tag[16], int encrypt)
{
    __m128i rk[15];
    aes256_expand_ni(key, rk);
    const __m128i bswap = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i h = _mm_shuffle_epi8(aes256_enc_ni(rk, _mm_setzero_si128()), bswap);

    uint8_t j0[16];
    memcpy(j0, nonce, 12);
    store32_be(j0 + 12, 1u);
    __m128i e_j0 = aes256_enc_ni(rk, _mm_loadu_si128((const __m128i *)j0));

    __m128i y = _mm_setzero_si128();
    if (aad_len)
        ghash_update_ni(&y, h, bswap, aad, aad_len);

    uint32_t ctr = 2u;
    size_t off = 0;
    while (off < len) {
        store32_be(j0 + 12, ctr++);
        __m128i ks = aes256_enc_ni(rk, _mm_loadu_si128((const __m128i *)j0));
        size_t take = len - off;
        if (take >= 16) {
            __m128i iv = _mm_loadu_si128((const __m128i *)(in + off));
            __m128i ov = _mm_xor_si128(iv, ks);
            _mm_storeu_si128((__m128i *)(out + off), ov);
            __m128i ct_v = encrypt ? ov : iv;
            y = ghash_mul_ni(_mm_xor_si128(y, _mm_shuffle_epi8(ct_v, bswap)), h);
            off += 16;
        } else {
            uint8_t ksb[16], ctb[16] = {0};
            _mm_storeu_si128((__m128i *)ksb, ks);
            for (size_t i = 0; i < take; ++i) {
                uint8_t ib = in[off + i];
                uint8_t ob = (uint8_t)(ib ^ ksb[i]);
                out[off + i] = ob;
                ctb[i] = encrypt ? ob : ib;
            }
            y = ghash_mul_ni(_mm_xor_si128(y, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)ctb), bswap)), h);
            xksm__memzero(ksb, sizeof ksb);
            off += take;
        }
    }

    uint8_t lens[16];
    store64_be(lens, (uint64_t)aad_len * 8ull);
    store64_be(lens + 8, (uint64_t)len * 8ull);
    ghash_update_ni(&y, h, bswap, lens, 16);
    __m128i t = _mm_xor_si128(_mm_shuffle_epi8(y, bswap), e_j0);
    _mm_storeu_si128((__m128i *)tag, t);
    xksm__memzero(rk, sizeof rk);
}
#endif

static void aes256_gcm_crypt_scalar(const uint8_t key[32], const uint8_t nonce[12],
                                    const uint8_t *aad, size_t aad_len, const uint8_t *in,
                                    size_t len, uint8_t *out, uint8_t tag[16], int encrypt)
{
    uint8_t rk[240];
    aes256_expand_scalar(key, rk);
    uint8_t zero[16] = {0}, h[16], j0[16], e_j0[16], y[16] = {0};
    aes256_enc_block_scalar(rk, zero, h);
    memcpy(j0, nonce, 12);
    store32_be(j0 + 12, 1u);
    aes256_enc_block_scalar(rk, j0, e_j0);

    if (aad_len)
        ghash_update_scalar(y, h, aad, aad_len);

    uint32_t ctr = 2u;
    size_t off = 0;
    while (off < len) {
        store32_be(j0 + 12, ctr++);
        uint8_t ks[16], ctb[16] = {0};
        aes256_enc_block_scalar(rk, j0, ks);
        size_t take = len - off;
        if (take > 16)
            take = 16;
        for (size_t i = 0; i < take; ++i) {
            uint8_t ib = in[off + i];
            uint8_t ob = (uint8_t)(ib ^ ks[i]);
            out[off + i] = ob;
            ctb[i] = encrypt ? ob : ib;
        }
        ghash_update_scalar(y, h, ctb, take);
        xksm__memzero(ks, sizeof ks);
        off += take;
    }

    uint8_t lens[16];
    store64_be(lens, (uint64_t)aad_len * 8ull);
    store64_be(lens + 8, (uint64_t)len * 8ull);
    ghash_update_scalar(y, h, lens, 16);
    for (int i = 0; i < 16; ++i)
        tag[i] = (uint8_t)(y[i] ^ e_j0[i]);
    xksm__memzero(rk, sizeof rk);
    xksm__memzero(h, sizeof h);
    xksm__memzero(e_j0, sizeof e_j0);
}

const char *xksm__aes_gcm_kernel(void)
{
#if XKSM_HAVE_X86_AESNI
    return cpu_has_aesni_pclmul() ? "aesni+pclmul" : "scalar";
#else
    return "scalar";
#endif
}

void xksm__aes256_gcm_seal(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *aad,
                           size_t aad_len, const uint8_t *pt, size_t pt_len, uint8_t *ct,
                           uint8_t tag[16])
{
#if XKSM_HAVE_X86_AESNI
    if (cpu_has_aesni_pclmul()) {
        aes256_gcm_crypt_ni(key, nonce, aad, aad_len, pt, pt_len, ct, tag, 1);
        return;
    }
#endif
    aes256_gcm_crypt_scalar(key, nonce, aad, aad_len, pt, pt_len, ct, tag, 1);
}

int xksm__aes256_gcm_open(const uint8_t key[32], const uint8_t nonce[12], const uint8_t *aad,
                          size_t aad_len, const uint8_t *ct, size_t ct_len, const uint8_t tag[16],
                          uint8_t *pt)
{
    uint8_t expected[16];
#if XKSM_HAVE_X86_AESNI
    if (cpu_has_aesni_pclmul())
        aes256_gcm_crypt_ni(key, nonce, aad, aad_len, ct, ct_len, pt, expected, 0);
    else
        aes256_gcm_crypt_scalar(key, nonce, aad, aad_len, ct, ct_len, pt, expected, 0);
#else
    aes256_gcm_crypt_scalar(key, nonce, aad, aad_len, ct, ct_len, pt, expected, 0);
#endif
    int ok = xksm__ct_eq(expected, tag, 16);
    xksm__memzero(expected, sizeof expected);
    if (!ok && pt && ct_len)
        xksm__memzero(pt, ct_len);
    return ok;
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

/* ==== 4. XKSMENC2 CNSA 2.0 Streaming Authenticated File Encryption ====================== */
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

static void derive_pq_aes_key(const uint8_t ss[32], const uint8_t kem_ct[1568],
                              const uint8_t salt[32], uint8_t out_key[32])
{
    static const char k_dom[] = "XKSM-CNSA2-MLKEM1024-AES256GCM";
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
        xksm__aes256_gcm_seal(key, nonce, aad, sizeof aad, pt, n, ct, tag);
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
        if (!xksm__aes256_gcm_open(key, nonce, aad, sizeof aad, ct, clen, tag, pt)) {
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
    derive_pq_aes_key(ss, hdr + XKSM_ENC_BASE_HDR_LEN, hdr + 16, key);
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
    derive_pq_aes_key(ss, hdr + XKSM_ENC_BASE_HDR_LEN, hdr + 16, key);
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
