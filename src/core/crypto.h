/* crypto.h: Post-quantum cryptography in zero-dependency C17:
 *   - NIST FIPS 202: SHA3-256, SHA3-512, SHAKE128, SHAKE256, HMAC-SHA3-512, PBKDF2-HMAC-SHA3-512
 *   - RFC 8439: ChaCha20-Poly1305 AEAD (runtime AVX2 8-block SIMD fast path + constant-time scalar)
 *   - NIST FIPS 203: ML-KEM-1024 (Category 5) KeyGen / Encaps / Decaps
 *   - XKSMENC3 authenticated streaming file encryption container */
#ifndef XKSM_CRYPTO_H
#define XKSM_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

#define XKSM_ENC_MAGIC "XKSMENC3"
#define XKSM_ENC_MAGIC_LEN 8
#define XKSM_ENC_BASE_HDR_LEN 60
#define XKSM_ENC_CHUNK_MAX 65536u
#define XKSM_PBKDF2_ITERS 210000u

#define XKSM_ENC_MODE_MLKEM1024 0u
#define XKSM_ENC_MODE_PASSPHRASE 1u
#define XKSM_ENC_MODE_RAWKEY 2u

typedef struct xksm_sha3_ctx {
    uint64_t st[25];
    size_t rate;
    size_t pos;
    uint8_t ds;
} xksm_sha3_ctx;

void xksm__memzero(void *p, size_t n);
int xksm__ct_eq(const uint8_t *a, const uint8_t *b, size_t n);

void xksm__sha3_init(xksm_sha3_ctx *c, size_t rate, uint8_t ds);
void xksm__sha3_update(xksm_sha3_ctx *c, const void *data, size_t len);
void xksm__sha3_final(xksm_sha3_ctx *c, uint8_t *out, size_t out_len);
void xksm__sha3_256(const void *data, size_t len, uint8_t out[32]);
void xksm__sha3_512(const void *data, size_t len, uint8_t out[64]);
void xksm__shake128(const void *data, size_t len, uint8_t *out, size_t out_len);
void xksm__shake256(const void *data, size_t len, uint8_t *out, size_t out_len);
void xksm__shake_absorb_final(xksm_sha3_ctx *c);
void xksm__shake_squeeze(xksm_sha3_ctx *c, uint8_t *out, size_t out_len);

void xksm__hmac_sha3_512(const uint8_t *key, size_t key_len, const uint8_t *msg, size_t msg_len,
                         uint8_t out[64]);
void xksm__pbkdf2_sha3_512(const uint8_t *pass, size_t pass_len, const uint8_t *salt,
                           size_t salt_len, uint32_t iters, uint8_t *out, size_t out_len);

void xksm__chacha20_poly1305_seal(const uint8_t key[32], const uint8_t nonce[12],
                                  const uint8_t *aad, size_t aad_len, const uint8_t *pt,
                                  size_t pt_len, uint8_t *ct, uint8_t tag[16]);
int xksm__chacha20_poly1305_open(const uint8_t key[32], const uint8_t nonce[12],
                                 const uint8_t *aad, size_t aad_len, const uint8_t *ct,
                                 size_t ct_len, const uint8_t tag[16], uint8_t *pt);
const char *xksm__aead_kernel(void);

/* Deterministic FIPS 203 internals exposed for KAT verification */
void xksm__mlkem1024_keygen_derand(const uint8_t d[32], const uint8_t z[32], uint8_t ek[1568],
                                   uint8_t dk[3168]);
int xksm__mlkem1024_encaps_derand(const uint8_t ek[1568], const uint8_t m[32], uint8_t ct[1568],
                                  uint8_t ss[32]);
int xksm__mlkem1024_decaps_internal(const uint8_t dk[3168], const uint8_t ct[1568],
                                    uint8_t ss[32]);

#endif /* XKSM_CRYPTO_H */
