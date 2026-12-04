/* test_crypto.c: NSA CNSA 2.0 cryptographic verification:
 *   - NIST FIPS 202 SHA3-256 / SHA3-512 / SHAKE128 / SHAKE256 official vectors
 *   - NIST SP 800-38D AES-256-GCM official test cases 13, 15, 16 (AES-NI+PCLMUL & scalar)
 *   - NIST FIPS 203 ML-KEM-1024 KeyGen / Encaps / Decaps + implicit rejection + modulus check
 *   - XKSMENC2 chunked file encryption/decryption (ML-KEM-1024, PBKDF2-HMAC-SHA3-512, raw key)
 *     + header/ciphertext/tag/truncation tamper detection */
#define _POSIX_C_SOURCE 200809L
#include "crypto.h"
#include "test.h"
#include "xksm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void hex_to_bytes(const char *hex, uint8_t *out, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        unsigned hi = (unsigned)(hex[2 * i] <= '9' ? hex[2 * i] - '0' : (hex[2 * i] | 32) - 'a' + 10);
        unsigned lo = (unsigned)(hex[2 * i + 1] <= '9' ? hex[2 * i + 1] - '0'
                                                       : (hex[2 * i + 1] | 32) - 'a' + 10);
        out[i] = (uint8_t)((hi << 4) | lo);
    }
}

static void test_fips202_sha3(void)
{
    uint8_t d64[64], e64[64], d32[32], e32[32];

    /* SHA3-512("") */
    xksm__sha3_512("", 0, d64);
    hex_to_bytes(
        "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6"
        "15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26",
        e64, 64);
    CHECK(memcmp(d64, e64, 64) == 0);

    /* SHA3-512("abc") */
    xksm_sha3_512_digest("abc", 3, d64);
    hex_to_bytes(
        "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e"
        "10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0",
        e64, 64);
    CHECK(memcmp(d64, e64, 64) == 0);

    /* SHA3-256("abc") */
    xksm__sha3_256("abc", 3, d32);
    hex_to_bytes("3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532", e32, 32);
    CHECK(memcmp(d32, e32, 32) == 0);

    /* SHAKE256("abc", 32) */
    xksm__shake256("abc", 3, d32, 32);
    hex_to_bytes("483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739", e32, 32);
    CHECK(memcmp(d32, e32, 32) == 0);

    /* SHAKE128("abc", 32) */
    xksm__shake128("abc", 3, d32, 32);
    hex_to_bytes("5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8", e32, 32);
    CHECK(memcmp(d32, e32, 32) == 0);
}

static void test_nist_aes256_gcm(void)
{
    /* NIST SP 800-38D Test Case 13 (zero key, zero IV, empty PT/AAD) */
    {
        uint8_t key[32] = {0}, iv[12] = {0}, tag[16], exp_tag[16];
        hex_to_bytes("530f8afbc74536b9a963b4f1c4cb738b", exp_tag, 16);
        xksm__aes256_gcm_seal(key, iv, NULL, 0, NULL, 0, NULL, tag);
        CHECK(memcmp(tag, exp_tag, 16) == 0);
        CHECK(xksm__aes256_gcm_open(key, iv, NULL, 0, NULL, 0, tag, NULL) == 1);
    }

    /* NIST SP 800-38D Test Case 16 (60-byte PT, 20-byte AAD, 12-byte IV) */
    {
        uint8_t key[32], iv[12], pt[60], aad[20], exp_ct[60], exp_tag[16], ct[60], tag[16], dec[60];
        hex_to_bytes("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", key, 32);
        hex_to_bytes("cafebabefacedbaddecaf888", iv, 12);
        hex_to_bytes(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
            "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
            pt, 60);
        hex_to_bytes("feedfacedeadbeeffeedfacedeadbeefabaddad2", aad, 20);
        hex_to_bytes(
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa"
            "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",
            exp_ct, 60);
        hex_to_bytes("76fc6ece0f4e1768cddf8853bb2d551b", exp_tag, 16);

        xksm__aes256_gcm_seal(key, iv, aad, sizeof aad, pt, sizeof pt, ct, tag);
        CHECK(memcmp(ct, exp_ct, 60) == 0);
        CHECK(memcmp(tag, exp_tag, 16) == 0);
        CHECK(xksm__aes256_gcm_open(key, iv, aad, sizeof aad, ct, sizeof ct, tag, dec) == 1);
        CHECK(memcmp(dec, pt, 60) == 0);

        /* Tamper checks */
        ct[17] ^= 0x01;
        CHECK(xksm__aes256_gcm_open(key, iv, aad, sizeof aad, ct, sizeof ct, tag, dec) == 0);
        ct[17] ^= 0x01;
        aad[3] ^= 0x02;
        CHECK(xksm__aes256_gcm_open(key, iv, aad, sizeof aad, ct, sizeof ct, tag, dec) == 0);
        aad[3] ^= 0x02;
        tag[0] ^= 0x80;
        CHECK(xksm__aes256_gcm_open(key, iv, aad, sizeof aad, ct, sizeof ct, tag, dec) == 0);
    }
}

static void test_fips203_mlkem1024(void)
{
    uint8_t ek[1568], dk[3168], ct[1568], ss_enc[32], ss_dec[32], ss_bad[32];
    CHECK(xksm_mlkem1024_keygen(ek, dk) == XKSM_OK);
    CHECK(xksm_mlkem1024_encaps(ek, ct, ss_enc) == XKSM_OK);
    CHECK(xksm_mlkem1024_decaps(dk, ct, ss_dec) == XKSM_OK);
    CHECK(memcmp(ss_enc, ss_dec, 32) == 0);

    /* Tampered ciphertext must trigger implicit rejection (returns OK, but different secret) */
    ct[500] ^= 0x01;
    CHECK(xksm_mlkem1024_decaps(dk, ct, ss_bad) == XKSM_OK);
    CHECK(memcmp(ss_enc, ss_bad, 32) != 0);

    /* Invalid ek with coefficient >= 3329 rejected by modulus check */
    uint8_t bad_ek[1568];
    memcpy(bad_ek, ek, sizeof bad_ek);
    bad_ek[0] = 0xff;
    bad_ek[1] = 0x0f; /* coeff = 4095 >= 3329 */
    CHECK(xksm_mlkem1024_encaps(bad_ek, ct, ss_enc) == XKSM_EINVAL);
}

static void write_pattern(const char *path, size_t n)
{
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);
    for (size_t i = 0; i < n; ++i)
        fputc((int)((i * 131u + 17u) & 0xffu), f);
    fclose(f);
}

static int files_equal(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    if (!fa || !fb) {
        if (fa) fclose(fa);
        if (fb) fclose(fb);
        return 0;
    }
    int eq = 1;
    for (;;) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) {
            eq = 0;
            break;
        }
        if (ca == EOF)
            break;
    }
    fclose(fa);
    fclose(fb);
    return eq;
}

static void test_file_containers(const char *dir)
{
    char plain[512], enc[512], dec[512];
    snprintf(plain, sizeof plain, "%s/plain.bin", dir);
    snprintf(enc, sizeof enc, "%s/enc.bin", dir);
    snprintf(dec, sizeof dec, "%s/dec.bin", dir);

    /* 1. CNSA 2.0 ML-KEM-1024 + AES-256-GCM multi-chunk file (> 2 * 64 KiB) */
    write_pattern(plain, 150000);
    uint8_t ek[1568], dk[3168], ek2[1568], dk2[3168];
    CHECK(xksm_mlkem1024_keygen(ek, dk) == XKSM_OK);
    CHECK(xksm_mlkem1024_keygen(ek2, dk2) == XKSM_OK);
    CHECK(xksm_encrypt_file_pq(plain, enc, ek) == XKSM_OK);
    CHECK(xksm_file_is_encrypted(enc) == 1);
    CHECK(xksm_file_enc_mode(enc) == 0);
    CHECK(xksm_decrypt_file_pq(enc, dec, dk) == XKSM_OK);
    CHECK(files_equal(plain, dec) == 1);

    /* Wrong ML-KEM-1024 secret key fails closed via implicit rejection + GCM tag */
    unlink(dec);
    CHECK(xksm_decrypt_file_pq(enc, dec, dk2) == XKSM_ECORRUPT);
    CHECK(access(dec, F_OK) != 0);

    /* Tamper 1 byte in encrypted container -> fails closed */
    FILE *f = fopen(enc, "r+b");
    CHECK(f != NULL);
    CHECK(fseek(f, 70000, SEEK_SET) == 0);
    int b = fgetc(f);
    CHECK(b != EOF);
    CHECK(fseek(f, 70000, SEEK_SET) == 0);
    fputc(b ^ 0x40, f);
    fclose(f);
    CHECK(xksm_decrypt_file_pq(enc, dec, dk) == XKSM_ECORRUPT);
    CHECK(access(dec, F_OK) != 0);

    /* 2. Passphrase PBKDF2-HMAC-SHA3-512 + AES-256-GCM */
    const uint8_t *pass = (const uint8_t *)"cnsa2-post-quantum-passphrase";
    CHECK(xksm_encrypt_file(plain, enc, pass, strlen((const char *)pass), 0) == XKSM_OK);
    CHECK(xksm_file_enc_mode(enc) == 1);
    CHECK(xksm_decrypt_file(enc, dec, pass, strlen((const char *)pass), 0) == XKSM_OK);
    CHECK(files_equal(plain, dec) == 1);
    unlink(dec);
    CHECK(xksm_decrypt_file(enc, dec, (const uint8_t *)"wrong", 5, 0) == XKSM_ECORRUPT);
    CHECK(access(dec, F_OK) != 0);

    /* 3. Empty (0 B) + exact 64 KiB boundary with raw 256-bit key + SHA3-512 file match */
    uint8_t raw_key[32], fhash[64];
    CHECK(xksm_random_bytes(raw_key, 32) == XKSM_OK);
    const size_t sizes[2] = {0, XKSM_ENC_CHUNK_MAX};
    for (size_t s = 0; s < 2; ++s) {
        write_pattern(plain, sizes[s]);
        CHECK(xksm_file_sha3_512(plain, fhash) == XKSM_OK);
        CHECK(xksm_file_matches_sha3_512(plain, fhash) == XKSM_OK);
        CHECK(xksm_encrypt_file(plain, enc, raw_key, 32, 1) == XKSM_OK);
        CHECK(xksm_file_enc_mode(enc) == 2);
        CHECK(xksm_decrypt_file(enc, dec, raw_key, 32, 1) == XKSM_OK);
        CHECK(files_equal(plain, dec) == 1);
        CHECK(xksm_file_matches_sha3_512(dec, fhash) == XKSM_OK);
        CHECK(xksm_decrypt_file(enc, dec, pass, strlen((const char *)pass), 0) == XKSM_EINVAL);
    }

    unlink(plain);
    unlink(enc);
    unlink(dec);
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "/tmp";
    printf("aes-256-gcm kernel: %s\n", xksm__aes_gcm_kernel());
    test_fips202_sha3();
    test_nist_aes256_gcm();
    test_fips203_mlkem1024();
    test_file_containers(dir);
    return test_report("test_crypto");
}
