/* verify.c: SHA-256 + SHA3-512 store integrity verification backed by Artichoke. */
#define _POSIX_C_SOURCE 200809L
#include "crypto.h"
#include "internal.h"
#include "sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void xksm_sha256_digest(const void *data, size_t n, uint8_t out[32])
{
    xksm__sha256(data ? data : "", data ? n : 0, out);
}

xksm_status xksm_source_sha256(xksm *x, xksm_id source, uint8_t out[32], int64_t *bytes)
{
    if (!x || !x->art || !out)
        return XKSM_EINVAL;
    xksm_status rc = art_source_sha256(x->art, source, out, bytes);
    if (rc != XKSM_OK && rc != XKSM_ENOTFOUND)
        return xksm__fail(x, rc, "source %lld: %s", (long long)source, art_errmsg(x->art));
    return rc;
}

static int hash_file(const char *path, uint8_t out[32])
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    uint8_t stack_buf[4096];
    uint8_t *heap_buf = malloc(1u << 16);
    uint8_t *buf = heap_buf ? heap_buf : stack_buf;
    size_t cap = heap_buf ? (1u << 16) : sizeof stack_buf;
    xksm_sha256 c;
    xksm__sha256_init(&c);
    size_t n;
    while ((n = fread(buf, 1, cap, f)) > 0)
        xksm__sha256_update(&c, buf, n);
    int ok = !ferror(f);
    fclose(f);
    free(heap_buf);
    xksm__sha256_final(&c, out);
    return ok;
}

xksm_status xksm_file_matches(const char *path, const uint8_t sha[32])
{
    uint8_t h[32];
    if (!path || !sha)
        return XKSM_EINVAL;
    if (!hash_file(path, h))
        return XKSM_ENOTFOUND;
    return memcmp(h, sha, 32) ? XKSM_ECORRUPT : XKSM_OK;
}

xksm_status xksm_verify(xksm *x, const char *root, xksm_verify_report *r)
{
    if (!x || !x->art || !r)
        return XKSM_EINVAL;
    xksm_status rc = art_verify(x->art, root, r);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "verify: %s", art_errmsg(x->art));
    return XKSM_OK;
}
