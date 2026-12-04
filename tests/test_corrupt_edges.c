/* test_corrupt_edges.c: malformed binary snapshots/ports, NaN/Inf rejection, zero-k rerank,
 * NULL/empty buffer edge cases, chunk_target boundary, and SIMD introspection. */
#define _POSIX_C_SOURCE 200809L
#include "test.h"
#include "../vector/search.h"

#include <math.h>
#include <sqlite3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void cleanup_db(const char *path)
{
    char p[512];
    remove(path);
    snprintf(p, sizeof p, "%s-wal", path);
    remove(p);
    snprintf(p, sizeof p, "%s-shm", path);
    remove(p);
    snprintf(p, sizeof p, "%s.ptgt", path);
    remove(p);
}

static int write_raw(const char *path, const void *buf, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    int ok = (n == 0 || fwrite(buf, 1, n, f) == n);
    if (fclose(f) != 0)
        ok = 0;
    return ok;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/tmp/test_corrupt_edges.xksm";
    cleanup_db(path);

    /* 1. SIMD introspection contract. */
    const char *simd = xksm_simd_name();
    CHECK(simd != NULL);
    CHECK(strcmp(simd, "avx2+fma") == 0 || strcmp(simd, "ssse3+sse3") == 0 ||
          strcmp(simd, "scalar") == 0);

    xksm *x = NULL;
    CHECK(xksm_open(path, &x) == XKSM_OK);

    /* 2. xksm_cache_stats(x, NULL) must not dereference NULL. */
    xksm_cache_stats(x, NULL);
    CHECK(xksm_change_counter(x) >= 0);

    /* 3. xksm_import_buffer with NULL, 0 must not trigger memcpy(NULL, 0) UB. */
    {
        xksm_import_result ir = {0};
        xksm_status rc = xksm_import_buffer(x, "empty://null", NULL, 0, NULL, &ir);
        CHECK(rc == XKSM_OK || rc == XKSM_EINVAL);
    }

    /* 4. chunk_target > 8 MiB (12 MiB) capped cleanly without mid-import XKSM_EINVAL. */
    {
        const char *txt = "chunk target cap check paragraph one.\n\nparagraph two here.\n";
        xksm_import_opts io = {0};
        io.ns = "captest";
        io.chunk_target = (size_t)12 << 20;
        xksm_import_result ir = {0};
        CHECK(xksm_import_buffer(x, "mem://cap", txt, strlen(txt), &io, &ir) == XKSM_OK);
        CHECK(ir.added == 1);
    }

    /* 5. NaN / Inf rejection in vector_put, vector_search, and hybrid_search. */
    {
        xksm_memory_in in = {0};
        in.ns = "nan";
        in.text = "valid target memory for nan check";
        in.text_len = strlen(in.text);
        xksm_id id = 0;
        CHECK(xksm_memory_add(x, &in, &id) == XKSM_OK);

        float v_nan[4] = {1.0f, (float)NAN, 0.0f, 0.0f};
        float v_inf[4] = {1.0f, (float)INFINITY, 0.0f, 0.0f};
        float v_ok[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        CHECK(xksm_vector_put(x, id, "m-edge", v_nan, 4) == XKSM_EINVAL);
        CHECK(xksm_vector_put(x, id, "m-edge", v_inf, 4) == XKSM_EINVAL);
        CHECK(xksm_vector_put(x, id, "m-edge", v_ok, 4) == XKSM_OK);

        xksm_search_result sr = {0};
        CHECK(xksm_vector_search(x, "m-edge", v_nan, 4, NULL, &sr) == XKSM_EINVAL);
        CHECK(xksm_vector_search(x, "m-edge", v_inf, 4, NULL, &sr) == XKSM_EINVAL);

        xksm_hybrid_opts ho = {0};
        ho.w_lexical = (double)NAN;
        ho.w_vector = 1.0;
        xksm_hybrid_result hr = {0};
        CHECK(xksm_hybrid_search(x, "valid", "m-edge", v_ok, 4, &ho, &hr) == XKSM_EINVAL);
    }

    /* 6. xksm__f32_rerank with k == 0 must return 0 without OOB write. */
    {
        float vecs[4] = {1.0f, 0.0f, 0.0f, 1.0f};
        float q[2] = {1.0f, 0.0f};
        xksm_hit cand[2] = {{1.0f, 0u}, {0.5f, 1u}};
        xksm_hit out[1] = {{0.0f, 99u}};
        CHECK(xksm__f32_rerank(vecs, 2, q, cand, 2, 0, out) == 0);
        CHECK(out[0].index == 99u);
    }

    /* 7. Malformed .port files: huge n32 (infinite-shift guard) & truncated key (OOB guard). */
    {
        char p1[512], p2[512];
        snprintf(p1, sizeof p1, "%s.bad1.port", path);
        snprintf(p2, sizeof p2, "%s.bad2.port", path);

        /* Huge n32 = 0x40000000 */
        unsigned char hdr1[16];
        memcpy(hdr1, "XKSMPRT1", 8);
        uint32_t dim1 = 128, n1 = 0x40000000u;
        memcpy(hdr1 + 8, &dim1, 4);
        memcpy(hdr1 + 12, &n1, 4);
        CHECK(write_raw(p1, hdr1, sizeof hdr1));
        CHECK(xksm_semantic_port_load(x, p1) != XKSM_OK);

        /* Truncated key claiming klen = 250 in a 20-byte file */
        unsigned char hdr2[20];
        memcpy(hdr2, "XKSMPRT1", 8);
        uint32_t dim2 = 128, n2 = 1;
        memcpy(hdr2 + 8, &dim2, 4);
        memcpy(hdr2 + 12, &n2, 4);
        hdr2[16] = 0;   /* bucket */
        hdr2[17] = 250; /* klen > remaining bytes */
        hdr2[18] = 'a';
        hdr2[19] = 'b';
        CHECK(write_raw(p2, hdr2, sizeof hdr2));
        CHECK(xksm_semantic_port_load(x, p2) != XKSM_OK);

        remove(p1);
        remove(p2);
    }

    /* 8. Corrupt semantic_meta['pc'] length (4 bytes instead of dim*4) fails cleanly. */
    {
        sqlite3 *raw = NULL;
        CHECK(sqlite3_open(path, &raw) == SQLITE_OK);
        CHECK(sqlite3_exec(raw,
                           "INSERT OR REPLACE INTO semantic_meta(key, value) VALUES "
                           "('dim', '4'), ('pc', X'0000803F'), ('memories', '1');"
                           "INSERT OR REPLACE INTO semantic_vocab(id, word, count, vec) VALUES "
                           "(0, 'alpha', 5, X'0000803F000000000000000000000000');",
                           NULL, NULL, NULL) == SQLITE_OK);
        sqlite3_close(raw);

        float qv[4] = {0};
        xksm_status rc = xksm_semantic_embed(x, "alpha", 5, qv, 4);
        CHECK(rc != XKSM_OK);
    }

    xksm_close(x);
    cleanup_db(path);
    return test_report("test_corrupt_edges");
}
