/* test_artichoke.c: comprehensive verification of Artichoke storage engine, 4-tier F16 VEX SIMD
 * kernels, native Okapi BM25 lex.inv, torn superblock crash recovery, physical secure-delete,
 * multi-model vector slabs, zero-copy vocab.f16, concurrent reader/writer, and .art archives. */
#define _POSIX_C_SOURCE 200809L
#include "../src/artichoke/artichoke.h"
#include "../src/artichoke/artichoke_simd.h"
#include "../src/core/pool.h"
#include "test.h"

#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void rm_tree(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) {
        unlink(dir);
        return;
    }
    struct dirent *de;
    char p[4200];
    while ((de = readdir(d)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
            continue;
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        unlink(p);
    }
    closedir(d);
    rmdir(dir);
}

static uint64_t xorshift(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

static float rand_f(uint64_t *s)
{
    return (float)((double)(xorshift(s) & 0xFFFFFFu) / (double)0x800000u - 1.0);
}

static void test_simd_f16_parity(void)
{
    printf("artichoke simd tier: %s\n", art_simd_name());
    /* Test edge values: 0, -0, 1, -1, subnormals, max normal, small values */
    const float edges[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.25f, 1e-4f, 6.1035156e-5f,
                           3.0517578e-5f, 65504.0f, -65504.0f, 0.123456f, -0.987654f};
    for (size_t i = 0; i < sizeof edges / sizeof edges[0]; ++i) {
        uint16_t h = art_f32_to_f16_scalar(edges[i]);
        float r = art_f16_to_f32_scalar(h);
        CHECK(isfinite(r));
        if (fabsf(edges[i]) > 1e-3f)
            CHECK(fabsf(r - edges[i]) <= fabsf(edges[i]) * 1e-3f + 1e-5f);
    }

    /* Compare all available SIMD tiers against scalar bit-for-bit/ULP parity across dimensions */
    const size_t dims[] = {1, 7, 15, 16, 31, 32, 64, 128, 137, 256, 384};
    uint64_t rng = 0xDEADBEEFCAFEBABEull;
    float max_diff = 0.0f;
    for (size_t di = 0; di < sizeof dims / sizeof dims[0]; ++di) {
        size_t dim = dims[di];
        size_t stride = (dim + 31u) & ~(size_t)31u;
        float *q = malloc(dim * sizeof *q);
        float *v = malloc(dim * sizeof *v);
        uint16_t *rows = calloc(4u * stride, sizeof *rows);
        CHECK(q && v && rows);
        for (size_t i = 0; i < dim; ++i)
            q[i] = rand_f(&rng);
        for (size_t r = 0; r < 4; ++r) {
            for (size_t i = 0; i < dim; ++i)
                v[i] = rand_f(&rng);
            art_f32_to_f16_vec(v, rows + r * stride, dim, 1);
            float ref = art_dot_f16_f32_scalar(rows + r * stride, q, dim);
            float got = art_dot_f16_f32(rows + r * stride, q, dim);
            float diff = fabsf(ref - got);
            if (diff > max_diff)
                max_diff = diff;
            CHECK(diff < 1e-4f);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            float s3 = art_dot_f16_f32_sse3(rows + r * stride, q, dim);
            CHECK(fabsf(ref - s3) < 1e-4f);
            if (art_simd_detect() >= ART_SIMD_SSE3_F16C) {
                float s3f = art_dot_f16_f32_sse3_f16c(rows + r * stride, q, dim);
                CHECK(fabsf(ref - s3f) < 1e-4f);
            }
            if (art_simd_detect() >= ART_SIMD_AVX2_FMA_F16C) {
                float avx = art_dot_f16_f32_avx2_fma_f16c(rows + r * stride, q, dim);
                CHECK(fabsf(ref - avx) < 1e-4f);
            }
#endif
        }
        float d4[4];
        art_dot4_f16_f32(rows, stride, q, dim, d4);
        for (size_t r = 0; r < 4; ++r) {
            float ref = art_dot_f16_f32_scalar(rows + r * stride, q, dim);
            CHECK(fabsf(ref - d4[r]) < 1e-4f);
        }
        free(q);
        free(v);
        free(rows);
    }
    printf("artichoke 4-tier F16 SIMD max |delta| vs scalar: %.3e\n", (double)max_diff);
}

typedef struct conc_ctx {
    art_db *db;
    int tid;
    int fails;
} conc_ctx;

static void *conc_worker(void *arg)
{
    conc_ctx *c = (conc_ctx *)arg;
    for (int i = 0; i < 40; ++i) {
        char txt[128];
        int n = snprintf(txt, sizeof txt, "concurrent memory worker %d iter %d omega_%d",
                         c->tid, i, c->tid * 100 + i);
        int64_t id = 0;
        xksm_status s = art_memory_add_ex(c->db, 0, "conc", XKSM_CAT_SEMANTIC, XKSM_STATE_ACTIVE,
                                          txt, (size_t)n, 1000 + i, 1000 + i, XKSM_TIME_NONE, 0.5,
                                          0, 0, 0, 0, &id);
        if (s != XKSM_OK || id <= 0) {
            c->fails++;
            continue;
        }
        xksm_memory m;
        if (art_memory_get(c->db, id, &m) != XKSM_OK || strcmp(m.text, txt) != 0)
            c->fails++;
        xksm_memory_free(&m);
    }
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const char *base = argv[1];
    char dir[512], arc[512], dir2[512];
    snprintf(dir, sizeof dir, "%s.art", base);
    snprintf(arc, sizeof arc, "%s.backup.art", base);
    snprintf(dir2, sizeof dir2, "%s.restored.art", base);
    rm_tree(dir);
    unlink(arc);
    rm_tree(dir2);

    /* 1. SIMD F16 parity */
    test_simd_f16_parity();

    /* 2. CRUD, dedup, SHA-256 + SHA3-512, multi-model F16 vectors, parallel scan, vocab, BM25 */
    art_db *db = NULL;
    CHECK(art_open(dir, 0, &db) == XKSM_OK);
    CHECK(art_schema_version(db) == XKSM_SCHEMA_VERSION);

    int64_t sid = 0;
    const char *sbody = "evidence body bytes for artichoke";
    CHECK(art_source_put_ex(db, 0, "text", "xksm-turn://claude-code/sess1/user/1000", sbody,
                            strlen(sbody), 1, NULL, 1000, &sid) == XKSM_OK);
    CHECK(sid == 1);

    int64_t m1 = 0, m2 = 0, m3 = 0, dup = 0;
    const char *t1 = "build libxksm.so with sm_86 on the 3090 Ti";
    const char *t2 = "run ctest after every build under ThreadSanitizer";
    const char *t3 = "secret deleted payload xyzzy_sentinel";
    CHECK(art_memory_add_ex(db, 0, "default", XKSM_CAT_SEMANTIC, XKSM_STATE_ACTIVE, t1, strlen(t1),
                            100, 100, 200, 0.8, 1, sid, 0, 10, &m1) == XKSM_OK);
    CHECK(art_memory_add_ex(db, 0, "default", XKSM_CAT_SEMANTIC, XKSM_STATE_ACTIVE, t1, strlen(t1),
                            100, 100, 200, 0.8, 1, sid, 0, 10, &dup) == XKSM_EXISTS);
    CHECK(dup == m1);
    CHECK(art_memory_add_ex(db, 0, "proj", XKSM_CAT_PROCEDURAL, XKSM_STATE_ACTIVE, t2, strlen(t2),
                            101, 101, 201, 0.5, 0, 0, 0, 0, &m2) == XKSM_OK);
    CHECK(art_memory_add_ex(db, 0, "default", XKSM_CAT_EPISODIC, XKSM_STATE_ACTIVE, t3, strlen(t3),
                            102, 102, XKSM_TIME_NONE, 0.5, 0, 0, 0, 0, &m3) == XKSM_OK);

    /* Verify SHA-256 and SHA3-512 on retrieved memory */
    xksm_memory gm;
    CHECK(art_memory_get(db, m1, &gm) == XKSM_OK);
    CHECK(strcmp(gm.text, t1) == 0 && strcmp(gm.ns, "default") == 0 && gm.pinned == 1);
    uint8_t exp256[32], exp3[64];
    xksm_sha256_digest(t1, strlen(t1), exp256);
    xksm_sha3_512_digest(t1, strlen(t1), exp3);
    CHECK(memcmp(gm.checksum, exp256, 32) == 0);
    CHECK(memcmp(gm.sha3_512, exp3, 64) == 0);
    xksm_memory_free(&gm);

    /* Physical secure-delete check: xyzzy_sentinel must be physically wiped from text.slab */
    CHECK(art_memory_delete(db, m3) == XKSM_OK);
    CHECK(art_memory_get(db, m3, &gm) == XKSM_ENOTFOUND);
    {
        char tpath[600];
        snprintf(tpath, sizeof tpath, "%s/text.slab", dir);
        FILE *f = fopen(tpath, "rb");
        CHECK(f != NULL);
        char buf[4096] = {0};
        size_t nr = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        int found_secret = 0;
        for (size_t i = 0; i + 14 <= nr; ++i)
            if (memcmp(buf + i, "xyzzy_sentinel", 14) == 0)
                found_secret = 1;
        CHECK(found_secret == 0);
    }

    /* Multi-model F16 vectors + parallel scan */
    float v1[128] = {0}, v2[128] = {0}, qv[128] = {0};
    v1[0] = 1.0f; v1[1] = 0.2f;
    v2[0] = 0.1f; v2[1] = 1.0f;
    qv[0] = 1.0f; qv[1] = 0.15f;
    CHECK(art_vec_put_f32(db, m1, v1, 128) == XKSM_OK);
    CHECK(art_vec_put_f32(db, m2, v2, 128) == XKSM_OK);
    CHECK(art_vec_put_f32_model(db, "alt-model", m2, v2, 128) == XKSM_OK);
    CHECK(art_vec_put_f32_model(db, "alt-model", m1, v1, 64) == XKSM_EINVAL); /* dim mismatch */

    xksm_pool *pool = xksm__pool_create(4);
    xksm_search_result sr;
    art_vec_filter vf = {.model = NULL, .limit = 5, .pool = pool};
    CHECK(art_vec_scan_f16(db, qv, 128, &vf, &sr) == XKSM_OK);
    CHECK(sr.count == 2 && sr.hits[0].id == m1 && sr.hits[1].id == m2 &&
          sr.hits[0].score > sr.hits[1].score);
    xksm_search_free(&sr);
    xksm__pool_destroy(pool);

    /* Zero-copy vocab.f16 */
    const char *vwords[2] = {"artichoke", "simd"};
    uint64_t vcounts[2] = {42, 17};
    float vvecs[2 * 4] = {1, 0, 0, 0, 0, 1, 0, 0};
    float vpc[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    art_vocab_meta vm = {.nwords = 2, .built_memories = 2, .total_count = 59, .dim = 4, .sif_a = 1e-3};
    CHECK(art_vocab_write(db, &vm, vpc, vwords, vcounts, vvecs) == XKSM_OK);
    uint32_t wid = 99;
    uint64_t wc = 0;
    float wv[4] = {0};
    CHECK(art_vocab_lookup(db, "simd", &wid, &wc, wv, 4) == 1);
    CHECK(wid == 1 && wc == 17 && fabsf(wv[1] - 1.0f) < 1e-3f);

    /* BM25 native inverted index (before AND after rebuild!) */
    xksm_search_opts so = {.match = XKSM_MATCH_ANY, .limit = 10};
    CHECK(art_lex_search(db, "libxksm.so", &so, 0, 0, 1, &sr) == XKSM_OK);
    CHECK(sr.count == 1 && sr.hits[0].id == m1);
    xksm_search_free(&sr);
    CHECK(art_lex_rebuild(db) == XKSM_OK);
    CHECK(art_lex_search(db, "Thread*", &so, 0, 0, 1, &sr) == XKSM_OK);
    CHECK(sr.count == 1 && sr.hits[0].id == m2 && sr.hits[0].snippet &&
          strstr(sr.hits[0].snippet, "[ThreadSanitizer]") != NULL);
    xksm_search_free(&sr);
    xksm_search_opts sraw = {.match = XKSM_MATCH_RAW, .limit = 10};
    CHECK(art_lex_search(db, "build NOT ThreadSanitizer", &sraw, 0, 0, 0, &sr) == XKSM_OK);
    CHECK(sr.count == 1 && sr.hits[0].id == m1);
    xksm_search_free(&sr);
    CHECK(art_lex_search(db, "build AND NOT", &sraw, 0, 0, 0, &sr) == XKSM_EINVAL);

    /* KV + Sessions */
    CHECK(art_kv_put(db, "k1", "val1", 4) == XKSM_OK);
    char kbuf[16] = {0};
    size_t klen = 0;
    CHECK(art_kv_get(db, "k1", kbuf, sizeof kbuf, &klen) == XKSM_OK && klen == 4 &&
          memcmp(kbuf, "val1", 4) == 0);
    CHECK(art_session_touch(db, "claude-code", "sess1", "/tmp", 1000) == XKSM_OK);
    CHECK(art_session_touch(db, "claude-code", "sess1", "/tmp", 2000) == XKSM_OK);
    xksm_session_info si;
    CHECK(art_session_get(db, "claude-code", "sess1", &si) == XKSM_OK && si.turns == 2);
    free(si.harness); free(si.id); free(si.cwd);

    /* Verify SHA-256 + SHA3-512 across full store */
    xksm_verify_report vr;
    CHECK(art_verify(db, NULL, &vr) == XKSM_OK);
    CHECK(vr.memories == 2 && vr.memory_bad == 0 && vr.sources == 1 && vr.source_bad == 0);

    /* 3. Backup .art archive + restore + verify */
    xksm_backup_report br;
    CHECK(art_backup_archive(db, arc, &br) == XKSM_OK);
    CHECK(br.bytes > 0 && art_file_is_archive(arc) == 1);
    CHECK(art_restore_archive(arc, dir2) == XKSM_OK);
    art_db *db2 = NULL;
    CHECK(art_open(dir2, 1, &db2) == XKSM_OK);
    CHECK(art_memory_count(db2, NULL) == 2);
    CHECK(art_verify(db2, NULL, &vr) == XKSM_OK && vr.memory_bad == 0 && vr.source_bad == 0);
    art_close(db2);

    /* 4. Torn superblock crash recovery: corrupt super.1 on disk, verify reopen falls back to super.0 */
    uint64_t gen_before = art_generation(db);
    art_close(db);
    {
        int bad_slot = (int)(gen_before & 1ull);
        char spath[600];
        snprintf(spath, sizeof spath, "%s/super.%d", dir, bad_slot);
        int fd = open(spath, O_WRONLY);
        CHECK(fd >= 0);
        uint8_t junk[64];
        memset(junk, 0xAA, sizeof junk);
        CHECK(pwrite(fd, junk, sizeof junk, 0) == (ssize_t)sizeof junk);
        close(fd);
    }
    CHECK(art_open(dir, 0, &db) == XKSM_OK);
    CHECK(art_generation(db) == gen_before - 1ull);
    CHECK(art_verify(db, NULL, &vr) == XKSM_OK && vr.memory_bad == 0);

    /* 5. Concurrent multi-threaded writes & reads */
    pthread_t th[4];
    conc_ctx ctx[4];
    for (int i = 0; i < 4; ++i) {
        ctx[i] = (conc_ctx){db, i, 0};
        CHECK(pthread_create(&th[i], NULL, conc_worker, &ctx[i]) == 0);
    }
    for (int i = 0; i < 4; ++i) {
        pthread_join(th[i], NULL);
        CHECK(ctx[i].fails == 0);
    }
    CHECK(art_verify(db, NULL, &vr) == XKSM_OK && vr.memory_bad == 0);
    art_close(db);

    /* 6. :memory: ephemeral store */
    CHECK(art_open(":memory:", 0, &db) == XKSM_OK);
    int64_t mid = 0;
    CHECK(art_memory_add_ex(db, 0, "default", XKSM_CAT_WORKING, XKSM_STATE_ACTIVE, "ephemeral", 9,
                            1, 1, XKSM_TIME_NONE, 0.5, 0, 0, 0, 0, &mid) == XKSM_OK && mid == 1);
    art_close(db);

    rm_tree(dir);
    unlink(arc);
    rm_tree(dir2);
    return test_report("artichoke");
}
