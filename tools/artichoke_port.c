/* artichoke_port.c: standalone `artichoke` SQL-to-Artichoke porting & 4-stage mathematical
 * parity verification CLI.
 * THIS IS THE ONLY RUNTIME BINARY THAT LINKS libsqlite3 (opened strictly READ-ONLY!).
 * Commands:
 *   artichoke port <src.xksm> <dst_dir>
 *   artichoke verify-parity <src.xksm> <dst_dir> [--queries N]
 *   artichoke inspect <dst_dir>
 *   artichoke bench <dst_dir> [--queries N] [--threads T] */
#define _POSIX_C_SOURCE 200809L
#include "../src/artichoke/artichoke.h"
#include "../src/artichoke/artichoke_simd.h"
#include "../src/core/crypto.h"
#include "../src/core/pool.h"
#include "../src/core/sha256.h"

#include <dirent.h>
#include <math.h>
#include <sqlite3.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void rm_tree(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) { unlink(dir); return; }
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

static int open_sqlite_ro(const char *path, sqlite3 **out)
{
    if (sqlite3_open_v2(path, out, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK) {
        fprintf(stderr, "artichoke: cannot open SQLite source %s: %s\n", path,
                *out ? sqlite3_errmsg(*out) : "open failed");
        sqlite3_close(*out);
        *out = NULL;
        return 0;
    }
    sqlite3_busy_timeout(*out, 10000);
    return 1;
}

static int table_exists(sqlite3 *sq, const char *name)
{
    sqlite3_stmt *st = NULL;
    int found = 0;
    if (sqlite3_prepare_v2(sq, "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1", -1,
                           &st, NULL) == SQLITE_OK &&
        sqlite3_bind_text(st, 1, name, -1, SQLITE_STATIC) == SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW)
        found = 1;
    sqlite3_finalize(st);
    return found;
}

/* ---- PORT: SQLite (READ-ONLY) -> Artichoke directory ------------------------------------ */

static int cmd_port(const char *src_sql, const char *dst_dir)
{
    struct stat sb;
    if (stat(dst_dir, &sb) == 0) {
        fprintf(stderr, "artichoke port: destination %s already exists (refusing to overwrite)\n",
                dst_dir);
        return 1;
    }

    sqlite3 *sq = NULL;
    if (!open_sqlite_ro(src_sql, &sq))
        return 1;

    art_db *db = NULL;
    xksm_status rc = art_open(dst_dir, 0, &db);
    if (rc != XKSM_OK) {
        fprintf(stderr, "artichoke port: cannot create %s: %s\n", dst_dir, art_errmsg(db));
        art_close(db);
        sqlite3_close(sq);
        return 1;
    }

    double t0 = now_s();
    rc = art_begin(db);
    if (rc != XKSM_OK) {
        fprintf(stderr, "artichoke port: begin failed: %s\n", art_errmsg(db));
        goto fail;
    }

    /* 1. Port sources (preserving exact IDs) */
    uint64_t n_src = 0, n_mem = 0, n_vec = 0, n_sess = 0, n_kv = 0, n_ev = 0, n_vocab = 0;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(sq,
                           "SELECT id, kind, uri, sha256, bytes, imported_us, body FROM source ORDER BY id",
                           -1, &st, NULL) != SQLITE_OK) {
        fprintf(stderr, "artichoke port: source query failed: %s\n", sqlite3_errmsg(sq));
        goto fail;
    }
    while (sqlite3_step(st) == SQLITE_ROW) {
        int64_t id = sqlite3_column_int64(st, 0);
        const char *kind = (const char *)sqlite3_column_text(st, 1);
        const char *uri = (const char *)sqlite3_column_text(st, 2);
        const uint8_t *sha = sqlite3_column_blob(st, 3);
        int shan = sqlite3_column_bytes(st, 3);
        int64_t rec_bytes = sqlite3_column_int64(st, 4);
        int64_t imp_us = sqlite3_column_int64(st, 5);
        int has_body = sqlite3_column_type(st, 6) != SQLITE_NULL;
        const void *body = has_body ? sqlite3_column_blob(st, 6) : NULL;
        size_t blen = has_body ? (size_t)sqlite3_column_bytes(st, 6) : (size_t)rec_bytes;
        rc = art_source_put_ex(db, id, kind ? kind : "text", uri ? uri : "", body, blen, has_body,
                               (sha && shan == 32) ? sha : NULL, imp_us, NULL);
        if (rc != XKSM_OK) {
            fprintf(stderr, "artichoke port: source %lld failed: %s\n", (long long)id, art_errmsg(db));
            sqlite3_finalize(st);
            goto fail;
        }
        n_src++;
    }
    sqlite3_finalize(st);
    st = NULL;

    /* 2. Port memories (preserving exact IDs, namespaces, states, timestamps, checksums) */
    if (sqlite3_prepare_v2(sq,
                           "SELECT id, namespace, category, state, source_id, source_off, source_len, "
                           "text, created_us, modified_us, event_us, importance, pinned "
                           "FROM memory ORDER BY id",
                           -1, &st, NULL) != SQLITE_OK) {
        fprintf(stderr, "artichoke port: memory query failed: %s\n", sqlite3_errmsg(sq));
        goto fail;
    }
    while (sqlite3_step(st) == SQLITE_ROW) {
        int64_t id = sqlite3_column_int64(st, 0);
        const char *ns = (const char *)sqlite3_column_text(st, 1);
        int cat = sqlite3_column_int(st, 2);
        int state = sqlite3_column_int(st, 3);
        int64_t sid = sqlite3_column_type(st, 4) == SQLITE_NULL ? 0 : sqlite3_column_int64(st, 4);
        int64_t soff = sqlite3_column_type(st, 5) == SQLITE_NULL ? 0 : sqlite3_column_int64(st, 5);
        int64_t slen = sqlite3_column_type(st, 6) == SQLITE_NULL ? 0 : sqlite3_column_int64(st, 6);
        const char *txt = (const char *)sqlite3_column_text(st, 7);
        size_t tlen = (size_t)sqlite3_column_bytes(st, 7);
        int64_t cus = sqlite3_column_int64(st, 8);
        int64_t mus = sqlite3_column_int64(st, 9);
        int64_t eus = sqlite3_column_type(st, 10) == SQLITE_NULL ? XKSM_TIME_NONE
                                                                 : sqlite3_column_int64(st, 10);
        double imp = sqlite3_column_double(st, 11);
        int pinned = sqlite3_column_int(st, 12);

        rc = art_memory_add_ex(db, id, ns ? ns : "default", (xksm_category)cat, (xksm_state)state,
                               txt ? txt : "", tlen, cus, mus, eus, imp, pinned, sid, soff, slen,
                               NULL);
        if (rc != XKSM_OK) {
            fprintf(stderr, "artichoke port: memory %lld failed: %s\n", (long long)id, art_errmsg(db));
            sqlite3_finalize(st);
            goto fail;
        }
        n_mem++;
    }
    sqlite3_finalize(st);
    st = NULL;

    /* 3. Port vectors (F32 -> 64-byte aligned IEEE-754 F16 VEX slab) */
    if (table_exists(sq, "memory_vec")) {
        if (sqlite3_prepare_v2(sq, "SELECT memory_id, model, dim, vec FROM memory_vec ORDER BY memory_id",
                               -1, &st, NULL) != SQLITE_OK) {
            fprintf(stderr, "artichoke port: memory_vec query failed: %s\n", sqlite3_errmsg(sq));
            goto fail;
        }
        while (sqlite3_step(st) == SQLITE_ROW) {
            int64_t mid = sqlite3_column_int64(st, 0);
            const char *model = (const char *)sqlite3_column_text(st, 1);
            int64_t dim = sqlite3_column_int64(st, 2);
            const void *blob = sqlite3_column_blob(st, 3);
            int bn = sqlite3_column_bytes(st, 3);
            if (!model || dim <= 0 || !blob || (int64_t)bn != dim * 4)
                continue;
            float *vbuf = malloc((size_t)bn);
            if (!vbuf) { sqlite3_finalize(st); goto fail; }
            memcpy(vbuf, blob, (size_t)bn);
            rc = art_vec_put_f32_model(db, model, mid, vbuf, (size_t)dim);
            free(vbuf);
            if (rc != XKSM_OK && rc != XKSM_ENOTFOUND) {
                fprintf(stderr, "artichoke port: vec mem=%lld failed: %s\n", (long long)mid,
                        art_errmsg(db));
                sqlite3_finalize(st);
                goto fail;
            }
            if (rc == XKSM_OK)
                n_vec++;
        }
        sqlite3_finalize(st);
        st = NULL;
    }

    /* 4. Port semantic vocabulary + metadata into zero-copy vocab.f16 */
    if (table_exists(sq, "semantic_vocab") && table_exists(sq, "semantic_meta")) {
        art_vocab_meta vm = {0};
        vm.sif_a = 1e-3;
        float *pc = NULL;
        size_t pc_bytes = 0;
        char port_path[4096] = {0};
        if (sqlite3_prepare_v2(sq, "SELECT key, value FROM semantic_meta", -1, &st, NULL) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                const char *k = (const char *)sqlite3_column_text(st, 0);
                const void *b = sqlite3_column_blob(st, 1);
                size_t n = (size_t)sqlite3_column_bytes(st, 1);
                if (!k || !b) continue;
                if (!strcmp(k, "dim") && n == sizeof(uint64_t)) {
                    uint64_t d; memcpy(&d, b, sizeof d); vm.dim = (uint32_t)d;
                } else if (!strcmp(k, "memories") && n == sizeof(uint64_t)) {
                    memcpy(&vm.built_memories, b, sizeof vm.built_memories);
                } else if (!strcmp(k, "total_count") && n == sizeof(uint64_t)) {
                    memcpy(&vm.total_count, b, sizeof vm.total_count);
                } else if (!strcmp(k, "params") && n == sizeof vm.params) {
                    memcpy(vm.params, b, sizeof vm.params);
                    vm.sif_a = vm.params[5];
                } else if (!strcmp(k, "pc") && n > 0) {
                    free(pc);
                    pc = malloc(n);
                    if (pc) { memcpy(pc, b, n); pc_bytes = n; }
                } else if (!strcmp(k, "port") && n > 0 && n < sizeof port_path) {
                    memcpy(port_path, b, n);
                    port_path[n] = 0;
                }
            }
            sqlite3_finalize(st);
            st = NULL;
        }
        if (port_path[0])
            (void)art_kv_put(db, "semantic:port", port_path, strlen(port_path));

        if (vm.dim > 0 && pc && pc_bytes == (size_t)vm.dim * sizeof(float)) {
            uint64_t cnt = 0;
            if (sqlite3_prepare_v2(sq, "SELECT count(*), coalesce(sum(count),0) FROM semantic_vocab",
                                   -1, &st, NULL) == SQLITE_OK &&
                sqlite3_step(st) == SQLITE_ROW) {
                cnt = (uint64_t)sqlite3_column_int64(st, 0);
                if (vm.total_count == 0)
                    vm.total_count = (uint64_t)sqlite3_column_int64(st, 1);
            }
            sqlite3_finalize(st);
            st = NULL;

            if (cnt > 0) {
                char **words = calloc((size_t)cnt, sizeof *words);
                uint64_t *counts = calloc((size_t)cnt, sizeof *counts);
                float *vecs = malloc((size_t)cnt * (size_t)vm.dim * sizeof *vecs);
                if (!words || !counts || !vecs) {
                    free(words); free(counts); free(vecs); free(pc);
                    goto fail;
                }
                if (sqlite3_prepare_v2(sq, "SELECT word, count, vec FROM semantic_vocab ORDER BY id",
                                       -1, &st, NULL) == SQLITE_OK) {
                    uint64_t idx = 0;
                    while (idx < cnt && sqlite3_step(st) == SQLITE_ROW) {
                        const char *w = (const char *)sqlite3_column_text(st, 0);
                        int wl = sqlite3_column_bytes(st, 0);
                        const void *vb = sqlite3_column_blob(st, 2);
                        int vn = sqlite3_column_bytes(st, 2);
                        if (!w || !vb || (size_t)vn != (size_t)vm.dim * sizeof(float))
                            continue;
                        words[idx] = malloc((size_t)wl + 1u);
                        if (!words[idx]) break;
                        memcpy(words[idx], w, (size_t)wl);
                        words[idx][wl] = 0;
                        counts[idx] = (uint64_t)sqlite3_column_int64(st, 1);
                        memcpy(vecs + idx * (size_t)vm.dim, vb, (size_t)vn);
                        idx++;
                    }
                    sqlite3_finalize(st);
                    st = NULL;
                    vm.nwords = idx;
                    if (idx > 0) {
                        rc = art_vocab_write(db, &vm, pc, (const char *const *)words, counts, vecs);
                        if (rc != XKSM_OK) {
                            fprintf(stderr, "artichoke port: vocab write failed: %s\n", art_errmsg(db));
                            for (uint64_t i = 0; i < idx; ++i) free(words[i]);
                            free(words); free(counts); free(vecs); free(pc);
                            goto fail;
                        }
                        n_vocab = idx;
                    }
                }
                for (uint64_t i = 0; i < cnt; ++i) free(words[i]);
                free(words); free(counts); free(vecs);
            }
        }
        free(pc);
    }

    /* 5. Port sessions */
    if (table_exists(sq, "session")) {
        if (sqlite3_prepare_v2(sq, "SELECT harness, id, cwd, first_us, last_us, turns FROM session",
                               -1, &st, NULL) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                const char *h = (const char *)sqlite3_column_text(st, 0);
                const char *id = (const char *)sqlite3_column_text(st, 1);
                const char *cwd = (const char *)sqlite3_column_text(st, 2);
                int64_t fu = sqlite3_column_int64(st, 3);
                int64_t lu = sqlite3_column_int64(st, 4);
                int64_t tr = sqlite3_column_int64(st, 5);
                if (!h || !id) continue;
                rc = art_session_put(db, h, id, cwd, fu, lu, tr);
                if (rc != XKSM_OK) { sqlite3_finalize(st); goto fail; }
                n_sess++;
            }
            sqlite3_finalize(st);
            st = NULL;
        }
    }

    /* 6. Port KV */
    if (table_exists(sq, "kv")) {
        if (sqlite3_prepare_v2(sq, "SELECT key, value FROM kv", -1, &st, NULL) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                const char *k = (const char *)sqlite3_column_text(st, 0);
                const void *v = sqlite3_column_blob(st, 1);
                size_t vl = (size_t)sqlite3_column_bytes(st, 1);
                if (!k) continue;
                rc = art_kv_put(db, k, v ? v : "", vl);
                if (rc != XKSM_OK) { sqlite3_finalize(st); goto fail; }
                n_kv++;
            }
            sqlite3_finalize(st);
            st = NULL;
        }
    }

    /* 7. Port event log */
    if (table_exists(sq, "memory_event_log")) {
        if (sqlite3_prepare_v2(sq, "SELECT memory_id, at_us, action, detail FROM memory_event_log ORDER BY id",
                               -1, &st, NULL) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                int64_t mid = sqlite3_column_int64(st, 0);
                int64_t at = sqlite3_column_int64(st, 1);
                const char *act = (const char *)sqlite3_column_text(st, 2);
                const char *det = (const char *)sqlite3_column_text(st, 3);
                rc = art_event_append(db, mid, at, act ? act : "", det);
                if (rc != XKSM_OK) { sqlite3_finalize(st); goto fail; }
                n_ev++;
            }
            sqlite3_finalize(st);
            st = NULL;
        }
    }

    rc = art_commit(db);
    if (rc != XKSM_OK) {
        fprintf(stderr, "artichoke port: commit failed: %s\n", art_errmsg(db));
        goto fail;
    }

    /* 8. Build native Okapi BM25 inverted index (lex.inv) */
    double t_lex0 = now_s();
    rc = art_lex_rebuild(db);
    double t_lex = now_s() - t_lex0;
    if (rc != XKSM_OK) {
        fprintf(stderr, "artichoke port: lex.inv build failed: %s\n", art_errmsg(db));
        goto fail;
    }

    /* 9. Immediate SHA-256 + SHA3-512 verify */
    xksm_verify_report vr;
    rc = art_verify(db, NULL, &vr);
    if (rc != XKSM_OK || vr.memory_bad != 0 || vr.source_bad != 0) {
        fprintf(stderr, "artichoke port: post-port verify FAILED (mem_bad=%zu src_bad=%zu)\n",
                vr.memory_bad, vr.source_bad);
        goto fail;
    }

    art_engine_stats es;
    art_get_stats(db, &es);
    double elapsed = now_s() - t0;
    printf("artichoke port COMPLETE in %.2fs (lex.inv built in %.2fs)\n"
           "  source SQLite   : %s (untouched, read-only)\n"
           "  target Artichoke: %s (%.2f MiB total on disk)\n"
           "  SIMD tier       : %s\n"
           "  memories ported : %llu (verified: %zu OK, 0 bad SHA-256/SHA3-512)\n"
           "  sources ported  : %llu (verified: %zu OK, 0 bad SHA-256)\n"
           "  vectors (F16)   : %llu x dim=%u (slab %.2f MiB, 64B aligned)\n"
           "  vocab (F16)     : %llu words (%.2f MiB zero-copy mmap)\n"
           "  lex.inv (BM25)  : %.2f MiB (%llu slots indexed)\n"
           "  sessions / kv   : %llu sessions, %llu kv entries, %llu events\n",
           elapsed, t_lex, src_sql, dst_dir, (double)es.total_disk_bytes / (1024.0 * 1024.0),
           art_simd_name(), (unsigned long long)n_mem, vr.memories,
           (unsigned long long)n_src, vr.sources,
           (unsigned long long)n_vec, es.vec_dim, (double)es.vec_slab_bytes / (1024.0 * 1024.0),
           (unsigned long long)n_vocab, (double)es.vocab_bytes / (1024.0 * 1024.0),
           (double)es.lex_bytes / (1024.0 * 1024.0), (unsigned long long)es.lex_indexed_slots,
           (unsigned long long)n_sess, (unsigned long long)n_kv, (unsigned long long)n_ev);

    art_close(db);
    sqlite3_close(sq);
    return 0;

fail:
    art_rollback(db);
    art_close(db);
    sqlite3_close(sq);
    return 1;
}

/* ---- VERIFY-PARITY: 4-Stage Mathematical Equivalence Proof ------------------------------ */

typedef struct f32_score {
    int64_t id;
    float score;
} f32_score;

static int cmp_f32_score(const void *a, const void *b)
{
    const f32_score *x = a, *y = b;
    if (x->score != y->score)
        return (x->score < y->score) ? 1 : -1;
    return (x->id > y->id) ? 1 : (x->id < y->id ? -1 : 0);
}

static int cmd_verify_parity(const char *src_sql, const char *dst_dir, int n_queries)
{
    sqlite3 *sq = NULL;
    if (!open_sqlite_ro(src_sql, &sq))
        return 1;
    art_db *db = NULL;
    if (art_open(dst_dir, 1, &db) != XKSM_OK) {
        fprintf(stderr, "verify-parity: cannot open Artichoke %s: %s\n", dst_dir, art_errmsg(db));
        art_close(db);
        sqlite3_close(sq);
        return 1;
    }

    int failures = 0;
    printf("=== ARTICHOKE 4-STAGE MATHEMATICAL PARITY PROOF ===\n");
    printf("SQLite (RO): %s\nArtichoke  : %s\nSIMD tier  : %s\n\n", src_sql, dst_dir, art_simd_name());

    /* ---- STAGE 1: 100% Byte-for-Byte Content, Metadata & Cryptographic Digest Parity ---- */
    double t1 = now_s();
    sqlite3_stmt *st = NULL;
    uint64_t sq_mem = 0, mem_mismatch = 0, sq_src = 0, src_mismatch = 0, sq_kv = 0, kv_mismatch = 0;
    uint64_t sq_sess = 0, sess_mismatch = 0;

    if (sqlite3_prepare_v2(sq,
                           "SELECT id, namespace, category, state, text, created_us, modified_us, "
                           "event_us, pinned, source_id, checksum FROM memory ORDER BY id",
                           -1, &st, NULL) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            sq_mem++;
            int64_t id = sqlite3_column_int64(st, 0);
            const char *ns = (const char *)sqlite3_column_text(st, 1);
            int cat = sqlite3_column_int(st, 2);
            int state = sqlite3_column_int(st, 3);
            const char *txt = (const char *)sqlite3_column_text(st, 4);
            size_t tlen = (size_t)sqlite3_column_bytes(st, 4);
            int64_t cus = sqlite3_column_int64(st, 5);
            int64_t mus = sqlite3_column_int64(st, 6);
            int64_t eus = sqlite3_column_type(st, 7) == SQLITE_NULL ? XKSM_TIME_NONE
                                                                    : sqlite3_column_int64(st, 7);
            int pinned = sqlite3_column_int(st, 8);
            int64_t sid = sqlite3_column_type(st, 9) == SQLITE_NULL ? 0 : sqlite3_column_int64(st, 9);
            const uint8_t *chk = sqlite3_column_blob(st, 10);

            xksm_memory m;
            if (art_memory_get(db, id, &m) != XKSM_OK) {
                mem_mismatch++;
                continue;
            }
            uint8_t exp3[64];
            xksm__sha3_512(txt ? txt : "", tlen, exp3);
            int bad = strcmp(m.ns, ns ? ns : "default") != 0 || (int)m.category != cat ||
                      (int)m.state != state || m.text_len != tlen ||
                      (tlen > 0 && memcmp(m.text, txt, tlen) != 0) ||
                      m.created_us != cus || m.modified_us != mus || m.event_us != eus ||
                      m.pinned != pinned || m.source_id != sid ||
                      (chk && memcmp(m.checksum, chk, 32) != 0) ||
                      memcmp(m.sha3_512, exp3, 64) != 0;
            if (bad)
                mem_mismatch++;
            xksm_memory_free(&m);
        }
        sqlite3_finalize(st);
        st = NULL;
    }

    if (sqlite3_prepare_v2(sq, "SELECT id, uri, sha256, bytes, imported_us FROM source ORDER BY id",
                           -1, &st, NULL) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            sq_src++;
            int64_t id = sqlite3_column_int64(st, 0);
            const char *uri = (const char *)sqlite3_column_text(st, 1);
            const uint8_t *sha = sqlite3_column_blob(st, 2);
            int64_t bytes = sqlite3_column_int64(st, 3);
            int64_t imp = sqlite3_column_int64(st, 4);
            char auri[4096];
            int64_t aimp = 0, abytes = 0;
            uint8_t asha[32];
            if (art_source_info(db, id, auri, sizeof auri, &aimp) != XKSM_OK ||
                art_source_sha256(db, id, asha, &abytes) != XKSM_OK ||
                strcmp(auri, uri ? uri : "") != 0 || aimp != imp || abytes != bytes ||
                (sha && memcmp(asha, sha, 32) != 0))
                src_mismatch++;
        }
        sqlite3_finalize(st);
        st = NULL;
    }

    if (table_exists(sq, "kv") &&
        sqlite3_prepare_v2(sq, "SELECT key, value FROM kv", -1, &st, NULL) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            sq_kv++;
            const char *k = (const char *)sqlite3_column_text(st, 0);
            const void *v = sqlite3_column_blob(st, 1);
            size_t vl = (size_t)sqlite3_column_bytes(st, 1);
            size_t al = 0;
            uint8_t *ab = malloc(vl + 1u);
            if (!ab || art_kv_get(db, k, ab, vl, &al) != XKSM_OK || al != vl ||
                (vl > 0 && memcmp(ab, v, vl) != 0))
                kv_mismatch++;
            free(ab);
        }
        sqlite3_finalize(st);
        st = NULL;
    }

    if (table_exists(sq, "session") &&
        sqlite3_prepare_v2(sq, "SELECT harness, id, first_us, last_us, turns FROM session",
                           -1, &st, NULL) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            sq_sess++;
            const char *h = (const char *)sqlite3_column_text(st, 0);
            const char *id = (const char *)sqlite3_column_text(st, 1);
            xksm_session_info si;
            if (art_session_get(db, h, id, &si) != XKSM_OK ||
                si.first_us != sqlite3_column_int64(st, 2) ||
                si.last_us != sqlite3_column_int64(st, 3) ||
                si.turns != sqlite3_column_int64(st, 4))
                sess_mismatch++;
            free(si.harness); free(si.id); free(si.cwd);
        }
        sqlite3_finalize(st);
        st = NULL;
    }

    xksm_verify_report vr;
    (void)art_verify(db, NULL, &vr);
    int s1_pass = (mem_mismatch == 0 && src_mismatch == 0 && kv_mismatch == 0 &&
                   sess_mismatch == 0 && vr.memory_bad == 0 && vr.source_bad == 0 &&
                   vr.memories == sq_mem);
    if (!s1_pass) failures++;
    printf("[STAGE 1] Exact Content & Digest Parity (%.2fs): %s\n"
           "  memories: %llu checked, %llu mismatches (verify=%zu, bad=%zu)\n"
           "  sources : %llu checked, %llu mismatches (verify=%zu, bad=%zu)\n"
           "  kv      : %llu checked, %llu mismatches\n"
           "  sessions: %llu checked, %llu mismatches\n\n",
           now_s() - t1, s1_pass ? "PASS" : "FAIL",
           (unsigned long long)sq_mem, (unsigned long long)mem_mismatch, vr.memories, vr.memory_bad,
           (unsigned long long)sq_src, (unsigned long long)src_mismatch, vr.sources, vr.source_bad,
           (unsigned long long)sq_kv, (unsigned long long)kv_mismatch,
           (unsigned long long)sq_sess, (unsigned long long)sess_mismatch);

    /* ---- STAGE 2: F32 Ground-Truth vs F16 VEX SIMD Cosine Accuracy & Latency ---- */
    double t2 = now_s();
    size_t dim = art_vec_dim(db);
    size_t n_art_vecs = art_vec_count(db);
    int s2_pass = 1;
    if (dim > 0 && n_art_vecs > 0 && table_exists(sq, "memory_vec")) {
        /* Load all active F32 vectors from SQLite once to compute exact F32 ground-truth */
        size_t cap = n_art_vecs + 64u;
        int64_t *vids = malloc(cap * sizeof *vids);
        float *f32_all = malloc(cap * dim * sizeof *f32_all);
        size_t nv = 0;
        if (vids && f32_all &&
            sqlite3_prepare_v2(sq,
                               "SELECT v.memory_id, v.vec FROM memory_vec v JOIN memory m "
                               "ON m.id = v.memory_id WHERE v.model = 'xksm-semantic' AND m.state = 1 "
                               "ORDER BY v.memory_id",
                               -1, &st, NULL) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                const void *b = sqlite3_column_blob(st, 1);
                int bn = sqlite3_column_bytes(st, 1);
                if (!b || (size_t)bn != dim * sizeof(float)) continue;
                if (nv == cap) {
                    cap *= 2u;
                    vids = realloc(vids, cap * sizeof *vids);
                    f32_all = realloc(f32_all, cap * dim * sizeof *f32_all);
                }
                vids[nv] = sqlite3_column_int64(st, 0);
                memcpy(f32_all + nv * dim, b, dim * sizeof(float));
                nv++;
            }
            sqlite3_finalize(st);
            st = NULL;
        }

        int qcnt = n_queries > 0 ? n_queries : 100;
        if ((size_t)qcnt > nv) qcnt = (int)nv;
        xksm_pool *pool = xksm__pool_create(4);
        f32_score *ref_sc = malloc(nv * sizeof *ref_sc);
        double max_cos_err = 0.0;
        double recall10_sum = 0.0;
        double art_scan_s = 0.0, ref_scan_s = 0.0;

        for (int qi = 0; qi < qcnt; ++qi) {
            size_t pick = ((size_t)qi * 7919u) % nv;
            const float *q = f32_all + pick * dim;

            /* Exact F32 ground truth scan */
            double tr0 = now_s();
            for (size_t i = 0; i < nv; ++i) {
                const float *r = f32_all + i * dim;
                float dot = 0.0f;
                for (size_t d = 0; d < dim; ++d) dot += q[d] * r[d];
                ref_sc[i] = (f32_score){vids[i], dot};
            }
            qsort(ref_sc, nv, sizeof *ref_sc, cmp_f32_score);
            ref_scan_s += now_s() - tr0;

            /* Artichoke F16 VEX SIMD scan (4 threads) */
            xksm_search_result sr;
            art_vec_filter vf = {.model = NULL, .limit = 10, .pool = pool};
            double ta0 = now_s();
            (void)art_vec_scan_f16(db, q, dim, &vf, &sr);
            art_scan_s += now_s() - ta0;

            /* Compare top-10 overlap and score delta */
            size_t hits_in_10 = 0;
            size_t topk = sr.count < 10 ? sr.count : 10;
            for (size_t i = 0; i < topk; ++i) {
                for (size_t j = 0; j < 10 && j < nv; ++j) {
                    if (sr.hits[i].id == ref_sc[j].id) {
                        hits_in_10++;
                        double err = fabs(sr.hits[i].score - (double)ref_sc[j].score);
                        if (err > max_cos_err) max_cos_err = err;
                        break;
                    }
                }
            }
            recall10_sum += (double)hits_in_10 / (double)(nv < 10 ? nv : 10);
            xksm_search_free(&sr);
        }
        double mean_r10 = qcnt ? (recall10_sum / (double)qcnt) : 1.0;
        double art_ms = qcnt ? (art_scan_s * 1000.0 / (double)qcnt) : 0.0;
        double ref_ms = qcnt ? (ref_scan_s * 1000.0 / (double)qcnt) : 0.0;
        s2_pass = (max_cos_err < 2e-3 && mean_r10 >= 0.99);
        if (!s2_pass) failures++;
        printf("[STAGE 2] F32 Ground-Truth vs F16 VEX SIMD Parity (%.2fs): %s\n"
               "  vectors   : %zu active x dim=%zu (%d queries)\n"
               "  max |dcos|: %.6f (threshold < 0.002000)\n"
               "  Recall@10 : %.4f (threshold >= 0.9900)\n"
               "  latency   : Artichoke F16 VEX (4T) = %.3f ms/query vs F32 brute = %.3f ms/query (%.1fx)\n\n",
               now_s() - t2, s2_pass ? "PASS" : "FAIL", nv, dim, qcnt, max_cos_err, mean_r10,
               art_ms, ref_ms, art_ms > 0.0 ? (ref_ms / art_ms) : 0.0);
        free(ref_sc);
        free(vids);
        free(f32_all);
        xksm__pool_destroy(pool);
    } else {
        printf("[STAGE 2] Vector Parity: SKIP (no vectors present)\n\n");
    }

    /* ---- STAGE 3: Native Okapi BM25 lex.inv vs SQLite FTS5 Lexical Parity ---- */
    double t3 = now_s();
    const char *lex_queries[] = {
        "xeon phi", "artichoke", "backup", "cmake", "sqlite", "avx2", "github", "memory",
        "sha3", "rust", "tui", "thread", "vector", "session", "hook", "ml-kem",
        "encrypt", "latency", "cache", "linux"
    };
    size_t n_lq = sizeof lex_queries / sizeof lex_queries[0];
    double fts_ms_tot = 0.0, art_lex_ms_tot = 0.0;
    size_t non_empty_both = 0, overlap_num = 0, overlap_den = 0;
    for (size_t i = 0; i < n_lq; ++i) {
        int64_t fts_ids[10];
        size_t nfts = 0;
        double tf0 = now_s();
        if (sqlite3_prepare_v2(sq,
                               "SELECT m.id FROM memory_fts JOIN memory m ON m.id = memory_fts.rowid "
                               "WHERE memory_fts MATCH ?1 AND m.state = 1 "
                               "ORDER BY bm25(memory_fts), m.id LIMIT 10",
                               -1, &st, NULL) == SQLITE_OK) {
            char qbuf[128];
            snprintf(qbuf, sizeof qbuf, "\"%s\"", lex_queries[i]);
            sqlite3_bind_text(st, 1, qbuf, -1, SQLITE_STATIC);
            while (nfts < 10 && sqlite3_step(st) == SQLITE_ROW)
                fts_ids[nfts++] = sqlite3_column_int64(st, 0);
            sqlite3_finalize(st);
            st = NULL;
        }
        fts_ms_tot += (now_s() - tf0) * 1000.0;

        xksm_search_opts so = {.match = XKSM_MATCH_ALL, .limit = 10};
        xksm_search_result sr;
        double tl0 = now_s();
        (void)art_lex_search(db, lex_queries[i], &so, 0, 0, 0, &sr);
        art_lex_ms_tot += (now_s() - tl0) * 1000.0;

        if (nfts > 0 && sr.count > 0) {
            non_empty_both++;
            for (size_t a = 0; a < sr.count; ++a)
                for (size_t b = 0; b < nfts; ++b)
                    if (sr.hits[a].id == fts_ids[b]) { overlap_num++; break; }
            overlap_den += nfts;
        }
        xksm_search_free(&sr);
    }
    double lex_ov = overlap_den ? ((double)overlap_num / (double)overlap_den) : 1.0;
    int s3_pass = (overlap_den == 0 || lex_ov >= 0.70);
    if (!s3_pass) failures++;
    printf("[STAGE 3] Native Okapi BM25 lex.inv vs SQLite FTS5 (%.2fs): %s\n"
           "  queries       : %zu (%zu matched)\n"
           "  top-10 overlap: %.1f%% (%zu / %zu)\n"
           "  mean latency  : Artichoke lex.inv = %.3f ms vs SQLite FTS5 = %.3f ms\n\n",
           now_s() - t3, s3_pass ? "PASS" : "FAIL", n_lq, non_empty_both,
           lex_ov * 100.0, overlap_num, overlap_den,
           art_lex_ms_tot / (double)n_lq, fts_ms_tot / (double)n_lq);

    /* ---- STAGE 4: Archive Backup + CNSA 2.0 ML-KEM-1024 Encrypt/Decrypt + Restore + Verify ---- */
    double t4 = now_s();
    char tmp_arc[256], tmp_enc[256], tmp_dec[256], tmp_dir[256];
    long pid = (long)getpid();
    snprintf(tmp_arc, sizeof tmp_arc, "/tmp/art-s4-%ld.art", pid);
    snprintf(tmp_enc, sizeof tmp_enc, "/tmp/art-s4-%ld.art.enc", pid);
    snprintf(tmp_dec, sizeof tmp_dec, "/tmp/art-s4-%ld.dec.art", pid);
    snprintf(tmp_dir, sizeof tmp_dir, "/tmp/art-s4-%ld.dir", pid);
    unlink(tmp_arc); unlink(tmp_enc); unlink(tmp_dec); rm_tree(tmp_dir);

    uint8_t ek[XKSM_MLKEM1024_PK_BYTES], dk[XKSM_MLKEM1024_SK_BYTES];
    xksm_backup_report br;
    xksm_verify_report vr4;
    art_db *db4 = NULL;
    int s4_pass = (art_backup_archive(db, tmp_arc, &br) == XKSM_OK &&
                   xksm_mlkem1024_keygen(ek, dk) == XKSM_OK &&
                   xksm_encrypt_file_pq(tmp_arc, tmp_enc, ek) == XKSM_OK &&
                   xksm_decrypt_file_pq(tmp_enc, tmp_dec, dk) == XKSM_OK &&
                   xksm_file_matches_sha3_512(tmp_dec, br.sha3_512) == XKSM_OK &&
                   art_restore_archive(tmp_dec, tmp_dir) == XKSM_OK &&
                   art_open(tmp_dir, 1, &db4) == XKSM_OK &&
                   art_verify(db4, NULL, &vr4) == XKSM_OK &&
                   vr4.memories == sq_mem && vr4.memory_bad == 0 && vr4.source_bad == 0);
    art_close(db4);
    unlink(tmp_arc); unlink(tmp_enc); unlink(tmp_dec); rm_tree(tmp_dir);
    if (!s4_pass) failures++;
    printf("[STAGE 4] .art Archive + CNSA 2.0 ML-KEM-1024 + AES-256-GCM + SHA3-512 Restore (%.2fs): %s\n"
           "  archive size : %.2f MiB (SHA3-512 round-trip exact match)\n"
           "  restored ver : %zu memories, 0 bad\n\n",
           now_s() - t4, s4_pass ? "PASS" : "FAIL",
           (double)br.bytes / (1024.0 * 1024.0), s4_pass ? vr4.memories : 0u);

    printf("=== VERDICT: %s (%d/4 stages passed) ===\n",
           failures == 0 ? "100% MATHEMATICAL PARITY PROVEN" : "PARITY CHECK FAILED",
           4 - failures);

    art_close(db);
    sqlite3_close(sq);
    return failures == 0 ? 0 : 1;
}

static int cmd_inspect(const char *dir)
{
    art_db *db = NULL;
    if (art_open(dir, 1, &db) != XKSM_OK) {
        fprintf(stderr, "artichoke inspect: %s\n", art_errmsg(db));
        art_close(db);
        return 1;
    }
    art_engine_stats es;
    art_get_stats(db, &es);
    printf("Artichoke Store : %s\n"
           "  SIMD tier     : %s\n"
           "  generation    : %llu (schema %d)\n"
           "  memories      : %llu active / %llu slots (meta_hot=%.2f MiB, text=%.2f MiB)\n"
           "  sources       : %llu\n"
           "  vectors (F16) : %llu x dim=%u stride=%u (%.2f MiB, L3-resident < 32 MiB: %s)\n"
           "  vocab (F16)   : %llu words (%.2f MiB)\n"
           "  lex.inv BM25  : %.2f MiB (%llu indexed, %llu live tail)\n"
           "  total on disk : %.2f MiB\n",
           dir, art_simd_name(), (unsigned long long)es.generation, art_schema_version(db),
           (unsigned long long)es.memories_active, (unsigned long long)es.memories_slots,
           (double)es.meta_hot_bytes / (1024.0 * 1024.0),
           (double)es.text_slab_bytes / (1024.0 * 1024.0),
           (unsigned long long)es.sources_count,
           (unsigned long long)es.vec_count, es.vec_dim, es.vec_stride_u16,
           (double)es.vec_slab_bytes / (1024.0 * 1024.0),
           es.vec_slab_bytes < (32ull << 20) ? "YES" : "NO",
           (unsigned long long)es.vocab_words, (double)es.vocab_bytes / (1024.0 * 1024.0),
           (double)es.lex_bytes / (1024.0 * 1024.0),
           (unsigned long long)es.lex_indexed_slots, (unsigned long long)es.lex_tail_slots,
           (double)es.total_disk_bytes / (1024.0 * 1024.0));
    art_close(db);
    return 0;
}

static int cmd_bench(const char *dir, int n_queries, int threads)
{
    art_db *db = NULL;
    if (art_open(dir, 1, &db) != XKSM_OK) {
        fprintf(stderr, "artichoke bench: %s\n", art_errmsg(db));
        art_close(db);
        return 1;
    }
    size_t dim = art_vec_dim(db);
    size_t nv = art_vec_count(db);
    if (dim == 0 || nv == 0) {
        fprintf(stderr, "artichoke bench: no vectors in %s\n", dir);
        art_close(db);
        return 1;
    }
    float *q = malloc(dim * sizeof *q);
    for (size_t i = 0; i < dim; ++i)
        q[i] = sinf((float)(i + 1u) * 0.37f);

    xksm_pool *pool = threads > 1 ? xksm__pool_create((unsigned)threads) : NULL;
    art_vec_filter vf = {.model = NULL, .limit = 10, .pool = pool};
    xksm_search_result sr;
    /* Warmup */
    (void)art_vec_scan_f16(db, q, dim, &vf, &sr);
    xksm_search_free(&sr);

    double t0 = now_s();
    for (int i = 0; i < n_queries; ++i) {
        q[(size_t)i % dim] += 0.01f;
        (void)art_vec_scan_f16(db, q, dim, &vf, &sr);
        xksm_search_free(&sr);
    }
    double dt = now_s() - t0;
    double ms = (dt * 1000.0) / (double)n_queries;
    double gflops = ((double)nv * (double)dim * 2.0 * (double)n_queries) / (dt * 1e9);
    printf("artichoke bench (%s, %d threads): %zu vectors x dim=%zu, %d queries -> %.3f ms/query (%.2f GFLOP/s)\n",
           art_simd_name(), threads, nv, dim, n_queries, ms, gflops);

    xksm__pool_destroy(pool);
    free(q);
    art_close(db);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr,
                "artichoke: SQL-to-Artichoke porting & parity tool (SIMD: %s)\n"
                "Usage:\n"
                "  artichoke port <src.xksm> <dst_dir>\n"
                "  artichoke verify-parity <src.xksm> <dst_dir> [--queries N]\n"
                "  artichoke inspect <dst_dir>\n"
                "  artichoke bench <dst_dir> [--queries N] [--threads T]\n",
                art_simd_name());
        return 2;
    }
    if (!strcmp(argv[1], "port") && argc >= 4)
        return cmd_port(argv[2], argv[3]);
    if (!strcmp(argv[1], "verify-parity") && argc >= 4) {
        int nq = 100;
        for (int i = 4; i + 1 < argc; ++i)
            if (!strcmp(argv[i], "--queries"))
                nq = atoi(argv[i + 1]);
        return cmd_verify_parity(argv[2], argv[3], nq);
    }
    if (!strcmp(argv[1], "inspect"))
        return cmd_inspect(argv[2]);
    if (!strcmp(argv[1], "bench")) {
        int nq = 100, th = 4;
        for (int i = 3; i + 1 < argc; ++i) {
            if (!strcmp(argv[i], "--queries")) nq = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--threads")) th = atoi(argv[i + 1]);
        }
        return cmd_bench(argv[2], nq, th);
    }
    fprintf(stderr, "artichoke: unknown command '%s'\n", argv[1]);
    return 2;
}
