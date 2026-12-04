/* backup.c: live-safe atomic backup (VACUUM INTO with sqlite3_backup fallback) and
 * idempotent cross-store merge (xksm_merge_from). */
#define _POSIX_C_SOURCE 200809L
#include "crypto.h"
#include "internal.h"
#include "sha256.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int hash_file_with_size(const char *path, uint8_t out256[32], uint8_t out3_512[64],
                               uint64_t *bytes_out)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    uint8_t stack_buf[4096];
    uint8_t *heap_buf = malloc(1u << 16);
    uint8_t *buf = heap_buf ? heap_buf : stack_buf;
    size_t cap = heap_buf ? (1u << 16) : sizeof stack_buf;
    xksm_sha256 c;
    xksm_sha3_ctx c3;
    xksm__sha256_init(&c);
    xksm__sha3_init(&c3, 72, 0x06u);
    uint64_t total = 0;
    size_t n;
    while ((n = fread(buf, 1, cap, f)) > 0) {
        xksm__sha256_update(&c, buf, n);
        xksm__sha3_update(&c3, buf, n);
        total += n;
    }
    int ok = !ferror(f);
    fclose(f);
    free(heap_buf);
    xksm__sha256_final(&c, out256);
    xksm__sha3_final(&c3, out3_512, 64);
    if (bytes_out)
        *bytes_out = total;
    return ok;
}

static int backup_via_sqlite_api(sqlite3 *src, const char *dest_path)
{
    char tmp[4200];
    int fd = xksm__open_temp(dest_path, tmp, sizeof tmp);
    if (fd < 0)
        return 0;
    close(fd);
    sqlite3 *dst = NULL;
    if (sqlite3_open_v2(tmp, &dst, SQLITE_OPEN_READWRITE, NULL) != SQLITE_OK) {
        sqlite3_close(dst);
        unlink(tmp);
        return 0;
    }
    sqlite3_backup *bk = sqlite3_backup_init(dst, "main", src, "main");
    if (!bk) {
        sqlite3_close(dst);
        unlink(tmp);
        return 0;
    }
    int rc = sqlite3_backup_step(bk, -1);
    int frc = sqlite3_backup_finish(bk);
    sqlite3_close(dst);
    if (rc != SQLITE_DONE || frc != SQLITE_OK) {
        unlink(tmp);
        return 0;
    }
    (void)chmod(tmp, 0600);
    if (rename(tmp, dest_path) != 0) {
        unlink(tmp);
        return 0;
    }
    return 1;
}

xksm_status xksm_backup(xksm *x, const char *dest_path, xksm_backup_report *report)
{
    if (!x || !dest_path || !*dest_path)
        return x ? xksm__fail(x, XKSM_EINVAL, "backup: bad argument") : XKSM_EINVAL;
    if (report)
        memset(report, 0, sizeof *report);
    struct stat sb;
    if (lstat(dest_path, &sb) == 0)
        return xksm__fail(x, XKSM_EXISTS, "backup: destination %s already exists", dest_path);

    double t0 = xksm__now_s();
    /* Try live-safe VACUUM INTO first (WAL-free, defragmented snapshot). */
    sqlite3_stmt *st = NULL;
    int ok = sqlite3_prepare_v2(x->db, "VACUUM INTO ?1", -1, &st, NULL) == SQLITE_OK &&
             sqlite3_bind_text(st, 1, dest_path, -1, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_step(st) == SQLITE_DONE;
    sqlite3_finalize(st);
    if (!ok) {
        unlink(dest_path);
        ok = backup_via_sqlite_api(x->db, dest_path);
    }
    if (!ok)
        return xksm__fail(x, XKSM_EIO, "backup to %s failed: %s", dest_path, sqlite3_errmsg(x->db));
    if (chmod(dest_path, 0600) != 0) {
        unlink(dest_path);
        return xksm__fail(x, XKSM_EIO, "backup chmod 0600 %s: %s", dest_path, strerror(errno));
    }

    uint8_t sha[32], sha3[64];
    uint64_t bytes = 0;
    if (!hash_file_with_size(dest_path, sha, sha3, &bytes)) {
        unlink(dest_path);
        return xksm__fail(x, XKSM_EIO, "backup hash %s failed", dest_path);
    }
    if (report) {
        report->bytes = bytes;
        memcpy(report->sha256, sha, 32);
        memcpy(report->sha3_512, sha3, 64);
        report->seconds = xksm__now_s() - t0;
    }
    return XKSM_OK;
}

typedef struct id_map_entry {
    xksm_id src;
    xksm_id dst;
} id_map_entry;

typedef struct id_map {
    id_map_entry *v;
    size_t n, cap;
} id_map;

static int id_map_push(id_map *m, xksm_id src, xksm_id dst)
{
    if (m->n == m->cap) {
        size_t nc = m->cap ? 2 * m->cap : 256;
        id_map_entry *nv = realloc(m->v, nc * sizeof *nv);
        if (!nv)
            return 0;
        m->v = nv;
        m->cap = nc;
    }
    m->v[m->n++] = (id_map_entry){src, dst};
    return 1;
}

static int id_map_cmp(const void *a, const void *b)
{
    const id_map_entry *x = a, *y = b;
    return (x->src > y->src) - (x->src < y->src);
}

static xksm_id id_map_find(const id_map *m, xksm_id src)
{
    size_t lo = 0, hi = m->n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (m->v[mid].src == src)
            return m->v[mid].dst;
        if (m->v[mid].src < src)
            lo = mid + 1;
        else
            hi = mid;
    }
    return 0;
}

static int src_user_version(sqlite3 *db)
{
    sqlite3_stmt *st = NULL;
    int v = -1;
    if (sqlite3_prepare_v2(db, "PRAGMA user_version", -1, &st, NULL) == SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW)
        v = sqlite3_column_int(st, 0);
    sqlite3_finalize(st);
    return v;
}

xksm_status xksm_merge_from(xksm *x, const char *src_path, size_t *added, size_t *skipped)
{
    if (added)
        *added = 0;
    if (skipped)
        *skipped = 0;
    if (!x || !src_path || !*src_path)
        return x ? xksm__fail(x, XKSM_EINVAL, "merge: bad argument") : XKSM_EINVAL;

    sqlite3 *src = NULL;
    if (sqlite3_open_v2(src_path, &src, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK) {
        xksm_status s = xksm__fail(x, XKSM_EIO, "merge open %s: %s", src_path,
                                   src ? sqlite3_errmsg(src) : "open failed");
        sqlite3_close(src);
        return s;
    }
    sqlite3_busy_timeout(src, 10000);
    int sv = src_user_version(src);
    if (sv < 1 || sv > XKSM_SCHEMA_VERSION) {
        sqlite3_close(src);
        return xksm__fail(x, sv > XKSM_SCHEMA_VERSION ? XKSM_ESCHEMA : XKSM_EINVAL,
                          "merge %s: unsupported schema version %d", src_path, sv);
    }

    if (sqlite3_exec(x->db, "BEGIN IMMEDIATE", NULL, NULL, NULL) != SQLITE_OK) {
        sqlite3_close(src);
        return xksm__fail(x, XKSM_EIO, "merge begin: %s", sqlite3_errmsg(x->db));
    }

    xksm_status rc = XKSM_OK;
    id_map smap = {0}, mmap_ids = {0};
    sqlite3_stmt *q = NULL, *find_s = NULL, *ins_s = NULL;
    sqlite3_stmt *find_m = NULL, *ins_m = NULL, *log_m = NULL;
    sqlite3_stmt *ins_sess = NULL, *find_dim = NULL, *ins_vec = NULL;
    size_t n_added = 0, n_skipped = 0, n_vecs = 0;
    int64_t now = xksm__now_us();

    /* 1. Merge sources (dedup by sha256) */
    if (sqlite3_prepare_v2(src, "SELECT id, kind, uri, sha256, bytes, imported_us, body FROM source ORDER BY id",
                           -1, &q, NULL) != SQLITE_OK ||
        sqlite3_prepare_v2(x->db, "SELECT id FROM source WHERE sha256 = ?1", -1, &find_s, NULL) != SQLITE_OK ||
        sqlite3_prepare_v2(x->db,
                           "INSERT INTO source(kind, uri, sha256, bytes, imported_us, body) "
                           "VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                           -1, &ins_s, NULL) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "merge sources prep: %s", sqlite3_errmsg(x->db));
        goto fail;
    }
    int step;
    while ((step = sqlite3_step(q)) == SQLITE_ROW) {
        xksm_id old_id = sqlite3_column_int64(q, 0);
        const void *sha = sqlite3_column_blob(q, 3);
        int shan = sqlite3_column_bytes(q, 3);
        if (!sha || shan != 32)
            continue;
        sqlite3_reset(find_s);
        sqlite3_bind_blob(find_s, 1, sha, 32, SQLITE_STATIC);
        int fs = sqlite3_step(find_s);
        xksm_id new_id = 0;
        if (fs == SQLITE_ROW) {
            new_id = sqlite3_column_int64(find_s, 0);
        } else if (fs == SQLITE_DONE) {
            const char *kind = (const char *)sqlite3_column_text(q, 1);
            const char *uri = (const char *)sqlite3_column_text(q, 2);
            int64_t bytes = sqlite3_column_int64(q, 4);
            int64_t imp = sqlite3_column_int64(q, 5);
            int null_body = sqlite3_column_type(q, 6) == SQLITE_NULL;
            const void *body = null_body ? NULL : sqlite3_column_blob(q, 6);
            int blen = null_body ? 0 : sqlite3_column_bytes(q, 6);
            sqlite3_reset(ins_s);
            if (sqlite3_bind_text(ins_s, 1, kind ? kind : "text", -1, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_text(ins_s, 2, uri ? uri : "", -1, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_blob(ins_s, 3, sha, 32, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_int64(ins_s, 4, bytes) != SQLITE_OK ||
                sqlite3_bind_int64(ins_s, 5, imp) != SQLITE_OK ||
                (null_body ? sqlite3_bind_null(ins_s, 6)
                           : sqlite3_bind_blob64(ins_s, 6, body ? body : "", (sqlite3_uint64)blen,
                                                 SQLITE_STATIC)) != SQLITE_OK ||
                sqlite3_step(ins_s) != SQLITE_DONE) {
                rc = xksm__fail(x, XKSM_EIO, "merge source insert: %s", sqlite3_errmsg(x->db));
                goto fail;
            }
            new_id = sqlite3_last_insert_rowid(x->db);
        } else {
            rc = xksm__fail(x, XKSM_EIO, "merge source find: %s", sqlite3_errmsg(x->db));
            goto fail;
        }
        if (!id_map_push(&smap, old_id, new_id)) {
            rc = XKSM_ENOMEM;
            goto fail;
        }
    }
    if (step != SQLITE_DONE) {
        rc = xksm__fail(x, XKSM_EIO, "merge source scan: %s", sqlite3_errmsg(src));
        goto fail;
    }
    sqlite3_finalize(q);
    q = NULL;
    if (smap.n > 1)
        qsort(smap.v, smap.n, sizeof *smap.v, id_map_cmp);

    /* 2. Merge active memories (dedup by namespace + checksum) */
    if (sqlite3_prepare_v2(src,
                           "SELECT id, namespace, category, source_id, source_off, source_len, "
                           "text, created_us, modified_us, event_us, importance, pinned, checksum "
                           "FROM memory WHERE state = 1 ORDER BY id",
                           -1, &q, NULL) != SQLITE_OK ||
        sqlite3_prepare_v2(x->db,
                           "SELECT id FROM memory WHERE namespace = ?1 AND checksum = ?2 LIMIT 1",
                           -1, &find_m, NULL) != SQLITE_OK ||
        sqlite3_prepare_v2(x->db,
                           "INSERT INTO memory(namespace, category, state, source_id, source_off, "
                           "source_len, text, created_us, modified_us, event_us, importance, "
                           "pinned, checksum, sha3_512) "
                           "VALUES (?1, ?2, 1, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                           -1, &ins_m, NULL) != SQLITE_OK ||
        sqlite3_prepare_v2(x->db,
                           "INSERT INTO memory_event_log(memory_id, at_us, action) "
                           "VALUES (?1, ?2, 'merge')",
                           -1, &log_m, NULL) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "merge memories prep: %s", sqlite3_errmsg(x->db));
        goto fail;
    }
    while ((step = sqlite3_step(q)) == SQLITE_ROW) {
        xksm_id old_id = sqlite3_column_int64(q, 0);
        const char *ns = (const char *)sqlite3_column_text(q, 1);
        int cat = sqlite3_column_int(q, 2);
        int has_src = sqlite3_column_type(q, 3) != SQLITE_NULL;
        xksm_id mapped_src = has_src ? id_map_find(&smap, sqlite3_column_int64(q, 3)) : 0;
        const char *text = (const char *)sqlite3_column_text(q, 6);
        int tlen = sqlite3_column_bytes(q, 6);
        const void *chk = sqlite3_column_blob(q, 12);
        int chkn = sqlite3_column_bytes(q, 12);
        if (!ns || !text || !chk || chkn != 32)
            continue;
        sqlite3_reset(find_m);
        sqlite3_bind_text(find_m, 1, ns, -1, SQLITE_STATIC);
        sqlite3_bind_blob(find_m, 2, chk, 32, SQLITE_STATIC);
        int fm = sqlite3_step(find_m);
        xksm_id new_id = 0;
        if (fm == SQLITE_ROW) {
            new_id = sqlite3_column_int64(find_m, 0);
            ++n_skipped;
        } else if (fm == SQLITE_DONE) {
            uint8_t s3[64];
            xksm__sha3_512(text, (size_t)tlen, s3);
            sqlite3_reset(ins_m);
            int ok = sqlite3_bind_text(ins_m, 1, ns, -1, SQLITE_STATIC) == SQLITE_OK &&
                     sqlite3_bind_int(ins_m, 2, cat) == SQLITE_OK &&
                     (mapped_src ? sqlite3_bind_int64(ins_m, 3, mapped_src)
                                 : sqlite3_bind_null(ins_m, 3)) == SQLITE_OK &&
                     (mapped_src && sqlite3_column_type(q, 4) != SQLITE_NULL
                          ? sqlite3_bind_int64(ins_m, 4, sqlite3_column_int64(q, 4))
                          : sqlite3_bind_null(ins_m, 4)) == SQLITE_OK &&
                     (mapped_src && sqlite3_column_type(q, 5) != SQLITE_NULL
                          ? sqlite3_bind_int64(ins_m, 5, sqlite3_column_int64(q, 5))
                          : sqlite3_bind_null(ins_m, 5)) == SQLITE_OK &&
                     sqlite3_bind_text64(ins_m, 6, text, (sqlite3_uint64)tlen, SQLITE_STATIC,
                                         SQLITE_UTF8) == SQLITE_OK &&
                     sqlite3_bind_int64(ins_m, 7, sqlite3_column_int64(q, 7)) == SQLITE_OK &&
                     sqlite3_bind_int64(ins_m, 8, sqlite3_column_int64(q, 8)) == SQLITE_OK &&
                     (sqlite3_column_type(q, 9) != SQLITE_NULL
                          ? sqlite3_bind_int64(ins_m, 9, sqlite3_column_int64(q, 9))
                          : sqlite3_bind_null(ins_m, 9)) == SQLITE_OK &&
                     sqlite3_bind_double(ins_m, 10, sqlite3_column_double(q, 10)) == SQLITE_OK &&
                     sqlite3_bind_int(ins_m, 11, sqlite3_column_int(q, 11)) == SQLITE_OK &&
                     sqlite3_bind_blob(ins_m, 12, chk, 32, SQLITE_STATIC) == SQLITE_OK &&
                     sqlite3_bind_blob(ins_m, 13, s3, 64, SQLITE_STATIC) == SQLITE_OK &&
                     sqlite3_step(ins_m) == SQLITE_DONE;
            if (!ok) {
                rc = xksm__fail(x, XKSM_EIO, "merge memory insert: %s", sqlite3_errmsg(x->db));
                goto fail;
            }
            new_id = sqlite3_last_insert_rowid(x->db);
            sqlite3_reset(log_m);
            sqlite3_bind_int64(log_m, 1, new_id);
            sqlite3_bind_int64(log_m, 2, now);
            if (sqlite3_step(log_m) != SQLITE_DONE) {
                rc = xksm__fail(x, XKSM_EIO, "merge memory log: %s", sqlite3_errmsg(x->db));
                goto fail;
            }
            ++n_added;
        } else {
            rc = xksm__fail(x, XKSM_EIO, "merge memory find: %s", sqlite3_errmsg(x->db));
            goto fail;
        }
        if (!id_map_push(&mmap_ids, old_id, new_id)) {
            rc = XKSM_ENOMEM;
            goto fail;
        }
    }
    if (step != SQLITE_DONE) {
        rc = xksm__fail(x, XKSM_EIO, "merge memory scan: %s", sqlite3_errmsg(src));
        goto fail;
    }
    sqlite3_finalize(q);
    q = NULL;
    if (mmap_ids.n > 1)
        qsort(mmap_ids.v, mmap_ids.n, sizeof *mmap_ids.v, id_map_cmp);

    /* 3. Merge sessions (schema >= 4) */
    if (sv >= 4) {
        if (sqlite3_prepare_v2(src, "SELECT harness, id, first_us, last_us, turns, cwd FROM session",
                               -1, &q, NULL) != SQLITE_OK ||
            sqlite3_prepare_v2(x->db,
                               "INSERT INTO session(harness, id, first_us, last_us, turns, cwd) "
                               "VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT(harness, id) DO UPDATE "
                               "SET first_us = min(first_us, excluded.first_us), "
                               "last_us = max(last_us, excluded.last_us), "
                               "turns = max(turns, excluded.turns), "
                               "cwd = coalesce(cwd, excluded.cwd)",
                               -1, &ins_sess, NULL) != SQLITE_OK) {
            rc = xksm__fail(x, XKSM_EIO, "merge sessions prep: %s", sqlite3_errmsg(x->db));
            goto fail;
        }
        while ((step = sqlite3_step(q)) == SQLITE_ROW) {
            const char *har = (const char *)sqlite3_column_text(q, 0);
            const char *sid = (const char *)sqlite3_column_text(q, 1);
            const char *cwd = (const char *)sqlite3_column_text(q, 5);
            if (!har || !sid)
                continue;
            sqlite3_reset(ins_sess);
            if (sqlite3_bind_text(ins_sess, 1, har, -1, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_text(ins_sess, 2, sid, -1, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_int64(ins_sess, 3, sqlite3_column_int64(q, 2)) != SQLITE_OK ||
                sqlite3_bind_int64(ins_sess, 4, sqlite3_column_int64(q, 3)) != SQLITE_OK ||
                sqlite3_bind_int64(ins_sess, 5, sqlite3_column_int64(q, 4)) != SQLITE_OK ||
                (cwd ? sqlite3_bind_text(ins_sess, 6, cwd, -1, SQLITE_STATIC)
                     : sqlite3_bind_null(ins_sess, 6)) != SQLITE_OK ||
                sqlite3_step(ins_sess) != SQLITE_DONE) {
                rc = xksm__fail(x, XKSM_EIO, "merge session insert: %s", sqlite3_errmsg(x->db));
                goto fail;
            }
        }
        if (step != SQLITE_DONE) {
            rc = xksm__fail(x, XKSM_EIO, "merge session scan: %s", sqlite3_errmsg(src));
            goto fail;
        }
        sqlite3_finalize(q);
        q = NULL;
    }

    /* 4. Merge compatible vectors (schema >= 2) */
    if (sv >= 2 && mmap_ids.n > 0) {
        if (sqlite3_prepare_v2(src,
                               "SELECT memory_id, model, dim, vec, code, scale FROM memory_vec",
                               -1, &q, NULL) != SQLITE_OK ||
            sqlite3_prepare_v2(x->db, "SELECT dim FROM memory_vec WHERE model = ?1 LIMIT 1", -1,
                               &find_dim, NULL) != SQLITE_OK ||
            sqlite3_prepare_v2(x->db,
                               "INSERT OR IGNORE INTO memory_vec(memory_id, model, dim, vec, code, scale) "
                               "VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                               -1, &ins_vec, NULL) != SQLITE_OK) {
            rc = xksm__fail(x, XKSM_EIO, "merge vectors prep: %s", sqlite3_errmsg(x->db));
            goto fail;
        }
        while ((step = sqlite3_step(q)) == SQLITE_ROW) {
            xksm_id dst_mid = id_map_find(&mmap_ids, sqlite3_column_int64(q, 0));
            if (!dst_mid)
                continue;
            const char *model = (const char *)sqlite3_column_text(q, 1);
            int64_t dim = sqlite3_column_int64(q, 2);
            const void *vec = sqlite3_column_blob(q, 3);
            int vn = sqlite3_column_bytes(q, 3);
            const void *code = sqlite3_column_blob(q, 4);
            int cn = sqlite3_column_bytes(q, 4);
            if (!model || dim <= 0 || !vec || !code || (int64_t)vn != dim * 4 || (int64_t)cn != dim)
                continue;
            sqlite3_reset(find_dim);
            sqlite3_bind_text(find_dim, 1, model, -1, SQLITE_STATIC);
            if (sqlite3_step(find_dim) == SQLITE_ROW && sqlite3_column_int64(find_dim, 0) != dim)
                continue; /* incompatible dimension for this model */
            sqlite3_reset(ins_vec);
            if (sqlite3_bind_int64(ins_vec, 1, dst_mid) != SQLITE_OK ||
                sqlite3_bind_text(ins_vec, 2, model, -1, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_int64(ins_vec, 3, dim) != SQLITE_OK ||
                sqlite3_bind_blob64(ins_vec, 4, vec, (sqlite3_uint64)vn, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_blob64(ins_vec, 5, code, (sqlite3_uint64)cn, SQLITE_STATIC) != SQLITE_OK ||
                sqlite3_bind_double(ins_vec, 6, sqlite3_column_double(q, 5)) != SQLITE_OK ||
                sqlite3_step(ins_vec) != SQLITE_DONE) {
                rc = xksm__fail(x, XKSM_EIO, "merge vector insert: %s", sqlite3_errmsg(x->db));
                goto fail;
            }
            if (sqlite3_changes(x->db) > 0)
                ++n_vecs;
        }
        if (step != SQLITE_DONE) {
            rc = xksm__fail(x, XKSM_EIO, "merge vector scan: %s", sqlite3_errmsg(src));
            goto fail;
        }
        sqlite3_finalize(q);
        q = NULL;
    }

    if (sqlite3_exec(x->db, "COMMIT", NULL, NULL, NULL) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "merge commit: %s", sqlite3_errmsg(x->db));
        goto fail;
    }
    if (n_added)
        xksm__cache_records_delta(x, (int64_t)n_added);
    if (n_vecs)
        xksm__vector_epoch_bump(x);
    if (added)
        *added = n_added;
    if (skipped)
        *skipped = n_skipped;
    goto cleanup;

fail:
    sqlite3_exec(x->db, "ROLLBACK", NULL, NULL, NULL);
cleanup:
    sqlite3_finalize(q);
    sqlite3_finalize(find_s);
    sqlite3_finalize(ins_s);
    sqlite3_finalize(find_m);
    sqlite3_finalize(ins_m);
    sqlite3_finalize(log_m);
    sqlite3_finalize(ins_sess);
    sqlite3_finalize(find_dim);
    sqlite3_finalize(ins_vec);
    free(smap.v);
    free(mmap_ids.v);
    sqlite3_close(src);
    return rc;
}
