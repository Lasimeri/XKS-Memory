/* session.c: registry of agent sessions per harness, and forgetting a whole session. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

xksm_status xksm_session_touch(xksm *x, const char *harness, const char *id, const char *cwd,
                               int64_t event_us)
{
    if (!x || !harness || !*harness || !id || !*id)
        return XKSM_EINVAL;
    sqlite3_stmt *st = NULL;
    int ok = sqlite3_prepare_v2(x->db,
                                "INSERT INTO session(harness, id, first_us, last_us, turns, cwd) "
                                "VALUES (?1, ?2, ?3, ?3, 1, ?4) ON CONFLICT(harness, id) DO UPDATE "
                                "SET first_us = min(first_us, ?3), last_us = max(last_us, ?3), "
                                "turns = turns + 1, cwd = coalesce(?4, cwd)",
                                -1, &st, NULL) == SQLITE_OK &&
             sqlite3_bind_text(st, 1, harness, -1, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_bind_text(st, 2, id, -1, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_bind_int64(st, 3, event_us) == SQLITE_OK &&
             (cwd && *cwd ? sqlite3_bind_text(st, 4, cwd, -1, SQLITE_STATIC)
                          : sqlite3_bind_null(st, 4)) == SQLITE_OK &&
             sqlite3_step(st) == SQLITE_DONE;
    sqlite3_finalize(st);
    return ok ? XKSM_OK : xksm__fail(x, XKSM_EIO, "session touch: %s", sqlite3_errmsg(x->db));
}

static char *dup_col(sqlite3_stmt *st, int c)
{
    const char *s = (const char *)sqlite3_column_text(st, c);
    if (!s)
        return NULL;
    size_t n = strlen(s);
    char *d = malloc(n + 1);
    if (d)
        memcpy(d, s, n + 1);
    return d;
}

void xksm_session_list_free(xksm_session_info *l, size_t n)
{
    for (size_t i = 0; l && i < n; ++i) {
        free(l[i].harness);
        free(l[i].id);
        free(l[i].cwd);
    }
    free(l);
}

xksm_status xksm_session_list(xksm *x, const char *harness, size_t limit, xksm_session_info **out,
                              size_t *count)
{
    if (!x || !out || !count)
        return XKSM_EINVAL;
    *out = NULL;
    *count = 0;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(x->db,
                           "SELECT harness, id, cwd, first_us, last_us, turns FROM session "
                           "WHERE ?1 IS NULL OR harness = ?1 ORDER BY last_us DESC, harness, id "
                           "LIMIT ?2",
                           -1, &st, NULL) != SQLITE_OK ||
        (harness ? sqlite3_bind_text(st, 1, harness, -1, SQLITE_STATIC) : sqlite3_bind_null(st, 1)) !=
            SQLITE_OK ||
        sqlite3_bind_int64(st, 2, limit ? (sqlite3_int64)limit : -1) != SQLITE_OK) {
        sqlite3_finalize(st);
        return xksm__fail(x, XKSM_EIO, "session list: %s", sqlite3_errmsg(x->db));
    }
    xksm_session_info *v = NULL;
    size_t n = 0, cap = 0;
    xksm_status rc = XKSM_OK;
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (n == cap) {
            cap = cap ? 2 * cap : 32;
            xksm_session_info *nv = realloc(v, sizeof *nv * cap);
            if (!nv) {
                rc = XKSM_ENOMEM;
                break;
            }
            v = nv;
        }
        xksm_session_info *s = &v[n++];
        s->harness = dup_col(st, 0);
        s->id = dup_col(st, 1);
        s->cwd = dup_col(st, 2);
        s->first_us = sqlite3_column_int64(st, 3);
        s->last_us = sqlite3_column_int64(st, 4);
        s->turns = sqlite3_column_int64(st, 5);
        if (!s->harness || !s->id) {
            rc = XKSM_ENOMEM;
            break;
        }
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "session list: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    if (rc != XKSM_OK) {
        xksm_session_list_free(v, n);
        return rc;
    }
    *out = v;
    *count = n;
    return XKSM_OK;
}

static int kv_str_local(xksm *x, const char *key, char *out, size_t cap)
{
    size_t n = 0;
    if (xksm_kv_get(x, key, out, cap - 1, &n) != XKSM_OK)
        return 0;
    out[n < cap - 1 ? n : cap - 1] = 0;
    return 1;
}

xksm_status xksm_session_forget(xksm *x, const char *harness, const char *id, size_t *deleted)
{
    if (deleted)
        *deleted = 0;
    if (!x || !harness || !*harness || !id || !*id)
        return XKSM_EINVAL;
    char prefix[1024];
    int pl = snprintf(prefix, sizeof prefix, "xksm-turn://%s/%s/", harness, id);
    if (pl < 0 || (size_t)pl >= sizeof prefix)
        return XKSM_EINVAL;

    if (sqlite3_exec(x->db, "BEGIN IMMEDIATE", NULL, NULL, NULL) != SQLITE_OK)
        return xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));

    xksm_status rc = XKSM_OK;
    sqlite3_stmt *st = NULL;
    xksm_id *mids = NULL, *sids = NULL;
    size_t nm = 0, mcap = 0, ns = 0, scap = 0;
    char **files = NULL;
    size_t nf = 0, fcap = 0;
    char dir_to_rm[4096] = {0};
    char mroot[4096] = {0};
    int have_root = kv_str_local(x, "mirror:root", mroot, sizeof mroot);

    /* Collect memory ids belonging to this session */
    if (sqlite3_prepare_v2(x->db,
                           "SELECT m.id FROM memory m JOIN source s ON s.id = m.source_id "
                           "WHERE substr(s.uri, 1, ?2) = ?1",
                           -1, &st, NULL) != SQLITE_OK ||
        sqlite3_bind_text(st, 1, prefix, pl, SQLITE_STATIC) != SQLITE_OK ||
        sqlite3_bind_int(st, 2, pl) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
        goto rollback;
    }
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (nm == mcap) {
            size_t nc = mcap ? 2 * mcap : 256;
            xksm_id *ni = realloc(mids, sizeof *ni * nc);
            if (!ni) {
                rc = XKSM_ENOMEM;
                break;
            }
            mids = ni;
            mcap = nc;
        }
        mids[nm++] = sqlite3_column_int64(st, 0);
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    st = NULL;
    if (rc != XKSM_OK)
        goto rollback;

    /* Collect source ids belonging to this session */
    if (sqlite3_prepare_v2(x->db, "SELECT id FROM source WHERE substr(uri, 1, ?2) = ?1", -1, &st,
                           NULL) != SQLITE_OK ||
        sqlite3_bind_text(st, 1, prefix, pl, SQLITE_STATIC) != SQLITE_OK ||
        sqlite3_bind_int(st, 2, pl) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
        goto rollback;
    }
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (ns == scap) {
            size_t nc = scap ? 2 * scap : 256;
            xksm_id *ni = realloc(sids, sizeof *ni * nc);
            if (!ni) {
                rc = XKSM_ENOMEM;
                break;
            }
            sids = ni;
            scap = nc;
        }
        sids[ns++] = sqlite3_column_int64(st, 0);
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    st = NULL;
    if (rc != XKSM_OK)
        goto rollback;

    /* Collect mirror file paths and delete their kv entries inside the transaction */
    for (size_t i = 0; i < ns; ++i) {
        char fkey[64], rel[4096], path[8192];
        snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)sids[i]);
        if (have_root && kv_str_local(x, fkey, rel, sizeof rel)) {
            int n = snprintf(path, sizeof path, "%s/%s", mroot, rel);
            if (n > 0 && (size_t)n < sizeof path) {
                if (nf == fcap) {
                    size_t nc = fcap ? 2 * fcap : 64;
                    char **nfv = realloc(files, sizeof *nfv * nc);
                    if (!nfv) {
                        rc = XKSM_ENOMEM;
                        goto rollback;
                    }
                    files = nfv;
                    fcap = nc;
                }
                char *cp = malloc((size_t)n + 1);
                if (!cp) {
                    rc = XKSM_ENOMEM;
                    goto rollback;
                }
                memcpy(cp, path, (size_t)n + 1);
                files[nf++] = cp;
            }
            if ((rc = xksm_kv_delete(x, fkey)) != XKSM_OK)
                goto rollback;
        }
    }
    {
        char dkey[400], dname[512];
        int dn = snprintf(dkey, sizeof dkey, "mirror:dir:%s:%s", harness, id);
        if (have_root && dn > 0 && (size_t)dn < sizeof dkey &&
            kv_str_local(x, dkey, dname, sizeof dname)) {
            int n = snprintf(dir_to_rm, sizeof dir_to_rm, "%s/%s/%s", mroot, harness, dname);
            if (n < 0 || (size_t)n >= sizeof dir_to_rm)
                dir_to_rm[0] = 0;
            if ((rc = xksm_kv_delete(x, dkey)) != XKSM_OK)
                goto rollback;
        }
    }

    /* Delete memories and log delete events inside the single transaction */
    int64_t now = xksm__now_us();
    sqlite3_stmt *delm = NULL, *logm = NULL;
    if (sqlite3_prepare_v2(x->db, "DELETE FROM memory WHERE id = ?1", -1, &delm, NULL) !=
            SQLITE_OK ||
        sqlite3_prepare_v2(x->db,
                           "INSERT INTO memory_event_log(memory_id, at_us, action) "
                           "VALUES (?1, ?2, 'delete')",
                           -1, &logm, NULL) != SQLITE_OK) {
        sqlite3_finalize(delm);
        sqlite3_finalize(logm);
        rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
        goto rollback;
    }
    size_t done = 0;
    for (size_t i = 0; i < nm; ++i) {
        sqlite3_reset(delm);
        sqlite3_bind_int64(delm, 1, mids[i]);
        if (sqlite3_step(delm) != SQLITE_DONE) {
            rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
            break;
        }
        if (sqlite3_changes(x->db) > 0) {
            ++done;
            sqlite3_reset(logm);
            sqlite3_bind_int64(logm, 1, mids[i]);
            sqlite3_bind_int64(logm, 2, now);
            if (sqlite3_step(logm) != SQLITE_DONE) {
                rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
                break;
            }
        }
    }
    sqlite3_finalize(delm);
    sqlite3_finalize(logm);
    if (rc != XKSM_OK)
        goto rollback;

    /* Delete sources and session row */
    int ok = sqlite3_prepare_v2(x->db, "DELETE FROM source WHERE substr(uri, 1, ?2) = ?1", -1, &st,
                                NULL) == SQLITE_OK &&
             sqlite3_bind_text(st, 1, prefix, pl, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_bind_int(st, 2, pl) == SQLITE_OK && sqlite3_step(st) == SQLITE_DONE;
    sqlite3_finalize(st);
    st = NULL;
    ok = ok && sqlite3_prepare_v2(x->db, "DELETE FROM session WHERE harness = ?1 AND id = ?2", -1,
                                  &st, NULL) == SQLITE_OK &&
         sqlite3_bind_text(st, 1, harness, -1, SQLITE_STATIC) == SQLITE_OK &&
         sqlite3_bind_text(st, 2, id, -1, SQLITE_STATIC) == SQLITE_OK &&
         sqlite3_step(st) == SQLITE_DONE;
    sqlite3_finalize(st);
    st = NULL;
    if (!ok || sqlite3_exec(x->db, "COMMIT", NULL, NULL, NULL) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "session forget: %s", sqlite3_errmsg(x->db));
        goto rollback;
    }

    /* Post-commit: update cache, vector epoch, and unlink mirror files on disk */
    for (size_t i = 0; i < nm; ++i)
        xksm__cache_evict(x, mids[i]);
    if (done) {
        xksm__cache_records_delta(x, -(int64_t)done);
        xksm__vector_epoch_bump(x);
    }
    for (size_t i = 0; i < nf; ++i)
        unlink(files[i]);
    if (dir_to_rm[0]) {
        char md[4128];
        int mn = snprintf(md, sizeof md, "%s/session.md", dir_to_rm);
        if (mn > 0 && (size_t)mn < sizeof md)
            unlink(md);
        rmdir(dir_to_rm);
    }
    if (deleted)
        *deleted = done;
    goto cleanup;

rollback:
    sqlite3_finalize(st);
    sqlite3_exec(x->db, "ROLLBACK", NULL, NULL, NULL);
cleanup:
    for (size_t i = 0; i < nf; ++i)
        free(files[i]);
    free(files);
    free(mids);
    free(sids);
    return rc;
}

xksm_status xksm_session_memories(xksm *x, const char *harness, const char *id, xksm_id **ids,
                                  size_t *count)
{
    if (!x || !harness || !id || !ids || !count)
        return XKSM_EINVAL;
    *ids = NULL;
    *count = 0;
    char prefix[1024];
    int pl = snprintf(prefix, sizeof prefix, "xksm-turn://%s/%s/", harness, id);
    if (pl < 0 || (size_t)pl >= sizeof prefix)
        return XKSM_EINVAL;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(x->db,
                           "SELECT m.id FROM memory m JOIN source s ON s.id = m.source_id "
                           "WHERE substr(s.uri, 1, ?2) = ?1 AND m.state = 1 "
                           "ORDER BY coalesce(m.event_us, m.created_us), m.id",
                           -1, &st, NULL) != SQLITE_OK ||
        sqlite3_bind_text(st, 1, prefix, pl, SQLITE_STATIC) != SQLITE_OK ||
        sqlite3_bind_int(st, 2, pl) != SQLITE_OK) {
        sqlite3_finalize(st);
        return xksm__fail(x, XKSM_EIO, "session memories: %s", sqlite3_errmsg(x->db));
    }
    xksm_id *v = NULL;
    size_t n = 0, cap = 0;
    xksm_status rc = XKSM_OK;
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (n == cap) {
            cap = cap ? 2 * cap : 64;
            xksm_id *nv = realloc(v, sizeof *nv * cap);
            if (!nv) {
                rc = XKSM_ENOMEM;
                break;
            }
            v = nv;
        }
        v[n++] = sqlite3_column_int64(st, 0);
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "session memories: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    if (rc != XKSM_OK) {
        free(v);
        return rc;
    }
    *ids = v;
    *count = n;
    return XKSM_OK;
}

void xksm_ns_counts_free(xksm_ns_count *l, size_t n)
{
    for (size_t i = 0; l && i < n; ++i)
        free(l[i].ns);
    free(l);
}

xksm_status xksm_ns_counts(xksm *x, const char *model, xksm_ns_count **out, size_t *count)
{
    if (!x || !out || !count)
        return XKSM_EINVAL;
    *out = NULL;
    *count = 0;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(x->db,
                           "SELECT m.namespace, count(*), count(v.memory_id) FROM memory m "
                           "LEFT JOIN memory_vec v ON v.memory_id = m.id AND v.model = ?1 "
                           "WHERE m.state = 1 GROUP BY m.namespace ORDER BY m.namespace",
                           -1, &st, NULL) != SQLITE_OK ||
        sqlite3_bind_text(st, 1, model ? model : XKSM_SEMANTIC_MODEL, -1, SQLITE_STATIC) != SQLITE_OK) {
        sqlite3_finalize(st);
        return xksm__fail(x, XKSM_EIO, "namespace counts: %s", sqlite3_errmsg(x->db));
    }
    xksm_ns_count *v = NULL;
    size_t n = 0, cap = 0;
    xksm_status rc = XKSM_OK;
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (n == cap) {
            cap = cap ? 2 * cap : 16;
            xksm_ns_count *nv = realloc(v, sizeof *nv * cap);
            if (!nv) {
                rc = XKSM_ENOMEM;
                break;
            }
            v = nv;
        }
        const char *ns = (const char *)sqlite3_column_text(st, 0);
        size_t l = ns ? strlen(ns) : 0;
        v[n].ns = malloc(l + 1);
        if (!v[n].ns) {
            rc = XKSM_ENOMEM;
            break;
        }
        memcpy(v[n].ns, ns ? ns : "", l + 1);
        v[n].memories = sqlite3_column_int64(st, 1);
        v[n].embedded = sqlite3_column_int64(st, 2);
        ++n;
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "namespace counts: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    if (rc != XKSM_OK) {
        xksm_ns_counts_free(v, n);
        return rc;
    }
    *out = v;
    *count = n;
    return XKSM_OK;
}

xksm_status xksm_memory_ids(xksm *x, const char *ns, size_t offset, size_t limit, xksm_id **ids,
                            size_t *count)
{
    if (!x || !ids || !count)
        return XKSM_EINVAL;
    *ids = NULL;
    *count = 0;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(x->db,
                           "SELECT id FROM memory WHERE state = 1 AND (?1 IS NULL OR namespace = ?1) "
                           "ORDER BY coalesce(event_us, created_us) DESC, id DESC LIMIT ?2 OFFSET ?3",
                           -1, &st, NULL) != SQLITE_OK ||
        (ns ? sqlite3_bind_text(st, 1, ns, -1, SQLITE_STATIC) : sqlite3_bind_null(st, 1)) != SQLITE_OK ||
        sqlite3_bind_int64(st, 2, limit ? (sqlite3_int64)limit : -1) != SQLITE_OK ||
        sqlite3_bind_int64(st, 3, (sqlite3_int64)offset) != SQLITE_OK) {
        sqlite3_finalize(st);
        return xksm__fail(x, XKSM_EIO, "memory list: %s", sqlite3_errmsg(x->db));
    }
    xksm_id *v = NULL;
    size_t n = 0, cap = 0;
    xksm_status rc = XKSM_OK;
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (n == cap) {
            cap = cap ? 2 * cap : 256;
            xksm_id *nv = realloc(v, sizeof *nv * cap);
            if (!nv) {
                rc = XKSM_ENOMEM;
                break;
            }
            v = nv;
        }
        v[n++] = sqlite3_column_int64(st, 0);
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "memory list: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    if (rc != XKSM_OK) {
        free(v);
        return rc;
    }
    *ids = v;
    *count = n;
    return XKSM_OK;
}

int64_t xksm_memory_count(xksm *x, const char *ns)
{
    if (!x)
        return -1;
    sqlite3_stmt *st = NULL;
    int64_t n = -1;
    if (sqlite3_prepare_v2(x->db,
                           "SELECT count(*) FROM memory WHERE state = 1 AND (?1 IS NULL OR namespace = ?1)",
                           -1, &st, NULL) == SQLITE_OK &&
        (ns ? sqlite3_bind_text(st, 1, ns, -1, SQLITE_STATIC) : sqlite3_bind_null(st, 1)) == SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW)
        n = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st);
    return n;
}

int64_t xksm_change_counter(xksm *x)
{
    if (!x)
        return -1;
    int64_t v = xksm__data_version(x->db);
    if (v < 0)
        return -1;
    /* Mask bit 63 so a valid counter can never equal the -1 error sentinel. */
    uint64_t mixed = ((uint64_t)v << 32) ^ (uint64_t)sqlite3_total_changes64(x->db);
    return (int64_t)(mixed & (uint64_t)INT64_MAX);
}
