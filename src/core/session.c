/* session.c: registry of agent sessions per harness, namespace counts, and session forget
 * backed by zero-SQLite Artichoke. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

xksm_status xksm_session_touch(xksm *x, const char *harness, const char *id, const char *cwd,
                               int64_t event_us)
{
    if (!x || !x->art || !harness || !*harness || !id || !*id)
        return XKSM_EINVAL;
    xksm_status rc = art_session_touch(x->art, harness, id, cwd, event_us);
    return rc == XKSM_OK ? XKSM_OK
                         : xksm__fail(x, rc, "session touch: %s", art_errmsg(x->art));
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
    if (!x || !x->art || !out || !count)
        return XKSM_EINVAL;
    xksm_status rc = art_session_list(x->art, harness, limit, out, count);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "session list: %s", art_errmsg(x->art));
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
    if (!x || !x->art || !harness || !*harness || !id || !*id)
        return XKSM_EINVAL;

    xksm_status rc = art_begin(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "session forget: %s", art_errmsg(x->art));

    xksm_id *mids = NULL, *sids = NULL;
    size_t nm = 0, ns = 0;
    char **files = NULL;
    size_t nf = 0, fcap = 0;
    char dir_to_rm[4096] = {0};
    char mroot[4096] = {0};
    int have_root = kv_str_local(x, "mirror:root", mroot, sizeof mroot);

    rc = art_session_forget_ids(x->art, harness, id, &mids, &nm, &sids, &ns);
    if (rc != XKSM_OK)
        goto rollback;

    for (size_t i = 0; i < ns; ++i) {
        char fkey[64], rel[4096], path[8192];
        snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)sids[i]);
        if (have_root && kv_str_local(x, fkey, rel, sizeof rel)) {
            int n = snprintf(path, sizeof path, "%s/%s", mroot, rel);
            if (n > 0 && (size_t)n < sizeof path) {
                if (nf == fcap) {
                    size_t nc = fcap ? 2 * fcap : 64;
                    char **nfv = realloc(files, sizeof *nfv * nc);
                    if (!nfv) { rc = XKSM_ENOMEM; goto rollback; }
                    files = nfv;
                    fcap = nc;
                }
                char *cp = malloc((size_t)n + 1);
                if (!cp) { rc = XKSM_ENOMEM; goto rollback; }
                memcpy(cp, path, (size_t)n + 1);
                files[nf++] = cp;
            }
            if ((rc = art_kv_delete(x->art, fkey)) != XKSM_OK)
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
            if ((rc = art_kv_delete(x->art, dkey)) != XKSM_OK)
                goto rollback;
        }
    }

    int64_t now = xksm__now_us();
    size_t done = 0;
    for (size_t i = 0; i < nm; ++i) {
        xksm_status dr = art_memory_delete(x->art, mids[i]);
        if (dr == XKSM_OK) {
            ++done;
            (void)art_event_append(x->art, mids[i], now, "delete", NULL);
        } else if (dr != XKSM_ENOTFOUND) {
            rc = dr;
            goto rollback;
        }
    }
    for (size_t i = 0; i < ns; ++i)
        (void)art_source_delete(x->art, sids[i]);
    (void)art_session_delete(x->art, harness, id);

    rc = art_commit(x->art);
    if (rc != XKSM_OK) {
        xksm__fail(x, rc, "session forget commit: %s", art_errmsg(x->art));
        goto cleanup;
    }

    for (size_t i = 0; i < nm; ++i)
        xksm__cache_evict(x, mids[i]);
    if (done)
        xksm__cache_records_delta(x, -(int64_t)done);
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
    art_rollback(x->art);
    xksm__fail(x, rc, "session forget: %s", art_errmsg(x->art));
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
    if (!x || !x->art || !harness || !id || !ids || !count)
        return XKSM_EINVAL;
    xksm_status rc = art_session_memories(x->art, harness, id, ids, count);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "session memories: %s", art_errmsg(x->art));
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
    if (!x || !x->art || !out || !count)
        return XKSM_EINVAL;
    xksm_status rc = art_ns_counts(x->art, model, out, count);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "namespace counts: %s", art_errmsg(x->art));
    return XKSM_OK;
}

xksm_status xksm_memory_ids(xksm *x, const char *ns, size_t offset, size_t limit, xksm_id **ids,
                            size_t *count)
{
    if (!x || !x->art || !ids || !count)
        return XKSM_EINVAL;
    xksm_status rc = art_memory_ids(x->art, ns, offset, limit, ids, count);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "memory list: %s", art_errmsg(x->art));
    return XKSM_OK;
}

int64_t xksm_memory_count(xksm *x, const char *ns)
{
    if (!x || !x->art)
        return -1;
    return art_memory_count(x->art, ns);
}

int64_t xksm_change_counter(xksm *x)
{
    if (!x || !x->art)
        return -1;
    return art_change_counter(x->art);
}
