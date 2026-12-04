/* mirror.c: readable file tree of agent sessions backed by zero-SQLite Artichoke. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { PATHMAX = 4096 };

static void local_stamp(int64_t us, const char *fmt, char *out, size_t cap)
{
    time_t s = (time_t)(us / 1000000);
    struct tm tm;
    localtime_r(&s, &tm);
    strftime(out, cap, fmt, &tm);
}

static int turn_parts(const char *uri, char *h, size_t hc, char *sid, size_t sc, char *role,
                      size_t rc, int64_t *us)
{
    if (strncmp(uri, "xksm-turn://", 12))
        return 0;
    const char *p = uri + 12, *a = strchr(p, '/'), *b = a ? strchr(a + 1, '/') : NULL,
               *c = b ? strchr(b + 1, '/') : NULL;
    if (!a || !b || !c || a == p || b == a + 1 || c == b + 1)
        return 0;
    int nh = snprintf(h, hc, "%.*s", (int)(a - p), p);
    int ns = snprintf(sid, sc, "%.*s", (int)(b - a - 1), a + 1);
    int nr = snprintf(role, rc, "%.*s", (int)(c - b - 1), b + 1);
    if (nh < 0 || (size_t)nh >= hc || ns < 0 || (size_t)ns >= sc || nr < 0 || (size_t)nr >= rc)
        return 0;
    *us = strtoll(c + 1, NULL, 10);
    return 1;
}

static int safe_part(const char *s)
{
    if (!*s || !strcmp(s, ".") || !strcmp(s, ".."))
        return 0;
    for (; *s; ++s)
        if (*s == '/' || *s == '\\' || (unsigned char)*s < 0x20)
            return 0;
    return 1;
}

static int kv_str(xksm *x, const char *key, char *out, size_t cap)
{
    size_t n = 0;
    if (xksm_kv_get(x, key, out, cap - 1, &n) != XKSM_OK)
        return 0;
    out[n < cap - 1 ? n : cap - 1] = 0;
    return 1;
}

static int write_file(const char *path, const char *data, size_t n)
{
    char tmp[PATHMAX + 128];
    int fd = xksm__open_temp(path, tmp, sizeof tmp);
    if (fd < 0)
        return 0;
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, data + off, n - off);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            unlink(tmp);
            return 0;
        }
        if (w == 0) {
            close(fd);
            unlink(tmp);
            return 0;
        }
        off += (size_t)w;
    }
    if (close(fd) != 0 || rename(tmp, path) != 0) {
        unlink(tmp);
        return 0;
    }
    return 1;
}

static void write_session_md(xksm *x, const char *dir, const char *h, const char *sid)
{
    xksm_session_info si;
    if (art_session_get(x->art, h, sid, &si) != XKSM_OK)
        return;
    char a[48], b[48], path[PATHMAX], md[PATHMAX + 512];
    local_stamp(si.first_us, "%Y-%m-%d %H:%M:%S %z", a, sizeof a);
    local_stamp(si.last_us, "%Y-%m-%d %H:%M:%S %z", b, sizeof b);
    int n = snprintf(md, sizeof md,
                     "# %s session %s\n\n- first turn: %s\n- last turn: %s\n- turns: %lld\n- working directory: %s\n",
                     h, sid, a, b, (long long)si.turns, si.cwd ? si.cwd : "-");
    free(si.harness);
    free(si.id);
    free(si.cwd);
    int pn = snprintf(path, sizeof path, "%s/session.md", dir);
    if (n > 0 && pn > 0 && (size_t)pn < sizeof path)
        write_file(path, md, (size_t)n < sizeof md ? (size_t)n : sizeof md - 1);
}

static xksm_status mirror_turn_ex(xksm *x, const char *root, xksm_id source, int write_md,
                                  char *out_dir, size_t out_dir_cap, char *out_h, size_t out_h_cap,
                                  char *out_sid, size_t out_sid_cap)
{
    if (!x || !x->art || !root || !*root)
        return XKSM_EINVAL;
    if (out_dir && out_dir_cap)
        out_dir[0] = 0;

    char uri[4096];
    xksm_status rc = art_source_info(x->art, source, uri, sizeof uri, NULL);
    if (rc != XKSM_OK)
        return rc;

    void *body = NULL;
    size_t blen = 0;
    int has_body = 0;
    uint8_t sha[32];
    rc = art_source_body(x->art, source, &body, &blen, &has_body, sha);
    if (rc != XKSM_OK)
        return rc;

    char h[64], sid[256], role[32], dkey[400], dname[512], dir[PATHMAX], path[PATHMAX], rel[PATHMAX],
        fkey[64];
    int64_t us = 0;
    if (!turn_parts(uri, h, sizeof h, sid, sizeof sid, role, sizeof role, &us) ||
        !safe_part(h) || !safe_part(sid) || !safe_part(role)) {
        free(body);
        return XKSM_EINVAL;
    }

    int dkn = snprintf(dkey, sizeof dkey, "mirror:dir:%s:%s", h, sid);
    if (dkn < 0 || (size_t)dkn >= sizeof dkey) {
        free(body);
        return XKSM_EINVAL;
    }
    if (!kv_str(x, dkey, dname, sizeof dname)) {
        int64_t first = us;
        xksm_session_info si;
        if (art_session_get(x->art, h, sid, &si) == XKSM_OK) {
            first = si.first_us;
            free(si.harness);
            free(si.id);
            free(si.cwd);
        }
        char stamp[32];
        local_stamp(first, "%Y-%m-%d_%H%M%S", stamp, sizeof stamp);
        int dnn = snprintf(dname, sizeof dname, "%s_%s", stamp, sid);
        if (dnn < 0 || (size_t)dnn >= sizeof dname) {
            free(body);
            return XKSM_EINVAL;
        }
        xksm_status ks = xksm_kv_put(x, dkey, dname, (size_t)dnn);
        if (ks != XKSM_OK) {
            free(body);
            return ks;
        }
    }

    char stamp[40];
    local_stamp(us, "%Y-%m-%d_%H-%M-%S", stamp, sizeof stamp);
    int dn = snprintf(dir, sizeof dir, "%s/%s/%s", root, h, dname);
    int rn = snprintf(rel, sizeof rel, "%s/%s/%s.%03d_%s_%02x%02x%02x%02x.md", h, dname, stamp,
                      (int)((us / 1000) % 1000), role, sha[0], sha[1], sha[2], sha[3]);
    int pn = snprintf(path, sizeof path, "%s/%s", root, rel);
    if (dn < 0 || (size_t)dn >= sizeof dir || rn < 0 || (size_t)rn >= sizeof rel || pn < 0 ||
        (size_t)pn >= sizeof path) {
        free(body);
        return XKSM_EINVAL;
    }

    int ok = xksm__mkdir_p(dir) && write_file(path, (const char *)(body ? body : ""), has_body ? blen : 0u);
    free(body);
    if (!ok)
        return xksm__fail(x, XKSM_EIO, "mirror: cannot write %s: %s", path, strerror(errno));

    char cur[PATHMAX];
    if (!kv_str(x, "mirror:root", cur, sizeof cur) || strcmp(cur, root)) {
        xksm_status ks = xksm_kv_put(x, "mirror:root", root, strlen(root));
        if (ks != XKSM_OK)
            return ks;
    }
    snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)source);
    xksm_status ks = xksm_kv_put(x, fkey, rel, (size_t)rn);
    if (ks != XKSM_OK)
        return ks;
    if (write_md)
        write_session_md(x, dir, h, sid);
    else if (out_dir && out_dir_cap && out_h && out_h_cap && out_sid && out_sid_cap) {
        snprintf(out_dir, out_dir_cap, "%s", dir);
        snprintf(out_h, out_h_cap, "%s", h);
        snprintf(out_sid, out_sid_cap, "%s", sid);
    }
    return XKSM_OK;
}

xksm_status xksm_mirror_turn(xksm *x, const char *root, xksm_id source)
{
    return mirror_turn_ex(x, root, source, 1, NULL, 0, NULL, 0, NULL, 0);
}

typedef struct sess_rec {
    char *dir;
    char h[64];
    char sid[256];
} sess_rec;

xksm_status xksm_mirror_rebuild(xksm *x, const char *root, size_t *written)
{
    if (written)
        *written = 0;
    if (!x || !x->art || !root)
        return XKSM_EINVAL;

    xksm_id *ids = NULL;
    size_t n = 0;
    xksm_status rc = art_source_ids_with_prefix(x->art, "xksm-turn://", 1, &ids, &n);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "mirror rebuild: %s", art_errmsg(x->art));

    sess_rec *srecs = NULL;
    size_t nsr = 0, srcap = 0, done = 0;
    int in_txn = 0;
    if (n > 0 && art_begin(x->art) == XKSM_OK)
        in_txn = 1;

    for (size_t i = 0; rc == XKSM_OK && i < n; ++i) {
        char dir[PATHMAX], h[64], sid[256];
        xksm_status s = mirror_turn_ex(x, root, ids[i], 0, dir, sizeof dir, h, sizeof h, sid, sizeof sid);
        if (s == XKSM_OK) {
            ++done;
            int seen = 0;
            for (size_t k = 0; k < nsr; ++k)
                if (!strcmp(srecs[k].h, h) && !strcmp(srecs[k].sid, sid)) { seen = 1; break; }
            if (!seen && dir[0]) {
                if (nsr == srcap) {
                    size_t nc = srcap ? 2 * srcap : 64;
                    sess_rec *ns = realloc(srecs, sizeof *ns * nc);
                    if (!ns) { rc = XKSM_ENOMEM; break; }
                    srecs = ns;
                    srcap = nc;
                }
                size_t dl = strlen(dir);
                srecs[nsr].dir = malloc(dl + 1);
                if (!srecs[nsr].dir) { rc = XKSM_ENOMEM; break; }
                memcpy(srecs[nsr].dir, dir, dl + 1);
                snprintf(srecs[nsr].h, sizeof srecs[nsr].h, "%s", h);
                snprintf(srecs[nsr].sid, sizeof srecs[nsr].sid, "%s", sid);
                ++nsr;
            }
        } else if (s != XKSM_EINVAL) {
            rc = s;
        }
    }
    for (size_t k = 0; rc == XKSM_OK && k < nsr; ++k)
        write_session_md(x, srecs[k].dir, srecs[k].h, srecs[k].sid);
    if (in_txn) {
        if (rc == XKSM_OK)
            rc = art_commit(x->art);
        else
            art_rollback(x->art);
    }
    for (size_t k = 0; k < nsr; ++k)
        free(srecs[k].dir);
    free(srecs);
    free(ids);
    if (written)
        *written = rc == XKSM_OK ? done : 0;
    return rc;
}

static void unlink_source_file(xksm *x, xksm_id source)
{
    char fkey[64], rel[PATHMAX], root[PATHMAX], path[2 * PATHMAX];
    snprintf(fkey, sizeof fkey, "mirror:file:%lld", (long long)source);
    if (!kv_str(x, fkey, rel, sizeof rel) || !kv_str(x, "mirror:root", root, sizeof root))
        return;
    int pn = snprintf(path, sizeof path, "%s/%s", root, rel);
    if (pn > 0 && (size_t)pn < sizeof path)
        unlink(path);
    xksm_kv_delete(x, fkey);
}

xksm_status xksm_mirror_prune(xksm *x, xksm_id source)
{
    if (!x || !x->art)
        return XKSM_EINVAL;
    if (art_source_has_active_memory(x->art, source))
        return XKSM_OK;
    unlink_source_file(x, source);
    char uri[64];
    if (art_source_info(x->art, source, uri, sizeof uri, NULL) == XKSM_OK &&
        strncmp(uri, "xksm-turn://", 12) == 0)
        (void)art_source_delete(x->art, source);
    return XKSM_OK;
}

void xksm__mirror_forget(xksm *x, const char *harness, const char *id, const xksm_id *sources,
                         size_t n)
{
    for (size_t i = 0; i < n; ++i)
        unlink_source_file(x, sources[i]);
    char dkey[400], dname[512], root[PATHMAX], dir[2 * PATHMAX], md[2 * PATHMAX + 16];
    int dkn = snprintf(dkey, sizeof dkey, "mirror:dir:%s:%s", harness, id);
    if (dkn < 0 || (size_t)dkn >= sizeof dkey)
        return;
    if (!kv_str(x, dkey, dname, sizeof dname) || !kv_str(x, "mirror:root", root, sizeof root))
        return;
    int dn = snprintf(dir, sizeof dir, "%s/%s/%s", root, harness, dname);
    if (dn > 0 && (size_t)dn < sizeof dir) {
        int mn = snprintf(md, sizeof md, "%s/session.md", dir);
        if (mn > 0 && (size_t)mn < sizeof md)
            unlink(md);
        rmdir(dir);
    }
    xksm_kv_delete(x, dkey);
}
