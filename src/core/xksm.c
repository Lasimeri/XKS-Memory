/* xksm.c: handle lifecycle and shared core utilities. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include "pool.h"
#include "../semantic/port.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define XKSM_STR2(x) #x
#define XKSM_STR(x) XKSM_STR2(x)

const char *xksm_version(void)
{
    return XKSM_STR(XKSM_VERSION_MAJOR) "." XKSM_STR(XKSM_VERSION_MINOR) "." XKSM_STR(
        XKSM_VERSION_PATCH);
}

xksm_status xksm__fail(xksm *x, xksm_status s, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(x->err, sizeof x->err, fmt, ap);
    va_end(ap);
    return s;
}

static int parse_env_threads(const char *name, int def)
{
    const char *e = getenv(name);
    if (!e || !*e)
        return def;
    errno = 0;
    char *end = NULL;
    long v = strtol(e, &end, 10);
    if (errno != 0 || end == e || *end != '\0')
        return def;
    if (v < 1)
        return 1;
    if (v > XKSM_THREADS_MAX)
        return XKSM_THREADS_MAX;
    return (int)v;
}

static int set_pool_threads(struct xksm_pool **pool, unsigned *field, int threads)
{
    unsigned t = threads < 1                  ? 1u
                 : threads > XKSM_THREADS_MAX ? (unsigned)XKSM_THREADS_MAX
                                              : (unsigned)threads;
    if (t != *field) {
        xksm__pool_destroy(*pool); /* rebuilt at the new size on next use */
        *pool = NULL;
        *field = t;
    }
    return (int)t;
}

xksm_status xksm_open(const char *path, xksm **out)
{
    if (!out)
        return XKSM_EINVAL;
    *out = NULL;
    if (!path)
        return XKSM_EINVAL;

    xksm *x = calloc(1, sizeof *x);
    if (!x)
        return XKSM_ENOMEM;
    *out = x;
    x->threads = (unsigned)parse_env_threads("XKSM_THREADS", XKSM_THREADS_DEFAULT);
    x->threads_embed = (unsigned)parse_env_threads("XKSM_EMBED_THREADS", XKSM_EMBED_THREADS_DEFAULT);

    int rc = sqlite3_open_v2(path, &x->db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL);
    if (rc != SQLITE_OK)
        return xksm__fail(x, XKSM_EIO, "open %s: %s", path,
                          x->db ? sqlite3_errmsg(x->db) : sqlite3_errstr(rc));

    /* Set busy_timeout BEFORE PRAGMA journal_mode = WAL. SQLite can still return
     * SQLITE_BUSY immediately (bypassing the busy handler) when multiple connections
     * concurrently promote a brand-new 0-byte DB to WAL mode; retry with short backoff. */
    sqlite3_busy_timeout(x->db, 10000);

    static const char *const k_pragmas = "PRAGMA journal_mode = WAL;"
                                         "PRAGMA synchronous = NORMAL;"
                                         "PRAGMA foreign_keys = ON;"
                                         "PRAGMA secure_delete = ON;";
    char *err = NULL;
    int prc = SQLITE_OK;
    for (int attempt = 0; attempt < 64; ++attempt) {
        sqlite3_free(err);
        err = NULL;
        prc = sqlite3_exec(x->db, k_pragmas, NULL, NULL, &err);
        if (prc == SQLITE_OK)
            break;
        if (prc != SQLITE_BUSY && prc != SQLITE_LOCKED)
            break;
        struct timespec ts = {0, (long)(1000000 + (attempt % 8) * 1000000)};
        nanosleep(&ts, NULL);
    }
    if (prc != SQLITE_OK) {
        xksm_status s = xksm__fail(x, XKSM_EIO, "pragmas: %s", err ? err : sqlite3_errstr(prc));
        sqlite3_free(err);
        return s;
    }
    sqlite3_free(err);
    xksm_status s = xksm__migrate(x);
    return s == XKSM_OK ? xksm__cache_init(x) : s;
}

void xksm_close(xksm *x)
{
    if (!x)
        return;
    xksm__semantic_free(x);
    xksm__port_close(x->port);
    xksm__vindex_free(x);
    xksm__pool_destroy(x->pool);
    xksm__pool_destroy(x->pool_embed);
    xksm__cache_free(x);
    xksm__memory_finalize(x);
    sqlite3_close(x->db_ro);
    sqlite3_close(x->db);
    free(x);
}

int xksm_schema_version(const xksm *x)
{
    return x ? x->schema : -1;
}

const char *xksm_errmsg(const xksm *x)
{
    return x ? x->err : "null handle";
}

int64_t xksm__now_us(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC)
        return 0;
    return (int64_t)ts.tv_sec * 1000000 + (int64_t)(ts.tv_nsec / 1000);
}

double xksm__now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int xksm__mkdir_p(const char *path)
{
    if (!path || !*path)
        return 0;
    char tmp[4096];
    int n = snprintf(tmp, sizeof tmp, "%s", path);
    if (n < 0 || (size_t)n >= sizeof tmp)
        return 0;
    for (char *p = tmp + 1; *p; ++p)
        if (*p == '/') {
            *p = 0;
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST)
                return 0;
            *p = '/';
        }
    return mkdir(tmp, 0700) == 0 || errno == EEXIST;
}

static _Atomic uint64_t g_tmp_seq = 0;

int xksm__open_temp(const char *base_path, char *tmp_out, size_t tmp_cap)
{
    if (!base_path || !tmp_out || tmp_cap < 32)
        return -1;
    pthread_t self = pthread_self();
    uint64_t tid_h = xksm__fnv64(&self, sizeof self);
    long pid = (long)getpid();
    for (int attempt = 0; attempt < 32; ++attempt) {
        uint64_t seq = atomic_fetch_add_explicit(&g_tmp_seq, 1u, memory_order_relaxed);
        int n = snprintf(tmp_out, tmp_cap, "%s.tmp%ld-%08llx-%llu", base_path, pid,
                         (unsigned long long)(tid_h & 0xffffffffull), (unsigned long long)seq);
        if (n < 0 || (size_t)n >= tmp_cap)
            return -1;
        int fd = open(tmp_out, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0)
            return fd;
        if (errno != EEXIST)
            return -1;
    }
    return -1;
}

int64_t xksm__data_version(sqlite3 *db)
{
    sqlite3_stmt *st = NULL;
    int64_t v = -1;
    if (sqlite3_prepare_v2(db, "PRAGMA data_version", -1, &st, NULL) == SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW)
        v = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st);
    return v;
}

struct xksm_pool *xksm__pool(xksm *x)
{
    if (!x->pool && x->threads > 1)
        x->pool = xksm__pool_create(x->threads);
    return x->pool;
}

int xksm_set_threads(xksm *x, int threads)
{
    if (!x)
        return 0;
    return set_pool_threads(&x->pool, &x->threads, threads);
}

int xksm_get_threads(const xksm *x)
{
    return x ? (int)x->threads : 0;
}

struct xksm_pool *xksm__pool_embed(xksm *x)
{
    if (!x->pool_embed && x->threads_embed > 1)
        x->pool_embed = xksm__pool_create(x->threads_embed);
    return x->pool_embed;
}

int xksm_set_embed_threads(xksm *x, int threads)
{
    if (!x)
        return 0;
    return set_pool_threads(&x->pool_embed, &x->threads_embed, threads);
}

int xksm_get_embed_threads(const xksm *x)
{
    return x ? (int)x->threads_embed : 0;
}
