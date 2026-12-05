/* xksm.c: handle lifecycle and shared core utilities (zero-SQLite Artichoke engine). */
#define _POSIX_C_SOURCE 200809L
#include "../scheduler/scheduler.h"
#include "../semantic/port.h"
#include "internal.h"
#include "pool.h"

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

static int set_pool_threads(struct xksm_pool **pool, unsigned *field, int threads)
{
    unsigned t = threads < 1                  ? 1u
                 : threads > XKSM_THREADS_MAX ? (unsigned)XKSM_THREADS_MAX
                                              : (unsigned)threads;
    if (t != *field) {
        xksm__pool_destroy(*pool);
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

    xksm_config cfg;
    xksm_config_load(&cfg);
    x->threads = (unsigned)cfg.threads;
    x->threads_embed = (unsigned)cfg.embed_threads;

    xksm_status rc = art_open(path, 0, &x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "%s", art_errmsg(x->art));
    x->schema = art_schema_version(x->art);

    rc = xksm__cache_init(x);
    if (rc == XKSM_OK && cfg.cache_percent != XKSM_CACHE_PCT_DEFAULT)
        (void)xksm_cache_set_percent(x, cfg.cache_percent);
    if (rc == XKSM_OK) {
        x->sched = xksm__sched_create();
        xksm__sched_load_kv(x);
    }
    return rc;
}

void xksm_close(xksm *x)
{
    if (!x)
        return;
    xksm__semantic_free(x);
    xksm__port_close(x->port);
    xksm__pool_destroy(x->pool);
    xksm__pool_destroy(x->pool_embed);
    xksm__sched_destroy(x->sched);
    xksm__cache_free(x);
    art_close(x->art);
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

xksm_status xksm_engine_stats(xksm *x, xksm_engine_info *out)
{
    if (!x || !x->art || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    art_engine_stats es;
    art_get_stats(x->art, &es);
    out->generation = es.generation;
    out->memories_active = es.memories_active;
    out->memories_slots = es.memories_slots;
    out->sources_count = es.sources_count;
    out->vec_count = es.vec_count;
    out->vec_dim = es.vec_dim;
    out->vec_stride_u16 = es.vec_stride_u16;
    out->vec_slab_bytes = es.vec_slab_bytes;
    out->meta_hot_bytes = es.meta_hot_bytes;
    out->text_slab_bytes = es.text_slab_bytes;
    out->vocab_words = es.vocab_words;
    out->vocab_bytes = es.vocab_bytes;
    out->lex_bytes = es.lex_bytes;
    out->lex_indexed_slots = es.lex_indexed_slots;
    out->lex_tail_slots = es.lex_tail_slots;
    out->total_disk_bytes = es.total_disk_bytes;
    snprintf(out->engine, sizeof out->engine, "artichoke-v1");
    snprintf(out->simd, sizeof out->simd, "%s", art_simd_name());
    return XKSM_OK;
}

xksm_status xksm_lex_rebuild(xksm *x)
{
    if (!x || !x->art)
        return XKSM_EINVAL;
    xksm_status rc = art_lex_rebuild(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "lex rebuild: %s", art_errmsg(x->art));
    return XKSM_OK;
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
