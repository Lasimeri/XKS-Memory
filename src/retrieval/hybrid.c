/* hybrid.c: reciprocal rank fusion of lexical and vector results. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int by_fused(const void *a, const void *b)
{
    const xksm_hybrid_hit *x = a, *y = b;
    if (x->score != y->score)
        return x->score < y->score ? 1 : -1;
    return x->id > y->id ? 1 : x->id < y->id ? -1 : 0; /* deterministic ties */
}

static xksm_status validate_opts(xksm *x, const xksm_hybrid_opts *opts, xksm_hybrid_opts *o,
                                 size_t *limit_out, size_t *depth_out, double *k_out,
                                 double *wl_out, double *wv_out)
{
    memset(o, 0, sizeof *o);
    if (opts)
        *o = *opts;
    size_t limit = o->limit ? o->limit : 10, depth = o->depth ? o->depth : 50;
    if (limit > 10000)
        limit = 10000;
    if (depth > 10000)
        depth = 10000;
    if (depth < limit)
        depth = limit;
    double k = o->k == 0.0 ? 60.0 : o->k;
    double wl = o->w_lexical, wv = o->w_vector;
    if (!isfinite(k) || k <= 0.0)
        return xksm__fail(x, XKSM_EINVAL, "invalid RRF constant k");
    if (!isfinite(wl) || !isfinite(wv))
        return xksm__fail(x, XKSM_EINVAL, "non-finite RRF weight");
    if (wl == 0.0 && wv == 0.0)
        wl = wv = 1.0;
    if (wl < 0.0 || wv < 0.0)
        return xksm__fail(x, XKSM_EINVAL, "negative RRF weight");
    if (!isfinite(o->recency_half_life_days) || o->recency_half_life_days < 0.0)
        return xksm__fail(x, XKSM_EINVAL, "invalid recency_half_life_days");
    if (o->after_us > 0 && o->before_us > 0 && o->after_us > o->before_us)
        return xksm__fail(x, XKSM_EINVAL, "after_us > before_us");
    *limit_out = limit;
    *depth_out = depth;
    *k_out = k;
    *wl_out = wl;
    *wv_out = wv;
    return XKSM_OK;
}

static xksm_hybrid_hit *find_or_add(xksm_hybrid_hit *h, size_t *n, xksm_id id)
{
    for (size_t i = 0; i < *n; ++i) /* at most 2 x depth entries: linear is fine */
        if (h[i].id == id)
            return &h[i];
    xksm_hybrid_hit *e = &h[(*n)++];
    memset(e, 0, sizeof *e);
    e->id = id;
    return e;
}

/* RRF of the two lists into out with optional time-range filter and recency weighting;
 * frees and zeros both input lists. */
static xksm_status fuse(xksm *x, xksm_search_result *lexp, xksm_search_result *vecp, double wl,
                        double wv, double k, size_t limit, int64_t after_us, int64_t before_us,
                        double half_life_days, xksm_hybrid_result *out)
{
    xksm_search_result lex = *lexp, vec = *vecp;
    memset(lexp, 0, sizeof *lexp);
    memset(vecp, 0, sizeof *vecp);
    xksm_hybrid_hit *h = calloc(lex.count + vec.count + 1, sizeof *h);
    if (!h) {
        xksm_search_free(&lex);
        xksm_search_free(&vec);
        return XKSM_ENOMEM;
    }
    size_t n = 0;
    for (size_t i = 0; i < lex.count; ++i) {
        xksm_hybrid_hit *e = find_or_add(h, &n, lex.hits[i].id);
        e->lexical_rank = i + 1;
        e->lexical_score = lex.hits[i].score;
        e->score += wl / (k + (double)(i + 1));
        e->snippet = lex.hits[i].snippet; /* ownership moves to the hybrid result */
        lex.hits[i].snippet = NULL;
    }
    for (size_t i = 0; i < vec.count; ++i) {
        xksm_hybrid_hit *e = find_or_add(h, &n, vec.hits[i].id);
        e->vector_rank = i + 1;
        e->vector_score = vec.hits[i].score;
        e->score += wv / (k + (double)(i + 1));
    }
    xksm_search_free(&lex);
    xksm_search_free(&vec);

    if (n > 0 && (after_us > 0 || before_us > 0 || half_life_days > 0.0)) {
        sqlite3_stmt *ts_st = NULL;
        if (sqlite3_prepare_v2(
                x->db, "SELECT CASE WHEN event_us > 0 THEN event_us ELSE created_us END FROM memory WHERE id = ?1",
                -1, &ts_st, NULL) == SQLITE_OK) {
            int64_t now_us = xksm__now_us();
            size_t kept = 0;
            for (size_t i = 0; i < n; ++i) {
                sqlite3_reset(ts_st);
                sqlite3_bind_int64(ts_st, 1, h[i].id);
                int64_t ts = 0;
                if (sqlite3_step(ts_st) == SQLITE_ROW)
                    ts = sqlite3_column_int64(ts_st, 0);
                if ((after_us > 0 && ts < after_us) || (before_us > 0 && ts > before_us)) {
                    free(h[i].snippet);
                    continue;
                }
                if (half_life_days > 0.0 && ts > 0 && ts < now_us) {
                    double age_days = (double)(now_us - ts) / 86400000000.0;
                    double decay = exp(-0.6931471805599453 * age_days / half_life_days);
                    h[i].score *= (0.80 + 0.20 * decay);
                }
                if (kept != i)
                    h[kept] = h[i];
                ++kept;
            }
            n = kept;
            sqlite3_finalize(ts_st);
        }
    }

    qsort(h, n, sizeof *h, by_fused);
    for (size_t i = limit; i < n; ++i) /* drop the tail */
        free(h[i].snippet);
    out->hits = h;
    out->count = n < limit ? n : limit;
    return XKSM_OK;
}

xksm_status xksm_hybrid_search(xksm *x, const char *text, const char *model, const float *q,
                               size_t dim, const xksm_hybrid_opts *opts,
                               xksm_hybrid_result *out)
{
    if (!x || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    xksm_hybrid_opts o;
    size_t limit = 0, depth = 0;
    double k = 0.0, wl = 0.0, wv = 0.0;
    xksm_status rc = validate_opts(x, opts, &o, &limit, &depth, &k, &wl, &wv);
    if (rc != XKSM_OK)
        return rc;
    int use_text = text && text[0] && wl > 0.0, use_vec = model && q && dim && wv > 0.0;
    if (!use_text && !use_vec)
        return xksm__fail(x, XKSM_EINVAL, "hybrid search needs text or a query vector");

    size_t fetch_depth = depth;
    if ((o.after_us > 0 || o.before_us > 0) && fetch_depth < 2500) {
        fetch_depth *= 4;
        if (fetch_depth > 10000)
            fetch_depth = 10000;
    }
    xksm_search_result lex = {0}, vec = {0};
    if (use_text) {
        xksm_search_opts so = {o.ns, o.categories, o.match, fetch_depth};
        /* Defer snippets until after RRF truncation (avoids 40-50 wasted FTS5 snippet queries). */
        if ((rc = xksm__search_internal(x, text, &so, 0, &lex)) != XKSM_OK)
            return rc;
    }
    if (use_vec) {
        xksm_vector_opts vo = {o.ns, o.categories, fetch_depth, 0};
        if ((rc = xksm_vector_search(x, model, q, dim, &vo, &vec)) != XKSM_OK) {
            xksm_search_free(&lex);
            return rc;
        }
    }
    rc = fuse(x, &lex, &vec, wl, wv, k, limit, o.after_us, o.before_us,
              o.recency_half_life_days, out);
    if (rc == XKSM_OK && use_text) {
        rc = xksm__search_fill_snippets(x, text, o.match, out);
        if (rc != XKSM_OK)
            xksm_hybrid_free(out);
    }
    return rc;
}

void xksm_hybrid_free(xksm_hybrid_result *r)
{
    if (!r)
        return;
    for (size_t i = 0; i < r->count; ++i)
        free(r->hits[i].snippet);
    free(r->hits);
    r->hits = NULL;
    r->count = 0;
}

/* ---- concurrent recall: lexical branch on a second read connection, vector branch here ---- */
typedef struct lex_job {
    sqlite3 *db;
    const char *text;
    xksm_search_opts so;
    xksm_search_result res;
    xksm_status rc;
    char err[512];
} lex_job;

static void *lex_thread(void *arg)
{
    lex_job *j = arg;
    struct xksm sh; /* shadow handle: only db and err are used by xksm__search_internal */
    memset(&sh, 0, sizeof sh);
    sh.db = j->db;
    j->rc = xksm__search_internal(&sh, j->text, &j->so, 0, &j->res);
    memcpy(j->err, sh.err, sizeof j->err);
    return NULL;
}

/* the second (read-only) connection for the lexical branch; NULL for in-memory stores */
static sqlite3 *read_conn(xksm *x)
{
    if (x->db_ro)
        return x->db_ro;
    const char *f = sqlite3_db_filename(x->db, "main");
    if (!f || !*f || getenv("XKSM_SERIAL_RECALL"))
        return NULL;
    sqlite3 *ro = NULL;
    if (sqlite3_open_v2(f, &ro, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK) {
        sqlite3_close(ro);
        return NULL;
    }
    sqlite3_busy_timeout(ro, 10000);
    x->db_ro = ro;
    return ro;
}

xksm_status xksm__hybrid_concurrent(xksm *x, const char *text, const xksm_hybrid_opts *opts,
                                    xksm__vector_side vec_side, void *ctx, int want_snippets,
                                    xksm_hybrid_result *out)
{
    if (!x || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    xksm_hybrid_opts o;
    size_t limit = 0, depth = 0;
    double k = 0.0, wl = 0.0, wv = 0.0;
    xksm_status rc = validate_opts(x, opts, &o, &limit, &depth, &k, &wl, &wv);
    if (rc != XKSM_OK)
        return rc;
    int use_text = text && text[0] && wl > 0.0;
    int use_vec = vec_side != NULL && wv > 0.0;
    if (!use_text && !use_vec)
        return xksm__fail(x, XKSM_EINVAL, "hybrid search needs text or a vector side");

    size_t fetch_depth = depth;
    if ((o.after_us > 0 || o.before_us > 0) && fetch_depth < 2500) {
        fetch_depth *= 4;
        if (fetch_depth > 10000)
            fetch_depth = 10000;
    }
    lex_job lj;
    memset(&lj, 0, sizeof lj);
    lj.text = text;
    lj.so = (xksm_search_opts){o.ns, o.categories, o.match, fetch_depth};
    pthread_t th;
    int threaded = 0;
    if (use_text) {
        lj.db = read_conn(x);
        if (lj.db && pthread_create(&th, NULL, lex_thread, &lj) == 0)
            threaded = 1;
        else
            lj.rc = xksm__search_internal(x, text, &lj.so, 0, &lj.res); /* serial fallback */
    }
    xksm_search_result vec = {0};
    xksm_vector_opts vo = {o.ns, o.categories, fetch_depth, 0};
    xksm_status vrc = use_vec ? vec_side(x, ctx, &vo, &vec) : XKSM_OK;
    if (threaded) {
        pthread_join(th, NULL);
        if (lj.rc != XKSM_OK)
            snprintf(x->err, sizeof x->err, "%s", lj.err);
    }
    if (lj.rc != XKSM_OK) {
        xksm_search_free(&lj.res);
        xksm_search_free(&vec);
        return lj.rc;
    }
    if (vrc != XKSM_OK) {
        xksm_search_free(&lj.res);
        xksm_search_free(&vec);
        return vrc;
    }
    rc = fuse(x, &lj.res, &vec, wl, wv, k, limit, o.after_us, o.before_us,
              o.recency_half_life_days, out);
    if (rc == XKSM_OK && want_snippets && use_text) {
        rc = xksm__search_fill_snippets(x, text, o.match, out);
        if (rc != XKSM_OK)
            xksm_hybrid_free(out);
    }
    return rc;
}
