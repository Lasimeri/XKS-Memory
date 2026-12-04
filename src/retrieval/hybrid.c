/* hybrid.c: reciprocal rank fusion of native BM25 lexical and AVX2+FMA3+F16C vector recall.
 * Zero-SQLite: both branches run concurrently over Artichoke's lock-free MVCC mmap slabs. */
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
    return x->id > y->id ? 1 : x->id < y->id ? -1 : 0;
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
    for (size_t i = 0; i < *n; ++i)
        if (h[i].id == id)
            return &h[i];
    xksm_hybrid_hit *e = &h[(*n)++];
    memset(e, 0, sizeof *e);
    e->id = id;
    return e;
}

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
        e->snippet = lex.hits[i].snippet;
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
        int64_t now_us = xksm__now_us();
        size_t kept = 0;
        for (size_t i = 0; i < n; ++i) {
            int64_t ts = 0;
            art_meta_hot mh;
            if (h[i].id > 0 &&
                art_memory_slot_view(x->art, (uint64_t)(h[i].id - 1), 0, &mh, NULL, NULL))
                ts = (mh.event_us != XKSM_TIME_NONE && mh.event_us > 0) ? mh.event_us : mh.created_us;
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
    }

    qsort(h, n, sizeof *h, by_fused);
    for (size_t i = limit; i < n; ++i)
        free(h[i].snippet);
    out->hits = h;
    out->count = n < limit ? n : limit;
    return XKSM_OK;
}

xksm_status xksm_hybrid_search(xksm *x, const char *text, const char *model, const float *q,
                               size_t dim, const xksm_hybrid_opts *opts,
                               xksm_hybrid_result *out)
{
    if (!x || !x->art || !out)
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

    xksm_search_result lex = {0}, vec = {0};
    if (use_text) {
        xksm_search_opts so = {o.ns, o.categories, o.match, depth};
        rc = art_lex_search(x->art, text, &so, o.after_us, o.before_us, 0, &lex);
        if (rc != XKSM_OK)
            return xksm__fail(x, rc, "search: %s", art_errmsg(x->art));
    }
    if (use_vec) {
        art_vec_filter vf = {
            .model = model,
            .ns = o.ns,
            .categories = o.categories,
            .after_us = o.after_us,
            .before_us = o.before_us,
            .limit = depth,
            .pool = xksm__pool(x),
        };
        rc = art_vec_scan_f16(x->art, q, dim, &vf, &vec);
        if (rc != XKSM_OK) {
            xksm_search_free(&lex);
            return xksm__fail(x, rc, "vector search: %s", art_errmsg(x->art));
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

/* Concurrent lexical + vector recall on shared MVCC art_db handle */
typedef struct lex_job {
    art_db *art;
    const char *text;
    xksm_search_opts so;
    int64_t after_us, before_us;
    xksm_search_result res;
    xksm_status rc;
} lex_job;

static void *lex_thread(void *arg)
{
    lex_job *j = (lex_job *)arg;
    j->rc = art_lex_search(j->art, j->text, &j->so, j->after_us, j->before_us, 0, &j->res);
    return NULL;
}

xksm_status xksm__hybrid_concurrent(xksm *x, const char *text, const xksm_hybrid_opts *opts,
                                    xksm__vector_side vec_side, void *ctx, int want_snippets,
                                    xksm_hybrid_result *out)
{
    if (!x || !x->art || !out)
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

    /* Refresh once before spawning concurrent read branches so neither tries to upgrade to wrlock */
    (void)art_refresh(x->art);

    size_t fetch_depth = depth;
    if ((o.after_us > 0 || o.before_us > 0) && fetch_depth < 2500) {
        fetch_depth *= 4;
        if (fetch_depth > 10000)
            fetch_depth = 10000;
    }

    lex_job lj;
    memset(&lj, 0, sizeof lj);
    lj.art = x->art;
    lj.text = text;
    lj.so = (xksm_search_opts){o.ns, o.categories, o.match, fetch_depth};
    lj.after_us = o.after_us;
    lj.before_us = o.before_us;

    pthread_t th;
    int threaded = 0;
    if (use_text) {
        if (!getenv("XKSM_SERIAL_RECALL") && pthread_create(&th, NULL, lex_thread, &lj) == 0)
            threaded = 1;
        else
            lj.rc = art_lex_search(x->art, text, &lj.so, o.after_us, o.before_us, 0, &lj.res);
    }

    xksm_search_result vec = {0};
    xksm_vector_opts vo = {o.ns, o.categories, fetch_depth, 0};
    xksm_status vrc = use_vec ? vec_side(x, ctx, &vo, &vec) : XKSM_OK;

    if (threaded)
        pthread_join(th, NULL);
    if (lj.rc != XKSM_OK) {
        xksm_search_free(&lj.res);
        xksm_search_free(&vec);
        return xksm__fail(x, lj.rc, "search: %s", art_errmsg(x->art));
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
