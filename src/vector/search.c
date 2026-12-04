/* search.c: parallel top-k using fused multi-row SIMD slice scanners. Worker w scans
 * [N*w/n, N*(w+1)/n) into its own min-heap; the caller merges the n heaps. */
#include "search.h"

#include "kernels.h"

#include <stdlib.h>
#include <string.h>

/* min-heap of the best K: h[0] is the weakest kept */
static void push(xksm_hit *h, size_t *n, size_t K, float s, uint32_t i)
{
    if (*n < K) {
        size_t c = (*n)++;
        h[c] = (xksm_hit){s, i};
        while (c && h[(c - 1) / 2].score > h[c].score) {
            xksm_hit t = h[c];
            h[c] = h[(c - 1) / 2];
            h[(c - 1) / 2] = t;
            c = (c - 1) / 2;
        }
        return;
    }
    if (s <= h[0].score)
        return;
    h[0] = (xksm_hit){s, i};
    size_t c = 0;
    for (;;) {
        size_t l = 2 * c + 1, r = l + 1, m = c;
        if (l < K && h[l].score < h[m].score)
            m = l;
        if (r < K && h[r].score < h[m].score)
            m = r;
        if (m == c)
            break;
        xksm_hit t = h[c];
        h[c] = h[m];
        h[m] = t;
        c = m;
    }
}

static int by_score_desc(const void *a, const void *b)
{
    const xksm_hit *x = a, *y = b;
    if (x->score != y->score)
        return x->score < y->score ? 1 : -1;
    return x->index > y->index ? 1 : x->index < y->index ? -1 : 0; /* stable for ties */
}

typedef struct job {
    const float *vec;
    const int8_t *code;
    const float *scale;
    const uint32_t *ns_hash;
    const uint8_t *cat;
    uint32_t want_ns;
    int filter_ns;
    uint32_t cat_mask;
    const float *q;
    const int8_t *qcode;
    size_t N, D, K;
    xksm_hit *heaps; /* n x K */
    size_t *counts;  /* n */
} job;

static void scan_f32(void *p, unsigned w, unsigned n)
{
    job *j = p;
    size_t lo = j->N * w / n, hi = j->N * (w + 1) / n;
    xksm_hit *h = j->heaps + (size_t)w * j->K;
    xksm__scan_f32_slice(j->vec, lo, hi, j->D, j->q, j->K, h, &j->counts[w]);
}

static void scan_lattice(void *p, unsigned w, unsigned n)
{
    job *j = p;
    size_t lo = j->N * w / n, hi = j->N * (w + 1) / n;
    xksm_hit *h = j->heaps + (size_t)w * j->K;
    xksm__scan_lattice_slice(j->code, j->scale, j->ns_hash, j->cat, j->want_ns, j->filter_ns,
                             j->cat_mask, lo, hi, j->D, j->qcode, j->K, h, &j->counts[w]);
}

static xksm_status run_ex(xksm_pool *pool, job *j, xksm_task task, xksm_hit *out, size_t *count_out)
{
    *count_out = 0;
    unsigned n = pool ? xksm__pool_size(pool) : 1;
    if (j->K == 0 || j->N == 0)
        return XKSM_OK;
    if (n == 1) {
        size_t c = 0;
        j->heaps = out;
        j->counts = &c;
        task(j, 0, 1);
        qsort(out, c, sizeof *out, by_score_desc);
        *count_out = c;
        return XKSM_OK;
    }
    j->heaps = malloc(sizeof(xksm_hit) * j->K * n);
    j->counts = calloc(n, sizeof(size_t));
    if (!j->heaps || !j->counts) {
        free(j->heaps);
        free(j->counts);
        return XKSM_ENOMEM;
    }
    xksm__pool_run(pool, task, j);
    size_t m = 0;
    for (unsigned w = 0; w < n; ++w)
        for (size_t c = 0; c < j->counts[w]; ++c) {
            const xksm_hit *x = &j->heaps[(size_t)w * j->K + c];
            push(out, &m, j->K, x->score, x->index);
        }
    qsort(out, m, sizeof *out, by_score_desc);
    free(j->heaps);
    free(j->counts);
    *count_out = m;
    return XKSM_OK;
}

size_t xksm__f32_topk(xksm_pool *pool, const float *vec, size_t N, size_t D, const float *q,
                      size_t k, xksm_hit *out)
{
    job j = {.vec = vec, .q = q, .N = N, .D = D, .K = k};
    size_t m = 0;
    (void)run_ex(pool, &j, scan_f32, out, &m);
    return m;
}

size_t xksm__lattice_topk(xksm_pool *pool, const int8_t *code, const float *scale, size_t N,
                          size_t D, const int8_t *qcode, size_t k, xksm_hit *out)
{
    job j = {.code = code, .scale = scale, .qcode = qcode, .N = N, .D = D, .K = k};
    size_t m = 0;
    (void)run_ex(pool, &j, scan_lattice, out, &m);
    return m;
}

xksm_status xksm__lattice_topk_filtered(xksm_pool *pool, const int8_t *code, const float *scale,
                                        const uint32_t *ns_hash, const uint8_t *cat,
                                        uint32_t want_ns, int filter_ns, uint32_t cat_mask,
                                        size_t N, size_t D, const int8_t *qcode, size_t k,
                                        xksm_hit *out, size_t *count_out)
{
    job j = {.code = code,
             .scale = scale,
             .ns_hash = ns_hash,
             .cat = cat,
             .want_ns = want_ns,
             .filter_ns = filter_ns,
             .cat_mask = cat_mask,
             .qcode = qcode,
             .N = N,
             .D = D,
             .K = k};
    return run_ex(pool, &j, scan_lattice, out, count_out);
}

size_t xksm__f32_rerank(const float *vec, size_t D, const float *q, const xksm_hit *cand,
                        size_t nc, size_t k, xksm_hit *out)
{
    if (k == 0 || nc == 0)
        return 0;
    size_t m = 0;
    for (size_t c = 0; c < nc; ++c)
        push(out, &m, k, xksm__dot_f32(q, vec + (size_t)cand[c].index * D, D), cand[c].index);
    qsort(out, m, sizeof *out, by_score_desc);
    return m;
}
