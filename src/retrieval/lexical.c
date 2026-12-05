/* lexical.c: native Okapi BM25 retrieval backed by Artichoke lex.inv (zero SQLite/FTS5). */
#include "../scheduler/scheduler.h"
#include "internal.h"

#include <stdlib.h>

xksm_status xksm__search_internal(xksm *x, const char *query, const xksm_search_opts *opts,
                                  int want_snippets, xksm_search_result *out)
{
    if (!x || !x->art || !query || !out)
        return XKSM_EINVAL;
    double idx_us = 0.0, tail_us = 0.0;
    uint64_t tail_slots = 0;
    xksm_status rc = art_lex_search_timed(x->art, query, opts, 0, 0, want_snippets,
                                          x->sched ? &idx_us : NULL, x->sched ? &tail_us : NULL,
                                          x->sched ? &tail_slots : NULL, out);
    if (rc == XKSM_OK && x->sched) {
        xksm__sched_record(x->sched, XKSM_STAGE_LEX_INDEX, idx_us, out->count);
        if (tail_slots > 0)
            xksm__sched_record(x->sched, XKSM_STAGE_LEX_TAIL, tail_us, tail_slots);
    }
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "search: %s", art_errmsg(x->art));
    return XKSM_OK;
}

xksm_status xksm__search_fill_snippets(xksm *x, const char *query, xksm_match match,
                                       xksm_hybrid_result *hr)
{
    if (!x || !x->art || !query || !hr)
        return XKSM_OK;
    return art_lex_fill_snippets(x->art, query, match, hr);
}

xksm_status xksm_search(xksm *x, const char *query, const xksm_search_opts *opts,
                        xksm_search_result *out)
{
    return xksm__search_internal(x, query, opts, 1, out);
}

void xksm_search_free(xksm_search_result *r)
{
    if (!r)
        return;
    for (size_t i = 0; i < r->count; ++i)
        free(r->hits[i].snippet);
    free(r->hits);
    r->hits = NULL;
    r->count = 0;
}
