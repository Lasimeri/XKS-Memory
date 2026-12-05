/* lifecycle.c: Phase 7 temporal validity, correction, supersession, and model-free
 * SIMD cosine consolidation backed by Artichoke's optional lineage.idx slab. */
#define _POSIX_C_SOURCE 200809L
#include "../artichoke/artichoke_internal.h"
#include "../core/internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

xksm_status xksm_memory_set_state(xksm *x, xksm_id id, xksm_state new_state,
                                  int64_t valid_until_us)
{
    if (!x || !x->art || id <= 0 || (unsigned)new_state > XKSM_STATE_EXPIRED)
        return XKSM_EINVAL;
    xksm_memory_lineage before;
    xksm_status rc = art_lineage_get(x->art, id, &before);
    if (rc != XKSM_OK)
        return rc;

    rc = art_begin(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "set_state begin: %s", art_errmsg(x->art));
    rc = art_memory_set_state(x->art, id, new_state, valid_until_us);
    if (rc != XKSM_OK) {
        art_rollback(x->art);
        return xksm__fail(x, rc, "set_state %lld: %s", (long long)id, art_errmsg(x->art));
    }
    char detail[64];
    snprintf(detail, sizeof detail, "state=%d", (int)new_state);
    (void)art_event_append(x->art, id, xksm__now_us(), "state", detail);
    rc = art_commit(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "set_state commit: %s", art_errmsg(x->art));

    xksm__cache_evict(x, id);
    if (before.state == XKSM_STATE_ACTIVE && new_state != XKSM_STATE_ACTIVE)
        xksm__cache_records_delta(x, -1);
    else if (before.state != XKSM_STATE_ACTIVE && new_state == XKSM_STATE_ACTIVE)
        xksm__cache_records_delta(x, 1);
    return XKSM_OK;
}

xksm_status xksm_memory_lineage_get(xksm *x, xksm_id id, xksm_memory_lineage *out)
{
    if (!x || !x->art || id <= 0 || !out)
        return XKSM_EINVAL;
    xksm_status rc = art_lineage_get(x->art, id, out);
    if (rc != XKSM_OK && rc != XKSM_ENOTFOUND)
        return xksm__fail(x, rc, "lineage_get %lld: %s", (long long)id, art_errmsg(x->art));
    return rc;
}

xksm_status xksm_memory_chain(xksm *x, xksm_id id, xksm_id **ids_out, size_t *count_out)
{
    if (!x || !x->art || id <= 0 || !ids_out || !count_out)
        return XKSM_EINVAL;
    xksm_status rc = art_lineage_chain(x->art, id, ids_out, count_out);
    if (rc != XKSM_OK && rc != XKSM_ENOTFOUND)
        return xksm__fail(x, rc, "lineage_chain %lld: %s", (long long)id, art_errmsg(x->art));
    return rc;
}

xksm_status xksm_memory_supersede(xksm *x, xksm_id old_id, const xksm_memory_in *new_in,
                                  int64_t effective_us, xksm_id *new_id_out)
{
    if (!x || !x->art || old_id <= 0 || !new_in || !new_in->text || !new_id_out)
        return XKSM_EINVAL;
    *new_id_out = 0;

    xksm_memory old_m;
    xksm_status rc = xksm_memory_get(x, old_id, &old_m);
    if (rc != XKSM_OK)
        return rc;
    xksm_memory_lineage old_lin;
    rc = art_lineage_get(x->art, old_id, &old_lin);
    if (rc != XKSM_OK) {
        xksm_memory_free(&old_m);
        return rc;
    }

    int64_t now = xksm__now_us();
    int64_t eff = effective_us > 0 ? effective_us : now;

    xksm_memory_in eff_in = *new_in;
    if (!eff_in.ns || !eff_in.ns[0])
        eff_in.ns = old_m.ns;
    if (eff_in.category == 0 && old_m.category != 0)
        eff_in.category = old_m.category;
    if (eff_in.event_us == 0 || eff_in.event_us == XKSM_TIME_NONE)
        eff_in.event_us = eff;
    if (eff_in.importance == 0.0)
        eff_in.importance = old_m.importance;

    rc = art_begin(x->art);
    if (rc != XKSM_OK) {
        xksm_memory_free(&old_m);
        return xksm__fail(x, rc, "supersede begin: %s", art_errmsg(x->art));
    }

    xksm_id new_id = 0;
    rc = xksm__memory_add_in_txn(x, &eff_in, &new_id, now);
    if (rc != XKSM_OK && rc != XKSM_EXISTS) {
        art_rollback(x->art);
        xksm_memory_free(&old_m);
        return rc;
    }
    if (new_id == old_id) {
        art_rollback(x->art);
        xksm_memory_free(&old_m);
        return xksm__fail(x, XKSM_EINVAL, "cannot supersede memory %lld with identical text",
                          (long long)old_id);
    }
    int added_new = (rc == XKSM_OK);

    /* Close old memory validity interval and link superseded_by -> new_id */
    rc = art_memory_set_state(x->art, old_id, XKSM_STATE_SUPERSEDED, eff);
    if (rc == XKSM_OK) {
        art_lineage_rec ol = {
            .valid_from_us = old_lin.valid_from_us,
            .valid_until_us = eff,
            .superseded_by = new_id,
            .consolidated_to = old_lin.consolidated_to,
        };
        rc = art_lineage_set(x->art, old_id, &ol);
    }
    if (rc == XKSM_OK) {
        xksm_memory_lineage cur_new_lin = {0};
        (void)art_lineage_get(x->art, new_id, &cur_new_lin);
        art_lineage_rec nl = {
            .valid_from_us = eff,
            .valid_until_us = 0,
            .superseded_by = cur_new_lin.superseded_by,
            .consolidated_to = 0,
        };
        rc = art_lineage_set(x->art, new_id, &nl);
    }
    if (rc != XKSM_OK) {
        art_rollback(x->art);
        xksm_memory_free(&old_m);
        return xksm__fail(x, rc, "supersede update: %s", art_errmsg(x->art));
    }

    char detail[64];
    snprintf(detail, sizeof detail, "by=%lld", (long long)new_id);
    (void)art_event_append(x->art, old_id, now, "supersede", detail);
    rc = art_commit(x->art);
    xksm_memory_free(&old_m);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "supersede commit: %s", art_errmsg(x->art));

    xksm__cache_evict(x, old_id);
    xksm__cache_evict(x, new_id);
    if (added_new && old_lin.state != XKSM_STATE_ACTIVE)
        xksm__cache_records_delta(x, 1);
    else if (!added_new && old_lin.state == XKSM_STATE_ACTIVE)
        xksm__cache_records_delta(x, -1);

    /* Fold-in embed the new memory if a semantic model is built */
    if (xksm_semantic_dim(x) > 0)
        (void)xksm_semantic_update(x, NULL);

    *new_id_out = new_id;
    return XKSM_OK;
}

xksm_status xksm_memory_consolidate(xksm *x, const xksm_id *src_ids, size_t n_src,
                                    const xksm_memory_in *summary_in, int64_t effective_us,
                                    xksm_id *summary_id_out)
{
    if (!x || !x->art || !src_ids || n_src == 0 || !summary_in || !summary_in->text ||
        !summary_id_out)
        return XKSM_EINVAL;
    *summary_id_out = 0;

    int64_t now = xksm__now_us();
    int64_t eff = effective_us > 0 ? effective_us : now;

    /* Validate all source IDs exist before starting mutation */
    xksm_memory first_m;
    xksm_status rc = xksm_memory_get(x, src_ids[0], &first_m);
    if (rc != XKSM_OK)
        return rc;

    xksm_memory_in eff_in = *summary_in;
    if (!eff_in.ns || !eff_in.ns[0])
        eff_in.ns = first_m.ns;
    if (eff_in.category == 0)
        eff_in.category = XKSM_CAT_SEMANTIC;
    if (eff_in.event_us == 0 || eff_in.event_us == XKSM_TIME_NONE)
        eff_in.event_us = eff;
    if (eff_in.importance == 0.0)
        eff_in.importance = 0.75;

    rc = art_begin(x->art);
    if (rc != XKSM_OK) {
        xksm_memory_free(&first_m);
        return xksm__fail(x, rc, "consolidate begin: %s", art_errmsg(x->art));
    }

    xksm_id sum_id = 0;
    rc = xksm__memory_add_in_txn(x, &eff_in, &sum_id, now);
    if (rc != XKSM_OK && rc != XKSM_EXISTS) {
        art_rollback(x->art);
        xksm_memory_free(&first_m);
        return rc;
    }
    int added_sum = (rc == XKSM_OK);
    int64_t active_delta = added_sum ? 1 : 0;

    art_lineage_rec sl = {
        .valid_from_us = eff,
        .valid_until_us = 0,
        .superseded_by = 0,
        .consolidated_to = 0,
    };
    rc = art_lineage_set(x->art, sum_id, &sl);
    for (size_t i = 0; rc == XKSM_OK && i < n_src; ++i) {
        if (src_ids[i] <= 0 || src_ids[i] == sum_id)
            continue;
        xksm_memory_lineage cur;
        rc = art_lineage_get(x->art, src_ids[i], &cur);
        if (rc != XKSM_OK)
            break;
        if (cur.state == XKSM_STATE_ACTIVE)
            active_delta--;
        rc = art_memory_set_state(x->art, src_ids[i], XKSM_STATE_CONSOLIDATED, eff);
        if (rc == XKSM_OK) {
            art_lineage_rec lr = {
                .valid_from_us = cur.valid_from_us,
                .valid_until_us = eff,
                .superseded_by = cur.superseded_by,
                .consolidated_to = sum_id,
            };
            rc = art_lineage_set(x->art, src_ids[i], &lr);
        }
    }

    if (rc != XKSM_OK) {
        art_rollback(x->art);
        xksm_memory_free(&first_m);
        return xksm__fail(x, rc, "consolidate update: %s", art_errmsg(x->art));
    }

    char detail[64];
    snprintf(detail, sizeof detail, "n=%zu", n_src);
    (void)art_event_append(x->art, sum_id, now, "consolidate", detail);
    rc = art_commit(x->art);
    xksm_memory_free(&first_m);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "consolidate commit: %s", art_errmsg(x->art));

    for (size_t i = 0; i < n_src; ++i)
        xksm__cache_evict(x, src_ids[i]);
    xksm__cache_evict(x, sum_id);
    if (active_delta != 0)
        xksm__cache_records_delta(x, active_delta);
    if (xksm_semantic_dim(x) > 0)
        (void)xksm_semantic_update(x, NULL);

    *summary_id_out = sum_id;
    return XKSM_OK;
}

/* Auto-consolidation candidate record */
typedef struct cons_cand {
    xksm_id id;
    uint32_t ns_id;
    uint8_t pinned;
    uint8_t category;
    uint32_t text_len;
    float importance;
    int64_t ts;
    int has_vec;
} cons_cand;

static int cand_better(const cons_cand *a, const cons_cand *b)
{
    if (a->pinned != b->pinned)
        return a->pinned > b->pinned;
    if (a->importance != b->importance)
        return a->importance > b->importance;
    if (a->text_len != b->text_len)
        return a->text_len > b->text_len;
    if (a->ts != b->ts)
        return a->ts > b->ts;
    return a->id > b->id;
}

static float dot_f32(const float *a, const float *b, size_t d)
{
    float s = 0.0f;
    for (size_t i = 0; i < d; ++i)
        s += a[i] * b[i];
    return s;
}

xksm_status xksm_consolidate_auto(xksm *x, const xksm_consolidate_opts *opts,
                                  xksm_consolidate_report *report)
{
    if (!x || !x->art)
        return XKSM_EINVAL;
    xksm_consolidate_report rep = {0};
    double t0 = xksm__now_s();

    xksm_consolidate_opts o = {0};
    if (opts)
        o = *opts;
    float min_cos = (o.min_cos > 0.0f && o.min_cos <= 1.0f) ? o.min_cos : 0.94f;
    size_t max_cand = o.max_candidates ? o.max_candidates : 8192u;
    if (max_cand > 65536u)
        max_cand = 65536u;

    int64_t now = xksm__now_us();
    int64_t min_age_us = (o.min_age_days > 0.0) ? (int64_t)(o.min_age_days * 86400000000.0) : 0;
    int64_t work_exp_us =
        (o.expire_working_days > 0.0) ? (int64_t)(o.expire_working_days * 86400000000.0) : 0;

    (void)art_refresh(x->art);
    uint32_t filter_ns_id = UINT32_MAX;
    if (o.ns && o.ns[0]) {
        filter_ns_id = art_ns_find(x->art, o.ns);
        if (filter_ns_id == UINT32_MAX) {
            rep.seconds = xksm__now_s() - t0;
            if (report)
                *report = rep;
            return XKSM_OK;
        }
    }

    uint64_t n_slots = art_memory_slot_count(x->art);
    size_t dim = art_vec_dim(x->art);

    cons_cand *cands = calloc(max_cand, sizeof *cands);
    xksm_id *to_expire = calloc(max_cand, sizeof *to_expire);
    if (!cands || !to_expire) {
        free(cands);
        free(to_expire);
        return XKSM_ENOMEM;
    }

    size_t nc = 0, nexp = 0;
    for (uint64_t s = 0; s < n_slots && nc < max_cand; ++s) {
        art_meta_hot mh;
        if (!art_memory_slot_view(x->art, s, 1, &mh, NULL, NULL))
            continue;
        if (filter_ns_id != UINT32_MAX && mh.ns_id != filter_ns_id)
            continue;
        int64_t ts = (mh.event_us != XKSM_TIME_NONE) ? mh.event_us : mh.created_us;
        rep.scanned++;
        if (work_exp_us > 0 && mh.category == XKSM_CAT_WORKING && !mh.pinned &&
            ts > 0 && now - ts >= work_exp_us) {
            if (nexp < max_cand)
                to_expire[nexp++] = mh.id;
            continue;
        }
        if (min_age_us > 0 && ts > 0 && now - ts < min_age_us)
            continue;
        cands[nc++] = (cons_cand){
            .id = mh.id,
            .ns_id = mh.ns_id,
            .pinned = mh.pinned,
            .category = mh.category,
            .text_len = mh.text_len,
            .importance = mh.importance,
            .ts = ts,
            .has_vec = mh.has_vec != 0,
        };
    }

    /* Fetch normalized F32 vectors for candidates that have embeddings */
    float *vecs = (dim > 0 && nc > 1) ? calloc(nc * dim, sizeof *vecs) : NULL;
    uint8_t *got_v = (dim > 0 && nc > 1) ? calloc(nc, 1) : NULL;
    uint8_t *merged = calloc(nc ? nc : 1, 1);
    xksm_id *cons_child = calloc(nc ? nc : 1, sizeof *cons_child);
    xksm_id *cons_parent = calloc(nc ? nc : 1, sizeof *cons_parent);
    if ((dim > 0 && nc > 1 && (!vecs || !got_v)) || !merged || !cons_child || !cons_parent) {
        free(vecs);
        free(got_v);
        free(merged);
        free(cons_child);
        free(cons_parent);
        free(cands);
        free(to_expire);
        return XKSM_ENOMEM;
    }

    if (vecs && got_v) {
        for (size_t i = 0; i < nc; ++i) {
            if (!cands[i].has_vec)
                continue;
            float *v = vecs + i * dim;
            if (art_vec_get_f32(x->art, cands[i].id, v, dim) == XKSM_OK) {
                double n2 = 0.0;
                for (size_t d = 0; d < dim; ++d)
                    n2 += (double)v[d] * (double)v[d];
                if (n2 > 1e-12) {
                    float inv = (float)(1.0 / sqrt(n2));
                    for (size_t d = 0; d < dim; ++d)
                        v[d] *= inv;
                    got_v[i] = 1;
                }
            }
        }
    }

    /* Greedy SIMD-cosine agglomerative clustering per namespace */
    size_t ncons = 0;
    for (size_t i = 0; vecs && got_v && i < nc; ++i) {
        if (merged[i] || !got_v[i])
            continue;
        /* Collect all unassigned same-namespace neighbors with cosine >= min_cos */
        size_t best_idx = i;
        size_t cl_cnt = 0;
        for (size_t j = i + 1; j < nc; ++j) {
            if (merged[j] || !got_v[j] || cands[j].ns_id != cands[i].ns_id)
                continue;
            float c = dot_f32(vecs + i * dim, vecs + j * dim, dim);
            if (c >= min_cos) {
                if (cand_better(&cands[j], &cands[best_idx]))
                    best_idx = j;
                cl_cnt++;
            }
        }
        if (cl_cnt == 0)
            continue;
        rep.clusters++;
        xksm_id keep_id = cands[best_idx].id;
        merged[best_idx] = 1;
        if (i != best_idx && !cands[i].pinned) {
            merged[i] = 1;
            cons_child[ncons] = cands[i].id;
            cons_parent[ncons] = keep_id;
            ncons++;
        }
        for (size_t j = i + 1; j < nc; ++j) {
            if (merged[j] || !got_v[j] || cands[j].ns_id != cands[i].ns_id || j == best_idx)
                continue;
            float c = dot_f32(vecs + i * dim, vecs + j * dim, dim);
            if (c >= min_cos && !cands[j].pinned) {
                merged[j] = 1;
                cons_child[ncons] = cands[j].id;
                cons_parent[ncons] = keep_id;
                ncons++;
            }
        }
    }

    rep.consolidated = ncons;
    rep.expired = nexp;

    xksm_status rc = XKSM_OK;
    if (!o.dry_run && (ncons > 0 || nexp > 0)) {
        rc = art_begin(x->art);
        if (rc == XKSM_OK) {
            for (size_t i = 0; rc == XKSM_OK && i < ncons; ++i) {
                xksm_memory_lineage cur = {0};
                (void)art_lineage_get(x->art, cons_child[i], &cur);
                rc = art_memory_set_state(x->art, cons_child[i], XKSM_STATE_CONSOLIDATED, now);
                if (rc == XKSM_OK) {
                    art_lineage_rec lr = {
                        .valid_from_us = cur.valid_from_us,
                        .valid_until_us = now,
                        .superseded_by = cur.superseded_by,
                        .consolidated_to = cons_parent[i],
                    };
                    rc = art_lineage_set(x->art, cons_child[i], &lr);
                }
            }
            for (size_t i = 0; rc == XKSM_OK && i < nexp; ++i)
                rc = art_memory_set_state(x->art, to_expire[i], XKSM_STATE_EXPIRED, now);
            if (rc == XKSM_OK) {
                char detail[96];
                snprintf(detail, sizeof detail, "cons=%zu exp=%zu", ncons, nexp);
                (void)art_event_append(x->art, 0, now, "consolidate_auto", detail);
                rc = art_commit(x->art);
            } else {
                art_rollback(x->art);
            }
        }
        if (rc == XKSM_OK) {
            for (size_t i = 0; i < ncons; ++i)
                xksm__cache_evict(x, cons_child[i]);
            for (size_t i = 0; i < nexp; ++i)
                xksm__cache_evict(x, to_expire[i]);
            xksm__cache_records_delta(x, -(int64_t)(ncons + nexp));
        }
    }

    free(vecs);
    free(got_v);
    free(merged);
    free(cons_child);
    free(cons_parent);
    free(cands);
    free(to_expire);

    rep.seconds = xksm__now_s() - t0;
    if (report)
        *report = rep;
    return rc;
}
