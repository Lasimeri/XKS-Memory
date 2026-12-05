/* test_lifecycle.c: Phase 7 consolidation, supersession, temporal validity & lineage tests. */
#define _POSIX_C_SOURCE 200809L
#include "../src/artichoke/artichoke.h"
#include "test.h"

#include <math.h>
#include <stdlib.h>

static int has_hit_search(const xksm_search_result *r, xksm_id id)
{
    for (size_t i = 0; i < r->count; ++i)
        if (r->hits[i].id == id)
            return 1;
    return 0;
}

static int has_hit_hybrid(const xksm_hybrid_result *r, xksm_id id)
{
    for (size_t i = 0; i < r->count; ++i)
        if (r->hits[i].id == id)
            return 1;
    return 0;
}

static void make_unit_vec(float *v, size_t dim, size_t hot, float jitter)
{
    float s = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        v[i] = (i == hot) ? 1.0f : jitter * (float)((i % 5) + 1) * 0.01f;
        s += v[i] * v[i];
    }
    float inv = 1.0f / sqrtf(s);
    for (size_t i = 0; i < dim; ++i)
        v[i] *= inv;
}

static xksm_memory_in make_in(const char *ns, xksm_category cat, const char *text, int64_t ev,
                              double imp)
{
    xksm_memory_in in = {0};
    in.ns = ns;
    in.category = cat;
    in.text = text;
    in.text_len = text ? strlen(text) : 0;
    in.event_us = ev;
    in.importance = imp;
    return in;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "test_lifecycle.art";
    char bak_dir[512], rst_path[512];
    snprintf(bak_dir, sizeof bak_dir, "%s.bakdir", path);
    snprintf(rst_path, sizeof rst_path, "%s.restored", path);
    test_remove_db(path);
    test_remove_db(bak_dir);
    test_remove_db(rst_path);

    xksm *db = NULL;
    CHECK(xksm_open(path, &db) == XKSM_OK);

    /* ---- 1. Supersession chain A -> B -> C with explicit effective timestamps ---- */
    const int64_t t1 = 1700000000000000LL;
    const int64_t t2 = 1710000000000000LL;
    const int64_t t3 = 1720000000000000LL;

    xksm_id id_a = 0, id_b = 0, id_c = 0;
    xksm_memory_in ma =
        make_in("ops", XKSM_CAT_SEMANTIC, "primary database endpoint is alpha.internal port 5432",
                t1, 0.8);
    CHECK(xksm_memory_add(db, &ma, &id_a) == XKSM_OK);
    CHECK(id_a > 0);

    /* Reject self-supersede with identical text */
    xksm_id bad_id = 0;
    CHECK(xksm_memory_supersede(db, id_a, &ma, t2, &bad_id) == XKSM_EINVAL);

    /* Supersede A -> B at t2 (inheriting ns & category) */
    xksm_memory_in mb =
        make_in(NULL, (xksm_category)0, "primary database endpoint is beta.internal port 5432", 0,
                0.0);
    CHECK(xksm_memory_supersede(db, id_a, &mb, t2, &id_b) == XKSM_OK);
    CHECK(id_b > id_a);

    /* Supersede B -> C at t3 */
    xksm_memory_in mc =
        make_in(NULL, (xksm_category)0, "primary database endpoint is gamma.internal port 5432", 0,
                0.0);
    CHECK(xksm_memory_supersede(db, id_b, &mc, t3, &id_c) == XKSM_OK);
    CHECK(id_c > id_b);

    /* Verify states and lineage records */
    xksm_memory m = {0};
    xksm_memory_lineage lin = {0};
    CHECK(xksm_memory_get(db, id_a, &m) == XKSM_OK && m.state == XKSM_STATE_SUPERSEDED);
    xksm_memory_free(&m);
    CHECK(xksm_memory_lineage_get(db, id_a, &lin) == XKSM_OK);
    CHECK(lin.valid_from_us == t1 && lin.valid_until_us == t2 && lin.superseded_by == id_b);

    CHECK(xksm_memory_get(db, id_b, &m) == XKSM_OK && m.state == XKSM_STATE_SUPERSEDED &&
          !strcmp(m.ns, "ops") && m.category == XKSM_CAT_SEMANTIC);
    xksm_memory_free(&m);
    CHECK(xksm_memory_lineage_get(db, id_b, &lin) == XKSM_OK);
    CHECK(lin.valid_from_us == t2 && lin.valid_until_us == t3 && lin.superseded_by == id_c);

    CHECK(xksm_memory_get(db, id_c, &m) == XKSM_OK && m.state == XKSM_STATE_ACTIVE &&
          !strcmp(m.ns, "ops"));
    xksm_memory_free(&m);
    CHECK(xksm_memory_lineage_get(db, id_c, &lin) == XKSM_OK);
    CHECK(lin.valid_from_us == t3 && lin.valid_until_us == 0 && lin.superseded_by == 0);

    /* Chain traversal from A, B, and C must all yield [A, B, C] */
    xksm_id chain_probes[3] = {id_a, id_b, id_c};
    for (int i = 0; i < 3; ++i) {
        xksm_id *ch = NULL;
        size_t n = 0;
        CHECK(xksm_memory_chain(db, chain_probes[i], &ch, &n) == XKSM_OK);
        CHECK(n == 3 && ch && ch[0] == id_a && ch[1] == id_b && ch[2] == id_c);
        free(ch);
    }

    /* ---- 2. Point-in-time "as of" across lexical, vector, and hybrid ---- */
    float qvec[16];
    make_unit_vec(qvec, 16, 0, 0.0f);
    CHECK(xksm_vector_put(db, id_a, "test-model", qvec, 16) == XKSM_OK);
    CHECK(xksm_vector_put(db, id_b, "test-model", qvec, 16) == XKSM_OK);
    CHECK(xksm_vector_put(db, id_c, "test-model", qvec, 16) == XKSM_OK);

    /* Test lexical + vector + hybrid both BEFORE and AFTER xksm_lex_rebuild() */
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1)
            CHECK(xksm_lex_rebuild(db) == XKSM_OK);

        /* Current (as_of_us = 0): ONLY C */
        xksm_search_result sr = {0};
        xksm_search_opts so = {.ns = "ops", .match = XKSM_MATCH_ALL, .limit = 10, .as_of_us = 0};
        CHECK(xksm_search(db, "primary database endpoint", &so, &sr) == XKSM_OK);
        CHECK(sr.count == 1 && has_hit_search(&sr, id_c));
        xksm_search_free(&sr);

        xksm_vector_opts vo = {.ns = "ops", .limit = 10, .as_of_us = 0};
        CHECK(xksm_vector_search(db, "test-model", qvec, 16, &vo, &sr) == XKSM_OK);
        CHECK(sr.count == 1 && has_hit_search(&sr, id_c));
        xksm_search_free(&sr);

        /* As of t1 + 1s: ONLY A */
        so.as_of_us = t1 + 1000000LL;
        CHECK(xksm_search(db, "primary database endpoint", &so, &sr) == XKSM_OK);
        CHECK(sr.count == 1 && has_hit_search(&sr, id_a));
        xksm_search_free(&sr);

        vo.as_of_us = t1 + 1000000LL;
        CHECK(xksm_vector_search(db, "test-model", qvec, 16, &vo, &sr) == XKSM_OK);
        CHECK(sr.count == 1 && has_hit_search(&sr, id_a));
        xksm_search_free(&sr);

        xksm_hybrid_opts ho = {0};
        ho.ns = "ops";
        ho.limit = 10;
        ho.as_of_us = t2 + 1000000LL; /* between t2 and t3 -> ONLY B */
        xksm_hybrid_result hr = {0};
        CHECK(xksm_hybrid_search(db, "primary database endpoint", "test-model", qvec, 16, &ho, &hr) ==
              XKSM_OK);
        CHECK(hr.count == 1 && has_hit_hybrid(&hr, id_b));
        xksm_hybrid_free(&hr);

        /* Before t1: zero hits */
        so.as_of_us = t1 - 1000000LL;
        CHECK(xksm_search(db, "primary database endpoint", &so, &sr) == XKSM_OK);
        CHECK(sr.count == 0);
        xksm_search_free(&sr);
    }

    /* ---- 3. Lifecycle state transitions (ARCHIVED & EXPIRED) ---- */
    CHECK(xksm_memory_set_state(db, id_c, XKSM_STATE_ARCHIVED, 0) == XKSM_OK);
    xksm_search_result sr = {0};
    xksm_search_opts so = {.ns = "ops", .match = XKSM_MATCH_ALL, .limit = 10, .as_of_us = 0};
    CHECK(xksm_search(db, "gamma", &so, &sr) == XKSM_OK && sr.count == 0);
    xksm_search_free(&sr);
    /* Archived is also excluded from as_of queries */
    so.as_of_us = t3 + 1000000LL;
    CHECK(xksm_search(db, "gamma", &so, &sr) == XKSM_OK && sr.count == 0);
    xksm_search_free(&sr);
    /* Re-activate C */
    CHECK(xksm_memory_set_state(db, id_c, XKSM_STATE_ACTIVE, 0) == XKSM_OK);
    so.as_of_us = 0;
    CHECK(xksm_search(db, "gamma", &so, &sr) == XKSM_OK && sr.count == 1 &&
          has_hit_search(&sr, id_c));
    xksm_search_free(&sr);

    /* ---- 4. Explicit consolidation ---- */
    xksm_id e1 = 0, e2 = 0, sum_id = 0;
    xksm_memory_in me1 = make_in(
        "cons", XKSM_CAT_EPISODIC, "deploy note one: switched nginx worker_processes to auto", t1,
        0.5);
    xksm_memory_in me2 = make_in(
        "cons", XKSM_CAT_EPISODIC, "deploy note two: raised nginx keepalive_timeout to 65s",
        t1 + 500000LL, 0.5);
    CHECK(xksm_memory_add(db, &me1, &e1) == XKSM_OK);
    CHECK(xksm_memory_add(db, &me2, &e2) == XKSM_OK);
    xksm_id src_ids[2] = {e1, e2};
    xksm_memory_in msum = make_in(
        "cons", XKSM_CAT_SEMANTIC, "nginx tuning summary: worker_processes auto, keepalive 65s", 0,
        0.7);
    CHECK(xksm_memory_consolidate(db, src_ids, 2, &msum, t2, &sum_id) == XKSM_OK);
    CHECK(sum_id > e2);
    CHECK(xksm_memory_lineage_get(db, e1, &lin) == XKSM_OK && lin.consolidated_to == sum_id &&
          lin.valid_until_us == t2);
    CHECK(xksm_memory_lineage_get(db, e2, &lin) == XKSM_OK && lin.consolidated_to == sum_id);
    /* Current search sees summary only; as_of before t2 sees e1 & e2 */
    xksm_search_opts cso = {.ns = "cons", .match = XKSM_MATCH_ANY, .limit = 10, .as_of_us = 0};
    CHECK(xksm_search(db, "nginx", &cso, &sr) == XKSM_OK);
    CHECK(sr.count == 1 && has_hit_search(&sr, sum_id));
    xksm_search_free(&sr);
    cso.as_of_us = t1 + 1000000LL;
    CHECK(xksm_search(db, "nginx", &cso, &sr) == XKSM_OK);
    CHECK(sr.count == 2 && has_hit_search(&sr, e1) && has_hit_search(&sr, e2));
    xksm_search_free(&sr);

    /* ---- 5. Model-free SIMD cosine auto-consolidation & working expiration ---- */
    xksm_id d1 = 0, d2 = 0, d3 = 0, orth = 0, w1 = 0, w2 = 0;
    xksm_memory_in md1 = make_in("auto", XKSM_CAT_SEMANTIC,
                                 "kernel hugepages enabled for database buffer pool one", t1, 0.5);
    xksm_memory_in md2 = make_in("auto", XKSM_CAT_SEMANTIC,
                                 "kernel hugepages enabled for database buffer pool two",
                                 t1 + 1000LL, 0.5);
    xksm_memory_in md3 = make_in("auto", XKSM_CAT_SEMANTIC,
                                 "kernel hugepages enabled for database buffer pool three",
                                 t1 + 2000LL, 0.5);
    xksm_memory_in mo1 = make_in("auto", XKSM_CAT_SEMANTIC,
                                 "completely unrelated graphics shader pipeline entry", t1, 0.5);
    xksm_memory_in mw1 = make_in("auto", XKSM_CAT_WORKING,
                                 "temporary scratchpad note one from last year", t1, 0.5);
    xksm_memory_in mw2 = make_in("auto", XKSM_CAT_WORKING,
                                 "temporary scratchpad note two from last year", t1, 0.5);
    CHECK(xksm_memory_add(db, &md1, &d1) == XKSM_OK);
    CHECK(xksm_memory_add(db, &md2, &d2) == XKSM_OK);
    CHECK(xksm_memory_add(db, &md3, &d3) == XKSM_OK);
    CHECK(xksm_memory_add(db, &mo1, &orth) == XKSM_OK);
    CHECK(xksm_memory_add(db, &mw1, &w1) == XKSM_OK);
    CHECK(xksm_memory_add(db, &mw2, &w2) == XKSM_OK);

    float v_dup[16], v_orth[16];
    make_unit_vec(v_dup, 16, 2, 0.02f);
    make_unit_vec(v_orth, 16, 9, 0.0f);
    CHECK(xksm_vector_put(db, d1, XKSM_SEMANTIC_MODEL, v_dup, 16) == XKSM_OK);
    CHECK(xksm_vector_put(db, d2, XKSM_SEMANTIC_MODEL, v_dup, 16) == XKSM_OK);
    CHECK(xksm_vector_put(db, d3, XKSM_SEMANTIC_MODEL, v_dup, 16) == XKSM_OK);
    CHECK(xksm_vector_put(db, orth, XKSM_SEMANTIC_MODEL, v_orth, 16) == XKSM_OK);

    xksm_consolidate_opts aco = {.ns = "auto",
                                 .min_cos = 0.94f,
                                 .expire_working_days = 7.0,
                                 .dry_run = 1};
    xksm_consolidate_report rep = {0};
    CHECK(xksm_consolidate_auto(db, &aco, &rep) == XKSM_OK);
    CHECK(rep.clusters == 1 && rep.consolidated == 2 && rep.expired == 2);
    /* Dry-run must not mutate store */
    CHECK(xksm_memory_get(db, d2, &m) == XKSM_OK && m.state == XKSM_STATE_ACTIVE);
    xksm_memory_free(&m);
    CHECK(xksm_memory_get(db, w1, &m) == XKSM_OK && m.state == XKSM_STATE_ACTIVE);
    xksm_memory_free(&m);

    /* Apply consolidation */
    aco.dry_run = 0;
    CHECK(xksm_consolidate_auto(db, &aco, &rep) == XKSM_OK);
    CHECK(rep.clusters == 1 && rep.consolidated == 2 && rep.expired == 2);
    CHECK(xksm_memory_get(db, orth, &m) == XKSM_OK && m.state == XKSM_STATE_ACTIVE);
    xksm_memory_free(&m);
    CHECK(xksm_memory_get(db, w1, &m) == XKSM_OK && m.state == XKSM_STATE_EXPIRED);
    xksm_memory_free(&m);
    CHECK(xksm_memory_get(db, w2, &m) == XKSM_OK && m.state == XKSM_STATE_EXPIRED);
    xksm_memory_free(&m);
    /* Exactly 1 of {d1, d2, d3} stays ACTIVE, the other 2 are CONSOLIDATED pointing to it */
    xksm_id dup_ids[3] = {d1, d2, d3};
    int n_act = 0, n_cons = 0;
    xksm_id kept_rep = 0;
    for (int i = 0; i < 3; ++i) {
        CHECK(xksm_memory_get(db, dup_ids[i], &m) == XKSM_OK);
        if (m.state == XKSM_STATE_ACTIVE) {
            ++n_act;
            kept_rep = dup_ids[i];
        } else if (m.state == XKSM_STATE_CONSOLIDATED) {
            ++n_cons;
        }
        xksm_memory_free(&m);
    }
    CHECK(n_act == 1 && n_cons == 2 && kept_rep > 0);
    for (int i = 0; i < 3; ++i) {
        if (dup_ids[i] != kept_rep) {
            CHECK(xksm_memory_lineage_get(db, dup_ids[i], &lin) == XKSM_OK &&
                  lin.consolidated_to == kept_rep);
        }
    }

    /* ---- 6. Persistence across reopen + backup/restore of lineage.idx ---- */
    xksm_close(db);
    db = NULL;
    CHECK(xksm_open(path, &db) == XKSM_OK);
    xksm_id *ch = NULL;
    size_t ch_n = 0;
    CHECK(xksm_memory_chain(db, id_b, &ch, &ch_n) == XKSM_OK);
    CHECK(ch_n == 3 && ch && ch[0] == id_a && ch[1] == id_b && ch[2] == id_c);
    free(ch);

    /* Backup & restore must preserve lineage.idx */
    xksm_backup_report brep = {0};
    CHECK(xksm_backup(db, bak_dir, &brep) == XKSM_OK);
    xksm_close(db);
    db = NULL;

    CHECK(art_restore_archive(bak_dir, rst_path) == XKSM_OK);
    CHECK(xksm_open(rst_path, &db) == XKSM_OK);
    ch = NULL;
    ch_n = 0;
    CHECK(xksm_memory_chain(db, id_a, &ch, &ch_n) == XKSM_OK);
    CHECK(ch_n == 3 && ch && ch[0] == id_a && ch[1] == id_b && ch[2] == id_c);
    free(ch);
    so.ns = "ops";
    so.as_of_us = t1 + 1000000LL;
    CHECK(xksm_search(db, "primary database endpoint", &so, &sr) == XKSM_OK);
    CHECK(sr.count == 1 && has_hit_search(&sr, id_a));
    xksm_search_free(&sr);

    xksm_close(db);
    test_remove_db(path);
    test_remove_db(bak_dir);
    test_remove_db(rst_path);
    return test_report("lifecycle");
}
