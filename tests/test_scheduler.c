/* test_scheduler.c: Phase 12 adaptive cost scheduler & retrieval controller tests. */
#define _POSIX_C_SOURCE 200809L
#include "test.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>

typedef struct worker_arg {
    xksm *db;
    const char *path;
    const float *qvec;
    size_t dim;
    int iters;
    int failures;
} worker_arg;

static void *sched_worker(void *arg)
{
    worker_arg *w = arg;
    xksm *local_db = NULL;
    if (xksm_open(w->path, &local_db) != XKSM_OK) {
        ++w->failures;
        return NULL;
    }
    for (int i = 0; i < w->iters; ++i) {
        xksm_hybrid_opts ho = {0};
        ho.limit = 5;
        xksm_hybrid_result hr = {0};
        const char *q = (i & 1) ? "art_vec_scan_f16 src/artichoke/artichoke_store.c"
                                : "adaptive scheduler latency budget benchmark";
        if (xksm_hybrid_search(w->db, q, "sched-model", w->qvec, w->dim, &ho, &hr) != XKSM_OK)
            ++w->failures;
        xksm_hybrid_free(&hr);

        /* Per-thread handle exercises Tier-1 RAM cache without cross-thread handle sharing */
        xksm_memory m = {0};
        if (xksm_memory_get(local_db, (xksm_id)((i % 20) + 1), &m) != XKSM_OK)
            ++w->failures;
        xksm_memory_free(&m);

        xksm_sched_stats st = {0};
        if (xksm_sched_get_stats(w->db, &st) != XKSM_OK)
            ++w->failures;
    }
    xksm_close(local_db);
    return NULL;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "test_scheduler.art";
    test_remove_db(path);

    xksm *db = NULL;
    CHECK(xksm_open(path, &db) == XKSM_OK);

    /* ---- 1. Initial stats sanity ---- */
    xksm_sched_stats st = {0};
    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK(st.calibrated == 0);
    CHECK(st.serial_vec_crossover_slots >= 256);
    CHECK(st.configured_vec_threads >= 1);
    for (int i = 0; i < XKSM_STAGE_COUNT; ++i) {
        CHECK(st.stages[i].name != NULL && st.stages[i].name[0] != '\0');
        CHECK(st.stages[i].calls == 0 && st.stages[i].skips == 0);
    }

    /* ---- 2. Hardware serial-vs-parallel F16 SIMD crossover calibration ---- */
    CHECK(xksm_sched_calibrate(db, &st) == XKSM_OK);
    CHECK(st.calibrated == 1);
    CHECK(st.serial_vec_crossover_slots >= 256);
    CHECK(st.recommended_vec_threads >= 1);
    uint64_t cal_cross = st.serial_vec_crossover_slots;

    /* ---- 3. Populate 400 memories + F16 vectors -> verify tail watchdog & 7-stage EWMA ---- */
    const size_t dim = 32;
    float qvec[32];
    for (size_t d = 0; d < dim; ++d)
        qvec[d] = (d == 0) ? 1.0f : 0.0f;

    for (int i = 0; i < 400; ++i) {
        char buf[256];
        if (i < 15) {
            snprintf(buf, sizeof buf,
                     "zxq99unique_token zxq99unique_token zxq99unique_token "
                     "art_vec_scan_f16 src/artichoke/artichoke_store.c record %d",
                     i);
        } else {
            snprintf(buf, sizeof buf,
                     "adaptive scheduler latency budget benchmark memory entry number %d", i);
        }
        xksm_memory_in in = {.ns = "bench",
                             .category = XKSM_CAT_SEMANTIC,
                             .text = buf,
                             .text_len = strlen(buf)};
        xksm_id id = 0;
        CHECK(xksm_memory_add(db, &in, &id) == XKSM_OK);
        float v[32];
        float s = 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            v[d] = (d == (size_t)(i % 8)) ? 1.0f : 0.05f;
            s += v[d] * v[d];
        }
        float inv = 1.0f / sqrtf(s);
        for (size_t d = 0; d < dim; ++d)
            v[d] *= inv;
        CHECK(xksm_vector_put(db, id, "sched-model", v, dim) == XKSM_OK);
    }

    /* Tier-1 RAM cache stage tracking */
    xksm_memory m = {0};
    CHECK(xksm_memory_get(db, 1, &m) == XKSM_OK);
    xksm_memory_free(&m);
    CHECK(xksm_memory_get(db, 1, &m) == XKSM_OK);
    xksm_memory_free(&m);

    /* Hybrid query BEFORE lex.inv rebuild -> tail scan stage must fire */
    xksm_hybrid_opts ho = {0};
    ho.limit = 5;
    xksm_hybrid_result hr = {0};
    CHECK(xksm_hybrid_search(db, "adaptive scheduler latency budget", "sched-model", qvec, dim, &ho,
                             &hr) == XKSM_OK);
    CHECK(hr.count > 0);
    xksm_hybrid_free(&hr);

    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK(st.stages[XKSM_STAGE_CACHE_GET].calls >= 2);
    CHECK(st.stages[XKSM_STAGE_LEX_TAIL].calls >= 1);
    CHECK(st.stages[XKSM_STAGE_RRF_FUSE].calls >= 1);
    CHECK(st.stages[XKSM_STAGE_VEC_SERIAL].calls + st.stages[XKSM_STAGE_VEC_PARALLEL].calls >= 1);
    CHECK(st.lex_tail_slots == 400);
    CHECK(st.last_query_us > 0.0);
    CHECK((st.last_plan_flags & XKSM_PLAN_CODE_IDENT_QUERY) == 0);

    /* Branchless LUT code-identifier classifier */
    CHECK(xksm_hybrid_search(db, "art_vec_scan_f16 src/artichoke/artichoke_store.c", "sched-model",
                             qvec, dim, &ho, &hr) == XKSM_OK);
    xksm_hybrid_free(&hr);
    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK((st.last_plan_flags & XKSM_PLAN_CODE_IDENT_QUERY) != 0);

    /* Rebuild lex.inv -> tail drops to 0 */
    CHECK(xksm_lex_rebuild(db) == XKSM_OK);
    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK(st.lex_tail_slots == 0 && st.recommend_lex_rebuild == 0);

    /* ---- 4. Soft latency budget_us early vector skip on decisive BM25 hits ---- */
    ho.limit = 5;
    ho.budget_us = 1; /* 1 us tight budget: decisive BM25 match must skip vector scan */
    CHECK(xksm_hybrid_search(db, "zxq99unique_token", "sched-model", qvec, dim, &ho, &hr) ==
          XKSM_OK);
    CHECK(hr.count == 5);
    xksm_hybrid_free(&hr);
    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK((st.last_plan_flags & XKSM_PLAN_SKIPPED_VEC_BUDGET) != 0);
    CHECK(st.stages[XKSM_STAGE_VEC_SERIAL].skips + st.stages[XKSM_STAGE_VEC_PARALLEL].skips >= 1);

    /* ---- 5. Reset clears counters but preserves hardware calibration ---- */
    uint64_t pre_reset_cross = st.serial_vec_crossover_slots;
    xksm_sched_reset(db);
    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK(st.calibrated == 1 && st.serial_vec_crossover_slots == pre_reset_cross &&
          cal_cross >= 256);
    CHECK(st.stages[XKSM_STAGE_RRF_FUSE].calls == 0);

    /* ---- 6. 4-thread concurrent retrieval + telemetry stress (TSan clean) ---- */
    pthread_t th[4];
    worker_arg wa[4];
    for (int t = 0; t < 4; ++t) {
        wa[t] = (worker_arg){db, path, qvec, dim, 30, 0};
        CHECK(pthread_create(&th[t], NULL, sched_worker, &wa[t]) == 0);
    }
    for (int t = 0; t < 4; ++t) {
        pthread_join(th[t], NULL);
        CHECK(wa[t].failures == 0);
    }
    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK(st.stages[XKSM_STAGE_RRF_FUSE].calls == 120);

    xksm_close(db);
    /* ---- 7. Calibration persists across close/reopen via KV ---- */
    db = NULL;
    CHECK(xksm_open(path, &db) == XKSM_OK);
    CHECK(xksm_sched_get_stats(db, &st) == XKSM_OK);
    CHECK(st.calibrated == 1 && st.serial_vec_crossover_slots == cal_cross);
    xksm_close(db);
    test_remove_db(path);
    return test_report("scheduler");
}
