/* scheduler.c: Phase 12 adaptive cost scheduler & retrieval controller.
 *
 * Implements D7 / Phase 12:
 *   - Per-stage measured EWMA microsecond cost model across all 7 retrieval stages
 *   - Branchless 256-byte LUT query-shape classifier (exact code identifiers / paths / hex
 *     hashes skip semantic port expansion to save latency and avoid synonym drift)
 *   - Hardware micro-calibration of serial vs parallel AVX2+FMA+F16C F16 scan crossover N*
 *   - Cost-gated serial vs concurrent dispatch + optional soft latency budget (budget_us)
 *   - Live lex.inv tail-cost watchdog and Tier-1 RAM cache pressure advisor */
#define _POSIX_C_SOURCE 200809L
#include "scheduler.h"
#include "../artichoke/artichoke_simd.h"
#include "../core/internal.h"
#include "../core/pool.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SCHED_EWMA_ALPHA 0.25
#define SCHED_DEFAULT_CROSSOVER 2048ull
#define SCHED_DEFAULT_DISPATCH_US 35.0
#define SCHED_DEFAULT_US_PER_KSLOT 14.0

static const char *const k_stage_names[XKSM_STAGE_COUNT] = {
    "lex_index",
    "lex_tail",
    "port_expand",
    "vec_serial",
    "vec_parallel",
    "rrf_fuse",
    "cache_get",
};

/* Branchless 256-byte character class bitmask LUT for query-shape classification:
 *   bit 0 (1): code punctuation (_ / : . - $)
 *   bit 1 (2): uppercase ASCII (A..Z)
 *   bit 2 (4): lowercase ASCII (a..z)
 *   bit 3 (8): digit (0..9)
 *   bit 4 (16): whitespace */
static const uint8_t k_qclass[256] = {
    ['\t'] = 16, ['\n'] = 16, ['\r'] = 16, [' '] = 16,
    ['$'] = 1,   ['-'] = 1,   ['.'] = 1,   ['/'] = 1,   [':'] = 1, ['_'] = 1,
    ['0'] = 8,   ['1'] = 8,   ['2'] = 8,   ['3'] = 8,   ['4'] = 8,
    ['5'] = 8,   ['6'] = 8,   ['7'] = 8,   ['8'] = 8,   ['9'] = 8,
    ['A'] = 2, ['B'] = 2, ['C'] = 2, ['D'] = 2, ['E'] = 2, ['F'] = 2, ['G'] = 2, ['H'] = 2,
    ['I'] = 2, ['J'] = 2, ['K'] = 2, ['L'] = 2, ['M'] = 2, ['N'] = 2, ['O'] = 2, ['P'] = 2,
    ['Q'] = 2, ['R'] = 2, ['S'] = 2, ['T'] = 2, ['U'] = 2, ['V'] = 2, ['W'] = 2, ['X'] = 2,
    ['Y'] = 2, ['Z'] = 2,
    ['a'] = 4, ['b'] = 4, ['c'] = 4, ['d'] = 4, ['e'] = 4, ['f'] = 4, ['g'] = 4, ['h'] = 4,
    ['i'] = 4, ['j'] = 4, ['k'] = 4, ['l'] = 4, ['m'] = 4, ['n'] = 4, ['o'] = 4, ['p'] = 4,
    ['q'] = 4, ['r'] = 4, ['s'] = 4, ['t'] = 4, ['u'] = 4, ['v'] = 4, ['w'] = 4, ['x'] = 4,
    ['y'] = 4, ['z'] = 4,
};

struct xksm_sched {
    pthread_mutex_t mu;
    xksm_stage_metrics stages[XKSM_STAGE_COUNT];
    uint64_t crossover_slots;
    double serial_us_per_kslot;
    double parallel_dispatch_us;
    double parallel_us_per_kslot;
    uint32_t last_plan_flags;
    double last_query_us;
    int calibrated;
};

static void sched_init_defaults(xksm_sched *sc)
{
    for (int i = 0; i < XKSM_STAGE_COUNT; ++i) {
        memset(&sc->stages[i], 0, sizeof sc->stages[i]);
        sc->stages[i].name = k_stage_names[i];
    }
    sc->crossover_slots = SCHED_DEFAULT_CROSSOVER;
    sc->serial_us_per_kslot = SCHED_DEFAULT_US_PER_KSLOT;
    sc->parallel_dispatch_us = SCHED_DEFAULT_DISPATCH_US;
    sc->parallel_us_per_kslot = SCHED_DEFAULT_US_PER_KSLOT * 0.25;
    sc->last_plan_flags = 0;
    sc->last_query_us = 0.0;
    sc->calibrated = 0;
}

xksm_sched *xksm__sched_create(void)
{
    xksm_sched *sc = calloc(1, sizeof *sc);
    if (!sc)
        return NULL;
    pthread_mutex_init(&sc->mu, NULL);
    sched_init_defaults(sc);
    return sc;
}

void xksm__sched_destroy(xksm_sched *sc)
{
    if (!sc)
        return;
    pthread_mutex_destroy(&sc->mu);
    free(sc);
}

void xksm__sched_load_kv(xksm *x)
{
    if (!x || !x->art || !x->sched)
        return;
    char buf[160];
    size_t n = 0;
    if (art_kv_get(x->art, "sched:cal", buf, sizeof buf - 1, &n) != XKSM_OK || n == 0 ||
        n >= sizeof buf)
        return;
    buf[n] = '\0';
    unsigned long long cross = 0;
    double sr = 0.0, pr = 0.0, pd = 0.0;
    if (sscanf(buf, "%llu %lf %lf %lf", &cross, &sr, &pr, &pd) == 4 && cross >= 256ull &&
        cross <= 65536ull && isfinite(sr) && sr > 0.0 && isfinite(pr) && pr > 0.0 &&
        isfinite(pd) && pd > 0.0) {
        pthread_mutex_lock(&x->sched->mu);
        x->sched->crossover_slots = (uint64_t)cross;
        x->sched->serial_us_per_kslot = sr;
        x->sched->parallel_us_per_kslot = pr;
        x->sched->parallel_dispatch_us = pd;
        x->sched->calibrated = 1;
        pthread_mutex_unlock(&x->sched->mu);
    }
}

/* Classify whether query is purely exact code identifiers / file paths / hex hashes
 * (e.g., "art_vec_scan_f16", "src/core/xksm.c", "eee697c1cb0c"). Pure branchless LUT pass. */
static int classify_code_ident_query(const char *q)
{
    if (!q || !*q)
        return 0;
    uint32_t tokens = 0, ident_tokens = 0;
    uint32_t tok_len = 0, tok_code_punct = 0, tok_camel = 0, tok_digits = 0;
    uint8_t prev_cls = 16;

    for (const unsigned char *p = (const unsigned char *)q;; ++p) {
        uint8_t c = k_qclass[*p];
        int is_sep = (*p == 0) | ((c & 16u) != 0);
        if (is_sep) {
            if (tok_len > 0) {
                tokens++;
                int is_ident = (tok_code_punct > 0) | (tok_camel > 0) |
                               ((tok_digits >= 4u) & (tok_len >= 6u));
                ident_tokens += (uint32_t)is_ident;
                tok_len = tok_code_punct = tok_camel = tok_digits = 0;
            }
            if (*p == 0)
                break;
            prev_cls = 16;
            continue;
        }
        tok_len++;
        tok_code_punct += (c & 1u);
        tok_digits += (c >> 3) & 1u;
        /* CamelCase transition: lowercase followed by uppercase inside token */
        tok_camel += (uint32_t)(((prev_cls & 4u) != 0) & ((c & 2u) != 0));
        prev_cls = c;
    }
    /* Pure code identifier query: 1..4 tokens and EVERY token is a symbol/path/hash */
    return (tokens >= 1u && tokens <= 4u && ident_tokens == tokens);
}

void xksm__sched_record(xksm_sched *sc, xksm_stage_id stage, double elapsed_us, uint64_t items)
{
    if (!sc || (unsigned)stage >= XKSM_STAGE_COUNT)
        return;
    if (elapsed_us < 0.0)
        elapsed_us = 0.0;
    pthread_mutex_lock(&sc->mu);
    xksm_stage_metrics *m = &sc->stages[stage];
    m->calls++;
    m->items += items;
    m->total_us += elapsed_us;
    m->last_us = elapsed_us;
    m->ewma_us = (m->calls == 1u) ? elapsed_us
                                  : (SCHED_EWMA_ALPHA * elapsed_us + (1.0 - SCHED_EWMA_ALPHA) * m->ewma_us);

    /* Online coefficient refinement for serial vs parallel F16 scan */
    if (items >= 256ull) {
        double rate = elapsed_us / ((double)items * 1e-3);
        if (stage == XKSM_STAGE_VEC_SERIAL) {
            sc->serial_us_per_kslot = 0.25 * rate + 0.75 * sc->serial_us_per_kslot;
        } else if (stage == XKSM_STAGE_VEC_PARALLEL && items >= 4096ull) {
            double net = elapsed_us > sc->parallel_dispatch_us
                             ? (elapsed_us - sc->parallel_dispatch_us)
                             : (elapsed_us * 0.5);
            double prate = net / ((double)items * 1e-3);
            sc->parallel_us_per_kslot = 0.25 * prate + 0.75 * sc->parallel_us_per_kslot;
        }
        if (sc->serial_us_per_kslot > sc->parallel_us_per_kslot + 0.25) {
            double kstar = sc->parallel_dispatch_us /
                           (sc->serial_us_per_kslot - sc->parallel_us_per_kslot);
            uint64_t nstar = (uint64_t)(kstar * 1000.0);
            if (nstar < 512ull)
                nstar = 512ull;
            if (nstar > 65536ull)
                nstar = 65536ull;
            sc->crossover_slots = nstar;
        }
    }
    pthread_mutex_unlock(&sc->mu);
}

void xksm__sched_record_skip(xksm_sched *sc, xksm_stage_id stage)
{
    if (!sc || (unsigned)stage >= XKSM_STAGE_COUNT)
        return;
    pthread_mutex_lock(&sc->mu);
    sc->stages[stage].skips++;
    pthread_mutex_unlock(&sc->mu);
}

void xksm__sched_record_query(xksm_sched *sc, uint32_t plan_flags, double total_us)
{
    if (!sc)
        return;
    pthread_mutex_lock(&sc->mu);
    sc->last_plan_flags = plan_flags;
    sc->last_query_us = total_us;
    pthread_mutex_unlock(&sc->mu);
}

uint64_t xksm__sched_crossover(const xksm_sched *sc)
{
    if (!sc)
        return SCHED_DEFAULT_CROSSOVER;
    pthread_mutex_lock((pthread_mutex_t *)&sc->mu);
    uint64_t c = sc->crossover_slots;
    pthread_mutex_unlock((pthread_mutex_t *)&sc->mu);
    return c;
}

void xksm__sched_plan(xksm *x, const char *query, int want_lex, int want_vec, int has_port,
                      uint64_t budget_us, xksm_sched_plan *out)
{
    memset(out, 0, sizeof *out);
    if (!x || !x->art)
        return;

    art_engine_stats es;
    art_get_stats(x->art, &es);
    uint64_t n_slots = es.memories_slots;
    uint64_t tail_slots = es.lex_tail_slots;
    uint32_t threads = x->threads ? x->threads : 1u;

    xksm_sched *sc = x->sched;
    uint64_t crossover = SCHED_DEFAULT_CROSSOVER;
    double est_lex = 50.0 + (double)tail_slots * 0.25;
    double est_port = has_port ? 180.0 : 0.0;
    double s_rate = SCHED_DEFAULT_US_PER_KSLOT;
    double p_disp = SCHED_DEFAULT_DISPATCH_US;
    double p_rate = SCHED_DEFAULT_US_PER_KSLOT * 0.25;

    if (sc) {
        pthread_mutex_lock(&sc->mu);
        crossover = sc->crossover_slots;
        s_rate = sc->serial_us_per_kslot;
        p_disp = sc->parallel_dispatch_us;
        p_rate = sc->parallel_us_per_kslot;
        if (sc->stages[XKSM_STAGE_LEX_INDEX].calls > 0)
            est_lex = sc->stages[XKSM_STAGE_LEX_INDEX].ewma_us +
                      sc->stages[XKSM_STAGE_LEX_TAIL].ewma_us;
        if (has_port && sc->stages[XKSM_STAGE_PORT_EXPAND].calls > 0)
            est_port = sc->stages[XKSM_STAGE_PORT_EXPAND].ewma_us;
        pthread_mutex_unlock(&sc->mu);
    }

    double kslots = (double)n_slots * 1e-3;
    double est_vec_ser = s_rate * kslots;
    double est_vec_par = p_disp + p_rate * kslots;

    int use_par = (want_vec && threads > 1u && n_slots >= crossover && est_vec_par < est_vec_ser);
    double est_vec = want_vec ? (use_par ? est_vec_par : est_vec_ser) : 0.0;

    /* Spawn concurrent lexical thread only when both sides are nontrivial (> 80 us) */
    int use_conc = (want_lex && want_vec && !getenv("XKSM_SERIAL_RECALL") &&
                    (est_lex >= 80.0 || est_vec >= 80.0) && n_slots >= 512ull);

    int code_ident = classify_code_ident_query(query);
    int skip_port = 0;
    if (has_port) {
        if (code_ident)
            skip_port = 1;
        else if (budget_us > 0 && est_port > (double)budget_us * 0.35)
            skip_port = 1;
    }

    int allow_early_skip = (budget_us > 0 && want_lex && want_vec &&
                            (est_lex + est_vec) > (double)budget_us);

    uint32_t flags = 0;
    if (use_par)
        flags |= XKSM_PLAN_USED_PARALLEL_VEC;
    if (use_conc)
        flags |= XKSM_PLAN_USED_CONCURRENT;
    if (skip_port)
        flags |= XKSM_PLAN_SKIPPED_PORT;
    if (code_ident)
        flags |= XKSM_PLAN_CODE_IDENT_QUERY;
    if (tail_slots >= 500ull)
        flags |= XKSM_PLAN_RECOMMEND_LEX;

    out->use_parallel_vec = use_par;
    out->use_concurrent_lex = use_conc;
    out->skip_port = skip_port;
    out->allow_vec_early_skip = allow_early_skip;
    out->is_code_ident_query = code_ident;
    out->serial_crossover = crossover;
    out->plan_flags = flags;
    out->est_lex_us = est_lex;
    out->est_vec_us = est_vec;
    out->est_port_us = est_port;
}

xksm_status xksm_sched_get_stats(const xksm *x, xksm_sched_stats *out)
{
    if (!x || !x->art || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);

    art_engine_stats es;
    art_get_stats(x->art, &es);
    xksm_cache_info ci;
    xksm_cache_stats(x, &ci);

    if (x->sched) {
        pthread_mutex_lock(&x->sched->mu);
        memcpy(out->stages, x->sched->stages, sizeof out->stages);
        out->serial_vec_crossover_slots = x->sched->crossover_slots;
        out->last_plan_flags = x->sched->last_plan_flags;
        out->last_query_us = x->sched->last_query_us;
        out->calibrated = x->sched->calibrated;
        pthread_mutex_unlock(&x->sched->mu);
    } else {
        for (int i = 0; i < XKSM_STAGE_COUNT; ++i)
            out->stages[i].name = k_stage_names[i];
        out->serial_vec_crossover_slots = SCHED_DEFAULT_CROSSOVER;
    }

    out->configured_vec_threads = x->threads ? x->threads : 1u;
    if (es.memories_slots < out->serial_vec_crossover_slots) {
        out->recommended_vec_threads = 1u;
    } else {
        uint64_t chunks = es.memories_slots / 4096ull;
        if (chunks < 2ull)
            chunks = 2ull;
        if (chunks > (uint64_t)out->configured_vec_threads)
            chunks = (uint64_t)out->configured_vec_threads;
        out->recommended_vec_threads = (uint32_t)chunks;
    }

    out->lex_tail_slots = es.lex_tail_slots;
    out->recommend_lex_rebuild =
        (es.lex_tail_slots >= 500ull) ||
        (es.lex_tail_slots >= 32ull && out->stages[XKSM_STAGE_LEX_TAIL].calls > 0 &&
         out->stages[XKSM_STAGE_LEX_INDEX].calls > 0 &&
         out->stages[XKSM_STAGE_LEX_TAIL].ewma_us > out->stages[XKSM_STAGE_LEX_INDEX].ewma_us * 1.5);

    uint64_t total_ops = ci.hits + ci.misses;
    out->cache_hit_rate = total_ops ? ((double)ci.hits / (double)total_ops) : 0.0;
    int rec_pct = ci.percent ? ci.percent : XKSM_CACHE_PCT_DEFAULT;
    if (total_ops >= 64u) {
        if (out->cache_hit_rate < 0.60 && ci.evictions > ci.capacity / 4u &&
            rec_pct < XKSM_CACHE_PCT_MAX)
            rec_pct = rec_pct + 10 > XKSM_CACHE_PCT_MAX ? XKSM_CACHE_PCT_MAX : rec_pct + 10;
        else if (out->cache_hit_rate > 0.95 && ci.resident < ci.capacity / 2u &&
                 rec_pct > XKSM_CACHE_PCT_MIN)
            rec_pct = rec_pct - 5 < XKSM_CACHE_PCT_MIN ? XKSM_CACHE_PCT_MIN : rec_pct - 5;
    }
    out->recommended_cache_percent = rec_pct;
    return XKSM_OK;
}

void xksm_sched_reset(xksm *x)
{
    if (!x || !x->sched)
        return;
    pthread_mutex_lock(&x->sched->mu);
    int was_cal = x->sched->calibrated;
    uint64_t cross = x->sched->crossover_slots;
    double rs = x->sched->serial_us_per_kslot;
    double rp = x->sched->parallel_us_per_kslot;
    double disp = x->sched->parallel_dispatch_us;
    sched_init_defaults(x->sched);
    if (was_cal) {
        x->sched->calibrated = 1;
        x->sched->crossover_slots = cross;
        x->sched->serial_us_per_kslot = rs;
        x->sched->parallel_us_per_kslot = rp;
        x->sched->parallel_dispatch_us = disp;
    }
    pthread_mutex_unlock(&x->sched->mu);
}

/* Hardware micro-calibration worker: measures exact serial vs parallel AVX2+FMA+F16C scan
 * latency on the host CPU and derives crossover N* = dispatch_us / (rate_s - rate_p). */
typedef struct cal_job {
    const uint16_t *vecs;
    const float *q;
    uint64_t n_rows;
    size_t dim;
    float sink[XKSM_THREADS_MAX];
} cal_job;

static void cal_worker(void *arg, unsigned w, unsigned nw)
{
    cal_job *j = (cal_job *)arg;
    uint64_t a = (j->n_rows * (uint64_t)w) / (uint64_t)nw;
    uint64_t b = (j->n_rows * (uint64_t)(w + 1u)) / (uint64_t)nw;
    float acc = 0.0f;
    uint64_t r = a;
    while (r + 4ull <= b) {
        float sc[4];
        art_dot4_f16_f32(j->vecs + r * j->dim, j->dim, j->q, j->dim, sc);
        acc += sc[0] + sc[1] + sc[2] + sc[3];
        r += 4ull;
    }
    for (; r < b; ++r)
        acc += art_dot_f16_f32(j->vecs + r * j->dim, j->q, j->dim);
    j->sink[w % XKSM_THREADS_MAX] = acc;
}

xksm_status xksm_sched_calibrate(xksm *x, xksm_sched_stats *out)
{
    if (!x || !x->art || !x->sched)
        return XKSM_EINVAL;

    const size_t dim = 128u;
    const uint64_t small_n = 1024ull;
    const uint64_t big_n = 16384ull;
    uint16_t *vecs = calloc((size_t)(big_n * dim), sizeof *vecs);
    float *q = calloc(dim, sizeof *q);
    if (!vecs || !q) {
        free(vecs);
        free(q);
        return XKSM_ENOMEM;
    }
    for (size_t i = 0; i < dim; ++i)
        q[i] = 1.0f / sqrtf((float)dim);
    for (uint64_t r = 0; r < big_n; ++r) {
        float row_f[128];
        for (size_t i = 0; i < dim; ++i)
            row_f[i] = ((float)((r + i) & 15u) - 7.5f) * 0.01f;
        art_f32_to_f16_vec(row_f, vecs + r * dim, dim, 1);
    }

    struct xksm_pool *pool = xksm__pool(x);
    cal_job job = { .vecs = vecs, .q = q, .n_rows = big_n, .dim = dim };

    /* Warmup */
    cal_worker(&job, 0, 1);
    if (pool)
        xksm__pool_run(pool, cal_worker, &job);

    /* Interleaved 3-round median measurement */
    double ser_big = 1e9, par_big = 1e9, par_small = 1e9;
    for (int round = 0; round < 3; ++round) {
        job.n_rows = big_n;
        double t0 = xksm__now_s();
        cal_worker(&job, 0, 1);
        double dt_s = (xksm__now_s() - t0) * 1e6;
        if (dt_s < ser_big)
            ser_big = dt_s;

        if (pool) {
            t0 = xksm__now_s();
            xksm__pool_run(pool, cal_worker, &job);
            double dt_p = (xksm__now_s() - t0) * 1e6;
            if (dt_p < par_big)
                par_big = dt_p;

            job.n_rows = small_n;
            t0 = xksm__now_s();
            xksm__pool_run(pool, cal_worker, &job);
            double dt_ps = (xksm__now_s() - t0) * 1e6;
            if (dt_ps < par_small)
                par_small = dt_ps;
        }
    }

    free(vecs);
    free(q);

    double s_rate = ser_big / ((double)big_n * 1e-3);
    double p_disp = SCHED_DEFAULT_DISPATCH_US;
    double p_rate = s_rate;
    uint64_t crossover = 65536ull;

    if (pool && par_big < ser_big) {
        double dk = (double)(big_n - small_n) * 1e-3;
        p_rate = (par_big > par_small) ? ((par_big - par_small) / dk) : (par_big / ((double)big_n * 1e-3));
        p_disp = par_small - p_rate * ((double)small_n * 1e-3);
        if (p_disp < 5.0)
            p_disp = 5.0;
        if (s_rate > p_rate + 0.1) {
            double kstar = p_disp / (s_rate - p_rate);
            crossover = (uint64_t)(kstar * 1000.0);
            if (crossover < 512ull)
                crossover = 512ull;
            if (crossover > 65536ull)
                crossover = 65536ull;
        }
    }

    pthread_mutex_lock(&x->sched->mu);
    x->sched->serial_us_per_kslot = s_rate;
    x->sched->parallel_dispatch_us = p_disp;
    x->sched->parallel_us_per_kslot = p_rate;
    x->sched->crossover_slots = crossover;
    x->sched->calibrated = 1;
    pthread_mutex_unlock(&x->sched->mu);

    char cal_buf[160];
    int cn = snprintf(cal_buf, sizeof cal_buf, "%llu %.6f %.6f %.6f", (unsigned long long)crossover,
                      s_rate, p_rate, p_disp);
    if (cn > 0 && (size_t)cn < sizeof cal_buf)
        (void)art_kv_put(x->art, "sched:cal", cal_buf, (size_t)cn);

    return out ? xksm_sched_get_stats(x, out) : XKSM_OK;
}
