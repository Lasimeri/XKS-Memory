/* scheduler.h: Phase 12 adaptive cost scheduler & retrieval controller (internal). */
#ifndef XKSM_SCHEDULER_H
#define XKSM_SCHEDULER_H

#include "xksm.h"

#include <stddef.h>
#include <stdint.h>

typedef struct xksm_sched xksm_sched;

typedef struct xksm_sched_plan {
    int use_parallel_vec;        /* 1 = use recall worker pool; 0 = run inline serial */
    int use_concurrent_lex;      /* 1 = spawn pthread for lexical side; 0 = serial */
    int skip_port;               /* 1 = skip semantic port expansion (exact code id / budget) */
    int allow_vec_early_skip;    /* 1 = budget_us allows skipping vec if lex is decisive */
    int is_code_ident_query;     /* 1 = branchless LUT detected exact identifier/path query */
    uint64_t serial_crossover;   /* current measured serial->parallel slot crossover N* */
    uint32_t plan_flags;         /* XKSM_PLAN_* bitmask */
    double est_lex_us;
    double est_vec_us;
    double est_port_us;
} xksm_sched_plan;

xksm_sched *xksm__sched_create(void);
void xksm__sched_destroy(xksm_sched *sc);
void xksm__sched_load_kv(xksm *x);

/* Branchless 256-byte LUT query-shape classifier + measured cost plan. */
void xksm__sched_plan(xksm *x, const char *query, int want_lex, int want_vec, int has_port,
                      uint64_t budget_us, xksm_sched_plan *out);

/* Record a measured stage execution or intentional stage skip (thread-safe). */
void xksm__sched_record(xksm_sched *sc, xksm_stage_id stage, double elapsed_us, uint64_t items);
void xksm__sched_record_skip(xksm_sched *sc, xksm_stage_id stage);
void xksm__sched_record_query(xksm_sched *sc, uint32_t plan_flags, double total_us);

/* Current measured serial->parallel F16 vector crossover (slots). */
uint64_t xksm__sched_crossover(const xksm_sched *sc);

#endif /* XKSM_SCHEDULER_H */
