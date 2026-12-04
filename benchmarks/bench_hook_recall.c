/* bench_hook_recall.c: A/B benchmark for cold-open hook recall and warm MCP/TUI recall
 * on a real store (read-only, zero writes).
 * Usage: bench_hook_recall <store> [ns] [query] [runs] */
#define _POSIX_C_SOURCE 200809L
#include "xksm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void summarize(const char *label, double *ms, size_t n, size_t hits)
{
    qsort(ms, n, sizeof *ms, cmp_double);
    double med = n & 1 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
    printf("%-22s min %7.2f ms  median %7.2f ms  max %7.2f ms  hits %zu\n",
           label, ms[0], med, ms[n - 1], hits);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: bench_hook_recall <store> [ns] [query] [runs]\n");
        return 2;
    }
    const char *store = argv[1];
    const char *ns = argc > 2 && *argv[2] ? argv[2] : "agy";
    const char *query = argc > 3 && *argv[3]
                            ? argv[3]
                            : "Xeon Phi KNC MVEX mplayer GitHub commit";
    size_t runs = argc > 4 ? (size_t)strtoull(argv[4], NULL, 10) : 7;
    if (runs < 1)
        runs = 1;
    if (runs > 100)
        runs = 100;

    double *cold_ms = calloc(runs, sizeof *cold_ms);
    double *warm_ms = calloc(runs, sizeof *warm_ms);
    if (!cold_ms || !warm_ms) {
        free(cold_ms);
        free(warm_ms);
        return 1;
    }

    xksm_hybrid_opts ho = {0};
    ho.ns = ns;
    ho.limit = 6;
    size_t last_hits = 0;

    printf("store=%s ns=%s runs=%zu version=%s simd=%s\n",
           store, ns, runs, xksm_version(), xksm_simd_name());

    /* Cold open + single recall (simulates short-lived hook invocation). */
    for (size_t i = 0; i < runs; ++i) {
        double t0 = now_ms();
        xksm *x = NULL;
        if (xksm_open(store, &x) != XKSM_OK) {
            fprintf(stderr, "open failed: %s\n", xksm_errmsg(x));
            xksm_close(x);
            free(cold_ms);
            free(warm_ms);
            return 1;
        }
        xksm_hybrid_result r = {0};
        xksm_status rc = xksm_semantic_recall(x, query, NULL, &ho, &r);
        last_hits = r.count;
        xksm_hybrid_free(&r);
        xksm_close(x);
        cold_ms[i] = now_ms() - t0;
        if (rc != XKSM_OK) {
            fprintf(stderr, "cold recall failed: %d\n", (int)rc);
            free(cold_ms);
            free(warm_ms);
            return 1;
        }
    }
    summarize("cold open+recall", cold_ms, runs, last_hits);

    /* Warm repeated recall on one open handle (simulates MCP / TUI). */
    xksm *w = NULL;
    if (xksm_open(store, &w) != XKSM_OK) {
        fprintf(stderr, "open failed: %s\n", xksm_errmsg(w));
        xksm_close(w);
        free(cold_ms);
        free(warm_ms);
        return 1;
    }
    {
        xksm_hybrid_result prime = {0};
        (void)xksm_semantic_recall(w, query, NULL, &ho, &prime);
        xksm_hybrid_free(&prime);
    }
    for (size_t i = 0; i < runs; ++i) {
        double t0 = now_ms();
        xksm_hybrid_result r = {0};
        xksm_status rc = xksm_semantic_recall(w, query, NULL, &ho, &r);
        last_hits = r.count;
        xksm_hybrid_free(&r);
        warm_ms[i] = now_ms() - t0;
        if (rc != XKSM_OK) {
            fprintf(stderr, "warm recall failed: %d\n", (int)rc);
            xksm_close(w);
            free(cold_ms);
            free(warm_ms);
            return 1;
        }
    }
    xksm_close(w);
    summarize("warm recall", warm_ms, runs, last_hits);

    free(cold_ms);
    free(warm_ms);
    return 0;
}
