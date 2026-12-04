/* test_concurrency.c: multi-handle WAL open/migration race, read-only recall guarantee,
 * cross-handle vector/semantic invalidation, and concurrent snapshot writers. */
#define _POSIX_C_SOURCE 200809L
#include "test.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void cleanup_db(const char *path)
{
    char p[512];
    remove(path);
    snprintf(p, sizeof p, "%s-wal", path);
    remove(p);
    snprintf(p, sizeof p, "%s-shm", path);
    remove(p);
    snprintf(p, sizeof p, "%s.ptgt", path);
    remove(p);
}

typedef struct open_race_arg {
    const char *path;
    pthread_barrier_t *bar;
    xksm_status rc;
    int schema;
} open_race_arg;

static void *open_race_worker(void *arg)
{
    open_race_arg *a = (open_race_arg *)arg;
    pthread_barrier_wait(a->bar);
    xksm *x = NULL;
    a->rc = xksm_open(a->path, &x);
    a->schema = x ? xksm_schema_version(x) : -1;
    if (a->rc == XKSM_OK && x) {
        char buf[64];
        snprintf(buf, sizeof buf, "concurrent open probe %p", (void *)a);
        xksm_memory_in in = {0};
        in.ns = "race";
        in.text = buf;
        in.text_len = strlen(buf);
        xksm_id id = 0;
        xksm_status ar = xksm_memory_add(x, &in, &id);
        if (ar != XKSM_OK && ar != XKSM_EXISTS)
            a->rc = ar;
    }
    xksm_close(x);
    return NULL;
}

typedef struct snap_arg {
    const char *path;
    const float *q;
    size_t dim;
    xksm_status rc;
    size_t hits;
} snap_arg;

static void *snap_reader(void *arg)
{
    snap_arg *a = (snap_arg *)arg;
    xksm *x = NULL;
    a->rc = xksm_open(a->path, &x);
    if (a->rc != XKSM_OK) {
        xksm_close(x);
        return NULL;
    }
    xksm_vector_opts vo = {0};
    vo.ns = "alpha";
    vo.limit = 5;
    xksm_search_result r = {0};
    a->rc = xksm_vector_search(x, "m-conc", a->q, a->dim, &vo, &r);
    a->hits = r.count;
    xksm_search_free(&r);
    xksm_close(x);
    return NULL;
}

static void make_unit_vec(float *v, size_t d, uint32_t seed)
{
    double s = 0.0;
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < d; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        float f = (float)((int32_t)(x & 0xffffu) - 32768) / 32768.0f;
        v[i] = f;
        s += (double)f * (double)f;
    }
    float inv = (float)(1.0 / sqrt(s > 0.0 ? s : 1.0));
    for (size_t i = 0; i < d; ++i)
        v[i] *= inv;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/tmp/test_concurrency.xksm";
    cleanup_db(path);

    /* 1. Simultaneous open + schema migration race across 8 threads on fresh DB. */
    {
        enum { NW = 8 };
        pthread_t th[NW];
        open_race_arg args[NW];
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, NW);
        for (int i = 0; i < NW; ++i) {
            args[i].path = path;
            args[i].bar = &bar;
            args[i].rc = XKSM_EIO;
            args[i].schema = -1;
            CHECK(pthread_create(&th[i], NULL, open_race_worker, &args[i]) == 0);
        }
        for (int i = 0; i < NW; ++i) {
            pthread_join(th[i], NULL);
            CHECK(args[i].rc == XKSM_OK);
            CHECK(args[i].schema == XKSM_SCHEMA_VERSION);
        }
        pthread_barrier_destroy(&bar);
    }

    /* 2. Cross-handle vindex staleness + read-only change_counter stability. */
    {
        xksm *a = NULL, *b = NULL;
        CHECK(xksm_open(path, &a) == XKSM_OK);
        CHECK(xksm_open(path, &b) == XKSM_OK);

        enum { DIM = 32 };
        float v1[DIM], v2[DIM];
        make_unit_vec(v1, DIM, 101u);
        make_unit_vec(v2, DIM, 202u);

        xksm_memory_in in1 = {0};
        in1.ns = "alpha";
        in1.text = "initial alpha vector memory for cross-handle test";
        in1.text_len = strlen(in1.text);
        xksm_id id1 = 0;
        CHECK(xksm_memory_add(a, &in1, &id1) == XKSM_OK);
        CHECK(xksm_vector_put(a, id1, "m-conc", v1, DIM) == XKSM_OK);

        /* Warm handle A's cached vindex. */
        xksm_vector_opts vo = {0};
        vo.ns = "alpha";
        vo.limit = 5;
        xksm_search_result r = {0};
        CHECK(xksm_vector_search(a, "m-conc", v1, DIM, &vo, &r) == XKSM_OK);
        CHECK(r.count == 1 && r.hits[0].id == id1);
        xksm_search_free(&r);

        /* Read-only search on fresh handle B must NOT advance change_counter on A. */
        int64_t cc_before = xksm_change_counter(a);
        CHECK(cc_before >= 0);
        CHECK(xksm_vector_search(b, "m-conc", v1, DIM, &vo, &r) == XKSM_OK);
        CHECK(r.count == 1);
        xksm_search_free(&r);
        int64_t cc_after = xksm_change_counter(a);
        CHECK(cc_after == cc_before);

        /* Handle B writes a new memory + vector; long-lived handle A must see it! */
        xksm_memory_in in2 = {0};
        in2.ns = "alpha";
        in2.text = "external writer vector memory added by handle B";
        in2.text_len = strlen(in2.text);
        xksm_id id2 = 0;
        CHECK(xksm_memory_add(b, &in2, &id2) == XKSM_OK);
        CHECK(xksm_vector_put(b, id2, "m-conc", v2, DIM) == XKSM_OK);

        CHECK(xksm_vector_search(a, "m-conc", v2, DIM, &vo, &r) == XKSM_OK);
        CHECK(r.count == 2);
        CHECK(r.hits[0].id == id2);
        xksm_search_free(&r);

        /* 3. Concurrent multi-thread snapshot readers in one process (no .tmp collision). */
        enum { NR = 6 };
        pthread_t rth[NR];
        snap_arg ra[NR];
        for (int i = 0; i < NR; ++i) {
            ra[i].path = path;
            ra[i].q = v2;
            ra[i].dim = DIM;
            ra[i].rc = XKSM_EIO;
            ra[i].hits = 0;
            CHECK(pthread_create(&rth[i], NULL, snap_reader, &ra[i]) == 0);
        }
        for (int i = 0; i < NR; ++i) {
            pthread_join(rth[i], NULL);
            CHECK(ra[i].rc == XKSM_OK);
            CHECK(ra[i].hits == 2);
        }

        xksm_verify_report vr = {0};
        CHECK(xksm_verify(a, NULL, &vr) == XKSM_OK);
        CHECK(vr.memory_bad == 0 && vr.source_bad == 0);

        xksm_close(a);
        xksm_close(b);
    }

    cleanup_db(path);
    return test_report("test_concurrency");
}
