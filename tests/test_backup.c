/* test_backup.c: live concurrent WAL writer during xksm_backup, SHA-256 + mode 0600 check,
 * overwrite refusal, and idempotent xksm_merge_from verification. */
#define _POSIX_C_SOURCE 200809L
#include "../src/artichoke/artichoke.h"
#include "test.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void cleanup_db(const char *path)
{
    test_remove_db(path);
}

typedef struct writer_arg {
    const char *path;
    _Atomic int stop;
    int added;
    int errs;
} writer_arg;

static void *wal_writer(void *arg)
{
    writer_arg *a = (writer_arg *)arg;
    xksm *x = NULL;
    if (xksm_open(a->path, &x) != XKSM_OK) {
        a->errs++;
        xksm_close(x);
        return NULL;
    }
    for (int i = 0; i < 80 && !atomic_load(&a->stop); ++i) {
        char text[128];
        snprintf(text, sizeof text, "live concurrent wal writer record number %d", i);
        xksm_memory_in in = {0};
        in.ns = "live";
        in.text = text;
        in.text_len = strlen(text);
        xksm_id id = 0;
        xksm_status rc = xksm_memory_add(x, &in, &id);
        if (rc == XKSM_OK)
            a->added++;
        else if (rc != XKSM_EXISTS)
            a->errs++;
    }
    xksm_close(x);
    return NULL;
}

int main(int argc, char **argv)
{
    const char *src_path = argc > 1 ? argv[1] : "/tmp/test_backup.xksm";
    char bak_path[512], dst_path[512];
    snprintf(bak_path, sizeof bak_path, "%s.snapshot", src_path);
    snprintf(dst_path, sizeof dst_path, "%s.merged", src_path);
    cleanup_db(src_path);
    cleanup_db(bak_path);
    cleanup_db(dst_path);

    xksm *src = NULL;
    CHECK(xksm_open(src_path, &src) == XKSM_OK);
    for (int i = 0; i < 20; ++i) {
        char buf[128];
        snprintf(buf, sizeof buf, "seed memory %d for live backup and merge test", i);
        xksm_memory_in in = {0};
        in.ns = "omp";
        in.text = buf;
        in.text_len = strlen(buf);
        in.event_us = 1700000000000000LL + (int64_t)i * 1000000LL;
        xksm_id id = 0;
        CHECK(xksm_memory_add(src, &in, &id) == XKSM_OK);
    }
    CHECK(xksm_session_touch(src, "omp", "sess-bak-1", "/tmp", 1700000000000000LL) == XKSM_OK);

    /* 1. Concurrent WAL writer running during live xksm_backup(). */
    writer_arg wa = {src_path, 0, 0, 0};
    pthread_t th;
    CHECK(pthread_create(&th, NULL, wal_writer, &wa) == 0);

    xksm_backup_report br = {0};
    CHECK(xksm_backup(src, bak_path, &br) == XKSM_OK);
    atomic_store(&wa.stop, 1);
    pthread_join(th, NULL);
    CHECK(wa.errs == 0);

    /* 2. Verify snapshot size, SHA-256, mode 0600, and internal hash integrity. */
    struct stat st = {0};
    CHECK(stat(bak_path, &st) == 0);
    CHECK((uint64_t)st.st_size == br.bytes && br.bytes > 0);
    CHECK((st.st_mode & 0777) == 0600);
    CHECK(xksm_file_matches(bak_path, br.sha256) == XKSM_OK);

    /* 3. Overwriting an existing dest_path must be refused cleanly. */
    CHECK(xksm_backup(src, bak_path, &br) != XKSM_OK);

    /* 3b. Restore .art archive into a directory and verify every SHA-256 + SHA3-512 hash. */
    char bak_dir[600];
    snprintf(bak_dir, sizeof bak_dir, "%s.restored", bak_path);
    test_remove_db(bak_dir);
    CHECK(art_restore_archive(bak_path, bak_dir) == XKSM_OK);
    xksm *bak = NULL;
    CHECK(xksm_open(bak_dir, &bak) == XKSM_OK);
    xksm_verify_report vr = {0};
    CHECK(xksm_verify(bak, NULL, &vr) == XKSM_OK);
    CHECK(vr.memories >= 20 && vr.memory_bad == 0 && vr.source_bad == 0);
    size_t bak_count = vr.memories;
    xksm_close(bak);
    test_remove_db(bak_dir);

    /* 4. Idempotent xksm_merge_from into a second store with pre-existing unique record. */
    xksm *dst = NULL;
    CHECK(xksm_open(dst_path, &dst) == XKSM_OK);
    {
        xksm_memory_in pre = {0};
        pre.ns = "agy";
        pre.text = "pre-existing destination memory that must survive merge";
        pre.text_len = strlen(pre.text);
        xksm_id pid = 0;
        CHECK(xksm_memory_add(dst, &pre, &pid) == XKSM_OK);
    }

    size_t added1 = 0, skipped1 = 0;
    CHECK(xksm_merge_from(dst, bak_path, &added1, &skipped1) == XKSM_OK);
    CHECK(added1 == bak_count && skipped1 == 0);
    CHECK((size_t)xksm_memory_count(dst, NULL) == bak_count + 1);

    /* Second merge must be strictly idempotent (added == 0). */
    size_t added2 = 99, skipped2 = 0;
    CHECK(xksm_merge_from(dst, bak_path, &added2, &skipped2) == XKSM_OK);
    CHECK(added2 == 0 && skipped2 == bak_count);

    xksm_verify_report dvr = {0};
    CHECK(xksm_verify(dst, NULL, &dvr) == XKSM_OK);
    CHECK(dvr.memory_bad == 0 && dvr.source_bad == 0);

    xksm_close(dst);
    xksm_close(src);
    cleanup_db(src_path);
    cleanup_db(bak_path);
    cleanup_db(dst_path);
    return test_report("test_backup");
}
