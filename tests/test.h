/* test.h: minimal test harness. CHECK records failures and keeps going. */
#ifndef XKSM_TEST_H
#define XKSM_TEST_H

#include "xksm.h"

#include <dirent.h>
#include <stdio.h>
#include <string.h>

static int test_checks, test_failures;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++test_checks;                                                           \
        if (!(cond)) {                                                           \
            ++test_failures;                                                     \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

static inline void test_remove_db(const char *p)
{
    char buf[2048];
    remove(p);
    snprintf(buf, sizeof buf, "%s-wal", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s-shm", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s.ptgt", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s.build.lock", p);
    remove(buf);
    const char *slash = strrchr(p, '/');
    char dir[1024], pre[512];
    snprintf(dir, sizeof dir, "%.*s", slash ? (int)(slash - p) : 1, slash ? p : ".");
    snprintf(pre, sizeof pre, "%s.vidx-", slash ? slash + 1 : p);
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d)))
        if (!strncmp(e->d_name, pre, strlen(pre))) {
            snprintf(buf, sizeof buf, "%s/%s", dir, e->d_name);
            remove(buf);
        }
    if (d)
        closedir(d);
}

static inline int test_report(const char *name)
{
    printf("%s: %d/%d checks passed\n", name, test_checks - test_failures, test_checks);
    return test_failures != 0;
}

#endif
