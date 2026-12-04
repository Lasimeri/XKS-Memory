/* test.h: minimal test harness. CHECK records failures and keeps going. */
#ifndef XKSM_TEST_H
#define XKSM_TEST_H

#include "xksm.h"

#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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
    if (!p || !*p)
        return;
    struct stat st;
    if (stat(p, &st) == 0 && S_ISDIR(st.st_mode)) {
        DIR *d = opendir(p);
        if (d) {
            struct dirent *e;
            char buf[4200];
            while ((e = readdir(d)) != NULL) {
                if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
                    continue;
                int n = snprintf(buf, sizeof buf, "%s/%s", p, e->d_name);
                if (n > 0 && (size_t)n < sizeof buf)
                    unlink(buf);
            }
            closedir(d);
        }
        rmdir(p);
    } else {
        remove(p);
    }
    char buf[2048];
    snprintf(buf, sizeof buf, "%s-wal", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s-shm", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s.ptgt", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s.build.lock", p);
    remove(buf);
}

static inline int test_report(const char *name)
{
    printf("%s: %d/%d checks passed\n", name, test_checks - test_failures, test_checks);
    return test_failures != 0;
}

#endif
