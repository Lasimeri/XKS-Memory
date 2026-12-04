/* test_schema.c: fresh create, idempotent reopen, refusal of a newer schema,
 * constraint enforcement, BM25 sync on insert/delete. argv[1] = scratch store path. */
#define _POSIX_C_SOURCE 200809L
#include "../src/artichoke/artichoke_internal.h"
#include "../src/core/crypto.h"
#include "test.h"

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s scratch.art\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    test_remove_db(path);

    xksm *x = NULL;
    CHECK(xksm_open(path, &x) == XKSM_OK);
    CHECK(xksm_schema_version(x) == XKSM_SCHEMA_VERSION);
    xksm_close(x);

    /* reopen: idempotent, same schema version */
    CHECK(xksm_open(path, &x) == XKSM_OK);
    CHECK(xksm_schema_version(x) == XKSM_SCHEMA_VERSION);

    /* constraints: bad category rejected */
    xksm_memory_in bad = {.category = (xksm_category)9, .text = "x", .text_len = 1};
    xksm_id bid = 0;
    CHECK(xksm_memory_add(x, &bad, &bid) == XKSM_EINVAL);

    /* BM25 sync: insert, search, delete, verify gone */
    xksm_memory_in ok = {.category = XKSM_CAT_SEMANTIC, .text = "compile with sm_86", .text_len = 18};
    xksm_id id = 0;
    CHECK(xksm_memory_add(x, &ok, &id) == XKSM_OK && id == 1);
    xksm_search_result sr;
    CHECK(xksm_search(x, "sm_86", NULL, &sr) == XKSM_OK && sr.count == 1 && sr.hits[0].id == id);
    xksm_search_free(&sr);
    CHECK(xksm_lex_rebuild(x) == XKSM_OK);
    CHECK(xksm_search(x, "sm_86", NULL, &sr) == XKSM_OK && sr.count == 1 && sr.hits[0].id == id);
    xksm_search_free(&sr);
    CHECK(xksm_memory_delete(x, id) == XKSM_OK);
    CHECK(xksm_search(x, "sm_86", NULL, &sr) == XKSM_OK && sr.count == 0);
    xksm_search_free(&sr);
    xksm_close(x);

    /* a store from the future (schema = 99) is refused, not downgraded */
    for (int i = 0; i < 2; ++i) {
        char sp[1024];
        snprintf(sp, sizeof sp, "%s/super.%d", path, i);
        int fd = open(sp, O_RDWR);
        CHECK(fd >= 0);
        if (fd >= 0) {
            art_superblock sb;
            CHECK(pread(fd, &sb, sizeof sb, 0) == (ssize_t)sizeof sb);
            sb.schema = 99u;
            xksm__sha3_512(&sb, offsetof(art_superblock, sha3_512), sb.sha3_512);
            CHECK(pwrite(fd, &sb, sizeof sb, 0) == (ssize_t)sizeof sb);
            close(fd);
        }
    }
    CHECK(xksm_open(path, &x) == XKSM_ESCHEMA);
    CHECK(strstr(xksm_errmsg(x), "newer") != NULL);
    xksm_close(x);

    test_remove_db(path);
    return test_report("schema");
}
