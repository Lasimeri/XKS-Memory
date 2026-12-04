/* test_memory.c: add / get / dedup / validation / persistence / delete, and a byte scan
 * of text.slab proving a deleted memory's text is physically zero-wiped from disk.
 * argv[1] = scratch Artichoke store path. */
#include "sha256.h"
#include "test.h"

#include <stdlib.h>
#include <string.h>

static xksm_status add(xksm *x, const char *ns, const char *text, xksm_id *id)
{
    xksm_memory_in in = {0};
    in.ns = ns;
    in.category = XKSM_CAT_SEMANTIC;
    in.text = text;
    in.text_len = strlen(text);
    return xksm_memory_add(x, &in, id);
}

static long count_in_file(const char *path, const char *needle)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    long hits = 0;
    if (b && fread(b, 1, (size_t)n, f) == (size_t)n) {
        size_t k = strlen(needle);
        for (long i = 0; i + (long)k <= n; ++i)
            hits += memcmp(b + i, needle, k) == 0;
    }
    free(b);
    fclose(f);
    return hits;
}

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

    /* add + normalization + get */
    xksm_id a = 0, b = 0, c = 0;
    CHECK(add(x, NULL, "  \t build flags: sm_86\r\nuse -O3  \n", &a) == XKSM_OK);
    CHECK(a > 0);
    xksm_memory m;
    CHECK(xksm_memory_get(x, a, &m) == XKSM_OK);
    CHECK(m.text && !strcmp(m.text, "build flags: sm_86\nuse -O3"));
    CHECK(m.text_len == strlen("build flags: sm_86\nuse -O3"));
    CHECK(m.ns && !strcmp(m.ns, "default"));
    CHECK(m.category == XKSM_CAT_SEMANTIC && m.state == XKSM_STATE_ACTIVE);
    CHECK(m.importance == 0.5 && m.event_us == XKSM_TIME_NONE && m.pinned == 0);
    CHECK(m.created_us > 1700000000000000 && m.created_us == m.modified_us);
    uint8_t want[32];
    xksm__sha256(m.text, m.text_len, want);
    CHECK(!memcmp(m.checksum, want, 32));
    xksm_memory_free(&m);

    /* dedup within a namespace, not across namespaces */
    CHECK(add(x, "default", "build flags: sm_86\r\nuse -O3", &b) == XKSM_EXISTS);
    CHECK(b == a);
    CHECK(add(x, "project-a", "build flags: sm_86\nuse -O3", &c) == XKSM_OK);
    CHECK(c > 0 && c != a);

    /* validation */
    xksm_id z;
    const char *bad_utf8[] = {"\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE2\x82",
                              "\x80", "ok \xFF"};
    for (size_t i = 0; i < sizeof bad_utf8 / sizeof *bad_utf8; ++i)
        CHECK(add(x, NULL, bad_utf8[i], &z) == XKSM_EINVAL);
    CHECK(add(x, NULL, "euro \xE2\x82\xAC clef \xF0\x9D\x84\x9E e \xC3\xA9", &z) == XKSM_OK);
    CHECK(add(x, NULL, " \r\n\t ", &z) == XKSM_EINVAL);
    xksm_memory_in in = {0};
    in.text = "x";
    in.text_len = 1;
    in.category = (xksm_category)7;
    CHECK(xksm_memory_add(x, &in, &z) == XKSM_EINVAL);
    in.category = XKSM_CAT_EPISODIC;
    in.importance = 1.5;
    CHECK(xksm_memory_add(x, &in, &z) == XKSM_EINVAL);

    /* batch: fresh, in-batch duplicate, invalid UTF-8, duplicate of a stored memory, fresh */
    {
        const char *t[5] = {"batch item one", "batch item one", "bad \xC0\x80",
                            "build flags: sm_86\nuse -O3", "batch item two"};
        xksm_memory_in bin[5] = {{0}};
        xksm_id ids[5];
        xksm_status st[5];
        for (int i = 0; i < 5; ++i) {
            bin[i].category = XKSM_CAT_PROJECT;
            bin[i].text = t[i];
            bin[i].text_len = strlen(t[i]);
        }
        CHECK(xksm_memory_add_batch(x, bin, 5, ids, st) == XKSM_OK);
        CHECK(st[0] == XKSM_OK && ids[0] > 0);
        CHECK(st[1] == XKSM_EXISTS && ids[1] == ids[0]);
        CHECK(st[2] == XKSM_EINVAL && ids[2] == 0);
        CHECK(st[3] == XKSM_EXISTS && ids[3] == a);
        CHECK(st[4] == XKSM_OK && ids[4] > ids[0]);
        CHECK(xksm_memory_add_batch(x, NULL, 0, NULL, NULL) == XKSM_OK);
    }

    /* persistence across close / reopen */
    const char *marker = "zqxmarker7731 unique words";
    xksm_id d = 0;
    CHECK(add(x, "project-a", marker, &d) == XKSM_OK);
    xksm_close(x);
    CHECK(xksm_open(path, &x) == XKSM_OK);
    CHECK(xksm_memory_get(x, d, &m) == XKSM_OK);
    CHECK(m.text && !strcmp(m.text, marker));
    xksm_memory_free(&m);

    char tslab[1024];
    snprintf(tslab, sizeof tslab, "%s/text.slab", path);
    long before = count_in_file(tslab, "zqxmarker7731");
    printf("marker occurrences before delete: text.slab %ld\n", before);
    CHECK(before > 0);

    /* delete: gone from store, BM25 index, and physically wiped from text.slab */
    CHECK(xksm_memory_delete(x, d) == XKSM_OK);
    CHECK(xksm_memory_get(x, d, &m) == XKSM_ENOTFOUND);
    CHECK(xksm_memory_delete(x, d) == XKSM_ENOTFOUND);
    xksm_search_result sr;
    CHECK(xksm_search(x, "zqxmarker7731", NULL, &sr) == XKSM_OK && sr.count == 0);
    xksm_search_free(&sr);
    xksm_close(x);

    long in_slab = count_in_file(tslab, "zqxmarker7731");
    printf("deleted marker occurrences: text.slab %ld\n", in_slab);
    CHECK(in_slab == 0);
    CHECK(count_in_file(tslab, "build flags: sm_86") > 0);

    test_remove_db(path);
    return test_report("memory");
}
