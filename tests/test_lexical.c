/* test_lexical.c: native Artichoke BM25 retrieval: match modes, identifiers, prefixes, filters,
 * state exclusion, ranking, snippets, RAW errors, hostile input, and lex.inv vs live-tail parity. */
#define _POSIX_C_SOURCE 200809L
#include "../src/artichoke/artichoke_internal.h"
#include "test.h"

#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static xksm_id add(xksm *x, const char *ns, xksm_category cat, const char *t)
{
    xksm_memory_in in = {0};
    in.ns = ns;
    in.category = cat;
    in.text = t;
    in.text_len = strlen(t);
    xksm_id id = 0;
    return xksm_memory_add(x, &in, &id) == XKSM_OK ? id : 0;
}

static int run(xksm *x, const char *q, xksm_match m, const char *ns, uint32_t cats,
               xksm_id *ids, xksm_search_result *keep)
{
    xksm_search_opts o = {ns, cats, m, 10, 0};
    xksm_search_result r;
    if (xksm_search(x, q, &o, &r) != XKSM_OK)
        return -1;
    for (size_t i = 0; i < r.count && ids; ++i)
        ids[i] = r.hits[i].id;
    int n = (int)r.count;
    if (keep)
        *keep = r;
    else
        xksm_search_free(&r);
    return n;
}

static int has(const xksm_id *ids, int n, xksm_id id)
{
    for (int i = 0; i < n; ++i)
        if (ids[i] == id)
            return 1;
    return 0;
}

static void set_state_on_disk(const char *store_dir, xksm_id id, uint8_t st)
{
    char mp[1024];
    snprintf(mp, sizeof mp, "%s/meta_hot.idx", store_dir);
    int fd = open(mp, O_RDWR);
    CHECK(fd >= 0);
    if (fd >= 0) {
        art_meta_hot mh;
        off_t off = (off_t)((uint64_t)(id - 1) * sizeof mh);
        CHECK(pread(fd, &mh, sizeof mh, off) == (ssize_t)sizeof mh);
        mh.state = st;
        CHECK(pwrite(fd, &mh, sizeof mh, off) == (ssize_t)sizeof mh);
        close(fd);
    }
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    test_remove_db(argv[1]);
    xksm *x = NULL;
    CHECK(xksm_open(argv[1], &x) == XKSM_OK);
    xksm_id a = add(x, NULL, XKSM_CAT_SEMANTIC, "build libxksm.so with sm_86 on the 3090 Ti");
    xksm_id b = add(x, NULL, XKSM_CAT_PROCEDURAL, "run ctest after every build");
    xksm_id c = add(x, "proj", XKSM_CAT_SEMANTIC, "the 3090 Ti has 24 GB of GDDR6X");
    xksm_id d = add(x, NULL, XKSM_CAT_SEMANTIC, "ctest must pass under ThreadSanitizer");
    xksm_id e = add(x, NULL, XKSM_CAT_EPISODIC, "deleted memory secretword");
    xksm_id f = add(x, NULL, XKSM_CAT_SEMANTIC, "old fact supersededmarker");
    CHECK(a && b && c && d && e && f);
    CHECK(xksm_memory_delete(x, e) == XKSM_OK);
    xksm_close(x);
    set_state_on_disk(argv[1], f, XKSM_STATE_SUPERSEDED);
    CHECK(xksm_open(argv[1], &x) == XKSM_OK);
    CHECK(xksm_lex_rebuild(x) == XKSM_OK);

    xksm_id ids[16];
    int n;
    n = run(x, "3090 ctest", XKSM_MATCH_ANY, NULL, 0, ids, NULL);
    CHECK(n == 4 && has(ids, n, a) && has(ids, n, b) && has(ids, n, c) && has(ids, n, d));
    CHECK(run(x, "3090 ctest", XKSM_MATCH_ALL, NULL, 0, ids, NULL) == 0);
    n = run(x, "3090 Ti", XKSM_MATCH_ALL, NULL, 0, ids, NULL);
    CHECK(n == 2 && has(ids, n, a) && has(ids, n, c));
    n = run(x, "libxksm.so", XKSM_MATCH_ANY, NULL, 0, ids, NULL);
    CHECK(n == 1 && ids[0] == a);
    n = run(x, "sm_86", XKSM_MATCH_ANY, NULL, 0, ids, NULL);
    CHECK(n == 1 && ids[0] == a);
    n = run(x, "Thread*", XKSM_MATCH_ANY, NULL, 0, ids, NULL);
    CHECK(n == 1 && ids[0] == d);

    /* filters */
    n = run(x, "3090", XKSM_MATCH_ANY, "proj", 0, ids, NULL);
    CHECK(n == 1 && ids[0] == c);
    n = run(x, "ctest", XKSM_MATCH_ANY, NULL, 1u << XKSM_CAT_PROCEDURAL, ids, NULL);
    CHECK(n == 1 && ids[0] == b);

    /* deleted and superseded memories are never returned */
    CHECK(run(x, "secretword", XKSM_MATCH_ANY, NULL, 0, ids, NULL) == 0);
    CHECK(run(x, "supersededmarker", XKSM_MATCH_ANY, NULL, 0, ids, NULL) == 0);

    /* ranking + snippets */
    xksm_search_result r;
    n = run(x, "3090 Ti 24 GB", XKSM_MATCH_ANY, NULL, 0, ids, &r);
    CHECK(n == 2 && r.hits[0].id == c && r.hits[0].score >= r.hits[1].score);
    xksm_search_free(&r);
    n = run(x, "ctest", XKSM_MATCH_ANY, NULL, 1u << XKSM_CAT_PROCEDURAL, ids, &r);
    CHECK(n == 1 && r.hits[0].snippet && strstr(r.hits[0].snippet, "[ctest]") != NULL);
    xksm_search_free(&r);

    /* RAW: syntax honoured, malformed syntax returns XKSM_EINVAL */
    n = run(x, "3090 NOT ctest", XKSM_MATCH_RAW, NULL, 0, ids, NULL);
    CHECK(n == 2 && has(ids, n, a) && has(ids, n, c));
    xksm_search_opts raw = {NULL, 0, XKSM_MATCH_RAW, 10, 0};
    CHECK(xksm_search(x, "ctest AND NOT", &raw, &r) == XKSM_EINVAL);
    CHECK(r.count == 0 && r.hits == NULL);

    /* hostile input in quoted modes */
    const char *hostile[] = {"NEAR(a b) \" - OR AND (", "\"", "ctest\" OR \"3090", "*", "-ctest",
                             "{text}: ctest", "a\"\"b", "---*", "***", "!!!*", "---* ctest"};
    int errors = 0;
    for (size_t i = 0; i < sizeof hostile / sizeof *hostile; ++i) {
        xksm_search_opts any = {NULL, 0, XKSM_MATCH_ANY, 10, 0};
        xksm_status s = xksm_search(x, hostile[i], &any, &r);
        errors += s != XKSM_OK && s != XKSM_EINVAL;
        if (s == XKSM_OK)
            xksm_search_free(&r);
    }
    CHECK(errors == 0);
    n = run(x, "---* *** ctest", XKSM_MATCH_ANY, NULL, 0, ids, NULL);
    CHECK(n == 2 && has(ids, n, b) && has(ids, n, d));
    n = run(x, "ctest\" OR \"3090", XKSM_MATCH_ALL, NULL, 0, ids, NULL);
    CHECK(n == 0);

    /* limits and validation */
    xksm_search_opts any = {NULL, 0, XKSM_MATCH_ANY, 10, 0};
    CHECK(xksm_search(x, "   ", &any, &r) == XKSM_EINVAL);
    CHECK(xksm_search(x, "bad \xC0\x80", &any, &r) == XKSM_EINVAL);
    char many[1024] = {0};
    for (int i = 0; i < 80; ++i)
        strcat(many, i == 79 ? "ctest " : "zz ");
    CHECK(xksm_search(x, many, &any, &r) == XKSM_OK);
    CHECK(r.count == 0);
    xksm_search_free(&r);

    /* 3,000-doc filtered parity: live tail (before lex_rebuild) == indexed lex.inv (after rebuild) */
    xksm_close(x);
    test_remove_db(argv[1]);
    CHECK(xksm_open(argv[1], &x) == XKSM_OK);
    uint64_t rr = 0x2545F4914F6CDD1Du;
#define NEXT() (rr ^= rr << 13, rr ^= rr >> 7, rr ^= rr << 17, rr)
    static const char *const nss[3] = {"n0", "n1", "n2"};
    enum { NM = 3000 };
    {
        static xksm_memory_in in[NM];
        static char txt[NM][160];
        static xksm_id mid[NM];
        static xksm_status mst[NM];
        for (int i = 0; i < NM; ++i) {
            int o = snprintf(txt[i], sizeof txt[i], "u%05d", i);
            int words = 6 + (int)(NEXT() % 7);
            for (int w = 0; w < words; ++w)
                o += snprintf(txt[i] + o, sizeof txt[i] - (size_t)o, " w%02d", (int)(NEXT() % 40));
            in[i].ns = nss[NEXT() % 3];
            in[i].category = (xksm_category)(NEXT() % 6);
            in[i].text = txt[i];
            in[i].text_len = (size_t)o;
        }
        CHECK(xksm_memory_add_batch(x, in, NM, mid, mst) == XKSM_OK);
    }

    /* Snapshot 100 queries on live tail, rebuild lex.inv, and verify identical rankings! */
    struct {
        char q[64];
        const char *ns;
        uint32_t cats;
        xksm_match m;
        size_t lim;
        xksm_search_result tail_res;
    } qs[100];
    for (int t = 0; t < 100; ++t) {
        int nw = 1 + (int)(NEXT() % 3), o = 0;
        qs[t].m = NEXT() % 2 ? XKSM_MATCH_ALL : XKSM_MATCH_ANY;
        for (int w = 0; w < nw; ++w)
            o += snprintf(qs[t].q + o, sizeof qs[t].q - (size_t)o, "%sw%02d", w ? " " : "",
                          (int)(NEXT() % 40));
        qs[t].ns = NEXT() % 2 ? nss[NEXT() % 3] : NULL;
        qs[t].cats = NEXT() % 2 ? (uint32_t)(1 + NEXT() % 63) : 0;
        qs[t].lim = 1 + (size_t)(NEXT() % 20);
        xksm_search_opts so = {qs[t].ns, qs[t].cats, qs[t].m, qs[t].lim, 0};
        CHECK(xksm_search(x, qs[t].q, &so, &qs[t].tail_res) == XKSM_OK);
    }
    CHECK(xksm_lex_rebuild(x) == XKSM_OK);
    int diffs = 0;
    for (int t = 0; t < 100; ++t) {
        xksm_search_opts so = {qs[t].ns, qs[t].cats, qs[t].m, qs[t].lim, 0};
        xksm_search_result idx_res;
        CHECK(xksm_search(x, qs[t].q, &so, &idx_res) == XKSM_OK);
        if (idx_res.count != qs[t].tail_res.count) {
            ++diffs;
        } else {
            for (size_t k = 0; k < idx_res.count; ++k)
                if (idx_res.hits[k].id != qs[t].tail_res.hits[k].id ||
                    fabs(idx_res.hits[k].score - qs[t].tail_res.hits[k].score) > 1e-6)
                    ++diffs;
        }
        xksm_search_free(&idx_res);
        xksm_search_free(&qs[t].tail_res);
    }
    printf("lex.inv vs live-tail BM25 exact parity: %d diffs over 100 filtered queries\n", diffs);
    CHECK(diffs == 0);

    xksm_close(x);
    test_remove_db(argv[1]);
    return test_report("lexical");
}
