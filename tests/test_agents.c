/* test_agents.c: the library side of agent-harness memory: kv state, the session registry
 * and forgetting a session, import header + event time, the mapped vector-index snapshot
 * (results equal to a store without snapshots: after a full snapshot, after appends to the
 * tail, after a destructive replace; files removed on delete), the fold-in watermark, and
 * recall without a word-vector table. argv[1] = scratch database path. */
#define _POSIX_C_SOURCE 200809L /* setenv */
#include "test.h"

#include <sqlite3.h>

#include <dirent.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void remove_db(const char *p)
{
    char buf[2048];
    remove(p);
    snprintf(buf, sizeof buf, "%s-wal", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s-shm", p);
    remove(buf);
    snprintf(buf, sizeof buf, "%s.ptgt", p);
    remove(buf);
    /* snapshots: <path>.vidx-<hash> */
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

static int snapshots(const char *p)
{
    const char *slash = strrchr(p, '/');
    char dir[1024], pre[512];
    snprintf(dir, sizeof dir, "%.*s", slash ? (int)(slash - p) : 1, slash ? p : ".");
    snprintf(pre, sizeof pre, "%s.vidx-", slash ? slash + 1 : p);
    int n = 0;
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d)))
        n += !strncmp(e->d_name, pre, strlen(pre));
    if (d)
        closedir(d);
    return n;
}

static uint64_t rng = 0x853c49e6748fea9bu;
static float unif(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)((double)(rng >> 11) * (1.0 / 9007199254740992.0)) - 0.5f;
}

enum { DIM = 32 };

/* the same query against snapshot and no-snapshot handles must give the same hits */
static int same_results(const char *path, const float *q)
{
    xksm *a = NULL, *b = NULL;
    xksm_search_result ra, rb;
    xksm_vector_opts vo = {NULL, 0, 25, 0};
    int same = 0;
    if (xksm_open(path, &a) == XKSM_OK &&
        xksm_vector_search(a, "m", q, DIM, &vo, &ra) == XKSM_OK) { /* snapshot path */
        setenv("XKSM_NO_VIDX", "1", 1);
        if (xksm_open(path, &b) == XKSM_OK &&
            xksm_vector_search(b, "m", q, DIM, &vo, &rb) == XKSM_OK) {
            same = ra.count == rb.count && ra.count > 0;
            for (size_t i = 0; same && i < ra.count; ++i)
                same = ra.hits[i].id == rb.hits[i].id && fabs(ra.hits[i].score - rb.hits[i].score) < 1e-6;
            xksm_search_free(&rb);
        }
        unsetenv("XKSM_NO_VIDX");
        xksm_search_free(&ra);
    }
    xksm_close(a);
    xksm_close(b);
    return same;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const char *P = argv[1];
    remove_db(P);
    xksm *x = NULL;
    CHECK(xksm_open(P, &x) == XKSM_OK);
    CHECK(xksm_schema_version(x) == XKSM_SCHEMA_VERSION);

    /* kv */
    char v[64];
    size_t vl = 0;
    int64_t c = 0;
    CHECK(xksm_kv_get(x, "k", v, sizeof v, &vl) == XKSM_ENOTFOUND);
    CHECK(xksm_kv_put(x, "k", "value-1", 7) == XKSM_OK);
    CHECK(xksm_kv_get(x, "k", v, sizeof v, &vl) == XKSM_OK && vl == 7 && !memcmp(v, "value-1", 7));
    CHECK(xksm_kv_get(x, "k", v, 3, &vl) == XKSM_OK && vl == 7 && !memcmp(v, "val", 3));
    CHECK(xksm_kv_add(x, "n", 5, &c) == XKSM_OK && c == 5);
    CHECK(xksm_kv_add(x, "n", -2, &c) == XKSM_OK && c == 3);
    CHECK(xksm_kv_delete(x, "n") == XKSM_OK && xksm_kv_get(x, "n", v, sizeof v, &vl) == XKSM_ENOTFOUND);

    /* import header and event time on every chunk; source info */
    {
        static char big[6000];
        size_t k = 0;
        for (int p = 0; p < 12; ++p)
            k += (size_t)snprintf(big + k, sizeof big - k, "paragraph %d %s\n\n", p,
                                  "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
                                  "nu xi omicron pi rho sigma tau upsilon phi chi psi omega");
        xksm_import_opts o = {0};
        o.category = XKSM_CAT_EPISODIC;
        o.chunk_target = 256;
        o.event_us = 1700000000123456;
        o.header = "HDR line\n";
        xksm_import_result r;
        CHECK(xksm_import_buffer(x, "xksm-turn://h1/s1/user/1", big, k, &o, &r) == XKSM_OK);
        CHECK(r.chunks > 2 && r.added == r.chunks);
        int all = 1;
        for (xksm_id id = 1; id <= (xksm_id)r.added; ++id) {
            xksm_memory m;
            if (xksm_memory_get(x, id, &m) != XKSM_OK) {
                all = 0;
                continue;
            }
            all &= !strncmp(m.text, "HDR line\n", 9) && m.event_us == 1700000000123456;
            xksm_memory_free(&m);
        }
        CHECK(all);
        char uri[128];
        int64_t imp = 0;
        CHECK(xksm_source_info(x, r.source_id, uri, sizeof uri, &imp) == XKSM_OK &&
              !strcmp(uri, "xksm-turn://h1/s1/user/1") && imp > 0);
        CHECK(xksm_source_info(x, 999, uri, sizeof uri, &imp) == XKSM_ENOTFOUND);
        o.header = "";
        CHECK(xksm_import_buffer(x, "u2", "x", 1, &o, &r) == XKSM_OK);
    }

    /* sessions: touch, list order, per harness, forget removes memories and sources */
    {
        CHECK(xksm_session_touch(x, "h1", "s1", "/w", 100) == XKSM_OK);
        CHECK(xksm_session_touch(x, "h1", "s1", NULL, 50) == XKSM_OK);
        CHECK(xksm_session_touch(x, "h1", "s2", NULL, 300) == XKSM_OK);
        CHECK(xksm_session_touch(x, "h2", "s1", NULL, 200) == XKSM_OK);
        CHECK(xksm_session_touch(x, "", "s1", NULL, 1) == XKSM_EINVAL);
        xksm_session_info *l = NULL;
        size_t n = 0;
        CHECK(xksm_session_list(x, NULL, 0, &l, &n) == XKSM_OK && n == 3);
        CHECK(n == 3 && !strcmp(l[0].id, "s2") && !strcmp(l[1].harness, "h2"));
        CHECK(n == 3 && l[2].first_us == 50 && l[2].last_us == 100 && l[2].turns == 2 &&
              l[2].cwd && !strcmp(l[2].cwd, "/w"));
        xksm_session_list_free(l, n);
        CHECK(xksm_session_list(x, "h1", 1, &l, &n) == XKSM_OK && n == 1 && !strcmp(l[0].id, "s2"));
        xksm_session_list_free(l, n);
        xksm_import_opts o = {0};
        o.category = XKSM_CAT_EPISODIC;
        o.ns = "h2";
        xksm_import_result r;
        CHECK(xksm_import_buffer(x, "xksm-turn://h2/s1/user/5", "other harness text", 18, &o, &r) == XKSM_OK);
        xksm_cache_info ci;
        xksm_cache_stats(x, &ci);
        int64_t before = ci.records;
        size_t del = 0;
        CHECK(xksm_session_forget(x, "h1", "s1", &del) == XKSM_OK && del > 2);
        xksm_cache_stats(x, &ci);
        CHECK(ci.records == before - (int64_t)del);
        CHECK(xksm_source_info(x, 1, NULL, 0, NULL) == XKSM_ENOTFOUND); /* h1/s1 source gone */
        CHECK(xksm_session_list(x, "h1", 0, &l, &n) == XKSM_OK && n == 1); /* s2 stays */
        xksm_session_list_free(l, n);
        CHECK(xksm_session_list(x, "h2", 0, &l, &n) == XKSM_OK && n == 1); /* other harness stays */
        xksm_session_list_free(l, n);
        xksm_search_result sr;
        CHECK(xksm_search(x, "harness", NULL, &sr) == XKSM_OK && sr.count == 1);
        xksm_search_free(&sr);
    }
    xksm_close(x);
    remove_db(P);

    /* vector snapshot: equal results with and without it, through appends, a destructive
     * replace and a delete */
    CHECK(xksm_open(P, &x) == XKSM_OK);
    enum { N = 3000 };
    static float vec[N + 400][DIM];
    for (int i = 0; i < N + 400; ++i)
        for (int d = 0; d < DIM; ++d)
            vec[i][d] = unif();
    xksm_id ids[N + 400];
    for (int i = 0; i < N + 400; ++i) {
        char t[32];
        int tl = snprintf(t, sizeof t, "memory %d", i);
        xksm_memory_in in = {0};
        in.category = XKSM_CAT_SEMANTIC;
        in.text = t;
        in.text_len = (size_t)tl;
        CHECK(xksm_memory_add(x, &in, &ids[i]) == XKSM_OK);
    }
    for (int i = 0; i < N; ++i)
        xksm_vector_put(x, ids[i], "m", vec[i], DIM);
    float q[DIM];
    for (int d = 0; d < DIM; ++d)
        q[d] = unif();
    xksm_search_result r0;
    xksm_vector_opts vo = {NULL, 0, 25, 0};
    CHECK(xksm_vector_search(x, "m", q, DIM, &vo, &r0) == XKSM_OK); /* full load, writes it */
    xksm_search_free(&r0);
    CHECK(snapshots(P) == 1);
    CHECK(same_results(P, q)); /* mapped snapshot */
    for (int i = N; i < N + 300; ++i) /* appends: tail of 300 rows */
        CHECK(xksm_vector_put(x, ids[i], "m", vec[i], DIM) == XKSM_OK);
    CHECK(snapshots(P) == 1); /* appends do not rewrite or remove it */
    float q2[DIM];
    memcpy(q2, vec[N + 10], sizeof q2); /* a vector that lives in the tail */
    CHECK(same_results(P, q2));
    {
        xksm_search_result rt;
        CHECK(xksm_vector_search(x, "m", q2, DIM, &vo, &rt) == XKSM_OK && rt.count > 0 &&
              rt.hits[0].id == ids[N + 10]);
        xksm_search_free(&rt);
    }
    CHECK(xksm_vector_put(x, ids[5], "m", vec[N + 350], DIM) == XKSM_OK); /* replace: destructive */
    CHECK(snapshots(P) == 0);
    float q3[DIM];
    memcpy(q3, vec[N + 350], sizeof q3);
    CHECK(same_results(P, q3)); /* rewritten on load, the replaced row found */
    {
        xksm_search_result rt;
        CHECK(xksm_vector_search(x, "m", q3, DIM, &vo, &rt) == XKSM_OK && rt.count > 0 &&
              rt.hits[0].id == ids[5]);
        xksm_search_free(&rt);
    }
    CHECK(snapshots(P) == 1);
    CHECK(xksm_memory_delete(x, ids[5]) == XKSM_OK); /* delete: snapshot removed at once */
    CHECK(snapshots(P) == 0);
    {
        xksm_search_result rt;
        CHECK(xksm_vector_search(x, "m", q3, DIM, &vo, &rt) == XKSM_OK);
        int gone = 1;
        for (size_t i = 0; i < rt.count; ++i)
            gone &= rt.hits[i].id != ids[5];
        CHECK(gone);
        xksm_search_free(&rt);
    }
    CHECK(same_results(P, q));
    xksm_close(x);
    remove_db(P);

    /* readable session files: write, prune after the last memory of a turn is deleted */
    {
        char root[1100], rel[1200];
        snprintf(root, sizeof root, "%s.mirror", P);
        xksm *m = NULL;
        CHECK(xksm_open(P, &m) == XKSM_OK);
        xksm_import_opts o = {0};
        o.ns = "hm";
        o.category = XKSM_CAT_EPISODIC;
        o.event_us = 1700000000123456;
        xksm_import_result r;
        const char *turn = "2023-11-14T16:13:20.123-06:00 | user | session s9\nmirror placeholder text";
        CHECK(xksm_import_buffer(m, "xksm-turn://hm/s9/user/1700000000123456", turn, strlen(turn), &o, &r) == XKSM_OK);
        CHECK(xksm_session_touch(m, "hm", "s9", NULL, 1700000000123456) == XKSM_OK);
        CHECK(xksm_mirror_turn(m, root, r.source_id) == XKSM_OK);
        size_t rl = 0;
        char key[64];
        snprintf(key, sizeof key, "mirror:file:%lld", (long long)r.source_id);
        CHECK(xksm_kv_get(m, key, rel, sizeof rel - 1, &rl) == XKSM_OK);
        rel[rl] = 0;
        char path[2400];
        snprintf(path, sizeof path, "%s/%s", root, rel);
        FILE *fp = fopen(path, "rb");
        char got[256] = {0};
        size_t gn = fp ? fread(got, 1, sizeof got - 1, fp) : 0;
        if (fp)
            fclose(fp);
        CHECK(gn == strlen(turn) && !memcmp(got, turn, gn)); /* the file is the stored turn */
        CHECK(strstr(rel, "hm/") == rel && strstr(rel, "_s9/") && strstr(rel, "_user_"));
        CHECK(xksm_mirror_prune(m, r.source_id) == XKSM_OK); /* a memory remains: kept */
        fp = fopen(path, "rb");
        CHECK(fp != NULL);
        if (fp)
            fclose(fp);
        xksm_id *lst = NULL;
        size_t nl = 0;
        CHECK(xksm_memory_ids(m, "hm", 0, 0, &lst, &nl) == XKSM_OK && nl == 1);
        CHECK(nl == 1 && xksm_memory_delete(m, lst[0]) == XKSM_OK);
        free(lst);
        CHECK(xksm_mirror_prune(m, r.source_id) == XKSM_OK); /* last memory gone: file gone */
        fp = fopen(path, "rb");
        CHECK(fp == NULL);
        if (fp)
            fclose(fp);
        CHECK(xksm_source_info(m, r.source_id, NULL, 0, NULL) == XKSM_ENOTFOUND);
        CHECK(xksm_mirror_turn(m, root, 999999) == XKSM_ENOTFOUND);
        xksm_close(m);
    }

    char PV[1100]; /* a store of their own: the checks further down count memories in P */
    snprintf(PV, sizeof PV, "%s.v", P);
    remove_db(PV);
    /* integrity: SHA-256 known answer, verify finds every kind of tamper, mirror repairs files */
    {
        uint8_t d[32];
        static const uint8_t abc[32] = {0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40,
                                        0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17,
                                        0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
        xksm_sha256_digest("abc", 3, d);
        CHECK(!memcmp(d, abc, 32)); /* FIPS 180-2 example */
        char root[1100], rel[1200], path[2400], key[64];
        snprintf(root, sizeof root, "%s.verify", P);
        xksm *vx = NULL;
        CHECK(xksm_open(PV, &vx) == XKSM_OK);
        xksm_import_opts o = {0};
        o.ns = "hv";
        o.category = XKSM_CAT_EPISODIC;
        o.event_us = 1700000000654321;
        xksm_import_result r;
        const char *turn = "2023-11-14T16:13:20.654-06:00 | user | session v1\nverify placeholder text";
        CHECK(xksm_import_buffer(vx, "xksm-turn://hv/v1/user/1700000000654321", turn, strlen(turn), &o, &r) == XKSM_OK);
        CHECK(xksm_session_touch(vx, "hv", "v1", NULL, 1700000000654321) == XKSM_OK);
        CHECK(xksm_mirror_turn(vx, root, r.source_id) == XKSM_OK);
        uint8_t sh[32];
        int64_t sb = 0;
        xksm_sha256_digest(turn, strlen(turn), d);
        CHECK(xksm_source_sha256(vx, r.source_id, sh, &sb) == XKSM_OK && !memcmp(sh, d, 32) && sb == (int64_t)strlen(turn));
        CHECK(xksm_source_sha256(vx, 999999, sh, NULL) == XKSM_ENOTFOUND);
        xksm_id *vids = NULL;
        size_t ni = 0;
        CHECK(xksm_memory_ids(vx, "hv", 0, 0, &vids, &ni) == XKSM_OK && ni == 1);
        xksm_memory mm;
        CHECK(ni == 1 && xksm_memory_get(vx, vids[0], &mm) == XKSM_OK);
        xksm_sha256_digest(mm.text, mm.text_len, d);
        CHECK(!memcmp(d, mm.checksum, 32)); /* the checksum is the SHA-256 of the stored text */
        xksm_memory_free(&mm);
        xksm_verify_report vr;
        CHECK(xksm_verify(vx, root, &vr) == XKSM_OK);
        CHECK(vr.memories > 0 && vr.memory_bad == 0 && vr.source_bad == 0);
        CHECK(vr.files >= 1 && vr.file_bad == 0 && vr.file_missing == 0);
        snprintf(key, sizeof key, "mirror:file:%lld", (long long)r.source_id);
        size_t rl = 0;
        CHECK(xksm_kv_get(vx, key, rel, sizeof rel - 1, &rl) == XKSM_OK);
        rel[rl] = 0;
        snprintf(path, sizeof path, "%s/%s", root, rel);
        CHECK(xksm_file_matches(path, sh) == XKSM_OK);
        FILE *fp = fopen(path, "ab"); /* one byte appended: content differs */
        if (fp) {
            fputc('x', fp);
            fclose(fp);
        }
        CHECK(xksm_file_matches(path, sh) == XKSM_ECORRUPT);
        CHECK(xksm_verify(vx, root, &vr) == XKSM_OK && vr.file_bad == 1 && vr.first_bad_file_source == r.source_id);
        CHECK(remove(path) == 0);
        CHECK(xksm_file_matches(path, sh) == XKSM_ENOTFOUND);
        CHECK(xksm_verify(vx, root, &vr) == XKSM_OK && vr.file_missing == 1 && vr.file_bad == 0);
        size_t written = 0;
        CHECK(xksm_mirror_rebuild(vx, root, &written) == XKSM_OK && written >= 1);
        CHECK(xksm_verify(vx, root, &vr) == XKSM_OK && vr.file_missing == 0 && vr.file_bad == 0);
        /* the stored text or body changed behind the library's back: found, with the first id */
        sqlite3 *raw = NULL;
        CHECK(sqlite3_open(PV, &raw) == SQLITE_OK);
        char sql[160];
        snprintf(sql, sizeof sql, "UPDATE memory SET text = text || ' ' WHERE id = %lld", (long long)vids[0]);
        CHECK(sqlite3_exec(raw, sql, NULL, NULL, NULL) == SQLITE_OK);
        snprintf(sql, sizeof sql, "UPDATE source SET body = CAST(body AS BLOB) || x'00' WHERE id = %lld", (long long)r.source_id);
        CHECK(sqlite3_exec(raw, sql, NULL, NULL, NULL) == SQLITE_OK);
        sqlite3_close(raw);
        CHECK(xksm_verify(vx, root, &vr) == XKSM_OK);
        CHECK(vr.memory_bad == 1 && vr.first_bad_memory == vids[0]);
        CHECK(vr.source_bad == 1 && vr.first_bad_source == r.source_id);
        free(vids);
        CHECK(xksm_verify(NULL, root, &vr) == XKSM_EINVAL && xksm_verify(vx, root, NULL) == XKSM_EINVAL);
        xksm_close(vx);
    }

    /* order: memory lists are newest first by event time (then id), whatever the insertion
     * order; a session's turns come back oldest first (the TUI shows them reversed) */
    {
        xksm *vx = NULL;
        CHECK(xksm_open(PV, &vx) == XKSM_OK);
        static const int64_t when[5] = {300, 100, 500, 200, 500}; /* seconds; a tie at 500 */
        xksm_id got[5];
        for (int i = 0; i < 5; ++i) {
            char t[64];
            snprintf(t, sizeof t, "order placeholder %d", i);
            xksm_memory_in in = {0};
            in.ns = "order";
            in.category = XKSM_CAT_EPISODIC;
            in.text = t;
            in.text_len = strlen(t);
            in.event_us = 1700000000000000 + when[i] * 1000000;
            CHECK(xksm_memory_add(vx, &in, &got[i]) == XKSM_OK);
        }
        xksm_id *vids = NULL;
        size_t ni = 0;
        CHECK(xksm_memory_ids(vx, "order", 0, 0, &vids, &ni) == XKSM_OK && ni == 5);
        /* 500 (later id first), 500, 300, 200, 100 */
        CHECK(ni == 5 && vids[0] == got[4] && vids[1] == got[2] && vids[2] == got[0] && vids[3] == got[3] && vids[4] == got[1]);
        free(vids);
        CHECK(xksm_memory_ids(vx, "order", 1, 2, &vids, &ni) == XKSM_OK && ni == 2 && vids[0] == got[2] && vids[1] == got[0]);
        free(vids);
        xksm_close(vx);
    }
    remove_db(PV);

    /* live count across handles: a long-lived process (the MCP server) sees inserts made by
     * other processes; its own cache counter does not */
    {
        xksm *a = NULL, *b = NULL;
        CHECK(xksm_open(P, &a) == XKSM_OK && xksm_open(P, &b) == XKSM_OK);
        int64_t before = xksm_memory_count(a, NULL);
        xksm_memory_in in2 = {0};
        in2.category = XKSM_CAT_EPISODIC;
        in2.ns = "other-process";
        in2.text = "inserted by the second handle";
        in2.text_len = strlen(in2.text);
        xksm_id id2;
        CHECK(xksm_memory_add(b, &in2, &id2) == XKSM_OK);
        CHECK(xksm_memory_count(a, NULL) == before + 1);
        CHECK(xksm_memory_count(a, "other-process") == 1 && xksm_memory_count(a, "none") == 0);
        xksm_id *lst = NULL;
        size_t nids = 0;
        CHECK(xksm_memory_ids(a, "other-process", 0, 10, &lst, &nids) == XKSM_OK && nids == 1 && lst[0] == id2);
        free(lst);
        CHECK(xksm_memory_delete(b, id2) == XKSM_OK && xksm_memory_count(a, NULL) == before);
        /* change counter: still without commits, moves on a commit by the other handle and on
         * one of its own (what a live viewer polls) */
        int64_t c0 = xksm_change_counter(a);
        CHECK(c0 != -1 && xksm_change_counter(a) == c0);
        in2.text = "second insert by the other handle";
        in2.text_len = strlen(in2.text);
        CHECK(xksm_memory_add(b, &in2, &id2) == XKSM_OK);
        int64_t c1 = xksm_change_counter(a);
        CHECK(c1 != c0 && xksm_change_counter(a) == c1);
        CHECK(xksm_memory_delete(a, id2) == XKSM_OK);
        int64_t c2 = xksm_change_counter(a);
        CHECK(c2 != c1 && xksm_change_counter(a) == c2);
        CHECK(xksm_change_counter(NULL) == -1);
        xksm_close(b);
        xksm_close(a);
    }

    /* recall without a word-vector table: lexical alone, no error; fold-in watermark */
    CHECK(xksm_open(P, &x) == XKSM_OK);
    {
        xksm_memory_in in = {0};
        in.category = XKSM_CAT_EPISODIC;
        in.text = "the gamma placeholder note";
        in.text_len = strlen(in.text);
        xksm_id id;
        CHECK(xksm_memory_add(x, &in, &id) == XKSM_OK);
        xksm_hybrid_result hr;
        CHECK(xksm_semantic_recall(x, "gamma", NULL, NULL, &hr) == XKSM_OK && hr.count == 1);
        xksm_hybrid_free(&hr);
        CHECK(xksm_semantic_update(x, NULL) == XKSM_ENOTFOUND);
        /* a table: memories m%04d drawn from 3 topic pools */
        for (int m = 0; m < 400; ++m) {
            char t[512];
            int o = snprintf(t, sizeof t, "m%04d", m);
            for (int w = 0; w < 25; ++w)
                o += snprintf(t + o, sizeof t - (size_t)o, " t%dw%02d", m % 3, (int)((rng = rng * 6364136223846793005u + 1) >> 59));
            in.text = t;
            in.text_len = (size_t)o;
            CHECK(xksm_memory_add(x, &in, &id) == XKSM_OK);
        }
        xksm_semantic_opts so = {0};
        so.dim = 16;
        xksm_semantic_report rep;
        CHECK(xksm_semantic_build(x, &so, &rep) == XKSM_OK);
        CHECK(xksm_semantic_built_memories(x) == 401);
        size_t n = 99;
        CHECK(xksm_semantic_update(x, &n) == XKSM_OK && n == 0); /* all embedded by the build */
        in.text = "t1w03 t1w07 new";
        in.text_len = strlen(in.text);
        CHECK(xksm_memory_add(x, &in, &id) == XKSM_OK);
        CHECK(xksm_semantic_update(x, &n) == XKSM_OK && n == 1); /* only the new one */
        CHECK(xksm_semantic_update(x, &n) == XKSM_OK && n == 0); /* watermark: nothing again */
        CHECK(xksm_kv_get(x, "semantic:embedded_upto", v, sizeof v - 1, &vl) == XKSM_OK);
        v[vl] = 0;
        CHECK(atoll(v) == id);

        /* Cold single-query point-lookup embed MUST be bit-identical to warm in-RAM embed */
        float q_warm[16], q_cold[16];
        const char *qtxt = "t1w03 t1w07 t1w03 t0w01";
        CHECK(xksm_semantic_embed(x, qtxt, strlen(qtxt), q_warm, 16) == XKSM_OK);
        xksm *x_cold = NULL;
        CHECK(xksm_open(P, &x_cold) == XKSM_OK);
        CHECK(xksm_semantic_dim(x_cold) == 16);
        CHECK(xksm_semantic_embed(x_cold, qtxt, strlen(qtxt), q_cold, 16) == XKSM_OK);
        CHECK(!memcmp(q_warm, q_cold, sizeof q_warm));
        /* Cross-process rebuild invalidation: rebuild on x, verify x_cold sees new model */
        so.dim = 12;
        CHECK(xksm_semantic_build(x, &so, &rep) == XKSM_OK);
        CHECK(xksm_semantic_dim(x_cold) == 12);
        xksm_close(x_cold);
    }
    xksm_close(x);
    remove_db(P);
    return test_report("agents");
}
