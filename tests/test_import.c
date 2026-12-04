/* test_import.c: chunking, source dedup, provenance byte ranges, UTF-8 safe splits,
 * all-or-nothing failure, file / directory / missing paths (zero-SQLite Artichoke). */
#define _POSIX_C_SOURCE 200809L
#include "../src/artichoke/artichoke_internal.h"
#include "test.h"

#include <stdlib.h>
#include <string.h>

static char *text_of(const char *path, int64_t source_id, int nth)
{
    art_db *db = NULL;
    if (art_open(path, 1, &db) != XKSM_OK) {
        art_close(db);
        return NULL;
    }
    int seen = 0;
    char *out = NULL;
    uint64_t n = art_memory_slot_count(db);
    for (uint64_t s = 0; s < n; ++s) {
        art_meta_hot mh;
        const char *txt = NULL;
        size_t tl = 0;
        if (art_memory_slot_view(db, s, 0, &mh, &txt, &tl) && mh.source_id == source_id) {
            if (seen++ == nth) {
                out = malloc(tl + 1);
                if (out) {
                    memcpy(out, txt, tl);
                    out[tl] = 0;
                }
                break;
            }
        }
    }
    art_close(db);
    return out;
}

static size_t count_sources(const char *path)
{
    art_db *db = NULL;
    if (art_open(path, 1, &db) != XKSM_OK) {
        art_close(db);
        return 0;
    }
    art_engine_stats es;
    art_get_stats(db, &es);
    art_close(db);
    return (size_t)es.sources_count;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const char *path = argv[1];
    test_remove_db(path);
    xksm *x = NULL;
    CHECK(xksm_open(path, &x) == XKSM_OK);
    xksm_import_opts o = {0};
    o.category = XKSM_CAT_PROJECT;
    xksm_import_result r;

    /* Markdown: heading + its paragraphs form one chunk, the next heading starts another */
    const char *md = "# Title\n\npara one line1\r\nline2\n\n## Section\n\nsec text\n";
    CHECK(xksm_import_buffer(x, "notes.md", md, strlen(md), &o, &r) == XKSM_OK);
    CHECK(r.source_id > 0 && r.chunks == 2 && r.added == 2 && r.duplicates == 0);
    xksm_close(x);
    char *t0 = text_of(path, r.source_id, 0), *t1 = text_of(path, r.source_id, 1);
    CHECK(t0 && !strcmp(t0, "# Title\n\npara one line1\nline2"));
    CHECK(t1 && !strcmp(t1, "## Section\n\nsec text"));
    free(t0);
    free(t1);
    CHECK(xksm_open(path, &x) == XKSM_OK);

    /* same bytes as plain text under another name: different format, same SHA-256 */
    o.format = XKSM_FMT_TEXT;
    xksm_id first = r.source_id;
    CHECK(xksm_import_buffer(x, "other.txt", md, strlen(md), &o, &r) == XKSM_EXISTS);
    CHECK(r.source_id == first && r.added == 0);
    const char *txt = "# not a heading\n\nfirst para\n\nsecond para\n";
    CHECK(xksm_import_buffer(x, "plain.txt", txt, strlen(txt), &o, &r) == XKSM_OK);
    CHECK(r.chunks == 1 && r.added == 1);

    /* long paragraph: pieces of at most 2 x 1024 bytes, cut at whitespace */
    char *big = malloc(5001);
    for (int i = 0; i < 5000; ++i)
        big[i] = (char)(i % 10 == 9 ? ' ' : 'a' + i % 26);
    big[5000] = 0;
    CHECK(xksm_import_buffer(x, "big.txt", big, 5000, &o, &r) == XKSM_OK);
    int64_t big_src = r.source_id;
    CHECK(r.chunks == 3);
    free(big);

    /* no whitespace, 2-byte code points: cuts land on code point boundaries only */
    char *utf = malloc(6001);
    for (int i = 0; i < 6000; i += 2) {
        utf[i] = (char)0xC3;
        utf[i + 1] = (char)0xA9;
    }
    utf[6000] = 0;
    CHECK(xksm_import_buffer(x, "e.txt", utf, 6000, &o, &r) == XKSM_OK);
    CHECK(r.chunks == 3 && r.added == 2 && r.duplicates == 1);
    free(utf);

    /* invalid UTF-8: refused, nothing written */
    xksm_close(x);
    size_t sources_before = count_sources(path);
    CHECK(xksm_open(path, &x) == XKSM_OK);
    CHECK(xksm_import_buffer(x, "bad.txt", "ok\n\xC0\x80\n", 6, &o, &r) == XKSM_EINVAL);
    xksm_close(x);
    CHECK(count_sources(path) == sources_before);
    CHECK(xksm_open(path, &x) == XKSM_OK);

    /* files: a real file, a directory, a missing path */
    char file[1024], dir[1024];
    snprintf(file, sizeof file, "%s.input.md", path);
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash)
        *slash = 0;
    else
        strcpy(dir, ".");
    FILE *f = fopen(file, "wb");
    CHECK(f != NULL);
    if (f) {
        fputs("# From a file\n\nbody text\n", f);
        fclose(f);
    }
    o.format = XKSM_FMT_AUTO;
    CHECK(xksm_import_file(x, file, &o, &r) == XKSM_OK && r.chunks == 1);
    CHECK(xksm_import_file(x, dir, &o, &r) == XKSM_EIO);
    CHECK(xksm_import_file(x, "/nonexistent/xksm-test-file", &o, &r) == XKSM_EIO);
    remove(file);

    xksm_cache_info ci;
    xksm_cache_stats(x, &ci);
    xksm_verify_report vr;
    CHECK(xksm_verify(x, NULL, &vr) == XKSM_OK && vr.memory_bad == 0 && vr.source_bad == 0);
    CHECK(vr.sources == 5 && vr.memories == 9 && ci.records == 9);
    /* verify big_src chunks <= 2048 bytes */
    for (int i = 0; i < 3; ++i) {
        char *bt = text_of(path, big_src, i);
        CHECK(bt && strlen(bt) <= 2048);
        free(bt);
    }
    xksm_close(x);

    test_remove_db(path);
    return test_report("import");
}
