/* xksm: command-line front end to libxksm. */
#define _POSIX_C_SOURCE 200809L
#include "harness.h"
#include "xksm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int usage(FILE *out, int code)
{
    fputs("usage: xksm init [store]                create or migrate a store\n"
          "       xksm info [store]                versions, record count, cache state\n"
          "       xksm import <store> <file>...    import the named text/Markdown files\n"
          "       xksm search [store] [--since T] [--before T] <words>...   best 10 active memories\n"
          "       xksm semantic [store]            build the semantic model and memory vectors\n"
          "       xksm port [store] <file>         record the semantic port in the store\n"
          "       xksm recall [store] [--since T] [--before T] [--recency-days D] <words>...\n"
          "backup, CNSA 2.0 encrypted backup/export, sync, diagnostics:\n"
          "       xksm backup [--to DIR] [--split-mb N] [--verify DIR] [--github [OWNER/REPO]]\n"
          "                   [--encrypt [--pq-pub F | --pq-key F | --key-file F | --passphrase-file F]]\n"
          "                   [--gen-pq-key PREFIX] [--gen-key FILE] [--schedule hourly|daily|weekly|off]\n"
          "       xksm restore <DIR | FILE | --github OWNER/REPO | --from-jsonl FILE> [--replace | --merge]\n"
          "       xksm merge <DIR | FILE | --github OWNER/REPO> [--pq-key F | --key-file F | --passphrase-file F]\n"
          "       xksm sync [--github OWNER/REPO] [--encrypt] [--pq-pub F | --pq-key F | --key-file F]\n"
          "       xksm export --format jsonl|md|tree|db [--to PATH] [--encrypt ...]\n"
          "       xksm export --decrypt --from FILE --to PATH [--pq-key F | --key-file F | --passphrase-file F]\n"
          "       xksm doctor                      check binary, store permissions, integrity, harnesses\n"
          "       xksm setup [claude|agy|omp|cursor|all]  wire installed agent harness configs\n"
          "agent harnesses (Claude Code, AGY, omp, Cursor; docs/AGENTS_INTEGRATION.md):\n"
          "       xksm hook [--harness H]          Claude Code / AGY / Cursor hook (stdin: hook JSON)\n"
          "       xksm turn --harness H --session S --role R [--cwd D] [--time-us T] < text\n"
          "       xksm context --harness H [--session S] [--cwd D] [--turn] [--k N] [--chars N]\n"
          "                    [--since T] [--before T] [--recency-days D] [--cross-harness off|project|all]\n"
          "       xksm explain [--harness H] [--session S] [--cwd D] [--turn] [--since T] [QUERY...]\n"
          "       xksm transcripts [--harness H] [FILE...]   backfill transcripts (Claude Code / AGY)\n"
          "       xksm sessions [HARNESS]          recorded sessions, most recent first\n"
          "       xksm forget HARNESS SESSION      delete every memory of a session\n"
          "       xksm pause HARNESS on|off        stop or resume logging\n"
          "       xksm mcp [--harness H]           MCP server over stdio\n"
          "       xksm mirror                      rewrite the session files under ~/XKS-memories\n"
          "       xksm verify                      recompute every SHA-256 and SHA3-512 hash\n"
          "       xksm version | --version | --help\n",
          out);
    return code;
}

static int ends_with(const char *s, const char *suf)
{
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && !strcmp(s + a - b, suf);
}

static int looks_like_store_arg(const char *arg)
{
    if (!strcmp(arg, ":memory:") || ends_with(arg, ".art") || ends_with(arg, ".xksm"))
        return 1;
    struct stat sb;
    if (stat(arg, &sb) != 0)
        return 0;
    if (S_ISDIR(sb.st_mode)) {
        char probe[4200];
        int n = snprintf(probe, sizeof probe, "%s/super.0", arg);
        return n > 0 && (size_t)n < sizeof probe && stat(probe, &sb) == 0;
    }
    return S_ISREG(sb.st_mode);
}

static int file_exists_or_mem(const char *path)
{
    if (!strcmp(path, ":memory:"))
        return 1;
    struct stat sb;
    return stat(path, &sb) == 0;
}

static int open_or_report(const char *path, xksm **x)
{
    xksm_status s = xksm_open(path, x);
    if (s != XKSM_OK) {
        fprintf(stderr, "xksm: %s (status %d)\n", xksm_errmsg(*x), (int)s);
        xksm_close(*x);
        return 1;
    }
    return 0;
}

static int open_existing_or_report(const char *path, xksm **x)
{
    if (!file_exists_or_mem(path)) {
        fprintf(stderr, "xksm: store not found: %s\n", path);
        return 1;
    }
    return open_or_report(path, x);
}

static int cmd_semantic(xksm *x)
{
    xksm_semantic_report r;
    if (xksm_semantic_build(x, NULL, &r) != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    printf("semantic model: %zu memories (%zu embedded), %zu tokens, vocabulary %zu, %llu pairs, "
           "PPMI nnz %llu\n",
           r.memories, r.embedded, r.tokens, r.vocab, (unsigned long long)r.pairs,
           (unsigned long long)r.nnz);
    printf("svd on %s\n", r.gpu_used ? r.device : "CPU");
    printf("seconds: tokens %.3f  cooc %.3f  ppmi %.3f  svd %.3f  embed %.3f  store %.3f  total %.3f\n",
           r.t_tokens, r.t_cooc, r.t_ppmi, r.t_svd, r.t_embed, r.t_store, r.t_total);
    return 0;
}

/* recall = 1: the default setup (hybrid: BM25 + port-expanded vector scan, RRF) */
static int cmd_search(xksm *x, int nwords, char **words, int recall)
{
    char q[XKSM_MAX_QUERY + 1];
    size_t o = 0;
    int64_t after_us = 0, before_us = 0;
    double recency_days = 0.0;
    for (int i = 0; i < nwords; ++i) {
        if (!strcmp(words[i], "--since") && i + 1 < nwords) {
            if (!xksm_cli_parse_time_spec(words[++i], &after_us)) {
                fprintf(stderr, "xksm: invalid --since '%s'\n", words[i]);
                return 2;
            }
            continue;
        }
        if (!strcmp(words[i], "--before") && i + 1 < nwords) {
            if (!xksm_cli_parse_time_spec(words[++i], &before_us)) {
                fprintf(stderr, "xksm: invalid --before '%s'\n", words[i]);
                return 2;
            }
            continue;
        }
        if (!strcmp(words[i], "--recency-days") && i + 1 < nwords) {
            recency_days = strtod(words[++i], NULL);
            continue;
        }
        size_t l = strlen(words[i]);
        if (o + l + 2 > sizeof q) {
            fprintf(stderr, "xksm: query longer than %d bytes\n", XKSM_MAX_QUERY);
            return 1;
        }
        if (o)
            q[o++] = (char)0x20;
        memcpy(q + o, words[i], l);
        o += l;
    }
    q[o] = 0;
    if (!o) {
        fprintf(stderr, "xksm: query is required\n");
        return 2;
    }
    if (recall || after_us || before_us || recency_days > 0.0) {
        xksm_hybrid_opts ho = {0};
        ho.after_us = after_us;
        ho.before_us = before_us;
        ho.recency_half_life_days = recency_days;
        if (!recall)
            ho.w_lexical = 1.0;
        xksm_hybrid_result h;
        xksm_status st = recall ? xksm_semantic_recall(x, q, NULL, &ho, &h)
                                : xksm_hybrid_search(x, q, NULL, NULL, 0, &ho, &h);
        if (st != XKSM_OK) {
            fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
            return 1;
        }
        for (size_t i = 0; i < h.count; ++i) {
            xksm_memory m = {0};
            const char *snip = h.hits[i].snippet;
            if (!snip && xksm_memory_get(x, h.hits[i].id, &m) == XKSM_OK)
                snip = m.text;
            printf("%2zu. memory %lld  score %.4f  (lexical rank %zu, vector rank %zu)\n    %.200s\n",
                   i + 1, (long long)h.hits[i].id, h.hits[i].score, h.hits[i].lexical_rank,
                   h.hits[i].vector_rank, snip ? snip : "");
            xksm_memory_free(&m);
        }
        if (!h.count)
            printf("no matches\n");
        xksm_hybrid_free(&h);
        return 0;
    }
    xksm_search_result r;
    xksm_status s = xksm_search(x, q, NULL, &r);
    if (s != XKSM_OK) {
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        return 1;
    }
    for (size_t i = 0; i < r.count; ++i) {
        xksm_memory m = {0};
        const char *snip = r.hits[i].snippet;
        if (!snip && xksm_memory_get(x, r.hits[i].id, &m) == XKSM_OK)
            snip = m.text;
        printf("%2zu. memory %lld  score %.3f\n    %.200s\n", i + 1, (long long)r.hits[i].id,
               r.hits[i].score, snip ? snip : "");
        xksm_memory_free(&m);
    }
    if (!r.count)
        printf("no matches\n");
    xksm_search_free(&r);
    return 0;
}

static int cmd_import(xksm *x, int nfiles, char **files)
{
    xksm_import_opts o = {0};
    o.category = XKSM_CAT_PROJECT;
    int failed = 0;
    size_t added = 0, dups = 0, chunks = 0;
    for (int i = 0; i < nfiles; ++i) {
        xksm_import_result r;
        xksm_status s = xksm_import_file(x, files[i], &o, &r);
        if (s == XKSM_OK) {
            printf("%s: source %lld, %zu chunks, %zu new, %zu duplicate\n", files[i],
                   (long long)r.source_id, r.chunks, r.added, r.duplicates);
            added += r.added;
            dups += r.duplicates;
            chunks += r.chunks;
        } else if (s == XKSM_EXISTS) {
            printf("%s: already stored as source %lld\n", files[i], (long long)r.source_id);
        } else {
            fprintf(stderr, "%s\n", xksm_errmsg(x)); /* message names the file */
            failed = 1;
        }
    }
    printf("total: %zu chunks, %zu new memories, %zu duplicates\n", chunks, added, dups);
    return failed;
}

int main(int argc, char **argv)
{
    umask(077); /* stores, WAL files and index snapshots are private to the user */
    if (argc < 2)
        return usage(stderr, 2);

    const char *cmd = argv[1];
    if (argc == 2 && (!strcmp(cmd, "version") || !strcmp(cmd, "--version") || !strcmp(cmd, "-V"))) {
        int rt = 0, et = 0;
        xksm_auto_threads(&rt, &et);
        printf("xksm %s (artichoke-v1, zero-sqlite), schema %d, simd %s, auto-threads %d/%d (max %d)\n",
               xksm_version(), XKSM_SCHEMA_VERSION, xksm_simd_name(), rt, et, XKSM_THREADS_MAX);
        return 0;
    }
    if (argc == 2 && (!strcmp(cmd, "--help") || !strcmp(cmd, "-h") || !strcmp(cmd, "help")))
        return usage(stdout, 0);

    /* Agent-harness & store-operation commands */
    {
        const char *har = argc >= 4 && !strcmp(argv[2], "--harness") ? argv[3] : NULL;
        if (!strcmp(cmd, "hook"))
            return xksm_cli_hook(har);
        if (!strcmp(cmd, "mcp"))
            return xksm_cli_mcp(har);
        if (!strcmp(cmd, "turn"))
            return xksm_cli_turn(argc - 2, argv + 2);
        if (!strcmp(cmd, "context"))
            return xksm_cli_context(argc - 2, argv + 2);
        if (!strcmp(cmd, "explain"))
            return xksm_cli_explain(argc - 2, argv + 2);
        if (!strcmp(cmd, "transcripts"))
            return xksm_cli_transcripts(argc - 2, argv + 2);
        if (!strcmp(cmd, "verify") && argc == 2)
            return xksm_cli_verify();
        if (!strcmp(cmd, "mirror") && argc == 2)
            return xksm_cli_mirror();
        if (!strcmp(cmd, "sessions"))
            return xksm_cli_sessions(argc >= 3 ? argv[2] : NULL);
        if (!strcmp(cmd, "forget") && argc == 4)
            return xksm_cli_forget(argv[2], argv[3]);
        if (!strcmp(cmd, "pause") && argc == 4)
            return xksm_cli_pause(argv[2], argv[3]);
        if (!strcmp(cmd, "backup"))
            return xksm_cli_backup(argc - 2, argv + 2);
        if (!strcmp(cmd, "restore"))
            return xksm_cli_restore(argc - 2, argv + 2);
        if (!strcmp(cmd, "merge"))
            return xksm_cli_merge(argc - 2, argv + 2);
        if (!strcmp(cmd, "sync"))
            return xksm_cli_sync(argc - 2, argv + 2);
        if (!strcmp(cmd, "export"))
            return xksm_cli_export(argc - 2, argv + 2);
        if (!strcmp(cmd, "doctor") && argc == 2)
            return xksm_cli_doctor();
        if (!strcmp(cmd, "setup"))
            return xksm_cli_setup(argc - 2, argv + 2);
    }

    char def_store[4096];
    xksm *x = NULL;

    if (!strcmp(cmd, "init") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 1)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_or_report(sp, &x))
            return 1;
        xksm_cache_info ci;
        xksm_cache_stats(x, &ci);
        xksm_engine_info ei;
        xksm_engine_stats(x, &ei);
        printf("store %s: engine %s, schema %d (library %s, simd %s), %lld memories, "
               "vectors %llu (%.2f MiB F16), threads %d/%d, RAM cache capacity %u\n",
               sp, ei.engine, xksm_schema_version(x), xksm_version(), ei.simd,
               (long long)ci.records, (unsigned long long)ei.vec_count,
               (double)ei.vec_slab_bytes / (1024.0 * 1024.0), xksm_get_threads(x),
               xksm_get_embed_threads(x), ci.capacity);
        xksm_close(x);
        return 0;
    }
    if (!strcmp(cmd, "info") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        xksm_cache_info ci;
        xksm_cache_stats(x, &ci);
        xksm_engine_info ei;
        xksm_engine_stats(x, &ei);
        printf("store %s: engine %s, schema %d (library %s, simd %s), %lld memories, "
               "vectors %llu (%.2f MiB F16), vocab %llu, lex %.2f MiB, disk %.2f MiB, "
               "threads %d/%d, RAM cache capacity %u\n",
               sp, ei.engine, xksm_schema_version(x), xksm_version(), ei.simd,
               (long long)ci.records, (unsigned long long)ei.vec_count,
               (double)ei.vec_slab_bytes / (1024.0 * 1024.0), (unsigned long long)ei.vocab_words,
               (double)ei.lex_bytes / (1024.0 * 1024.0),
               (double)ei.total_disk_bytes / (1024.0 * 1024.0), xksm_get_threads(x),
               xksm_get_embed_threads(x), ci.capacity);
        xksm_close(x);
        return 0;
    }
    if (!strcmp(cmd, "semantic") && (argc == 2 || argc == 3)) {
        const char *sp = argc == 3 ? argv[2] : def_store;
        if (argc == 2 && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_semantic(x);
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "port") && (argc == 3 || argc == 4)) {
        const char *sp = argc == 4 ? argv[2] : def_store;
        const char *pf = argc == 4 ? argv[3] : argv[2];
        if (argc == 3 && !xksm_cli_default_store(def_store, sizeof def_store, 1)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_or_report(sp, &x))
            return 1;
        int rc = xksm_semantic_port_set(x, pf) != XKSM_OK;
        if (rc)
            fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
        else
            printf("port %s recorded in %s\n", pf, sp);
        xksm_close(x);
        return rc;
    }
    if ((!strcmp(cmd, "search") || !strcmp(cmd, "recall")) && argc >= 3) {
        int has_store = argc >= 4 && looks_like_store_arg(argv[2]);
        const char *sp = has_store ? argv[2] : def_store;
        int w_start = has_store ? 3 : 2;
        if (!has_store && !xksm_cli_default_store(def_store, sizeof def_store, 0)) {
            fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
            return 1;
        }
        if (open_existing_or_report(sp, &x))
            return 1;
        int rc = cmd_search(x, argc - w_start, argv + w_start, !strcmp(cmd, "recall"));
        xksm_close(x);
        return rc;
    }
    if (!strcmp(cmd, "import") && argc >= 4) {
        if (open_or_report(argv[2], &x))
            return 1;
        int rc = cmd_import(x, argc - 3, argv + 3);
        xksm_close(x);
        return rc;
    }
    return usage(stderr, 2);
}
