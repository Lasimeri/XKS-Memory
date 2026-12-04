/* harness.c: agent-harness integration and store operations of the xksm CLI.
 *   xksm hook [--harness H]          Claude Code / AGY / Cursor hook (stdin = hook JSON)
 *   xksm turn --harness H --session S --role R [--cwd D] [--time-us T]
 *   xksm context --harness H [--session S] [--turn] [--k N] [--chars N]
 *   xksm transcripts [--harness H] [FILE...]
 *   xksm sessions [HARNESS]
 *   xksm forget HARNESS SESSION
 *   xksm pause HARNESS on|off
 *   xksm mcp [--harness H]
 *   xksm mirror / verify
 *   xksm backup [--to DIR] [--split-mb N] [--verify DIR] [--github [OWNER/REPO]]
 *   xksm restore <DIR | --github OWNER/REPO | --from-jsonl FILE> [--replace | --merge]
 *   xksm export --format jsonl|md|tree [--to PATH]
 *   xksm doctor
 *   xksm setup [claude|agy|omp|cursor|all]
 * Nothing leaves the machine unless the user explicitly invokes `xksm backup --github` to a
 * verified private GitHub repository. */
#define _DEFAULT_SOURCE /* timegm, localtime_r, gmtime_r, getline, flock, mkdtemp, readlink */
#include "harness.h"

#include "../src/core/internal.h"
#include "../src/core/sha256.h"
#include "../src/ingest/structured.h"
#include "../src/semantic/port.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define XKSM_STR2_(x) #x
#define XKSM_STR_(x) XKSM_STR2_(x)
#define VERSION_STR \
    XKSM_STR_(XKSM_VERSION_MAJOR) "." XKSM_STR_(XKSM_VERSION_MINOR) "." XKSM_STR_(XKSM_VERSION_PATCH)
#define DEFAULT_HARNESS "claude-code"

/* ---- small utilities ---------------------------------------------------------------- */
typedef struct buf {
    char *p;
    size_t n, cap;
} buf;

static int bput(buf *b, const char *s, size_t n)
{
    if (n > (SIZE_MAX / 2) - b->n - 1)
        return 0;
    size_t need = b->n + n + 1;
    if (need > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < need)
            cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p)
            return 0;
        b->p = p;
        b->cap = cap;
    }
    if (n)
        memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
    return 1;
}
static int bputs(buf *b, const char *s) { return bput(b, s, strlen(s)); }
static const char *bs(const buf *b) { return b->p ? b->p : ""; }

/* JSON string body escaping (RFC 8259) */
static int bjson(buf *b, const char *s, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        char e[8];
        int ok;
        if (c == '"')
            ok = bput(b, "\\\"", 2);
        else if (c == '\\')
            ok = bput(b, "\\\\", 2);
        else if (c == '\n')
            ok = bput(b, "\\n", 2);
        else if (c == '\r')
            ok = bput(b, "\\r", 2);
        else if (c == '\t')
            ok = bput(b, "\\t", 2);
        else if (c < 0x20) {
            snprintf(e, sizeof e, "\\u%04x", c);
            ok = bput(b, e, 6);
        } else
            ok = bput(b, &s[i], 1);
        if (!ok)
            return 0;
    }
    return 1;
}

static size_t clamp_sn(int n, size_t cap)
{
    if (n <= 0 || cap == 0)
        return 0;
    return (size_t)n < cap ? (size_t)n : cap - 1;
}

static int64_t now_us(void) { return xksm__now_us(); }

/* exact local time with milliseconds and UTC offset: 2026-11-06T10:35:03.123-06:00 */
static void fmt_time(int64_t us, char out[40])
{
    if (us == XKSM_TIME_NONE) {
        snprintf(out, 40, "1970-01-01T00:00:00.000+00:00");
        return;
    }
    time_t s = (time_t)(us / 1000000);
    int ms = (int)((us % 1000000) / 1000);
    if (ms < 0) {
        ms += 1000;
        s -= 1;
    }
    struct tm tm;
    if (!localtime_r(&s, &tm)) {
        snprintf(out, 40, "1970-01-01T00:00:00.000+00:00");
        return;
    }
    char a[24], z[8];
    if (!strftime(a, sizeof a, "%Y-%m-%dT%H:%M:%S", &tm))
        snprintf(a, sizeof a, "1970-01-01T00:00:00");
    if (strftime(z, sizeof z, "%z", &tm) < 5)
        snprintf(z, sizeof z, "+0000");
    snprintf(out, 40, "%.19s.%03u%.3s:%.2s", a, (unsigned)(ms % 1000), z, z + 3);
}

static void fmt_utc_compact(char out[32])
{
    time_t now = time(NULL);
    struct tm tm;
    gmtime_r(&now, &tm);
    strftime(out, 32, "%Y%m%d-%H%M%SZ", &tm);
}

/* ISO 8601 "YYYY-MM-DDTHH:MM:SS(.fff)(Z | +/-HH:MM | +/-HHMM)" -> UTC microseconds; 0 if invalid */
static int64_t parse_iso(const char *s, size_t n)
{
    char t[48];
    if (n < 19 || n >= sizeof t)
        return 0;
    memcpy(t, s, n);
    t[n] = 0;
    struct tm tm = {0};
    if (sscanf(t, "%4d-%2d-%2dT%2d:%2d:%2d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday, &tm.tm_hour,
               &tm.tm_min, &tm.tm_sec) != 6)
        return 0;
    tm.tm_year -= 1900;
    tm.tm_mon -= 1;
    size_t i = 19;
    int64_t frac = 0;
    if (i < n && t[i] == '.') {
        ++i;
        int64_t scale = 100000;
        while (i < n && t[i] >= '0' && t[i] <= '9') {
            frac += (int64_t)(t[i] - '0') * scale;
            scale /= 10;
            ++i;
        }
    }
    int64_t off_sec = 0;
    if (i < n && (t[i] == '+' || t[i] == '-')) {
        int sign = t[i] == '+' ? 1 : -1;
        ++i;
        int hh = 0, mm = 0;
        if (n - i >= 5 && t[i + 2] == ':' && t[i] >= '0' && t[i] <= '9' && t[i + 1] >= '0' &&
            t[i + 1] <= '9' && t[i + 3] >= '0' && t[i + 3] <= '9' && t[i + 4] >= '0' &&
            t[i + 4] <= '9') {
            hh = (t[i] - '0') * 10 + (t[i + 1] - '0');
            mm = (t[i + 3] - '0') * 10 + (t[i + 4] - '0');
            off_sec = (int64_t)sign * ((int64_t)hh * 3600 + (int64_t)mm * 60);
        } else if (n - i >= 4 && t[i] >= '0' && t[i] <= '9' && t[i + 1] >= '0' && t[i + 1] <= '9' &&
                   t[i + 2] >= '0' && t[i + 2] <= '9' && t[i + 3] >= '0' && t[i + 3] <= '9') {
            hh = (t[i] - '0') * 10 + (t[i + 1] - '0');
            mm = (t[i + 2] - '0') * 10 + (t[i + 3] - '0');
            off_sec = (int64_t)sign * ((int64_t)hh * 3600 + (int64_t)mm * 60);
        }
    }
    return ((int64_t)timegm(&tm) - off_sec) * 1000000 + frac;
}

static int read_all(FILE *f, buf *b)
{
    char tmp[65536];
    size_t got;
    while ((got = fread(tmp, 1, sizeof tmp, f)) > 0)
        if (!bput(b, tmp, got))
            return 0;
    return bput(b, "", 0) && !ferror(f);
}

static size_t env_size(const char *name, size_t def)
{
    const char *e = getenv(name);
    if (!e || !*e)
        return def;
    char *end;
    unsigned long long v = strtoull(e, &end, 10);
    return *end ? def : (size_t)v;
}

static double env_double(const char *name, double def)
{
    const char *e = getenv(name);
    if (!e || !*e)
        return def;
    char *end;
    double v = strtod(e, &end);
    return *end ? def : v;
}

static int pis(const char *p, size_t n, const char *s)
{
    size_t l = strlen(s);
    return n == l && !memcmp(p, s, l);
}

/* Bounded substring search (never reads past hay[0..hlen)). */
static const char *find_sub(const char *hay, size_t hlen, const char *needle, size_t nlen)
{
    if (nlen == 0)
        return hay;
    if (nlen > hlen)
        return NULL;
    for (size_t i = 0; i + nlen <= hlen; ++i)
        if (hay[i] == needle[0] && !memcmp(hay + i, needle, nlen))
            return hay + i;
    return NULL;
}

/* harness names become namespace and uri parts: [a-z0-9._-], 1..48 */
static int harness_ok(const char *h)
{
    size_t n = strlen(h);
    if (!n || n > 48)
        return 0;
    for (size_t i = 0; i < n; ++i)
        if (!((h[i] >= 'a' && h[i] <= 'z') || (h[i] >= '0' && h[i] <= '9') || h[i] == '-' ||
              h[i] == '_' || h[i] == '.'))
            return 0;
    return 1;
}

/* ---- the store --------------------------------------------------------------------------- */
static int root_path_ex(char *out, size_t cap, int create_dirs)
{
    const char *e = getenv("XKSM_HOME"), *home = getenv("HOME");
    int n;
    if (e && *e)
        n = snprintf(out, cap, "%s", e);
    else if (home && *home)
        n = snprintf(out, cap, "%s/XKS-memories", home);
    else
        return 0;
    if (n < 0 || (size_t)n >= cap)
        return 0;
    return create_dirs ? xksm__mkdir_p(out) : 1;
}

static int root_path(char *out, size_t cap) { return root_path_ex(out, cap, 1); }

int xksm_cli_default_store(char *out, size_t cap, int create_dirs)
{
    const char *e = getenv("XKSM_STORE");
    if (e && *e) {
        int n = snprintf(out, cap, "%s", e);
        return n > 0 && (size_t)n < cap;
    }
    char root[3072], dir[3200];
    if (!root_path_ex(root, sizeof root, create_dirs))
        return 0;
    int dn = snprintf(dir, sizeof dir, "%s/.index", root);
    if (dn < 0 || (size_t)dn >= sizeof dir)
        return 0;
    if (create_dirs && mkdir(dir, 0700) != 0 && errno != EEXIST)
        return 0;
    int sn = snprintf(out, cap, "%s/agents.xksm", dir);
    return sn > 0 && (size_t)sn < cap;
}

static int store_path(char *out, size_t cap) { return xksm_cli_default_store(out, cap, 1); }

/* the readable session files follow every stored turn unless XKSM_MIRROR=0 */
static void mirror(xksm *x, xksm_id source)
{
    const char *e = getenv("XKSM_MIRROR");
    char root[3072];
    if ((e && !strcmp(e, "0")) || !root_path(root, sizeof root))
        return;
    xksm_status s = xksm_mirror_turn(x, root, source);
    if (s != XKSM_OK && s != XKSM_EINVAL)
        fprintf(stderr, "xksm: session file: %s\n", xksm_errmsg(x));
}

static xksm *open_store(void)
{
    char path[4096];
    if (!store_path(path, sizeof path)) {
        fprintf(stderr, "xksm: no store path (set XKSM_STORE or HOME)\n");
        return NULL;
    }
    umask(077); /* the store and its WAL are private to the user */
    xksm *x = NULL;
    if (xksm_open(path, &x) != XKSM_OK) {
        fprintf(stderr, "xksm: %s: %s\n", path, xksm_errmsg(x));
        xksm_close(x);
        return NULL;
    }
    return x;
}

/* one harness context: names derived once */
typedef struct hctx {
    xksm *x;
    char harness[49], ns[49], ns_trace[56];
} hctx;

static int hctx_init(hctx *h, xksm *x, const char *harness)
{
    if (!harness_ok(harness)) {
        fprintf(stderr, "xksm: harness name must be 1..48 of [a-z0-9._-]: %s\n", harness);
        return 0;
    }
    h->x = x;
    snprintf(h->harness, sizeof h->harness, "%s", harness);
    snprintf(h->ns, sizeof h->ns, "%s", harness);
    snprintf(h->ns_trace, sizeof h->ns_trace, "%s-trace", harness);
    return 1;
}

static int paused(const hctx *h)
{
    const char *e = getenv("XKSM_PAUSE");
    if (e && *e && strcmp(e, "0"))
        return 1;
    char key[96], v[4];
    size_t n = 0;
    snprintf(key, sizeof key, "%s:paused", h->harness);
    return xksm_kv_get(h->x, key, v, sizeof v, &n) == XKSM_OK && n == 1 && v[0] == '1';
}

static void hex_bytes(const uint8_t *d, size_t len, char *out)
{
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < len; ++i) {
        out[2 * i] = hx[d[i] >> 4];
        out[2 * i + 1] = hx[d[i] & 15];
    }
    out[2 * len] = 0;
}

static void hex16(const char *text, size_t len, char out[33])
{
    uint8_t d[32];
    xksm__sha256(text, len, d);
    hex_bytes(d, 16, out);
}

/* one turn (or trace block) = one source with exact time, role and session; every chunk
 * carries event_us; the text's first line is the header "TIME | ROLE | session SID" */
static xksm_status store_turn(const hctx *h, int trace_ns, const char *role, const char *session,
                              const char *cwd, const char *text, size_t len, int64_t event_us)
{
    if (!len)
        return XKSM_OK;
    const char *sid = session && *session ? session : "unknown";
    char t[40], uri[640], head[256];
    fmt_time(event_us, t);
    int ul = snprintf(uri, sizeof uri, "xksm-turn://%s/%s/%s/%lld", h->harness, sid, role,
                      (long long)event_us);
    int hl = snprintf(head, sizeof head, "%s | %s | session %.8s\n", t, role, sid);
    if (ul < 0 || (size_t)ul >= sizeof uri || hl < 0 || (size_t)hl >= sizeof head)
        return XKSM_EINVAL;
    buf body = {0};
    if (!bput(&body, head, (size_t)hl) || !bput(&body, text, len)) {
        free(body.p);
        return XKSM_ENOMEM;
    }
    xksm_import_opts o = {0};
    o.ns = trace_ns ? h->ns_trace : h->ns;
    o.category = XKSM_CAT_EPISODIC;
    o.format = XKSM_FMT_TEXT;
    o.event_us = event_us;
    xksm_import_result r;
    xksm_status s = xksm_import_buffer(h->x, uri, body.p, body.n, &o, &r);
    free(body.p);
    if (s == XKSM_EXISTS)
        return XKSM_OK;
    if (s != XKSM_OK) {
        fprintf(stderr, "xksm: store %s turn: %s\n", role, xksm_errmsg(h->x));
        return s;
    }
    xksm_session_touch(h->x, h->harness, sid, cwd, event_us);
    mirror(h->x, r.source_id);
    return XKSM_OK;
}

/* ---- live dedup: a dialogue text stored from hook input is not stored again when the
 * transcript copy arrives (counter per harness, session, role, text hash) ----------------- */
static void live_key(const hctx *h, const char *session, const char *role, const char *text,
                     size_t len, char *key, size_t cap)
{
    char hx[33];
    hex16(text, len, hx);
    snprintf(key, cap, "%s:live:%s:%s:%s", h->harness, session ? session : "", role, hx);
}

/* ---- Claude Code and AGY transcript lines ----------------------------------------------- */
typedef struct block {
    char type[24];
    buf text, name, input, result, thinking;
} block;

typedef struct line {
    char type[24];
    int sidechain, meta;
    int64_t ts;
    char session[96];
    buf content; /* message.content when it is a string */
    block *b;
    size_t nb;
    /* AGY transcript.jsonl fields: source, created_at, content */
    char agy_source[24];
    int64_t agy_ts;
    buf agy_content;
} line;

static block *blk(line *L, size_t i)
{
    if (i >= 4096)
        return NULL;
    if (i >= L->nb) {
        block *nb = realloc(L->b, sizeof *nb * (i + 1));
        if (!nb)
            return NULL;
        memset(nb + L->nb, 0, sizeof *nb * (i + 1 - L->nb));
        L->b = nb;
        L->nb = i + 1;
    }
    return &L->b[i];
}

static int line_cb(void *ctx, const char *path, size_t pl, int kind, const char *v, size_t vl)
{
    line *L = ctx;
    if (pis(path, pl, "type") && kind == XKSM_JSON_STRING) {
        snprintf(L->type, sizeof L->type, "%.*s", (int)(vl < 64 ? vl : 64), v);
    } else if (pis(path, pl, "source") && kind == XKSM_JSON_STRING) {
        snprintf(L->agy_source, sizeof L->agy_source, "%.*s", (int)(vl < 64 ? vl : 64), v);
    } else if (pis(path, pl, "created_at") && kind == XKSM_JSON_STRING) {
        L->agy_ts = parse_iso(v, vl);
    } else if (pis(path, pl, "content") && kind == XKSM_JSON_STRING) {
        return bput(&L->agy_content, v, vl);
    } else if (pis(path, pl, "isSidechain")) {
        L->sidechain = kind == XKSM_JSON_BOOL && vl > 0 && v[0] == 't';
    } else if (pis(path, pl, "isMeta")) {
        L->meta = kind == XKSM_JSON_BOOL && vl > 0 && v[0] == 't';
    } else if (pis(path, pl, "timestamp") && kind == XKSM_JSON_STRING) {
        L->ts = parse_iso(v, vl);
    } else if (pis(path, pl, "sessionId") && kind == XKSM_JSON_STRING) {
        snprintf(L->session, sizeof L->session, "%.*s", (int)(vl < 95 ? vl : 95), v);
    } else if (pis(path, pl, "message.content") && kind == XKSM_JSON_STRING) {
        return bput(&L->content, v, vl);
    } else if (pl > 16 && !memcmp(path, "message.content[", 16)) {
        size_t i = 16, idx = 0;
        while (i < pl && path[i] >= '0' && path[i] <= '9')
            idx = idx * 10 + (size_t)(path[i++] - '0');
        if (i >= pl || path[i] != ']')
            return 1;
        ++i;
        const char *r = path + i;
        size_t rl = pl - i;
        block *B = blk(L, idx);
        if (!B)
            return 1;
        if (pis(r, rl, ".type") && kind == XKSM_JSON_STRING)
            snprintf(B->type, sizeof B->type, "%.*s", (int)(vl < 23 ? vl : 23), v);
        else if (pis(r, rl, ".text") && kind == XKSM_JSON_STRING)
            return bput(&B->text, v, vl);
        else if (pis(r, rl, ".name") && kind == XKSM_JSON_STRING)
            return bput(&B->name, v, vl);
        else if (pis(r, rl, ".thinking") && kind == XKSM_JSON_STRING)
            return bput(&B->thinking, v, vl);
        else if (rl >= 6 && !memcmp(r, ".input", 6) && kind != XKSM_JSON_NULL) {
            const char *k = r + 6;
            size_t kl = rl - 6;
            if (kl && *k == '.')
                ++k, --kl;
            return (!kl || (bput(&B->input, k, kl) && bput(&B->input, ": ", 2))) &&
                   bput(&B->input, v, vl) && bput(&B->input, "\n", 1);
        } else if ((pis(r, rl, ".content") ||
                    (rl > 14 && !memcmp(r, ".content[", 9) && !memcmp(r + rl - 5, ".text", 5))) &&
                   kind == XKSM_JSON_STRING) {
            if (B->result.n && !bput(&B->result, "\n", 1))
                return 0;
            return bput(&B->result, v, vl);
        }
    }
    return 1;
}

static void line_free(line *L)
{
    for (size_t i = 0; i < L->nb; ++i) {
        free(L->b[i].text.p);
        free(L->b[i].name.p);
        free(L->b[i].input.p);
        free(L->b[i].result.p);
        free(L->b[i].thinking.p);
    }
    free(L->b);
    free(L->content.p);
    free(L->agy_content.p);
}

/* Bounded strip of AGY <USER_REQUEST>...</USER_REQUEST> envelope (never reads past s[0..n)). */
static void strip_agy_request(const char *s, size_t n, const char **out_p, size_t *out_n)
{
    static const char open_tag[] = "<USER_REQUEST>";
    static const char close_tag[] = "</USER_REQUEST>";
    const char *p = s;
    size_t len = n;
    const char *a = find_sub(p, len, open_tag, sizeof open_tag - 1);
    if (a) {
        const char *body = a + (sizeof open_tag - 1);
        size_t rem = len - (size_t)(body - p);
        const char *b = find_sub(body, rem, close_tag, sizeof close_tag - 1);
        if (b) {
            p = body;
            len = (size_t)(b - body);
        }
    }
    while (len && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t'))
        ++p, --len;
    while (len && (p[len - 1] == ' ' || p[len - 1] == '\n' || p[len - 1] == '\r' || p[len - 1] == '\t'))
        --len;
    *out_p = p;
    *out_n = len;
}

/* harness plumbing in user text (reminders, slash-command echoes), not conversation */
static int plumbing(const char *s, size_t n)
{
    static const char *const pre[] = {"<system-reminder>", "<command-", "<local-command-",
                                      "Caveat: The messages below", "[Request interrupted",
                                      "The following is a <SYSTEM_MESSAGE>",
                                      "XKS-Memory (local store"};
    while (n && (*s == ' ' || *s == '\n' || *s == '\t' || *s == '\r'))
        ++s, --n;
    for (size_t i = 0; i < sizeof pre / sizeof *pre; ++i)
        if (n >= strlen(pre[i]) && !memcmp(s, pre[i], strlen(pre[i])))
            return 1;
    return n == 0;
}

typedef struct ingest_stats {
    size_t lines, bad_lines, dialogue, trace, skipped_live;
    char seen[64][33]; /* hashes of dialogue texts stored in this call (ring) */
    size_t nseen;
    int compacted; /* 1 when a compaction checkpoint was seen in the transcript */
    char last_step[1024];
    size_t last_step_n;
    char last_tool[1024];
    size_t last_tool_n;
} ingest_stats;

static void capture_tail(char dst[1024], size_t *dn, const char *s, size_t n)
{
    if (!s || !n)
        return;
    size_t max = 1000;
    const char *p = s;
    size_t len = n;
    if (len > max) {
        p = s + (len - max);
        len = max;
        while (len && (((unsigned char)*p & 0xC0u) == 0x80u))
            ++p, --len;
    }
    size_t keep = xksm__utf8_cut(p, len, max);
    memcpy(dst, p, keep);
    dst[keep] = 0;
    *dn = keep;
}

static int was_seen(const ingest_stats *st, const char *hx)
{
    size_t n = st->nseen < 64 ? st->nseen : 64;
    for (size_t i = 0; i < n; ++i)
        if (!strcmp(st->seen[i], hx))
            return 1;
    return 0;
}

static void dialogue(const hctx *h, const char *session, const char *cwd, const char *role,
                     const char *t, size_t n, int64_t ts, ingest_stats *st)
{
    char key[320], v[32];
    size_t vl = 0;
    live_key(h, session, role, t, n, key, sizeof key);
    if (xksm_kv_get(h->x, key, v, sizeof v - 1, &vl) == XKSM_OK) {
        int64_t left = 0;
        if (xksm_kv_add(h->x, key, -1, &left) == XKSM_OK && left <= 0)
            xksm_kv_delete(h->x, key);
        st->skipped_live++;
        return;
    }
    if (store_turn(h, 0, role, session, cwd, t, n, ts) == XKSM_OK) {
        st->dialogue++;
        hex16(t, n, st->seen[st->nseen++ % 64]);
        char lk[256];
        snprintf(lk, sizeof lk, "%s:last:%s:%s", h->harness, session ? session : "", role);
        xksm_kv_put(h->x, lk, st->seen[(st->nseen - 1) % 64], 32);
    }
}

static void trace(const hctx *h, const char *session, const char *cwd, const char *role,
                  const char *t, size_t n, int64_t ts, ingest_stats *st)
{
    size_t cap = env_size("XKSM_TRACE_MAX", 65536); /* bytes per block; 0 = unlimited */
    if (!n)
        return;
    xksm_status s;
    if (cap && n > cap) {
        buf b = {0};
        char note[96];
        size_t keep = xksm__utf8_cut(t, n, cap);
        int nl = snprintf(note, sizeof note, "\n[truncated: %zu of %zu bytes kept]", keep, n);
        size_t nn = clamp_sn(nl, sizeof note);
        s = bput(&b, t, keep) && nn > 0 && bput(&b, note, nn)
                ? store_turn(h, 1, role, session, cwd, b.p, b.n, ts)
                : XKSM_ENOMEM;
        free(b.p);
    } else {
        s = store_turn(h, 1, role, session, cwd, t, n, ts);
    }
    if (s == XKSM_OK)
        st->trace++;
}

static void ingest_line(const hctx *h, const char *s, size_t n, const char *fallback_session,
                        const char *cwd, ingest_stats *st)
{
    line L = {0};
    st->lines++;
    if (xksm__json_walk(s, n, line_cb, &L, NULL, NULL) != 1) {
        st->bad_lines++;
        line_free(&L);
        return;
    }
    const char *sid = L.session[0] ? L.session : fallback_session;
    if (L.agy_source[0]) { /* AGY transcript.jsonl line */
        int64_t ts = L.agy_ts ? L.agy_ts : now_us();
        if (!strcmp(L.type, "CHECKPOINT")) {
            st->compacted = 1;
        } else if (!strcmp(L.type, "USER_INPUT") && !strcmp(L.agy_source, "USER_EXPLICIT") &&
                   L.agy_content.n) {
            const char *up = NULL;
            size_t un = 0;
            strip_agy_request(L.agy_content.p, L.agy_content.n, &up, &un);
            if (un && !plumbing(up, un))
                dialogue(h, sid, cwd, "user", up, un, ts, st);
        } else if (!strcmp(L.type, "PLANNER_RESPONSE") && !strcmp(L.agy_source, "MODEL") &&
                   L.agy_content.n && !plumbing(L.agy_content.p, L.agy_content.n)) {
            dialogue(h, sid, cwd, "assistant", L.agy_content.p, L.agy_content.n, ts, st);
            capture_tail(st->last_step, &st->last_step_n, L.agy_content.p, L.agy_content.n);
        } else if (!strcmp(L.type, "GENERIC") && !strcmp(L.agy_source, "MODEL") &&
                   L.agy_content.n) {
            trace(h, sid, cwd, "tool_result", L.agy_content.p, L.agy_content.n, ts, st);
            capture_tail(st->last_tool, &st->last_tool_n, L.agy_content.p, L.agy_content.n);
        }
        line_free(&L);
        return;
    }
    int64_t ts = L.ts ? L.ts : now_us();
    int user = !strcmp(L.type, "user"), asst = !strcmp(L.type, "assistant");
    if ((user || asst) && !L.sidechain && !L.meta) {
        if (user && L.content.n && !plumbing(L.content.p, L.content.n))
            dialogue(h, sid, cwd, "user", L.content.p, L.content.n, ts, st);
        for (size_t i = 0; i < L.nb; ++i) {
            block *B = &L.b[i];
            if (!strcmp(B->type, "text") && B->text.n && !plumbing(B->text.p, B->text.n)) {
                dialogue(h, sid, cwd, user ? "user" : "assistant", B->text.p, B->text.n, ts, st);
                if (asst)
                    capture_tail(st->last_step, &st->last_step_n, B->text.p, B->text.n);
            } else if (!strcmp(B->type, "tool_use")) {
                buf t = {0};
                if (bputs(&t, "tool call: ") && bput(&t, bs(&B->name), B->name.n) &&
                    bput(&t, "\n", 1) && bput(&t, bs(&B->input), B->input.n)) {
                    trace(h, sid, cwd, "tool_use", t.p, t.n, ts, st);
                    capture_tail(st->last_tool, &st->last_tool_n, t.p, t.n);
                }
                free(t.p);
            } else if (!strcmp(B->type, "tool_result") && B->result.n) {
                trace(h, sid, cwd, "tool_result", B->result.p, B->result.n, ts, st);
                capture_tail(st->last_tool, &st->last_tool_n, B->result.p, B->result.n);
            } else if (!strcmp(B->type, "thinking") && B->thinking.n) {
                trace(h, sid, cwd, "thinking", B->thinking.p, B->thinking.n, ts, st);
            }
        }
    }
    line_free(&L);
}

/* the complete lines of a transcript after the recorded offset (at most budget bytes, 0 = all) */
static void ingest_transcript(const hctx *h, const char *path, const char *session,
                              const char *cwd, size_t budget, ingest_stats *st)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return;
    struct stat sb;
    if (fstat(fileno(f), &sb) != 0 || !S_ISREG(sb.st_mode)) {
        fclose(f);
        return;
    }
    char key[4200], v[32] = {0};
    snprintf(key, sizeof key, "%s:transcript:%s", h->harness, path);
    size_t vl = 0;
    long long off = 0;
    if (xksm_kv_get(h->x, key, v, sizeof v - 1, &vl) == XKSM_OK) {
        v[vl < sizeof v ? vl : sizeof v - 1] = 0;
        off = atoll(v);
    }
    if (off < 0 || off > (long long)sb.st_size)
        off = 0;
    size_t want = (size_t)(sb.st_size - off);
    if (budget && want > budget)
        want = budget;
    if (!want || fseeko(f, (off_t)off, SEEK_SET) != 0) {
        fclose(f);
        return;
    }
    char *data = malloc(want);
    size_t got = data ? fread(data, 1, want, f) : 0;
    fclose(f);
    size_t done = 0;
    for (size_t ls = 0; ls < got;) {
        size_t le = ls;
        while (le < got && data[le] != '\n')
            ++le;
        if (le >= got)
            break; /* incomplete last line: next time */
        if (le > ls)
            ingest_line(h, data + ls, le - ls, session, cwd, st);
        ls = le + 1;
        done = ls;
    }
    if (!done && budget && got == budget) {
        done = got;
        st->bad_lines++;
    }
    free(data);
    snprintf(v, sizeof v, "%lld", off + (long long)done);
    xksm_kv_put(h->x, key, v, strlen(v));
}

/* Keep the word-vector table current: skip xksm_memory_count when allow_build == 0,
 * and use flock() on <store>.build.lock to serialize rebuilds safely across processes. */
static void maintain(xksm *x, int allow_build)
{
    if (allow_build) {
        int64_t live = xksm_memory_count(x, NULL);
        size_t built = xksm_semantic_built_memories(x), total = live > 0 ? (size_t)live : 0;
        int need = (built == 0 && total >= 200) || (built && total * 4 >= built * 5);
        if (need) {
            int lfd = -1;
            const char *dbf = sqlite3_db_filename(x->db, "main");
            if (dbf && *dbf) {
                char lpath[4200];
                int ln = snprintf(lpath, sizeof lpath, "%s.build.lock", dbf);
                if (ln > 0 && (size_t)ln < sizeof lpath) {
                    lfd = open(lpath, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
                    if (lfd >= 0 && flock(lfd, LOCK_EX | LOCK_NB) != 0) {
                        close(lfd);
                        lfd = -1;
                        need = 0; /* another process holds the rebuild lock */
                    }
                }
            }
            if (need) {
                xksm_semantic_report r;
                if (xksm_semantic_build(x, NULL, &r) != XKSM_OK)
                    fprintf(stderr, "xksm: word-vector build: %s\n", xksm_errmsg(x));
            }
            if (lfd >= 0) {
                flock(lfd, LOCK_UN);
                close(lfd);
            }
        }
    }
    xksm_status s = xksm_semantic_update(x, NULL);
    if (s != XKSM_OK && s != XKSM_ENOTFOUND)
        fprintf(stderr, "xksm: embed: %s\n", xksm_errmsg(x));
}

/* ---- recall formatting ------------------------------------------------------------------ */
static void uri_parts(const char *uri, char *harness, size_t hc, char *sid, size_t sc, char *role,
                      size_t rc)
{
    harness[0] = sid[0] = role[0] = 0;
    if (strncmp(uri, "xksm-turn://", 12))
        return;
    const char *p = uri + 12, *a = strchr(p, '/');
    if (!a)
        return;
    snprintf(harness, hc, "%.*s", (int)(a - p), p);
    const char *b = strchr(a + 1, '/');
    if (!b)
        return;
    snprintf(sid, sc, "%.*s", (int)(b - a - 1), a + 1);
    const char *c = strchr(b + 1, '/');
    snprintf(role, rc, "%.*s", (int)(c ? c - b - 1 : (long)strlen(b + 1)), b + 1);
}

/* ---- per-session injected-memory tracking ----------------------------------------------- */
typedef struct inj_entry {
    int64_t id;
    uint64_t turn;
} inj_entry;

enum { INJ_MAX = 256 };

static void inj_key(const hctx *h, const char *sid, char *key, size_t cap)
{
    snprintf(key, cap, "%s:injected:%s", h->harness, sid && *sid ? sid : "unknown");
}

static size_t inj_load(const hctx *h, const char *sid, inj_entry out[INJ_MAX])
{
    char key[320];
    size_t len = 0;
    inj_key(h, sid, key, sizeof key);
    if (xksm_kv_get(h->x, key, out, INJ_MAX * sizeof *out, &len) != XKSM_OK)
        return 0;
    size_t n = len / sizeof *out;
    return n > INJ_MAX ? INJ_MAX : n;
}

static int inj_suppressed(const inj_entry *e, size_t n, xksm_id id, uint64_t turn, uint64_t cd)
{
    if (!cd)
        return 0;
    for (size_t i = 0; i < n; ++i)
        if (e[i].id == id && turn >= e[i].turn && (turn - e[i].turn) < cd)
            return 1;
    return 0;
}

static void inj_record(const hctx *h, const char *sid, inj_entry e[INJ_MAX], size_t *np,
                       const xksm_id *ids, size_t nid, uint64_t turn)
{
    if (!nid || !sid || !*sid)
        return;
    size_t n = *np;
    for (size_t k = 0; k < nid; ++k) {
        int found = 0;
        for (size_t i = 0; i < n; ++i)
            if (e[i].id == ids[k]) {
                e[i].turn = turn;
                found = 1;
                break;
            }
        if (!found) {
            if (n < INJ_MAX) {
                e[n++] = (inj_entry){ids[k], turn};
            } else {
                size_t old = 0;
                for (size_t i = 1; i < n; ++i)
                    if (e[i].turn < e[old].turn)
                        old = i;
                e[old] = (inj_entry){ids[k], turn};
            }
        }
    }
    *np = n;
    char key[320];
    inj_key(h, sid, key, sizeof key);
    xksm_kv_put(h->x, key, e, n * sizeof *e);
}

static void inj_clear(const hctx *h, const char *sid)
{
    if (!sid || !*sid)
        return;
    char key[320];
    inj_key(h, sid, key, sizeof key);
    xksm_kv_delete(h->x, key);
}

static uint64_t next_turn_seq(const hctx *h, const char *sid)
{
    if (!sid || !*sid)
        return 1;
    char key[320];
    int64_t v = 1;
    snprintf(key, sizeof key, "%s:turn_seq:%s", h->harness, sid);
    if (xksm_kv_add(h->x, key, 1, &v) != XKSM_OK || v < 1)
        return 1;
    return (uint64_t)v;
}

static size_t format_hits_ids(xksm *x, const xksm_id *ids, size_t n, const char *exclude_session,
                              size_t k, size_t per_hit, size_t total_cap, int show_harness,
                              xksm_id *shown_ids, buf *out)
{
    size_t shown = 0;
    for (size_t i = 0; i < n && shown < k; ++i) {
        xksm_memory m;
        if (xksm_memory_get(x, ids[i], &m) != XKSM_OK)
            continue;
        char uri[700] = {0}, har[64], sid[128], role[32];
        if (m.source_id)
            xksm_source_info(x, m.source_id, uri, sizeof uri, NULL);
        uri_parts(uri, har, sizeof har, sid, sizeof sid, role, sizeof role);
        if (exclude_session && *exclude_session && !strcmp(sid, exclude_session)) {
            xksm_memory_free(&m);
            continue;
        }
        char t[40];
        fmt_time(m.event_us != XKSM_TIME_NONE ? m.event_us : m.created_us, t);
        const char *body = m.text;
        size_t bl = m.text_len;
        const char *nl = memchr(body, '\n', bl), *tag = find_sub(body, bl, " | session ", 11);
        if (nl && tag && tag < nl) {
            bl -= (size_t)(nl + 1 - body);
            body = nl + 1;
        }
        size_t keep = xksm__utf8_cut(body, bl, per_hit);
        buf ln = {0};
        char head[256];
        int hl = show_harness
                     ? snprintf(head, sizeof head, "[%s | %s | %s | session %.8s | memory %lld] ", t,
                                har[0] ? har : "-", role[0] ? role : "note", sid[0] ? sid : "-",
                                (long long)m.id)
                     : snprintf(head, sizeof head, "[%s | %s | session %.8s | memory %lld] ", t,
                                role[0] ? role : "note", sid[0] ? sid : "-", (long long)m.id);
        size_t hn = clamp_sn(hl, sizeof head);
        int ok = hn > 0 && bput(&ln, head, hn);
        for (size_t j = 0; ok && j < keep; ++j) {
            char c = body[j] == '\n' || body[j] == '\r' || body[j] == '\t' ? ' ' : body[j];
            ok = bput(&ln, &c, 1);
        }
        ok = ok && (keep == bl || bputs(&ln, " [...]")) && bput(&ln, "\n", 1);
        if (ok && out->n + ln.n <= total_cap) {
            bput(out, ln.p, ln.n);
            if (shown_ids)
                shown_ids[shown] = m.id;
            ++shown;
        }
        free(ln.p);
        xksm_memory_free(&m);
        if (out->n + 80 > total_cap)
            break;
    }
    return shown;
}

static size_t format_hits(xksm *x, const xksm_id *ids, size_t n, const char *exclude_session,
                          size_t k, size_t per_hit, size_t total_cap, int show_harness, buf *out)
{
    return format_hits_ids(x, ids, n, exclude_session, k, per_hit, total_cap, show_harness, NULL,
                           out);
}

static size_t recall_text(xksm *x, const char *query, const char *ns, const char *exclude_session,
                          size_t k, size_t per_hit, size_t cap, buf *out)
{
    xksm_hybrid_opts ho = {0};
    ho.ns = ns;
    ho.limit = k * 3 + 8;
    xksm_hybrid_result r;
    if (xksm__semantic_recall_nosnip(x, query, NULL, &ho, &r) != XKSM_OK)
        return 0;
    xksm_id *ids = malloc(sizeof *ids * (r.count ? r.count : 1));
    size_t shown = 0;
    if (ids) {
        for (size_t i = 0; i < r.count; ++i)
            ids[i] = r.hits[i].id;
        shown = format_hits(x, ids, r.count, exclude_session, k, per_hit, cap, ns == NULL, out);
        free(ids);
    }
    xksm_hybrid_free(&r);
    return shown;
}

/* Return 1 if tool_name is generic harness scaffolding (adds noise to semantic queries). */
static int generic_tool_name(const char *t)
{
    static const char *const skip[] = {
        "read_file", "run_command", "edit_file", "write_file", "manage_task",
        "update_steps", "list_resources", "read_resource", "grep_search", "find_by_name",
        "invoke_subagent", "manage_subagents", "send_message", "ask_question",
        "Bash", "bash", "Read", "read", "Edit", "edit", "Write", "write",
        "Grep", "grep", "Glob", "glob", "Agent", "Task"
    };
    if (!t || !*t)
        return 1;
    for (size_t i = 0; i < sizeof skip / sizeof *skip; ++i)
        if (!strcmp(t, skip[i]))
            return 1;
    return 0;
}

/* Skip generic tool-wrapper boilerplate line prefixes. */
static size_t skip_boilerplate_line(const char *s, size_t i, size_t n)
{
    static const char *const pfx[] = {
        "Created At:", "Completed At:", "Showing lines ", "Partial read (",
        "Command exited with code ", "Command output:", "Log: file://", "Task id "
    };
    for (size_t k = 0; k < sizeof pfx / sizeof *pfx; ++k) {
        size_t pl = strlen(pfx[k]);
        if (i + pl <= n && !memcmp(s + i, pfx[k], pl)) {
            while (i < n && s[i] != '\n')
                ++i;
            return i;
        }
    }
    return SIZE_MAX;
}

/* Strip noisy timestamp/delimiter/tool-scaffolding lines and line-number prefixes from queries. */
static void append_query_clean(buf *q, const char *s, size_t n, size_t cap)
{
    static const char delim_open[] = "\x3c\xe2\x80\xa2\xe2\x80\xa2\xe2\x80\xa2\x3e";
    static const char delim_close[] = "\x3c/\xe2\x80\xa2\xe2\x80\xa2\xe2\x80\xa2\x3e";
    const size_t open_len = sizeof delim_open - 1;
    const size_t close_len = sizeof delim_close - 1;
    if (!s || !n || q->n >= cap)
        return;
    if (q->n && q->p[q->n - 1] != ' ')
        bput(q, " ", 1);
    size_t i = 0;
    int prev_sp = 1, line_start = 1;
    while (i < n && q->n < cap) {
        if (i + open_len <= n && !memcmp(s + i, delim_open, open_len)) {
            i += open_len;
            continue;
        }
        if (i + close_len <= n && !memcmp(s + i, delim_close, close_len)) {
            i += close_len;
            continue;
        }
        if (line_start) {
            size_t skipped = skip_boilerplate_line(s, i, n);
            if (skipped != SIZE_MAX) {
                i = skipped;
                continue;
            }
            /* Strip leading numbered output prefixes such as "1050: " */
            size_t d = i;
            while (d < n && s[d] >= '0' && s[d] <= '9' && d - i < 7)
                ++d;
            if (d > i && d + 1 < n && s[d] == ':' && (s[d + 1] == ' ' || s[d + 1] == '\t')) {
                i = d + 2;
                line_start = 0;
                continue;
            }
        }
        /* Strip inline "file://" URI scheme prefix */
        if (i + 7 <= n && !memcmp(s + i, "file://", 7)) {
            i += 7;
            continue;
        }
        unsigned char c = (unsigned char)s[i];
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (c == '\n' || c == '\r')
                line_start = 1;
            if (!prev_sp) {
                bput(q, " ", 1);
                prev_sp = 1;
            }
            ++i;
            continue;
        }
        line_start = 0;
        size_t cl = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
        if (i + cl > n)
            cl = n - i;
        if (q->n + cl > cap)
            break;
        bput(q, s + i, cl);
        prev_sp = 0;
        i += cl;
    }
}

static void build_turn_query(const char *prompt, size_t prompt_n, const char *tool_name,
                             const char *tool_ctx, size_t tool_ctx_n, const ingest_stats *st,
                             int is_mid_turn, buf *q)
{
    const char *pp = prompt;
    size_t pn = prompt_n;
    if (pp && pn)
        strip_agy_request(pp, pn, &pp, &pn);
    if (!is_mid_turn) {
        append_query_clean(q, pp, pn, 2048);
        return;
    }
    if (!generic_tool_name(tool_name))
        append_query_clean(q, tool_name, strlen(tool_name), 1200);
    if (tool_ctx && tool_ctx_n)
        append_query_clean(q, tool_ctx, tool_ctx_n, 1200);
    if (st && st->last_tool_n)
        append_query_clean(q, st->last_tool, st->last_tool_n, 1400);
    if (st && st->last_step_n)
        append_query_clean(q, st->last_step, st->last_step_n, 1600);
    /* Only append the user prompt on mid-turns when tool/step context is sparse, so
     * conversational user prompts do not pollute concrete mid-loop tool queries. */
    if (q->n < 48 && pp && pn)
        append_query_clean(q, pp, pn, 2048);
}

/* Return 1 when cwd identifies a specific project directory (not /, /tmp, or plain $HOME). */
static int is_project_cwd(const char *cwd)
{
    if (!cwd || cwd[0] != '/' || !cwd[1])
        return 0;
    if (!strcmp(cwd, "/tmp") || !strcmp(cwd, "/var/tmp"))
        return 0;
    const char *home = getenv("HOME");
    if (home && !strcmp(cwd, home))
        return 0;
    return 1;
}

static int cwd_matches_project(const char *cand_cwd, const char *cur_cwd)
{
    if (!cand_cwd || !*cand_cwd || !cur_cwd || !*cur_cwd)
        return 0;
    size_t cl = strlen(cur_cwd), dl = strlen(cand_cwd);
    if (cl == dl && !strcmp(cand_cwd, cur_cwd))
        return 1;
    if (dl > cl && !memcmp(cand_cwd, cur_cwd, cl) && cand_cwd[cl] == '/')
        return 1;
    if (cl > dl && is_project_cwd(cand_cwd) && !memcmp(cur_cwd, cand_cwd, dl) &&
        cur_cwd[dl] == '/')
        return 1;
    return 0;
}

static const char *session_cwd_of(const xksm_session_info *sl, size_t nsl, const char *sid)
{
    if (!sl || !sid || !*sid)
        return NULL;
    for (size_t i = 0; i < nsl; ++i)
        if (sl[i].id && !strcmp(sl[i].id, sid))
            return sl[i].cwd;
    return NULL;
}

typedef struct ranked_cand {
    xksm_id id;
    double score;
    int same_proj;
} ranked_cand;

static int cmp_ranked_cand(const void *a, const void *b)
{
    const ranked_cand *x = (const ranked_cand *)a, *y = (const ranked_cand *)b;
    if (x->same_proj != y->same_proj)
        return y->same_proj - x->same_proj;
    if (y->score > x->score)
        return 1;
    if (y->score < x->score)
        return -1;
    return (x->id > y->id) - (x->id < y->id);
}

static size_t turn_context_block(const hctx *h, const char *query, const char *session,
                                 const char *cwd, uint64_t turn, int is_mid_turn,
                                 size_t k_override, size_t cap_override, int track_session,
                                 buf *out)
{
    /* Dynamic per-turn recall range relative to eligible gate-passing recalled memory count:
     * mid-turn defaults [1..8] hits / [900..4800] chars; prompt-turn [1..10] / [1200..6000].
     * Explicit --k N or XKSM_TURN_RECALL_K / XKSM_RECALL_K pins k_min == k_max. */
    size_t k_min, k_max;
    if (k_override) {
        k_min = k_max = k_override;
    } else {
        const char *fixed_env = is_mid_turn ? getenv("XKSM_TURN_RECALL_K")
                                            : getenv("XKSM_RECALL_K");
        if (fixed_env && *fixed_env) {
            size_t fk = env_size(is_mid_turn ? "XKSM_TURN_RECALL_K" : "XKSM_RECALL_K",
                                 is_mid_turn ? 3 : 4);
            k_min = k_max = fk;
        } else {
            k_min = env_size(is_mid_turn ? "XKSM_TURN_K_MIN" : "XKSM_RECALL_K_MIN", 1);
            k_max = env_size(is_mid_turn ? "XKSM_TURN_K_MAX" : "XKSM_RECALL_K_MAX",
                             is_mid_turn ? 8 : 10);
        }
    }
    if (!k_max || !query || !*query)
        return 0;
    if (k_max > 32)
        k_max = 32;
    if (k_min > k_max)
        k_min = k_max;

    size_t cap_min = is_mid_turn ? 900 : 1200;
    size_t cap_max = cap_override ? cap_override
                                  : (is_mid_turn ? env_size("XKSM_TURN_CHARS", 4800)
                                                 : env_size("XKSM_CONTEXT_CHARS", 6000));
    if (cap_max > 9500)
        cap_max = 9500;
    if (cap_min > cap_max)
        cap_min = cap_max;

    /* Cooldown is disabled by default (0); set XKSM_INJECT_COOLDOWN=N (>0) to opt in. */
    uint64_t cooldown = (uint64_t)env_size("XKSM_INJECT_COOLDOWN", 0);
    double min_cos = is_mid_turn ? env_double("XKSM_TURN_MIN_COS", 0.55)
                                 : env_double("XKSM_PROMPT_MIN_COS", 0.50);
    double hi_cos = env_double("XKSM_TURN_HI_COS", 0.78);
    double min_bm25 = env_double("XKSM_TURN_MIN_BM25", -1.0);
    if (min_bm25 < 0.0) {
        size_t built = xksm_semantic_built_memories(h->x);
        min_bm25 = built >= 500 ? 15.0 : (built >= 50 ? 6.0 : 0.0);
    }
    inj_entry inj[INJ_MAX];
    size_t ninj = (track_session && cooldown > 0 && session && *session) ? inj_load(h, session, inj) : 0;

    xksm_hybrid_opts ho = {0};
    ho.ns = h->ns;
    ho.limit = k_max * 4 + 24;
    ho.depth = ho.limit > 64 ? ho.limit : 64;
    xksm_hybrid_result r;
    if (xksm__semantic_recall_nosnip(h->x, query, NULL, &ho, &r) != XKSM_OK)
        return 0;
    int have_vec = xksm_semantic_dim(h->x) > 0;
    int use_proj = is_project_cwd(cwd) && r.count > 0;
    xksm_session_info *slist = NULL;
    size_t nslist = 0;
    if (use_proj)
        (void)xksm_session_list(h->x, h->harness, 256, &slist, &nslist);

    ranked_cand *rc = malloc(sizeof *rc * (r.count ? r.count : 1));
    xksm_id *cand = malloc(sizeof *cand * (r.count ? r.count : 1));
    xksm_id *emitted = malloc(sizeof *emitted * k_max);
    size_t ncand = 0, shown = 0;
    if (rc && cand && emitted) {
        for (size_t i = 0; i < r.count; ++i) {
            const xksm_hybrid_hit *hh = &r.hits[i];
            if (track_session && cooldown > 0 && inj_suppressed(inj, ninj, hh->id, turn, cooldown))
                continue;
            /* Fast pre-check before touching SQLite memory_get / session lookup. */
            if (have_vec) {
                double max_cos = hh->vector_score + (use_proj ? 0.06 : 0.0);
                int can_dual = hh->vector_rank > 0 && max_cos >= min_cos &&
                               hh->lexical_rank > 0 && hh->lexical_score >= min_bm25;
                int can_vec = hh->vector_rank > 0 && max_cos >= hi_cos;
                if (!can_dual && !can_vec)
                    continue;
            } else if (is_mid_turn &&
                       !(hh->lexical_rank > 0 &&
                         hh->lexical_rank <= (k_max * 2 > 8 ? k_max * 2 : 8))) {
                continue;
            }
            int same_proj = 0;
            if ((session && *session) || (use_proj && slist)) {
                xksm_memory m;
                if (xksm_memory_get(h->x, hh->id, &m) == XKSM_OK) {
                    char uri[700] = {0}, har[64], msid[128], role[32];
                    if (m.source_id)
                        xksm_source_info(h->x, m.source_id, uri, sizeof uri, NULL);
                    uri_parts(uri, har, sizeof har, msid, sizeof msid, role, sizeof role);
                    if (session && *session && !strcmp(msid, session)) {
                        xksm_memory_free(&m);
                        continue;
                    }
                    if (use_proj && slist)
                        same_proj = cwd_matches_project(session_cwd_of(slist, nslist, msid), cwd);
                    xksm_memory_free(&m);
                }
            }
            if (have_vec) {
                double eff_cos = hh->vector_score + (same_proj ? 0.06 : 0.0);
                if (eff_cos > 1.0)
                    eff_cos = 1.0;
                int dual_ok = hh->vector_rank > 0 && eff_cos >= min_cos &&
                              hh->lexical_rank > 0 && hh->lexical_score >= min_bm25;
                int pure_vec_ok = hh->vector_rank > 0 && eff_cos >= hi_cos;
                if (!dual_ok && !pure_vec_ok)
                    continue;
                rc[ncand++] = (ranked_cand){hh->id, hh->score + (same_proj ? 0.005 : 0.0), same_proj};
            } else {
                rc[ncand++] = (ranked_cand){hh->id, hh->score + (same_proj ? 0.005 : 0.0), same_proj};
            }
        }
        if (ncand) {
            if (use_proj && ncand > 1)
                qsort(rc, ncand, sizeof *rc, cmp_ranked_cand);
            for (size_t i = 0; i < ncand; ++i)
                cand[i] = rc[i].id;

            /* Scale emitted memory count and char budget dynamically within [k_min, k_max]
             * relative to ncand (saturating smoothly at 2 * k_max eligible recalled memories). */
            size_t k_dyn = k_min;
            if (k_max > k_min) {
                size_t span = k_max - k_min;
                size_t sat = k_max * 2;
                size_t num = ncand >= sat ? sat : ncand;
                k_dyn = k_min + (span * num + sat / 2) / sat;
            }
            if (k_dyn > ncand)
                k_dyn = ncand;
            if (k_dyn > k_max)
                k_dyn = k_max;

            size_t cap_dyn = cap_max;
            if (!cap_override && k_max > k_min && cap_max > cap_min) {
                size_t span = k_max - k_min;
                size_t step = k_dyn > k_min ? k_dyn - k_min : 0;
                cap_dyn = cap_min + ((cap_max - cap_min) * step + span / 2) / span;
            }

            if (is_mid_turn) {
                bputs(out, "XKS-Memory (local store, vocab-vector turn recall) surfaced these "
                           "additional earlier-session turns of this harness relevant to the "
                           "current step:\n");
            } else {
                bputs(out, "XKS-Memory (local store) recalled these earlier turns of this harness "
                           "related to the prompt; each shows when it happened:\n");
            }
            size_t base = out->n;
            shown = format_hits_ids(h->x, cand, ncand, session, k_dyn, 600, base + cap_dyn, 0,
                                    emitted, out);
            if (!shown)
                out->n = 0;
            else if (track_session && cooldown > 0)
                inj_record(h, session, inj, &ninj, emitted, shown, turn);
        }
    }
    xksm_session_list_free(slist, nslist);
    free(rc);
    free(cand);
    free(emitted);
    xksm_hybrid_free(&r);
    return shown;
}

static size_t context_block(const hctx *h, const char *prompt, const char *session, buf *out)
{
    return turn_context_block(h, prompt, session, NULL, 1, 0, 0, 0, 0, out);
}

/* ---- Claude Code, AGY and Cursor hook --------------------------------------------------- */
typedef struct hook_in {
    buf event, session, transcript, prompt, last, cwd, cursor_ver;
    buf ev_camel, conv_id, tr_camel, last_user, tool_name, tool_ctx;
    long invocation_num;
    int is_agy_hint;
} hook_in;

static int hook_cb(void *ctx, const char *path, size_t pl, int kind, const char *v, size_t vl)
{
    hook_in *h = ctx;
    if (pis(path, pl, "invocationNum") && kind == XKSM_JSON_NUMBER) {
        h->invocation_num = strtol(v, NULL, 10);
        h->is_agy_hint = 1;
        return 1;
    }
    if (pis(path, pl, "conversationId") && kind == XKSM_JSON_STRING) {
        h->is_agy_hint = 1;
        return bput(&h->conv_id, v, vl);
    }
    if (pis(path, pl, "hookEventName") && kind == XKSM_JSON_STRING) {
        h->is_agy_hint = 1;
        return bput(&h->ev_camel, v, vl);
    }
    if (pis(path, pl, "transcriptPath") && kind == XKSM_JSON_STRING) {
        h->is_agy_hint = 1;
        return bput(&h->tr_camel, v, vl);
    }
    if (pis(path, pl, "lastUserInput") && kind == XKSM_JSON_STRING) {
        h->is_agy_hint = 1;
        return bput(&h->last_user, v, vl);
    }
    if (pis(path, pl, "artifactDirectoryPath") || pis(path, pl, "modelName")) {
        h->is_agy_hint = 1;
        return 1;
    }
    if (kind == XKSM_JSON_STRING) {
        if (pis(path, pl, "hook_event_name"))
            return bput(&h->event, v, vl);
        if (pis(path, pl, "session_id"))
            return bput(&h->session, v, vl);
        if (pis(path, pl, "transcript_path"))
            return bput(&h->transcript, v, vl);
        if (pis(path, pl, "prompt"))
            return bput(&h->prompt, v, vl);
        if (pis(path, pl, "last_assistant_message"))
            return bput(&h->last, v, vl);
        if (pis(path, pl, "cwd"))
            return bput(&h->cwd, v, vl);
        if (pis(path, pl, "cursor_version"))
            return bput(&h->cursor_ver, v, vl);
        if (pis(path, pl, "tool_name") || pis(path, pl, "toolCall.name"))
            return bput(&h->tool_name, v, vl);
    }
    if (kind != XKSM_JSON_NULL && h->tool_ctx.n < 1500 &&
        ((pl >= 10 && !memcmp(path, "tool_input", 10)) ||
         (pl >= 13 && !memcmp(path, "tool_response", 13)) ||
         (pl >= 13 && !memcmp(path, "toolCall.args", 13)) || pis(path, pl, "error"))) {
        size_t take = vl;
        if (h->tool_ctx.n + take > 1500)
            take = xksm__utf8_cut(v, vl, 1500 - h->tool_ctx.n);
        if (h->tool_ctx.n && !bput(&h->tool_ctx, " ", 1))
            return 0;
        return bput(&h->tool_ctx, v, take);
    }
    return 1;
}

static void live(const hctx *h, const char *session, const char *cwd, const char *role,
                 const buf *t, const ingest_stats *st)
{
    if (!t->n || plumbing(t->p, t->n))
        return;
    char hx[33];
    hex16(t->p, t->n, hx);
    char lk[256], last[33] = {0};
    size_t ll = 0;
    snprintf(lk, sizeof lk, "%s:last:%s:%s", h->harness, session ? session : "", role);
    int stored = was_seen(st, hx) ||
                 (xksm_kv_get(h->x, lk, last, 32, &ll) == XKSM_OK && ll == 32 &&
                  !memcmp(last, hx, 32));
    if (stored)
        return;
    if (store_turn(h, 0, role, session, cwd, t->p, t->n, now_us()) == XKSM_OK) {
        char key[320];
        live_key(h, session, role, t->p, t->n, key, sizeof key);
        xksm_kv_add(h->x, key, 1, NULL);
    }
}

static void prof(const char *what, double *t)
{
    double n = xksm__now_s();
    if (getenv("XKSM_PROFILE"))
        fprintf(stderr, "xksm profile: %-10s %.4f s\n", what, n - *t);
    *t = n;
}

static void emit_claude_context(const char *event_name, const buf *ctx)
{
    buf o = {0};
    bputs(&o, "{\"hookSpecificOutput\":{\"hookEventName\":\"");
    bjson(&o, event_name, strlen(event_name));
    bputs(&o, "\",\"additionalContext\":\"");
    bjson(&o, ctx->p, ctx->n);
    bputs(&o, "\"}}\n");
    if (o.p)
        fwrite(o.p, 1, o.n, stdout);
    free(o.p);
}

static void emit_agy_inject(const buf *ctx)
{
    if (!ctx || !ctx->n) {
        fputs("{}\n", stdout);
        return;
    }
    buf o = {0};
    bputs(&o, "{\"injectSteps\":[{\"systemMessage\":{\"systemMessage\":\"");
    bjson(&o, ctx->p, ctx->n);
    bputs(&o, "\"}}]}\n");
    if (o.p)
        fwrite(o.p, 1, o.n, stdout);
    free(o.p);
}

static void hook_agy(const hctx *h, const hook_in *hi, const char *ev, const char *sid,
                     const char *tr, const char *cwd, double *pt)
{
    ingest_stats st = {0};
    if (!strcmp(ev, "PreInvocation")) {
        if (*tr)
            ingest_transcript(h, tr, sid, cwd, env_size("XKSM_INGEST_BUDGET", 8u << 20), &st);
        if (st.compacted)
            inj_clear(h, sid);
        prof("ingest", pt);
        const char *up = NULL;
        size_t un = 0;
        int prompt_changed = 0;
        if (hi->last_user.n) {
            strip_agy_request(hi->last_user.p, hi->last_user.n, &up, &un);
            if (un && !plumbing(up, un)) {
                char hx[33], pk[256], prev[33] = {0};
                size_t pl = 0;
                hex16(up, un, hx);
                snprintf(pk, sizeof pk, "%s:agy_prompt:%s", h->harness, sid);
                if (xksm_kv_get(h->x, pk, prev, 32, &pl) != XKSM_OK || pl != 32 ||
                    memcmp(prev, hx, 32)) {
                    prompt_changed = 1;
                    buf ub = {(char *)up, un, un};
                    live(h, sid, cwd, "user", &ub, &st);
                    xksm_kv_put(h->x, pk, hx, 32);
                }
            }
        }
        prof("store", pt);
        uint64_t turn = next_turn_seq(h, sid);
        int is_mid_turn = (hi->invocation_num > 1) || (turn > 1 && !prompt_changed && !st.compacted);
        buf q = {0}, ctx = {0};
        build_turn_query(up, un, bs(&hi->tool_name), bs(&hi->tool_ctx), hi->tool_ctx.n, &st,
                         is_mid_turn, &q);
        size_t shown = turn_context_block(h, bs(&q), sid, cwd, turn, is_mid_turn, 0, 0, 1, &ctx);
        prof("recall", pt);
        maintain(h->x, 0);
        prof("embed", pt);
        emit_agy_inject(shown ? &ctx : NULL);
        free(q.p);
        free(ctx.p);
    } else if (!strcmp(ev, "PostToolUse") || !strcmp(ev, "PostInvocation") ||
               !strcmp(ev, "SessionStart")) {
        if (*tr)
            ingest_transcript(h, tr, sid, cwd, env_size("XKSM_INGEST_BUDGET", 8u << 20), &st);
        if (st.compacted)
            inj_clear(h, sid);
        maintain(h->x, 0);
        fputs("{}\n", stdout);
    } else if (!strcmp(ev, "Stop")) {
        if (*tr)
            ingest_transcript(h, tr, sid, cwd, 0, &st);
        if (st.compacted)
            inj_clear(h, sid);
        maintain(h->x, 1);
        fputs("{\"decision\":\"allow\"}\n", stdout);
    } else {
        fputs("{}\n", stdout);
    }
}

static void hook_claude_or_cursor(const hctx *h, const hook_in *hi, const char *ev, const char *sid,
                                  const char *tr, const char *cwd, int is_cursor, double *pt)
{
    ingest_stats st = {0};
    int prompt_ev = !strcmp(ev, "UserPromptSubmit") ||
                    (is_cursor && !strcmp(ev, "beforeSubmitPrompt"));
    int post_ev = !strcmp(ev, "PostToolUse") || (is_cursor && !strcmp(ev, "postToolUse"));
    int stop_ev = !strcmp(ev, "Stop") || (is_cursor && !strcmp(ev, "stop"));
    int end_ev = !strcmp(ev, "SessionEnd") || (is_cursor && !strcmp(ev, "sessionEnd"));
    int compact_ev = !strcmp(ev, "PreCompact") || (is_cursor && !strcmp(ev, "preCompact"));

    if (prompt_ev) {
        if (*tr)
            ingest_transcript(h, tr, sid, cwd, env_size("XKSM_INGEST_BUDGET", 8u << 20), &st);
        if (st.compacted)
            inj_clear(h, sid);
        prof("ingest", pt);
        uint64_t turn = next_turn_seq(h, sid);
        if (hi->prompt.n && *sid) {
            char pk[256];
            size_t keep = xksm__utf8_cut(hi->prompt.p, hi->prompt.n, 800);
            snprintf(pk, sizeof pk, "%s:cur_prompt:%s", h->harness, sid);
            xksm_kv_put(h->x, pk, hi->prompt.p, keep);
        }
        buf ctx = {0};
        size_t shown = turn_context_block(h, bs(&hi->prompt), sid, cwd, turn, 0, 0, 0, 1, &ctx);
        prof("recall", pt);
        live(h, sid, cwd, "user", &hi->prompt, &st);
        prof("store", pt);
        maintain(h->x, 0);
        prof("embed", pt);
        if (shown && !is_cursor)
            emit_claude_context("UserPromptSubmit", &ctx);
        free(ctx.p);
    } else if (post_ev) {
        if (*tr)
            ingest_transcript(h, tr, sid, cwd, env_size("XKSM_INGEST_BUDGET", 8u << 20), &st);
        if (st.compacted)
            inj_clear(h, sid);
        uint64_t turn = next_turn_seq(h, sid);
        char ap[801] = {0};
        size_t apn = 0;
        const char *qp = bs(&hi->prompt);
        size_t qpn = hi->prompt.n;
        if (!qpn && *sid) {
            char pk[256];
            snprintf(pk, sizeof pk, "%s:cur_prompt:%s", h->harness, sid);
            if (xksm_kv_get(h->x, pk, ap, sizeof ap - 1, &apn) == XKSM_OK && apn) {
                if (apn >= sizeof ap)
                    apn = sizeof ap - 1;
                ap[apn] = 0;
                qp = ap;
                qpn = apn;
            }
        }
        buf q = {0}, ctx = {0};
        build_turn_query(qp, qpn, bs(&hi->tool_name), bs(&hi->tool_ctx), hi->tool_ctx.n, &st, 1,
                         &q);
        size_t shown = turn_context_block(h, bs(&q), sid, cwd, turn, 1, 0, 0, 1, &ctx);
        maintain(h->x, 0);
        if (shown && !is_cursor)
            emit_claude_context("PostToolUse", &ctx);
        free(q.p);
        free(ctx.p);
    } else if (stop_ev || end_ev || compact_ev) {
        if (compact_ev)
            inj_clear(h, sid);
        if (*tr)
            ingest_transcript(h, tr, sid, cwd, 0, &st);
        if (stop_ev)
            live(h, sid, cwd, "assistant", &hi->last, &st);
        maintain(h->x, 1);
    }
}

int xksm_cli_hook(const char *harness)
{
    buf in = {0};
    double pt = xksm__now_s();
    hook_in hi = {0};
    if (!read_all(stdin, &in) || xksm__json_walk(in.p, in.n, hook_cb, &hi, NULL, NULL) != 1) {
        fprintf(stderr, "xksm hook: unreadable hook input\n");
        if (harness && !strcmp(harness, "agy"))
            fputs("{}\n", stdout);
        goto done;
    }
    int is_cursor = hi.cursor_ver.n > 0;
    int is_agy = !is_cursor && (hi.is_agy_hint || (harness && !strcmp(harness, "agy")));
    if (is_cursor)
        harness = "cursor";
    else if (is_agy && !harness)
        harness = "agy";
    xksm *x = open_store();
    hctx h;
    if (!x) {
        if (is_agy)
            fputs("{}\n", stdout);
        goto done;
    }
    if (!hctx_init(&h, x, harness ? harness : DEFAULT_HARNESS) || paused(&h)) {
        if (is_agy) {
            const char *ev0 = hi.event.n ? bs(&hi.event) : bs(&hi.ev_camel);
            fputs(!strcmp(ev0, "Stop") ? "{\"decision\":\"allow\"}\n" : "{}\n", stdout);
        }
        xksm_close(x);
        goto done;
    }
    prof("open", &pt);
    const char *ev = hi.event.n ? bs(&hi.event) : bs(&hi.ev_camel);
    const char *sid = hi.session.n ? bs(&hi.session) : bs(&hi.conv_id);
    const char *tr = hi.transcript.n ? bs(&hi.transcript) : bs(&hi.tr_camel);
    const char *cwd = bs(&hi.cwd);

    if (is_agy)
        hook_agy(&h, &hi, ev, sid, tr, cwd, &pt);
    else
        hook_claude_or_cursor(&h, &hi, ev, sid, tr, cwd, is_cursor, &pt);

    xksm_close(x);
    prof("close", &pt);
done:
    free(in.p);
    free(hi.event.p);
    free(hi.session.p);
    free(hi.transcript.p);
    free(hi.prompt.p);
    free(hi.last.p);
    free(hi.cwd.p);
    free(hi.cursor_ver.p);
    free(hi.ev_camel.p);
    free(hi.conv_id.p);
    free(hi.tr_camel.p);
    free(hi.last_user.p);
    free(hi.tool_name.p);
    free(hi.tool_ctx.p);
    return 0;
}

/* ---- generic harness commands ----------------------------------------------------------- */
static const char *opt(int argc, char **argv, const char *name)
{
    for (int i = 0; i + 1 < argc; ++i)
        if (!strcmp(argv[i], name))
            return argv[i + 1];
    return NULL;
}

static int has_flag(int argc, char **argv, const char *name)
{
    for (int i = 0; i < argc; ++i)
        if (!strcmp(argv[i], name))
            return 1;
    return 0;
}

static int trace_role(const char *role)
{
    return !strcmp(role, "tool_use") || !strcmp(role, "tool_result") || !strcmp(role, "thinking");
}

int xksm_cli_turn(int argc, char **argv)
{
    const char *har = opt(argc, argv, "--harness"), *sid = opt(argc, argv, "--session"),
               *role = opt(argc, argv, "--role"), *cwd = opt(argc, argv, "--cwd"),
               *tus = opt(argc, argv, "--time-us");
    static const char *const roles[] = {"user", "assistant", "note", "tool_use", "tool_result",
                                        "thinking"};
    int role_ok = 0;
    for (size_t i = 0; role && i < sizeof roles / sizeof *roles; ++i)
        role_ok |= !strcmp(role, roles[i]);
    if (!har || !sid || !*sid || !role_ok) {
        fprintf(stderr, "usage: xksm turn --harness H --session S --role "
                        "user|assistant|note|tool_use|tool_result|thinking [--cwd D] "
                        "[--time-us T] < text\n");
        return 2;
    }
    buf in = {0};
    if (!read_all(stdin, &in))
        return 1;
    xksm *x = open_store();
    hctx h;
    int rc = 1;
    if (x && hctx_init(&h, x, har)) {
        rc = 0;
        if (!paused(&h) && in.n) {
            int64_t t = tus ? (int64_t)strtoll(tus, NULL, 10) : now_us();
            rc = store_turn(&h, trace_role(role), role, sid, cwd, in.p, in.n, t) != XKSM_OK;
            maintain(x, !strcmp(role, "assistant"));
        }
    }
    xksm_close(x);
    free(in.p);
    return rc;
}

int xksm_cli_context(int argc, char **argv)
{
    const char *har = opt(argc, argv, "--harness"), *sid = opt(argc, argv, "--session"),
               *kopt = opt(argc, argv, "--k"), *copt = opt(argc, argv, "--chars");
    int mid = has_flag(argc, argv, "--turn");
    if (!har) {
        fprintf(stderr, "usage: xksm context --harness H [--session S] [--turn] [--k N] [--chars N] < prompt\n");
        return 2;
    }
    size_t ko = kopt ? (size_t)strtoull(kopt, NULL, 10) : 0;
    size_t co = copt ? (size_t)strtoull(copt, NULL, 10) : 0;
    buf in = {0};
    if (!read_all(stdin, &in))
        return 1;
    xksm *x = open_store();
    hctx h;
    int rc = 1;
    if (x && hctx_init(&h, x, har)) {
        buf out = {0};
        size_t shown = 0;
        if (mid) {
            uint64_t turn = next_turn_seq(&h, sid);
            shown = turn_context_block(&h, bs(&in), sid, NULL, turn, 1, ko, co, 1, &out);
        } else if (ko || co) {
            shown = turn_context_block(&h, bs(&in), sid, NULL, 1, 0, ko, co, 0, &out);
        } else {
            shown = context_block(&h, bs(&in), sid, &out);
        }
        if (shown)
            fwrite(out.p, 1, out.n, stdout);
        free(out.p);
        rc = 0;
    }
    xksm_close(x);
    free(in.p);
    return rc;
}

static int ends(const char *s, const char *suf)
{
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && !strcmp(s + a - b, suf);
}

/* Extract AGY conversation ID from explicit path like .../<conv_id>/.system_generated/logs/transcript.jsonl
 * or fall back to filename stem / parent directory name. */
static void agy_fallback_sid(const char *path, char *out, size_t cap)
{
    out[0] = 0;
    const char *sg = strstr(path, "/.system_generated/");
    if (sg && sg > path) {
        const char *p = sg;
        while (p > path && p[-1] != '/')
            --p;
        if (p < sg) {
            snprintf(out, cap, "%.*s", (int)(sg - p), p);
            return;
        }
    }
    const char *slash = strrchr(path, '/');
    const char *base = slash ? slash + 1 : path;
    const char *dot = strrchr(base, '.');
    size_t len = dot && dot > base ? (size_t)(dot - base) : strlen(base);
    if (len > 0 && strcmp(base, "transcript.jsonl") != 0) {
        snprintf(out, cap, "%.*s", (int)(len < cap - 1 ? len : cap - 1), base);
        return;
    }
    if (slash && slash > path) {
        const char *p = slash;
        while (p > path && p[-1] != '/')
            --p;
        if (p < slash)
            snprintf(out, cap, "%.*s", (int)(slash - p), p);
    }
}

int xksm_cli_transcripts(int argc, char **argv)
{
    const char *har = DEFAULT_HARNESS;
    int first = 0;
    if (argc >= 2 && !strcmp(argv[0], "--harness")) {
        har = argv[1];
        first = 2;
    }
    xksm *x = open_store();
    hctx h;
    if (!x || !hctx_init(&h, x, har)) {
        xksm_close(x);
        return 1;
    }
    ingest_stats st = {0};
    size_t nf = 0;
    if (argc > first) {
        for (int i = first; i < argc; ++i, ++nf) {
            char fsid[128] = {0};
            if (!strcmp(h.harness, "agy"))
                agy_fallback_sid(argv[i], fsid, sizeof fsid);
            ingest_transcript(&h, argv[i], fsid, NULL, 0, &st);
        }
    } else if (!strcmp(h.harness, "agy")) {
        const char *home = getenv("HOME"), *ov = getenv("XKSM_AGY_BRAIN");
        char root[4096];
        if (ov && *ov)
            snprintf(root, sizeof root, "%s", ov);
        else
            snprintf(root, sizeof root, "%s/.gemini/antigravity-cli/brain", home ? home : "");
        DIR *d = opendir(root);
        struct dirent *e;
        while (d && (e = readdir(d))) {
            if (e->d_name[0] == '.')
                continue;
            char p[4700];
            int pn = snprintf(p, sizeof p, "%s/%s/.system_generated/logs/transcript.jsonl", root,
                              e->d_name);
            struct stat sb;
            if (pn > 0 && (size_t)pn < sizeof p && stat(p, &sb) == 0 && S_ISREG(sb.st_mode)) {
                ingest_transcript(&h, p, e->d_name, NULL, 0, &st);
                ++nf;
            }
        }
        if (d)
            closedir(d);
    } else {
        const char *home = getenv("HOME");
        char root[4096];
        snprintf(root, sizeof root, "%s/.claude/projects", home ? home : "");
        DIR *d = opendir(root);
        struct dirent *e;
        while (d && (e = readdir(d))) {
            if (e->d_name[0] == '.')
                continue;
            char sub[4400];
            int sn = snprintf(sub, sizeof sub, "%s/%s", root, e->d_name);
            if (sn < 0 || (size_t)sn >= sizeof sub)
                continue;
            DIR *d2 = opendir(sub);
            struct dirent *f;
            while (d2 && (f = readdir(d2))) {
                if (!ends(f->d_name, ".jsonl"))
                    continue;
                char p[4700];
                int pn = snprintf(p, sizeof p, "%s/%s", sub, f->d_name);
                if (pn > 0 && (size_t)pn < sizeof p) {
                    ingest_transcript(&h, p, "", NULL, 0, &st);
                    ++nf;
                }
            }
            if (d2)
                closedir(d2);
        }
        if (d)
            closedir(d);
    }
    maintain(x, 1);
    xksm_cache_info ci;
    xksm_cache_stats(x, &ci);
    printf("harness %s: %zu transcripts, %zu lines (%zu unparseable): %zu dialogue and %zu trace "
           "turns stored, %zu already stored live; store holds %lld memories, word-vector table "
           "built from %zu\n",
           h.harness, nf, st.lines, st.bad_lines, st.dialogue, st.trace, st.skipped_live,
           (long long)ci.records, xksm_semantic_built_memories(x));
    xksm_close(x);
    return 0;
}

int xksm_cli_sessions(const char *harness)
{
    xksm *x = open_store();
    if (!x)
        return 1;
    xksm_session_info *l = NULL;
    size_t n = 0;
    int rc = xksm_session_list(x, harness, 0, &l, &n) != XKSM_OK;
    for (size_t i = 0; !rc && i < n; ++i) {
        char a[40], b[40];
        fmt_time(l[i].first_us, a);
        fmt_time(l[i].last_us, b);
        printf("%-14s %-38s %6lld turns  %s .. %s  %s\n", l[i].harness, l[i].id,
               (long long)l[i].turns, a, b, l[i].cwd ? l[i].cwd : "");
    }
    if (!rc && !n)
        printf("no sessions\n");
    xksm_session_list_free(l, n);
    xksm_close(x);
    return rc;
}

int xksm_cli_forget(const char *harness, const char *session)
{
    xksm *x = open_store();
    if (!x)
        return 1;
    size_t d = 0;
    xksm_status s = xksm_session_forget(x, harness, session, &d);
    if (s == XKSM_OK)
        printf("forgot %s session %s: %zu memories deleted\n", harness, session, d);
    else
        fprintf(stderr, "xksm: %s\n", xksm_errmsg(x));
    xksm_close(x);
    return s != XKSM_OK;
}

int xksm_cli_pause(const char *harness, const char *arg)
{
    int on = !strcmp(arg, "on");
    if ((!on && strcmp(arg, "off")) || !harness_ok(harness)) {
        fprintf(stderr, "usage: xksm pause HARNESS on|off\n");
        return 2;
    }
    xksm *x = open_store();
    if (!x)
        return 1;
    char key[96];
    snprintf(key, sizeof key, "%s:paused", harness);
    xksm_status s = xksm_kv_put(x, key, on ? "1" : "0", 1);
    printf("%s logging %s\n", harness, on ? "paused" : "active");
    xksm_close(x);
    return s != XKSM_OK;
}

/* ---- MCP server (JSON-RPC 2.0 over stdio, one message per line) ------------------------- */
typedef struct rpc {
    buf method, id, name, query, text, scope, proto;
    int id_kind;
    int has_id;
    long limit;
} rpc;

static int rpc_cb(void *ctx, const char *path, size_t pl, int kind, const char *v, size_t vl)
{
    rpc *r = ctx;
    if (pis(path, pl, "id")) {
        r->id_kind = kind;
        r->has_id = 1;
        return bput(&r->id, v, vl);
    }
    if (kind == XKSM_JSON_STRING) {
        if (pis(path, pl, "method"))
            return bput(&r->method, v, vl);
        if (pis(path, pl, "params.name"))
            return bput(&r->name, v, vl);
        if (pis(path, pl, "params.protocolVersion"))
            return bput(&r->proto, v, vl);
        if (pis(path, pl, "params.arguments.query"))
            return bput(&r->query, v, vl);
        if (pis(path, pl, "params.arguments.text"))
            return bput(&r->text, v, vl);
        if (pis(path, pl, "params.arguments.scope"))
            return bput(&r->scope, v, vl);
    }
    if (pis(path, pl, "params.arguments.limit") && kind == XKSM_JSON_NUMBER)
        r->limit = strtol(v, NULL, 10);
    return 1;
}

static void rpc_free(rpc *r)
{
    free(r->method.p);
    free(r->id.p);
    free(r->name.p);
    free(r->query.p);
    free(r->text.p);
    free(r->scope.p);
    free(r->proto.p);
}

static void send_line(const buf *b)
{
    fwrite(bs(b), 1, b->n, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

static void put_id(buf *o, const rpc *r)
{
    if (r->id_kind == XKSM_JSON_STRING) {
        bputs(o, "\"");
        bjson(o, bs(&r->id), r->id.n);
        bputs(o, "\"");
    } else if (r->id.n) {
        bput(o, bs(&r->id), r->id.n);
    } else {
        bputs(o, "null");
    }
}

static void reply(const rpc *r, const char *result_json)
{
    buf o = {0};
    bputs(&o, "{\"jsonrpc\":\"2.0\",\"id\":");
    put_id(&o, r);
    bputs(&o, ",\"result\":");
    bputs(&o, result_json);
    bputs(&o, "}");
    send_line(&o);
    free(o.p);
}

static void reply_error(const rpc *r, int code, const char *msg)
{
    buf o = {0};
    bputs(&o, "{\"jsonrpc\":\"2.0\",\"id\":");
    if (r && r->has_id)
        put_id(&o, r);
    else
        bputs(&o, "null");
    char c[64];
    snprintf(c, sizeof c, ",\"error\":{\"code\":%d,\"message\":\"", code);
    bputs(&o, c);
    bjson(&o, msg, strlen(msg));
    bputs(&o, "\"}}");
    send_line(&o);
    free(o.p);
}

static void reply_text(const rpc *r, const char *text, size_t n, int is_error)
{
    buf o = {0};
    bputs(&o, "{\"content\":[{\"type\":\"text\",\"text\":\"");
    bjson(&o, text, n);
    bputs(&o, is_error ? "\"}],\"isError\":true}" : "\"}],\"isError\":false}");
    reply(r, bs(&o));
    free(o.p);
}

static const char k_tools[] =
    "{\"tools\":["
    "{\"name\":\"recall\",\"description\":\"Recall earlier turns of this agent harness from the "
    "local XKS-Memory store by meaning and words (hybrid BM25 + word-vector search). Each "
    "result shows when it happened (local time with UTC offset), the role, the session and the "
    "text. scope: 'dialogue' (default) = prompts, replies, notes; 'all' = also tool calls, tool "
    "results and thinking; 'all-harnesses' = every harness and imported document.\","
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\","
    "\"description\":\"What to recall\"},\"limit\":{\"type\":\"integer\",\"description\":"
    "\"Results, default 8, at most 50\"},\"scope\":{\"type\":\"string\",\"enum\":[\"dialogue\","
    "\"all\",\"all-harnesses\"]}},\"required\":[\"query\"]}},"
    "{\"name\":\"search\",\"description\":\"Exact word search (BM25) over the local XKS-Memory "
    "store, for names, identifiers, error strings and dates such as 2026-11-05. Same scopes as "
    "recall.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":"
    "\"string\"},\"limit\":{\"type\":\"integer\"},\"scope\":{\"type\":\"string\",\"enum\":"
    "[\"dialogue\",\"all\",\"all-harnesses\"]}},\"required\":[\"query\"]}},"
    "{\"name\":\"remember\",\"description\":\"Store a note in the local XKS-Memory store with "
    "the current time, for later recall.\",\"inputSchema\":{\"type\":\"object\","
    "\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}},"
    "{\"name\":\"sessions\",\"description\":\"List the recorded sessions of this harness, "
    "most recent first, with turn counts and time ranges.\",\"inputSchema\":{\"type\":"
    "\"object\",\"properties\":{\"limit\":{\"type\":\"integer\"}}}},"
    "{\"name\":\"stats\",\"description\":\"Size and state of the local XKS-Memory store.\","
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}"
    "]}";

static void tool_call(const hctx *h, const rpc *r)
{
    const char *name = bs(&r->name), *scope = bs(&r->scope);
    size_t limit = r->limit > 0 ? (size_t)(r->limit > 50 ? 50 : r->limit) : 8;
    int all_h = !strcmp(scope, "all-harnesses"), all = !strcmp(scope, "all");
    buf out = {0};
    if (!strcmp(name, "recall") || !strcmp(name, "search")) {
        if (!r->query.n) {
            reply_text(r, "query is required", 17, 1);
            return;
        }
        const char *nss[2] = {all_h ? NULL : h->ns, all ? h->ns_trace : NULL};
        size_t shown = 0;
        for (int q = 0; q < 2; ++q) {
            if (q == 1 && !nss[1])
                break;
            if (!strcmp(name, "recall")) {
                shown += recall_text(h->x, bs(&r->query), nss[q], NULL, limit, 1500, 60000, &out);
            } else {
                xksm_search_opts so = {0};
                so.ns = nss[q];
                so.limit = limit;
                xksm_search_result sr;
                if (xksm__search_internal(h->x, bs(&r->query), &so, 0, &sr) == XKSM_OK) {
                    xksm_id *ids = malloc(sizeof *ids * (sr.count ? sr.count : 1));
                    if (ids) {
                        for (size_t i = 0; i < sr.count; ++i)
                            ids[i] = sr.hits[i].id;
                        shown += format_hits(h->x, ids, sr.count, NULL, limit, 1500, 60000,
                                             nss[q] == NULL, &out);
                        free(ids);
                    }
                    xksm_search_free(&sr);
                }
            }
        }
        if (!shown)
            bputs(&out, "no matching memories");
        reply_text(r, bs(&out), out.n, 0);
    } else if (!strcmp(name, "remember")) {
        if (!r->text.n) {
            reply_text(r, "text is required", 16, 1);
            return;
        }
        int64_t t = now_us();
        xksm_status s = store_turn(h, 0, "note", "notes", NULL, bs(&r->text), r->text.n, t);
        maintain(h->x, 0);
        char tm[40], msg[256];
        fmt_time(t, tm);
        int mn = snprintf(msg, sizeof msg, s == XKSM_OK ? "stored at %s" : "not stored: %s",
                          s == XKSM_OK ? tm : xksm_errmsg(h->x));
        reply_text(r, msg, clamp_sn(mn, sizeof msg), s != XKSM_OK);
    } else if (!strcmp(name, "sessions")) {
        xksm_session_info *l = NULL;
        size_t n = 0;
        if (xksm_session_list(h->x, h->harness, r->limit > 0 ? (size_t)r->limit : 20, &l, &n) ==
            XKSM_OK)
            for (size_t i = 0; i < n; ++i) {
                char a[40], b[40], ln[512];
                fmt_time(l[i].first_us, a);
                fmt_time(l[i].last_us, b);
                int k = snprintf(ln, sizeof ln, "session %s: %lld turns, %s .. %s%s%s\n", l[i].id,
                                 (long long)l[i].turns, a, b, l[i].cwd ? ", " : "",
                                 l[i].cwd ? l[i].cwd : "");
                if (k > 0)
                    bput(&out, ln, clamp_sn(k, sizeof ln));
            }
        xksm_session_list_free(l, n);
        if (!out.n)
            bputs(&out, "no sessions recorded");
        reply_text(r, bs(&out), out.n, 0);
    } else if (!strcmp(name, "stats")) {
        char path[4096] = {0}, msg[4600];
        if (!store_path(path, sizeof path))
            snprintf(path, sizeof path, "(unknown)");
        int n = snprintf(msg, sizeof msg,
                         "store %s: %lld memories in total; harness %s; word-vector table built "
                         "from %zu memories (dimension %zu); simd %s; logging %s",
                         path, (long long)xksm_memory_count(h->x, NULL), h->harness,
                         xksm_semantic_built_memories(h->x), xksm_semantic_dim(h->x),
                         xksm_simd_name(), paused(h) ? "paused" : "active");
        reply_text(r, msg, clamp_sn(n, sizeof msg), 0);
    } else {
        reply_error(r, -32602, "unknown tool");
    }
    free(out.p);
}

int xksm_cli_mcp(const char *harness)
{
    xksm *x = open_store();
    hctx h;
    if (!x || !hctx_init(&h, x, harness ? harness : DEFAULT_HARNESS)) {
        xksm_close(x);
        return 1;
    }
    char *ln = NULL;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&ln, &cap, stdin)) >= 0) {
        while (len && (ln[len - 1] == '\n' || ln[len - 1] == '\r'))
            ln[--len] = 0;
        if (!len)
            continue;
        rpc r = {0};
        if (xksm__json_walk(ln, (size_t)len, rpc_cb, &r, NULL, NULL) != 1) {
            reply_error(NULL, -32700, "parse error");
            rpc_free(&r);
            continue;
        }
        const char *m = bs(&r.method);
        if (!strcmp(m, "initialize")) {
            buf o = {0};
            bputs(&o, "{\"protocolVersion\":\"");
            if (r.proto.n)
                bjson(&o, bs(&r.proto), r.proto.n);
            else
                bputs(&o, "2025-06-18");
            bputs(&o, "\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"xks-memory\","
                      "\"version\":\"" VERSION_STR "\"},\"instructions\":\"Local long-term memory "
                      "of earlier turns of this agent harness. Use recall to find what was said or "
                      "done before, search for exact names or dates, remember to store a note.\"}");
            reply(&r, bs(&o));
            free(o.p);
        } else if (!strcmp(m, "tools/list")) {
            reply(&r, k_tools);
        } else if (!strcmp(m, "tools/call")) {
            tool_call(&h, &r);
        } else if (!strcmp(m, "ping")) {
            reply(&r, "{}");
        } else if (r.has_id) {
            reply_error(&r, -32601, "method not found");
        }
        rpc_free(&r);
    }
    free(ln);
    xksm_close(x);
    return 0;
}

int xksm_cli_mirror(void)
{
    char root[3072];
    if (!root_path(root, sizeof root)) {
        fprintf(stderr, "xksm: no memory root (set XKSM_HOME or HOME)\n");
        return 1;
    }
    xksm *x = open_store();
    if (!x)
        return 1;
    size_t n = 0;
    xksm_status s = xksm_mirror_rebuild(x, root, &n);
    if (s == XKSM_OK)
        printf("%zu turn files written under %s\n", n, root);
    else
        fprintf(stderr, "xksm: mirror: %s\n", xksm_errmsg(x));
    xksm_close(x);
    return s != XKSM_OK;
}

int xksm_cli_verify(void)
{
    char root[3072];
    if (!root_path(root, sizeof root)) {
        fprintf(stderr, "xksm: no memory root (set XKSM_HOME or HOME)\n");
        return 1;
    }
    xksm *x = open_store();
    if (!x)
        return 1;
    xksm_verify_report r;
    xksm_status s = xksm_verify(x, root, &r);
    if (s != XKSM_OK) {
        fprintf(stderr, "xksm: verify: %s\n", xksm_errmsg(x));
        xksm_close(x);
        return 1;
    }
    printf("memories       %zu, SHA-256 of the text differs: %zu", r.memories, r.memory_bad);
    if (r.memory_bad)
        printf(" (first: memory %lld)", (long long)r.first_bad_memory);
    printf("\nsources        %zu, SHA-256 or size of the body differs: %zu", r.sources,
           r.source_bad);
    if (r.source_bad)
        printf(" (first: source %lld)", (long long)r.first_bad_source);
    if (r.sources_without_body)
        printf(", %zu without a stored body", r.sources_without_body);
    printf("\nsession files  %zu under %s, content or name differs: %zu, unreadable: %zu", r.files,
           root, r.file_bad, r.file_missing);
    if (r.file_bad || r.file_missing)
        printf(" (first: source %lld; xksm mirror rewrites them)",
               (long long)r.first_bad_file_source);
    int ok = !r.memory_bad && !r.source_bad && !r.file_bad && !r.file_missing;
    printf("\n%s in %.3f s (every hash recomputed from the bytes)\n",
           ok ? "all hashes match" : "MISMATCH", r.seconds);
    xksm_close(x);
    return !ok;
}

/* ==== Stage 4A: subprocess, filesystem, backup, restore, export, doctor, setup ========== */

/* Run argv via fork+execvp (never a shell), capturing stdout into out. Returns 1 if spawned. */
static int run_cmd_capture(char *const argv[], const char *cwd, buf *out, int *exit_code)
{
    int pfd[2];
    if (pipe(pfd) != 0)
        return 0;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return 0;
    }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        if (cwd && chdir(cwd) != 0)
            _exit(127);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);
    char tmp[4096];
    ssize_t r;
    while ((r = read(pfd[0], tmp, sizeof tmp)) > 0) {
        if (out)
            bput(out, tmp, (size_t)r);
    }
    close(pfd[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR)
        ;
    if (exit_code)
        *exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : 128;
    return 1;
}

static int run_cmd_status(char *const argv[], const char *cwd, int quiet)
{
    pid_t pid = fork();
    if (pid < 0)
        return -1;
    if (pid == 0) {
        if (quiet) {
            int devnull = open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                dup2(devnull, STDOUT_FILENO);
                dup2(devnull, STDERR_FILENO);
                close(devnull);
            }
        }
        if (cwd && chdir(cwd) != 0)
            _exit(127);
        execvp(argv[0], argv);
        _exit(127);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR)
        ;
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128;
}

static int have_bin(const char *name)
{
    const char *path = getenv("PATH");
    if (!path || !*path)
        return 0;
    size_t nlen = strlen(name);
    const char *p = path;
    while (*p) {
        const char *c = strchr(p, ':');
        size_t dl = c ? (size_t)(c - p) : strlen(p);
        char full[4096];
        if (dl > 0 && dl + 1 + nlen < sizeof full) {
            memcpy(full, p, dl);
            full[dl] = '/';
            memcpy(full + dl + 1, name, nlen + 1);
            if (access(full, X_OK) == 0)
                return 1;
        }
        if (!c)
            break;
        p = c + 1;
    }
    return 0;
}

static int write_exact_file(const char *path, const char *data, size_t n, mode_t mode)
{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0)
        return 0;
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, data + off, n - off);
        if (w < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            return 0;
        }
        off += (size_t)w;
    }
    int ok = close(fd) == 0;
    if (ok)
        (void)chmod(path, mode);
    return ok;
}

static int copy_file_mode(const char *src, const char *dst, mode_t mode)
{
    FILE *in = fopen(src, "rb");
    if (!in)
        return 0;
    int fd = open(dst, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0) {
        fclose(in);
        return 0;
    }
    uint8_t tmp[65536];
    size_t got;
    int ok = 1;
    while ((got = fread(tmp, 1, sizeof tmp, in)) > 0) {
        size_t off = 0;
        while (off < got) {
            ssize_t w = write(fd, tmp + off, got - off);
            if (w < 0) {
                if (errno == EINTR)
                    continue;
                ok = 0;
                break;
            }
            off += (size_t)w;
        }
        if (!ok)
            break;
    }
    ok = ok && !ferror(in);
    fclose(in);
    ok = (close(fd) == 0) && ok;
    if (ok)
        (void)chmod(dst, mode);
    return ok;
}

static void rm_tree_rf(const char *path)
{
    struct stat sb;
    if (lstat(path, &sb) != 0)
        return;
    if (S_ISDIR(sb.st_mode)) {
        DIR *d = opendir(path);
        struct dirent *e;
        while (d && (e = readdir(d))) {
            if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
                continue;
            char sub[4096];
            int n = snprintf(sub, sizeof sub, "%s/%s", path, e->d_name);
            if (n > 0 && (size_t)n < sizeof sub)
                rm_tree_rf(sub);
        }
        if (d)
            closedir(d);
        rmdir(path);
    } else {
        unlink(path);
    }
}

static int copy_dir_recursive(const char *src, const char *dst, int skip_dotfiles)
{
    if (!xksm__mkdir_p(dst))
        return 0;
    DIR *d = opendir(src);
    if (!d)
        return 0;
    struct dirent *e;
    int ok = 1;
    while (ok && (e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
            continue;
        if (skip_dotfiles && e->d_name[0] == '.')
            continue;
        char sp[4096], dp[4096];
        int sn = snprintf(sp, sizeof sp, "%s/%s", src, e->d_name);
        int dn = snprintf(dp, sizeof dp, "%s/%s", dst, e->d_name);
        if (sn < 0 || (size_t)sn >= sizeof sp || dn < 0 || (size_t)dn >= sizeof dp)
            continue;
        struct stat sb;
        if (lstat(sp, &sb) != 0)
            continue;
        if (S_ISDIR(sb.st_mode))
            ok = copy_dir_recursive(sp, dp, 0);
        else if (S_ISREG(sb.st_mode))
            ok = copy_file_mode(sp, dp, (sb.st_mode & 0100) ? 0700 : 0600);
    }
    closedir(d);
    return ok;
}

static int hash_file_sha256(const char *path, uint8_t out[32])
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    uint8_t tmp[65536];
    xksm_sha256 c;
    xksm__sha256_init(&c);
    size_t n;
    while ((n = fread(tmp, 1, sizeof tmp, f)) > 0)
        xksm__sha256_update(&c, tmp, n);
    int ok = !ferror(f);
    fclose(f);
    xksm__sha256_final(&c, out);
    return ok;
}

typedef struct strlist {
    char **v;
    size_t n, cap;
} strlist;

static int strlist_push(strlist *sl, const char *s)
{
    if (sl->n == sl->cap) {
        size_t nc = sl->cap ? 2 * sl->cap : 64;
        char **nv = realloc(sl->v, nc * sizeof *nv);
        if (!nv)
            return 0;
        sl->v = nv;
        sl->cap = nc;
    }
    size_t l = strlen(s);
    char *cp = malloc(l + 1);
    if (!cp)
        return 0;
    memcpy(cp, s, l + 1);
    sl->v[sl->n++] = cp;
    return 1;
}

static void strlist_free(strlist *sl)
{
    for (size_t i = 0; i < sl->n; ++i)
        free(sl->v[i]);
    free(sl->v);
    memset(sl, 0, sizeof *sl);
}

static int cmp_strptr(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int collect_rel_files(const char *base, const char *rel, strlist *out)
{
    char dir[4096];
    int dn = rel[0] ? snprintf(dir, sizeof dir, "%s/%s", base, rel)
                    : snprintf(dir, sizeof dir, "%s", base);
    if (dn < 0 || (size_t)dn >= sizeof dir)
        return 0;
    DIR *d = opendir(dir);
    if (!d)
        return 0;
    struct dirent *e;
    int ok = 1;
    while (ok && (e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..") || !strcmp(e->d_name, ".git"))
            continue;
        if (!rel[0] && !strcmp(e->d_name, "SHA256SUMS"))
            continue;
        char full[4096], subrel[4096];
        int fn = snprintf(full, sizeof full, "%s/%s", dir, e->d_name);
        int rn = rel[0] ? snprintf(subrel, sizeof subrel, "%s/%s", rel, e->d_name)
                        : snprintf(subrel, sizeof subrel, "%s", e->d_name);
        if (fn < 0 || (size_t)fn >= sizeof full || rn < 0 || (size_t)rn >= sizeof subrel)
            continue;
        struct stat sb;
        if (lstat(full, &sb) != 0)
            continue;
        if (S_ISDIR(sb.st_mode))
            ok = collect_rel_files(base, subrel, out);
        else if (S_ISREG(sb.st_mode))
            ok = strlist_push(out, subrel);
    }
    closedir(d);
    return ok;
}

static int write_sha256sums(const char *dir, size_t *count_out)
{
    strlist files = {0};
    if (!collect_rel_files(dir, "", &files)) {
        strlist_free(&files);
        return 0;
    }
    if (files.n > 1)
        qsort(files.v, files.n, sizeof *files.v, cmp_strptr);
    buf b = {0};
    int ok = 1;
    for (size_t i = 0; ok && i < files.n; ++i) {
        char full[4096], hex[65];
        uint8_t sha[32];
        int fn = snprintf(full, sizeof full, "%s/%s", dir, files.v[i]);
        if (fn < 0 || (size_t)fn >= sizeof full || !hash_file_sha256(full, sha)) {
            ok = 0;
            break;
        }
        hex_bytes(sha, 32, hex);
        ok = bputs(&b, hex) && bputs(&b, "  ") && bputs(&b, files.v[i]) && bputs(&b, "\n");
    }
    char sumpath[4096];
    int sn = snprintf(sumpath, sizeof sumpath, "%s/SHA256SUMS", dir);
    ok = ok && sn > 0 && (size_t)sn < sizeof sumpath &&
         write_exact_file(sumpath, bs(&b), b.n, 0600);
    if (count_out)
        *count_out = files.n;
    free(b.p);
    strlist_free(&files);
    return ok;
}

static int split_zstd_db(const char *db_path, const char *index_dir, size_t split_mb,
                         size_t *parts_out)
{
    if (!xksm__mkdir_p(index_dir))
        return 0;
    char zst_path[4200];
    int zn = snprintf(zst_path, sizeof zst_path, "%s/agents.xksm.zst", index_dir);
    if (zn < 0 || (size_t)zn >= sizeof zst_path)
        return 0;
    char *const zargv[] = {"zstd", "-19", "-q", "-f", "-o", zst_path, (char *)db_path, NULL};
    if (run_cmd_status(zargv, NULL, 1) != 0)
        return 0;
    FILE *in = fopen(zst_path, "rb");
    if (!in) {
        unlink(zst_path);
        return 0;
    }
    size_t chunk_max = split_mb * 1024u * 1024u;
    uint8_t tmp[65536];
    size_t part = 0;
    int ok = 1;
    for (;;) {
        char ppath[4300];
        int pn = snprintf(ppath, sizeof ppath, "%s/agents.xksm.zst.part-%02zu", index_dir, part);
        if (pn < 0 || (size_t)pn >= sizeof ppath) {
            ok = 0;
            break;
        }
        size_t got = fread(tmp, 1, sizeof tmp, in);
        if (got == 0) {
            if (part == 0)
                ok = 0;
            break;
        }
        int fd = open(ppath, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) {
            ok = 0;
            break;
        }
        size_t written = 0;
        while (got > 0) {
            size_t off = 0;
            while (off < got) {
                ssize_t w = write(fd, tmp + off, got - off);
                if (w < 0) {
                    if (errno == EINTR)
                        continue;
                    ok = 0;
                    break;
                }
                off += (size_t)w;
            }
            written += got;
            if (!ok || written >= chunk_max)
                break;
            size_t want = chunk_max - written;
            if (want > sizeof tmp)
                want = sizeof tmp;
            got = fread(tmp, 1, want, in);
        }
        if (close(fd) != 0)
            ok = 0;
        if (!ok)
            break;
        ++part;
        if (feof(in))
            break;
    }
    ok = ok && !ferror(in);
    fclose(in);
    unlink(zst_path);
    if (parts_out)
        *parts_out = part;
    return ok;
}

static int reconstruct_zstd_db(const char *index_dir, const char *dst_db)
{
    DIR *d = opendir(index_dir);
    if (!d)
        return 0;
    strlist parts = {0};
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strncmp(e->d_name, "agents.xksm.zst.part-", 21)) {
            char p[4096];
            int n = snprintf(p, sizeof p, "%s/%s", index_dir, e->d_name);
            if (n > 0 && (size_t)n < sizeof p)
                strlist_push(&parts, p);
        }
    }
    closedir(d);
    if (parts.n == 0) {
        strlist_free(&parts);
        return 0;
    }
    if (parts.n > 1)
        qsort(parts.v, parts.n, sizeof *parts.v, cmp_strptr);
    char zst_tmp[4200];
    int zfd = xksm__open_temp(dst_db, zst_tmp, sizeof zst_tmp);
    if (zfd < 0) {
        strlist_free(&parts);
        return 0;
    }
    int ok = 1;
    uint8_t tmp[65536];
    for (size_t i = 0; ok && i < parts.n; ++i) {
        FILE *f = fopen(parts.v[i], "rb");
        if (!f) {
            ok = 0;
            break;
        }
        size_t got;
        while ((got = fread(tmp, 1, sizeof tmp, f)) > 0) {
            size_t off = 0;
            while (off < got) {
                ssize_t w = write(zfd, tmp + off, got - off);
                if (w < 0) {
                    if (errno == EINTR)
                        continue;
                    ok = 0;
                    break;
                }
                off += (size_t)w;
            }
            if (!ok)
                break;
        }
        ok = ok && !ferror(f);
        fclose(f);
    }
    ok = (close(zfd) == 0) && ok;
    strlist_free(&parts);
    if (ok) {
        char *const zargv[] = {"zstd", "-dc", "-q", "-f", "-o", (char *)dst_db, zst_tmp, NULL};
        ok = run_cmd_status(zargv, NULL, 1) == 0;
    }
    unlink(zst_tmp);
    if (ok)
        (void)chmod(dst_db, 0600);
    return ok;
}

static int sqlite_integrity_ok(const char *db_path)
{
    sqlite3 *db = NULL;
    if (sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK) {
        sqlite3_close(db);
        return 0;
    }
    sqlite3_stmt *st = NULL;
    int ok = 0;
    if (sqlite3_prepare_v2(db, "PRAGMA integrity_check", -1, &st, NULL) == SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW) {
        const char *res = (const char *)sqlite3_column_text(st, 0);
        ok = res && !strcmp(res, "ok") && sqlite3_step(st) == SQLITE_DONE;
    }
    sqlite3_finalize(st);
    sqlite3_close(db);
    return ok;
}

static int hex_to_bytes32(const char *hex, uint8_t out[32])
{
    for (int i = 0; i < 32; ++i) {
        int hi = hex[2 * i], lo = hex[2 * i + 1];
        int a = hi >= '0' && hi <= '9'   ? hi - '0'
                : hi >= 'a' && hi <= 'f' ? hi - 'a' + 10
                : hi >= 'A' && hi <= 'F' ? hi - 'A' + 10
                                         : -1;
        int b = lo >= '0' && lo <= '9'   ? lo - '0'
                : lo >= 'a' && lo <= 'f' ? lo - 'a' + 10
                : lo >= 'A' && lo <= 'F' ? lo - 'A' + 10
                                         : -1;
        if (a < 0 || b < 0)
            return 0;
        out[i] = (uint8_t)((a << 4) | b);
    }
    return 1;
}

static int verify_backup_dir(const char *dir, int verbose)
{
    char sumpath[4096];
    int sn = snprintf(sumpath, sizeof sumpath, "%s/SHA256SUMS", dir);
    if (sn < 0 || (size_t)sn >= sizeof sumpath)
        return 0;
    FILE *f = fopen(sumpath, "rb");
    if (!f) {
        fprintf(stderr, "xksm backup --verify: missing %s\n", sumpath);
        return 0;
    }
    char *ln = NULL;
    size_t cap = 0;
    ssize_t len;
    size_t checked = 0, bad = 0;
    while ((len = getline(&ln, &cap, f)) >= 0) {
        while (len && (ln[len - 1] == '\n' || ln[len - 1] == '\r'))
            ln[--len] = 0;
        if (!len)
            continue;
        uint8_t want[32];
        if (len < 67 || ln[64] != ' ' || ln[65] != ' ' || !hex_to_bytes32(ln, want)) {
            fprintf(stderr, "xksm backup --verify: malformed line in SHA256SUMS\n");
            ++bad;
            continue;
        }
        const char *rel = ln + 66;
        if (rel[0] == '/' || strstr(rel, "..")) {
            fprintf(stderr, "xksm backup --verify: unsafe path %s\n", rel);
            ++bad;
            continue;
        }
        char full[4096];
        int fn = snprintf(full, sizeof full, "%s/%s", dir, rel);
        if (fn < 0 || (size_t)fn >= sizeof full || xksm_file_matches(full, want) != XKSM_OK) {
            fprintf(stderr, "xksm backup --verify: MISMATCH %s\n", rel);
            ++bad;
        }
        ++checked;
    }
    free(ln);
    fclose(f);
    if (bad || checked == 0) {
        fprintf(stderr, "xksm backup --verify: %zu/%zu files failed SHA-256\n", bad, checked);
        return 0;
    }

    /* Check SQLite integrity on agents.xksm or reconstructed zstd split chunks */
    char raw_db[4096], idx_dir[4096];
    snprintf(raw_db, sizeof raw_db, "%s/agents.xksm", dir);
    snprintf(idx_dir, sizeof idx_dir, "%s/index", dir);
    struct stat sb;
    int db_ok = 0;
    if (stat(raw_db, &sb) == 0 && S_ISREG(sb.st_mode)) {
        db_ok = sqlite_integrity_ok(raw_db);
    } else if (stat(idx_dir, &sb) == 0 && S_ISDIR(sb.st_mode)) {
        char tdir[] = "/tmp/xksm-verify-XXXXXX";
        if (mkdtemp(tdir)) {
            (void)chmod(tdir, 0700);
            char rec[4200];
            snprintf(rec, sizeof rec, "%s/agents.xksm", tdir);
            if (reconstruct_zstd_db(idx_dir, rec))
                db_ok = sqlite_integrity_ok(rec);
            rm_tree_rf(tdir);
        }
    }
    if (!db_ok) {
        fprintf(stderr, "xksm backup --verify: SQLite PRAGMA integrity_check failed\n");
        return 0;
    }
    if (verbose)
        printf("verified %s: %zu files SHA-256 OK, SQLite integrity_check OK\n", dir, checked);
    return 1;
}

static int stage_backup_into(xksm *x, const char *dir, size_t split_mb, int with_gitignore,
                             xksm_backup_report *rep_out, size_t *files_out)
{
    if (!xksm__mkdir_p(dir))
        return 0;
    (void)chmod(dir, 0700);
    char snap[4200];
    int sn = snprintf(snap, sizeof snap, "%s/agents.xksm", dir);
    if (sn < 0 || (size_t)sn >= sizeof snap)
        return 0;
    unlink(snap);
    xksm_backup_report rep;
    if (xksm_backup(x, snap, &rep) != XKSM_OK) {
        fprintf(stderr, "xksm backup: %s\n", xksm_errmsg(x));
        return 0;
    }
    size_t parts = 0;
    if (split_mb > 0) {
        char idir[4200];
        snprintf(idir, sizeof idir, "%s/index", dir);
        if (!split_zstd_db(snap, idir, split_mb, &parts)) {
            fprintf(stderr, "xksm backup: zstd split failed (is zstd installed?)\n");
            unlink(snap);
            return 0;
        }
        unlink(snap);
    }

    /* Copy readable mirrors if present */
    char root[3072];
    if (root_path_ex(root, sizeof root, 0)) {
        struct stat sb;
        if (stat(root, &sb) == 0 && S_ISDIR(sb.st_mode)) {
            char mdir[4200];
            snprintf(mdir, sizeof mdir, "%s/mirrors", dir);
            (void)copy_dir_recursive(root, mdir, 1);
        }
    }

    /* manifest.txt */
    char utc[32], hex[65];
    fmt_utc_compact(utc);
    hex_bytes(rep.sha256, 32, hex);
    int64_t nm = xksm_memory_count(x, NULL);
    xksm_session_info *sl = NULL;
    size_t nsess = 0;
    (void)xksm_session_list(x, NULL, 0, &sl, &nsess);
    xksm_session_list_free(sl, nsess);
    char man[1024], mpath[4200];
    int mn = snprintf(man, sizeof man,
                      "xks-memory-backup: 1\n"
                      "created_utc: %s\n"
                      "xksm_version: %s\n"
                      "schema_version: %d\n"
                      "memories: %lld\n"
                      "sessions: %zu\n"
                      "db_bytes: %llu\n"
                      "db_sha256: %s\n"
                      "split_mb: %zu\n"
                      "split_parts: %zu\n",
                      utc, xksm_version(), XKSM_SCHEMA_VERSION, (long long)(nm >= 0 ? nm : 0),
                      nsess, (unsigned long long)rep.bytes, hex, split_mb, parts);
    snprintf(mpath, sizeof mpath, "%s/manifest.txt", dir);
    if (mn <= 0 || !write_exact_file(mpath, man, clamp_sn(mn, sizeof man), 0600))
        return 0;

    /* restore.sh (mode 0700) */
    static const char k_restore_sh[] =
        "#!/bin/sh\n"
        "set -eu\n"
        "DIR=$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\n"
        "exec xksm restore \"$DIR\" \"$@\"\n";
    char rpath[4200];
    snprintf(rpath, sizeof rpath, "%s/restore.sh", dir);
    if (!write_exact_file(rpath, k_restore_sh, sizeof k_restore_sh - 1, 0700))
        return 0;

    if (with_gitignore) {
        static const char k_gi[] = "*.vidx-*\n*.ptgt\n*-wal\n*-shm\n*.build.lock\n";
        char gpath[4200];
        snprintf(gpath, sizeof gpath, "%s/.gitignore", dir);
        if (!write_exact_file(gpath, k_gi, sizeof k_gi - 1, 0600))
            return 0;
    }

    size_t nfiles = 0;
    if (!write_sha256sums(dir, &nfiles))
        return 0;
    if (rep_out)
        *rep_out = rep;
    if (files_out)
        *files_out = nfiles;
    return 1;
}

static int valid_gh_repo(const char *repo)
{
    if (!repo || !*repo || strlen(repo) > 200)
        return 0;
    int slashes = 0;
    const char *p = repo;
    for (; *p; ++p) {
        char c = *p;
        if (c == '/') {
            if (p == repo || p[1] == '\0')
                return 0;
            ++slashes;
        } else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                     c == '-' || c == '_' || c == '.')) {
            return 0;
        }
    }
    return slashes == 1 && !strstr(repo, "..");
}

typedef struct gh_view {
    int has_private;
    int is_private;
    buf url;
} gh_view;

static int gh_view_cb(void *ctx, const char *path, size_t pl, int kind, const char *v, size_t vl)
{
    gh_view *g = ctx;
    if (pis(path, pl, "isPrivate") && kind == XKSM_JSON_BOOL) {
        g->has_private = 1;
        g->is_private = (vl == 4 && !memcmp(v, "true", 4));
    } else if (pis(path, pl, "url") && kind == XKSM_JSON_STRING) {
        g->url.n = 0;
        return bput(&g->url, v, vl);
    }
    return 1;
}

static int gh_check_private(const char *repo, int *exists_out, int *is_priv_out, buf *url_out)
{
    *exists_out = 0;
    *is_priv_out = 0;
    buf out = {0};
    int code = 1;
    char *const argv[] = {"gh", "repo", "view", (char *)repo, "--json", "isPrivate,url", NULL};
    if (!run_cmd_capture(argv, NULL, &out, &code)) {
        free(out.p);
        return 0;
    }
    if (code != 0) {
        free(out.p);
        return 1; /* repo does not exist (or inaccessible) */
    }
    *exists_out = 1;
    gh_view gv = {0};
    if (out.n && xksm__json_walk(out.p, out.n, gh_view_cb, &gv, NULL, NULL) == 1 &&
        gv.has_private) {
        *is_priv_out = gv.is_private;
        if (url_out && gv.url.n) {
            url_out->n = 0;
            bput(url_out, gv.url.p, gv.url.n);
        }
    }
    free(gv.url.p);
    free(out.p);
    return 1;
}

static int backup_to_github(xksm *x, const char *repo_arg, size_t split_mb)
{
    if (!have_bin("gh")) {
        fprintf(stderr, "xksm backup --github: gh CLI not found on PATH\n");
        return 1;
    }
    if (!have_bin("git")) {
        fprintf(stderr, "xksm backup --github: git not found on PATH\n");
        return 1;
    }
    char repo[256] = {0};
    if (repo_arg && *repo_arg) {
        snprintf(repo, sizeof repo, "%s", repo_arg);
    } else {
        buf login = {0};
        int code = 1;
        char *const uargv[] = {"gh", "api", "user", "--jq", ".login", NULL};
        if (!run_cmd_capture(uargv, NULL, &login, &code) || code != 0 || !login.n) {
            fprintf(stderr, "xksm backup --github: cannot resolve GitHub login (run `gh auth login`)\n");
            free(login.p);
            return 1;
        }
        while (login.n && (login.p[login.n - 1] == '\n' || login.p[login.n - 1] == '\r' ||
                           login.p[login.n - 1] == ' '))
            login.p[--login.n] = 0;
        snprintf(repo, sizeof repo, "%s/XKS-memories-backup", bs(&login));
        free(login.p);
    }
    if (!valid_gh_repo(repo)) {
        fprintf(stderr, "xksm backup --github: invalid repository name '%s' (expected OWNER/REPO)\n",
                repo);
        return 1;
    }

    /* FAIL-CLOSED PRIVATE REPO ENFORCEMENT BEFORE STAGING A SINGLE BYTE */
    int exists = 0, is_priv = 0;
    buf url = {0};
    if (!gh_check_private(repo, &exists, &is_priv, &url)) {
        fprintf(stderr, "xksm backup --github: failed to query gh repo view %s\n", repo);
        free(url.p);
        return 1;
    }
    if (exists && !is_priv) {
        fprintf(stderr,
                "xksm backup: refusing to push memories to non-private GitHub repo %s "
                "(isPrivate must be true)\n",
                repo);
        free(url.p);
        return 1;
    }
    if (!exists) {
        char *const cargv[] = {"gh",
                               "repo",
                               "create",
                               repo,
                               "--private",
                               "--description",
                               "Private backup of local XKS-Memory store",
                               NULL};
        if (run_cmd_status(cargv, NULL, 1) != 0) {
            fprintf(stderr, "xksm backup --github: failed to create private repo %s\n", repo);
            free(url.p);
            return 1;
        }
        /* Re-verify isPrivate == true immediately after creation! */
        exists = 0;
        is_priv = 0;
        if (!gh_check_private(repo, &exists, &is_priv, &url) || !exists || !is_priv) {
            fprintf(stderr,
                    "xksm backup: refusing to push memories to non-private GitHub repo %s "
                    "(isPrivate must be true)\n",
                    repo);
            free(url.p);
            return 1;
        }
    }

    char remote_url[512];
    if (url.n)
        snprintf(remote_url, sizeof remote_url, "%s", bs(&url));
    else
        snprintf(remote_url, sizeof remote_url, "https://github.com/%s.git", repo);
    free(url.p);

    char stage[] = "/tmp/xksm-gh-backup-XXXXXX";
    if (!mkdtemp(stage)) {
        fprintf(stderr, "xksm backup --github: mkdtemp failed\n");
        return 1;
    }
    (void)chmod(stage, 0700);

    if (split_mb == 0 || split_mb > 45)
        split_mb = 45;
    xksm_backup_report rep = {0};
    size_t nfiles = 0;
    int rc = 1;
    if (!stage_backup_into(x, stage, split_mb, 1, &rep, &nfiles))
        goto cleanup;

    /* Initialize git repo, commit with TZ=UTC, push to verified private remote */
    setenv("TZ", "UTC", 1);
    {
        char *const g_init[] = {"git", "init", "-q", "-b", "main", NULL};
        char *const g_rem[] = {"git", "remote", "add", "origin", remote_url, NULL};
        char *const g_fetch[] = {"git", "fetch", "-q", "origin", "main", "--depth=1", NULL};
        char *const g_soft[] = {"git", "reset", "-q", "--soft", "origin/main", NULL};
        char *const g_add[] = {"git", "add", "-A", NULL};
        char msg[256];
        int64_t nm = xksm_memory_count(x, NULL);
        snprintf(msg, sizeof msg, "Backup XKS-Memory store (%lld memories, schema %d)",
                 (long long)(nm >= 0 ? nm : 0), XKSM_SCHEMA_VERSION);
        char *const g_commit[] = {"git",
                                  "-c",
                                  "user.name=xksm",
                                  "-c",
                                  "user.email=xksm@localhost",
                                  "commit",
                                  "-q",
                                  "--allow-empty",
                                  "-m",
                                  msg,
                                  NULL};
        char *const g_push[] = {"git", "push", "-q", "-u", "origin", "main", NULL};

        if (run_cmd_status(g_init, stage, 1) != 0 || run_cmd_status(g_rem, stage, 1) != 0) {
            fprintf(stderr, "xksm backup --github: git init failed\n");
            goto cleanup;
        }
        if (run_cmd_status(g_fetch, stage, 1) == 0)
            (void)run_cmd_status(g_soft, stage, 1);
        if (run_cmd_status(g_add, stage, 1) != 0 || run_cmd_status(g_commit, stage, 1) != 0) {
            fprintf(stderr, "xksm backup --github: git commit failed\n");
            goto cleanup;
        }
        if (run_cmd_status(g_push, stage, 1) != 0) {
            fprintf(stderr, "xksm backup --github: git push to %s failed\n", repo);
            goto cleanup;
        }
    }
    printf("pushed verified private backup to %s (%llu bytes db, %zu files, %.3f s)\n", repo,
           (unsigned long long)rep.bytes, nfiles, rep.seconds);
    rc = 0;

cleanup:
    rm_tree_rf(stage);
    return rc;
}

int xksm_cli_backup(int argc, char **argv)
{
    const char *to_dir = NULL, *verify_dir = NULL, *gh_repo = NULL;
    int do_github = 0;
    size_t split_mb = 0;

    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--to") && i + 1 < argc) {
            to_dir = argv[++i];
        } else if (!strcmp(argv[i], "--split-mb") && i + 1 < argc) {
            split_mb = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--verify") && i + 1 < argc) {
            verify_dir = argv[++i];
        } else if (!strcmp(argv[i], "--github")) {
            do_github = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                gh_repo = argv[++i];
        } else {
            fprintf(stderr,
                    "usage: xksm backup [--to DIR] [--split-mb N] [--verify DIR] "
                    "[--github [OWNER/REPO]]\n");
            return 2;
        }
    }

    if (verify_dir)
        return verify_backup_dir(verify_dir, 1) ? 0 : 1;

    xksm *x = open_store();
    if (!x)
        return 1;

    if (do_github) {
        int rc = backup_to_github(x, gh_repo, split_mb);
        xksm_close(x);
        return rc;
    }

    char dir_buf[4096];
    if (!to_dir) {
        char root[3072], utc[32];
        if (!root_path(root, sizeof root)) {
            fprintf(stderr, "xksm backup: no memory root (set XKSM_HOME or HOME)\n");
            xksm_close(x);
            return 1;
        }
        fmt_utc_compact(utc);
        snprintf(dir_buf, sizeof dir_buf, "%s/.backups/%s", root, utc);
        to_dir = dir_buf;
    }

    xksm_backup_report rep = {0};
    size_t nfiles = 0;
    int ok = stage_backup_into(x, to_dir, split_mb, 0, &rep, &nfiles);
    xksm_close(x);
    if (!ok)
        return 1;
    char hex[65];
    hex_bytes(rep.sha256, 32, hex);
    printf("backup %s: %llu bytes db (sha256 %.16s...), %zu files in %.3f s\n", to_dir,
           (unsigned long long)rep.bytes, hex, nfiles, rep.seconds);
    return 0;
}

/* ---- xksm restore ----------------------------------------------------------------------- */
typedef struct jsonl_rec {
    buf ns, text;
    int category;
    int64_t event_us;
    double importance;
} jsonl_rec;

static int jsonl_cb(void *ctx, const char *path, size_t pl, int kind, const char *v, size_t vl)
{
    jsonl_rec *r = ctx;
    if (pis(path, pl, "namespace") && kind == XKSM_JSON_STRING)
        return bput(&r->ns, v, vl);
    if (pis(path, pl, "text") && kind == XKSM_JSON_STRING)
        return bput(&r->text, v, vl);
    if (pis(path, pl, "category") && kind == XKSM_JSON_NUMBER)
        r->category = (int)strtol(v, NULL, 10);
    if (pis(path, pl, "event_us") && kind == XKSM_JSON_NUMBER)
        r->event_us = (int64_t)strtoll(v, NULL, 10);
    if (pis(path, pl, "importance") && kind == XKSM_JSON_NUMBER)
        r->importance = strtod(v, NULL);
    return 1;
}

static int restore_from_jsonl(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "xksm restore: cannot open %s: %s\n", path, strerror(errno));
        return 1;
    }
    xksm *x = open_store();
    if (!x) {
        fclose(f);
        return 1;
    }
    char *ln = NULL;
    size_t cap = 0;
    ssize_t len;
    size_t added = 0, skipped = 0, bad = 0;
    while ((len = getline(&ln, &cap, f)) >= 0) {
        while (len && (ln[len - 1] == '\n' || ln[len - 1] == '\r'))
            ln[--len] = 0;
        if (!len)
            continue;
        jsonl_rec r = {0};
        r.category = XKSM_CAT_EPISODIC;
        if (xksm__json_walk(ln, (size_t)len, jsonl_cb, &r, NULL, NULL) != 1 || !r.text.n) {
            ++bad;
            free(r.ns.p);
            free(r.text.p);
            continue;
        }
        xksm_memory_in in = {0};
        in.ns = r.ns.n ? bs(&r.ns) : "default";
        in.category = (r.category >= 0 && r.category <= XKSM_CAT_ARCHIVAL)
                          ? (xksm_category)r.category
                          : XKSM_CAT_EPISODIC;
        in.text = r.text.p;
        in.text_len = r.text.n;
        in.event_us = r.event_us;
        in.importance = (r.importance >= 0.0 && r.importance <= 1.0) ? r.importance : 0.5;
        xksm_id id = 0;
        xksm_status s = xksm_memory_add(x, &in, &id);
        if (s == XKSM_OK)
            ++added;
        else if (s == XKSM_EXISTS)
            ++skipped;
        else
            ++bad;
        free(r.ns.p);
        free(r.text.p);
    }
    free(ln);
    fclose(f);
    xksm_close(x);
    printf("restored from %s: %zu added, %zu skipped, %zu invalid\n", path, added, skipped, bad);
    return bad > 0 && added == 0 && skipped == 0 ? 1 : 0;
}

int xksm_cli_restore(int argc, char **argv)
{
    const char *src_dir = NULL, *gh_repo = NULL, *jsonl_file = NULL;
    int do_replace = 0, do_merge = 0;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--replace"))
            do_replace = 1;
        else if (!strcmp(argv[i], "--merge"))
            do_merge = 1;
        else if (!strcmp(argv[i], "--github") && i + 1 < argc)
            gh_repo = argv[++i];
        else if (!strcmp(argv[i], "--from-jsonl") && i + 1 < argc)
            jsonl_file = argv[++i];
        else if (argv[i][0] != '-' && !src_dir)
            src_dir = argv[i];
        else {
            fprintf(stderr,
                    "usage: xksm restore <DIR | --github OWNER/REPO | --from-jsonl FILE> "
                    "[--replace | --merge]\n");
            return 2;
        }
    }
    if (jsonl_file)
        return restore_from_jsonl(jsonl_file);

    if (!src_dir && !gh_repo) {
        fprintf(stderr, "xksm restore: specify a backup directory, --github OWNER/REPO, or --from-jsonl FILE\n");
        return 2;
    }
    if (do_replace && do_merge) {
        fprintf(stderr, "xksm restore: choose either --replace or --merge, not both\n");
        return 2;
    }

    char clone_dir[] = "/tmp/xksm-restore-gh-XXXXXX";
    int cloned = 0;
    if (gh_repo) {
        if (!valid_gh_repo(gh_repo) || !have_bin("gh")) {
            fprintf(stderr, "xksm restore --github: invalid repo or gh CLI missing\n");
            return 1;
        }
        if (!mkdtemp(clone_dir))
            return 1;
        (void)chmod(clone_dir, 0700);
        cloned = 1;
        char *const argv_c[] = {"gh", "repo", "clone", (char *)gh_repo, clone_dir, NULL};
        if (run_cmd_status(argv_c, NULL, 1) != 0) {
            fprintf(stderr, "xksm restore --github: failed to clone %s\n", gh_repo);
            rm_tree_rf(clone_dir);
            return 1;
        }
        src_dir = clone_dir;
    }

    /* Verify SHA256SUMS if present in backup dir */
    char sumpath[4096];
    snprintf(sumpath, sizeof sumpath, "%s/SHA256SUMS", src_dir);
    struct stat sb;
    if (stat(sumpath, &sb) == 0 && !verify_backup_dir(src_dir, 0)) {
        if (cloned)
            rm_tree_rf(clone_dir);
        return 1;
    }

    /* Resolve snapshot DB file (raw agents.xksm or reconstructed zstd split chunks) */
    char rec_dir[] = "/tmp/xksm-restore-db-XXXXXX";
    int have_rec = 0;
    char db_src[4200], idx_dir[4200];
    snprintf(db_src, sizeof db_src, "%s/agents.xksm", src_dir);
    snprintf(idx_dir, sizeof idx_dir, "%s/index", src_dir);
    if (!(stat(db_src, &sb) == 0 && S_ISREG(sb.st_mode))) {
        if (!mkdtemp(rec_dir)) {
            if (cloned)
                rm_tree_rf(clone_dir);
            return 1;
        }
        (void)chmod(rec_dir, 0700);
        have_rec = 1;
        snprintf(db_src, sizeof db_src, "%s/agents.xksm", rec_dir);
        if (!reconstruct_zstd_db(idx_dir, db_src)) {
            fprintf(stderr, "xksm restore: no agents.xksm or zstd split chunks in %s\n", src_dir);
            rm_tree_rf(rec_dir);
            if (cloned)
                rm_tree_rf(clone_dir);
            return 1;
        }
    }

    int rc = 1;
    if (do_merge) {
        xksm *x = open_store();
        if (x) {
            size_t added = 0, skipped = 0;
            xksm_status s = xksm_merge_from(x, db_src, &added, &skipped);
            if (s == XKSM_OK) {
                char root[3072];
                const char *me = getenv("XKSM_MIRROR");
                if (!(me && !strcmp(me, "0")) && root_path(root, sizeof root))
                    (void)xksm_mirror_rebuild(x, root, NULL);
                printf("restored (merge): %zu added, %zu skipped\n", added, skipped);
                rc = 0;
            } else {
                fprintf(stderr, "xksm restore --merge: %s\n", xksm_errmsg(x));
            }
            xksm_close(x);
        }
    } else {
        char target[4096], root[3072];
        if (!xksm_cli_default_store(target, sizeof target, 0)) {
            fprintf(stderr, "xksm restore: cannot resolve store path\n");
            goto out;
        }
        int exists = stat(target, &sb) == 0;
        if (exists && !do_replace) {
            fprintf(stderr,
                    "xksm restore: store %s already exists; pass --replace or --merge\n", target);
            goto out;
        }
        const char *env_store = getenv("XKSM_STORE");
        char utc[32];
        fmt_utc_compact(utc);
        if (exists) {
            if ((!env_store || !*env_store) && root_path_ex(root, sizeof root, 0)) {
                char idx_old[4096], idx_aside[4200];
                snprintf(idx_old, sizeof idx_old, "%s/.index", root);
                snprintf(idx_aside, sizeof idx_aside, "%s/.index.replaced-%s", root, utc);
                if (rename(idx_old, idx_aside) != 0) {
                    fprintf(stderr, "xksm restore: cannot move %s aside: %s\n", idx_old,
                            strerror(errno));
                    goto out;
                }
            } else {
                char aside[4200];
                snprintf(aside, sizeof aside, "%s.replaced-%s", target, utc);
                if (rename(target, aside) != 0) {
                    fprintf(stderr, "xksm restore: cannot move %s aside: %s\n", target,
                            strerror(errno));
                    goto out;
                }
            }
        }
        if (!xksm_cli_default_store(target, sizeof target, 1)) {
            fprintf(stderr, "xksm restore: cannot create target store directory\n");
            goto out;
        }
        if (!copy_file_mode(db_src, target, 0600)) {
            fprintf(stderr, "xksm restore: failed to copy database to %s\n", target);
            goto out;
        }
        xksm *x = NULL;
        if (xksm_open(target, &x) != XKSM_OK) {
            fprintf(stderr, "xksm restore: open restored store: %s\n", xksm_errmsg(x));
            xksm_close(x);
            goto out;
        }
        size_t written = 0;
        int have_r = root_path(root, sizeof root);
        if (have_r) {
            (void)xksm_kv_put(x, "mirror:root", root, strlen(root));
            const char *me = getenv("XKSM_MIRROR");
            if (!(me && !strcmp(me, "0")))
                (void)xksm_mirror_rebuild(x, root, &written);
        }
        xksm_verify_report vr;
        xksm_status vs = xksm_verify(x, have_r ? root : NULL, &vr);
        int ok = vs == XKSM_OK && !vr.memory_bad && !vr.source_bad && !vr.file_bad &&
                 !vr.file_missing;
        printf("restored (replace) %s: %zu memories, %zu turn files written, verify %s\n", target,
               vr.memories, written, ok ? "OK" : "MISMATCH");
        xksm_close(x);
        rc = ok ? 0 : 1;
    }

out:
    if (have_rec)
        rm_tree_rf(rec_dir);
    if (cloned)
        rm_tree_rf(clone_dir);
    return rc;
}

/* ---- xksm export ------------------------------------------------------------------------ */
int xksm_cli_export(int argc, char **argv)
{
    const char *fmt = NULL, *to_path = NULL;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--format") && i + 1 < argc)
            fmt = argv[++i];
        else if (!strcmp(argv[i], "--to") && i + 1 < argc)
            to_path = argv[++i];
        else {
            fprintf(stderr, "usage: xksm export --format jsonl|md|tree [--to PATH]\n");
            return 2;
        }
    }
    if (!fmt || (strcmp(fmt, "jsonl") && strcmp(fmt, "md") && strcmp(fmt, "tree"))) {
        fprintf(stderr, "usage: xksm export --format jsonl|md|tree [--to PATH]\n");
        return 2;
    }
    if (!strcmp(fmt, "tree") && !to_path) {
        fprintf(stderr, "xksm export: --format tree requires --to DIR\n");
        return 2;
    }
    xksm *x = open_store();
    if (!x)
        return 1;

    if (!strcmp(fmt, "tree")) {
        /* Save existing mirror:root so exporting a tree never mutates active mirror root. */
        char old_root[4096] = {0};
        size_t orl = 0;
        int had_root = xksm_kv_get(x, "mirror:root", old_root, sizeof old_root - 1, &orl) == XKSM_OK;
        size_t written = 0;
        xksm_status s = xksm_mirror_rebuild(x, to_path, &written);
        if (had_root)
            (void)xksm_kv_put(x, "mirror:root", old_root, orl);
        xksm_close(x);
        if (s != XKSM_OK) {
            fprintf(stderr, "xksm export tree failed\n");
            return 1;
        }
        printf("exported %zu turn files to %s\n", written, to_path);
        return 0;
    }

    FILE *out = stdout;
    if (to_path) {
        int fd = open(to_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0 || !(out = fdopen(fd, "wb"))) {
            if (fd >= 0)
                close(fd);
            fprintf(stderr, "xksm export: cannot open %s: %s\n", to_path, strerror(errno));
            xksm_close(x);
            return 1;
        }
    }

    xksm_id *ids = NULL;
    size_t n = 0;
    int rc = 0;
    if (xksm_memory_ids(x, NULL, 0, 0, &ids, &n) != XKSM_OK) {
        fprintf(stderr, "xksm export: %s\n", xksm_errmsg(x));
        rc = 1;
    }
    int is_jsonl = !strcmp(fmt, "jsonl");
    for (size_t i = 0; !rc && i < n; ++i) {
        xksm_memory m;
        if (xksm_memory_get(x, ids[i], &m) != XKSM_OK)
            continue;
        if (is_jsonl) {
            buf ln = {0};
            char hex[65], head[256];
            hex_bytes(m.checksum, 32, hex);
            snprintf(head, sizeof head, "{\"id\":%lld,\"namespace\":\"", (long long)m.id);
            bputs(&ln, head);
            bjson(&ln, m.ns ? m.ns : "default", strlen(m.ns ? m.ns : "default"));
            snprintf(head, sizeof head,
                     "\",\"category\":%d,\"created_us\":%lld,\"event_us\":%lld,"
                     "\"importance\":%.6g,\"checksum\":\"%s\",\"text\":\"",
                     (int)m.category, (long long)m.created_us,
                     (long long)(m.event_us == XKSM_TIME_NONE ? 0 : m.event_us), m.importance, hex);
            bputs(&ln, head);
            bjson(&ln, m.text, m.text_len);
            bputs(&ln, "\"}\n");
            fwrite(bs(&ln), 1, ln.n, out);
            free(ln.p);
        } else {
            char tm[40];
            fmt_time(m.event_us != XKSM_TIME_NONE ? m.event_us : m.created_us, tm);
            fprintf(out, "## Memory %lld (%s | %s)\n\n%s\n\n", (long long)m.id,
                    m.ns ? m.ns : "default", tm, m.text);
        }
        xksm_memory_free(&m);
    }
    free(ids);
    if (to_path)
        fclose(out);
    xksm_close(x);
    return rc;
}

/* ---- xksm doctor ------------------------------------------------------------------------ */
int xksm_cli_doctor(void)
{
    int fails = 0, warns = 0;
    printf("XKS-Memory doctor (v%s, schema %d, simd %s)\n", xksm_version(), XKSM_SCHEMA_VERSION,
           xksm_simd_name());
    if (have_bin("xksm"))
        printf("[PASS] binary: xksm on PATH (simd=%s)\n", xksm_simd_name());
    else {
        printf("[WARN] binary: xksm not found on PATH (fix: add ~/.local/bin to PATH)\n");
        ++warns;
    }

    char root[3072], store[4096];
    int have_root = root_path_ex(root, sizeof root, 0);
    int have_store = xksm_cli_default_store(store, sizeof store, 0);
    struct stat sb;
    if (have_root && stat(root, &sb) == 0 && S_ISDIR(sb.st_mode)) {
        unsigned mode = (unsigned)(sb.st_mode & 0777);
        if (mode == 0700)
            printf("[PASS] memory root: %s (mode 0700)\n", root);
        else {
            printf("[WARN] memory root: %s has mode %04o (fix: chmod 700 %s)\n", root, mode, root);
            ++warns;
        }
    } else {
        printf("[WARN] memory root: %s does not exist yet (fix: run `xksm init`)\n",
               have_root ? root : "(unset)");
        ++warns;
    }

    if (have_store && stat(store, &sb) == 0 && S_ISREG(sb.st_mode)) {
        unsigned mode = (unsigned)(sb.st_mode & 0777);
        if (mode == 0600)
            printf("[PASS] store file: %s (mode 0600, %lld bytes)\n", store, (long long)sb.st_size);
        else {
            printf("[WARN] store file: %s has mode %04o (fix: chmod 600 %s)\n", store, mode, store);
            ++warns;
        }
        xksm *x = NULL;
        if (xksm_open(store, &x) != XKSM_OK) {
            printf("[FAIL] store open: %s\n", xksm_errmsg(x));
            ++fails;
            xksm_close(x);
        } else {
            xksm_verify_report vr;
            if (xksm_verify(x, have_root ? root : NULL, &vr) != XKSM_OK) {
                printf("[FAIL] verify: %s\n", xksm_errmsg(x));
                ++fails;
            } else if (vr.memory_bad || vr.source_bad || vr.file_bad || vr.file_missing) {
                printf("[FAIL] verify: bad memories=%zu sources=%zu files=%zu missing=%zu "
                       "(fix: run `xksm mirror` for file mismatches)\n",
                       vr.memory_bad, vr.source_bad, vr.file_bad, vr.file_missing);
                ++fails;
            } else {
                printf("[PASS] verify: %zu memories, %zu sources, %zu files OK (%.3f s)\n",
                       vr.memories, vr.sources, vr.files, vr.seconds);
            }

            int64_t active = xksm_memory_count(x, NULL);
            size_t built = xksm_semantic_built_memories(x);
            size_t dim = xksm_semantic_dim(x);
            xksm_ns_count *nc = NULL;
            size_t nnc = 0;
            int64_t emb = 0;
            if (xksm_ns_counts(x, NULL, &nc, &nnc) == XKSM_OK) {
                for (size_t i = 0; i < nnc; ++i)
                    emb += nc[i].embedded;
                xksm_ns_counts_free(nc, nnc);
            }
            if (dim > 0)
                printf("[PASS] semantic model: dim=%zu, built=%zu, embedded=%lld/%lld\n", dim, built,
                       (long long)emb, (long long)(active >= 0 ? active : 0));
            else if (active >= 200) {
                printf("[WARN] semantic model: not built yet for %lld memories (fix: run `xksm semantic`)\n",
                       (long long)active);
                ++warns;
            } else {
                printf("[PASS] semantic model: awaiting >=200 memories (currently %lld)\n",
                       (long long)(active >= 0 ? active : 0));
            }

            char ppath[4096] = {0};
            if (xksm_semantic_port_path(x, ppath, sizeof ppath) > 0) {
                xksm_port *p = xksm__port_open(ppath);
                if (p) {
                    printf("[PASS] semantic port: %s (%zu keys, dim %zu)\n", ppath,
                           xksm__port_size(p), xksm__port_dim(p));
                    xksm__port_close(p);
                } else {
                    printf("[FAIL] semantic port: recorded path unreadable: %s "
                           "(fix: run `xksm port <file>`)\n",
                           ppath);
                    ++fails;
                }
            } else {
                printf("[PASS] semantic port: none recorded (optional)\n");
            }
            xksm_close(x);
        }
    } else {
        printf("[WARN] store file: %s not found (fix: run `xksm init`)\n",
               have_store ? store : "(unset)");
        ++warns;
    }

    /* Check installed harness integrations */
    const char *home = getenv("HOME");
    if (home && *home) {
        char p[4096];
        snprintf(p, sizeof p, "%s/.gemini/config/plugins/xks-memory/plugin.json", home);
        if (stat(p, &sb) == 0)
            printf("[PASS] harness agy: plugin installed (%s)\n", p);
        else
            printf("[WARN] harness agy: not installed (fix: run `xksm setup agy`)\n");

        snprintf(p, sizeof p, "%s/.claude/plugins/installed_plugins.json", home);
        if (stat(p, &sb) == 0)
            printf("[PASS] harness claude-code: plugins registry present\n");
        else
            printf("[WARN] harness claude-code: not registered (fix: run `xksm setup claude`)\n");

        snprintf(p, sizeof p, "%s/.omp/agent/extensions/xks-memory.ts", home);
        if (stat(p, &sb) == 0)
            printf("[PASS] harness omp: extension installed (%s)\n", p);
        else
            printf("[WARN] harness omp: not installed (fix: run `xksm setup omp`)\n");

        snprintf(p, sizeof p, "%s/.cursor/hooks.json", home);
        if (stat(p, &sb) == 0)
            printf("[PASS] harness cursor: hooks config present (%s)\n", p);
        else
            printf("[WARN] harness cursor: not installed (fix: run `xksm setup cursor`)\n");
    }

    printf("doctor summary: %d failed, %d warnings\n", fails, warns);
    return fails ? 1 : 0;
}

/* ---- xksm setup ------------------------------------------------------------------------- */
static int find_share_dir(char *out, size_t cap)
{
    const char *e = getenv("XKSM_SHARE");
    struct stat sb;
    if (e && *e && stat(e, &sb) == 0 && S_ISDIR(sb.st_mode)) {
        snprintf(out, cap, "%s", e);
        return 1;
    }
    char exe[4096];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el > 0) {
        exe[el] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            int n = snprintf(out, cap, "%s/../share/xks-memory", exe);
            if (n > 0 && (size_t)n < cap && stat(out, &sb) == 0 && S_ISDIR(sb.st_mode))
                return 1;
        }
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        int n = snprintf(out, cap, "%s/.local/share/xks-memory", home);
        if (n > 0 && (size_t)n < cap && stat(out, &sb) == 0 && S_ISDIR(sb.st_mode))
            return 1;
    }
    if (stat("/usr/local/share/xks-memory", &sb) == 0 && S_ISDIR(sb.st_mode)) {
        snprintf(out, cap, "/usr/local/share/xks-memory");
        return 1;
    }
    return 0;
}

/* Non-clobbering JSON merge of "xks-memory" server entry into mcp.json (preserves siblings). */
static int merge_omp_mcp_json(const char *dst_path)
{
    static const char k_entry[] =
        "\"xks-memory\":{\"command\":\"xksm\",\"args\":[\"mcp\",\"--harness\",\"omp\"]}";
    buf cur = {0};
    FILE *f = fopen(dst_path, "rb");
    if (f) {
        (void)read_all(f, &cur);
        fclose(f);
    }
    if (!cur.n) {
        buf out = {0};
        bputs(&out, "{\n  \"mcpServers\": {\n    ");
        bputs(&out, k_entry);
        bputs(&out, "\n  }\n}\n");
        int ok = write_exact_file(dst_path, bs(&out), out.n, 0600);
        free(out.p);
        free(cur.p);
        return ok;
    }
    if (strstr(cur.p, "\"xks-memory\"")) {
        free(cur.p);
        return 1; /* already present; leave user edits untouched */
    }
    const char *ms = strstr(cur.p, "\"mcpServers\"");
    if (ms && ms >= cur.p) {
        const char *brace = strchr(ms, '{');
        if (brace && brace >= cur.p) {
            size_t pos = (size_t)(brace - cur.p) + 1;
            if (pos > cur.n)
                pos = cur.n;
            const char *q = brace + 1;
            while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')
                ++q;
            int has_other = (*q != '}' && *q != '\0');
            buf out = {0};
            bput(&out, cur.p, pos);
            bputs(&out, "\n    ");
            bputs(&out, k_entry);
            if (has_other)
                bputs(&out, ",");
            bputs(&out, cur.p + pos);
            int ok = write_exact_file(dst_path, bs(&out), out.n, 0600);
            free(out.p);
            free(cur.p);
            return ok;
        }
    }
    /* JSON object without mcpServers key: insert before closing '}' */
    const char *last = strrchr(cur.p, '}');
    if (last && last >= cur.p) {
        size_t pos = (size_t)(last - cur.p);
        if (pos > cur.n)
            pos = cur.n;
        size_t trim = pos;
        while (trim > 0 && (cur.p[trim - 1] == ' ' || cur.p[trim - 1] == '\t' ||
                            cur.p[trim - 1] == '\n' || cur.p[trim - 1] == '\r'))
            --trim;
        int has_keys = trim > 0 && cur.p[trim - 1] != '{';
        buf out = {0};
        bput(&out, cur.p, trim);
        if (has_keys)
            bputs(&out, ",");
        bputs(&out, "\n  \"mcpServers\": {\n    ");
        bputs(&out, k_entry);
        bputs(&out, "\n  }\n}\n");
        int ok = write_exact_file(dst_path, bs(&out), out.n, 0600);
        free(out.p);
        free(cur.p);
        return ok;
    }
    free(cur.p);
    return 0;
}

int xksm_cli_setup(int argc, char **argv)
{
    const char *target = argc >= 1 ? argv[0] : "all";
    int do_claude = !strcmp(target, "all") || !strcmp(target, "claude") ||
                    !strcmp(target, "claude-code");
    int do_agy = !strcmp(target, "all") || !strcmp(target, "agy");
    int do_omp = !strcmp(target, "all") || !strcmp(target, "omp");
    int do_cursor = !strcmp(target, "all") || !strcmp(target, "cursor");
    if (!do_claude && !do_agy && !do_omp && !do_cursor) {
        fprintf(stderr, "usage: xksm setup [claude|agy|omp|cursor|all]\n");
        return 2;
    }

    const char *home = getenv("HOME");
    if (!home || !*home) {
        fprintf(stderr, "xksm setup: HOME is not set\n");
        return 1;
    }
    char share[4096];
    if (!find_share_dir(share, sizeof share)) {
        fprintf(stderr, "xksm setup: cannot find share/xks-memory (set XKSM_SHARE)\n");
        return 1;
    }

    int rc = 0;
    struct stat sb;
    if (do_claude) {
        char src[4200];
        snprintf(src, sizeof src, "%s/claude-code", share);
        if (stat(src, &sb) == 0 && have_bin("claude")) {
            char *const a1[] = {"claude", "plugin", "marketplace", "add", src, NULL};
            char *const a2[] = {"claude", "plugin", "marketplace", "update", "xks-memory", NULL};
            char *const a3[] = {"claude", "plugin", "install", "xks-memory@xks-memory", NULL};
            char *const a4[] = {"claude", "plugin", "update", "xks-memory@xks-memory", NULL};
            if (run_cmd_status(a1, NULL, 1) != 0)
                (void)run_cmd_status(a2, NULL, 1);
            if (run_cmd_status(a3, NULL, 1) != 0)
                (void)run_cmd_status(a4, NULL, 1);
            printf("setup claude: registered from %s\n", src);
        } else {
            printf("setup claude: skipped (claude CLI or %s not present)\n", src);
        }
    }
    if (do_agy) {
        char src[4200], dst[4200], hook[4300];
        snprintf(src, sizeof src, "%s/agy", share);
        snprintf(dst, sizeof dst, "%s/.gemini/config/plugins/xks-memory", home);
        if (stat(src, &sb) == 0 && S_ISDIR(sb.st_mode)) {
            rm_tree_rf(dst);
            if (!copy_dir_recursive(src, dst, 0)) {
                fprintf(stderr, "setup agy: copy failed\n");
                rc = 1;
            } else {
                snprintf(hook, sizeof hook, "%s/scripts/xksm-agy-hook", dst);
                (void)chmod(hook, 0700);
                printf("setup agy: installed to %s\n", dst);
            }
        } else {
            printf("setup agy: skipped (%s not found)\n", src);
        }
    }
    if (do_omp) {
        char src_ext[4200], dst_dir[4200], dst_ext[4300], dst_mcp[4300];
        snprintf(src_ext, sizeof src_ext, "%s/omp/xks-memory.ts", share);
        snprintf(dst_dir, sizeof dst_dir, "%s/.omp/agent/extensions", home);
        snprintf(dst_ext, sizeof dst_ext, "%s/xks-memory.ts", dst_dir);
        snprintf(dst_mcp, sizeof dst_mcp, "%s/.omp/agent/mcp.json", home);
        if (stat(src_ext, &sb) == 0) {
            if (!xksm__mkdir_p(dst_dir) || !copy_file_mode(src_ext, dst_ext, 0600) ||
                !merge_omp_mcp_json(dst_mcp)) {
                fprintf(stderr, "setup omp: failed to install extension or merge mcp.json\n");
                rc = 1;
            } else {
                printf("setup omp: installed %s and merged %s\n", dst_ext, dst_mcp);
            }
        } else {
            printf("setup omp: skipped (%s not found)\n", src_ext);
        }
    }
    if (do_cursor) {
        char src_dir[4200], src_hooks[4300], dst_dir[4200], dst_hooks[4300];
        snprintf(src_dir, sizeof src_dir, "%s/cursor", share);
        snprintf(src_hooks, sizeof src_hooks, "%s/hooks.json", src_dir);
        snprintf(dst_dir, sizeof dst_dir, "%s/.cursor", home);
        snprintf(dst_hooks, sizeof dst_hooks, "%s/hooks.json", dst_dir);
        if (stat(src_hooks, &sb) == 0) {
            if (!xksm__mkdir_p(dst_dir) || !copy_file_mode(src_hooks, dst_hooks, 0600)) {
                fprintf(stderr, "setup cursor: failed to install %s\n", dst_hooks);
                rc = 1;
            } else {
                printf("setup cursor: installed %s\n", dst_hooks);
            }
        } else {
            printf("setup cursor: skipped (%s not found)\n", src_hooks);
        }
    }
    return rc;
}
