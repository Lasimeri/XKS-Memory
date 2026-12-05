/* artichoke_lex.c: native on-disk Okapi BM25 inverted index (lex.inv) for Artichoke.
 * Zero SQLite / zero FTS5:
 *   - unicode61 + '_' tokenizer (ASCII case-folded + UTF-8 >= 0x80)
 *   - Lexicographically sorted term dictionary + delta-varint (slot, tf) posting lists
 *   - Binary search exact lookup + contiguous range prefix ('term*') expansion
 *   - Live delta scan of uncompacted tail slots [lex_indexed_slots .. mem_slot_count)
 *   - Exact MATCH_ANY (with stopword filter), MATCH_ALL, and recursive-descent MATCH_RAW
 *     supporting AND, OR, NOT, "phrases", prefix*, and (...) with strict syntax checks
 *   - Deferred 16-token [bracket] snippet generator directly over mmap'd text.slab */
#define _POSIX_C_SOURCE 200809L
#include "artichoke_internal.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int64_t lex_wall_now_us(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC)
        return 0;
    return (int64_t)ts.tv_sec * 1000000 + (int64_t)(ts.tv_nsec / 1000);
}

static double lex_mono_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

#define LEX_MAX_TOK 64u
#define LEX_BM25_K1 1.2
#define LEX_BM25_B  0.75

/* ---- UTF-8 & tokenizer helpers ---------------------------------------------------------- */

static int utf8_valid(const uint8_t *s, size_t n)
{
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80) { ++i; continue; }
        size_t need;
        uint8_t lo = 0x80, hi = 0xBF;
        if (c < 0xC2) return 0;
        else if (c < 0xE0) need = 1;
        else if (c < 0xF0) {
            need = 2;
            if (c == 0xE0) lo = 0xA0;
            if (c == 0xED) hi = 0x9F;
        } else if (c < 0xF5) {
            need = 3;
            if (c == 0xF0) lo = 0x90;
            if (c == 0xF4) hi = 0x8F;
        } else return 0;
        if (n - i <= need) return 0;
        if (s[i + 1] < lo || s[i + 1] > hi) return 0;
        for (size_t k = 2; k <= need; ++k)
            if ((s[i + k] & 0xC0u) != 0x80u) return 0;
        i += need + 1;
    }
    return 1;
}

static inline int is_space_c(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static inline int is_tok_c(unsigned char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c >= 0x80u;
}

static inline char ascii_lower(char c)
{
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

static size_t next_tok(const char *s, size_t n, size_t *pos, char out[LEX_MAX_TOK],
                       size_t *start_out, size_t *end_out)
{
    size_t i = *pos;
    while (i < n && !is_tok_c((unsigned char)s[i]))
        ++i;
    size_t st = i;
    size_t len = 0;
    while (i < n && is_tok_c((unsigned char)s[i])) {
        if (len < LEX_MAX_TOK - 1u)
            out[len++] = ascii_lower(s[i]);
        ++i;
    }
    out[len] = 0;
    *pos = i;
    if (start_out) *start_out = st;
    if (end_out) *end_out = i;
    return len;
}

static int is_stopword(const char *s, size_t n)
{
    static const char *const w[] = {
        "a", "an", "the", "and", "or", "but", "if", "of", "in", "on", "at", "to",
        "for", "from", "by", "with", "about", "as", "into", "is", "are", "was", "were",
        "be", "been", "being", "am", "do", "does", "did", "have", "has", "had", "how",
        "what", "which", "who", "whom", "why", "when", "where", "this", "that", "these",
        "those", "it", "its", "i", "me", "my", "we", "our", "us", "you", "your", "he",
        "she", "they", "them", "their", "his", "her", "there", "here", "so", "than",
        "then", "too", "very", "can", "could", "should", "would", "will", "just", "all",
        "any", "some", "each", "also", "only", "again", "more", "most", "other"};
    while (n && !((*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z') || (*s >= '0' && *s <= '9')))
        ++s, --n;
    while (n && !((s[n - 1] >= 'a' && s[n - 1] <= 'z') || (s[n - 1] >= 'A' && s[n - 1] <= 'Z') ||
                  (s[n - 1] >= '0' && s[n - 1] <= '9')))
        --n;
    if (!n || n > 6)
        return 0;
    char l[8];
    for (size_t i = 0; i < n; ++i)
        l[i] = ascii_lower(s[i]);
    for (size_t i = 0; i < sizeof w / sizeof *w; ++i)
        if (strlen(w[i]) == n && memcmp(l, w[i], n) == 0)
            return 1;
    return 0;
}

static int has_tok_char(const char *s, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        if (is_tok_c((unsigned char)s[i]))
            return 1;
    return 0;
}

/* ---- varint encoding/decoding for delta postings ---------------------------------------- */

static inline size_t enc_u64(uint8_t *dst, uint64_t v)
{
    size_t n = 0;
    while (v >= 0x80ull) {
        dst[n++] = (uint8_t)((v & 0x7Full) | 0x80ull);
        v >>= 7;
    }
    dst[n++] = (uint8_t)v;
    return n;
}

static inline size_t dec_u64(const uint8_t *src, const uint8_t *end, uint64_t *out)
{
    uint64_t v = 0;
    unsigned shift = 0;
    size_t n = 0;
    while (src + n < end && shift < 64u) {
        uint8_t b = src[n++];
        v |= (uint64_t)(b & 0x7Fu) << shift;
        if (!(b & 0x80u)) {
            *out = v;
            return n;
        }
        shift += 7u;
    }
    *out = 0;
    return 0;
}

/* ---- index builder: art_lex_rebuild ----------------------------------------------------- */

typedef struct build_post {
    uint32_t slot;
    uint32_t tf;
} build_post;

typedef struct build_term {
    uint64_t str_off;
    uint32_t str_len;
    uint32_t df;
    build_post *posts;
    uint32_t cap;
} build_term;

typedef struct build_ht {
    char *arena;
    size_t arena_used, arena_cap;
    build_term *terms;
    uint32_t n_terms, cap_terms;
    uint32_t *slots; /* term_idx + 1; 0 = empty */
    uint32_t mask;
} build_ht;

static uint64_t fnv64_lex(const char *s, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i)
        h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
    return h;
}

static int bht_grow(build_ht *ht)
{
    uint32_t nsz = ht->mask ? (ht->mask + 1u) * 2u : 4096u;
    uint32_t *ns = calloc(nsz, sizeof *ns);
    if (!ns)
        return 0;
    uint32_t nm = nsz - 1u;
    for (uint32_t i = 0; i < ht->n_terms; ++i) {
        const char *w = ht->arena + ht->terms[i].str_off;
        uint32_t h = (uint32_t)fnv64_lex(w, ht->terms[i].str_len) & nm;
        while (ns[h])
            h = (h + 1u) & nm;
        ns[h] = i + 1u;
    }
    free(ht->slots);
    ht->slots = ns;
    ht->mask = nm;
    return 1;
}

static uint32_t bht_intern(build_ht *ht, const char *w, size_t len)
{
    if (!ht->slots && !bht_grow(ht))
        return UINT32_MAX;
    uint32_t h = (uint32_t)fnv64_lex(w, len) & ht->mask;
    for (; ht->slots[h]; h = (h + 1u) & ht->mask) {
        uint32_t id = ht->slots[h] - 1u;
        if (ht->terms[id].str_len == len &&
            memcmp(ht->arena + ht->terms[id].str_off, w, len) == 0)
            return id;
    }
    if (ht->n_terms == ht->cap_terms) {
        uint32_t nc = ht->cap_terms ? ht->cap_terms * 2u : 4096u;
        build_term *nt = realloc(ht->terms, (size_t)nc * sizeof *nt);
        if (!nt)
            return UINT32_MAX;
        ht->terms = nt;
        ht->cap_terms = nc;
    }
    if (ht->arena_used + len + 1u > ht->arena_cap) {
        size_t nc = ht->arena_cap ? ht->arena_cap * 2u : (1u << 16);
        while (nc < ht->arena_used + len + 1u)
            nc *= 2u;
        char *na = realloc(ht->arena, nc);
        if (!na)
            return UINT32_MAX;
        ht->arena = na;
        ht->arena_cap = nc;
    }
    uint32_t id = ht->n_terms++;
    memcpy(ht->arena + ht->arena_used, w, len);
    ht->arena[ht->arena_used + len] = 0;
    ht->terms[id] = (build_term){ht->arena_used, (uint32_t)len, 0u, NULL, 0u};
    ht->arena_used += len + 1u;
    ht->slots[h] = id + 1u;
    if ((uint64_t)ht->n_terms * 2ull > (uint64_t)ht->mask + 1ull && !bht_grow(ht))
        return UINT32_MAX;
    return id;
}

static int bht_add_occ(build_ht *ht, uint32_t tid, uint32_t slot)
{
    build_term *t = &ht->terms[tid];
    if (t->df > 0 && t->posts[t->df - 1u].slot == slot) {
        t->posts[t->df - 1u].tf++;
        return 1;
    }
    if (t->df == t->cap) {
        uint32_t nc = t->cap ? t->cap * 2u : 4u;
        build_post *np = realloc(t->posts, (size_t)nc * sizeof *np);
        if (!np)
            return 0;
        t->posts = np;
        t->cap = nc;
    }
    t->posts[t->df++] = (build_post){slot, 1u};
    return 1;
}

static void bht_free(build_ht *ht)
{
    for (uint32_t i = 0; i < ht->n_terms; ++i)
        free(ht->terms[i].posts);
    free(ht->terms);
    free(ht->arena);
    free(ht->slots);
    memset(ht, 0, sizeof *ht);
}

static const build_ht *g_sort_ht;
static int cmp_term_idx(const void *a, const void *b)
{
    uint32_t ia = *(const uint32_t *)a;
    uint32_t ib = *(const uint32_t *)b;
    const build_term *ta = &g_sort_ht->terms[ia];
    const build_term *tb = &g_sort_ht->terms[ib];
    size_t ml = ta->str_len < tb->str_len ? ta->str_len : tb->str_len;
    int c = memcmp(g_sort_ht->arena + ta->str_off, g_sort_ht->arena + tb->str_off, ml);
    if (c != 0)
        return c;
    return (ta->str_len > tb->str_len) - (ta->str_len < tb->str_len);
}

xksm_status art_lex_rebuild(art_db *db)
{
    if (!db)
        return XKSM_EINVAL;
    xksm_status rc = art_begin(db);
    if (rc != XKSM_OK)
        return rc;

    uint64_t n_slots = db->sb.mem_slot_count;
    uint32_t *doclen = n_slots ? calloc((size_t)n_slots, sizeof *doclen) : NULL;
    if (n_slots && !doclen) {
        art_rollback(db);
        return XKSM_ENOMEM;
    }

    build_ht ht = {0};
    uint64_t doc_count = 0, total_tokens = 0;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const char *tp = (const char *)db->text.ptr;

    for (uint64_t s = 0; mh && tp && s < n_slots; ++s) {
        if (mh[s].id == 0 || mh[s].state >= 32u ||
            !((ART_HISTORICAL_STATE_MASK >> mh[s].state) & 1u))
            continue;
        if (mh[s].text_off + mh[s].text_len > db->sb.text_slab_len)
            continue;
        const char *txt = tp + mh[s].text_off;
        size_t tlen = mh[s].text_len;
        size_t pos = 0;
        char tok[LEX_MAX_TOK];
        uint32_t dl = 0;
        size_t l;
        while ((l = next_tok(txt, tlen, &pos, tok, NULL, NULL)) > 0) {
            uint32_t tid = bht_intern(&ht, tok, l);
            if (tid == UINT32_MAX || !bht_add_occ(&ht, tid, (uint32_t)s)) {
                bht_free(&ht);
                free(doclen);
                art_rollback(db);
                return XKSM_ENOMEM;
            }
            dl++;
        }
        doclen[s] = dl;
        doc_count++;
        total_tokens += dl;
    }

    /* Sort terms lexicographically */
    uint32_t *order = ht.n_terms ? malloc((size_t)ht.n_terms * sizeof *order) : NULL;
    if (ht.n_terms && !order) {
        bht_free(&ht);
        free(doclen);
        art_rollback(db);
        return XKSM_ENOMEM;
    }
    for (uint32_t i = 0; i < ht.n_terms; ++i)
        order[i] = i;
    if (ht.n_terms > 1) {
        g_sort_ht = &ht;
        qsort(order, ht.n_terms, sizeof *order, cmp_term_idx);
    }

    /* Encode posting lists into a contiguous byte buffer and build sorted string table */
    size_t str_cap = ht.arena_used + 64u;
    char *str_buf = malloc(str_cap);
    size_t str_used = 0;
    size_t post_cap = 4096u;
    uint8_t *post_buf = malloc(post_cap);
    size_t post_used = 0;
    art_lex_term *dict = ht.n_terms ? calloc(ht.n_terms, sizeof *dict) : NULL;
    if (!str_buf || !post_buf || (ht.n_terms && !dict)) {
        free(str_buf); free(post_buf); free(dict); free(order);
        bht_free(&ht); free(doclen);
        art_rollback(db);
        return XKSM_ENOMEM;
    }

    for (uint32_t oi = 0; oi < ht.n_terms; ++oi) {
        const build_term *bt = &ht.terms[order[oi]];
        dict[oi].str_off = str_used;
        dict[oi].str_len = bt->str_len;
        dict[oi].df = bt->df;
        memcpy(str_buf + str_used, ht.arena + bt->str_off, bt->str_len);
        str_buf[str_used + bt->str_len] = 0;
        str_used += bt->str_len + 1u;

        dict[oi].post_off = post_used;
        uint32_t prev_slot = 0;
        for (uint32_t pi = 0; pi < bt->df; ++pi) {
            if (post_used + 24u > post_cap) {
                size_t nc = post_cap * 2u;
                uint8_t *np = realloc(post_buf, nc);
                if (!np) {
                    free(str_buf); free(post_buf); free(dict); free(order);
                    bht_free(&ht); free(doclen);
                    art_rollback(db);
                    return XKSM_ENOMEM;
                }
                post_buf = np;
                post_cap = nc;
            }
            uint32_t delta = (pi == 0) ? bt->posts[pi].slot : (bt->posts[pi].slot - prev_slot);
            prev_slot = bt->posts[pi].slot;
            post_used += enc_u64(post_buf + post_used, delta);
            post_used += enc_u64(post_buf + post_used, bt->posts[pi].tf);
        }
        dict[oi].post_bytes = (uint32_t)(post_used - dict[oi].post_off);
    }

    uint32_t n_terms = ht.n_terms;
    free(order);
    bht_free(&ht);

    /* Assemble lex.inv file */
    uint64_t dict_off = sizeof(art_lex_hdr);
    uint64_t str_off = (dict_off + (uint64_t)n_terms * sizeof(art_lex_term) + 63ull) & ~63ull;
    uint64_t post_off = (str_off + str_used + 63ull) & ~63ull;
    uint64_t doclen_off = (post_off + post_used + 63ull) & ~63ull;
    uint64_t total_sz = doclen_off + n_slots * sizeof(uint32_t);

    uint8_t *file_buf = calloc(1, (size_t)total_sz);
    if (!file_buf) {
        free(str_buf); free(post_buf); free(dict); free(doclen);
        art_rollback(db);
        return XKSM_ENOMEM;
    }

    art_lex_hdr *hdr = (art_lex_hdr *)file_buf;
    memcpy(hdr->magic, ART_LEX_MAGIC, 8);
    hdr->version = 1;
    hdr->n_terms = n_terms;
    hdr->doc_count = doc_count;
    hdr->total_tokens = total_tokens;
    hdr->indexed_slots = n_slots;
    hdr->dict_off = dict_off;
    hdr->str_off = str_off;
    hdr->post_off = post_off;
    hdr->doclen_off = doclen_off;

    if (n_terms)
        memcpy(file_buf + dict_off, dict, (size_t)n_terms * sizeof(art_lex_term));
    if (str_used)
        memcpy(file_buf + str_off, str_buf, str_used);
    if (post_used)
        memcpy(file_buf + post_off, post_buf, post_used);
    if (n_slots)
        memcpy(file_buf + doclen_off, doclen, (size_t)n_slots * sizeof(uint32_t));

    free(str_buf); free(post_buf); free(dict); free(doclen);

    char p[4200];
    int pn = snprintf(p, sizeof p, "%s/lex.inv", db->dir);
    int ok = pn > 0 && (size_t)pn < sizeof p && art__write_file_atomic(p, file_buf, (size_t)total_sz);
    free(file_buf);
    if (!ok) {
        art_rollback(db);
        return art__fail(db, XKSM_EIO, "cannot write lex.inv");
    }

    /* Remap lex.inv immediately */
    art__unmap(&db->lex);
    if (db->lex.fd >= 0) { close(db->lex.fd); db->lex.fd = -1; }
    db->lex.fd = open(p, O_RDONLY | O_CLOEXEC);
    if (db->lex.fd >= 0)
        (void)art__remap(&db->lex, 0, 0);

    db->sb.lex_indexed_slots = n_slots;
    db->sb.lex_doc_count = doc_count;
    db->sb.lex_total_tokens = total_tokens;
    db->txn_dirty = 1;
    return art_commit(db);
}

/* ---- query parser (ANY, ALL, and recursive-descent RAW) --------------------------------- */

typedef struct q_atom {
    char toks[16][LEX_MAX_TOK];
    uint8_t n_toks; /* >1 means phrase (adjacent tokens in order) */
    uint8_t prefix; /* trailing '*' on last token */
} q_atom;

typedef enum q_node_kind {
    QN_ATOM = 0,
    QN_AND = 1,
    QN_OR = 2,
    QN_NOT = 3 /* binary A NOT B */
} q_node_kind;

typedef struct q_node {
    q_node_kind kind;
    int atom_idx;
    struct q_node *left;
    struct q_node *right;
} q_node;

typedef struct q_plan {
    q_atom atoms[XKSM_MAX_TERMS];
    int n_atoms;
    q_node *root;
    q_node nodes[XKSM_MAX_TERMS * 4];
    int n_nodes;
} q_plan;

static q_node *q_alloc(q_plan *p, q_node_kind k)
{
    if (p->n_nodes >= (int)(sizeof p->nodes / sizeof p->nodes[0]))
        return NULL;
    q_node *n = &p->nodes[p->n_nodes++];
    memset(n, 0, sizeof *n);
    n->kind = k;
    n->atom_idx = -1;
    return n;
}

static int parse_atom_text(q_atom *a, const char *s, size_t len, int prefix)
{
    memset(a, 0, sizeof *a);
    size_t pos = 0;
    char tok[LEX_MAX_TOK];
    size_t tl;
    while ((tl = next_tok(s, len, &pos, tok, NULL, NULL)) > 0 && a->n_toks < 16u) {
        memcpy(a->toks[a->n_toks], tok, tl + 1u);
        a->n_toks++;
    }
    a->prefix = (uint8_t)(prefix ? 1u : 0u);
    return a->n_toks > 0;
}

/* Parse ANY or ALL mode */
static int parse_quoted_mode(const char *q, xksm_match mode, q_plan *pl)
{
    memset(pl, 0, sizeof *pl);
    size_t n = strlen(q);
    int keep_sw = getenv("XKSM_KEEP_STOPWORDS") != NULL;
    int drop_sw = 0;
    if (mode == XKSM_MATCH_ANY && !keep_sw) {
        for (size_t i = 0; i < n && !drop_sw;) {
            while (i < n && is_space_c(q[i])) ++i;
            size_t s0 = i;
            while (i < n && !is_space_c(q[i])) ++i;
            if (i > s0) {
                size_t e0 = i;
                int pfx = e0 - s0 > 1 && q[e0 - 1] == '*';
                if (pfx) --e0;
                if (e0 > s0 && has_tok_char(q + s0, e0 - s0) &&
                    (pfx || !is_stopword(q + s0, e0 - s0)))
                    drop_sw = 1;
            }
        }
    }

    int raw_terms = 0;
    for (size_t i = 0; i < n;) {
        while (i < n && is_space_c(q[i])) ++i;
        if (i >= n) break;
        size_t s = i;
        while (i < n && !is_space_c(q[i])) ++i;
        size_t e = i;
        int prefix = e - s > 1 && q[e - 1] == '*';
        if (prefix) --e;
        if (e == s || (e - s == 1 && q[s] == '*'))
            continue;
        if (prefix && !has_tok_char(q + s, e - s))
            continue;
        if (drop_sw && !prefix && is_stopword(q + s, e - s))
            continue;
        if (++raw_terms > XKSM_MAX_TERMS)
            break;
        q_atom a;
        if (!parse_atom_text(&a, q + s, e - s, prefix))
            continue;
        int idx = pl->n_atoms++;
        pl->atoms[idx] = a;
        q_node *leaf = q_alloc(pl, QN_ATOM);
        if (!leaf) return 0;
        leaf->atom_idx = idx;
        if (!pl->root) {
            pl->root = leaf;
        } else {
            q_node *op = q_alloc(pl, mode == XKSM_MATCH_ALL ? QN_AND : QN_OR);
            if (!op) return 0;
            op->left = pl->root;
            op->right = leaf;
            pl->root = op;
        }
    }
    return pl->n_atoms > 0 && pl->root != NULL;
}

/* Raw FTS5-style parser: OR < AND < NOT < primary (quoted phrase / term[*] / (expr)) */
typedef struct raw_lexer {
    const char *s;
    size_t n, pos;
    q_plan *pl;
    int err;
} raw_lexer;

static void rl_skip(raw_lexer *l)
{
    while (l->pos < l->n && is_space_c(l->s[l->pos]))
        l->pos++;
}

static int rl_match_kw(raw_lexer *l, const char *kw)
{
    rl_skip(l);
    size_t kl = strlen(kw);
    if (l->pos + kl > l->n || memcmp(l->s + l->pos, kw, kl) != 0)
        return 0;
    if (l->pos + kl < l->n && !is_space_c(l->s[l->pos + kl]) &&
        l->s[l->pos + kl] != '(' && l->s[l->pos + kl] != ')' && l->s[l->pos + kl] != '"')
        return 0;
    l->pos += kl;
    return 1;
}

static q_node *rl_parse_or(raw_lexer *l);

static q_node *rl_parse_primary(raw_lexer *l)
{
    rl_skip(l);
    if (l->pos >= l->n) { l->err = 1; return NULL; }
    if (l->s[l->pos] == '(') {
        l->pos++;
        q_node *inner = rl_parse_or(l);
        rl_skip(l);
        if (!inner || l->pos >= l->n || l->s[l->pos] != ')') { l->err = 1; return NULL; }
        l->pos++;
        return inner;
    }
    if (l->s[l->pos] == '"') {
        l->pos++;
        size_t st = l->pos;
        while (l->pos < l->n && l->s[l->pos] != '"') l->pos++;
        if (l->pos >= l->n) { l->err = 1; return NULL; }
        size_t en = l->pos++;
        int prefix = 0;
        if (l->pos < l->n && l->s[l->pos] == '*') { prefix = 1; l->pos++; }
        if (l->pl->n_atoms >= XKSM_MAX_TERMS) { l->err = 1; return NULL; }
        q_atom a;
        if (!parse_atom_text(&a, l->s + st, en - st, prefix)) { l->err = 1; return NULL; }
        int idx = l->pl->n_atoms++;
        l->pl->atoms[idx] = a;
        q_node *n = q_alloc(l->pl, QN_ATOM);
        if (!n) { l->err = 1; return NULL; }
        n->atom_idx = idx;
        return n;
    }
    /* Reject stray operators as primary */
    size_t st = l->pos;
    while (l->pos < l->n && !is_space_c(l->s[l->pos]) && l->s[l->pos] != '(' &&
           l->s[l->pos] != ')' && l->s[l->pos] != '"')
        l->pos++;
    size_t en = l->pos;
    if (en == st) { l->err = 1; return NULL; }
    size_t wl = en - st;
    if ((wl == 3 && memcmp(l->s + st, "AND", 3) == 0) ||
        (wl == 2 && memcmp(l->s + st, "OR", 2) == 0) ||
        (wl == 3 && memcmp(l->s + st, "NOT", 3) == 0)) {
        l->err = 1;
        return NULL;
    }
    int prefix = (wl > 1 && l->s[en - 1] == '*');
    if (prefix) --en;
    if (l->pl->n_atoms >= XKSM_MAX_TERMS) { l->err = 1; return NULL; }
    q_atom a;
    if (!parse_atom_text(&a, l->s + st, en - st, prefix)) { l->err = 1; return NULL; }
    int idx = l->pl->n_atoms++;
    l->pl->atoms[idx] = a;
    q_node *n = q_alloc(l->pl, QN_ATOM);
    if (!n) { l->err = 1; return NULL; }
    n->atom_idx = idx;
    return n;
}

static q_node *rl_parse_not(raw_lexer *l)
{
    q_node *left = rl_parse_primary(l);
    if (!left || l->err) return NULL;
    while (rl_match_kw(l, "NOT")) {
        q_node *right = rl_parse_primary(l);
        if (!right || l->err) { l->err = 1; return NULL; }
        q_node *op = q_alloc(l->pl, QN_NOT);
        if (!op) { l->err = 1; return NULL; }
        op->left = left;
        op->right = right;
        left = op;
    }
    return left;
}

static q_node *rl_parse_and(raw_lexer *l)
{
    q_node *left = rl_parse_not(l);
    if (!left || l->err) return NULL;
    for (;;) {
        rl_skip(l);
        if (l->pos >= l->n || l->s[l->pos] == ')')
            break;
        size_t save = l->pos;
        if (rl_match_kw(l, "OR")) {
            l->pos = save;
            break;
        }
        int explicit_and = rl_match_kw(l, "AND");
        rl_skip(l);
        if (l->pos >= l->n || l->s[l->pos] == ')') {
            if (explicit_and) { l->err = 1; return NULL; }
            break;
        }
        q_node *right = rl_parse_not(l);
        if (!right || l->err) { l->err = 1; return NULL; }
        q_node *op = q_alloc(l->pl, QN_AND);
        if (!op) { l->err = 1; return NULL; }
        op->left = left;
        op->right = right;
        left = op;
    }
    return left;
}

static q_node *rl_parse_or(raw_lexer *l)
{
    q_node *left = rl_parse_and(l);
    if (!left || l->err) return NULL;
    while (rl_match_kw(l, "OR")) {
        q_node *right = rl_parse_and(l);
        if (!right || l->err) { l->err = 1; return NULL; }
        q_node *op = q_alloc(l->pl, QN_OR);
        if (!op) { l->err = 1; return NULL; }
        op->left = left;
        op->right = right;
        left = op;
    }
    return left;
}

static int parse_raw_mode(const char *q, q_plan *pl)
{
    memset(pl, 0, sizeof *pl);
    raw_lexer l = {q, strlen(q), 0, pl, 0};
    pl->root = rl_parse_or(&l);
    rl_skip(&l);
    if (l.err || !pl->root || l.pos != l.n || pl->n_atoms == 0)
        return 0;
    return 1;
}

/* ---- dictionary binary search & phrase verifier ----------------------------------------- */

static int lex_hdr_valid(const art_db *db, const art_lex_hdr **out_h)
{
    if (!db || !db->lex.ptr || db->lex.map_len < sizeof(art_lex_hdr))
        return 0;
    const art_lex_hdr *h = (const art_lex_hdr *)db->lex.ptr;
    if (memcmp(h->magic, ART_LEX_MAGIC, 8) != 0 || h->version != 1)
        return 0;
    if (h->doclen_off + h->indexed_slots * sizeof(uint32_t) > db->lex.map_len)
        return 0;
    *out_h = h;
    return 1;
}

static uint64_t dict_lower_bound(const art_lex_term *dict, uint64_t n, const char *str_base,
                                 const char *key, size_t klen)
{
    uint64_t lo = 0, hi = n;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2ull;
        const char *w = str_base + dict[mid].str_off;
        size_t wl = dict[mid].str_len;
        size_t ml = wl < klen ? wl : klen;
        int c = memcmp(w, key, ml);
        if (c < 0 || (c == 0 && wl < klen))
            lo = mid + 1ull;
        else
            hi = mid;
    }
    return lo;
}

/* Check exact phrase match (or single token) directly on document text */
static uint32_t doc_atom_tf(const char *txt, size_t tlen, const q_atom *a, uint32_t *doc_toks_out)
{
    /* Tokenize doc once, count matches of a->toks[0..n_toks-1] in exact consecutive order */
    uint32_t tf = 0, total = 0;
    size_t pos = 0;
    char tok[LEX_MAX_TOK];
    size_t tl;
    if (a->n_toks == 1) {
        size_t al = strlen(a->toks[0]);
        while ((tl = next_tok(txt, tlen, &pos, tok, NULL, NULL)) > 0) {
            total++;
            if (a->prefix) {
                if (tl >= al && memcmp(tok, a->toks[0], al) == 0)
                    tf++;
            } else {
                if (tl == al && memcmp(tok, a->toks[0], al) == 0)
                    tf++;
            }
        }
    } else {
        /* Sliding window of last n_toks tokens */
        char win[16][LEX_MAX_TOK];
        size_t wlen[16];
        size_t wcnt = 0;
        while ((tl = next_tok(txt, tlen, &pos, tok, NULL, NULL)) > 0) {
            total++;
            size_t slot = wcnt % 16u;
            memcpy(win[slot], tok, tl + 1u);
            wlen[slot] = tl;
            wcnt++;
            if (wcnt >= a->n_toks) {
                int match = 1;
                for (uint8_t k = 0; k < a->n_toks; ++k) {
                    size_t idx = (wcnt - a->n_toks + k) % 16u;
                    size_t al = strlen(a->toks[k]);
                    int pfx = (k + 1u == a->n_toks) && a->prefix;
                    if (pfx) {
                        if (wlen[idx] < al || memcmp(win[idx], a->toks[k], al) != 0) {
                            match = 0; break;
                        }
                    } else {
                        if (wlen[idx] != al || memcmp(win[idx], a->toks[k], al) != 0) {
                            match = 0; break;
                        }
                    }
                }
                if (match)
                    tf++;
            }
        }
    }
    if (doc_toks_out)
        *doc_toks_out = total;
    return tf;
}

/* ---- AST evaluation per document -------------------------------------------------------- */

static int eval_ast(const q_node *node, const uint32_t *atom_tfs, const double *atom_bm25,
                    double *score_out)
{
    if (!node) return 0;
    if (node->kind == QN_ATOM) {
        int i = node->atom_idx;
        if (atom_tfs[i] > 0) {
            *score_out = atom_bm25[i];
            return 1;
        }
        *score_out = 0.0;
        return 0;
    }
    double sl = 0.0, sr = 0.0;
    int ml = eval_ast(node->left, atom_tfs, atom_bm25, &sl);
    int mr = eval_ast(node->right, atom_tfs, atom_bm25, &sr);
    if (node->kind == QN_AND) {
        if (ml && mr) { *score_out = sl + sr; return 1; }
        return 0;
    }
    if (node->kind == QN_OR) {
        if (ml || mr) { *score_out = sl + sr; return 1; }
        return 0;
    }
    /* QN_NOT: left AND NOT right */
    if (ml && !mr) { *score_out = sl; return 1; }
    return 0;
}

/* ---- snippet generator ------------------------------------------------------------------ */

static int tok_matches_plan(const char *tok, size_t tl, const q_plan *pl)
{
    for (int a = 0; a < pl->n_atoms; ++a) {
        for (uint8_t k = 0; k < pl->atoms[a].n_toks; ++k) {
            size_t al = strlen(pl->atoms[a].toks[k]);
            int pfx = (k + 1u == pl->atoms[a].n_toks) && pl->atoms[a].prefix;
            if (pfx) {
                if (tl >= al && memcmp(tok, pl->atoms[a].toks[k], al) == 0)
                    return 1;
            } else {
                if (tl == al && memcmp(tok, pl->atoms[a].toks[k], al) == 0)
                    return 1;
            }
        }
    }
    return 0;
}

typedef struct span_tok {
    size_t st, en;
    int hit;
} span_tok;

static char *make_snippet(const char *txt, size_t tlen, const q_plan *pl)
{
    /* Collect up to 256 token spans to pick a 16-token window centered on the first hit */
    span_tok toks[256];
    size_t nt = 0, pos = 0;
    int first_hit = -1;
    char tb[LEX_MAX_TOK];
    size_t st = 0, en = 0, tl;
    while (nt < 256u && (tl = next_tok(txt, tlen, &pos, tb, &st, &en)) > 0) {
        int h = tok_matches_plan(tb, tl, pl);
        if (h && first_hit < 0)
            first_hit = (int)nt;
        toks[nt++] = (span_tok){st, en, h};
    }
    if (nt == 0) {
        char *e = malloc(1);
        if (e) e[0] = 0;
        return e;
    }
    size_t win = 16u;
    size_t a = 0, b = nt < win ? nt : win;
    if (first_hit >= 0 && nt > win) {
        a = (size_t)first_hit > 4u ? (size_t)first_hit - 4u : 0u;
        b = a + win;
        if (b > nt) { b = nt; a = b - win; }
    }
    size_t raw_st = toks[a].st;
    size_t raw_en = toks[b - 1u].en;
    size_t cap = (raw_en - raw_st) + (b - a) * 2u + 16u;
    char *out = malloc(cap);
    if (!out)
        return NULL;
    size_t o = 0;
    if (a > 0) { memcpy(out + o, "...", 3); o += 3; }
    size_t cur = raw_st;
    for (size_t i = a; i < b; ++i) {
        if (toks[i].st > cur) {
            size_t gap = toks[i].st - cur;
            memcpy(out + o, txt + cur, gap);
            o += gap;
        }
        if (toks[i].hit) out[o++] = '[';
        size_t len = toks[i].en - toks[i].st;
        memcpy(out + o, txt + toks[i].st, len);
        o += len;
        if (toks[i].hit) out[o++] = ']';
        cur = toks[i].en;
    }
    if (b < nt) { memcpy(out + o, "...", 3); o += 3; }
    out[o] = 0;
    return out;
}

/* ---- search execution ------------------------------------------------------------------- */

typedef struct cand_doc {
    uint32_t slot;
    uint32_t tfs[XKSM_MAX_TERMS];
    uint32_t doclen;
} cand_doc;

typedef struct lex_hit {
    int64_t id;
    uint32_t slot;
    double score;
} lex_hit;

static int cmp_lex_hit(const void *a, const void *b)
{
    const lex_hit *x = a, *y = b;
    if (x->score != y->score)
        return (x->score < y->score) ? 1 : -1;
    return (x->id > y->id) ? 1 : (x->id < y->id ? -1 : 0);
}

static int slot_passes_filter(const art_meta_hot *m, const art_lineage_rec *lin,
                              uint64_t lin_slots, uint64_t slot, int filter_ns, uint32_t target_ns,
                              uint32_t cats, int64_t after_us, int64_t before_us, int64_t as_of_us,
                              int64_t now_us)
{
    if (!art__slot_valid_at(m, lin, lin_slots, slot, as_of_us, now_us))
        return 0;
    if (filter_ns && m->ns_id != target_ns)
        return 0;
    if (cats && !((cats >> m->category) & 1u))
        return 0;
    if (after_us != 0 || before_us != 0) {
        int64_t t = (m->event_us != XKSM_TIME_NONE) ? m->event_us : m->created_us;
        if (after_us != 0 && t < after_us)
            return 0;
        if (before_us != 0 && t > before_us)
            return 0;
    }
    return 1;
}

/* Compact hash map slot -> index in cand_doc[] */
typedef struct cand_map {
    cand_doc *v;
    size_t n, cap;
    uint32_t *ht; /* idx + 1; 0 = empty */
    size_t mask;
} cand_map;

static int cmap_grow_ht(cand_map *cm)
{
    size_t nsz = cm->mask ? (cm->mask + 1u) * 2u : 1024u;
    uint32_t *nh = calloc(nsz, sizeof *nh);
    if (!nh) return 0;
    size_t nm = nsz - 1u;
    for (size_t i = 0; i < cm->n; ++i) {
        size_t h = (size_t)(cm->v[i].slot * 2654435761u) & nm;
        while (nh[h]) h = (h + 1u) & nm;
        nh[h] = (uint32_t)(i + 1u);
    }
    free(cm->ht);
    cm->ht = nh;
    cm->mask = nm;
    return 1;
}

static cand_doc *cmap_get(cand_map *cm, uint32_t slot, int create)
{
    if (!cm->ht) {
        if (!create || !cmap_grow_ht(cm)) return NULL;
    }
    size_t h = (size_t)(slot * 2654435761u) & cm->mask;
    for (; cm->ht[h]; h = (h + 1u) & cm->mask) {
        uint32_t idx = cm->ht[h] - 1u;
        if (cm->v[idx].slot == slot)
            return &cm->v[idx];
    }
    if (!create) return NULL;
    if (cm->n == cm->cap) {
        size_t nc = cm->cap ? cm->cap * 2u : 256u;
        cand_doc *nv = realloc(cm->v, nc * sizeof *nv);
        if (!nv) return NULL;
        cm->v = nv;
        cm->cap = nc;
    }
    size_t idx = cm->n++;
    memset(&cm->v[idx], 0, sizeof cm->v[idx]);
    cm->v[idx].slot = slot;
    cm->ht[h] = (uint32_t)(idx + 1u);
    if (cm->n * 2u > cm->mask + 1u && !cmap_grow_ht(cm))
        return NULL;
    return &cm->v[idx];
}

static void cmap_free(cand_map *cm)
{
    free(cm->v);
    free(cm->ht);
    memset(cm, 0, sizeof *cm);
}

xksm_status art_lex_search_timed(art_db *db, const char *query, const xksm_search_opts *opts,
                                 int64_t after_us, int64_t before_us, int want_snippets,
                                 double *index_us_out, double *tail_us_out,
                                 uint64_t *tail_slots_out, xksm_search_result *out)
{
    if (index_us_out)
        *index_us_out = 0.0;
    if (tail_us_out)
        *tail_us_out = 0.0;
    if (tail_slots_out)
        *tail_slots_out = 0;
    if (!db || !query || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    size_t qlen = strlen(query);
    if (qlen > XKSM_MAX_QUERY)
        return art__fail(db, XKSM_EINVAL, "query is %zu bytes; limit %d", qlen, XKSM_MAX_QUERY);
    if (!utf8_valid((const uint8_t *)query, qlen))
        return art__fail(db, XKSM_EINVAL, "query is not valid UTF-8");

    xksm_search_opts o = {0};
    if (opts)
        o = *opts;
    size_t limit = o.limit ? o.limit : 10u;
    if (limit > 10000u)
        limit = 10000u;

    q_plan pl;
    int parsed = 0;
    if (o.match == XKSM_MATCH_RAW)
        parsed = parse_raw_mode(query, &pl);
    else if (o.match == XKSM_MATCH_ANY || o.match == XKSM_MATCH_ALL)
        parsed = parse_quoted_mode(query, o.match, &pl);
    else
        return art__fail(db, XKSM_EINVAL, "match mode %d unknown", (int)o.match);
    if (!parsed)
        return art__fail(db, XKSM_EINVAL, "invalid or empty query");

    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;

    pthread_rwlock_rdlock(&db->rwlock);
    uint32_t target_ns = 0;
    int filter_ns = 0;
    if (o.ns) {
        target_ns = art_ns_find(db, o.ns);
        if (target_ns == UINT32_MAX) {
            pthread_rwlock_unlock(&db->rwlock);
            return XKSM_OK;
        }
        filter_ns = 1;
    }

    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const art_lineage_rec *lin = (const art_lineage_rec *)db->lineage.ptr;
    uint64_t lin_slots = lin ? (db->lineage.map_len / sizeof(art_lineage_rec)) : 0ull;
    int64_t now_us = lex_wall_now_us();
    int64_t as_of_us = o.as_of_us;
    const char *tp = (const char *)db->text.ptr;
    uint64_t n_slots = db->sb.mem_slot_count;

    const art_lex_hdr *lh = NULL;
    uint64_t idx_slots = 0;
    if (lex_hdr_valid(db, &lh)) {
        idx_slots = lh->indexed_slots;
        if (idx_slots > n_slots)
            idx_slots = n_slots;
    }

    cand_map cm = {0};
    uint64_t atom_df[XKSM_MAX_TERMS] = {0};

    /* 1. Pull candidate postings from mmap'd lex.inv for slots [0, idx_slots) */
    double t_idx0 = index_us_out ? lex_mono_us() : 0.0;
    if (lh && idx_slots > 0 && lh->n_terms > 0) {
        const uint8_t *base = (const uint8_t *)db->lex.ptr;
        const art_lex_term *dict = (const art_lex_term *)(base + lh->dict_off);
        const char *str_base = (const char *)(base + lh->str_off);
        const uint8_t *post_base = base + lh->post_off;
        const uint32_t *doclen = (const uint32_t *)(base + lh->doclen_off);

        for (int ai = 0; ai < pl.n_atoms; ++ai) {
            const q_atom *a = &pl.atoms[ai];
            /* For multi-token phrases, drive postings from the first token and verify phrase */
            const char *lead = a->toks[0];
            size_t llen = strlen(lead);
            int pfx = (a->n_toks == 1) && a->prefix;

            uint64_t lo = dict_lower_bound(dict, lh->n_terms, str_base, lead, llen);
            for (uint64_t ti = lo; ti < lh->n_terms; ++ti) {
                const char *w = str_base + dict[ti].str_off;
                size_t wl = dict[ti].str_len;
                if (pfx) {
                    if (wl < llen || memcmp(w, lead, llen) != 0)
                        break;
                } else {
                    if (wl != llen || memcmp(w, lead, llen) != 0)
                        break;
                }
                const uint8_t *p = post_base + dict[ti].post_off;
                const uint8_t *pend = p + dict[ti].post_bytes;
                uint64_t cur_slot = 0;
                for (uint32_t pi = 0; pi < dict[ti].df && p < pend; ++pi) {
                    uint64_t delta = 0, tf = 0;
                    size_t r1 = dec_u64(p, pend, &delta);
                    if (!r1) break;
                    p += r1;
                    size_t r2 = dec_u64(p, pend, &tf);
                    if (!r2) break;
                    p += r2;
                    cur_slot = (pi == 0) ? delta : (cur_slot + delta);
                    if (cur_slot >= idx_slots)
                        continue;
                    if (!slot_passes_filter(&mh[cur_slot], lin, lin_slots, cur_slot, filter_ns,
                                            target_ns, o.categories, after_us, before_us, as_of_us,
                                            now_us))
                        continue;
                    uint32_t eff_tf = (uint32_t)tf;
                    if (a->n_toks > 1) {
                        const char *txt = tp + mh[cur_slot].text_off;
                        eff_tf = doc_atom_tf(txt, mh[cur_slot].text_len, a, NULL);
                        if (eff_tf == 0)
                            continue;
                    }
                    cand_doc *cd = cmap_get(&cm, (uint32_t)cur_slot, 1);
                    if (!cd) {
                        cmap_free(&cm);
                        pthread_rwlock_unlock(&db->rwlock);
                        return XKSM_ENOMEM;
                    }
                    if (cd->tfs[ai] == 0)
                        atom_df[ai]++;
                    cd->tfs[ai] += eff_tf;
                    cd->doclen = doclen[cur_slot];
                }
                if (!pfx)
                    break;
            }
        }
    }
    if (index_us_out)
        *index_us_out = lex_mono_us() - t_idx0;

    /* 2. Live delta scan over uncompacted tail slots [idx_slots, n_slots) */
    double t_tail0 = tail_us_out ? lex_mono_us() : 0.0;
    uint64_t tail_slots = (n_slots > idx_slots) ? (n_slots - idx_slots) : 0ull;
    if (tail_slots_out)
        *tail_slots_out = tail_slots;
    uint64_t tail_docs = 0, tail_toks = 0;
    for (uint64_t s = idx_slots; mh && tp && s < n_slots; ++s) {
        if (mh[s].id == 0)
            continue;
        if (as_of_us == 0 && mh[s].state != XKSM_STATE_ACTIVE)
            continue;
        if (mh[s].text_off + mh[s].text_len > db->sb.text_slab_len)
            continue;
        const char *txt = tp + mh[s].text_off;
        size_t tlen = mh[s].text_len;
        int passes = slot_passes_filter(&mh[s], lin, lin_slots, s, filter_ns, target_ns,
                                        o.categories, after_us, before_us, as_of_us, now_us);
        uint32_t dl = 0;
        if (!passes) {
            if (!lh || lh->doc_count == 0) {
                size_t pos = 0;
                char tmp_tok[LEX_MAX_TOK];
                while (next_tok(txt, tlen, &pos, tmp_tok, NULL, NULL) > 0)
                    dl++;
                tail_docs++;
                tail_toks += dl;
            }
            continue;
        }
        uint32_t tfs[XKSM_MAX_TERMS];
        int any = 0;
        for (int ai = 0; ai < pl.n_atoms; ++ai) {
            uint32_t dtmp = 0;
            tfs[ai] = doc_atom_tf(txt, tlen, &pl.atoms[ai], ai == 0 ? &dtmp : NULL);
            if (ai == 0)
                dl = dtmp;
            if (tfs[ai] > 0)
                any = 1;
        }
        tail_docs++;
        tail_toks += dl;
        if (any) {
            cand_doc *cd = cmap_get(&cm, (uint32_t)s, 1);
            if (!cd) {
                cmap_free(&cm);
                pthread_rwlock_unlock(&db->rwlock);
                return XKSM_ENOMEM;
            }
            cd->doclen = dl;
            for (int ai = 0; ai < pl.n_atoms; ++ai) {
                if (tfs[ai] > 0) {
                    if (cd->tfs[ai] == 0)
                        atom_df[ai]++;
                    cd->tfs[ai] += tfs[ai];
                }
            }
        }
    }
    if (tail_us_out)
        *tail_us_out = lex_mono_us() - t_tail0;

    /* 3. Compute Okapi BM25 scores and evaluate query AST */
    double N = (double)(db->sb.active_mem_count ? db->sb.active_mem_count : 1ull);
    uint64_t tot_docs = (lh ? lh->doc_count : 0ull) + tail_docs;
    uint64_t tot_toks = (lh ? lh->total_tokens : 0ull) + tail_toks;
    double avgdl = (tot_docs > 0 && tot_toks > 0) ? ((double)tot_toks / (double)tot_docs) : 16.0;

    double idf[XKSM_MAX_TERMS];
    for (int ai = 0; ai < pl.n_atoms; ++ai) {
        double df = (double)atom_df[ai];
        idf[ai] = log(((N - df + 0.5) / (df + 0.5)) + 1.0);
        if (idf[ai] < 1e-6)
            idf[ai] = 1e-6;
    }

    lex_hit *hits = cm.n ? malloc(cm.n * sizeof *hits) : NULL;
    if (cm.n && !hits) {
        cmap_free(&cm);
        pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOMEM;
    }
    size_t nhits = 0;
    for (size_t i = 0; i < cm.n; ++i) {
        const cand_doc *cd = &cm.v[i];
        double dl = cd->doclen ? (double)cd->doclen : avgdl;
        double denom_base = LEX_BM25_K1 * (1.0 - LEX_BM25_B + LEX_BM25_B * (dl / avgdl));
        double abm[XKSM_MAX_TERMS];
        for (int ai = 0; ai < pl.n_atoms; ++ai) {
            if (cd->tfs[ai] > 0) {
                double tf = (double)cd->tfs[ai];
                abm[ai] = idf[ai] * (tf * (LEX_BM25_K1 + 1.0)) / (tf + denom_base);
            } else {
                abm[ai] = 0.0;
            }
        }
        double score = 0.0;
        if (eval_ast(pl.root, cd->tfs, abm, &score)) {
            hits[nhits++] = (lex_hit){mh[cd->slot].id, cd->slot, score};
        }
    }
    cmap_free(&cm);

    if (nhits > 1)
        qsort(hits, nhits, sizeof *hits, cmp_lex_hit);
    if (nhits > limit)
        nhits = limit;

    if (nhits > 0) {
        out->hits = calloc(nhits, sizeof *out->hits);
        if (!out->hits) {
            free(hits);
            pthread_rwlock_unlock(&db->rwlock);
            return XKSM_ENOMEM;
        }
        for (size_t i = 0; i < nhits; ++i) {
            out->hits[i].id = hits[i].id;
            out->hits[i].score = hits[i].score;
            if (want_snippets && tp && mh[hits[i].slot].text_off + mh[hits[i].slot].text_len <= db->sb.text_slab_len) {
                out->hits[i].snippet =
                    make_snippet(tp + mh[hits[i].slot].text_off, mh[hits[i].slot].text_len, &pl);
                if (!out->hits[i].snippet) {
                    xksm_search_free(out);
                    free(hits);
                    pthread_rwlock_unlock(&db->rwlock);
                    return XKSM_ENOMEM;
                }
            }
        }
        out->count = nhits;
    }

    free(hits);
    pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

xksm_status art_lex_search(art_db *db, const char *query, const xksm_search_opts *opts,
                           int64_t after_us, int64_t before_us, int want_snippets,
                           xksm_search_result *out)
{
    return art_lex_search_timed(db, query, opts, after_us, before_us, want_snippets, NULL, NULL,
                                NULL, out);
}

xksm_status art_lex_fill_snippets(art_db *db, const char *query, xksm_match match,
                                  xksm_hybrid_result *hr)
{
    if (!db || !query || !hr || !hr->count)
        return XKSM_OK;
    int need = 0;
    for (size_t i = 0; i < hr->count; ++i)
        if (hr->hits[i].lexical_rank > 0 && !hr->hits[i].snippet) {
            need = 1;
            break;
        }
    if (!need)
        return XKSM_OK;

    q_plan pl;
    int parsed = (match == XKSM_MATCH_RAW) ? parse_raw_mode(query, &pl)
                                           : parse_quoted_mode(query, match, &pl);
    if (!parsed)
        return XKSM_OK;

    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;
    pthread_rwlock_rdlock(&db->rwlock);
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const char *tp = (const char *)db->text.ptr;
    for (size_t i = 0; i < hr->count; ++i) {
        if (hr->hits[i].lexical_rank == 0 || hr->hits[i].snippet)
            continue;
        int64_t id = hr->hits[i].id;
        if (id <= 0)
            continue;
        uint64_t slot = (uint64_t)(id - 1);
        if (mh && tp && slot < db->sb.mem_slot_count && mh[slot].id == id &&
            mh[slot].text_off + mh[slot].text_len <= db->sb.text_slab_len) {
            hr->hits[i].snippet = make_snippet(tp + mh[slot].text_off, mh[slot].text_len, &pl);
        } else {
            hr->hits[i].snippet = calloc(1, 1);
        }
        if (!hr->hits[i].snippet) {
            pthread_rwlock_unlock(&db->rwlock);
            return XKSM_ENOMEM;
        }
    }
    pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}
