/* semantic.c: count-based semantic model built from the store's own memories.
 *   tokens -> vocabulary (min count) -> harmonic-window co-occurrence with deterministic
 *   subsampling weights -> PPMI with context distribution smoothing -> randomized SVD ->
 *   word vectors (U + V) Sigma^0.5, row-normalized -> SIF memory vectors minus the first
 *   principal component -> memory_vec under XKSM_SEMANTIC_MODEL.
 * Cold single-query invocations (x->sem == NULL) use O(query_words) point lookups via
 * semantic_vocab(word) and semantic_vocab(id) + mmap'd .ptgt, producing bit-identical
 * embeddings without scanning the full vocabulary table. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include "pool.h"

#include "../vector/backend.h"
#include "../vector/kernels.h"
#include "port.h"
#include "rsvd.h"
#include "sparse.h"
#ifdef XKSM_HAVE_OPENCL
#include "../../backends/opencl/ocl_rsvd.h"
#endif

#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAXTOK 64

/* ---- vocabulary: open addressing over an arena of NUL-terminated words ---------- */
typedef struct vocab {
    char *arena;
    size_t used, cap;
    uint64_t *off;     /* word i starts at arena + off[i] */
    uint64_t *count;
    uint32_t n, ncap;
    uint32_t *slot;    /* table of word index + 1; 0 = empty */
    uint32_t mask;
} vocab;

static int vocab_grow_table(vocab *v)
{
    uint32_t nm = v->mask ? 2u * (v->mask + 1u) - 1u : 1023u;
    uint32_t *ns = calloc((size_t)nm + 1u, sizeof *ns);
    if (!ns)
        return 0;
    for (uint32_t i = 0; i < v->n; ++i) {
        const char *w = v->arena + v->off[i];
        uint32_t h = (uint32_t)xksm__fnv64_str(w) & nm;
        while (ns[h])
            h = (h + 1u) & nm;
        ns[h] = i + 1u;
    }
    free(v->slot);
    v->slot = ns;
    v->mask = nm;
    return 1;
}

static int vocab_reserve(vocab *v, uint32_t want_n, size_t want_arena)
{
    if (want_n > v->ncap) {
        uint64_t *o = realloc(v->off, (size_t)want_n * sizeof *o);
        if (o)
            v->off = o;
        uint64_t *c = realloc(v->count, (size_t)want_n * sizeof *c);
        if (c)
            v->count = c;
        if (!o || !c)
            return 0;
        v->ncap = want_n;
    }
    if (want_arena > v->cap) {
        char *a = realloc(v->arena, want_arena);
        if (!a)
            return 0;
        v->arena = a;
        v->cap = want_arena;
    }
    if (want_n > 0 && (!v->slot || (uint64_t)want_n * 2u > (uint64_t)v->mask + 1u)) {
        uint32_t sz = 1024u;
        while ((uint64_t)sz < (uint64_t)want_n * 2u && sz < (1u << 30))
            sz <<= 1;
        uint32_t *ns = calloc(sz, sizeof *ns);
        if (!ns)
            return 0;
        free(v->slot);
        v->slot = ns;
        v->mask = sz - 1u;
    }
    return 1;
}

/* index of word, adding it if add; UINT32_MAX if absent (or on allocation failure) */
static uint32_t vocab_find(vocab *v, const char *w, size_t n, int add)
{
    if (!v->slot && !vocab_grow_table(v))
        return UINT32_MAX;
    uint32_t h = (uint32_t)xksm__fnv64(w, n) & v->mask;
    for (; v->slot[h]; h = (h + 1u) & v->mask) {
        const char *x = v->arena + v->off[v->slot[h] - 1u];
        if (!strncmp(x, w, n) && x[n] == 0)
            return v->slot[h] - 1u;
    }
    if (!add)
        return UINT32_MAX;
    if (v->n == v->ncap) {
        uint32_t nc = v->ncap ? 2u * v->ncap : 4096u;
        uint64_t *o = realloc(v->off, (size_t)nc * sizeof *o);
        if (o)
            v->off = o;
        uint64_t *c = realloc(v->count, (size_t)nc * sizeof *c);
        if (c)
            v->count = c;
        if (!o || !c)
            return UINT32_MAX;
        v->ncap = nc;
    }
    if (v->used + n + 1 > v->cap) {
        size_t nc = v->cap ? 2 * v->cap : (1u << 16);
        while (nc < v->used + n + 1)
            nc *= 2;
        char *a = realloc(v->arena, nc);
        if (!a)
            return UINT32_MAX;
        v->arena = a;
        v->cap = nc;
    }
    memcpy(v->arena + v->used, w, n);
    v->arena[v->used + n] = 0;
    v->off[v->n] = v->used;
    v->count[v->n] = 0;
    v->used += n + 1;
    v->slot[h] = ++v->n;
    if ((uint64_t)v->n * 2u > (uint64_t)v->mask + 1u && !vocab_grow_table(v))
        return UINT32_MAX;
    return v->n - 1u;
}

static void vocab_free(vocab *v)
{
    free(v->arena);
    free(v->off);
    free(v->count);
    free(v->slot);
    memset(v, 0, sizeof *v);
}

/* next token: ASCII letters / digits / '_' (lowercased) and non-ASCII bytes */
static int tok_char(unsigned char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c >= 0x80u;
}

static size_t next_token(const char *s, size_t n, size_t *pos, char *out)
{
    size_t i = *pos;
    while (i < n && !tok_char((unsigned char)s[i]))
        ++i;
    size_t len = 0;
    while (i < n && tok_char((unsigned char)s[i])) {
        char c = s[i++];
        if (len < MAXTOK - 1)
            out[len++] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
    }
    *pos = i;
    return len;
}

/* ---- co-occurrence accumulator: open addressing, key = (i << 32 | j) ---------------- */
typedef struct pairs {
    uint64_t *key; /* UINT64_MAX = empty */
    float *val;
    uint64_t n, mask;
} pairs;

static int pairs_grow(pairs *p)
{
    uint64_t nm = p->mask ? 2 * (p->mask + 1) - 1 : (1u << 20) - 1;
    uint64_t *nk = malloc(sizeof *nk * (nm + 1));
    float *nv = malloc(sizeof *nv * (nm + 1));
    if (!nk || !nv) {
        free(nk);
        free(nv);
        return 0;
    }
    memset(nk, 0xff, sizeof *nk * (nm + 1));
    for (uint64_t i = 0; p->key && i <= p->mask; ++i)
        if (p->key[i] != UINT64_MAX) {
            uint64_t h = (p->key[i] * 0x9E3779B97F4A7C15ull) >> 20 & nm;
            while (nk[h] != UINT64_MAX)
                h = (h + 1) & nm;
            nk[h] = p->key[i];
            nv[h] = p->val[i];
        }
    free(p->key);
    free(p->val);
    p->key = nk;
    p->val = nv;
    p->mask = nm;
    return 1;
}

static int pairs_add(pairs *p, uint32_t i, uint32_t j, float w)
{
    if ((p->n + 1) * 2 > p->mask + 1 && !pairs_grow(p))
        return 0;
    uint64_t k = (uint64_t)i << 32 | j;
    uint64_t h = (k * 0x9E3779B97F4A7C15ull) >> 20 & p->mask;
    while (p->key[h] != UINT64_MAX && p->key[h] != k)
        h = (h + 1) & p->mask;
    if (p->key[h] == UINT64_MAX) {
        p->key[h] = k;
        p->val[h] = 0;
        p->n++;
    }
    p->val[h] += w;
    return 1;
}

/* ---- parallel co-occurrence and PPMI (embedding pool) ------------------------------------ */
typedef struct cooc_job {
    const uint32_t *seq;    /* kept tokens of every memory, back to back */
    const uint64_t *sstart; /* memory m = seq[sstart[m] .. sstart[m + 1]) */
    size_t nm, win;
    const float *keep;
    pairs *part;            /* one table per worker: keys (a, b) with a % nw == worker */
    _Atomic int fail;
} cooc_job;

static void cooc_task(void *arg, unsigned w, unsigned nw)
{
    cooc_job *j = arg;
    pairs *P = &j->part[w];
    for (size_t m = 0; m < j->nm; ++m) {
        const uint32_t *s = j->seq + j->sstart[m];
        size_t ns = (size_t)(j->sstart[m + 1] - j->sstart[m]);
        for (size_t i = 0; i < ns; ++i)
            for (size_t d = 1; d <= j->win && i + d < ns; ++d) {
                uint32_t a = s[i], b = s[i + d];
                int mine_a = a % nw == w, mine_b = b % nw == w;
                if (!mine_a && !mine_b)
                    continue;
                float wt = j->keep[a] * j->keep[b] / (float)d;
                if ((mine_a && !pairs_add(P, a, b, wt)) || (mine_b && !pairs_add(P, b, a, wt))) {
                    atomic_store(&j->fail, 1);
                    return;
                }
            }
    }
}

typedef struct ppmi_job {
    pairs *P;
    double *rs;            /* row sums, rows owned by one worker each */
    const double *rs_cds;  /* precomputed pow(rs[w], cds) per vocab word */
    double Ta, shift;
    xksm_triplet **tr;     /* per worker */
    uint64_t *nt;
    int phase;             /* 1 = row sums, 2 = triplets */
    _Atomic int fail;
} ppmi_job;

static void ppmi_task(void *arg, unsigned w, unsigned nw)
{
    (void)nw;
    ppmi_job *j = arg;
    const pairs *P = &j->P[w];
    if (j->phase == 1) {
        for (uint64_t i = 0; P->key && i <= P->mask; ++i)
            if (P->key[i] != UINT64_MAX)
                j->rs[P->key[i] >> 32] += P->val[i];
        return;
    }
    xksm_triplet *tr = malloc(sizeof *tr * (size_t)(P->n ? P->n : 1));
    if (!tr) {
        atomic_store(&j->fail, 1);
        return;
    }
    uint64_t nt = 0;
    for (uint64_t i = 0; P->key && i <= P->mask; ++i) {
        if (P->key[i] == UINT64_MAX)
            continue;
        uint32_t a = (uint32_t)(P->key[i] >> 32), b = (uint32_t)P->key[i];
        double pmi = log((double)P->val[i] * j->Ta / (j->rs[a] * j->rs_cds[b])) - j->shift;
        if (pmi > 0)
            tr[nt++] = (xksm_triplet){a, b, (float)pmi};
    }
    j->tr[w] = tr;
    j->nt[w] = nt;
}

/* ---- the loaded model (for warm embedding / updates) ---------------------------------- */
struct tgt {
    size_t n;
    uint32_t *tid;  /* store word id */
    uint32_t *tpid; /* port key index */
    float *scale;
    int8_t *code;   /* n x port dim */
};

struct xksm_semantic {
    vocab v;
    size_t dim;
    float *vec;    /* n x dim, row-normalized word vectors */
    float *sif;    /* n: a / (a + p(w)) */
    float *pc;     /* dim: removed common component */
    int64_t data_ver;
    uint64_t built_memories;
    uint64_t pc_hash;
    struct tgt tg[16];
    void *tmap;    /* mapping of the snapshot, or NULL (arrays owned) */
    size_t tmap_len;
    int targets;
};

static void targets_free(struct xksm_semantic *s)
{
    if (s->tmap)
        munmap(s->tmap, s->tmap_len);
    else
        for (int b = 0; b < 16; ++b) {
            free(s->tg[b].tid);
            free(s->tg[b].tpid);
            free(s->tg[b].scale);
            free(s->tg[b].code);
        }
    memset(s->tg, 0, sizeof s->tg);
    s->tmap = NULL;
    s->tmap_len = 0;
    s->targets = 0;
}

void xksm__semantic_free(xksm *x)
{
    struct xksm_semantic *s = x->sem;
    if (!s)
        return;
    vocab_free(&s->v);
    free(s->vec);
    free(s->sif);
    free(s->pc);
    targets_free(s);
    free(s);
    x->sem = NULL;
}

/* SIF average of the known words of text, minus the component; returns known-token count */
static size_t embed_text(const struct xksm_semantic *s, vocab *v, const char *text, size_t n,
                         float *out)
{
    char tok[MAXTOK];
    size_t pos = 0, known = 0, len;
    memset(out, 0, sizeof(float) * s->dim);
    while ((len = next_token(text, n, &pos, tok)) > 0) {
        uint32_t w = vocab_find(v, tok, len, 0);
        if (w == UINT32_MAX)
            continue;
        const float *wv = s->vec + (size_t)w * s->dim;
        for (size_t d = 0; d < s->dim; ++d)
            out[d] += s->sif[w] * wv[d];
        ++known;
    }
    if (!known)
        return 0;
    double dot = 0;
    for (size_t d = 0; d < s->dim; ++d) {
        out[d] /= (float)known;
        dot += (double)out[d] * s->pc[d];
    }
    for (size_t d = 0; d < s->dim; ++d)
        out[d] -= (float)dot * s->pc[d];
    return known;
}

static int meta_put(sqlite3 *db, const char *key, const void *v, size_t n)
{
    sqlite3_stmt *st = NULL;
    int ok = sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO semantic_meta(key, value) VALUES (?1, ?2)",
                                -1, &st, NULL) == SQLITE_OK &&
             sqlite3_bind_text(st, 1, key, -1, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_bind_blob64(st, 2, v, n, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_step(st) == SQLITE_DONE;
    sqlite3_finalize(st);
    return ok;
}

/* ---- modular stages of xksm_semantic_build -------------------------------------------- */
typedef struct sem_corpus {
    vocab v;
    uint32_t *toks;
    uint64_t ntok, kept_tokens;
    xksm_id *mid;
    uint64_t *mstart;
    size_t nm;
} sem_corpus;

static void sem_corpus_free(sem_corpus *c)
{
    vocab_free(&c->v);
    free(c->toks);
    free(c->mid);
    free(c->mstart);
    memset(c, 0, sizeof *c);
}

static xksm_status sem_collect_tokens(xksm *x, uint32_t minc, sem_corpus *c)
{
    memset(c, 0, sizeof *c);
    vocab full = {0};
    uint64_t tcap = 0;
    size_t mcap = 0;
    xksm_status rc = XKSM_OK;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(x->db, "SELECT id, text FROM memory WHERE state = 1 ORDER BY id", -1,
                           &st, NULL) != SQLITE_OK)
        return xksm__fail(x, XKSM_EIO, "semantic: %s", sqlite3_errmsg(x->db));
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (c->nm + 1 >= mcap) {
            size_t nc = mcap ? 2 * mcap : 4096;
            xksm_id *a = realloc(c->mid, nc * sizeof *a);
            if (a)
                c->mid = a;
            uint64_t *b = realloc(c->mstart, (nc + 1) * sizeof *b);
            if (b)
                c->mstart = b;
            if (!a || !b) {
                rc = XKSM_ENOMEM;
                break;
            }
            mcap = nc;
        }
        c->mid[c->nm] = sqlite3_column_int64(st, 0);
        c->mstart[c->nm] = c->ntok;
        const char *text = (const char *)sqlite3_column_text(st, 1);
        size_t n = (size_t)sqlite3_column_bytes(st, 1), pos = 0, len;
        char tok[MAXTOK];
        while (text && (len = next_token(text, n, &pos, tok)) > 0) {
            uint32_t w = vocab_find(&full, tok, len, 1);
            if (w == UINT32_MAX) {
                rc = XKSM_ENOMEM;
                break;
            }
            full.count[w]++;
            if (c->ntok == tcap) {
                uint64_t ntc = tcap ? 2 * tcap : (1u << 20);
                uint32_t *nt = realloc(c->toks, (size_t)ntc * sizeof *nt);
                if (!nt) {
                    rc = XKSM_ENOMEM;
                    break;
                }
                c->toks = nt;
                tcap = ntc;
            }
            c->toks[c->ntok++] = w;
        }
        if (rc != XKSM_OK)
            break;
        ++c->nm;
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "semantic: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    if (c->mstart)
        c->mstart[c->nm] = c->ntok;

    /* prune: words with count >= min_count, remap token ids */
    uint32_t *remap = rc == XKSM_OK ? malloc(sizeof *remap * (full.n ? full.n : 1)) : NULL;
    if (rc == XKSM_OK && !remap)
        rc = XKSM_ENOMEM;
    for (uint32_t i = 0; rc == XKSM_OK && i < full.n; ++i) {
        remap[i] = UINT32_MAX;
        if (full.count[i] >= minc) {
            const char *w = full.arena + full.off[i];
            uint32_t id = vocab_find(&c->v, w, strlen(w), 1);
            if (id == UINT32_MAX) {
                rc = XKSM_ENOMEM;
                break;
            }
            c->v.count[id] = full.count[i];
            remap[i] = id;
        }
    }
    for (uint64_t i = 0; rc == XKSM_OK && i < c->ntok; ++i) {
        c->toks[i] = remap[c->toks[i]];
        c->kept_tokens += c->toks[i] != UINT32_MAX;
    }
    free(remap);
    vocab_free(&full);
    if (rc != XKSM_OK)
        sem_corpus_free(c);
    return rc;
}

static xksm_status sem_build_ppmi(xksm *x, const sem_corpus *c, size_t win, double sub_t,
                                  double cds, double shift, xksm_csr *A, xksm_csr *At,
                                  uint64_t *pairs_out, double *t_cooc, double *t_ppmi)
{
    double t = xksm__now_s();
    xksm_pool *epool = xksm__pool_embed(x);
    unsigned nw = epool ? xksm__pool_size(epool) : 1;
    xksm_status rc = XKSM_OK;
    pairs *part = calloc(nw, sizeof *part);
    float *keep = malloc(sizeof *keep * c->v.n);
    uint32_t *seq = malloc(sizeof *seq * (size_t)(c->ntok ? c->ntok : 1));
    uint64_t *sstart = malloc(sizeof *sstart * (c->nm + 1));
    if (!part || !keep || !seq || !sstart) {
        rc = XKSM_ENOMEM;
        goto cleanup;
    }
    for (uint32_t w = 0; w < c->v.n; ++w) {
        double f = (double)c->v.count[w] / (double)c->kept_tokens;
        keep[w] = (float)(f > sub_t ? sqrt(sub_t / f) : 1.0);
    }
    uint64_t ns = 0;
    for (size_t m = 0; m < c->nm; ++m) {
        sstart[m] = ns;
        for (uint64_t i = c->mstart[m]; i < c->mstart[m + 1]; ++i)
            if (c->toks[i] != UINT32_MAX)
                seq[ns++] = c->toks[i];
    }
    sstart[c->nm] = ns;
    cooc_job cj = {seq, sstart, c->nm, win, keep, part, 0};
    if (epool)
        xksm__pool_run(epool, cooc_task, &cj);
    else
        cooc_task(&cj, 0, 1);
    if (atomic_load(&cj.fail))
        rc = XKSM_ENOMEM;
    *pairs_out = 0;
    for (unsigned w = 0; w < nw; ++w)
        *pairs_out += part[w].n;
    *t_cooc = xksm__now_s() - t;
    t = xksm__now_s();

    if (rc == XKSM_OK) {
        double *rs = calloc(c->v.n, sizeof *rs);
        double *rs_cds = malloc(sizeof *rs_cds * c->v.n);
        xksm_triplet **trp = calloc(nw, sizeof *trp);
        uint64_t *nt = calloc(nw, sizeof *nt);
        if (!rs || !rs_cds || !trp || !nt) {
            rc = XKSM_ENOMEM;
        } else {
            ppmi_job pj = {part, rs, rs_cds, 0.0, shift, trp, nt, 1, 0};
            if (epool)
                xksm__pool_run(epool, ppmi_task, &pj);
            else
                ppmi_task(&pj, 0, 1);
            double Ta = 0.0;
            for (uint32_t w = 0; w < c->v.n; ++w) {
                rs_cds[w] = pow(rs[w], cds); /* precomputed once per vocab word */
                Ta += rs_cds[w];
            }
            pj.Ta = Ta;
            pj.phase = 2;
            if (epool)
                xksm__pool_run(epool, ppmi_task, &pj);
            else
                ppmi_task(&pj, 0, 1);
            if (atomic_load(&pj.fail))
                rc = XKSM_ENOMEM;
            uint64_t total_nt = 0;
            for (unsigned w = 0; rc == XKSM_OK && w < nw; ++w)
                total_nt += nt[w];
            xksm_triplet *tr = rc == XKSM_OK ? malloc(sizeof *tr * (size_t)(total_nt ? total_nt : 1)) : NULL;
            if (rc == XKSM_OK && !tr)
                rc = XKSM_ENOMEM;
            uint64_t at = 0;
            for (unsigned w = 0; rc == XKSM_OK && w < nw; ++w) {
                if (nt[w])
                    memcpy(tr + at, trp[w], sizeof *tr * nt[w]);
                at += nt[w];
            }
            if (rc == XKSM_OK &&
                (!xksm__csr_from_triplets(A, c->v.n, c->v.n, tr, total_nt) ||
                 !xksm__csr_transpose(A, At)))
                rc = XKSM_ENOMEM;
            free(tr);
        }
        for (unsigned w = 0; trp && w < nw; ++w)
            free(trp[w]);
        free(trp);
        free(nt);
        free(rs);
        free(rs_cds);
    }
    *t_ppmi = xksm__now_s() - t;

cleanup:
    for (unsigned w = 0; part && w < nw; ++w) {
        free(part[w].key);
        free(part[w].val);
    }
    free(part);
    free(keep);
    free(seq);
    free(sstart);
    return rc;
}

static xksm_status sem_compute_mem_vecs(const sem_corpus *c, struct xksm_semantic *s, double sif_a,
                                        float **mv_out, uint8_t **has_out)
{
    size_t dim = s->dim;
    float *mv = calloc(c->nm * dim, sizeof *mv);
    uint8_t *has = calloc(c->nm ? c->nm : 1, 1);
    double *acc = malloc(sizeof *acc * dim);
    if (!mv || !has || !acc) {
        free(mv);
        free(has);
        free(acc);
        return XKSM_ENOMEM;
    }
    for (uint32_t w = 0; w < c->v.n; ++w)
        s->sif[w] = (float)(sif_a / (sif_a + (double)c->v.count[w] / (double)c->kept_tokens));
    for (size_t m = 0; m < c->nm; ++m) {
        float *out = mv + m * dim;
        size_t known = 0;
        for (uint64_t i = c->mstart[m]; i < c->mstart[m + 1]; ++i) {
            uint32_t w = c->toks[i];
            if (w == UINT32_MAX)
                continue;
            const float *wv = s->vec + (size_t)w * dim;
            for (size_t d = 0; d < dim; ++d)
                out[d] += s->sif[w] * wv[d];
            ++known;
        }
        if (known) {
            for (size_t d = 0; d < dim; ++d)
                out[d] /= (float)known;
            has[m] = 1;
        }
    }
    /* first right singular vector of the memory matrix by power iteration (no centering) */
    float *pc = s->pc;
    for (size_t d = 0; d < dim; ++d)
        pc[d] = 1.0f / sqrtf((float)dim);
    for (int it = 0; it < 100; ++it) {
        memset(acc, 0, sizeof *acc * dim);
        for (size_t m = 0; m < c->nm; ++m) {
            const float *row = mv + m * dim;
            double p = 0;
            for (size_t d = 0; d < dim; ++d)
                p += (double)row[d] * pc[d];
            for (size_t d = 0; d < dim; ++d)
                acc[d] += p * row[d];
        }
        double nrm = 0, delta = 0;
        for (size_t d = 0; d < dim; ++d)
            nrm += acc[d] * acc[d];
        nrm = sqrt(nrm);
        if (nrm == 0)
            break;
        for (size_t d = 0; d < dim; ++d) {
            float nv = (float)(acc[d] / nrm);
            delta += fabs((double)nv - pc[d]);
            pc[d] = nv;
        }
        if (delta < 1e-7)
            break;
    }
    free(acc);
    for (size_t m = 0; m < c->nm; ++m) {
        float *row = mv + m * dim;
        double p = 0;
        for (size_t d = 0; d < dim; ++d)
            p += (double)row[d] * pc[d];
        for (size_t d = 0; d < dim; ++d)
            row[d] -= (float)p * pc[d];
    }
    *mv_out = mv;
    *has_out = has;
    return XKSM_OK;
}

static xksm_status sem_persist_model(xksm *x, const sem_corpus *c, struct xksm_semantic *s,
                                     float *mv, const uint8_t *has, const double params[6],
                                     size_t *embedded_out)
{
    size_t dim = s->dim;
    int8_t *code = malloc(dim);
    if (!code)
        return XKSM_ENOMEM;
    if (sqlite3_exec(x->db, "BEGIN IMMEDIATE", NULL, NULL, NULL) != SQLITE_OK) {
        free(code);
        return xksm__fail(x, XKSM_EIO, "semantic begin: %s", sqlite3_errmsg(x->db));
    }
    sqlite3_stmt *dv = NULL, *ins = NULL;
    int ok = sqlite3_exec(x->db,
                          "DELETE FROM semantic_vocab; DELETE FROM semantic_meta WHERE key <> 'port';"
                          "DELETE FROM memory_vec WHERE model = '" XKSM_SEMANTIC_MODEL "';"
                          "DELETE FROM kv WHERE key = 'semantic:embedded_upto';",
                          NULL, NULL, NULL) == SQLITE_OK &&
             sqlite3_prepare_v2(x->db,
                                "INSERT INTO semantic_vocab(id, word, count, vec) VALUES (?1, ?2, ?3, ?4)",
                                -1, &dv, NULL) == SQLITE_OK &&
             sqlite3_prepare_v2(x->db,
                                "INSERT INTO memory_vec(memory_id, model, dim, vec, code, scale) "
                                "VALUES (?1, '" XKSM_SEMANTIC_MODEL "', ?2, ?3, ?4, ?5)",
                                -1, &ins, NULL) == SQLITE_OK;
    for (uint32_t w = 0; ok && w < c->v.n; ++w) {
        sqlite3_reset(dv);
        ok = sqlite3_bind_int64(dv, 1, w) == SQLITE_OK &&
             sqlite3_bind_text(dv, 2, c->v.arena + c->v.off[w], -1, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_bind_int64(dv, 3, (sqlite3_int64)c->v.count[w]) == SQLITE_OK &&
             sqlite3_bind_blob64(dv, 4, s->vec + (size_t)w * dim, dim * sizeof(float),
                                 SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_step(dv) == SQLITE_DONE;
    }
    size_t emb = 0;
    for (size_t m = 0; ok && m < c->nm; ++m) {
        if (!has[m])
            continue;
        float *row = mv + m * dim;
        xksm__normalize(row, dim);
        float scale = xksm__lattice_encode(row, dim, code);
        sqlite3_reset(ins);
        ok = sqlite3_bind_int64(ins, 1, c->mid[m]) == SQLITE_OK &&
             sqlite3_bind_int64(ins, 2, (sqlite3_int64)dim) == SQLITE_OK &&
             sqlite3_bind_blob64(ins, 3, row, dim * sizeof(float), SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_bind_blob64(ins, 4, code, dim, SQLITE_STATIC) == SQLITE_OK &&
             sqlite3_bind_double(ins, 5, (double)scale) == SQLITE_OK &&
             sqlite3_step(ins) == SQLITE_DONE;
        if (ok)
            ++emb;
    }
    uint64_t d64 = dim, nm64 = c->nm, vn64 = c->v.n, tot64 = c->kept_tokens;
    ok = ok && meta_put(x->db, "dim", &d64, sizeof d64) &&
         meta_put(x->db, "pc", s->pc, dim * sizeof(float)) &&
         meta_put(x->db, "params", params, 6 * sizeof(double)) &&
         meta_put(x->db, "memories", &nm64, sizeof nm64) &&
         meta_put(x->db, "vocab_count", &vn64, sizeof vn64) &&
         meta_put(x->db, "total_count", &tot64, sizeof tot64);
    sqlite3_finalize(dv);
    sqlite3_finalize(ins);
    free(code);
    if (ok)
        ok = sqlite3_exec(x->db, "COMMIT", NULL, NULL, NULL) == SQLITE_OK;
    if (!ok) {
        xksm_status rc = xksm__fail(x, XKSM_EIO, "semantic store: %s", sqlite3_errmsg(x->db));
        sqlite3_exec(x->db, "ROLLBACK", NULL, NULL, NULL);
        return rc;
    }
    *embedded_out = emb;
    return XKSM_OK;
}

xksm_status xksm_semantic_build(xksm *x, const xksm_semantic_opts *opts,
                                xksm_semantic_report *rep)
{
    if (!x)
        return XKSM_EINVAL;
    xksm_semantic_opts o = {0};
    if (opts)
        o = *opts;
    size_t dim = o.dim ? o.dim : 128, win = o.window ? o.window : 5;
    uint32_t minc = o.min_count ? o.min_count : 2;
    double cds = o.cds > 0 ? o.cds : 0.75, shift = o.shift > 1 ? log(o.shift) : 0.0;
    double sub_t = o.sub_t > 0 ? o.sub_t : 1e-4, sif_a = o.sif_a > 0 ? o.sif_a : 1e-3;
    int q = o.power_iters > 0 ? o.power_iters : 4;
    xksm_semantic_report r;
    memset(&r, 0, sizeof r);
    double t0 = xksm__now_s(), t = t0;

    sem_corpus c = {0};
    xksm_status rc = sem_collect_tokens(x, minc, &c);
    r.memories = c.nm;
    r.tokens = (size_t)c.ntok;
    r.vocab = c.v.n;
    r.t_tokens = xksm__now_s() - t;
    if (rc == XKSM_OK && (c.v.n <= dim + 16 || c.kept_tokens == 0))
        rc = xksm__fail(x, XKSM_EINVAL, "semantic: vocabulary %u too small for dim %zu", c.v.n, dim);

    xksm_csr A = {0}, At = {0};
    if (rc == XKSM_OK)
        rc = sem_build_ppmi(x, &c, win, sub_t, cds, shift, &A, &At, &r.pairs, &r.t_cooc, &r.t_ppmi);
    r.nnz = A.nnz;

    t = xksm__now_s();
    float *U = NULL, *Vr = NULL, *sig = NULL;
    if (rc == XKSM_OK) {
        U = malloc(sizeof *U * c.v.n * dim);
        Vr = malloc(sizeof *Vr * c.v.n * dim);
        sig = malloc(sizeof *sig * dim);
        if (!U || !Vr || !sig)
            rc = XKSM_ENOMEM;
        else {
            int done = 0;
#ifdef XKSM_HAVE_OPENCL
            if (o.gpu >= 1)
                done = xksm__ocl_rsvd(&A, &At, dim, 16, q, 0x5EED, U, sig, Vr, r.device,
                                      sizeof r.device);
#endif
            r.gpu_used = done;
            if (!done && o.gpu == 1)
                rc = xksm__fail(x, XKSM_EIO, "semantic: GPU required but unavailable");
            else if (!done &&
                     !xksm__rsvd(xksm__pool_embed(x), &A, &At, dim, 16, q, 0x5EED, U, sig, Vr))
                rc = xksm__fail(x, XKSM_EIO, "semantic: SVD failed (rank deficient matrix)");
        }
    }
    xksm__csr_free(&A);
    xksm__csr_free(&At);
    if (rc == XKSM_OK) {
        for (uint32_t w = 0; w < c.v.n; ++w) {
            float *uw = U + (size_t)w * dim;
            const float *vw = Vr + (size_t)w * dim;
            for (size_t d = 0; d < dim; ++d)
                uw[d] = (uw[d] + vw[d]) * sqrtf(sig[d]);
            xksm__normalize(uw, dim);
        }
    }
    free(Vr);
    free(sig);
    r.t_svd = xksm__now_s() - t;

    t = xksm__now_s();
    struct xksm_semantic *s = NULL;
    float *mv = NULL;
    uint8_t *has = NULL;
    if (rc == XKSM_OK) {
        s = calloc(1, sizeof *s);
        if (!s)
            rc = XKSM_ENOMEM;
    }
    if (rc == XKSM_OK) {
        s->dim = dim;
        s->vec = U;
        U = NULL;
        s->sif = malloc(sizeof *s->sif * c.v.n);
        s->pc = calloc(dim, sizeof *s->pc);
        if (!s->sif || !s->pc)
            rc = XKSM_ENOMEM;
    }
    if (rc == XKSM_OK)
        rc = sem_compute_mem_vecs(&c, s, sif_a, &mv, &has);
    r.t_embed = xksm__now_s() - t;

    t = xksm__now_s();
    if (rc == XKSM_OK) {
        double params[6] = {(double)win, (double)minc, cds, o.shift, sub_t, sif_a};
        rc = sem_persist_model(x, &c, s, mv, has, params, &r.embedded);
    }
    r.t_store = xksm__now_s() - t;
    free(mv);
    free(has);
    free(U);
    if (rc == XKSM_OK) {
        xksm__semantic_free(x);
        s->v = c.v;
        memset(&c.v, 0, sizeof c.v); /* ownership transferred to s */
        s->data_ver = xksm__data_version(x->db);
        s->built_memories = c.nm;
        s->pc_hash = xksm__fnv64(s->pc, dim * sizeof(float));
        x->sem = s;
        xksm__vector_epoch_bump(x);
    } else if (s) {
        free(s->vec);
        free(s->sif);
        free(s->pc);
        free(s);
    }
    sem_corpus_free(&c);
    r.t_total = xksm__now_s() - t0;
    if (rep)
        *rep = r;
    return rc;
}

/* ---- lightweight metadata snapshot (O(1) read for cold path and staleness check) ------ */
typedef struct sem_meta {
    size_t dim;
    float *pc;
    size_t pc_bytes;
    double sif_a;
    uint64_t memories;
    uint64_t vocab_count;
    uint64_t total_count;
} sem_meta;

static void sem_meta_free(sem_meta *m)
{
    free(m->pc);
    memset(m, 0, sizeof *m);
}

static xksm_status read_sem_meta(xksm *x, sem_meta *m)
{
    memset(m, 0, sizeof *m);
    m->sif_a = 1e-3;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(x->db, "SELECT key, value FROM semantic_meta", -1, &st, NULL) !=
        SQLITE_OK)
        return xksm__fail(x, XKSM_EIO, "semantic load: %s", sqlite3_errmsg(x->db));
    xksm_status rc = XKSM_OK;
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        const char *k = (const char *)sqlite3_column_text(st, 0);
        const void *b = sqlite3_column_blob(st, 1);
        size_t n = (size_t)sqlite3_column_bytes(st, 1);
        if (!k || !b)
            continue;
        if (!strcmp(k, "dim") && n == sizeof(uint64_t)) {
            uint64_t d;
            memcpy(&d, b, sizeof d);
            m->dim = (size_t)d;
        } else if (!strcmp(k, "pc") && n > 0 && n % sizeof(float) == 0) {
            free(m->pc);
            m->pc = malloc(n);
            if (!m->pc) {
                rc = XKSM_ENOMEM;
                break;
            }
            memcpy(m->pc, b, n);
            m->pc_bytes = n;
        } else if (!strcmp(k, "params") && n == 6 * sizeof(double)) {
            double p[6];
            memcpy(p, b, sizeof p);
            m->sif_a = p[5];
        } else if (!strcmp(k, "memories") && n == sizeof(uint64_t)) {
            memcpy(&m->memories, b, sizeof m->memories);
        } else if (!strcmp(k, "vocab_count") && n == sizeof(uint64_t)) {
            memcpy(&m->vocab_count, b, sizeof m->vocab_count);
        } else if (!strcmp(k, "total_count") && n == sizeof(uint64_t)) {
            memcpy(&m->total_count, b, sizeof m->total_count);
        }
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "semantic load: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    if (rc != XKSM_OK) {
        sem_meta_free(m);
        return rc;
    }
    if (!m->dim || !m->pc || m->pc_bytes != m->dim * sizeof(float)) {
        sem_meta_free(m);
        return xksm__fail(x, XKSM_ENOTFOUND, "no semantic model built");
    }
    return XKSM_OK;
}

/* Ensure vocab_count and total_count are known for pre-0.4.0 stores; caches best-effort. */
static xksm_status ensure_meta_counts(xksm *x, sem_meta *m)
{
    if (m->vocab_count > 0 && m->total_count > 0)
        return XKSM_OK;
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(x->db,
                           "SELECT count(*), coalesce(sum(count), 0) FROM semantic_vocab", -1, &st,
                           NULL) != SQLITE_OK)
        return xksm__fail(x, XKSM_EIO, "semantic counts: %s", sqlite3_errmsg(x->db));
    int step = sqlite3_step(st);
    xksm_status rc = XKSM_OK;
    if (step == SQLITE_ROW) {
        m->vocab_count = (uint64_t)sqlite3_column_int64(st, 0);
        m->total_count = (uint64_t)sqlite3_column_int64(st, 1);
    } else if (step != SQLITE_DONE) {
        rc = xksm__fail(x, XKSM_EIO, "semantic counts: %s", sqlite3_errmsg(x->db));
    }
    sqlite3_finalize(st);
    if (rc != XKSM_OK)
        return rc;
    if (m->vocab_count == 0 || m->total_count == 0)
        return xksm__fail(x, XKSM_ENOTFOUND, "semantic model is empty");
    /* Best-effort persist into semantic_meta so subsequent cold calls are O(1). */
    (void)meta_put(x->db, "vocab_count", &m->vocab_count, sizeof m->vocab_count);
    (void)meta_put(x->db, "total_count", &m->total_count, sizeof m->total_count);
    return XKSM_OK;
}

/* Check if x->sem is still fresh against cross-process rebuilds via PRAGMA data_version. */
static int sem_is_fresh(xksm *x)
{
    if (!x->sem)
        return 0;
    int64_t dv = xksm__data_version(x->db);
    if (dv >= 0 && dv == x->sem->data_ver)
        return 1;
    sem_meta m;
    if (read_sem_meta(x, &m) != XKSM_OK) {
        xksm__semantic_free(x);
        return 0;
    }
    uint64_t ph = xksm__fnv64(m.pc, m.pc_bytes);
    int same = m.dim == x->sem->dim && m.memories == x->sem->built_memories &&
               ph == x->sem->pc_hash;
    sem_meta_free(&m);
    if (same) {
        x->sem->data_ver = dv;
        return 1;
    }
    xksm__semantic_free(x);
    return 0;
}

/* load the full persisted model into x->sem (for bulk updates or first-ever .ptgt build) */
static xksm_status load_model(xksm *x)
{
    if (sem_is_fresh(x))
        return XKSM_OK;
    sem_meta m;
    xksm_status rc = read_sem_meta(x, &m);
    if (rc != XKSM_OK)
        return rc;
    struct xksm_semantic *s = calloc(1, sizeof *s);
    if (!s) {
        sem_meta_free(&m);
        return XKSM_ENOMEM;
    }
    s->dim = m.dim;
    s->pc = m.pc;
    m.pc = NULL;
    s->built_memories = m.memories;
    s->pc_hash = xksm__fnv64(s->pc, s->dim * sizeof(float));
    s->data_ver = xksm__data_version(x->db);

    uint64_t total = 0, cap = 0;
    if (m.vocab_count > 0 && m.vocab_count <= (1u << 26)) {
        uint32_t vn = (uint32_t)m.vocab_count;
        if (!vocab_reserve(&s->v, vn, (size_t)vn * 10u)) {
            rc = XKSM_ENOMEM;
        } else {
            s->vec = malloc(sizeof *s->vec * (size_t)vn * s->dim);
            if (!s->vec)
                rc = XKSM_ENOMEM;
            else
                cap = vn;
        }
    }
    sqlite3_stmt *st = NULL;
    if (rc == XKSM_OK &&
        sqlite3_prepare_v2(x->db, "SELECT id, word, count, vec FROM semantic_vocab ORDER BY id",
                           -1, &st, NULL) != SQLITE_OK)
        rc = xksm__fail(x, XKSM_EIO, "semantic load: %s", sqlite3_errmsg(x->db));
    int step = SQLITE_DONE;
    while (rc == XKSM_OK && (step = sqlite3_step(st)) == SQLITE_ROW) {
        const char *w = (const char *)sqlite3_column_text(st, 1);
        const void *vb = sqlite3_column_blob(st, 3);
        size_t vn = (size_t)sqlite3_column_bytes(st, 3);
        if (!w || !vb || vn != s->dim * sizeof(float))
            continue;
        uint32_t id = vocab_find(&s->v, w, strlen(w), 1);
        if (id == UINT32_MAX) {
            rc = XKSM_ENOMEM;
            break;
        }
        s->v.count[id] = (uint64_t)sqlite3_column_int64(st, 2);
        total += s->v.count[id];
        if (id >= cap) {
            uint64_t nc = cap ? 2 * cap : 4096;
            while (id >= nc)
                nc *= 2;
            float *nv = realloc(s->vec, sizeof *nv * (size_t)nc * s->dim);
            if (!nv) {
                rc = XKSM_ENOMEM;
                break;
            }
            s->vec = nv;
            cap = nc;
        }
        memcpy(s->vec + (size_t)id * s->dim, vb, s->dim * sizeof(float));
    }
    if (rc == XKSM_OK && st && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "semantic load: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);
    if (rc == XKSM_OK && s->v.n && total > 0) {
        s->sif = malloc(sizeof *s->sif * s->v.n);
        if (!s->sif)
            rc = XKSM_ENOMEM;
        for (uint32_t w = 0; s->sif && w < s->v.n; ++w)
            s->sif[w] = (float)(m.sif_a / (m.sif_a + (double)s->v.count[w] / (double)total));
    }
    if (rc != XKSM_OK || !s->v.n || total == 0) {
        vocab_free(&s->v);
        free(s->vec);
        free(s->sif);
        free(s->pc);
        free(s);
        return rc != XKSM_OK ? rc : xksm__fail(x, XKSM_ENOTFOUND, "semantic model is empty");
    }
    x->sem = s;
    return XKSM_OK;
}

/* O(1) dim query without loading full vocabulary when x->sem is NULL. */
size_t xksm_semantic_dim(xksm *x)
{
    if (!x)
        return 0;
    if (sem_is_fresh(x))
        return x->sem->dim;
    sem_meta m;
    if (read_sem_meta(x, &m) != XKSM_OK)
        return 0;
    size_t dim = m.dim;
    sem_meta_free(&m);
    sqlite3_stmt *st = NULL;
    int has_any = sqlite3_prepare_v2(x->db, "SELECT 1 FROM semantic_vocab LIMIT 1", -1, &st, NULL) ==
                      SQLITE_OK &&
                  sqlite3_step(st) == SQLITE_ROW;
    sqlite3_finalize(st);
    return has_any ? dim : 0;
}

/* ---- query token deduplication -------------------------------------------------------- */
typedef struct qtok {
    char tok[MAXTOK];
    size_t len;
    size_t occ;
} qtok;

static size_t collect_unique_qtoks(const char *text, size_t len, qtok **out_qt,
                                     size_t **out_seq, size_t *out_nseq)
{
    size_t n = 0, cap = 0, nseq = 0, scap = 0, pos = 0, tl;
    qtok *qt = NULL;
    size_t *seq = NULL;
    char tok[MAXTOK];
    while ((tl = next_token(text, len, &pos, tok)) > 0) {
        size_t idx = n;
        for (size_t i = 0; i < n; ++i)
            if (qt[i].len == tl && !memcmp(qt[i].tok, tok, tl)) {
                qt[i].occ++;
                idx = i;
                break;
            }
        if (idx == n) {
            if (n == cap) {
                size_t nc = cap ? 2 * cap : 32;
                qtok *nq = realloc(qt, nc * sizeof *nq);
                if (!nq) {
                    free(qt);
                    free(seq);
                    *out_qt = NULL;
                    if (out_seq)
                        *out_seq = NULL;
                    return (size_t)-1;
                }
                qt = nq;
                cap = nc;
            }
            memcpy(qt[n].tok, tok, tl);
            qt[n].tok[tl] = 0;
            qt[n].len = tl;
            qt[n].occ = 1;
            ++n;
        }
        if (out_seq) {
            if (nseq == scap) {
                size_t nc = scap ? 2 * scap : 64;
                size_t *ns = realloc(seq, nc * sizeof *ns);
                if (!ns) {
                    free(qt);
                    free(seq);
                    *out_qt = NULL;
                    *out_seq = NULL;
                    return (size_t)-1;
                }
                seq = ns;
                scap = nc;
            }
            seq[nseq++] = idx;
        }
    }
    *out_qt = qt;
    if (out_seq)
        *out_seq = seq;
    if (out_nseq)
        *out_nseq = nseq;
    return n;
}

/* Cold single-query plain embed via UNIQUE index on semantic_vocab(word).
 * Fetches each unique word once, accumulates in exact original token order for bit-parity. */
static xksm_status cold_embed_plain(xksm *x, const char *text, size_t len, float *out, size_t dim)
{
    sem_meta m;
    xksm_status rc = read_sem_meta(x, &m);
    if (rc != XKSM_OK)
        return rc;
    if (dim != m.dim) {
        size_t md = m.dim;
        sem_meta_free(&m);
        return xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, md);
    }
    rc = ensure_meta_counts(x, &m);
    if (rc != XKSM_OK) {
        sem_meta_free(&m);
        return rc;
    }
    qtok *qt = NULL;
    size_t *seq = NULL, nseq = 0;
    size_t nq = collect_unique_qtoks(text, len, &qt, &seq, &nseq);
    if (nq == (size_t)-1) {
        sem_meta_free(&m);
        return XKSM_ENOMEM;
    }
    uint8_t *found = calloc(nq ? nq : 1, 1);
    float *sifs = calloc(nq ? nq : 1, sizeof *sifs);
    float *vecs = malloc((nq ? nq : 1) * dim * sizeof *vecs);
    sqlite3_stmt *st = NULL;
    if (!found || !sifs || !vecs) {
        rc = XKSM_ENOMEM;
    } else if (sqlite3_prepare_v2(x->db, "SELECT count, vec FROM semantic_vocab WHERE word = ?1",
                                  -1, &st, NULL) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "semantic lookup: %s", sqlite3_errmsg(x->db));
    }
    for (size_t i = 0; rc == XKSM_OK && i < nq; ++i) {
        sqlite3_reset(st);
        sqlite3_bind_text(st, 1, qt[i].tok, (int)qt[i].len, SQLITE_STATIC);
        int step = sqlite3_step(st);
        if (step == SQLITE_ROW) {
            uint64_t cnt = (uint64_t)sqlite3_column_int64(st, 0);
            const float *wv = (const float *)sqlite3_column_blob(st, 1);
            size_t vn = (size_t)sqlite3_column_bytes(st, 1);
            if (!wv || vn != dim * sizeof(float))
                continue;
            found[i] = 1;
            sifs[i] = (float)(m.sif_a / (m.sif_a + (double)cnt / (double)m.total_count));
            memcpy(vecs + i * dim, wv, dim * sizeof(float));
        } else if (step != SQLITE_DONE) {
            rc = xksm__fail(x, XKSM_EIO, "semantic lookup: %s", sqlite3_errmsg(x->db));
            break;
        }
    }
    sqlite3_finalize(st);
    memset(out, 0, sizeof(float) * dim);
    size_t known = 0;
    for (size_t si = 0; rc == XKSM_OK && si < nseq; ++si) {
        size_t qi = seq[si];
        if (!found[qi])
            continue;
        const float *wv = vecs + qi * dim;
        for (size_t d = 0; d < dim; ++d)
            out[d] += sifs[qi] * wv[d];
        ++known;
    }
    free(found);
    free(sifs);
    free(vecs);
    free(seq);
    free(qt);
    if (rc == XKSM_OK && !known)
        rc = xksm__fail(x, XKSM_EINVAL, "no known word in the text");
    if (rc == XKSM_OK) {
        double dot = 0;
        for (size_t d = 0; d < dim; ++d) {
            out[d] /= (float)known;
            dot += (double)out[d] * m.pc[d];
        }
        for (size_t d = 0; d < dim; ++d)
            out[d] -= (float)dot * m.pc[d];
    }
    sem_meta_free(&m);
    return rc;
}

xksm_status xksm_semantic_embed(xksm *x, const char *text, size_t len, float *out, size_t dim)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    if (!sem_is_fresh(x))
        return cold_embed_plain(x, text, len, out, dim);
    if (dim != x->sem->dim)
        return xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, x->sem->dim);
    if (!embed_text(x->sem, &x->sem->v, text, len, out))
        return xksm__fail(x, XKSM_EINVAL, "no known word in the text");
    return XKSM_OK;
}

xksm_status xksm_semantic_port_load(xksm *x, const char *path)
{
    if (!x || !path)
        return XKSM_EINVAL;
    xksm_port *p = xksm__port_open(path);
    if (!p)
        return xksm__fail(x, XKSM_EIO, "port %s: not a readable XKSMPRT1 file", path);
    xksm__port_close(x->port);
    x->port = p;
    if (x->sem) /* targets depend on the port: rebuild on next use */
        targets_free(x->sem);
    return XKSM_OK;
}

/* ---- target snapshot <store>.ptgt ------------------------------------------------------
 * header 256 B: "XKSMPTG1", u32 port dim, u32 16, u64 port size, i64 port mtime ns,
 * u64 port keys, u64 vocabulary size, u64 memories the table was built from, u64 n[16];
 * then per bucket: tid u32[n], tpid u32[n], scale f32[n], pad 64, code i8[n x dim], pad 64. */
enum { TGT_HEADER = 256 };

static int tgt_path(xksm *x, char *out, size_t cap)
{
    const char *f = sqlite3_db_filename(x->db, "main");
    if (!f || !*f || getenv("XKSM_NO_VIDX"))
        return 0;
    int n = snprintf(out, cap, "%s.ptgt", f);
    return n > 0 && (size_t)n < cap;
}

/* the identity a snapshot must match: port file, port shape, word table */
static void tgt_ident_raw(const xksm_port *port, uint64_t vocab_n, uint64_t built_mem,
                          uint64_t id[6])
{
    int64_t mt;
    xksm__port_ident(port, &id[0], &mt);
    id[1] = (uint64_t)mt;
    id[2] = xksm__port_size(port);
    id[3] = xksm__port_dim(port);
    id[4] = vocab_n;
    id[5] = built_mem;
}

static size_t tgt_layout(const size_t n[16], size_t pd, size_t off[16])
{
    size_t o = TGT_HEADER;
    for (int b = 0; b < 16; ++b) {
        off[b] = o;
        o = xksm__up64(o + n[b] * (2 * sizeof(uint32_t) + sizeof(float)));
        o = xksm__up64(o + n[b] * pd);
    }
    return o;
}

/* Map .ptgt and validate every tid/tpid bound against vocab_n and port_size. */
static int tgt_map_raw(xksm *x, uint64_t vocab_n, uint64_t built_mem, struct tgt tg[16],
                       void **tmap_out, size_t *tmap_len_out)
{
    char path[4096];
    if (!tgt_path(x, path, sizeof path))
        return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    struct stat st;
    void *m = MAP_FAILED;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= TGT_HEADER)
        m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED)
        return 0;
    const uint8_t *h = m;
    uint64_t want[6], have[6], cnt[16];
    uint32_t pd32, nb;
    tgt_ident_raw(x->port, vocab_n, built_mem, want);
    memcpy(&pd32, h + 8, 4);
    memcpy(&nb, h + 12, 4);
    memcpy(have, h + 16, sizeof have);
    memcpy(cnt, h + 64, sizeof cnt);
    size_t n[16], off[16], pd = xksm__port_dim(x->port), psize = xksm__port_size(x->port);
    int ok = !memcmp(h, "XKSMPTG1", 8) && pd32 == pd && nb == 16 && !memcmp(have, want, sizeof want);
    for (int b = 0; ok && b < 16; ++b) {
        ok = cnt[b] <= vocab_n;
        n[b] = (size_t)cnt[b];
    }
    if (!ok || tgt_layout(n, pd, off) != (size_t)st.st_size) {
        munmap(m, (size_t)st.st_size);
        return 0;
    }
    for (int b = 0; b < 16; ++b) {
        uint8_t *p = (uint8_t *)m + off[b];
        tg[b].n = n[b];
        tg[b].tid = (uint32_t *)(void *)p;
        tg[b].tpid = (uint32_t *)(void *)(p + n[b] * sizeof(uint32_t));
        tg[b].scale = (float *)(void *)(p + 2 * n[b] * sizeof(uint32_t));
        tg[b].code =
            (int8_t *)(p + xksm__up64(off[b] + n[b] * (2 * sizeof(uint32_t) + sizeof(float))) -
                       off[b]);
        /* Validate every tid and tpid bound to prevent OOB reads on corrupt snapshots. */
        for (size_t i = 0; i < n[b]; ++i) {
            if ((uint64_t)tg[b].tid[i] >= vocab_n || (size_t)tg[b].tpid[i] >= psize) {
                memset(tg, 0, sizeof(struct tgt) * 16);
                munmap(m, (size_t)st.st_size);
                return 0;
            }
        }
    }
    *tmap_out = m;
    *tmap_len_out = (size_t)st.st_size;
    return 1;
}

static void tgt_write(xksm *x, const struct xksm_semantic *s)
{
    char path[4096], tmp[4200];
    if (!tgt_path(x, path, sizeof path))
        return;
    int fd = xksm__open_temp(path, tmp, sizeof tmp);
    if (fd < 0)
        return;
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        unlink(tmp);
        return;
    }
    size_t n[16], off[16], pd = xksm__port_dim(x->port);
    uint8_t h[TGT_HEADER] = {0};
    uint64_t id[6], cnt[16];
    uint32_t pd32 = (uint32_t)pd, nb = 16;
    tgt_ident_raw(x->port, s->v.n, xksm_semantic_built_memories(x), id);
    for (int b = 0; b < 16; ++b)
        cnt[b] = n[b] = s->tg[b].n;
    size_t total = tgt_layout(n, pd, off);
    memcpy(h, "XKSMPTG1", 8);
    memcpy(h + 8, &pd32, 4);
    memcpy(h + 12, &nb, 4);
    memcpy(h + 16, id, sizeof id);
    memcpy(h + 64, cnt, sizeof cnt);
    int ok = fwrite(h, 1, TGT_HEADER, f) == TGT_HEADER;
    for (int b = 0; ok && b < 16; ++b) {
        const struct tgt *t = &s->tg[b];
        if (t->n == 0)
            continue; /* guard nonnull pointers for empty buckets (UBSan) */
        size_t code_off = xksm__up64(off[b] + n[b] * (2 * sizeof(uint32_t) + sizeof(float)));
        ok = fseeko(f, (off_t)off[b], SEEK_SET) == 0 &&
             fwrite(t->tid, sizeof *t->tid, t->n, f) == t->n &&
             fwrite(t->tpid, sizeof *t->tpid, t->n, f) == t->n &&
             fwrite(t->scale, sizeof *t->scale, t->n, f) == t->n &&
             fseeko(f, (off_t)code_off, SEEK_SET) == 0 && fwrite(t->code, pd, t->n, f) == t->n;
    }
    /* extend to the exact layout size (trailing padding) */
    ok = ok && fseeko(f, (off_t)total - 1, SEEK_SET) == 0 && fputc(0, f) != EOF &&
         ftello(f) == (off_t)total;
    ok = fclose(f) == 0 && ok;
    if (ok)
        ok = rename(tmp, path) == 0;
    if (!ok)
        unlink(tmp);
}

/* per bucket: the store words that have a port vector, as lattice codes (expansion
 * targets); mapped from the snapshot when it matches, else built and written */
static xksm_status build_targets(xksm *x)
{
    struct xksm_semantic *s = x->sem;
    if (s->targets)
        return XKSM_OK;
    if (tgt_map_raw(x, s->v.n, xksm_semantic_built_memories(x), s->tg, &s->tmap, &s->tmap_len)) {
        s->targets = 1;
        return XKSM_OK;
    }
    size_t pd = xksm__port_dim(x->port), cap[16] = {0};
    for (uint32_t w = 0; w < s->v.n; ++w) {
        const char *word = s->v.arena + s->v.off[w];
        size_t n = strlen(word);
        if (xksm__port_stop(word, n))
            continue;
        int64_t pi = xksm__port_find(x->port, word, n);
        if (pi < 0)
            continue;
        int b = xksm__port_bucket(x->port, (size_t)pi) & 15;
        struct tgt *t = &s->tg[b];
        if (t->n == cap[b]) {
            cap[b] = cap[b] ? 2 * cap[b] : 1024;
            uint32_t *a = realloc(t->tid, sizeof *a * cap[b]);
            if (a)
                t->tid = a;
            uint32_t *c = realloc(t->tpid, sizeof *c * cap[b]);
            if (c)
                t->tpid = c;
            float *sc = realloc(t->scale, sizeof *sc * cap[b]);
            if (sc)
                t->scale = sc;
            int8_t *cd = realloc(t->code, pd * cap[b]);
            if (cd)
                t->code = cd;
            if (!a || !c || !sc || !cd) {
                targets_free(s);
                return XKSM_ENOMEM;
            }
        }
        t->tid[t->n] = w;
        t->tpid[t->n] = (uint32_t)pi;
        t->scale[t->n] = xksm__lattice_encode(xksm__port_vec(x->port, (size_t)pi), pd,
                                              t->code + t->n * pd);
        t->n++;
    }
    s->targets = 1;
    tgt_write(x, s);
    return XKSM_OK;
}

typedef struct thit {
    float score;
    uint32_t i; /* index within the bucket */
} thit;

static int thit_desc(const void *a, const void *b)
{
    const thit *p = a, *q = b;
    if (p->score != q->score)
        return p->score < q->score ? 1 : -1;
    return p->i < q->i ? -1 : p->i > q->i;
}

/* the port recorded in the store (semantic_meta key port), loaded on first use */
static xksm_status ensure_port(xksm *x)
{
    sqlite3_stmt *st = NULL;
    char path[4096] = {0};
    if (sqlite3_prepare_v2(x->db, "SELECT value FROM semantic_meta WHERE key = 'port'", -1, &st,
                           NULL) != SQLITE_OK)
        return xksm__fail(x, XKSM_EIO, "port lookup: %s", sqlite3_errmsg(x->db));
    int step = sqlite3_step(st);
    if (step == SQLITE_ROW) {
        const void *b = sqlite3_column_blob(st, 0);
        size_t n = (size_t)sqlite3_column_bytes(st, 0);
        if (b && n < sizeof path)
            memcpy(path, b, n);
    } else if (step != SQLITE_DONE) {
        sqlite3_finalize(st);
        return xksm__fail(x, XKSM_EIO, "port lookup: %s", sqlite3_errmsg(x->db));
    }
    sqlite3_finalize(st);
    if (!path[0])
        return XKSM_OK; /* none recorded */
    return xksm_semantic_port_load(x, path);
}

/* Cold single-query expanded embed: uses semantic_meta + mapped .ptgt + point lookups on
 * semantic_vocab(word) and semantic_vocab(id). Returns 1 if handled, 0 if .ptgt needs build. */
static int try_cold_embed_expanded(xksm *x, const char *text, size_t len,
                                   const xksm_expand_opts *opts, float *out, size_t dim,
                                   size_t *expanded, xksm_status *rc_out)
{
    sem_meta m;
    xksm_status rc = read_sem_meta(x, &m);
    if (rc != XKSM_OK) {
        *rc_out = rc;
        return 1;
    }
    if (dim != m.dim) {
        size_t md = m.dim;
        sem_meta_free(&m);
        *rc_out = xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, md);
        return 1;
    }
    rc = ensure_meta_counts(x, &m);
    if (rc != XKSM_OK) {
        sem_meta_free(&m);
        *rc_out = rc;
        return 1;
    }
    if (!x->port && (rc = ensure_port(x)) != XKSM_OK) {
        sem_meta_free(&m);
        *rc_out = rc;
        return 1;
    }
    if (!x->port) {
        sem_meta_free(&m);
        *rc_out = xksm__fail(x, XKSM_ENOTFOUND, "no semantic port loaded");
        return 1;
    }

    struct tgt tg[16];
    memset(tg, 0, sizeof tg);
    void *tmap = NULL;
    size_t tmap_len = 0;
    if (!tgt_map_raw(x, m.vocab_count, m.memories, tg, &tmap, &tmap_len)) {
        sem_meta_free(&m);
        return 0; /* .ptgt missing or stale: fall back once to full load + build_targets */
    }

    xksm_expand_opts o = {0};
    if (opts)
        o = *opts;
    size_t k = o.k ? o.k : 5;
    float min_cos = o.min_cos > 0 ? o.min_cos : 0.6f, alpha = o.alpha > 0 ? o.alpha : 0.5f;
    if (k > 64)
        k = 64;

    qtok *qt = NULL;
    size_t nq = collect_unique_qtoks(text, len, &qt, NULL, NULL);
    if (nq == (size_t)-1) {
        munmap(tmap, tmap_len);
        sem_meta_free(&m);
        *rc_out = XKSM_ENOMEM;
        return 1;
    }

    size_t pd = xksm__port_dim(x->port);
    int8_t *qcode = malloc(pd);
    sqlite3_stmt *st_w = NULL, *st_id = NULL;
    if (!qcode) {
        rc = XKSM_ENOMEM;
    } else if (sqlite3_prepare_v2(x->db,
                                  "SELECT id, count, vec FROM semantic_vocab WHERE word = ?1", -1,
                                  &st_w, NULL) != SQLITE_OK ||
               sqlite3_prepare_v2(x->db, "SELECT count, vec FROM semantic_vocab WHERE id = ?1", -1,
                                  &st_id, NULL) != SQLITE_OK) {
        rc = xksm__fail(x, XKSM_EIO, "semantic lookup: %s", sqlite3_errmsg(x->db));
    }

    size_t known = 0, added = 0;
    memset(out, 0, sizeof(float) * dim);
    if (rc == XKSM_OK) {
        xksm_vbackend be = xksm__vbackend_cpu(xksm__pool(x));
        enum { RCAND = 256 };
        xksm_hit cand[RCAND];
        thit hit[RCAND];
        int dbg = getenv("XKSM_EXP_DEBUG") != NULL;

        for (size_t qi = 0; qi < nq && rc == XKSM_OK; ++qi) {
            uint32_t wid = UINT32_MAX;
            sqlite3_reset(st_w);
            sqlite3_bind_text(st_w, 1, qt[qi].tok, (int)qt[qi].len, SQLITE_STATIC);
            int step = sqlite3_step(st_w);
            if (step == SQLITE_ROW) {
                wid = (uint32_t)sqlite3_column_int64(st_w, 0);
                uint64_t cnt = (uint64_t)sqlite3_column_int64(st_w, 1);
                const float *wv = (const float *)sqlite3_column_blob(st_w, 2);
                size_t vn = (size_t)sqlite3_column_bytes(st_w, 2);
                if (wv && vn == dim * sizeof(float)) {
                    float sif = (float)(m.sif_a / (m.sif_a + (double)cnt / (double)m.total_count));
                    for (size_t occ = 0; occ < qt[qi].occ; ++occ) {
                        for (size_t d = 0; d < dim; ++d)
                            out[d] += sif * wv[d];
                        ++known;
                    }
                } else {
                    wid = UINT32_MAX;
                }
            } else if (step != SQLITE_DONE) {
                rc = xksm__fail(x, XKSM_EIO, "semantic lookup: %s", sqlite3_errmsg(x->db));
                break;
            }

            if (xksm__port_stop(qt[qi].tok, qt[qi].len) || (wid != UINT32_MAX && o.unknown_only))
                continue;
            int64_t pi = xksm__port_find(x->port, qt[qi].tok, qt[qi].len);
            if (pi < 0)
                continue;
            int b = xksm__port_bucket(x->port, (size_t)pi) & 15;
            const struct tgt *tb = &tg[b];
            if (!tb->n)
                continue;
            const float *qv = xksm__port_vec(x->port, (size_t)pi);
            (void)xksm__lattice_encode(qv, pd, qcode);
            size_t R = RCAND < tb->n ? RCAND : tb->n;
            size_t nc = be.topk_i8(be.ctx, tb->code, tb->scale, tb->n, pd, qcode, R, cand);
            size_t nh = 0;
            for (size_t c = 0; c < nc; ++c)
                hit[nh++] = (thit){xksm__dot_f32(xksm__port_vec(x->port, tb->tpid[cand[c].index]),
                                                 qv, pd),
                                   cand[c].index};
            qsort(hit, nh, sizeof *hit, thit_desc);

            size_t taken = 0;
            for (size_t h = 0; h < nh && taken < k; ++h) {
                if (hit[h].score < min_cos)
                    break;
                uint32_t t = tb->tid[hit[h].i];
                if (t == wid)
                    continue;
                sqlite3_reset(st_id);
                sqlite3_bind_int64(st_id, 1, (sqlite3_int64)t);
                int tstep = sqlite3_step(st_id);
                if (tstep == SQLITE_ROW) {
                    uint64_t tcnt = (uint64_t)sqlite3_column_int64(st_id, 0);
                    const float *tv = (const float *)sqlite3_column_blob(st_id, 1);
                    size_t tvn = (size_t)sqlite3_column_bytes(st_id, 1);
                    if (!tv || tvn != dim * sizeof(float))
                        continue;
                    if (dbg)
                        fprintf(stderr, "expand %.*s -> id=%u (%.3f)\n", (int)qt[qi].len,
                                qt[qi].tok, t, (double)hit[h].score);
                    float tsif = (float)(m.sif_a / (m.sif_a + (double)tcnt / (double)m.total_count));
                    float coeff = alpha * hit[h].score * tsif;
                    for (size_t occ = 0; occ < qt[qi].occ; ++occ)
                        for (size_t d = 0; d < dim; ++d)
                            out[d] += coeff * tv[d];
                    ++taken;
                } else if (tstep != SQLITE_DONE) {
                    rc = xksm__fail(x, XKSM_EIO, "semantic id lookup: %s", sqlite3_errmsg(x->db));
                    break;
                }
            }
            added += taken * qt[qi].occ;
        }
    }

    sqlite3_finalize(st_w);
    sqlite3_finalize(st_id);
    free(qcode);
    free(qt);
    munmap(tmap, tmap_len);

    if (rc == XKSM_OK && !known && !added)
        rc = xksm__fail(x, XKSM_EINVAL, "no known or related word in the text");
    if (rc == XKSM_OK) {
        double dot = 0;
        for (size_t d = 0; d < dim; ++d) {
            out[d] /= (float)(known ? known : 1);
            dot += (double)out[d] * m.pc[d];
        }
        for (size_t d = 0; d < dim; ++d)
            out[d] -= (float)dot * m.pc[d];
        if (expanded)
            *expanded = added;
    }
    sem_meta_free(&m);
    *rc_out = rc;
    return 1;
}

xksm_status xksm_semantic_embed_expanded(xksm *x, const char *text, size_t len,
                                         const xksm_expand_opts *opts, float *out, size_t dim,
                                         size_t *expanded)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    if (expanded)
        *expanded = 0;
    /* Cold single-query fast path: avoid scanning 105k vocab rows when x->sem is not loaded. */
    if (!sem_is_fresh(x)) {
        xksm_status cold_rc = XKSM_OK;
        if (try_cold_embed_expanded(x, text, len, opts, out, dim, expanded, &cold_rc))
            return cold_rc;
    }
    xksm_status rc = load_model(x);
    if (rc != XKSM_OK)
        return rc;
    struct xksm_semantic *s = x->sem;
    if (dim != s->dim)
        return xksm__fail(x, XKSM_EINVAL, "embed dim %zu, model has %zu", dim, s->dim);
    if (!x->port && (rc = ensure_port(x)) != XKSM_OK)
        return rc;
    if (!x->port)
        return xksm__fail(x, XKSM_ENOTFOUND, "no semantic port loaded");
    if ((rc = build_targets(x)) != XKSM_OK)
        return rc;
    xksm_expand_opts o = {0};
    if (opts)
        o = *opts;
    size_t k = o.k ? o.k : 5;
    float min_cos = o.min_cos > 0 ? o.min_cos : 0.6f, alpha = o.alpha > 0 ? o.alpha : 0.5f;
    if (k > 64)
        k = 64;
    qtok *qt = NULL;
    size_t nq = collect_unique_qtoks(text, len, &qt, NULL, NULL);
    if (nq == (size_t)-1)
        return XKSM_ENOMEM;
    size_t pd = xksm__port_dim(x->port);
    xksm_vbackend be = xksm__vbackend_cpu(xksm__pool(x));
    enum { RCAND = 256 };
    xksm_hit cand[RCAND];
    thit hit[RCAND];
    int8_t *qcode = malloc(pd);
    if (!qcode) {
        free(qt);
        return XKSM_ENOMEM;
    }
    int dbg = getenv("XKSM_EXP_DEBUG") != NULL;
    size_t known = 0, added = 0;
    memset(out, 0, sizeof(float) * dim);
    for (size_t qi = 0; qi < nq; ++qi) {
        uint32_t w = vocab_find(&s->v, qt[qi].tok, qt[qi].len, 0);
        if (w != UINT32_MAX) { /* typed word: full SIF weight */
            const float *wv = s->vec + (size_t)w * dim;
            for (size_t occ = 0; occ < qt[qi].occ; ++occ) {
                for (size_t d = 0; d < dim; ++d)
                    out[d] += s->sif[w] * wv[d];
                ++known;
            }
        }
        if (xksm__port_stop(qt[qi].tok, qt[qi].len) || (w != UINT32_MAX && o.unknown_only))
            continue;
        int64_t pi = xksm__port_find(x->port, qt[qi].tok, qt[qi].len);
        if (pi < 0)
            continue;
        int b = xksm__port_bucket(x->port, (size_t)pi) & 15;
        const struct tgt *tg = &s->tg[b];
        if (!tg->n)
            continue;
        /* lattice candidates, then exact cosines on the port vectors (read in place) */
        const float *qv = xksm__port_vec(x->port, (size_t)pi);
        (void)xksm__lattice_encode(qv, pd, qcode);
        size_t R = RCAND < tg->n ? RCAND : tg->n;
        size_t nc = be.topk_i8(be.ctx, tg->code, tg->scale, tg->n, pd, qcode, R, cand);
        size_t nh = 0;
        for (size_t c = 0; c < nc; ++c)
            hit[nh++] = (thit){xksm__dot_f32(xksm__port_vec(x->port, tg->tpid[cand[c].index]), qv, pd),
                               cand[c].index};
        qsort(hit, nh, sizeof *hit, thit_desc);
        size_t taken = 0;
        for (size_t h = 0; h < nh && taken < k; ++h) {
            if (hit[h].score < min_cos)
                break;
            uint32_t t = tg->tid[hit[h].i];
            if (t == w)
                continue; /* the word itself */
            if (dbg)
                fprintf(stderr, "expand %.*s -> %s (%.3f)\n", (int)qt[qi].len, qt[qi].tok,
                        s->v.arena + s->v.off[t], (double)hit[h].score);
            const float *tv = s->vec + (size_t)t * dim;
            float c = alpha * hit[h].score * s->sif[t];
            for (size_t occ = 0; occ < qt[qi].occ; ++occ)
                for (size_t d = 0; d < dim; ++d)
                    out[d] += c * tv[d];
            ++taken;
        }
        added += taken * qt[qi].occ;
    }
    free(qcode);
    free(qt);
    if (!known && !added)
        return xksm__fail(x, XKSM_EINVAL, "no known or related word in the text");
    double dot = 0;
    for (size_t d = 0; d < dim; ++d) {
        out[d] /= (float)(known ? known : 1);
        dot += (double)out[d] * s->pc[d];
    }
    for (size_t d = 0; d < dim; ++d)
        out[d] -= (float)dot * s->pc[d];
    if (expanded)
        *expanded = added;
    return XKSM_OK;
}

xksm_status xksm_semantic_port_set(xksm *x, const char *path)
{
    if (!x || !path || strlen(path) >= 4096)
        return XKSM_EINVAL;
    xksm_status rc = xksm_semantic_port_load(x, path);
    if (rc != XKSM_OK)
        return rc;
    if (!meta_put(x->db, "port", path, strlen(path)))
        return xksm__fail(x, XKSM_EIO, "port record: %s", sqlite3_errmsg(x->db));
    return XKSM_OK;
}

/* vector branch of recall: O(1) dim check, cold point-lookup embed + port expansion, lattice scan */
typedef struct recall_ctx {
    const char *text;
    const xksm_expand_opts *xo;
} recall_ctx;

static xksm_status recall_vector_side(xksm *x, void *ctx, const xksm_vector_opts *vo,
                                      xksm_search_result *out)
{
    recall_ctx *c = ctx;
    memset(out, 0, sizeof *out);
    size_t dim = xksm_semantic_dim(x);
    if (dim == 0)
        return XKSM_OK; /* no word-vector table yet: the lexical list alone */
    float *q = malloc(sizeof *q * dim);
    if (!q)
        return XKSM_ENOMEM;
    if (!x->port)
        (void)ensure_port(x); /* a recorded port that cannot be read: recall without it */
    xksm_status rc = x->port ? xksm_semantic_embed_expanded(x, c->text, strlen(c->text), c->xo, q,
                                                            dim, NULL)
                             : xksm_semantic_embed(x, c->text, strlen(c->text), q, dim);
    if (rc == XKSM_OK)
        rc = xksm_vector_search(x, XKSM_SEMANTIC_MODEL, q, dim, vo, out);
    else if (rc == XKSM_EINVAL) /* no known or related word: the lexical list alone */
        rc = XKSM_OK;
    free(q);
    return rc;
}

xksm_status xksm_semantic_recall(xksm *x, const char *text, const xksm_expand_opts *xo,
                                 const xksm_hybrid_opts *ho, xksm_hybrid_result *out)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    recall_ctx c = {text, xo};
    return xksm__hybrid_concurrent(x, text, ho, recall_vector_side, &c, 1, out);
}

xksm_status xksm__semantic_recall_nosnip(xksm *x, const char *text, const xksm_expand_opts *xo,
                                         const xksm_hybrid_opts *ho, xksm_hybrid_result *out)
{
    if (!x || !text || !out)
        return XKSM_EINVAL;
    recall_ctx c = {text, xo};
    return xksm__hybrid_concurrent(x, text, ho, recall_vector_side, &c, 0, out);
}

size_t xksm_semantic_built_memories(xksm *x)
{
    if (!x)
        return 0;
    sqlite3_stmt *st = NULL;
    size_t n = 0;
    if (sqlite3_prepare_v2(x->db, "SELECT value FROM semantic_meta WHERE key = 'memories'", -1, &st,
                           NULL) == SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW) {
        const void *b = sqlite3_column_blob(st, 0);
        if (b && sqlite3_column_bytes(st, 0) == (int)sizeof(uint64_t)) {
            uint64_t v;
            memcpy(&v, b, sizeof v);
            n = (size_t)v;
        }
    }
    sqlite3_finalize(st);
    return n;
}

xksm_status xksm_semantic_update(xksm *x, size_t *embedded)
{
    if (!x)
        return XKSM_EINVAL;
    if (embedded)
        *embedded = 0;
    /* Check if any model exists before doing work (O(1) when nothing is unembedded). */
    size_t dim = xksm_semantic_dim(x);
    if (dim == 0)
        return xksm__fail(x, XKSM_ENOTFOUND, "no semantic model built");

    char wv[32] = {0};
    size_t wl = 0;
    int64_t upto = 0, top = 0;
    if (xksm_kv_get(x, "semantic:embedded_upto", wv, sizeof wv - 1, &wl) == XKSM_OK)
        upto = atoll(wv);
    {
        sqlite3_stmt *mx = NULL;
        if (sqlite3_prepare_v2(x->db, "SELECT coalesce(max(id), 0) FROM memory", -1, &mx, NULL) !=
            SQLITE_OK) {
            sqlite3_finalize(mx);
            return xksm__fail(x, XKSM_EIO, "semantic update: %s", sqlite3_errmsg(x->db));
        }
        int step = sqlite3_step(mx);
        if (step == SQLITE_ROW)
            top = sqlite3_column_int64(mx, 0);
        else if (step != SQLITE_DONE) {
            sqlite3_finalize(mx);
            return xksm__fail(x, XKSM_EIO, "semantic update: %s", sqlite3_errmsg(x->db));
        }
        sqlite3_finalize(mx);
    }
    if (top <= upto)
        return XKSM_OK; /* fast exit: nothing new since watermark! */

    sqlite3_stmt *st = NULL;
    xksm_id *ids = NULL;
    size_t n = 0, cap = 0;
    xksm_status rc = XKSM_OK;
    if (sqlite3_prepare_v2(x->db,
                           "SELECT m.id FROM memory m WHERE m.id > ?1 AND m.id <= ?2 AND m.state = 1 "
                           "AND NOT EXISTS (SELECT 1 FROM memory_vec v WHERE v.memory_id = m.id AND "
                           "v.model = '" XKSM_SEMANTIC_MODEL "') ORDER BY m.id",
                           -1, &st, NULL) != SQLITE_OK ||
        sqlite3_bind_int64(st, 1, upto) != SQLITE_OK ||
        sqlite3_bind_int64(st, 2, top) != SQLITE_OK) {
        sqlite3_finalize(st);
        return xksm__fail(x, XKSM_EIO, "semantic update: %s", sqlite3_errmsg(x->db));
    }
    int step;
    while ((step = sqlite3_step(st)) == SQLITE_ROW) {
        if (n == cap) {
            cap = cap ? 2 * cap : 256;
            xksm_id *ni = realloc(ids, sizeof *ni * cap);
            if (!ni) {
                rc = XKSM_ENOMEM;
                break;
            }
            ids = ni;
        }
        ids[n++] = sqlite3_column_int64(st, 0);
    }
    if (rc == XKSM_OK && step != SQLITE_DONE)
        rc = xksm__fail(x, XKSM_EIO, "semantic update: %s", sqlite3_errmsg(x->db));
    sqlite3_finalize(st);

    size_t done = 0;
    int destructive = 0;
    if (rc == XKSM_OK && n > 0) {
        /* For a small batch (e.g. 1..8 new turns in a hook), point-lookup embedding avoids
         * loading the entire 105k-row vocab table! For larger batches, load_model is faster. */
        int use_cold = !sem_is_fresh(x) && n <= 8;
        if (!use_cold && (rc = load_model(x)) != XKSM_OK) {
            free(ids);
            return rc;
        }
        float *v = malloc(sizeof *v * dim);
        int8_t *code = malloc(dim);
        if (!v || !code) {
            free(v);
            free(code);
            free(ids);
            return XKSM_ENOMEM;
        }
        int64_t old_max = 0;
        {
            sqlite3_stmt *mx = NULL;
            if (sqlite3_prepare_v2(x->db,
                                   "SELECT coalesce(max(memory_id), 0) FROM memory_vec "
                                   "WHERE model = '" XKSM_SEMANTIC_MODEL "'",
                                   -1, &mx, NULL) == SQLITE_OK &&
                sqlite3_step(mx) == SQLITE_ROW)
                old_max = sqlite3_column_int64(mx, 0);
            sqlite3_finalize(mx);
        }
        if (sqlite3_exec(x->db, "BEGIN IMMEDIATE", NULL, NULL, NULL) != SQLITE_OK) {
            rc = xksm__fail(x, XKSM_EIO, "semantic update: %s", sqlite3_errmsg(x->db));
        } else {
            sqlite3_stmt *ins = NULL;
            if (sqlite3_prepare_v2(x->db,
                                   "INSERT OR REPLACE INTO memory_vec(memory_id, model, dim, vec, "
                                   "code, scale) VALUES (?1, '" XKSM_SEMANTIC_MODEL
                                   "', ?2, ?3, ?4, ?5)",
                                   -1, &ins, NULL) != SQLITE_OK) {
                rc = xksm__fail(x, XKSM_EIO, "semantic update: %s", sqlite3_errmsg(x->db));
            }
            for (size_t i = 0; i < n && rc == XKSM_OK; ++i) {
                xksm_memory m;
                if (xksm_memory_get(x, ids[i], &m) != XKSM_OK)
                    continue;
                int has_vec = 0;
                if (use_cold) {
                    xksm_status er = cold_embed_plain(x, m.text, m.text_len, v, dim);
                    if (er == XKSM_OK)
                        has_vec = 1;
                    else if (er != XKSM_EINVAL)
                        rc = er;
                } else {
                    has_vec = embed_text(x->sem, &x->sem->v, m.text, m.text_len, v) > 0;
                }
                xksm_memory_free(&m);
                if (rc == XKSM_OK && has_vec) {
                    xksm__normalize(v, dim);
                    float scale = xksm__lattice_encode(v, dim, code);
                    sqlite3_reset(ins);
                    if (sqlite3_bind_int64(ins, 1, ids[i]) != SQLITE_OK ||
                        sqlite3_bind_int64(ins, 2, (sqlite3_int64)dim) != SQLITE_OK ||
                        sqlite3_bind_blob64(ins, 3, v, dim * sizeof(float), SQLITE_STATIC) != SQLITE_OK ||
                        sqlite3_bind_blob64(ins, 4, code, dim, SQLITE_STATIC) != SQLITE_OK ||
                        sqlite3_bind_double(ins, 5, (double)scale) != SQLITE_OK ||
                        sqlite3_step(ins) != SQLITE_DONE) {
                        rc = xksm__fail(x, XKSM_EIO, "semantic update insert: %s",
                                        sqlite3_errmsg(x->db));
                    } else {
                        if (ids[i] <= old_max)
                            destructive = 1;
                        ++done;
                    }
                }
            }
            sqlite3_finalize(ins);
            if (rc == XKSM_OK && sqlite3_exec(x->db, "COMMIT", NULL, NULL, NULL) != SQLITE_OK)
                rc = xksm__fail(x, XKSM_EIO, "semantic update commit: %s", sqlite3_errmsg(x->db));
            if (rc != XKSM_OK)
                sqlite3_exec(x->db, "ROLLBACK", NULL, NULL, NULL);
        }
        free(v);
        free(code);
        if (rc == XKSM_OK && done > 0) {
            if (destructive)
                xksm__vector_epoch_bump(x);
            else
                xksm__vindex_free(x);
        }
    }
    if (rc == XKSM_OK && top > upto) {
        snprintf(wv, sizeof wv, "%lld", (long long)top);
        rc = xksm_kv_put(x, "semantic:embedded_upto", wv, strlen(wv));
    }
    free(ids);
    if (embedded)
        *embedded = rc == XKSM_OK ? done : 0;
    return rc;
}

size_t xksm_semantic_port_path(xksm *x, char *buf, size_t cap)
{
    if (buf && cap)
        buf[0] = 0;
    if (!x)
        return 0;
    sqlite3_stmt *st = NULL;
    size_t n = 0;
    if (sqlite3_prepare_v2(x->db, "SELECT value FROM semantic_meta WHERE key = 'port'", -1, &st,
                           NULL) == SQLITE_OK &&
        sqlite3_step(st) == SQLITE_ROW) {
        const void *b = sqlite3_column_blob(st, 0);
        n = (size_t)sqlite3_column_bytes(st, 0);
        if (b && buf && cap) {
            size_t k = n < cap - 1 ? n : cap - 1;
            memcpy(buf, b, k);
            buf[k] = 0;
        }
    }
    sqlite3_finalize(st);
    return n;
}
