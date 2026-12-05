/* artichoke_internal.h: shared internal representation between artichoke_store.c and
 * artichoke_lex.c. Not installed. */
#ifndef ARTICHOKE_INTERNAL_H
#define ARTICHOKE_INTERNAL_H

#include "artichoke.h"
#include "artichoke_simd.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define ART_SUPER_BYTES 4096u
#define ART_VOCAB_MAGIC "ARTVOCB1"
#define ART_LEX_MAGIC "ARTLEX01"
#define ART_ARC_MAGIC "ARTARC01"

/* On-disk 4 KiB double-buffered MVCC superblock (authenticated by SHA3-512 over [0..4032)) */
typedef struct art_superblock {
    char magic[8];               /* "ARTICHO1" */
    uint32_t version;            /* ART_FORMAT_VERSION */
    uint32_t schema;             /* XKSM_SCHEMA_VERSION */
    uint64_t generation;         /* monotonic commit counter */
    uint64_t next_mem_id;        /* next auto-assigned memory id (>= 1) */
    uint64_t mem_slot_count;     /* number of slots in meta_hot/meta_ext/hashes */
    uint64_t active_mem_count;   /* active memories (state == XKSM_STATE_ACTIVE) */
    uint64_t next_src_id;        /* next auto-assigned source id (>= 1) */
    uint64_t src_slot_count;     /* number of slots in sources.idx */
    uint64_t text_slab_len;      /* valid bytes in text.slab */
    uint64_t src_body_slab_len;  /* valid bytes in sources.slab */
    uint64_t src_meta_slab_len;  /* valid bytes in source_meta.slab */
    uint64_t vec_epoch;          /* bumped on destructive vector changes */
    uint64_t event_count;        /* total events appended to events.log */
    uint64_t lex_indexed_slots;  /* slots covered by on-disk lex.inv */
    uint64_t lex_doc_count;      /* docs indexed in lex.inv */
    uint64_t lex_total_tokens;   /* total tokens indexed in lex.inv */
    uint32_t ns_count;
    uint32_t model_count;
    uint32_t session_count;
    uint32_t kv_count;
    uint8_t reserved[ART_SUPER_BYTES - 8 - 4 * 6 - 8 * 14 - 64];
    uint8_t sha3_512[64];
} art_superblock;

_Static_assert(sizeof(art_superblock) == ART_SUPER_BYTES, "art_superblock must be 4096 bytes");

/* Mapped read-only file helper */
typedef struct art_mmap {
    int fd;
    void *ptr;
    size_t map_len;
    uint64_t file_len;
} art_mmap;

/* Per-model F16 vector slab */
typedef struct art_model_slab {
    char name[128];
    uint32_t model_id;
    uint32_t dim;
    uint32_t stride_u16;
    uint64_t count;
    art_mmap vecs;  /* vectors.f16 (id 0) or vec_<id>.f16 */
    art_mmap bits;  /* vec_<id>.bits presence bitmap (id > 0; id 0 uses meta_hot.has_vec) */
} art_model_slab;

/* In-memory KV entry */
typedef struct art_kv_entry {
    char *key;
    size_t key_len;
    uint8_t *val;
    size_t val_len;
} art_kv_entry;

/* In-memory Session entry */
typedef struct art_sess_entry {
    char *harness;
    char *id;
    char *cwd;
    int64_t first_us;
    int64_t last_us;
    int64_t turns;
} art_sess_entry;

/* In-memory hash table for dedup (ns_id + sha256 -> mem_id) and source sha256 -> src_id */
typedef struct art_dedup_slot {
    uint64_t h;       /* 0 = empty, non-zero = hash(ns_id, sha256) | 1 */
    uint32_t ns_id;
    int64_t mem_id;
} art_dedup_slot;

typedef struct art_src_sha_slot {
    uint64_t h;       /* 0 = empty */
    int64_t src_id;
} art_src_sha_slot;

/* On-disk vocab.f16 header (256 bytes) */
typedef struct art_vocab_hdr {
    char magic[8];           /* "ARTVOCB1" */
    uint32_t version;        /* 1 */
    uint32_t dim;
    uint32_t stride_u16;
    uint32_t pad0;
    uint64_t nwords;
    uint64_t hash_cap;       /* power of 2 */
    uint64_t built_memories;
    uint64_t total_count;
    double sif_a;
    double params[6];
    uint64_t pc_off;
    uint64_t words_off;
    uint64_t entries_off;
    uint64_t vecs_off;
    uint64_t hash_off;
    uint8_t pad1[256 - 8 - 16 - 32 - 8 - 48 - 40 - 64];
    uint8_t sha3_512[64];
} art_vocab_hdr;

_Static_assert(sizeof(art_vocab_hdr) == 256, "art_vocab_hdr must be 256 bytes");

typedef struct art_vocab_entry {
    uint64_t word_off;
    uint32_t word_len;
    uint32_t pad;
    uint64_t count;
} art_vocab_entry;

_Static_assert(sizeof(art_vocab_entry) == 24, "art_vocab_entry must be 24 bytes");

/* On-disk lex.inv header (128 bytes) */
typedef struct art_lex_hdr {
    char magic[8];           /* "ARTLEX01" */
    uint32_t version;        /* 1 */
    uint32_t pad0;
    uint64_t n_terms;
    uint64_t doc_count;
    uint64_t total_tokens;
    uint64_t indexed_slots;
    uint64_t dict_off;
    uint64_t str_off;
    uint64_t post_off;
    uint64_t doclen_off;
    uint8_t pad1[128 - 8 - 8 - 64];
} art_lex_hdr;

_Static_assert(sizeof(art_lex_hdr) == 128, "art_lex_hdr must be 128 bytes");

typedef struct art_lex_term {
    uint64_t str_off;
    uint32_t str_len;
    uint32_t df;
    uint64_t post_off;
    uint32_t post_bytes;
    uint32_t pad;
} art_lex_term;

_Static_assert(sizeof(art_lex_term) == 32, "art_lex_term must be 32 bytes");

struct art_db {
    char dir[4096];
    int read_only;
    int is_memory;
    char err[512];

    pthread_rwlock_t rwlock;
    int lock_fd;
    int super_fd[2];
    art_superblock *super_map[2]; /* 4 KiB mmap each -> 0-syscall gen check */
    art_superblock sb;            /* active in-memory snapshot */

    _Atomic uint64_t txn_owner;
    int txn_depth;
    int txn_dirty;
    int flock_held;
    art_superblock txn_saved_sb;

    /* Core mmap slabs */
    art_mmap meta_hot;
    art_mmap meta_ext;
    art_mmap hashes;
    art_mmap text;
    art_mmap sources;
    art_mmap src_body;
    art_mmap src_meta;
    art_mmap vocab;
    art_mmap lex;
    art_mmap lineage;   /* optional 32 B/slot temporal validity & lineage slab (Phase 7) */
    int lineage_dirty;
    int events_fd;

    /* Multi-model vector slabs (models[0] is always XKSM_SEMANTIC_MODEL) */
    art_model_slab models[ART_MAX_MODELS];
    uint32_t n_models;

    /* Interned namespaces (ns_id = index, 0 = "default") */
    char **ns_names;
    uint32_t n_ns, cap_ns;

    /* In-memory KV & Sessions (small tables, persisted atomically on change) */
    art_kv_entry *kvs;
    size_t n_kv, cap_kv;
    int kv_dirty;

    art_sess_entry *sessions;
    size_t n_sess, cap_sess;
    int sess_dirty;
    int ns_dirty;
    int models_dirty;

    /* Dedup hash tables (rebuilt lazily on first write/lookup) */
    art_dedup_slot *mem_dedup;
    size_t mem_dedup_cap;
    int mem_dedup_built;

    art_src_sha_slot *src_dedup;
    size_t src_dedup_cap;
    int src_dedup_built;
};

/* Internal helpers shared with artichoke_lex.c */
extern _Atomic uint64_t art__tid_seq;
static inline uint64_t art__self_tid(void)
{
    static _Thread_local uint64_t tls_tid = 0;
    if (!tls_tid)
        tls_tid = atomic_fetch_add_explicit(&art__tid_seq, 1u, memory_order_relaxed) + 1u;
    return tls_tid;
}
static inline int art__owns_txn(const art_db *db)
{
    return atomic_load_explicit(&db->txn_owner, memory_order_acquire) == art__self_tid();
}
xksm_status art__fail(art_db *db, xksm_status s, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));
int art__remap(art_mmap *m, uint64_t min_len, int writable);
void art__unmap(art_mmap *m);
int art__pwrite_all(int fd, const void *buf, size_t n, uint64_t off);
int art__pread_all(int fd, void *buf, size_t n, uint64_t off);
xksm_status art__ensure_fresh_locked(art_db *db);
int art__write_file_atomic(const char *path, const void *data, size_t len);
int art__mkdir_p(const char *path);

/* Phase 7 branchless temporal validity & state predicate shared by lex.inv & F16 vec scans.
 * Eligible historical states for as_of_us > 0: ACTIVE(1), CONSOLIDATED(2), SUPERSEDED(3), EXPIRED(5). */
#define ART_HISTORICAL_STATE_MASK \
    ((1u << XKSM_STATE_ACTIVE) | (1u << XKSM_STATE_CONSOLIDATED) | \
     (1u << XKSM_STATE_SUPERSEDED) | (1u << XKSM_STATE_EXPIRED))

static inline int art__slot_valid_at(const art_meta_hot *m, const art_lineage_rec *lin,
                                     uint64_t lin_slots, uint64_t slot, int64_t as_of_us,
                                     int64_t now_us)
{
    if (m->id == 0)
        return 0;
    if (as_of_us == 0) {
        if (m->state != XKSM_STATE_ACTIVE)
            return 0;
        if (lin && slot < lin_slots) {
            int64_t vu = lin[slot].valid_until_us;
            if (vu > 0 && now_us >= vu)
                return 0;
        }
        return 1;
    }
    if (m->state >= 32u || !((ART_HISTORICAL_STATE_MASK >> m->state) & 1u))
        return 0;
    int64_t vf = (m->event_us != XKSM_TIME_NONE) ? m->event_us : m->created_us;
    int64_t vu = 0;
    if (lin && slot < lin_slots) {
        if (lin[slot].valid_from_us > 0)
            vf = lin[slot].valid_from_us;
        vu = lin[slot].valid_until_us;
    }
    if (vf > as_of_us)
        return 0;
    if (vu > 0 && as_of_us >= vu)
        return 0;
    return 1;
}

#endif /* ARTICHOKE_INTERNAL_H */
