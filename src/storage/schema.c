/* schema.c: ordered migrations. Migration i takes user_version i to i + 1. A migration is
 * frozen once a store at its version may exist (v1 stores exist): append, never edit. */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"

#include <time.h>

static const char *const k_migrations[] = {
    /* 0 -> 1: initial schema */
    "CREATE TABLE source ("
    "  id          INTEGER PRIMARY KEY,"
    "  kind        TEXT    NOT NULL,"           /* text, markdown, json, jsonl, csv, ... */
    "  uri         TEXT    NOT NULL,"           /* path or identifier as given by the user */
    "  sha256      BLOB    NOT NULL CHECK (length(sha256) = 32),"
    "  bytes       INTEGER NOT NULL CHECK (bytes >= 0),"
    "  imported_us INTEGER NOT NULL,"           /* unix microseconds, UTC */
    "  body        BLOB"                        /* original evidence; never rewritten */
    ");"
    "CREATE UNIQUE INDEX source_sha ON source(sha256);"

    "CREATE TABLE memory ("
    "  id            INTEGER PRIMARY KEY,"
    "  namespace     TEXT    NOT NULL DEFAULT 'default',"
    "  category      INTEGER NOT NULL CHECK (category BETWEEN 0 AND 5),"
    "  state         INTEGER NOT NULL DEFAULT 1 CHECK (state BETWEEN 0 AND 5),"
    "  source_id     INTEGER REFERENCES source(id) ON DELETE SET NULL,"
    "  source_off    INTEGER,"                  /* byte range of the evidence in source.body */
    "  source_len    INTEGER,"
    "  text          TEXT    NOT NULL,"         /* normalized, derived memory text */
    "  created_us    INTEGER NOT NULL,"
    "  modified_us   INTEGER NOT NULL,"
    "  event_us      INTEGER,"
    "  valid_from_us INTEGER,"
    "  valid_to_us   INTEGER,"
    "  source_conf   REAL    NOT NULL DEFAULT 1.0 CHECK (source_conf BETWEEN 0 AND 1),"
    "  extract_conf  REAL    NOT NULL DEFAULT 1.0 CHECK (extract_conf BETWEEN 0 AND 1),"
    "  embed_model   TEXT,"
    "  embed_version INTEGER,"
    "  tokens        INTEGER,"
    "  importance    REAL    NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),"
    "  pinned        INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),"
    "  expire_us     INTEGER,"
    "  superseded_by INTEGER REFERENCES memory(id) ON DELETE SET NULL,"
    "  contradiction INTEGER NOT NULL DEFAULT 0,"
    "  checksum      BLOB    NOT NULL CHECK (length(checksum) = 32)"   /* SHA-256 of text */
    ");"
    "CREATE INDEX memory_ns_cat ON memory(namespace, category, state);"
    "CREATE INDEX memory_event  ON memory(event_us);"
    "CREATE INDEX memory_source ON memory(source_id);"
    "CREATE INDEX memory_ns_sum ON memory(namespace, checksum);"

    "CREATE VIRTUAL TABLE memory_fts USING fts5("
    "  text, content='memory', content_rowid='id',"
    "  tokenize=\"unicode61 tokenchars '_'\");"
    "INSERT INTO memory_fts(memory_fts, rank) VALUES('secure-delete', 1);"
    "CREATE TRIGGER memory_ai AFTER INSERT ON memory BEGIN"
    "  INSERT INTO memory_fts(rowid, text) VALUES (new.id, new.text); END;"
    "CREATE TRIGGER memory_ad AFTER DELETE ON memory BEGIN"
    "  INSERT INTO memory_fts(memory_fts, rowid, text) VALUES ('delete', old.id, old.text); END;"
    "CREATE TRIGGER memory_au AFTER UPDATE OF text ON memory BEGIN"
    "  INSERT INTO memory_fts(memory_fts, rowid, text) VALUES ('delete', old.id, old.text);"
    "  INSERT INTO memory_fts(rowid, text) VALUES (new.id, new.text); END;"

    /* Change history: why a memory changed (consolidation, correction, supersession). */
    "CREATE TABLE memory_event_log ("
    "  id        INTEGER PRIMARY KEY,"
    "  memory_id INTEGER NOT NULL,"
    "  at_us     INTEGER NOT NULL,"
    "  action    TEXT    NOT NULL,"
    "  detail    TEXT"
    ");"
    "CREATE INDEX memory_event_log_mem ON memory_event_log(memory_id);",

    /* 1 -> 2: vectors. One row per (memory, model); f32 kept for exact rerank, the int8
     * square-lattice code and its scale for the scan. Deleted with the memory. */
    "CREATE TABLE memory_vec ("
    "  memory_id INTEGER NOT NULL REFERENCES memory(id) ON DELETE CASCADE,"
    "  model     TEXT    NOT NULL,"
    "  dim       INTEGER NOT NULL CHECK (dim BETWEEN 1 AND 65536),"
    "  vec       BLOB    NOT NULL CHECK (length(vec) = 4 * dim),"
    "  code      BLOB    NOT NULL CHECK (length(code) = dim),"
    "  scale     REAL    NOT NULL,"
    "  PRIMARY KEY (memory_id, model)"
    ");"
    "CREATE INDEX memory_vec_model ON memory_vec(model);",

    /* 2 -> 3: the semantic model (vocabulary with word vectors, parameters, common
     * component). Derived: rebuilt from the memories by xksm_semantic_build. */
    "CREATE TABLE semantic_vocab ("
    "  id    INTEGER PRIMARY KEY,"
    "  word  TEXT    NOT NULL UNIQUE,"
    "  count INTEGER NOT NULL,"
    "  vec   BLOB    NOT NULL"
    ");"
    "CREATE TABLE semantic_meta ("
    "  key   TEXT PRIMARY KEY,"
    "  value BLOB"
    ");",

    /* 3 -> 4: store-level settings and integration state (for example the byte offset up
     * to which a conversation transcript has been imported), small values only; and the
     * registry of agent sessions per harness (one row per harness + session id; the turns
     * themselves are memories whose source uri is xksm-turn://HARNESS/SESSION/...). */
    "CREATE TABLE kv ("
    "  key   TEXT PRIMARY KEY,"
    "  value BLOB NOT NULL"
    ") WITHOUT ROWID;"
    "CREATE TABLE session ("
    "  harness   TEXT    NOT NULL,"
    "  id        TEXT    NOT NULL,"
    "  first_us  INTEGER NOT NULL,"
    "  last_us   INTEGER NOT NULL,"
    "  turns     INTEGER NOT NULL DEFAULT 0,"
    "  cwd       TEXT,"
    "  PRIMARY KEY (harness, id)"
    ") WITHOUT ROWID;"
    "CREATE INDEX session_last ON session(harness, last_us);",
};

/* Compile-time self-check: one migration per schema version, no more, no fewer. */
_Static_assert(sizeof k_migrations / sizeof k_migrations[0] == XKSM_SCHEMA_VERSION,
               "k_migrations must hold exactly XKSM_SCHEMA_VERSION entries");

static int user_version(sqlite3 *db)
{
    for (int attempt = 0; attempt < 64; ++attempt) {
        sqlite3_stmt *st = NULL;
        int rc = sqlite3_prepare_v2(db, "PRAGMA user_version", -1, &st, NULL);
        if (rc == SQLITE_OK) {
            rc = sqlite3_step(st);
            if (rc == SQLITE_ROW) {
                int v = sqlite3_column_int(st, 0);
                sqlite3_finalize(st);
                return v;
            }
            sqlite3_finalize(st);
        }
        if (rc != SQLITE_BUSY && rc != SQLITE_LOCKED)
            return -1;
        struct timespec ts = {0, (long)(1000000 + (attempt % 8) * 1000000)};
        nanosleep(&ts, NULL);
    }
    return -1;
}

static int exec_retry(sqlite3 *db, const char *sql, char **err)
{
    int rc = SQLITE_OK;
    for (int attempt = 0; attempt < 64; ++attempt) {
        sqlite3_free(*err);
        *err = NULL;
        rc = sqlite3_exec(db, sql, NULL, NULL, err);
        if (rc != SQLITE_BUSY && rc != SQLITE_LOCKED)
            return rc;
        struct timespec ts = {0, (long)(1000000 + (attempt % 8) * 1000000)};
        nanosleep(&ts, NULL);
    }
    return rc;
}

xksm_status xksm__migrate(xksm *x)
{
    int v = user_version(x->db);
    if (v < 0)
        return xksm__fail(x, XKSM_EIO, "cannot read user_version: %s", sqlite3_errmsg(x->db));
    if (v > XKSM_SCHEMA_VERSION)
        return xksm__fail(x, XKSM_ESCHEMA, "store schema %d is newer than library schema %d",
                          v, XKSM_SCHEMA_VERSION);

    while (v < XKSM_SCHEMA_VERSION) {
        char pragma[48];
        char *err = NULL;
        if (exec_retry(x->db, "BEGIN IMMEDIATE;", &err) != SQLITE_OK) {
            xksm_status s = xksm__fail(x, XKSM_EIO, "migration begin failed: %s",
                                       err ? err : sqlite3_errmsg(x->db));
            sqlite3_free(err);
            return s;
        }
        /* Re-read user_version inside BEGIN IMMEDIATE to close concurrent open race. */
        int cur = user_version(x->db);
        if (cur < 0) {
            xksm_status s = xksm__fail(x, XKSM_EIO, "cannot read user_version: %s",
                                       sqlite3_errmsg(x->db));
            sqlite3_exec(x->db, "ROLLBACK;", NULL, NULL, NULL);
            return s;
        }
        if (cur > XKSM_SCHEMA_VERSION) {
            sqlite3_exec(x->db, "ROLLBACK;", NULL, NULL, NULL);
            return xksm__fail(x, XKSM_ESCHEMA, "store schema %d is newer than library schema %d",
                              cur, XKSM_SCHEMA_VERSION);
        }
        if (cur > v) {
            sqlite3_exec(x->db, "COMMIT;", NULL, NULL, NULL);
            v = cur;
            continue;
        }
        snprintf(pragma, sizeof pragma, "PRAGMA user_version = %d;", v + 1);
        if (sqlite3_exec(x->db, k_migrations[v], NULL, NULL, &err) != SQLITE_OK ||
            sqlite3_exec(x->db, pragma, NULL, NULL, &err) != SQLITE_OK ||
            sqlite3_exec(x->db, "COMMIT;", NULL, NULL, &err) != SQLITE_OK) {
            xksm_status s = xksm__fail(x, XKSM_EIO, "migration %d -> %d failed: %s", v, v + 1,
                                       err ? err : sqlite3_errmsg(x->db));
            sqlite3_free(err);
            sqlite3_exec(x->db, "ROLLBACK;", NULL, NULL, NULL);
            return s;
        }
        ++v;
    }
    x->schema = v;
    return XKSM_OK;
}
