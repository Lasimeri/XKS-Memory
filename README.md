# XKS-Memory

Offline, local, long-term memory for AI coding agents and language models. Every turn of an
agent session is stored on your machine with its exact timestamp and embedded on the host CPU
without a neural network. Related earlier turns are recalled into every agentic turn. Nothing
leaves your machine unless you explicitly run a private, post-quantum encrypted backup.

- **Artichoke Zero-SQLite Engine (`v0.6.0`):** Pure C17 library `libxksm` (`include/xksm.h`)
  backed by **Artichoke**, a custom on-disk vectorized semantic database (`agents.art/`) with
  double-buffered 4 KiB MVCC ping-pong superblocks (`super.0`/`super.1`) authenticated by FIPS
  202 `SHA3-512`, 64-byte cache-line-aligned IEEE-754 F16 vector slabs (`vectors.f16`), native
  Okapi BM25 inverted index (`lex.inv`), and physical zero-overwrite secure-delete on
  `text.slab`. Runtime binaries (`xksm`, `xksm-tui`, `libxksm.a`) have **zero SQLite
  dependency** (`ldd` clean; static `musl` Linux builds need no SQLite amalgamation).
- **4-Tier Runtime F16 VEX SIMD Dispatch:** Runtime CPUID selects `avx2+fma+f16c` (256-bit VEX
  `vcvtph2ps` + 4-way unrolled `vfmadd231ps` + 4-row simultaneous `art_dot4_f16_f32` + software
  prefetch) -> `sse3+f16c` -> `sse3` -> portable C17 `scalar`, alongside SHA-NI SHA-256,
  AVX2 8-block ChaCha20-Poly1305, and two 4-core POSIX thread pools. Zero specialized accelerator
  hardware required.
- **Post-Quantum Backups & Sync (ML-KEM-1024 + ChaCha20-Poly1305):** Pure C17 zero-dependency
  `ML-KEM-1024` (FIPS 203, Category 5) + `ChaCha20-Poly1305` (RFC 8439, AVX2 8-block SIMD) +
  `SHA3-512` (`XKSMENC3` container) over single-file `.art`
  archive snapshots (`ARTARC01` + `SHA3-512` trailer), with zero-password GitHub private key
  escrow (`<owner>/<repo>-keys`), bi-directional `xksm sync`, encrypted disk exports, and
  automated backup scheduling.
- **Agents:** Claude Code plugin (hooks + MCP), Antigravity CLI (`agy`) native plugin (hooks +
  MCP + skill), `omp` extension (per-turn hooks + MCP), Cursor 3.30+ hooks, and generic CLI
  commands for any other harness. Every harness is strictly isolated in its own namespace by
  default, with opt-in cross-harness recall (`cross_harness = off|project|all`).
- **Interfaces:** `xksm` CLI, standalone `artichoke` SQLite->Artichoke migration & parity tool,
  and the complete **8-tab self-sufficient Rust TUI** (`xksm-tui`, MSRV 1.75, zero third-party
  crates, zero SQLite linkage) covering sessions, recall/explain, memories, semantic engine,
  store migration, CNSA 2.0 backup/sync, one-key harness setup, and live `config.ini` tuning.
- **Embedding:** count-based PPMI + randomized SVD word-vector table (`vocab.f16`) learned from
  your own store, plus an optional offline "semantic port" of static word relations. Zero neural
  models run at query time ([docs/EMBEDDING.md](docs/EMBEDDING.md)).

## Quickstart (3 steps)

```sh
git clone https://github.com/Lasimeri/xksm && cd xksm
tools/install.sh                 # 1. check deps, build Release, run full tests, install & wire harnesses
xksm doctor                      # 2. verify binary, F16 SIMD tier, store permissions, and agent hooks
xksm backup --github             # 3. optional: CNSA 2.0 encrypted private GitHub backup + -keys escrow
```

Upgrading from an older SQLite store (`agents.xksm`)? Migrate and mathematically verify parity:

```sh
artichoke port ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art
artichoke verify-parity ~/XKS-memories/.index/agents.xksm ~/XKS-memories/.index/agents.art --queries 100
```

Or launch `xksm-tui` directly and drive every workflow (migration, harness setup, CNSA 2.0
backup/sync, config tuning) from its 8 interactive tabs with zero LLM setup required.

Uninstall cleanly at any time (never touches your memories in `~/XKS-memories`):

```sh
tools/install.sh --uninstall
```

## Contents

1. [Supported agents](#supported-agents)
2. [Working today](#working-today)
3. [How it works](#how-it-works)
4. [Install and requirements](#install-and-requirements)
5. [Migration from SQLite (`artichoke`)](#migration-from-sqlite-artichoke)
6. [CNSA 2.0 backup, restore, sync, and export](#cnsa-20-backup-restore-sync-and-export)
7. [Persistent configuration (`config.ini`)](#persistent-configuration-configini)
8. [The 8-tab terminal interface (`xksm-tui`)](#the-8-tab-terminal-interface-xksm-tui)
9. [Recall accuracy](#recall-accuracy)
10. [Benchmarks](#benchmarks)
11. [Privacy and data](#privacy-and-data)
12. [Build and test](#build-and-test)
13. [Documentation](#documentation)

## Supported agents

| Agent | Integration | Installed by `tools/install.sh` | Namespaces |
|---|---|---|---|
| **Claude Code** | Plugin (`hooks.json`: `UserPromptSubmit`, `PostToolUse`, sync `PreCompact`, async `Stop`, `SessionEnd` + MCP server) | Auto-registered (`--no-claude` to skip) | `claude-code`, `claude-code-trace` |
| **Antigravity CLI (`agy`)** | Native plugin (`integrations/agy/`: `PreInvocation`, `PostToolUse`, `Stop`, `xksm-agy-mcp`, `SKILL.md`) | Atomic staged install + `--strict` validate (`--no-agy` to skip) | `agy`, `agy-trace` |
| **omp** | Extension (`xks-memory.ts`: `before_agent_start`, `tool_result`, `session_compact`, `context`, `message_end`, `agent_end` + MCP) | Auto-linked across all profiles + non-clobbering `mcp.json` merge (`--no-omp` to skip) | `omp`, `omp-trace` |
| **Codex CLI** | Native hooks (`~/.codex/hooks.json`: `UserPromptSubmit`, `PostToolUse`, `PreCompact`, `Stop`, `SessionEnd` + `codex mcp` + `xksm transcripts --harness codex`) | Non-clobbering `~/.codex/hooks.json` merge + `codex mcp add` (`--no-codex` to skip) | `codex`, `codex-trace` |
| **Cursor (3.30+)** | Hooks (`integrations/cursor/hooks.json` + `xksm-cursor-hook`: `beforeSubmitPrompt`, `postToolUse`, `preCompact`, `stop`, `sessionEnd`) | Installed to `$PREFIX/share/xks-memory/cursor/` (`--no-cursor` to skip) | `cursor`, `cursor-trace` |
| **Any other harness** | Generic CLI (`xksm turn`, `xksm context --turn`, `xksm mcp --harness NAME`) | Always available via `xksm` | `NAME`, `NAME-trace` |

## Working today

| Area | What it does |
|---|---|
| Artichoke storage | Zero-SQLite MVCC directory database (`agents.art/`): `super.0`/`super.1` 4 KiB SHA3-512 ping-pong superblocks, `meta_hot.idx` (64 B cache-line records), `meta_ext.idx` (16 B source ranges), `hashes.idx` (96 B `SHA-256 \|\| SHA3-512`), `vectors.f16` (64 B aligned F16 slabs), `text.slab` (physical zero-overwrite delete), `vocab.f16` (mmap F16 vocab hash table), `lex.inv` (native Okapi BM25), `sources.{idx,slab}`, `source_meta.slab`, `ns.tbl`, `models.tbl`, `sessions.idx`, `kv.bin`, `events.log`, `lock` (`flock` writer lock; lock-free MVCC readers). |
| 4-Tier F16 VEX SIMD | Runtime CPUID dispatch selects `avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar` for L3-resident F16 vector scans (`art_dot4_f16_f32`), plus SHA-NI SHA-256 and AVX2 8-block ChaCha20-Poly1305. Query active tier via `xksm doctor`, `xksm-tui --version`, or `xksm_simd_name()`. |
| Native Okapi BM25 | On-disk `lex.inv` inverted index (`unicode61`+`_` tokenizer, lexicographically sorted dictionary, delta-varint `(slot, tf)` postings, binary-searched `term*` prefix expansion, O(1) live delta tail, `MATCH_ANY`/`MATCH_ALL`/`MATCH_RAW` with `AND`/`OR`/`NOT`/phrases/parens, 16-token `[bracket]` snippets). `5.7x` faster than SQLite FTS5 (`1.022 ms` vs `5.842 ms`). |
| Per-turn recall & explain | Dynamic bounded per-turn recall with corpus-scaled cosine + BM25 gate, per-session cap (`max_per_session`), MMR cosine dedup (`mmr_max_cos`), recency weighting (`recency_days`), time-range filtering (`--since`/`--before`), opt-in cross-harness recall (`off\|project\|all`), and `xksm explain` candidate trace. |
| Embedding | Count-based PPMI over word co-occurrence, randomized SVD on host CPU, SIF memory vectors minus PC1 stored directly into `vocab.f16` and `vectors.f16`. Auto-rebuilds at configured growth threshold; new turns fold in immediately (`xksm_semantic_update`). Optional OpenCL GPU rSVD (`gpu = 1` or `2`). |
| Post-quantum backup & sync | Pure C17 `ML-KEM-1024` (FIPS 203) + `ChaCha20-Poly1305` (RFC 8439, AVX2) + `SHA3-512` (`XKSMENC3`) wrapping single-file `.art` snapshots (`ARTARC01` + `SHA3-512` trailer). Supports `xksm backup`, `xksm restore`, `xksm sync`, `xksm merge`, `xksm export --format jsonl\|md\|tree\|db --encrypt`, zero-password GitHub private `-keys` escrow, and `--schedule hourly\|daily\|weekly\|off`. |
| Persistent config | `~/.config/xks-memory/config.ini` shared across CLI, hooks, MCP, and `xksm-tui` Tab `8 Config & Tuning` (environment variables override `config.ini`). |
| Migration & parity | Standalone `artichoke` tool (the ONLY binary linking `libsqlite3`, opened strictly read-only): `port`, 4-stage `verify-parity`, `inspect`, and `bench`. |
| 8-Tab Rust TUI | `xksm-tui`: zero external crates (std only, MSRV 1.75), zero SQLite linkage, zero-syscall `mmap` superblock generation polling, 8 full interactive tabs covering every operational workflow without touching a shell or LLM. |

## How it works

```
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ AGENT HARNESSES (this machine, isolated namespaces; opt-in cross_harness = project|all)  ║
║ ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐ ┌───────────────────────┐ ║
║ │ Claude Code      │ │ AGY plugin       │ │ omp extension    │ │ Cursor / Generic CLI  │ ║
║ │ hooks + MCP      │ │ PreInvocation+MCP│ │ hooks + MCP      │ │ xksm hook / turn      │ ║
║ └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘ └───────────┬───────────┘ ║
╚══════════╪════════════════════╪════════════════════╪═══════════════════════╪═════════════╝
           ▼                    ▼                    ▼                       ▼
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ xksm CLI + libxksm + xksm-tui (C17 + Rust std, ZERO SQLite, 2x4-core pools, config.ini)  ║
║ 4-Tier F16 VEX SIMD: avx2+fma+f16c -> sse3+f16c -> sse3 -> scalar | SHA-NI + AVX2 AEAD   ║
║ ┌──────────────────────────────────────┐  ┌────────────────────────────────────────────┐ ║
║ │ store a turn (flock serialized)      │  │ recall for a turn (lock-free MVCC)         │ ║
║ │ exact time, role, session, chunk     │  │ native lex.inv BM25 (1.022 ms, 5.7x FTS5)  │ ║
║ │ SHA-256 + SHA3-512, F16 fold-in      │  │ + F16 VEX scan (0.442 ms, 56.06 GFLOP/s)   │ ║
║ │ live mirror to session .md files     │  │ RRF k=60, MMR, recency, per-session cap    │ ║
║ └──────────────────┬───────────────────┘  └─────────────────────┬──────────────────────┘ ║
║                    ▼                                            ▼                        ║
║ ┌──────────────────────────────────────────────────────────────────────────────────────┐ ║
║ │ ~/XKS-memories/.index/agents.art/ (Artichoke MVCC, SHA3-512 super.0/super.1, 330 MiB)│ ║
║ │  meta_hot.idx (64B) | vectors.f16 (L3-resident) | lex.inv | vocab.f16 | hashes.idx   │ ║
║ │  text.slab (zero-overwrite delete) | sources.{idx,slab} | sessions.idx | kv.bin      │ ║
║ │ ~/XKS-memories/.backups/*.art (ARTARC01 + ML-KEM-1024 + ChaCha20-Poly1305 + SHA3)    │ ║
║ └──────────────────────────────────────────────────────────────────────────────────────┘ ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
  offline, once (optional): tools/port_build + embedding model -> semantic port (.port)
  legacy migration (optional): artichoke port agents.xksm agents.art && artichoke verify-parity
```

## Install and requirements

Runtime requirements (zero SQLite needed for `libxksm`, `xksm`, or `xksm-tui`):
- C17 compiler (`gcc` or `clang`)
- CMake >= 3.20
- Optional: Ninja, **Rust / Cargo >= 1.75** for `xksm-tui` (zero external crates, offline
  build; if Cargo is missing or < 1.75, `tools/install.sh` warns and installs `xksm` with
  `-DXKSM_TUI=OFF`)
- Optional: `libsqlite3-dev` / `sqlite-devel` **only** if building the standalone `artichoke`
  SQLite->Artichoke migration tool (`-DXKSM_ARTICHOKETOOL=ON`, auto-detected when SQLite headers
  are present)
- Optional: OpenCL headers/ICD for opt-in GPU rSVD

```sh
sudo pacman -S --needed base-devel cmake ninja rust                # Arch, CachyOS (+ sqlite for artichoke port)
sudo apt install build-essential cmake ninja-build cargo           # Ubuntu 24.04+, Debian 12/13+ (+ libsqlite3-dev for artichoke port)
sudo dnf install gcc cmake ninja-build cargo                       # Fedora (+ sqlite-devel for artichoke port)
```

Installer options:

```sh
tools/install.sh --check                      # verify build requirements only
tools/install.sh                              # build, run all tests, install to ~/.local, wire agents
tools/install.sh --backfill                   # also import existing Claude Code and AGY transcripts
tools/install.sh --port FILE                  # also record an offline semantic port in the store
tools/install.sh --prefix /opt/xksm --no-test # custom prefix (stamped into wrappers, works off PATH)
tools/install.sh --uninstall                  # remove binaries, libs, plugin links; keeps ~/XKS-memories
```

Static zero-glibc Linux x86_64 builds (`musl`, no SQLite amalgamation required):

```sh
tools/build-static-linux.sh
```

What gets installed:

| Path | Contents |
|---|---|
| `$PREFIX/bin/xksm`, `$PREFIX/bin/xksm-tui` | Zero-SQLite CLI and 8-tab terminal interface |
| `$PREFIX/bin/artichoke` | Optional standalone SQLite->Artichoke migration, parity, inspect, and benchmark CLI |
| `$PREFIX/share/xks-memory/claude-code/` | Claude Code marketplace + plugin |
| `$PREFIX/share/xks-memory/agy/`, `~/.gemini/config/plugins/xks-memory/` | AGY native plugin (hooks, MCP wrapper, skill) |
| `$PREFIX/share/xks-memory/omp/` | `omp` extension (`xks-memory.ts`) and MCP template |
| `$PREFIX/share/xks-memory/cursor/` | Cursor 3.30+ hooks config, wrapper, and guide |
| `$PREFIX/lib/libxksm.a`, `$PREFIX/include/xksm.h` | Zero-SQLite static C library and public C ABI header |
| `~/.config/xks-memory/config.ini` | Persistent shared configuration for CLI, hooks, MCP, and TUI |
| `~/XKS-memories/` (`$XKSM_HOME`) | Your private data (mode `700`), never inside the repo or prefix |

## Migration from SQLite (`artichoke`)

`artichoke` is the **only** binary in the workspace that links `libsqlite3`, and it opens source
`.xksm` SQLite databases strictly read-only (`SQLITE_OPEN_READONLY`).

```sh
artichoke port <src.xksm> <dst_dir>                         # lossless port into Artichoke store directory
artichoke verify-parity <src.xksm> <dst_dir> [--queries N]  # 4-stage mathematical parity proof
artichoke inspect <dst_dir>                                 # superblocks, slab sizes, SHA3-512, counts
artichoke bench <dst_dir> [--queries N] [--threads T]       # F16 VEX vector + BM25 throughput benchmark
```

Measured lossless port on Ryzen 7 5800X (`96,910` real memories, `53,773` sources, `55,112` KV
entries, `154` sessions): `7.12s` total (`lex.inv` built in `0.60s`), `0` mismatches across all
4 parity stages. You can also run migration and parity verification interactively from `xksm-tui`
Tab `5 Store & Migration`.

## CNSA 2.0 backup, restore, sync, and export

Artichoke snapshots pack the entire consistent MVCC store into a single `.art` archive
(`ARTARC01` header + authenticated `SHA3-512` trailer, mode `600`) and wrap it in a pure C17
post-quantum `XKSMENC3` container (`ML-KEM-1024` FIPS 203 Category 5 + `ChaCha20-Poly1305` RFC 8439
+ `SHA3-512`).

```sh
xksm backup                                                   # atomic .art snapshot in ~/XKS-memories/.backups/
xksm backup /path/to/snapshot.art                             # atomic snapshot to an explicit path
xksm backup --verify /path/to/snapshot.art                    # verify ARTARC01 SHA3-512 + every memory digest
xksm backup --github                                          # CNSA 2.0 encrypted GitHub backup + private -keys escrow
xksm backup --schedule hourly|daily|weekly|off                # automated scheduled backups
xksm restore /path/to/snapshot.art                            # restore snapshot and rebuild mirrors
xksm restore --github                                         # zero-password recovery via gh auth login + -keys escrow
xksm sync                                                     # bi-directional private GitHub sync
xksm merge /path/to/other.art                                 # idempotent merge (dedup by ns + SHA-256)
xksm export --format jsonl|md|tree|db --to PATH --encrypt     # CNSA 2.0 encrypted disk export (+ .sha3-512 sidecar)
xksm export --decrypt --from FILE --to PATH                   # decrypt an encrypted export
```

Details and full recovery walkthrough: [docs/INSTALL.md](docs/INSTALL.md).

## Persistent configuration (`config.ini`)

`~/.config/xks-memory/config.ini` is loaded by `xksm`, all agent hooks, `xksm mcp`, and
`xksm-tui` Tab `8 Config & Tuning`. Environment variables always override `config.ini` for
per-command testing.

Supported keys:
`turn_recall_min`, `turn_recall_max`, `turn_recall_k`, `turn_recall_budget`,
`turn_recall_floor`, `turn_recall_cooldown`, `max_per_session`, `mmr_max_cos`, `recency_days`,
`cross_harness` (`off|project|all`), `threads`, `embed_threads`, `cache_percent`,
`auto_rebuild_threshold`, `github_repo`, `backup_schedule`.

## The 8-tab terminal interface (`xksm-tui`)

`xksm-tui [STORE]` (default: `$XKSM_STORE`, else `~/XKS-memories/.index/agents.art`;
`xksm-tui --version` prints binary, library, and active F16 SIMD tier). Zero external Rust
crates (std only, MSRV 1.75), zero SQLite linkage, zero-syscall `mmap` superblock generation
monitoring, and background worker threads for slow operations. Every operational workflow lives
inside the TUI so zero LLM setup is ever needed:

| Tab | Capabilities |
|---|---|
| `1 Sessions` | Harness filter, live turn preview, full detail with live `SHA-256` + `SHA3-512` checks, forget session, Markdown export |
| `2 Recall & Explain` | Hybrid recall or native BM25 search, time bounds (`--since`/`--before`), cross-harness toggle, sort order, `E` Explain Gate trace (`vcos`, `bm25`, `rrf`, PASS/DROP reasons) |
| `3 Memories` | Namespace browser with vector coverage, newest-first paging, `SHA-256` + `SHA3-512` verification, delete (zero-overwrite), import (text/MD/JSON/JSONL/CSV) |
| `4 Semantic & Engine` | Active Artichoke F16 SIMD tier, L3 cache residency metrics, slab size breakdown, native `lex.inv` BM25 rebuild, `vocab.f16` semantic rebuild/update, semantic port management |
| `5 Store & Migration` | Store metadata, permissions, SQLite (`.xksm`) -> Artichoke (`.art/`) migration wizard, full `SHA-256` + `SHA3-512` Verify, Mirror rebuild, `xksm doctor` diagnostics |
| `6 Backup, CNSA 2.0 & Sync` | Local `.art` & GitHub CNSA 2.0 backups, `-keys` private escrow status, bi-directional sync, encrypted disk export wizard (`jsonl\|md\|tree\|db`), ML-KEM-1024 key manager, backup scheduler, restore & merge |
| `7 Harnesses & Setup` | One-key install, wire, pause/resume, and uninstall for Claude Code, AGY, `omp`, and Cursor |
| `8 Config & Tuning` | Live interactive editor for `~/.config/xks-memory/config.ini` covering all 16 persistent keys |

## Recall accuracy

Ground truth: 50 private questions over 2,856 real notes (25 term queries, 25 paraphrase
queries; `benchmarks/eval_retrieval.c`). One question equals 0.04 recall resolution.

Current engine (function words dropped from ANY lexical queries):

| Configuration | Term r@1 | Term r@10 | Term MRR | Para r@1 | Para r@10 | Para MRR |
|---|---|---|---|---|---|---|
| BM25 only | 0.880 | 1.000 | 0.923 | 0.280 | 0.480 | **0.322** |
| Hybrid, no port | 0.880 | 1.000 | 0.920 | 0.240 | 0.400 | 0.272 |
| **Hybrid + port v2, every word (default)** | 0.800 | 1.000 | 0.860 | 0.160 | **0.520** | 0.251 |

Reference comparison (stop words kept, same 50-question set):

| Configuration | Model at query time | Term MRR | Para MRR | Para r@10 |
|---|---|---|---|---|
| nomic-embed-text-v2-moe Q4_0, vectors only | yes | 1.000 | 0.321 | 0.600 |
| nomic + BM25 hybrid | yes | 0.980 | 0.404 | 0.560 |
| BM25 only | no | 0.923 | 0.224 | 0.440 |
| Word-vector table only | no | 0.887 | 0.192 | 0.320 |
| Hybrid + port v2, every word | no | 0.860 | 0.213 | 0.480 |

Artichoke F16 VEX vector parity vs F32 ground truth (96,893 active 128-dim vectors, 100 queries):
`max |dcos| = 0.000189`, `Recall@10 = 0.9960`. Native `lex.inv` Okapi BM25 top-10 overlap vs
SQLite FTS5: `94.0%`.

## Benchmarks

AMD Ryzen 7 5800X (8 cores, 32 MiB L3 cache), 32 GB RAM, NVMe.

### v0.6.0 Artichoke ground truth (`96,910` real memories / `96,893` active 128-dim vectors)

| Metric | Artichoke (`v0.6.0`) | Legacy SQLite | Delta / Parity |
|---|---|---|---|
| On-disk store size | `330.23 MiB` | `426.41 MiB` | `-22.6%` |
| Active F16 scan working set | `24.22 MiB` (`vectors.f16`) + `6.05 MiB` (`meta_hot.idx`) = `30.27 MiB` | Separate `.vidx` + SQLite pages | Fits inside 32 MiB L3 cache |
| F16 VEX vector scan (4 threads) | `0.442 ms/query` (`56.06 GFLOP/s`) | -- | `max \|dcos\| = 0.000189`, `Recall@10 = 0.9960` (100 queries) |
| F16 VEX vector scan (1 thread) | `1.500 ms/query` (`16.53 GFLOP/s`) | -- | 4-row `art_dot4_f16_f32` + software prefetch |
| Native Okapi BM25 (`lex.inv`) | `1.022 ms/query` | `5.842 ms/query` (FTS5) | `5.7x` faster, `94.0%` top-10 overlap |
| Lossless SQLite -> Artichoke port | `7.12s` total (`lex.inv` in `0.60s`) | -- | `0` mismatches (`96,910` memories, `53,773` sources, `55,112` KV, `154` sessions) |

### Additional measured engine baselines ([reports/](reports/))

| Operation | Measured result |
|---|---|
| Word-vector table build, 150,973 memories (18.7 M tokens, 152,574 vocab) | 11.02 s on 4 embedding threads (22.31 s on 1 thread) |
| RAM cache hit | 0.12 to 0.20 us |
| SHA-256 (SHA-NI) | 2.369 GB/s (6.0x scalar) |

## Privacy and data

- Local-first: zero background telemetry, zero accounts, zero network access during normal
  operation. The only network commands are explicit `xksm backup --github`, `xksm restore --github`,
  and `xksm sync`, which verify every target GitHub repository (including `<owner>/<repo>-keys`)
  is private before pushing and encrypt payloads with `ML-KEM-1024 + ChaCha20-Poly1305 +
  SHA3-512` by default.
- Store directories, slabs, `.art` backups, and exports are created mode `600` inside mode-`700`
  directories.
- Deleting a memory or forgetting a session performs true physical zero-overwrite secure-delete
  on `text.slab`, clears metadata/vector slots, removes mirror files, and updates the MVCC
  superblock atomically.

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build && ctest --test-dir build --output-on-failure
```

Verification suite includes:
- C17 unit & integration tests (Artichoke MVCC storage, F16 VEX 4-tier SIMD parity, native
  `lex.inv` BM25, post-quantum `ML-KEM-1024`/`ChaCha20-Poly1305`/`SHA3-512`, SHA-256, `config.ini`,
  memory, cache, import, structured, agents, hybrid, linalg, semantic, backup/merge/export,
  optional OpenCL) plus `cli_harness`
- AddressSanitizer + UndefinedBehaviorSanitizer (`build-asan`) and ThreadSanitizer (`build-tsan`),
  zero `-Werror` warnings
- Rust TUI unit tests (`tui_unit`), Clippy (`cargo clippy --offline --locked -- -D warnings`),
  and headless golden + regression screen suite (`xksm-tui`)
- End-to-end isolated installer smoke test (`tests/install_smoke.sh`) and full clean-clone /
  tarball release check (`tools/release-check.sh`)

Contributor guidelines: [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Cross-distro install, static `musl` build, `artichoke` migration, CNSA 2.0 backup/restore/sync/export, uninstall |
| [docs/EMBEDDING.md](docs/EMBEDDING.md) | Count-based semantic model (`vocab.f16`), F16 VEX SIMD, native `lex.inv` BM25, offline semantic port, hybrid recall |
| [docs/AGENTS_INTEGRATION.md](docs/AGENTS_INTEGRATION.md) | Claude Code, AGY, omp, Cursor, generic CLI, `agents.art/` layout, `config.ini`, thread pools |
| [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) | Architectural decisions D1-D36 with ground-truth measurements |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Module map, Artichoke layout, invariants, and test coverage |
| [ROADMAP.md](ROADMAP.md) | Phases and verification state |
| [CHANGELOG.md](CHANGELOG.md) | Release history through `0.6.0` |

## Scope

XKS-Memory processes only what you or your configured agent harness hands to it. It does not
watch arbitrary files, capture network traffic, or read anything outside its explicit inputs.
License: MIT.
