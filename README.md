# XKS-Memory

Offline, local, long-term memory for AI coding agents and language models. Every turn of an
agent session is stored on your machine with its exact timestamp and embedded on the host CPU
without a neural network. Related earlier turns are recalled into every agentic turn. Nothing
leaves your machine unless you explicitly run a private backup.

- **Pure Host-CPU Engine:** C17 library `libxksm` (`include/xksm.h`), SQLite (WAL + FTS5
  secure-delete) as the authoritative store, runtime CPUID-dispatched SIMD
  (`AVX2+FMA3` -> `SSSE3+SSE3` -> `scalar`) plus SHA-NI SHA-256, and two 4-core POSIX thread
  pools. Zero specialized accelerator hardware required.
- **Agents:** Claude Code plugin (hooks + MCP), Antigravity CLI (`agy`) native plugin (hooks +
  MCP + skill), `omp` extension (per-turn hooks + MCP), Cursor 3.30+ hooks, and generic CLI
  commands for any other harness. Every harness is strictly isolated in its own namespace.
- **Interfaces:** `xksm` CLI (`doctor`, `backup`, `restore`, `merge`, `recall`, `search`,
  `verify`, `mcp`) and `xksm-tui` (Rust, MSRV 1.75, zero third-party crates, portable C17 POSIX
  terminal shim, 6 views including live-safe Backup & Export).
- **Embedding:** count-based PPMI + randomized SVD word-vector table learned from your own
  store, plus an optional offline "semantic port" of static word relations. Zero neural models
  run at query time ([docs/EMBEDDING.md](docs/EMBEDDING.md)).

## Quickstart (3 steps)

```sh
git clone https://github.com/Lasimeri/XKS-Memory && cd XKS-Memory
tools/install.sh                 # 1. check deps, build Release, run full tests, install & wire harnesses
xksm doctor                      # 2. verify binary, SIMD tier, store permissions, and agent hooks
xksm backup --github             # 3. optional: create an enforced-private GitHub backup repo
```

Uninstall cleanly at any time (never touches your memories in `~/XKS-memories`):

```sh
tools/install.sh --uninstall
```

## Contents

1. [Supported agents](#supported-agents)
2. [Working today](#working-today)
3. [How it works](#how-it-works)
4. [Install and requirements](#install-and-requirements)
5. [Backup, restore, and merge](#backup-restore-and-merge)
6. [The terminal interface](#the-terminal-interface)
7. [Recall accuracy](#recall-accuracy)
8. [Benchmarks](#benchmarks)
9. [Privacy and data](#privacy-and-data)
10. [Build and test](#build-and-test)
11. [Documentation](#documentation)

## Supported agents

| Agent | Integration | Installed by `tools/install.sh` | Namespaces |
|---|---|---|---|
| **Claude Code** | Plugin (`hooks.json`: `UserPromptSubmit`, `PostToolUse`, sync `PreCompact`, async `Stop`, `SessionEnd` + MCP server) | Auto-registered (`--no-claude` to skip) | `claude-code`, `claude-code-trace` |
| **Antigravity CLI (`agy`)** | Native plugin (`integrations/agy/`: `PreInvocation`, `PostToolUse`, `Stop`, `xksm-agy-mcp`, `SKILL.md`) | Atomic staged install + `--strict` validate (`--no-agy` to skip) | `agy`, `agy-trace` |
| **omp** | Extension (`xks-memory.ts`: `before_agent_start`, `tool_result`, `session_compact`, `context`, `message_end`, `agent_end` + MCP) | Auto-linked + non-clobbering `mcp.json` merge (`--no-omp` to skip) | `omp`, `omp-trace` |
| **Cursor (3.30+)** | Hooks (`integrations/cursor/hooks.json` + `xksm-cursor-hook`: `beforeSubmitPrompt`, `postToolUse`, `preCompact`, `stop`, `sessionEnd`) | Installed to `$PREFIX/share/xks-memory/cursor/` (`--no-cursor` to skip) | `cursor`, `cursor-trace` |
| **Any other harness** | Generic CLI (`xksm turn`, `xksm context --turn`, `xksm mcp --harness NAME`) | Always available via `xksm` | `NAME`, `NAME-trace` |

## Working today

| Area | What it does |
|---|---|
| Per-turn recall | Every turn is stored (prompts, assistant text, tool calls/inputs, tool results, thinking) with microsecond timestamps and folded into the vector index immediately. Related prior-session turns of the same harness are recalled on every agentic step with session cooldown dedup and automatic compaction reset. |
| Host-CPU SIMD | Runtime CPUID dispatch selects `avx2+fma`, `ssse3+sse3`, or portable `scalar` kernels for vector scans, square-lattice int8 dots, and rSVD linear algebra, plus SHA-NI / scalar SHA-256. Query active tier via `xksm doctor`, `xksm-tui --version`, or `xksm_simd_name()`. |
| Recall | Hybrid: BM25 on the typed query (function words dropped in ANY mode), fused via RRF (`k = 60`) with a square-lattice int8 vector scan + exact f32 rerank over a port-expanded query. Degrades gracefully without a port or word-vector table. |
| Embedding | Count-based PPMI over word co-occurrence, randomized SVD on the host CPU, SIF memory vectors minus first PC. Rebuilds automatically at +25 % store growth; new turns fold in immediately (`xksm_semantic_update`). Optional OpenCL GPU rSVD (`gpu = 1` or `2`). |
| Backup & recovery | Live-safe atomic snapshots via `VACUUM INTO` (`sqlite3_backup` fallback, mode `600`), SHA-256 verification (`xksm backup --verify`), idempotent dedup merge (`xksm merge`), restore (`xksm restore`), and enforced-private GitHub backup (`xksm backup --github`). |
| Import | Text, Markdown, JSON, JSONL, CSV. Structured records render as `path: value` lines; strict RFC parsers report line and column on error; original bytes stay stored as evidence. |
| Threads | Two 4-core POSIX thread pools per process: recall (vector scans, port expansion) and embedding (co-occurrence, PPMI, SVD, memory vectors). BM25 runs concurrently on a second read connection. Configurable 1..128 via `XKSM_THREADS` and `XKSM_EMBED_THREADS`. |
| Storage | SQLite (WAL, FTS5 secure-delete), schema v4 with ordered migrations, SHA-256 content hashes, per-namespace dedup, Tier-1 RAM record cache (5 to 50 % of records), memory-mapped `.vidx-*` and `.ptgt` derived index snapshots. |
| Terminal interface | `xksm-tui`: 6 views (`1 Sessions`, `2 Search`, `3 Memories`, `4 Embedding`, `5 Store`, `6 Backup`), live 200 ms change polling, background workers for slow jobs (`b`, `V`, `B`), empty-store onboarding, SHA-256 audit, session export to `$XKSM_HOME/.exports/` (mode `600`). |

## How it works

```
╔══════════════════════════════════════════════════════════════════════════════════════╗
║ AGENT HARNESSES (this machine, isolated namespaces)                                  ║
║ ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐ ┌───────────────────┐ ║
║ │ Claude Code      │ │ AGY plugin       │ │ omp extension    │ │ Cursor / Generic  │ ║
║ │ hooks + MCP      │ │ PreInvocation+MCP│ │ hooks + MCP      │ │ xksm hook / turn  │ ║
║ └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘ └─────────┬─────────┘ ║
╚══════════╪════════════════════╪════════════════════╪═════════════════════╪═══════════╝
           ▼                    ▼                    ▼                     ▼
╔══════════════════════════════════════════════════════════════════════════════════════╗
║ xksm CLI + libxksm (C17, host-CPU AVX2+FMA3 / SSSE3+SSE3 / scalar, 2x4-core pools)   ║
║ ┌────────────────────────────────────┐  ┌──────────────────────────────────────────┐ ║
║ │ store a turn                       │  │ recall for a turn                        │ ║
║ │ exact time, role, session          │  │ BM25 on typed query (concurrent thread)  │ ║
║ │ chunk, SHA-256, dedup, fold-in     │  │ + lattice scan, port-expanded query      │ ║
║ │ live mirror to session .md files   │  │ RRF k = 60, same harness, cooldown dedup │ ║
║ └─────────────────┬──────────────────┘  └────────────────────┬─────────────────────┘ ║
║                   ▼                                          ▼                       ║
║ ┌──────────────────────────────────────────────────────────────────────────────────┐ ║
║ │ ~/XKS-memories/.index/agents.xksm (SQLite WAL, mode 600): memories, FTS5, vecs   │ ║
║ │ ~/XKS-memories/HARNESS/YYYY-MM-DD_HHMMSS_SESSION/: session.md + per-turn .md     │ ║
║ │ ~/XKS-memories/.backups/ (VACUUM INTO snapshots, 600) & .exports/ (Markdown 600) │ ║
║ └──────────────────────────────────────────────────────────────────────────────────┘ ║
╚══════════════════════════════════════════════════════════════════════════════════════╝
  offline, once (optional): tools/port_build + embedding model -> semantic port file
```

## Install and requirements

Requirements:
- C17 compiler (`gcc` or `clang`)
- CMake >= 3.20
- **SQLite >= 3.42** with FTS5 (`libsqlite3-dev` / `sqlite-devel` / `sqlite`) and `sqlite3` CLI (for tests).
  Note: Debian 12 (SQLite 3.40) and Ubuntu 22.04 (SQLite 3.37) need a local SQLite >= 3.42
  build via `CFLAGS`/`LDFLAGS` (printed automatically by `tools/install.sh --check`); Ubuntu
  24.04+, Debian 13+, Arch, and Fedora ship SQLite >= 3.42 natively.
- Optional: Ninja, **Rust / Cargo >= 1.75** for `xksm-tui` (zero external crates, offline
  build; if Cargo is missing or < 1.75, `tools/install.sh` warns and installs `xksm` with
  `-DXKSM_TUI=OFF`), OpenCL headers/ICD for opt-in GPU rSVD.

```sh
sudo pacman -S --needed base-devel cmake ninja sqlite rust                         # Arch, CachyOS
sudo apt install build-essential cmake ninja-build libsqlite3-dev sqlite3 cargo     # Ubuntu 24.04+, Debian 13+
sudo dnf install gcc cmake ninja-build sqlite-devel sqlite cargo                    # Fedora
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

What gets installed:

| Path | Contents |
|---|---|
| `$PREFIX/bin/xksm`, `$PREFIX/bin/xksm-tui` | CLI and terminal interface |
| `$PREFIX/share/xks-memory/claude-code/` | Claude Code marketplace + plugin |
| `$PREFIX/share/xks-memory/agy/`, `~/.gemini/config/plugins/xks-memory/` | AGY native plugin (hooks, MCP wrapper, skill) |
| `$PREFIX/share/xks-memory/omp/` | `omp` extension (`xks-memory.ts`) and MCP template |
| `$PREFIX/share/xks-memory/cursor/` | Cursor 3.30+ hooks config, wrapper, and guide |
| `$PREFIX/lib/libxksm.a`, `$PREFIX/include/xksm.h` | Static C library and public C ABI header |
| `~/XKS-memories/` (`$XKSM_HOME`) | Your private data (mode `700`), never inside the repo or prefix |

## Backup, restore, and merge

Never copy a live SQLite WAL database with plain `cp`. Always use the live-safe atomic backup
commands (based on `VACUUM INTO` with `sqlite3_backup` fallback, created mode `600`):

```sh
xksm backup                                   # atomic snapshot to ~/XKS-memories/.backups/
xksm backup /path/to/snapshot.xksm            # atomic snapshot to an explicit path
xksm backup --verify /path/to/snapshot.xksm   # recompute every SHA-256 inside a snapshot
xksm backup --github                          # enforced-private GitHub backup repo (via gh CLI)
xksm restore /path/to/snapshot.xksm           # restore a verified snapshot and rebuild mirrors
xksm merge /path/to/other.xksm                # idempotently merge another store (dedup by ns + SHA-256)
```

Details and full recovery walkthrough: [docs/INSTALL.md](docs/INSTALL.md).

## The terminal interface

`xksm-tui [STORE]` (default: `$XKSM_STORE`, else `~/XKS-memories/.index/agents.xksm`;
`xksm-tui --version` prints binary, library, and active SIMD tier). Six views; `?` shows every
key. Opens directly on the newest session with live 200 ms change polling (`xksm_change_counter`).
Slow actions (`b` rebuild, `V` verify, `B` backup) run on a background worker thread so the UI
never freezes and displays live elapsed time.

| View | Keys |
|---|---|
| `1 Sessions` | `h` cycle harness, `Enter` turns / full detail with live SHA-256 verification, `x` forget session (shows exact turn + memory count), `e` export to `$XKSM_HOME/.exports/` (mode `600`) |
| `2 Search` | `/` query, `m` recall (words + meaning) or words (BM25), `o` newest / best first, `s` scope (dialogue, + trace, everything), `d` delete memory |
| `3 Memories` | Namespace browser with embedding coverage; `Enter` newest first (paged by 200), `d` delete, `i` import text/Markdown/JSON/JSONL/CSV |
| `4 Embedding` | Word-vector table & port status, per-namespace coverage; `b` rebuild table (background), `u` embed missing memories, `p` set port |
| `5 Store` | Store path, schema, active host-CPU SIMD tier, size, permissions, RAM cache stats, per-harness counts; `P` pause/resume logging, `V` verify every SHA-256 (background) |
| `6 Backup` | Local live-safe backup list (`.backups/`); `B` local backup (background), `V` verify selected backup, `M` merge from backup, `X` export selected session; notes `xksm backup --github` |
| Everywhere | `n` add note, `a` live updates on/off, `r` reload, `Tab` / `1`-`6` switch views, `q` quit |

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

## Benchmarks

AMD Ryzen 7 5800X (8 cores), 32 GB RAM, NVMe (RTX 3090 Ti only for opt-in GPU rSVD and
offline port build). Raw data and commands: [reports/](reports/).

| Operation | Measured result |
|---|---|
| `UserPromptSubmit` hook (recall + store + fold-in), 150,951 memories | 0.17 to 0.18 s (3 runs), RSS 573 MB (mostly shared mappings) |
| `Stop` hook (async) | 0.13 s |
| `xksm context`, 150,951 memories | 0.14 s concurrent (BM25 + vector), 0.16 to 0.18 s sequential |
| Backfill 66 Claude Code transcripts (1.35 GB, 320,503 lines) | 35.96 s incl. table build (96,193 turns, 150,951 memories, 0 parse errors) |
| Vector index load, 150,934 vectors | 0.031 s from mmap snapshot (vs 0.211 s SQLite); warm scan 0.0006 s |
| BM25 depth 50, 150,951 memories | 0.039 s with stop words dropped (vs 0.212 s kept) |
| Word-vector table build, 150,973 memories (18.7 M tokens, 152,574 vocab) | 11.02 s on 4 embedding threads (22.31 s on 1 thread) |
| Lattice int8 scan + exact f32 rerank | 2.90 to 3.09x faster than exact f32 scan at recall@10 1.0 |
| RAM cache hit | 0.12 to 0.20 us (vs 3.6 to 3.7 us SQLite) |
| Batched insert | 14,000 to 15,700 memories/s |
| SHA-256 (SHA-NI) | 2.369 GB/s (6.0x scalar) |

## Privacy and data

- Local-first: zero background telemetry, zero accounts, zero network access during normal
  operation. The only network command is explicit `xksm backup --github`, which verifies the
  target GitHub repository is private before pushing.
- Store files, backups, and exports are created mode `600` inside mode-`700` directories.
- Deleting a memory or forgetting a session uses FTS5 secure-delete and immediately unlinks
  derived `.vidx-*` / `.ptgt` snapshots so deleted vectors do not remain on disk.

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build && ctest --test-dir build --output-on-failure
```

Verification suite includes:
- C17 unit & integration tests (schema, SHA-256, memory, cache, import, structured, agents,
  vector SIMD parity across AVX2/SSSE3/scalar, search, lexical, vecstore, hybrid, linalg,
  semantic, backup/merge, optional OpenCL) plus `cli_harness`
- AddressSanitizer + UndefinedBehaviorSanitizer (`build-asan`) and ThreadSanitizer (`build-tsan`),
  zero `-Werror` warnings
- Rust TUI unit tests (`tui_unit`), Clippy (`cargo clippy --offline --locked -- -D warnings`),
  and headless golden + regression screen suite (`tui_golden`)
- End-to-end isolated installer smoke test (`tests/install_smoke.sh`) and full clean-clone /
  tarball release check (`tools/release-check.sh`)

Contributor guidelines: [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md), [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Cross-distro install, SQLite/Cargo requirements, backup/restore/merge, uninstall |
| [docs/EMBEDDING.md](docs/EMBEDDING.md) | Count-based semantic model, offline semantic port, hybrid recall, parameters |
| [docs/AGENTS_INTEGRATION.md](docs/AGENTS_INTEGRATION.md) | Claude Code, AGY, omp, Cursor, generic CLI, data layout, thread pools |
| [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) | Architectural decisions D1-D33 with measurements |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Module map, invariants, and test coverage |
| [ROADMAP.md](ROADMAP.md) | Phases and verification state |
| [CHANGELOG.md](CHANGELOG.md) | Release history through `0.4.0` |

## Scope

XKS-Memory processes only what you or your configured agent harness hands to it. It does not
watch arbitrary files, capture network traffic, or read anything outside its explicit inputs.
License: MIT.
