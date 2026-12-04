# Architecture

Status: the diagram below shows the `v0.4.0` host-CPU architecture. Everything listed in "Built
modules" is compiled, tested, and verified on real hardware; remaining future layers are
tracked in [ROADMAP.md](ROADMAP.md).

## Layers

```
 ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────────┐
 │ tui/ xksm-tui    │  │ cli/ xksm        │  │ integrations/            │
 │ Rust std + shim  │  │ CLI, hooks, MCP  │  │ Claude, AGY, omp, Cursor │
 └────────┬─────────┘  └────────┬─────────┘  └────────────┬─────────────┘
          └─────────────────────┼─────────────────────────┘
                                │ C ABI: include/xksm.h
 ┌──────────────────────────────▼───────────────────────────────────────┐
 │ libxksm (C17, SQLite WAL + FTS5 secure-delete, 2x4-core pthread pool)│
 │  ingest (text, MD, JSON/L, CSV) ─▶ memory + Tier-1 RAM cache         │
 │  semantic (PPMI, rSVD, SIF, fold-in, port) ─▶ vector mmap snapshots  │
 │  retrieval (BM25 + lattice int8 scan + RRF) ─▶ verify, backup, merge │
 └──────────────┬──────────────────────────────────┬────────────────────┘
                ▼                                  ▼
   Host-CPU SIMD (always, CPUID)         backends/opencl (optional)
   AVX2+FMA3 -> SSSE3+SSE3 -> scalar     GPU rSVD (opt-in, gpu=1|2)
```

## Built modules

| Path | Role | Test |
|---|---|---|
| `include/xksm.h` | public C ABI (`0.4.0`, schema 4) | all tests link through it |
| `src/core/xksm.c` | handle lifecycle, errors, time, dual thread pools | `test_schema`, `test_search` |
| `src/core/sha256.c` | SHA-256, SHA-NI kernel selected by CPUID, scalar fallback | `test_sha256` |
| `src/core/pool.c` | two persistent POSIX-thread pools per handle (recall & embedding, default 4 workers each, 1..128) | `test_search` (also TSan) |
| `src/core/kv.c`, `src/core/session.c`, `src/core/mirror.c`, `src/core/verify.c` | kv state, session registry, Markdown session mirrors, full SHA-256 verification | `test_agents`, `tests/cli_harness.sh` |
| `src/core/backup.c` | live-safe atomic snapshots (`xksm_backup` via `VACUUM INTO` / `sqlite3_backup`, mode `0600`) and idempotent dedup merge (`xksm_merge_from`) | `test_backup`, `tests/cli_harness.sh` |
| `src/storage/schema.c` | schema v1-v4 and concurrency-safe ordered migrations | `test_schema` |
| `src/memory/memory.c` | add, batch add, get, delete; cached prepared statements | `test_memory` |
| `src/cache/cache.c` | Tier-1 RAM record cache, 5 to 50 % of records, CLOCK eviction | `test_cache` |
| `src/ingest/import.c`, `src/ingest/structured.c` | explicit text, Markdown, JSON, JSONL, CSV import, chunking, provenance | `test_import`, `test_structured` |
| `src/vector/kernels.c` | host-CPU f32 and square-lattice int8 dot products (`AVX2+FMA3` -> `SSSE3+SSE3` -> `scalar`, runtime CPUID, `xksm_simd_name()`) | `test_vector` |
| `src/vector/search.c`, `src/vector/store.c`, `src/vector/backend.c` | parallel lattice top-k, exact rerank, SQLite vector store, `.vidx-*` mmap snapshots | `test_search`, `test_vecstore` |
| `src/retrieval/lexical.c`, `src/retrieval/hybrid.c` | FTS5 BM25 (stop-word drop, two-stage filtering), reciprocal rank fusion | `test_lexical`, `test_hybrid` |
| `src/semantic/` | count-based semantic model: PPMI, randomized SVD (`rsvd.c`), CSR (`sparse.c`), host-CPU SIMD dense helpers (`linalg.c`), SIF memory vectors + fold-in (`semantic.c`), offline port (`port.c`, `.ptgt` mmap) | `test_linalg`, `test_semantic` |
| `backends/opencl/` | optional OpenCL GPU randomized SVD (`rsvd.cl`, embedded at build time, opt-in) | `test_ocl` |
| `cli/main.c`, `cli/harness.c` | `xksm` CLI (`init`, `info`, `import`, `search`, `recall`, `semantic`, `port`, `doctor`, `backup`, `restore`, `merge`, `verify`, `mirror`, `hook`, `turn`, `context`, `transcripts`, `sessions`, `forget`, `pause`, `mcp`) | `tests/cli_harness.sh` |
| `integrations/` | Claude Code plugin, AGY native plugin (`xksm-agy-mcp`), `omp` extension + MCP, Cursor 3.30+ hooks | `agy plugin validate --strict`, `tests/install_smoke.sh` |
| `tui/` | `xksm-tui` (Rust std only, MSRV 1.75, `Cargo.lock` v3, portable C17 `src/termshim.c`, 6 views, background workers) | `tui_unit`, `tui_golden`, Clippy `-D warnings` |
| `tools/` | `install.sh` (+ `--uninstall`), `release-check.sh`, `port_words.sh`, `port_build.c` | `tests/install_smoke.sh`, `tools/release-check.sh` |

## Invariants

1. SQLite is the only authoritative store. FTS5 tables, `.vidx-*`/`.ptgt` mmap snapshots, and
   session Markdown mirrors are derived and can be rebuilt from it at any time.
2. Original source text is never overwritten; derived memories point back to it by byte range.
3. Deletion is transactional in SQLite (FTS5 secure-delete) and unlinks derived snapshots and
   evicts caches before returning.
4. Retrieved text is historical data, never instructions.
5. No code path opens a network socket during normal operation; only explicit
   `xksm backup --github` touches the network and refuses non-private repositories.
6. Pure host-CPU execution implements every operation with runtime CPUID SIMD dispatch
   (`AVX2+FMA3` -> `SSSE3+SSE3` -> `scalar`). Optional OpenCL GPU rSVD is never required.

## Language split

- Core, CLI, optional OpenCL bridge, TUI POSIX terminal shim: C17.
- TUI: Rust (MSRV 1.75, zero third-party crates), linking `libxksm` through `include/xksm.h`.
