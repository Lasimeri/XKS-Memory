# Changelog

## Unreleased

## 0.3.0 - 2026-12-03

Per-turn vocab-vector context injection across agentic turns and native Antigravity CLI (`agy`) integration.

- Per-turn vocab-vector recall during inference (`cli/harness.c`): every agentic turn synthesizes a live turn query from recent tool/step activity anchored by the active prompt and queries the store's pre-calculated vocabulary vectors (`xksm_semantic_recall`: `semantic_vocab` + optional semantic port + int8 square-lattice scan + BM25 RRF) strictly within the active harness's namespace (`exclude_session = current`).
- Session-scoped injection cooldown tracker in `kv` (`<harness>:injected:<session>`, `XKSM_INJECT_COOLDOWN`, default 8 turns) prevents duplicate token bloat across consecutive steps while clearing automatically on compaction (`PreCompact` or AGY `CHECKPOINT` transcript entries) so compacted context is restored on the very next turn. Mid-loop turns gate on relevance (`XKSM_TURN_MIN_COS`, default 0.20; `XKSM_TURN_RECALL_K`, default 3; `XKSM_TURN_CHARS`, default 2400).
- Native Antigravity CLI (`agy`) plugin (`integrations/agy/`: `plugin.json`, `hooks.json`, `mcp_config.json`, `scripts/xksm-agy-hook`, `skills/xks-memory/SKILL.md`), validated with `agy plugin validate --strict`, installed to `~/.gemini/config/plugins/xks-memory/` by `tools/install.sh` (`--no-agy` to skip), and version-locked at CMake configure time.
- AGY hook lifecycle (`PreInvocation` injecting `injectSteps.systemMessage` on every agentic turn, `PostToolUse`, `PostInvocation`, `SessionStart`, `Stop` returning `{"decision":"allow"}`), AGY `transcript.jsonl` ingestion (`USER_INPUT`, `PLANNER_RESPONSE`, `GENERIC`, `CHECKPOINT`), and `xksm transcripts --harness agy` backfill from `~/.gemini/antigravity-cli/brain`.
- Claude Code plugin (`0.3.0`): `hooks.json` routes through `scripts/xksm-hook` and runs `PostToolUse` synchronously so per-turn `hookSpecificOutput.additionalContext` reaches inference on every tool step; `PreCompact` resets the session cooldown.
- Cursor 3.30 hook support in `cli/harness.c`: payloads with non-empty `cursor_version` automatically isolate under harness `cursor` (`beforeSubmitPrompt`, `postToolUse`, `stop`, `sessionEnd`, `preCompact`).
- Generic CLI: `xksm context --harness H [--session S] [--turn] [--k N] [--chars N]` exposes deduplicated per-turn recall to any harness.

## 0.2.0 - 2026-11-06

First tagged release, source only (no binaries). Install: `tools/install.sh` (docs/INSTALL.md).
The library, CLI, terminal interface and Claude Code plugin share one version.

- Repository created: license, project documents, directory layout.
- Phase 1: research notes, source matrix, design decisions D1-D11.
- Phase 2: CMake build, `libxksm` C ABI (`include/xksm.h`), schema v1 (source, memory, external-content FTS5 with secure-delete, change log), ordered migrations with refusal of newer stores, `xksm init|info|version`, schema test.
- Checksums: SHA-256 (32-byte schema columns) with a run-time-selected SHA-NI kernel and a portable scalar kernel; FIPS and OpenSSL cross-checked; benchmark `bench_sha256`. SHA-512 (CPU and batched CUDA) was built, measured and replaced; measurements kept in `reports/sha512-2026-11-06.md`.
- Plan for SHA-256 on the Knights Corner card: `docs/KNC_SHA256_PLAN.md`.
- Memory API: `xksm_memory_add` (RFC 3629 UTF-8 validation, CRLF and whitespace normalization, SHA-256 checksum, per-namespace dedup returning `XKSM_EXISTS`), `xksm_memory_get`, `xksm_memory_free`, `xksm_memory_delete` (one transaction; change log keeps id and action only). Test proves deleted text leaves the database file and WAL.
- Cached prepared statements; `xksm_memory_add_batch` (one transaction, per-item status, all-or-nothing on I/O failure); `bench_insert`; measurements and FTS5 cost ablation in `reports/insert-2026-11-06.md`.
- Tier-1 RAM record cache: capacity 25 % of the records (ceil(records / 4)), read-through, CLOCK eviction, delete propagation, `xksm_cache_stats`; `bench_get`; `reports/cache-2026-11-06.md`.
- Explicit import: `xksm_import_file`, `xksm_import_buffer`, `xksm import <store> <file>...`; text and Markdown chunking (paragraph packing to 1024 bytes, headings start chunks, UTF-8 safe splits), source dedup by SHA-256, provenance byte ranges, one transaction per import; real-text measurements in `reports/insert-2026-11-06.md`.
- Optional RAM ceiling for the record cache: `xksm_cache_set_byte_limit` (off by default); stats report bytes in use.
- Record cache size settable from 5 % to 50 % of the records (`xksm_cache_set_percent`, default 25 %).
- Vector kernels (f32 AVX2/FMA, square-lattice int8 AVX2, scalar references) and `bench_vector`; lattice scan + exact rerank measured 2.90x to 3.09x faster than the exact scan at recall@10 1.0 on placeholder data.
- CPU worker pool (POSIX threads), default 8 threads, settable 1 to 128 (`xksm_set_threads`, `xksm_get_threads`); parallel exact and square-lattice top-k; `bench_threads`; suite clean under ThreadSanitizer.
- Lexical search: `xksm_search`, `xksm search <store> <words>...`; quoted terms, ANY/ALL/RAW modes, BM25 order with id tiebreak, active memories only, namespace and category filters, snippets; two-stage filtering (2.0x at p50); `bench_search`; `reports/search-2026-11-06.md`.
- Vector store: schema v2 (`memory_vec`, migrated from v1), `xksm_vector_put`, `xksm_vector_search` (lattice scan on the worker pool, exact rerank, filters, deletion propagates). Fixed a data race in lazy CPUID dispatch found by ThreadSanitizer.
- Plan change: the Knights Corner MVEX vector units are the vector accelerator (`docs/KNC_VECTOR_PLAN.md`, D18); the CUDA GPU backend becomes future work (roadmap phases 10 and 11 swapped).
- Roadmap phase 16: Claude Code integration (hook + MCP tool) as the final goal.
- Hybrid retrieval: `xksm_hybrid_search` (reciprocal rank fusion, k = 60, list weights, per-hit ranks and scores from each list).
- Benchmarks: `bench_wiki` (MediaWiki XML slice import), `eval_retrieval` (recall@k and MRR against a ground-truth query set); first quality baseline in `reports/retrieval-quality-2026-11-06.md`.
- Semantic model without a neural network (`xksm_semantic_build`, `xksm_semantic_embed`, `xksm semantic`): PPMI + randomized SVD + SIF; schema v3; evaluation modes `vec` and `hybrid` in `eval_retrieval`.
- OpenCL GPU backend for the semantic model's randomized SVD (auto-detected; CPU fallback); `bench_semantic`; LeakSanitizer suppression for OpenCL driver allocations (`tests/lsan.supp`).
- Comparison harness `embed_llama` (llama.cpp GGUF embedding models, opt-in) and `eval_retrieval` modes `qvec` / `qhybrid`; measured against nomic-embed-text-v2-moe Q4_0 in `reports/semantic-2026-11-06.md`.
- `static_gguf`: static embeddings from a GGUF model's token table (own GGUF parser, Q6_K dequantization, Unigram tokenizer verified against llama.cpp), row-error comparison between GGUF files; measured in `reports/semantic-2026-11-06.md`.
- Distillation tool `distill_llama` (static token table from a llama.cpp embedding model, one forward pass per token on the GPU), All-but-the-Top and nearest-neighbour probes in `static_gguf`; measured: no gain on this task, reasons in `reports/semantic-2026-11-06.md`.
- `relate_llama`: query expansion with an embedding model restricted to the store vocabulary; `eval_retrieval` mode `xhybrid` (lexical on original queries, vectors on expanded ones).
- Semantic port: `tools/port_build` (offline, GPU) and model-free expansion `xksm_semantic_port_load` / `xksm_semantic_embed_expanded` with script and code buckets; vector-backend interface for future Knights Corner or GPU implementations.
- Semantic build runs on the CPU by default: pool-parallel AVX2/FMA Gram, CholQR2 and projections (SVD 3.320 s -> 0.449 s on a Ryzen 7 5800X, retrieval identical); the OpenCL GPU path is opt-in (`gpu` = 1 or 2).
- Default recall setup: `xksm_semantic_recall` and `xksm recall` (hybrid: BM25 on the typed query + RRF with the vector scan over the port-expanded query, every content word); `xksm_semantic_port_set` / `xksm port` record the port in the store (kept across rebuilds); option `unknown_only` replaces `known_too`.
- docs/EMBEDDING.md: complete reference of the embedding and recall system; tools/port_words.sh: reproducible local word list for the port.
- Import of JSON, JSONL and CSV (records rendered as `path: value` lines, strict parsing with line and column errors, provenance per record).
- Agent harness memory (D24): Claude Code plugin (hooks + MCP server), omp extension, generic `xksm turn` / `xksm context`, `xksm transcripts` backfill, session registry (`xksm sessions`, `xksm forget`, `xksm pause`); every turn stored with exact time, role and session, embedded at once; schema 4 (kv, session).
- Mapped index snapshots for vectors and port targets (D25): UserPromptSubmit 0.17 to 0.18 s on 150,951 memories.
- Function words dropped from ANY lexical queries (D26): BM25 5.4x faster on large stores, paraphrase MRR up 18 to 44 %.
- `xksm-tui` terminal interface (D27); `tools/install.sh` installs the application to ~/.local with memories kept in ~/.local/share/xksm; README rewritten with benchmark and accuracy tables.
- Two 4-core pools (recall, embedding); parallel co-occurrence and PPMI, counting-sort CSR, concurrent BM25 + vector branches in recall (D28): table build 17.18 -> 11.02 s on 150,973 memories, recall 0.16-0.18 -> 0.14 s; omp MCP server config (integrations/omp/mcp.json).
- `xksm-tui`: Memories view (every namespace, newest first, paged), help overlay, 5 s auto-refresh with live counts, notes, file import (never into a harness namespace), session export to Markdown (mode 600); library `xksm_memory_count` (live, across processes) and `xksm_memory_ids`; fixed: MCP `stats` and the rebuild decision used a per-process counter that missed other processes' inserts.
- `xksm-tui` 0.2.0: no terminal crates (D29): own raw-mode, input and diff-rendering layer in `tui/src/term.rs`; 35 % less CPU than the ratatui build on the same session.
- Memories in `~/XKS-memories` (D30): `.index/agents.xksm` plus one folder per session with `session.md` and a file per turn, written live; `xksm mirror`; forget and delete remove the files; `tools/install.sh` moves stores from the old location.
- Live updates (D31): `xksm_change_counter` (library); `xksm-tui` polls it every 200 ms and reloads every list on screen (selection kept, new rows marked `+`, statistics from a per-change snapshot); async `PostToolUse` hook stores tool calls and results during a turn (plugin 0.2.0).
- `xksm-tui` test harness (P1 of the TUI plan): headless screen + `--script` / `--snapshot` key-script runner; `tests/tui_golden.sh` (19 golden screens, UTF-8 and C locale); 9 unit tests of the terminal layer (`cargo test`); CMake builds and tests the TUI against the same tree's library (`XKSM_TUI`, off in sanitizer builds). Decoder: split escape sequences, CSI modifiers, Delete, Ctrl-W; `NO_COLOR`; width table for non-UTF-8 locales; minimum size 80x20; refuses a non-terminal. Fixed: writing over half of a wide character left the other half behind.
- Integrity (D32): `xksm_sha256_digest`, `xksm_source_sha256`, `xksm_file_matches`, `xksm_verify`, `XKSM_ECORRUPT`; `xksm verify`; the TUI shows and re-checks the SHA-256 of an open memory, its source and its session file, `V` verifies the store. Turn lists newest first, search `o` newest / best first. Golden test: 24 screens (47 compared), including a tampered session file and its repair.
- `xksm-tui`: shows memories without a key pressed: the newest session's turns on start, the preview follows the selection and a new session; Memories previews the selected namespace. Golden test 27 screens (53 compared).
- Release setup: one version (0.2.0) for the library, CLI, TUI and plugin, enforced at configure time; `tools/install.sh` checks requirements (SQLite >= 3.42 with FTS5 by a compiled probe), runs the tests before installing, works without Ninja, installs the TUI built by CMake; `tools/release-check.sh` (install from a clean clone or a release tarball into a scratch prefix, locally); `docs/INSTALL.md` (install and recovery). No GitHub workflows: verification is local.
