# Roadmap

States: `todo`, `wip`, `done (verified: <how>)`.

| Phase | Deliverable | State |
|---|---|---|
| 0 | Repository, license, project documents | done |
| 1 | Research notes, source matrix, design decisions | done (verified: historical Phase 1 FTS5 baseline in `docs/RESEARCH.md`, later superseded by Artichoke `lex.inv` in v0.6.0) |
| 2 | CMake build, `libxksm` C ABI (`include/xksm.h`), versioned storage format | done (verified: ctest schema/store checks, `-Werror` zero diagnostics) |
| 3 | Persistent storage, explicit import (text, Markdown, JSON, JSONL, CSV), chunking, dual hashing (`SHA-256` + `SHA3-512`), dedup, RAM cache | done (verified: `test_memory`, `test_cache`, `test_import`, `test_structured` incl. 3,000 mutations under ASan+UBSan; SHA-256 SHA-NI 2.369 GB/s; PDF and opt-in Latin-1 transcoding remain optional future work) |
| 4 | Native on-disk Okapi BM25 inverted index (`lex.inv`), structured filters, stop-word drop | done (v0.6.0; verified: `test_lexical`, `1.022 ms/query` vs `5.842 ms/query` SQLite FTS5 (`5.7x` faster), `94.0%` top-10 overlap on 96,910 real memories) |
| 5 | Model-free semantic embeddings (PPMI + rSVD + SIF -> `vocab.f16`), incremental fold-in (`xksm_semantic_update`), offline semantic port, L3-resident F16 vector slabs (`vectors.f16`) | done (v0.6.0; verified: `test_vector`, `test_vecstore`, `test_linalg`, `test_semantic`, `test_ocl`; F16 VEX scan `0.442 ms/query` / `56.06 GFLOP/s` on 4 threads, `max \|dcos\| = 0.000189`, `Recall@10 = 0.9960` over 100 queries; larger held-out query set and CJK word segmentation remain open research) |
| 6 | Hybrid retrieval, RRF (`k = 60`), per-session cap, MMR cosine dedup, recency weighting, time bounds, opt-in cross-harness recall, `xksm explain` | done (v0.5.0-v0.6.0; verified: `test_hybrid`, `cli_harness`, `xksm explain`, TUI Tab `2 Recall & Explain`) |
| 7 | Consolidation, correction, supersession, forgetting | wip: physical zero-overwrite `forget`/`delete` done; explicit temporal supersession and consolidation todo |
| 8 | Context assembly, local HTTP API, llama.cpp integration | wip: bounded dynamic per-turn context assembly done (`v0.4.1`); local HTTP API todo |
| 9 | Complete 8-tab self-sufficient Rust TUI (`xksm-tui`, std only, zero crates, zero SQLite, portable C17 `termshim.c`, MSRV 1.75) | done (v0.6.0; verified: all 8 tabs incl. `Recall & Explain`, `Semantic & Engine`, `Store & Migration`, `Backup, CNSA 2.0 & Sync`, `Harnesses & Setup`, `Config & Tuning`, zero-syscall `mmap` polling, zero Clippy warnings, `tui_unit` + `xksm-tui`) |
| 10 | Pure host-CPU 4-tier F16 VEX SIMD dispatch (`avx2+fma+f16c` -> `sse3+f16c` -> `sse3` -> `scalar`), SHA-NI, AES-NI+PCLMULQDQ | done (v0.6.0; verified: runtime CPUID parity across all 4 tiers; `56.06 GFLOP/s` 4T / `16.53 GFLOP/s` 1T on Ryzen 7 5800X; zero specialized hardware required) |
| 11 | Optional GPU acceleration (OpenCL rSVD done; future CUDA backend optional) | wip: OpenCL GPU rSVD done (opt-in, `test_ocl` parity `2.52e-07`); CUDA optional future |
| 12 | Worker pools, tiered caches, cost scheduler | wip: two 4-core POSIX pools (recall & embedding, 1..128 via `config.ini` / env vars, TSan clean) + Tier-1 RAM cache + L3-resident `mmap` slabs done; adaptive cost model todo |
| 13 | NSA CNSA 2.0 post-quantum encryption (`ML-KEM-1024 + AES-256-GCM + SHA3-512`), single-file `.art` (`ARTARC01`) backup/restore/sync/merge/export, zero-password `-keys` GitHub escrow, scheduled backups, static `musl` Linux builds | done (v0.5.0-v0.6.0; verified: `test_crypto`, `test_backup`, `cli_harness`, `tools/build-static-linux.sh`, `tools/install.sh` + `--uninstall`, `tests/install_smoke.sh`, `tools/release-check.sh`) |
| 14 | Artichoke zero-SQLite on-disk vectorized semantic database & standalone `artichoke` migration/parity tool | done (v0.6.0; verified: zero SQLite in `libxksm`/`xksm`/`xksm-tui`; `330.23 MiB` vs `426.41 MiB` SQLite (`-22.6%`); lossless port in `7.12s` (`lex.inv` `0.60s`), `0` mismatches across `96,910` memories, `53,773` sources, `55,112` KV entries, `154` sessions) |
| 15 | Persistent configuration (`~/.config/xks-memory/config.ini`) & documentation overhaul (`v0.6.0`) | done (v0.6.0: shared 16-key `config.ini` across CLI, hooks, MCP, and TUI Tab 8; full documentation pass) |
| 16 | Agent harness integrations (Claude Code, AGY, omp, Cursor 3.30+, generic CLI) | done (verified: Claude Code plugin, AGY native plugin strict-validated, `omp` auto-wired hooks + non-clobbering MCP merge, Cursor 3.30+ hooks package, one-key TUI Tab 7 setup, generic CLI) |
| 17 | Next version: ARM64 NEON SIMD backend, adaptive retrieval controller, explicit temporal memory semantics (validity, supersession, "as of"), local HTTP API. Each lands only when measured not to slow recall or lose accuracy; query time stays model-free on host CPU. | todo |

PDF import is planned after Phase 3 and depends on choosing a permissively licensed extractor.
