# Roadmap

States: `todo`, `wip`, `done (verified: <how>)`.

| Phase | Deliverable | State |
|---|---|---|
| 0 | Repository, license, project documents | done |
| 1 | Research notes, source matrix, design decisions | done (verified: FTS5 claims run on SQLite 3.54+, docs/RESEARCH.md section 4) |
| 2 | CMake build, `libxksm` skeleton, versioned SQLite schema + migrations | done (verified: ctest schema checks, concurrent migration safety, -Werror zero diagnostics) |
| 3 | Persistent storage, explicit import (text, Markdown, JSON, JSONL, CSV), chunking, hashing, dedup, RAM cache | done (verified: test_memory, test_cache, test_import, test_structured incl. 3,000 mutations under ASan+UBSan; SHA-256 SHA-NI 2.369 GB/s; batched insert 15.1-15.7 k rec/s; PDF and opt-in Latin-1 transcoding remain optional future work) |
| 4 | FTS5 lexical retrieval, structured filters | done (verified: test_lexical, two-stage = full join on 300 queries, ASan + TSan clean; stop-word drop 5.4x faster on 150k store) |
| 5 | Model-free semantic embeddings (PPMI + rSVD + SIF), incremental fold-in (`xksm_semantic_update`), offline semantic port, square-lattice int8 vector retrieval | done (verified: test_vector, test_vecstore, test_linalg, test_semantic, test_ocl; lattice scan 2.90-3.09x faster at recall@10 1.0; CPU SIMD default; larger held-out query set and CJK word segmentation remain open research) |
| 6 | Hybrid retrieval, RRF, result explanations | done (verified: test_hybrid, fusion identical to independent RRF recomputation on 50 queries, ASan + TSan clean) |
| 7 | Consolidation, correction, supersession, forgetting | todo |
| 8 | Context assembly, local HTTP API, llama.cpp integration | todo |
| 9 | Rust TUI (`xksm-tui`, std only, zero crates, portable C17 `termshim.c`, MSRV 1.75) | done (verified: 6 views incl. Backup & Export, live 200 ms polling, SHA-256 audit, background worker threads for slow ops, zero Clippy warnings, `tui_unit` + `tui_golden` + regression checks) |
| 10 | Pure host-CPU runtime-dispatched SIMD (`AVX2+FMA3` -> `SSSE3+SSE3` -> `scalar`, `xksm_simd_name()`), retiring obsolete specialized co-processor backend plans | done (v0.4.0; verified: runtime CPUID parity across AVX2+FMA3, SSSE3+SSE3, and scalar paths; zero specialized hardware required) |
| 11 | Optional GPU acceleration (OpenCL rSVD done; future CUDA backend optional) | wip: OpenCL GPU rSVD done (opt-in, `test_ocl` parity 2.52e-07); CUDA optional future |
| 12 | Worker pools, tiered caches, cost scheduler | wip: two 4-core POSIX pools (recall & embedding, 1..128 via `XKSM_THREADS` / `XKSM_EMBED_THREADS`, TSan clean) + Tier-1 RAM cache + mmap index snapshots done; adaptive cost model todo |
| 13 | Live-safe backup, restore, merge, private GitHub backup, cross-distro installer & uninstaller | done (v0.4.0; verified: `xksm_backup` via `VACUUM INTO` + `sqlite3_backup` fallback, `xksm_merge_from` idempotent dedup, `xksm backup --verify` / `--github`, `xksm restore`, `xksm merge`, `xksm doctor`, `tools/install.sh` + `--uninstall`, `tests/install_smoke.sh`, `tools/release-check.sh`) |
| 14 | Comprehensive test suite, sanitizer gates, release verification | done (v0.4.0; verified: Release + ASan/UBSan + TSan + Clippy + `tui_unit` + `tui_golden` + `cli_harness` + `install_smoke` + `release-check`) |
| 15 | Documentation pass, v0.4.0 release | done (v0.4.0: pure host-CPU docs, zero KNC plans, 3-step quickstart, accurate harness/backup/install docs) |
| 16 | Agent harness integrations (Claude Code, AGY, omp, Cursor 3.30+, generic CLI) | done (verified: Claude Code plugin with sync `PreCompact` + `PostToolUse`, AGY native plugin with `xksm-agy-mcp` strict-validated, `omp` auto-wired hooks + non-clobbering MCP merge, Cursor 3.30+ hooks package, generic CLI) |
| 17 | Next version: adaptive retrieval controller (per-query weights, expansion depth, candidate counts), persistent hot-path state across short-lived hook processes, evidence-aware context packing (dedup, coverage, provenance, budget), explicit temporal memory semantics (validity, supersession, "as of"). Each lands only when measured not to slow recall or lose accuracy; query time stays model-free on host CPU. | todo |

PDF import is planned after Phase 3 and depends on choosing a permissively licensed extractor.
