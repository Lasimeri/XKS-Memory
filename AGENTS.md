# XKS-Memory: notes for coding agents

- Core: C17, CMake + Ninja. `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release &&
  cmake --build build && ctest --test-dir build --output-on-failure`.
- Sanitizer builds before every push that touches C:
  `-DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all"` (`build-asan`) and
  `-DCMAKE_C_FLAGS=-fsanitize=thread` (`build-tsan`); all C tests must pass in both.
- Authoritative store (`v0.6.0` **Artichoke**, zero SQLite): `src/artichoke/` (`agents.art/`
  directory: `super.0`/`super.1` 4 KiB SHA3-512 MVCC ping-pong superblocks, `meta_hot.idx`,
  `meta_ext.idx`, `hashes.idx`, `vectors.f16`, `text.slab` with physical zero-overwrite
  secure-delete, `sources.{idx,slab}`, `source_meta.slab`, `vocab.f16`, `lex.inv` native Okapi
  BM25, `ns.tbl`, `models.tbl`, `sessions.idx`, `kv.bin`, `events.log`, `lock`).
- Zero SQLite linkage invariant: `libxksm.a`, `xksm`, and `xksm-tui` MUST remain completely
  free of `libsqlite3` (`ldd` clean; static `musl` builds need no SQLite amalgamation). ONLY
  the standalone `artichoke` migration tool (`tools/artichoke_port.c`: `port`,
  `verify-parity`, `inspect`, `bench`) may link `libsqlite3`, opened strictly read-only.
- TUI: Rust crate in `tui/` (`xksm-tui`, 8 self-sufficient tabs), MSRV `1.75`, zero third-party
  crates (`Cargo.lock` version 3), zero SQLite linkage, portable POSIX C17 shim in
  `tui/src/termshim.c`. Links `libxksm.a` through `include/xksm.h` (`tui/src/ffi.rs` mirrors C
  structs and status codes field for field; keep them in sync). Verify with
  `cd tui && cargo clippy --offline --locked --all-targets -- -D warnings` and `ctest -R tui_`.
- Cryptography (`src/core/crypto.c`): pure C17 zero-dependency post-quantum (`ML-KEM-1024`
  FIPS 203 Cat-5 + `ChaCha20-Poly1305` RFC 8439 AVX2 8-block SIMD or scalar + `SHA3-512` FIPS 202) in
  `XKSMENC3` wrapping single-file `.art` (`ARTARC01`) archives; never introduce external crypto
  library dependencies.
- Persistent configuration (`src/core/config.c`): `~/.config/xks-memory/config.ini` is shared
  across CLI, hooks, MCP, and `xksm-tui` Tab 8; environment variables override `config.ini`.
- Agent harnesses: `cli/harness.c`, `integrations/` (`claude-code`, `agy`, `omp`, `cursor`);
  test with `tests/cli_harness.sh` (`ctest -R cli_harness`),
  `agy plugin validate integrations/agy --strict --json`, and `tests/install_smoke.sh`. Never
  commit stores, transcripts, or memory content.
- Module map and tests: `ARCHITECTURE.md` "Built modules". Private headers live next to their
  sources (`src/artichoke/artichoke_internal.h`, `src/core/internal.h`, `pool.h`, `sha256.h`,
  `crypto.h`, `src/vector/*.h`).
- Threads: POSIX threads only (C11 `<threads.h>` is invisible to ThreadSanitizer with glibc);
  two pools per handle (recall and embedding), 4 workers each by default, 1..128
  (`config.ini` or `XKSM_THREADS` / `XKSM_EMBED_THREADS`).
- Host-CPU 4-tier F16 VEX SIMD dispatch: runtime CPUID selects `avx2+fma+f16c` -> `sse3+f16c`
  -> `sse3` -> `scalar` (reported by `xksm_simd_name()`), plus SHA-NI and AVX2 ChaCha20-Poly1305.
  Every SIMD kernel has a scalar reference, is parity-tested against it, and is kept only if
  measured faster.
- Optional OpenCL GPU rSVD (`backends/opencl/`, CMake `XKSM_OPENCL`, auto-detected) must never
  be required. No specialized accelerator cards or vendor backends are required.
- Zero compiler warnings (`-Werror` is on for C; `-D warnings` for Clippy). Every feature
  lands with a test.
- No runtime network access (except explicit `xksm backup --github`, `xksm restore --github`,
  and `xksm sync`, which enforce private repos including `-keys` escrow and CNSA 2.0
  encryption by default), no telemetry, no shell execution from imported content.
- Performance claims need a measured number, the command, and the hardware; raw output goes to
  `benchmarks/out/` (not committed), curated results to `reports/`.
- Never commit databases, credentials, keys, machine-specific absolute home paths, or personal
  data.
