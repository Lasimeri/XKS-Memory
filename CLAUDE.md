# XKS-Memory: notes for coding agents

- Core: C17, CMake + Ninja. `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release &&
  cmake --build build && ctest --test-dir build --output-on-failure`.
- Sanitizer builds before every push that touches C:
  `-DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all"` (`build-asan`) and
  `-DCMAKE_C_FLAGS=-fsanitize=thread` (`build-tsan`); all C tests must pass in both.
- TUI: Rust crate in `tui/` (`xksm-tui`), MSRV `1.75`, zero third-party crates (`Cargo.lock`
  version 3), portable POSIX C17 shim in `tui/src/termshim.c`. Links `libxksm.a` through
  `include/xksm.h` (`tui/src/ffi.rs` mirrors the C structs and status codes field for field;
  keep them in sync). Verify with `cd tui && cargo clippy --offline --locked --all-targets -- -D warnings`
  and `ctest -R tui_`.
- Agent harnesses: `cli/harness.c`, `integrations/` (`claude-code`, `agy`, `omp`, `cursor`);
  test with `tests/cli_harness.sh` (`ctest -R cli_harness`), `agy plugin validate integrations/agy --strict --json`,
  and `tests/install_smoke.sh`. Never commit stores, transcripts, or memory content.
- Authoritative store: SQLite (WAL, FTS5 secure-delete, >= 3.42). Everything else (FTS5 index,
  Tier-1 RAM cache, `.vidx-*`/`.ptgt` mmap snapshots, Markdown mirrors) is derived.
- Module map and tests: `ARCHITECTURE.md` "Built modules". Private headers live next to their
  sources (`src/core/internal.h`, `pool.h`, `sha256.h`, `src/vector/*.h`).
- Threads: POSIX threads only (C11 `<threads.h>` is invisible to ThreadSanitizer with glibc);
  two pools per handle (recall and embedding), 4 workers each by default, 1..128
  (`XKSM_THREADS`, `XKSM_EMBED_THREADS`).
- Host-CPU SIMD kernels: pure host-CPU runtime CPUID dispatch (`AVX2+FMA3` -> `SSSE3+SSE3` ->
  `scalar`, reported by `xksm_simd_name()`). Every SIMD kernel has a scalar reference, is
  tested for parity against the reference, and is kept only if measured faster.
- Optional OpenCL GPU rSVD (`backends/opencl/`, CMake `XKSM_OPENCL`, auto-detected) must never
  be required. No specialized accelerator cards or vendor backends are required.
- Zero compiler warnings (`-Werror` is on for C; `-D warnings` for Clippy). Every feature
  lands with a test.
- No runtime network access (except explicit `xksm backup --github` which enforces private repos),
  no telemetry, no shell execution from imported content.
- Performance claims need a measured number, the command, and the hardware; raw output goes to
  `benchmarks/out/` (not committed), curated results to `reports/`.
- Never commit databases, credentials, machine-specific absolute home paths, or personal data.
