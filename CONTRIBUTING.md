# Contributing

1. Open an issue describing the change before large work.
2. Core code is C17 and must build with zero warnings under `-Wall -Wextra -Wpedantic -Werror`.
   TUI code is Rust (MSRV 1.75, zero external crates, zero SQLite linkage) and must pass
   `cargo clippy --offline --locked --all-targets -- -D warnings`.
3. Runtime binaries (`libxksm.a`, `xksm`, `xksm-tui`) must keep zero SQLite and zero external
   crypto dependencies; only standalone `artichoke` links `libsqlite3` (strictly read-only).
4. Every change keeps the pure host-CPU build complete and its tests passing (Release,
   ASan+UBSan, and TSan). Optional GPU rSVD code stays inside `backends/` and behind CMake
   options that are never required.
5. Performance claims in pull requests include the command, the hardware, the raw numbers,
   and their spread. Unmeasured claims are not merged.
6. No network access at runtime (except explicit private GitHub backup/restore/sync), no
   telemetry, no bundled model weights without a verified redistributable license.
7. Never commit memory stores, `.art` archives, keys, credentials, or personal data. See
   `.gitignore`.

By contributing you agree that your contribution is licensed under the MIT License.
