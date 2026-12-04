# Installing, backing up, and recovering XKS-Memory

XKS-Memory is distributed as source only. Everything below starts from a clone of the
repository; no pre-compiled binary is used or needed. The same steps rebuild a machine whose
copy of the source was lost.

## 1. What lives where

Three things exist, and only the first is in the repository:

| What | Where | Recoverable from |
|---|---|---|
| The program (C library, `xksm` CLI, `xksm-tui`, agent integrations) | this repository; installed to `~/.local` (or `--prefix DIR`) | a clone of the repository (this guide) |
| Your memories | `~/XKS-memories/` (`$XKSM_HOME`): `.index/agents.xksm` (+ `-wal`, `-shm`) is the authoritative store; `HARNESS/DATE_SESSION/*.md` are readable copies of each turn; `.backups/` holds atomic local snapshots (mode `600`); `.exports/` holds exported Markdown sessions (mode `600`); `.vidx-*` and `.ptgt` beside the index are derived caches | a verified live-safe backup (`xksm backup` or `xksm backup --github`); never in the repository |
| The semantic port (optional) | the file recorded in the store (`xksm port`), typically outside both | a copy of the file, or rebuilt (section 6) |

## 2. Requirements

| Needed | Version | Why |
|---|---|---|
| C compiler | C17 (`gcc`, `clang`) | the library, CLI, and TUI POSIX shim (`termshim.c`) |
| CMake | 3.20 or newer | build |
| SQLite development files | **3.42 or newer**, with FTS5 | the store (FTS5 `secure-delete` + `VACUUM INTO`) |
| `sqlite3` command | any | test suite store inspection (optional under `--no-test`) |
| Ninja | optional | faster builds; otherwise the default generator |
| Rust (`cargo`) | optional, **MSRV >= 1.75** | `xksm-tui` (zero external crates, offline build; older Cargo automatically falls back to `-DXKSM_TUI=OFF`) |
| OpenCL | optional | opt-in GPU path of the word-vector table build |

`tools/install.sh --check` probes every requirement (compiling and running a real SQLite
probe honoring `CFLAGS`, `LDFLAGS`, and `pkg-config`) and prints distro package commands:

```sh
sudo pacman -S --needed base-devel cmake ninja sqlite rust                         # Arch, CachyOS
sudo apt install build-essential cmake ninja-build libsqlite3-dev sqlite3 cargo     # Ubuntu 24.04+, Debian 13+
sudo dnf install gcc cmake ninja-build sqlite-devel sqlite cargo                    # Fedora
```

**Debian 12 (bookworm) and Ubuntu 22.04 (jammy) note:** Debian 12 ships SQLite 3.40 and Ubuntu
22.04 ships SQLite 3.37, which are older than the required SQLite 3.42. Build SQLite >= 3.42
from the official amalgamation into a local prefix (for example `~/.local/opt/sqlite`) and run:

```sh
CFLAGS="-I$HOME/.local/opt/sqlite/include" \
LDFLAGS="-L$HOME/.local/opt/sqlite/lib -Wl,-rpath,$HOME/.local/opt/sqlite/lib" \
CMAKE_PREFIX_PATH="$HOME/.local/opt/sqlite" \
tools/install.sh
```

**Host-CPU portability:** `libxksm` selects `avx2+fma` -> `ssse3+sse3` -> `scalar` at runtime
via CPUID (and SHA-NI -> `scalar` for SHA-256). No specialized accelerator hardware is
required. Windows is not supported.

## 3. Install from a fresh clone

```sh
git clone https://github.com/Lasimeri/XKS-Memory
cd XKS-Memory
git checkout v0.4.0              # a release tag, or stay on main
tools/install.sh
```

`tools/install.sh` checks requirements, builds in `build-install/` (Release, clearing stale
CMake caches automatically across upgrades), runs the full test suite (nothing is installed if
any test fails; `--no-test` skips tests and builds only `xksm` + `xksm-tui`), installs to
`~/.local` (`--prefix DIR` for custom paths), stamps `$PREFIX/bin/xksm` into wrapper scripts so
custom prefixes work even off `PATH`, creates `~/XKS-memories` (mode `700`), and wires
installed harnesses:

- `--no-claude`: skip Claude Code plugin registration
- `--no-agy`: skip atomic AGY plugin install (`~/.gemini/config/plugins/xks-memory`)
- `--no-omp`: skip `omp` hook symlinks and non-clobbering `mcp.json` merge
- `--no-cursor`: skip installing Cursor 3.30+ hook files to `$PREFIX/share/xks-memory/cursor/`
- `--backfill`: import existing Claude Code and AGY transcripts after install
- `--port FILE`: record an offline semantic port file in the store
- `--uninstall`: cleanly remove binaries, headers, libraries, share files, and plugin links
  while **never touching** `~/XKS-memories`

Re-running `tools/install.sh` upgrades cleanly in place; your memories are never touched.

Check the installation:

```sh
xksm version                     # xksm 0.4.0, schema 4
xksm doctor                      # binary, SIMD tier, store permissions, and agent hooks
xksm verify                      # recompute every SHA-256 of the store
xksm-tui                         # 6-view terminal interface
```

## 4. Live-safe backup (never use raw `cp` on a live WAL store)

Because SQLite runs in WAL mode, copying `agents.xksm` with plain `cp` while agents are
writing can capture a torn or inconsistent snapshot. Always use `xksm backup` (atomic
`VACUUM INTO` snapshot with `sqlite3_backup` fallback, created mode `600`, WAL-free):

```sh
xksm backup                                   # local snapshot in ~/XKS-memories/.backups/
xksm backup /backup/agents-2026-12-04.xksm    # snapshot to an explicit path
xksm backup --verify /backup/agents-2026-12-04.xksm
xksm backup --github                          # enforced-private GitHub backup repo (requires gh CLI)
```

You can also create, verify, and merge local backups interactively from Tab `6 Backup` inside
`xksm-tui`.

## 5. Restore or merge memories

Restore a verified backup snapshot on a fresh machine (or merge two machines' stores without
creating duplicates):

```sh
xksm restore /backup/agents-2026-12-04.xksm   # verifies snapshot, installs mode 600, rebuilds session mirrors
xksm verify                                   # confirm every memory, source, and session file hashes cleanly
```

To merge memories from another snapshot into your live store (idempotent deduplication by
`(namespace, sha256)`):

```sh
xksm merge /backup/other-machine.xksm
```

A store from an older release migrates forward automatically on first open; a store newer than
the binary is refused without modification. Pre-0.2 stores in `~/.local/share/xksm` are moved
into `~/XKS-memories/.index` with mode `600` automatically by `tools/install.sh`.

Without a backup snapshot, earlier sessions can still be reconstructed from local agent
transcripts:

```sh
xksm transcripts                 # Claude Code (~/.claude/projects/*/*.jsonl)
xksm transcripts --harness agy   # AGY (~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl)
```

## 6. The semantic port (optional)

Recall works out of the box without a port: BM25 on the typed words plus the store's own
word-vector table. A semantic port adds offline word-relation expansion. If you have a saved
port file, attach it with:

```sh
xksm port ~/XKS-memories/.index/agents.xksm /path/to/xksm-port-nomic-f32-v2.port
```

To rebuild a port file once offline (requires a local `llama.cpp` build and an embedding GGUF):

```sh
cmake -S . -B build -DXKSM_LLAMA_DIR=/path/to/llama.cpp -DXKSM_LLAMA_BUILD=/path/to/llama.cpp/build
cmake --build build --target port_build
tools/port_words.sh words.txt /usr/share/doc /usr/share/man
build/port_build MODEL.f32.gguf ~/XKS-memories/.index/agents.xksm OUT.port --words=words.txt REPO_DIR...
xksm port ~/XKS-memories/.index/agents.xksm OUT.port
```

Details: [EMBEDDING.md](EMBEDDING.md) section 5. No neural model ever runs at query time.

## 7. Agent harnesses

- **Claude Code:** registered automatically by `tools/install.sh`. Manually:
  `claude plugin marketplace add ~/.local/share/xks-memory/claude-code` and
  `claude plugin install xks-memory@xks-memory`.
- **Antigravity CLI (`agy`):** installed atomically to `~/.gemini/config/plugins/xks-memory/`
  by `tools/install.sh` and checked with `agy plugin validate --strict`. Uses
  `scripts/xksm-agy-mcp` so MCP works even when `$PREFIX/bin` is not on `PATH`.
- **omp:** auto-wired by `tools/install.sh` (`hooks/pre/xks-memory.ts` symlink +
  non-clobbering JSON merge of `xks-memory` into `mcp.json` across `~/.omp/agent/` and any
  existing `~/.omp/profiles/*/agent/`). Existing sibling MCP servers are never overwritten.
- **Cursor (3.30+):** installed to `$PREFIX/share/xks-memory/cursor/`; see
  `integrations/cursor/README.md` to add the hooks to `~/.cursor/hooks.json`.

Details: [AGENTS_INTEGRATION.md](AGENTS_INTEGRATION.md).

## 8. Building by hand, testing, and release verification

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Sanitizer builds (TUI skipped automatically):

```sh
cmake -S . -B build-asan -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all" && cmake --build build-asan && ctest --test-dir build-asan
cmake -S . -B build-tsan -DCMAKE_C_FLAGS=-fsanitize=thread && cmake --build build-tsan && ctest --test-dir build-tsan
```

Isolated installer smoke test and full release verification (never touches your real install
or memories):

```sh
tests/install_smoke.sh
tools/release-check.sh
tools/release-check.sh --tag v0.4.0 https://github.com/Lasimeri/XKS-Memory
```
