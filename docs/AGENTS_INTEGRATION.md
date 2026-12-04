# Agent harness integration

How XKS-Memory records and recalls turns across AI coding harnesses: Claude Code, Antigravity
CLI (`agy`), `omp`, Cursor (3.30+), and any custom tool that can run a CLI command.
Source: `cli/harness.c`, `src/core/session.c`, `integrations/`.

## 1. Model

- **Harness:** a named agent program, `[a-z0-9._-]{1,48}`: `claude-code`, `agy`, `omp`,
  `cursor`, or any custom harness name.
- **Session:** one conversation of a harness, identified by the harness's own session id.
- **Turn:** one SQLite `source` row with URI `xksm-turn://HARNESS/SESSION/ROLE/TIME_US`, plus
  one memory per chunk (~1 KiB, split at paragraphs). Every chunk carries the turn's exact time
  in `event_us` (microseconds).
- **Roles:** `user`, `assistant`, `note` are stored in namespace `HARNESS` (dialogue);
  `tool_use`, `tool_result`, `thinking` are stored in `HARNESS-trace`. Automatic recall
  searches only the dialogue namespace of the same harness, so harnesses never contaminate one
  another.
- **Header:** the first line of each turn is
  `2026-12-04T10:35:03.123-06:00 | role | session 1a2b3c4d`: exact local time with UTC offset.
- **Registry:** table `session(harness, id, first_us, last_us, turns, cwd)`, updated on every
  stored turn.

## 2. Storage location and privacy

| Item | Path |
|---|---|
| Root | `$XKSM_HOME`, else `~/XKS-memories` (mode `700`) |
| Index | `$XKSM_STORE`, else `ROOT/.index/agents.xksm` (mode `600`, SQLite WAL + FTS5 secure-delete) |
| Session files | `ROOT/HARNESS/YYYY-MM-DD_HHMMSS_SESSION/`: `session.md` and one `YYYY-MM-DD_HH-MM-SS.mmm_ROLE_SHA8.md` per turn (mode `600`). Rebuilt via `xksm mirror`; disabled with `XKSM_MIRROR=0`; audited via `xksm verify`. |
| Local backups | `ROOT/.backups/` (mode `700`): atomic WAL-free snapshots (mode `600`) written by `xksm backup` or `xksm-tui` Tab `6 Backup`. |
| Exports | `ROOT/.exports/` (mode `700`): sanitized session Markdown exports (mode `600`) written by `xksm-tui`. |
| Snapshots | `agents.xksm.vidx-<hash>` and `agents.xksm.ptgt` beside the index (derived, rebuilt automatically, unlinked immediately on any delete). |
| Application | `$PREFIX/share/xks-memory/` (installed files only, never memory data). |

All wrapper scripts (`xksm-hook`, `xksm-run`, `xksm-agy-hook`, `xksm-agy-mcp`,
`xksm-cursor-hook`, `xks-memory.ts`) resolve the binary in order: `$XKSM_BIN`, the install
prefix stamped by `tools/install.sh`, `~/.local/bin/xksm`, and `PATH`. Custom `--prefix`
installs work reliably even when `$PREFIX/bin` is not on `PATH`.

## 3. Claude Code

Plugin: `integrations/claude-code/plugin` (marketplace at `integrations/claude-code`),
auto-registered by `tools/install.sh`.

| Hook | Mode | What `xksm hook` does |
|---|---|---|
| `UserPromptSubmit` | sync (20 s) | Imports new transcript lines (bounded at 8 MiB, `XKSM_INGEST_BUDGET`), applies the corpus-scaled cosine+BM25 relevance gate (`XKSM_PROMPT_MIN_COS` default 0.50, `XKSM_TURN_HI_COS` default 0.78), dynamically scales recalled earlier turns across `[XKSM_RECALL_K_MIN..XKSM_RECALL_K_MAX]` (default `[1..10]`, or fixed via `XKSM_RECALL_K`) and `[1200..XKSM_CONTEXT_CHARS]` (default max 6000, capped at 9500) relative to eligible recalled memory count, stores and embeds the prompt. |
| `PostToolUse` | sync (20 s) | Imports transcript increment, builds a live turn query from prompt + stripped tool call/result, enforces the relevance gate (`XKSM_TURN_MIN_COS` default 0.55, `XKSM_TURN_HI_COS` default 0.78, `XKSM_INJECT_COOLDOWN` default 0 opt-in), dynamically scales emitted turns across `[XKSM_TURN_K_MIN..XKSM_TURN_K_MAX]` (default `[1..8]`, or fixed via `XKSM_TURN_RECALL_K`) and `[900..XKSM_TURN_CHARS]` (default max 4800), emits `hookSpecificOutput.additionalContext`. |
| `PreCompact` | **sync (15 s)** | Synchronously clears the session cooldown tracker in `kv` before compaction finishes (preventing a race with the next turn) and imports the transcript tail. |
| `Stop` | async (300 s) | Imports remaining transcript tail, stores `last_assistant_message` if absent, and runs background vocab-table rebuild checks. |
| `SessionEnd` | sync (10 s) | Imports the final transcript tail. |

MCP server (`xksm mcp --harness claude-code`, launched by `scripts/xksm-run`):

| Tool | Arguments | Result |
|---|---|---|
| `recall` | `query`, `limit` (8), `scope`: `dialogue`, `all` (+ trace), `all-harnesses` | hybrid BM25 + vocab-vector recall |
| `search` | `query`, `limit`, `scope` | exact word search (BM25) |
| `remember` | `text` | stores a timestamped note immediately |
| `sessions` | `limit` | recorded sessions with turns and time ranges |
| `stats` | | store size, SIMD tier, embedding coverage, and logging state |

Backfill: `xksm transcripts` imports `~/.claude/projects/*/*.jsonl`.

## 4. Antigravity CLI (`agy`)

Native plugin: `integrations/agy/` (`plugin.json`, `hooks.json`, `mcp_config.json`,
`scripts/xksm-agy-hook`, `scripts/xksm-agy-mcp`, `skills/xks-memory/SKILL.md`), installed
atomically to `~/.gemini/config/plugins/xks-memory/` by `tools/install.sh` and validated with
`agy plugin validate --strict --json`.

| Event | What `xksm hook --harness agy` does |
|---|---|
| `PreInvocation` | Ingests new lines from `transcriptPath` (`USER_INPUT`, `PLANNER_RESPONSE`, `GENERIC`; resets cooldown on `CHECKPOINT`), stores new `lastUserInput`, builds a live turn query, recalls prior `agy` memories, embeds new turns, and emits `{"injectSteps":[{"systemMessage":{"systemMessage":"..."}}]}` (or `{}`). |
| `PostToolUse` | Ingests the latest transcript increment and embeds new turns; returns `{}`. |
| `Stop` | Ingests remaining transcript tail, runs vocab maintenance, returns `{"decision":"allow"}`. |

MCP server (`mcp_config.json`): invokes `./scripts/xksm-agy-mcp mcp --harness agy`, which
resolves `$XKSM_BIN` -> stamped prefix -> `~/.local/bin/xksm` -> `PATH`.

Backfill: `xksm transcripts --harness agy`.

## 5. omp

`integrations/omp/xks-memory.ts` + `integrations/omp/mcp.json`. `tools/install.sh` (unless
`--no-omp`) automatically symlinks `xks-memory.ts` into `~/.omp/agent/hooks/pre/` and every
existing `~/.omp/profiles/*/agent/hooks/pre/`, and performs a **non-clobbering JSON merge** of
the `xks-memory` server (pointing at `$PREFIX/bin/xksm`) into each directory's `mcp.json`,
leaving all other configured MCP servers untouched.

| Event | Action |
|---|---|
| `before_agent_start` | Sync `xksm hook --harness omp` (`UserPromptSubmit`): anchors prompt, recalls prior `omp` turns, records cooldown, stores prompt, returns persisted hidden message. |
| `tool_result` | Sync `xksm hook --harness omp` (`PostToolUse`): live turn query from prompt + tool name/args/output, returns `{ additionalContext }` at turn tail (KV-cache prefix safe). |
| `session_compact` | Sync `xksm hook --harness omp` (`PreCompact`): clears cooldown and arms one-shot post-compaction restore. |
| `context` | No-op on normal turns; fires once after `session_compact` if an LLM call runs before a new prompt/tool, restoring prior `omp` turns at message tail. |
| `message_end` | Async storage of assistant text, thinking, tool calls, and tool results with exact timestamps. |
| `agent_end` | Async `xksm hook --harness omp` (`Stop`) for off-path table rebuild checks. |

`XKSM_OMP_DISABLE=1` disables the extension cleanly.

## 6. Cursor (3.30+)

`integrations/cursor/` (`hooks.json`, `scripts/xksm-cursor-hook`, `README.md`) is installed to
`$PREFIX/share/xks-memory/cursor/` by `tools/install.sh` (unless `--no-cursor`) with the
installed `xksm` path stamped into both `scripts/xksm-cursor-hook` and `hooks.json`.

Copy or merge `$PREFIX/share/xks-memory/cursor/hooks.json` into `~/.cursor/hooks.json` to wire
`beforeSubmitPrompt`, `postToolUse`, `preCompact`, `stop`, and `sessionEnd` into isolated
namespaces (`cursor`, `cursor-trace`). Optionally add `xksm mcp --harness cursor` to
`~/.cursor/mcp.json`.

## 7. Any other harness

```sh
printf '%s' "$text"   | xksm turn --harness NAME --session ID --role ROLE [--cwd DIR] [--time-us T]
printf '%s' "$prompt" | xksm context --harness NAME [--session ID] [--turn] [--k N] [--chars N]
```

## 8. Management and diagnostics

| Command | Effect |
|---|---|
| `xksm doctor` | checks binary, host-CPU SIMD tier, store permissions, integrity, and installed hooks |
| `xksm explain` | traces candidate scores (`vcos`, `eff_cos`, `bm25`, `rrf`), gate PASS/DROP, per-session cap, MMR, and dynamic `k_dyn` |
| `xksm sessions [HARNESS]` | lists sessions, newest first |
| `xksm forget HARNESS SESSION` | secure-deletes every memory, source, session file, and derived snapshot of a session |
| `xksm pause HARNESS on\|off` | pauses or resumes logging (`XKSM_PAUSE=1` pauses all harnesses for one process) |
| `xksm backup` / `--github` / `--encrypt` / `--schedule` | atomic backup with `SHA3-512SUMS`, default CNSA 2.0 `ML-KEM-1024 + AES-256-GCM` GitHub backup with private `-keys` escrow, and systemd user timer scheduling |
| `xksm restore` / `xksm merge` / `xksm sync` | restore or idempotently merge plain/encrypted backups, or run one-command bi-directional private GitHub sync |
| `xksm export --format jsonl\|md\|tree\|db [--encrypt]` | plain or CNSA 2.0 encrypted export to disk (plus `--decrypt`) with `.sha3-512` digest sidecar |
| `xksm-tui` | 6-view terminal interface (`1 Sessions` .. `6 Backup`) |

## 9. Embedding upkeep and threads

- **Fold-in:** new memories are embedded immediately with the existing word-vector table via
  `xksm_semantic_update` (examining only memories above a watermark).
- **Auto-rebuild:** the async `Stop` hook rebuilds the table once the store reaches 200
  memories and thereafter at +25 % growth (guarded by a 120 s lock).
- **Threads:** two 4-core POSIX thread pools per process: recall (vector scans, port
  expansion) and embedding (co-occurrence, PPMI, SVD, memory vectors). BM25 runs concurrently
  on a second read connection. Tune via `XKSM_THREADS` and `XKSM_EMBED_THREADS` (1..128);
  set `XKSM_SERIAL_RECALL=1` to run recall branches sequentially.
