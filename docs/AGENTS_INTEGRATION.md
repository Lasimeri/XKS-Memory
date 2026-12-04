# Agent harness integration

How XKS-Memory records and recalls the turns of AI agent harnesses: Claude Code, omp, and any
other program that can run a command. Source: `cli/harness.c`, `src/core/session.c`,
`integrations/`.

## 1. Model

- **Harness:** a named agent program, `[a-z0-9._-]{1,48}`: `claude-code`, `omp`, or any name
  you choose for another tool.
- **Session:** one conversation of a harness, identified by the harness's own session id.
- **Turn:** one stored piece of a session. It is one SQLite `source` row with uri
  `xksm-turn://HARNESS/SESSION/ROLE/TIME_US`, plus one memory per chunk (about 1 KiB, split at
  paragraphs). Every chunk carries the turn's time in `event_us` (microseconds).
- **Roles:** `user`, `assistant`, `note` are stored in the namespace `HARNESS` (dialogue);
  `tool_use`, `tool_result`, `thinking` are stored in `HARNESS-trace`. Recall into a prompt
  searches only the dialogue namespace of the same harness, so harnesses never mix.
- **Header:** the first line of each turn's text is
  `2026-11-06T10:35:03.123-06:00 | role | session 1a2b3c4d`: exact local time with UTC offset,
  readable in results and searchable as words.
- **Registry:** table `session(harness, id, first_us, last_us, turns, cwd)`, updated on every
  stored turn.

## 2. Storage location and privacy

| Item | Path |
|---|---|
| Root | `$XKSM_HOME`, else `~/XKS-memories` (mode 700) |
| Index | `$XKSM_STORE`, else `ROOT/.index/agents.xksm`: the SQLite store recall searches |
| Session files | `ROOT/HARNESS/YYYY-MM-DD_HHMMSS_SESSION/` (local start time): `session.md` (id, time range, turns, working directory) and one file per turn, `YYYY-MM-DD_HH-MM-SS.mmm_ROLE_SHA8.md`, holding the stored turn (header line + text); written as each turn is stored; `xksm mirror` rewrites the whole tree from the index; `XKSM_MIRROR=0` turns the files off; `xksm verify` recomputes the SHA-256 of every memory, source and session file (SHA8 in a file name = the first 8 hex digits of its source's SHA-256) |
| Snapshots | `agents.xksm.vidx-<hash>` (vector index) and `agents.xksm.ptgt` (port targets), beside the index, rebuilt automatically |
| Application | `~/.local/share/xks-memory/` (installed files only, never data) |

The CLI sets `umask 077`: the store is created mode 600 in a mode-700 directory. Deleting a
memory or forgetting a session removes the snapshot files at once, so no deleted vector
remains on disk.

## 3. Claude Code

Plugin: `integrations/claude-code/plugin` (marketplace at `integrations/claude-code`). Install:

```
claude plugin marketplace add ~/.local/share/xks-memory/claude-code
claude plugin install xks-memory@xks-memory
```

| Hook | What `xksm hook` does |
|---|---|
| PostToolUse (sync, timeout 20 s) | Imports the transcript lines written since the last call (same 8 MiB bound), synthesizes a live turn query from the tool call/result, latest transcript step and active prompt, recalls fresh prior-session turns via the pre-calculated vocab vectors (`XKSM_TURN_RECALL_K`, default 3, `XKSM_INJECT_COOLDOWN`, default 8 turns, `XKSM_TURN_MIN_COS`, default 0.20), and returns `hookSpecificOutput.additionalContext` when new relevant context is found. Embeds newly stored turns. |
| UserPromptSubmit (timeout 20 s) | Imports the transcript lines written since the last call (bounded at 8 MiB per call, `XKSM_INGEST_BUDGET`). Recalls the best earlier turns of other sessions for the prompt and returns them as `hookSpecificOutput.additionalContext` (`XKSM_RECALL_K` hits, default 4, at most `XKSM_CONTEXT_CHARS`, default 4000, capped at 9500 below Claude Code's 10,000-character limit), recording injected memory IDs in the session tracker. Stores the prompt and embeds it. |
| Stop (async) | Imports the rest of the transcript; stores `last_assistant_message` unless the transcript already held it; keeps the word-vector table current. |
| PreCompact | Clears the session's injection cooldown tracker so the next turn restores compacted prior-session context, then imports the transcript tail. |
| SessionEnd | Imports the transcript tail. |

The transcript import stores every user and assistant text block, every tool call (name and
rendered input), every tool result (up to `XKSM_TRACE_MAX` bytes per block, default 65,536,
with a note when cut) and every thinking block. It skips harness plumbing (system reminders,
slash-command echoes, meta lines, sidechains). The byte offset per transcript is kept in the
store, so every line is read once. A dialogue text that was stored from the hook input and
appears again in the transcript is stored once; an identical prompt typed twice is stored
twice.

MCP server (`xksm mcp --harness claude-code`, declared in the plugin's `.mcp.json`):

| Tool | Arguments | Result |
|---|---|---|
| `recall` | `query`, `limit` (8), `scope`: `dialogue`, `all` (+ trace), `all-harnesses` | earlier turns by words and meaning |
| `search` | `query`, `limit`, `scope` | exact word search (BM25) |
| `remember` | `text` | stores a note with the current time |
| `sessions` | `limit` | recorded sessions with turns and time ranges |
| `stats` | | store size and state |

Backfill: `xksm transcripts` imports every top-level transcript under `~/.claude/projects`
(or the files named). Measured: 66 transcripts, 1.35 GB, 320,503 lines in 35.96 s.

## 4. Antigravity CLI (`agy`)

Native AGY plugin: `integrations/agy/` (`plugin.json`, `hooks.json`, `mcp_config.json`, `scripts/xksm-agy-hook`, `skills/xks-memory/SKILL.md`), installed by `tools/install.sh` to `~/.gemini/config/plugins/xks-memory/`. Harness name: `agy` (dialogue in `agy`, tool trace in `agy-trace`, strictly segregated from all other harnesses).

| Event | What `xksm hook --harness agy` does |
|---|---|
| `PreInvocation` (every agentic turn) | Ingests new lines from `transcriptPath` (`USER_INPUT`, `PLANNER_RESPONSE`, `GENERIC`, resetting the session cooldown on any `CHECKPOINT` compaction entry), stores new `lastUserInput` once, builds a live turn query from the latest tool/step activity + prompt, recalls prior-session `agy` memories through the pre-calculated vocab vectors (`xksm_semantic_recall`), embeds new turns, and emits `{"injectSteps":[{"systemMessage":{"systemMessage":"..."}}]}` (or `{}` when nothing fresh matches). |
| `PostToolUse` | Ingests the latest transcript increment and embeds new turns; returns `{}` (injection runs on the immediately following `PreInvocation`). |
| `Stop` | Ingests the remaining transcript tail, runs `maintain(x, 1)`, and returns `{"decision":"allow"}`. |

Backfill existing AGY transcripts under `~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl`:

```
xksm transcripts --harness agy
```

## 5. omp

`integrations/omp/xks-memory.ts`, an omp extension, and `integrations/omp/mcp.json`, the MCP
server definition (`xksm mcp --harness omp`; copy it to `~/.omp/agent/mcp.json` or
`~/.omp/profiles/NAME/agent/mcp.json`; the omp-managed file wins over the `xks-memory` server
omp would otherwise import from the Claude Code plugin, which uses `--harness claude-code`).
Link the extension into a profile's hook directory:
`~/.omp/agent/hooks/pre/` (default profile) or `~/.omp/profiles/NAME/agent/hooks/pre/`.

| Event | Action |
|---|---|
| `before_agent_start` | Runs `xksm hook --harness omp` (`UserPromptSubmit`): anchors the prompt, recalls prior `omp` turns through the pre-calculated vocab vectors + static port, records injected IDs in session cooldown, stores the prompt, and returns a persisted message (`customType: "xks-memory"`). |
| `tool_result` (every tool turn) | Runs `xksm hook --harness omp` (`PostToolUse`): builds a live turn query from the anchored prompt + tool name + bounded args & output, skips cooldown IDs, gates by `XKSM_TURN_MIN_COS`, and returns `{ additionalContext }` appended at the turn tail (KV-cache prefix safe). |
| `session_compact` | Runs `xksm hook --harness omp` (`PreCompact`): clears session cooldown in `kv` and arms a one-shot post-compaction restore. |
| `context` | No-op on normal turns (zero copy); fires once immediately after `session_compact` if an LLM call runs before a new prompt or tool result, appending restored prior `omp` turns at the tail. |
| `message_end` | Asynchronously stores assistant text, thinking, tool calls, and tool results with each message's own timestamp. |
| `agent_end` | Asynchronously runs `xksm hook --harness omp` (`Stop`) for vocab-table rebuild checks off the interactive path. |

The binary is found through `$XKSM_BIN`, `~/.local/bin/xksm` or `PATH`;
`XKSM_OMP_DISABLE=1` turns the extension off.

## 6. Any other harness

```
printf '%s' "$text"   | xksm turn --harness NAME --session ID --role ROLE [--cwd DIR] [--time-us T]
printf '%s' "$prompt" | xksm context --harness NAME [--session ID]
```

`turn` stores and embeds; with `--role assistant` it also rebuilds the word-vector table when
the store has grown 25 % since the last build. `context` prints the recalled turns (nothing
when there are none); a session given with `--session` is excluded, because its turns are
already in the conversation.

## 7. Management

| Command | Effect |
|---|---|
| `xksm sessions [HARNESS]` | sessions, most recent first |
| `xksm forget HARNESS SESSION` | deletes every memory and source of the session (secure delete), its row and its snapshots |
| `xksm pause HARNESS on|off` | stops or resumes logging (the hook still answers and stores nothing); `XKSM_PAUSE=1` pauses every harness for one process |
| `xksm-tui` | interactive view of all of the above (see the README) |

## 8. Embedding upkeep

- New memories are embedded with the current word-vector table at once (fold-in). Only
  memories above a watermark are examined, so the cost does not grow with the store.
- The table is rebuilt in an async Stop hook when it does not exist and the store has at
  least 200 memories, or when the store has grown 25 % since the build. A second process
  does not start a build while one is running (120 s guard).
- Words that are new since the last build carry no vector signal until the next build; BM25
  finds them at once.

## 9. Measured cost

On a 150,951-memory store (Ryzen 7 5800X), UserPromptSubmit with recall, store and embed
takes 0.17 to 0.18 s (3 runs). Its phases:

| Phase | Time |
|---|---|
| Recall | 0.134 to 0.145 s, of which BM25 0.039 s, word table load about 0.06 s, vector search 0.035 s cold |
| Embed (fold-in) | 0.032 s |

Stop takes 0.13 s. `XKSM_PROFILE=1` prints the phase times of a hook call on stderr.

## 10. Threads

Two pools per process, 4 workers each: recall (vector scans, port expansion) and embedding
(table build). BM25 runs in its own thread on a read-only second connection while the vector
branch runs. `XKSM_THREADS` and `XKSM_EMBED_THREADS` (1..128) change the pool sizes;
`XKSM_SERIAL_RECALL=1` runs the recall branches one after the other.
