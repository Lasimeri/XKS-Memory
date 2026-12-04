# XKS-Memory for Cursor (3.30+)

Local, offline long-term memory for Cursor powered by the `v0.6.0` **Artichoke** zero-SQLite
engine. Every turn is stored under `~/XKS-memories/.index/agents.art/` in isolated namespaces
(`cursor` for dialogue, `cursor-trace` for tool calls and results), never mixed with Claude
Code, AGY, or omp unless you opt in via `cross_harness = project|all` in
`~/.config/xks-memory/config.ini`.

## Setup

`tools/install.sh` installs these files to `~/.local/share/xks-memory/cursor/` (or
`$PREFIX/share/xks-memory/cursor/`) and stamps the installed `xksm` binary path into
`scripts/xksm-cursor-hook`. You can also wire, pause, or uninstall Cursor integration in one
keypress from `xksm-tui` Tab `7 Harnesses & Setup`.

1. **Hooks (`~/.cursor/hooks.json`)**: copy or merge the entries from
   `~/.local/share/xks-memory/cursor/hooks.json` into `~/.cursor/hooks.json`:
   - `beforeSubmitPrompt`: recalls relevant prior `cursor` turns (hybrid native `lex.inv` BM25
     + F16 VEX vector scan) and stores + folds in the prompt.
   - `postToolUse`: synthesizes a live turn query and injects fresh prior turns respecting
     `config.ini` (`turn_recall_min`/`max`/`budget`/`floor`/`cooldown`, `max_per_session`,
     `mmr_max_cos`, `recency_days`).
   - `preCompact`: synchronously clears the session cooldown in `kv.bin` so compacted context
     restores on the next turn.
   - `stop` / `sessionEnd`: ingests the transcript tail and maintains `vocab.f16` / `vectors.f16`.
2. **MCP server (optional, `~/.cursor/mcp.json`)**: add an MCP entry running
   `xksm mcp --harness cursor` (using the full path to `xksm`, e.g. `~/.local/bin/xksm`) to
   expose `recall` (with optional `since`/`before`), `search`, `remember`, `sessions`, and
   `stats`.

## Controls

```sh
xksm sessions cursor              # list recorded Cursor sessions
xksm explain "query"              # inspect recall gate, cosine/BM25 scores, MMR, session cap
xksm pause cursor on              # pause logging (hooks still answer cleanly)
xksm forget cursor SESSION_ID     # physical zero-overwrite secure-delete of a session
xksm doctor                       # verify binary, F16 SIMD tier, store, and integrations
xksm-tui                          # 8-tab TUI (Tab 7 Harnesses & Setup, Tab 8 Config & Tuning)
```
