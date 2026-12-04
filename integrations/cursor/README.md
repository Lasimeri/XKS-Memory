# XKS-Memory for Cursor (3.30+)

Local, offline long-term memory for Cursor. Every turn is stored under `~/XKS-memories` in
isolated namespaces (`cursor` for dialogue, `cursor-trace` for tool calls and results), never
mixed with Claude Code, AGY, or omp.

## Setup

`tools/install.sh` installs these files to `~/.local/share/xks-memory/cursor/` (or
`$PREFIX/share/xks-memory/cursor/`) and stamps the installed `xksm` binary path into
`scripts/xksm-cursor-hook`.

1. **Hooks (`~/.cursor/hooks.json`)**: copy or merge the entries from
   `~/.local/share/xks-memory/cursor/hooks.json` into `~/.cursor/hooks.json`:
   - `beforeSubmitPrompt`: recalls relevant prior `cursor` turns and stores the prompt.
   - `postToolUse`: synthesizes a live turn query and injects fresh prior turns outside the
     session cooldown window.
   - `preCompact`: synchronously clears the session cooldown so compacted context restores on
     the next turn.
   - `stop` / `sessionEnd`: ingests the transcript tail and maintains the word-vector table.
2. **MCP server (optional, `~/.cursor/mcp.json`)**: add an MCP entry running
   `xksm mcp --harness cursor` (using the full path to `xksm`, e.g. `~/.local/bin/xksm`) to
   expose `recall`, `search`, `remember`, `sessions`, and `stats`.

## Controls

```sh
xksm sessions cursor              # list recorded Cursor sessions
xksm pause cursor on              # pause logging (hooks still answer cleanly)
xksm forget cursor SESSION_ID     # secure-delete every memory of a session
xksm doctor                       # verify binary, store, and integrations
```
