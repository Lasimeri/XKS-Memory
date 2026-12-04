#!/bin/sh
# cli_harness.sh: end to end test of the agent-harness commands of the xksm CLI on a scratch
# store: Claude Code hook events (UserPromptSubmit, Stop) with a transcript, every turn kind
# stored once in the right namespace with exact times, recall skipping the current session,
# harness segregation, the generic turn/context commands, pause, forget, and the MCP server.
# usage: cli_harness.sh XKSM_BINARY SCRATCH_DIR
set -u
X=$1
D=$2
mkdir -p "$D"
XKSM_STORE=$D/cli_harness.xksm
XKSM_HOME=$D/cli_home
export XKSM_HOME
export XKSM_STORE
# file names carry local time: pin the zone (a POSIX string: no tz database needed), so the
# expected names do not depend on the machine running the test
TZ=UTC0
export TZ
find "$D" -maxdepth 1 -name "cli_harness.xksm*" -type f -delete
[ -d "$D/cli_home" ] && find "$D/cli_home" -depth -delete
fails=0
checks=0
check() { # check NAME EXPECTED ACTUAL
    checks=$((checks + 1))
    if [ "$2" != "$3" ]; then
        fails=$((fails + 1))
        echo "FAIL: $1: expected [$2], got [$3]"
    fi
}
q() { sqlite3 "$XKSM_STORE" "$1"; }

T=$D/cli_s1.jsonl
cat > "$T" <<'EOF'
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:03.250Z","message":{"role":"user","content":"alpha placeholder question about lattice cache eviction"}}
{"type":"assistant","sessionId":"sess-one","timestamp":"2026-11-05T14:02:05.500Z","message":{"role":"assistant","content":[{"type":"thinking","thinking":"placeholder reasoning beta"},{"type":"tool_use","id":"t1","name":"Read","input":{"file_path":"/tmp/placeholder.c","limit":40}}]}}
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:06.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"placeholder file body gamma"}]}}
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:06.100Z","isMeta":true,"message":{"role":"user","content":"meta line never stored"}}
{"type":"user","sessionId":"sess-one","timestamp":"2026-11-05T14:02:06.200Z","message":{"role":"user","content":"<system-reminder>plumbing never stored</system-reminder>"}}
{"type":"assistant","sessionId":"sess-one","timestamp":"2026-11-05T14:02:09.750Z","message":{"role":"assistant","content":[{"type":"text","text":"placeholder answer: the lattice cache eviction uses CLOCK"}]}}
EOF

printf '{"session_id":"sess-one","transcript_path":"%s","cwd":"/tmp/p1","hook_event_name":"UserPromptSubmit","prompt":"alpha placeholder question about lattice cache eviction"}' "$T" | "$X" hook > /dev/null
check "hook exit" 0 $?
printf '{"session_id":"sess-one","transcript_path":"%s","cwd":"/tmp/p1","hook_event_name":"Stop","stop_hook_active":false,"last_assistant_message":"placeholder answer: the lattice cache eviction uses CLOCK"}' "$T" | "$X" hook > /dev/null
check "dialogue memories" 2 "$(q "SELECT count(*) FROM memory WHERE namespace = 'claude-code'")"
check "trace memories" 3 "$(q "SELECT count(*) FROM memory WHERE namespace = 'claude-code-trace'")"
check "reply stored once" 1 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%placeholder answer%'")"
check "meta and plumbing skipped" 0 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%never stored%'")"
check "exact event time" 1793887329750000 "$(q "SELECT event_us FROM memory WHERE text LIKE '%placeholder answer%'")"
check "tool call rendered" 1 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%tool call: Read%file_path: /tmp/placeholder.c%'")"

# readable session files: one folder per session, session.md, one file per stored turn
sd=$(find "$XKSM_HOME/claude-code" -mindepth 1 -maxdepth 1 -type d -name "*_sess-one" 2>/dev/null | head -n 1)
check "session folder" 1 "$( [ -n "$sd" ] && [ -f "$sd/session.md" ] && echo 1 || echo 0)"
check "one file per turn" "$(q "SELECT count(*) FROM source WHERE uri LIKE 'xksm-turn://claude-code/sess-one/%'")" "$(find "$sd" -name "*_*_*.md" ! -name session.md | wc -l | tr -d ' ')"
check "reply file holds the text" 1 "$(grep -l 'placeholder answer: the lattice cache eviction uses CLOCK' "$sd"/*_assistant_*.md | wc -l | tr -d ' ')"
check "turn file time and role in its name" 1 "$(ls "$sd" | grep -c -E '^2026-11-05_14-02-09\.750_assistant_[0-9a-f]{8}\.md$')"
check "file mode 600" 600 "$(stat -c %a "$(ls "$sd"/*_user_*.md | head -n 1)")"
check "folder mode 700" 700 "$(stat -c %a "$sd")"
f=$(ls "$sd"/*_tool_use_*.md | head -n 1)
find "$f" -delete
"$X" mirror > /dev/null
check "mirror restores a file" 1 "$( [ -f "$f" ] && echo 1 || echo 0)"

# a second session: recall finds session one, never the current session
out=$(printf '{"session_id":"sess-two","transcript_path":"%s/none.jsonl","cwd":"/tmp/p2","hook_event_name":"UserPromptSubmit","prompt":"how does cache eviction work in the lattice"}' "$D" | "$X" hook)
check "context injected" 1 "$(printf '%s' "$out" | grep -c 'additionalContext.*session sess-one')"
out=$(printf '{"session_id":"sess-two","transcript_path":"%s/none.jsonl","cwd":"/tmp/p2","hook_event_name":"UserPromptSubmit","prompt":"how does cache eviction work in the lattice"}' "$D" | "$X" hook)
check "own session not recalled" 0 "$(printf '%s' "$out" | grep -c 'session sess-two')"
check "repeated prompt stored twice" 2 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%session sess-two%cache eviction work%'")"

# generic commands, another harness: segregated
printf 'omp placeholder turn about lattice cache eviction' | "$X" turn --harness omp --session o1 --role user --cwd /tmp/o
check "turn exit" 0 $?
check "omp namespace" 1 "$(q "SELECT count(*) FROM memory WHERE namespace = 'omp'")"
check "claude-code context has no omp" 0 "$(printf 'lattice cache eviction' | "$X" context --harness claude-code | grep -c 'omp placeholder')"
check "omp context has no claude-code" 0 "$(printf 'lattice cache eviction' | "$X" context --harness omp --session o2 | grep -c 'placeholder answer')"
check "omp context finds omp" 1 "$(printf 'lattice cache eviction' | "$X" context --harness omp --session o2 | grep -c 'omp placeholder')"
check "bad harness refused" 1 "$(printf 'x' | "$X" turn --harness 'Bad/Name' --session s --role user 2>/dev/null; echo $?)"
check "sessions listed" 3 "$("$X" sessions | grep -c -E 'sess-one|sess-two|o1')"

# PostToolUse during a turn: stores tool call/result mid-turn AND injects fresh prior-session
# context relevant to the step when it matches an earlier session of the same harness
T3=$D/cli_s3.jsonl
cat > "$T3" <<'EOT'
{"type":"user","sessionId":"sess-three","timestamp":"2026-11-05T15:00:00.000Z","message":{"role":"user","content":"placeholder question iota"}}
{"type":"assistant","sessionId":"sess-three","timestamp":"2026-11-05T15:00:01.000Z","message":{"role":"assistant","content":[{"type":"tool_use","id":"t3","name":"Bash","input":{"command":"placeholder kappa lattice cache eviction"}}]}}
{"type":"user","sessionId":"sess-three","timestamp":"2026-11-05T15:00:02.000Z","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"t3","content":"placeholder output lambda"}]}}
EOT
post_out=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | "$X" hook)
check "post-tool-use exit" 0 $?
check "post-tool-use injects prior-session context" 1 "$(printf '%s' "$post_out" | grep -c '"hookEventName":"PostToolUse".*additionalContext.*session sess-one')"
check "tool call stored mid-turn" 1 "$(q "SELECT count(*) FROM memory WHERE namespace = 'claude-code-trace' AND text LIKE '%session sess-thr%placeholder kappa%'")"
check "tool result stored mid-turn" 1 "$(q "SELECT count(*) FROM memory WHERE namespace = 'claude-code-trace' AND text LIKE '%session sess-thr%placeholder output lambda%'")"
# Default cooldown is disabled (0): repeated matching turns inject cleanly without suppression.
post_out2_def=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | "$X" hook)
check "a second PostToolUse stores nothing twice" 2 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%session sess-thr%' AND (text LIKE '%kappa%' OR text LIKE '%lambda%')")"
check "default disabled cooldown allows repeat matching injection" 1 "$(printf '%s' "$post_out2_def" | grep -c 'session sess-one')"
# Opt-in cooldown (XKSM_INJECT_COOLDOWN=8) suppresses repeat and PreCompact resets it
post_out_cd1=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | XKSM_INJECT_COOLDOWN=8 "$X" hook)
post_out2=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | XKSM_INJECT_COOLDOWN=8 "$X" hook)
check "opt-in cooldown suppresses duplicate mid-turn injection" 0 "$(printf '%s' "$post_out2" | grep -c 'session sess-one')"
# PreCompact resets cooldown so the next turn restores prior-session context
printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PreCompact"}' "$T3" | XKSM_INJECT_COOLDOWN=8 "$X" hook > /dev/null
post_out3=$(printf '{"session_id":"sess-three","transcript_path":"%s","cwd":"/tmp/p3","hook_event_name":"PostToolUse","tool_name":"Bash","tool_input":{"command":"lattice cache eviction"}}' "$T3" | XKSM_INJECT_COOLDOWN=8 "$X" hook)
check "PreCompact resets cooldown for re-injection" 1 "$(printf '%s' "$post_out3" | grep -c 'session sess-one')"
check "mid-turn session file" 1 "$(find "$XKSM_HOME/claude-code" -path '*_sess-three/*_tool_result_*.md' | wc -l | tr -d ' ')"

# AGY harness: transcript backfill, PreInvocation per-turn injectSteps, cooldown, CHECKPOINT reset, Stop allow, harness isolation
BRAIN=$D/agy_brain
mkdir -p "$BRAIN/agy-prev/.system_generated/logs"
cat > "$BRAIN/agy-prev/.system_generated/logs/transcript.jsonl" <<'EOA'
{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-11-05T16:00:00Z","content":"<USER_REQUEST>\nHow do we tune KNC MVEX vector tiles for Xeon Phi 7120A?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nignore\n</ADDITIONAL_METADATA>"}
{"step_index":1,"source":"MODEL","type":"PLANNER_RESPONSE","status":"DONE","created_at":"2026-11-05T16:00:02Z","content":"Use 16-vector dimension-major MVEX tiles with sint8 up-convert loads and resonant codeword cobalt-7120."}
{"step_index":2,"source":"MODEL","type":"GENERIC","status":"DONE","created_at":"2026-11-05T16:00:03Z","content":"Command exited with code 0. STREAM bandwidth 172 GB/s"}
{"step_index":3,"source":"SYSTEM","type":"SYSTEM_MESSAGE","status":"DONE","created_at":"2026-11-05T16:00:04Z","content":"The following is a <SYSTEM_MESSAGE> never store this"}
EOA
XKSM_AGY_BRAIN="$BRAIN" "$X" transcripts --harness agy > /dev/null
check "agy backfill exit" 0 $?
check "agy dialogue stored" 2 "$(q "SELECT count(*) FROM memory WHERE namespace = 'agy'")"
check "agy trace stored" 1 "$(q "SELECT count(*) FROM memory WHERE namespace = 'agy-trace'")"
check "agy system message skipped" 0 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%never store this%'")"
check "agy isolated from claude-code" 0 "$(printf 'cobalt-7120 MVEX' | "$X" context --harness claude-code | grep -c 'cobalt-7120')"

AT=$D/agy_cur.jsonl
cat > "$AT" <<'EOA'
{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-11-05T17:00:00Z","content":"<USER_REQUEST>\nStart a new AGY session about unrelated build flags\n</USER_REQUEST>"}
EOA
agy1=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"PreInvocation","invocationNum":1,"lastUserInput":"Inspect KNC MVEX tile tuning"}' "$AT" | XKSM_INJECT_COOLDOWN=8 "$X" hook --harness agy)
check "agy PreInvocation turn 1 injects injectSteps" 1 "$(printf '%s' "$agy1" | grep -c '"injectSteps":\[{"systemMessage":{"systemMessage":".*cobalt-7120')"
check "agy PreInvocation never recalls own session" 0 "$(printf '%s' "$agy1" | grep -c 'session agy-cur')"
# Turn 2 with opt-in cooldown suppresses duplicate injection and emits valid empty JSON {}
agy2=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"PreInvocation","invocationNum":2,"lastUserInput":"Inspect KNC MVEX tile tuning"}' "$AT" | XKSM_INJECT_COOLDOWN=8 "$X" hook --harness agy)
check "agy PreInvocation turn 2 opt-in cooldown suppresses repeat" 1 "$(printf '%s' "$agy2" | grep -c '^{}$')"
# Compaction CHECKPOINT in AGY transcript clears opt-in cooldown; next PreInvocation re-injects!
printf '{"step_index":1,"source":"SYSTEM","type":"CHECKPOINT","status":"DONE","created_at":"2026-11-05T17:01:00Z","content":"# Resuming from a compaction"}\n' >> "$AT"
agy3=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"PreInvocation","invocationNum":3,"lastUserInput":"Inspect KNC MVEX tile tuning"}' "$AT" | XKSM_INJECT_COOLDOWN=8 "$X" hook --harness agy)
check "agy CHECKPOINT compaction resets cooldown and re-injects" 1 "$(printf '%s' "$agy3" | grep -c 'cobalt-7120')"
check "agy repeated lastUserInput stored once" 1 "$(q "SELECT count(*) FROM memory WHERE namespace = 'agy' AND text LIKE '%Inspect KNC MVEX tile tuning%'")"
agy_stop=$(printf '{"conversationId":"agy-cur","transcriptPath":"%s","cwd":"/tmp/agy","hookEventName":"Stop","terminationReason":"NO_TOOL_CALL"}' "$AT" | "$X" hook --harness agy)
check "agy Stop emits allow decision" 1 "$(printf '%s' "$agy_stop" | grep -c '"decision":"allow"')"
# Generic --turn context mode with opt-in session cooldown
ctx_t1=$(printf 'cobalt-7120 MVEX tiles' | XKSM_INJECT_COOLDOWN=8 "$X" context --harness agy --session agy-cli-s --turn --k 2)
ctx_t2=$(printf 'cobalt-7120 MVEX tiles' | XKSM_INJECT_COOLDOWN=8 "$X" context --harness agy --session agy-cli-s --turn --k 2)
check "context --turn injects on first step" 1 "$(printf '%s' "$ctx_t1" | grep -c 'cobalt-7120')"
check "context --turn suppresses repeat within opt-in cooldown" 0 "$(printf '%s' "$ctx_t2" | grep -c 'cobalt-7120')"

# Dynamic per-turn recall scaling: sparse (1 match) emits 1, rich (12 matches) scales up within [1..6]
printf 'uniquephoenix991 sparse single recall probe' | "$X" turn --harness dyn --session ds-0 --role assistant > /dev/null
for di in 1 2 3 4 5 6 7 8 9 10 11 12; do
    printf 'quartzgrid774 rich multi memory entry number %d' "$di" | "$X" turn --harness dyn --session "dr-$di" --role assistant > /dev/null
done
dyn_sparse=$(printf 'uniquephoenix991' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn)
dyn_rich=$(printf 'quartzgrid774' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn)
dyn_pin=$(printf 'quartzgrid774' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn --k 2)
dyn_zero=$(printf 'nonexistentzzyzx000' | XKSM_TURN_K_MIN=1 XKSM_TURN_K_MAX=6 "$X" context --harness dyn --session dcur --turn)
dyn_sparse_n=$(printf '%s\n' "$dyn_sparse" | grep -c 'uniquephoenix991' || true)
dyn_rich_n=$(printf '%s\n' "$dyn_rich" | grep -c 'quartzgrid774' || true)
dyn_pin_n=$(printf '%s\n' "$dyn_pin" | grep -c 'quartzgrid774' || true)
dyn_zero_n=$(printf '%s' "$dyn_zero" | wc -c | tr -d ' ')
check "dynamic recall emits 1 hit for sparse match" 1 "$dyn_sparse_n"
check "dynamic recall scales up (>3, <=6) for rich match" 1 "$([ "$dyn_rich_n" -gt 3 ] && [ "$dyn_rich_n" -le 6 ] && echo 1 || echo 0)"
check "dynamic recall respects explicit --k 2 pin" 2 "$dyn_pin_n"
check "dynamic recall stays silent on zero matches" 0 "$dyn_zero_n"

# MCP over stdio
mcp=$(printf '%s\n' \
    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}' \
    '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
    '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
    '{"jsonrpc":"2.0","id":"c3","method":"tools/call","params":{"name":"recall","arguments":{"query":"cache eviction","limit":2}}}' \
    '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"search","arguments":{"query":"Read","scope":"all"}}}' \
    '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"remember","arguments":{"text":"note: placeholder decision delta"}}}' \
    '{"jsonrpc":"2.0","id":7,"method":"bogus"}' \
    'not json' | "$X" mcp)
check "mcp replies" 7 "$(printf '%s\n' "$mcp" | grep -c '"jsonrpc":"2.0"')"
check "mcp initialize" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":1,"result":{"protocolVersion":"2025-06-18"')"
check "mcp tools" 1 "$(printf '%s\n' "$mcp" | grep -c '"name":"recall".*"name":"search".*"name":"remember".*"name":"sessions".*"name":"stats"')"
check "mcp recall" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":"c3".*session sess-one')"
check "mcp search trace" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":4.*tool call: Read')"
check "mcp remember" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":5.*stored at 20')"
check "mcp unknown method" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":7,"error":{"code":-32601')"
check "mcp parse error" 1 "$(printf '%s\n' "$mcp" | grep -c '"id":null,"error":{"code":-32700')"

# pause and forget
"$X" pause claude-code on > /dev/null
printf '{"session_id":"sess-two","hook_event_name":"UserPromptSubmit","prompt":"stored while paused"}' | "$X" hook > /dev/null
check "paused stores nothing" 0 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%stored while paused%'")"
"$X" pause claude-code off > /dev/null
"$X" forget claude-code sess-one > /dev/null
check "forget memories" 0 "$(q "SELECT count(*) FROM memory WHERE text LIKE '%session sess-one%'")"
check "forget sources" 0 "$(q "SELECT count(*) FROM source WHERE uri LIKE 'xksm-turn://claude-code/sess-one/%'")"
check "forget fts" 0 "$(q "SELECT count(*) FROM memory_fts WHERE memory_fts MATCH 'CLOCK'")"
check "other harness kept" 1 "$(q "SELECT count(*) FROM memory WHERE namespace = 'omp'")"
check "forget removed the session folder" 0 "$(find "$XKSM_HOME/claude-code" -mindepth 1 -maxdepth 1 -name "*_sess-one" | wc -l | tr -d ' ')"
check "other harness files kept" 1 "$(find "$XKSM_HOME/omp" -name "*_user_*.md" | wc -l | tr -d ' ')"

# unreadable hook input never fails the session
check "garbage hook input exit 0" 0 "$(printf 'garbage' | "$X" hook 2>/dev/null; echo $?)"

# v0.4.0 checks: --version, --help, xksm info /nonexistent must not create a file
ver_out=$("$X" --version)
check "--version exit 0" 0 $?
check "--version format" 1 "$(printf '%s' "$ver_out" | grep -cE '^xksm [0-9]+\.[0-9]+\.[0-9]+, schema [0-9]+, simd (avx2\+fma|ssse3\+sse3|scalar)$')"
check "--help exit 0" 0 "$("$X" --help > /dev/null; echo $?)"
NONEX="$D/does_not_exist.xksm"
rm -f "$NONEX"
"$X" info "$NONEX" > /dev/null 2>&1
check "info nonexistent exits nonzero" 1 "$( [ $? -ne 0 ] && echo 1 || echo 0 )"
check "info nonexistent creates no file" 0 "$( [ -e "$NONEX" ] && echo 1 || echo 0 )"

# Cursor hooks: beforeSubmitPrompt emits no stdout, stores in cursor namespace isolated from claude-code
cur_out=$(printf '{"cursor_version":"3.30.0","hook_event_name":"beforeSubmitPrompt","session_id":"cur-s1","cwd":"/tmp/c","prompt":"cursor isolated quantum flux question"}' | "$X" hook)
check "cursor beforeSubmitPrompt empty stdout" "" "$cur_out"
check "cursor memory stored in cursor ns" 1 "$(q "SELECT count(*) FROM memory WHERE namespace = 'cursor' AND text LIKE '%quantum flux%'")"
check "claude-code context isolated from cursor" 0 "$(printf 'quantum flux' | "$X" context --harness claude-code | grep -c 'quantum flux')"

# MCP edge cases: empty-string id "" and stats tool
mcp2=$(printf '%s\n' \
    '{"jsonrpc":"2.0","id":"","method":"ping"}' \
    '{"jsonrpc":"2.0","id":"st","method":"tools/call","params":{"name":"stats","arguments":{}}}' | "$X" mcp)
check "mcp empty-string id reply" 1 "$(printf '%s\n' "$mcp2" | grep -c '"id":"","result":{}')"
check "mcp stats reply" 1 "$(printf '%s\n' "$mcp2" | grep -c '"id":"st".*simd ')"

# Non-Z ISO-8601 offset parsing (-06:00 == UTC + 6h) + AGY explicit transcript fallback session ID
EXPLICIT_AGY="$D/brain/explicit-conv-42/.system_generated/logs"
mkdir -p "$EXPLICIT_AGY"
cat > "$EXPLICIT_AGY/transcript.jsonl" <<'EOE'
{"step_index":0,"source":"USER_EXPLICIT","type":"USER_INPUT","status":"DONE","created_at":"2026-11-05T08:02:09.750-06:00","content":"<USER_REQUEST>\nExplicit AGY offset test token zircon-99\n</USER_REQUEST>"}
EOE
"$X" transcripts --harness agy "$EXPLICIT_AGY/transcript.jsonl" > /dev/null
check "agy explicit file fallback session id" 1 "$(q "SELECT count(*) FROM session WHERE harness = 'agy' AND id = 'explicit-conv-42'")"
check "non-Z ISO offset UTC conversion" 1793887329750000 "$(q "SELECT event_us FROM memory WHERE text LIKE '%zircon-99%'")"

# xksm backup (local + --verify + --split-mb), xksm export + restore --from-jsonl, xksm doctor
BK1="$D/bk_local"
"$X" backup --to "$BK1" > /dev/null
check "local backup exit" 0 $?
check "local backup verify passes" 0 "$("$X" backup --verify "$BK1" > /dev/null; echo $?)"
BK2="$D/bk_split"
"$X" backup --to "$BK2" --split-mb 1 > /dev/null
check "split backup exit" 0 $?
check "split backup verify passes" 0 "$("$X" backup --verify "$BK2" > /dev/null; echo $?)"
# Tamper one byte in backup -> --verify MUST fail!
printf 'X' >> "$BK1/manifest.txt"
"$X" backup --verify "$BK1" > /dev/null 2>&1
check "tampered backup verify fails" 1 "$( [ $? -ne 0 ] && echo 1 || echo 0 )"

EXP="$D/export.jsonl"
"$X" export --format jsonl --to "$EXP" > /dev/null
check "export jsonl exit" 0 $?
check "export jsonl non-empty" 1 "$( [ -s "$EXP" ] && echo 1 || echo 0 )"
OLD_STORE="$XKSM_STORE"
XKSM_STORE="$D/restored_jsonl.xksm" "$X" restore --from-jsonl "$EXP" --merge > /dev/null
check "restore from jsonl exit" 0 $?
check "restore from jsonl populated" 1 "$( [ "$(sqlite3 "$D/restored_jsonl.xksm" "SELECT count(*) FROM memory")" -gt 0 ] && echo 1 || echo 0 )"
XKSM_STORE="$OLD_STORE"

# Mock-gh test: xksm backup --github MUST REFUSE public repo (isPrivate: false) and SUCCEED on private repo (isPrivate: true)
MOCKBIN="$D/mockbin"
mkdir -p "$MOCKBIN"
BARE_PRIV="$D/priv_remote.git"
rm -rf "$BARE_PRIV"
git init -q --bare "$BARE_PRIV"
cat > "$MOCKBIN/gh" <<EOGH
#!/bin/sh
if [ "\$1" = "repo" ] && [ "\$2" = "view" ]; then
    case "\$3" in
    *public-repo*)
        printf '{"isPrivate":false,"url":"file://%s"}\n' "$BARE_PRIV"
        exit 0
        ;;
    *private-repo*)
        printf '{"isPrivate":true,"url":"file://%s"}\n' "$BARE_PRIV"
        exit 0
        ;;
    *)
        exit 1
        ;;
    esac
fi
exit 1
EOGH
chmod 755 "$MOCKBIN/gh"
PUB_ERR=$(PATH="$MOCKBIN:$PATH" "$X" backup --github owner/public-repo 2>&1)
PUB_RC=$?
check "github backup refuses public repo rc" 1 "$( [ "$PUB_RC" -ne 0 ] && echo 1 || echo 0 )"
check "github backup refuses public repo msg" 1 "$(printf '%s' "$PUB_ERR" | grep -c 'refusing to push memories to non-private GitHub repo')"
PATH="$MOCKBIN:$PATH" "$X" backup --github owner/private-repo > /dev/null
check "github backup succeeds on private repo" 0 $?
check "github backup pushed commit to bare private repo" 1 "$(git --git-dir="$BARE_PRIV" rev-list --count main 2>/dev/null | grep -c '^1$')"

# xksm doctor on clean store exits 0
"$X" doctor > /dev/null
check "doctor passes on healthy store" 0 $?

echo "cli_harness: $((checks - fails))/$checks checks passed"
[ "$fails" -eq 0 ]
