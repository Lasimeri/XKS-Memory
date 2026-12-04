#!/bin/sh
# install_smoke.sh: end-to-end smoke test of tools/install.sh in an isolated scratch HOME
# with a non-default --prefix that is intentionally NOT on PATH.
# Covers:
#   1. install.sh --check
#   2. fresh install to custom --prefix (off PATH), with pre-existing omp mcp.json + profile
#   3. AGY plugin atomic install + strict validation (agy plugin validate --strict --json)
#   4. non-clobbering omp mcp.json merge (preserves sibling MCP server + wires xks-memory)
#   5. stamped wrapper resolution (AGY hook/MCP, Claude hook/run, Cursor hook) off PATH
#   6. upgrade-in-place (2nd install.sh run) preserving stored turns
#   7. xksm doctor + xksm verify
#   8. install.sh --uninstall removing binaries/links while preserving $XKSM_HOME memories
# usage: tests/install_smoke.sh [REPO_DIR]
set -eu
src=${1:-$(cd "$(dirname "$0")/.." && pwd)}
work=$(mktemp -d "${TMPDIR:-/tmp}/xksm-install-smoke.XXXXXX")
cleanup() { rm -rf "$work"; }
trap cleanup EXIT INT TERM

fail() {
    echo "FAIL: $1" >&2
    exit 1
}

echo "== install_smoke: scratch=$work"
export HOME="$work/home"
export XKSM_HOME="$work/memories"
unset XKSM_STORE XKSM_BIN
prefix="$work/custom-prefix"

mkdir -p "$HOME/.gemini/config" \
         "$HOME/.omp/agent" \
         "$HOME/.omp/profiles/custom/agent"

# Pre-seed an existing omp mcp.json with a sibling server that MUST NOT be clobbered
cat > "$HOME/.omp/agent/mcp.json" << 'EOF'
{
  "mcpServers": {
    "other-tool": {
      "command": "/bin/true",
      "args": ["--keep-me"]
    }
  }
}
EOF

echo "== 1. install.sh --check"
sh "$src/tools/install.sh" --check

echo "== 2. install to non-default --prefix (not on PATH)"
# Strip any existing ~/.local/bin or custom prefix from PATH to prove stamped wrappers work
clean_path=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v "$prefix" | grep -v '\.local/bin' | paste -sd ':' -)
PATH="$clean_path" sh "$src/tools/install.sh" --prefix "$prefix" --no-claude --no-test

[ -x "$prefix/bin/xksm" ] || fail "xksm binary missing in $prefix/bin"
[ -f "$prefix/lib/libxksm.a" ] || fail "libxksm.a missing in $prefix/lib"
[ -f "$prefix/include/xksm.h" ] || fail "xksm.h missing in $prefix/include"

echo "== 3. AGY plugin installed and strictly valid"
agy_dst="$HOME/.gemini/config/plugins/xks-memory"
[ -f "$agy_dst/plugin.json" ] || fail "AGY plugin.json missing"
[ -x "$agy_dst/scripts/xksm-agy-hook" ] || fail "AGY hook script not executable"
[ -x "$agy_dst/scripts/xksm-agy-mcp" ] || fail "AGY MCP wrapper not executable"
if command -v agy > /dev/null 2>&1; then
    agy plugin validate "$agy_dst" --strict --json > /dev/null || fail "AGY plugin failed strict validation"
fi

echo "== 4. non-clobbering omp wiring (default + custom profile)"
[ -L "$HOME/.omp/agent/hooks/pre/xks-memory.ts" ] || fail "default omp hook symlink missing"
[ -L "$HOME/.omp/profiles/custom/agent/hooks/pre/xks-memory.ts" ] || fail "profile omp hook symlink missing"
grep -q '"other-tool"' "$HOME/.omp/agent/mcp.json" || fail "omp mcp.json clobbered existing sibling server"
grep -q '"xks-memory"' "$HOME/.omp/agent/mcp.json" || fail "omp mcp.json missing xks-memory entry"
grep -q "$prefix/bin/xksm" "$HOME/.omp/agent/mcp.json" || fail "omp mcp.json does not point to stamped prefix"
grep -q "const STAMPED_XKSM_BIN = \"$prefix/bin/xksm\";" "$prefix/share/xks-memory/omp/xks-memory.ts" || fail "omp extension not stamped with prefix"

echo "== 5. stamped wrappers resolve off-PATH binary"
PATH="$clean_path" "$agy_dst/scripts/xksm-agy-mcp" version | grep -q '^xksm ' || fail "xksm-agy-mcp failed off PATH"
PATH="$clean_path" "$prefix/share/xks-memory/claude-code/plugin/scripts/xksm-run" version | grep -q '^xksm ' || fail "xksm-run failed off PATH"
[ -x "$prefix/share/xks-memory/cursor/scripts/xksm-cursor-hook" ] || fail "Cursor hook missing"
grep -q "STAMPED_XKSM_BIN=\"$prefix/bin/xksm\"" "$prefix/share/xks-memory/cursor/scripts/xksm-cursor-hook" || fail "Cursor hook not stamped"

echo "== 6. store a turn, run doctor, and upgrade in place"
printf 'install smoke test memory alpha' | "$prefix/bin/xksm" turn --harness smoke --session s1 --role user
"$prefix/bin/xksm" doctor
"$prefix/bin/xksm" verify
PATH="$clean_path" sh "$src/tools/install.sh" --prefix "$prefix" --no-claude --no-test
"$prefix/bin/xksm" sessions smoke | grep -q 's1' || fail "upgrade-in-place lost stored session"
"$prefix/bin/xksm" verify

echo "== 7. uninstall removes binaries/links and preserves memories + sibling MCP"
sh "$src/tools/install.sh" --prefix "$prefix" --no-claude --uninstall
[ ! -e "$prefix/bin/xksm" ] || fail "uninstall did not remove xksm"
[ ! -e "$prefix/bin/xksm-tui" ] || fail "uninstall did not remove xksm-tui"
[ ! -e "$prefix/lib/libxksm.a" ] || fail "uninstall did not remove libxksm.a"
[ ! -e "$prefix/include/xksm.h" ] || fail "uninstall did not remove xksm.h"
[ ! -e "$prefix/share/xks-memory" ] || fail "uninstall did not remove share/xks-memory"
[ ! -e "$agy_dst" ] || fail "uninstall did not remove AGY plugin"
[ ! -e "$HOME/.omp/agent/hooks/pre/xks-memory.ts" ] || fail "uninstall did not remove default omp hook"
[ ! -e "$HOME/.omp/profiles/custom/agent/hooks/pre/xks-memory.ts" ] || fail "uninstall did not remove profile omp hook"
grep -q '"other-tool"' "$HOME/.omp/agent/mcp.json" || fail "uninstall clobbered sibling MCP server"
[ -f "$XKSM_HOME/.index/agents.xksm" ] || fail "uninstall touched memories in $XKSM_HOME!"

echo "== install_smoke: ALL CHECKS PASSED"
