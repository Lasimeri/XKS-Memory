#!/bin/sh
# release-check.sh: prove a release builds and runs from its source alone, on this machine.
# Takes a clean copy (a git clone of a repository, or a release's source tarball), runs
# tools/install.sh --check, installs into a scratch prefix and a scratch memory root (never
# the real ones), runs clippy, doctor, turn/sessions/verify, backup -> verify -> restore,
# headless TUI check, upgrade-in-place, and --uninstall preserving memories.
#   tools/release-check.sh [--tag vX.Y.Z] [SOURCE]
#     SOURCE    a repository to clone (path or URL; default: this repository's own directory)
#     --tag T   check out tag T of the clone, or with a github.com URL fetch the tag's tarball
#               (exactly what a release download is: no git history)
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
have() { command -v "$1" > /dev/null 2>&1; }
tag=""
src=""
while [ $# -gt 0 ]; do
    case "$1" in
    --tag)
        if [ $# -lt 2 ] || [ -z "${2-}" ]; then
            echo "release-check.sh: --tag requires a value (see --help)" >&2
            exit 2
        fi
        tag=$2
        shift 2
        ;;
    -h | --help) sed -n '2,11p' "$0"; exit 0 ;;
    -*)
        echo "release-check.sh: unknown option $1 (see --help)" >&2
        exit 2
        ;;
    *) src=$1; shift ;;
    esac
done
[ -n "$src" ] || src=$here

case "$src" in
https://github.com/*)
    if [ -n "$tag" ]; then
        for t in curl sha256sum tar; do
            have "$t" || { echo "release-check.sh: required tool missing: $t" >&2; exit 1; }
        done
    else
        have git || { echo "release-check.sh: required tool missing: git" >&2; exit 1; }
    fi
    ;;
*)
    have git || { echo "release-check.sh: required tool missing: git" >&2; exit 1; }
    ;;
esac

work=$(mktemp -d "${TMPDIR:-/tmp}/xksm-release-check.XXXXXX")
echo "== scratch: $work"
case "$src" in
https://github.com/*)
    if [ -n "$tag" ]; then
        url="${src%.git}/archive/refs/tags/$tag.tar.gz"
        echo "== tarball $url"
        curl -fsSL -o "$work/src.tar.gz" "$url"
        echo "   $(wc -c < "$work/src.tar.gz") bytes, sha256 $(sha256sum "$work/src.tar.gz" | cut -c1-64)"
        mkdir "$work/x"
        tar -xzf "$work/src.tar.gz" -C "$work/x"
        tree=$(find "$work/x" -mindepth 1 -maxdepth 1 -type d | head -n 1)
    else
        git clone -q "$src" "$work/src"
        tree=$work/src
    fi
    ;;
*)
    git clone -q "$src" "$work/src"
    tree=$work/src
    [ -n "$tag" ] && git -C "$tree" checkout -q "$tag"
    ;;
esac
[ -d "$tree/.git" ] && echo "== source: $(git -C "$tree" log --oneline -1)"

export HOME="$work/userhome"
mkdir -p "$HOME"
export XKSM_HOME="$work/home"
unset XKSM_STORE

echo "== install.sh --check"
sh "$tree/tools/install.sh" --check

t0=$(date +%s)
sh "$tree/tools/install.sh" --prefix "$work/prefix" --no-claude --no-agy --no-omp --no-codex --no-cursor
echo "== install from source: $(($(date +%s) - t0)) s"
bin=$work/prefix/bin

if [ -x "$bin/xksm-tui" ] && have cargo && cargo clippy --version > /dev/null 2>&1; then
    echo "== cargo clippy --offline --locked -- -D warnings"
    (cd "$tree/tui" && XKSM_LIB_DIR="$tree/build-install" cargo clippy --offline --locked --all-targets -- -D warnings)
fi

echo "== xksm doctor"
"$bin/xksm" doctor

printf 'placeholder release-check turn' | "$bin/xksm" turn --harness release-check --session s1 --role user
"$bin/xksm" sessions release-check
"$bin/xksm" verify

echo "== backup -> verify -> restore"
"$bin/xksm" backup --to "$work/bak"
"$bin/xksm" backup --verify "$work/bak"
XKSM_HOME="$work/restored-home" "$bin/xksm" restore "$work/bak" --replace
XKSM_HOME="$work/restored-home" "$bin/xksm" verify

if [ -x "$bin/xksm-tui" ]; then
    "$bin/xksm-tui" --version
    printf 'Snap:first\n' > "$work/tui.script"
    (cd "$work" && "$bin/xksm-tui" --script tui.script --snapshot snap "$XKSM_HOME/.index/agents.art" > /dev/null)
    if ! grep -q 'placeholder release-check turn' "$work/snap/first.txt"; then
        echo "FAIL: xksm-tui snapshot did not show the turn" >&2
        exit 1
    fi
    echo "== xksm-tui shows the turn"
fi

echo "== upgrade-in-place (2nd install.sh)"
sh "$tree/tools/install.sh" --prefix "$work/prefix" --no-claude --no-agy --no-omp --no-codex --no-cursor --no-test
"$bin/xksm" verify

echo "== uninstall preserves memories"
sh "$tree/tools/install.sh" --prefix "$work/prefix" --no-claude --no-agy --no-omp --no-codex --no-cursor --uninstall
if [ -e "$bin/xksm" ] || [ -e "$work/prefix/share/xks-memory" ]; then
    echo "FAIL: uninstall left installed files behind" >&2
    exit 1
fi
if [ ! -d "$XKSM_HOME/.index/agents.art" ]; then
    echo "FAIL: uninstall removed memories in $XKSM_HOME" >&2
    exit 1
fi

echo "== release check passed; scratch left in $work (delete it when done)"
