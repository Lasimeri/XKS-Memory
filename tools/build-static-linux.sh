#!/bin/sh
# build-static-linux.sh: build a 100% statically linked, zero-glibc Linux x86_64 `xksm`
# binary using musl-gcc and the official SQLite amalgamation so one binary runs across
# Ubuntu, Debian, Fedora, RHEL, Alpine, Arch, and NixOS without GLIBC version coupling.
# Usage:
#   sh tools/build-static-linux.sh --sqlite /path/to/sqlite3.c [--out DIR]
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
sqlite_c=""
out_dir="$here/build-static"

while [ $# -gt 0 ]; do
    case "$1" in
    --sqlite) sqlite_c=$2; shift 2 ;;
    --out) out_dir=$2; shift 2 ;;
    -h | --help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "build-static-linux.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

if [ -z "$sqlite_c" ] || [ ! -f "$sqlite_c" ]; then
    echo "build-static-linux.sh: pass --sqlite /path/to/sqlite3.c (SQLite >= 3.42 amalgamation)" >&2
    exit 2
fi
if ! command -v musl-gcc > /dev/null 2>&1; then
    echo "build-static-linux.sh: musl-gcc not found on PATH" >&2
    exit 1
fi

rm -rf "$out_dir"
CC=musl-gcc cmake -S "$here" -B "$out_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-static -O3" \
    -DCMAKE_EXE_LINKER_FLAGS="-static" \
    -DXKSM_OPENCL=OFF \
    -DXKSM_TUI=OFF \
    -DXKSM_SQLITE_AMALGAMATION="$sqlite_c"
cmake --build "$out_dir" --target xksm_cli --parallel
file "$out_dir/xksm"
"$out_dir/xksm" --version
echo "static binary ready: $out_dir/xksm ($(wc -c < "$out_dir/xksm" | tr -d ' ') bytes)"
