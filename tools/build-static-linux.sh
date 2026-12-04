#!/bin/sh
# build-static-linux.sh: build a 100% statically linked, zero-glibc, zero-SQLite Linux x86_64
# `xksm` binary using musl-gcc so one binary runs across Ubuntu, Debian, Fedora, RHEL, Alpine,
# Arch, and NixOS with zero external runtime dependencies.
# Usage:
#   sh tools/build-static-linux.sh [--out DIR]
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
out_dir="$here/build-static"

while [ $# -gt 0 ]; do
    case "$1" in
    --out) out_dir=$2; shift 2 ;;
    --sqlite) shift 2 ;; # accepted for backward compatibility; runtime xksm is zero-SQLite
    -h | --help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "build-static-linux.sh: unknown option $1" >&2; exit 2 ;;
    esac
done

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
    -DXKSM_BUILD_PORT=OFF
cmake --build "$out_dir" --target xksm_cli --parallel
file "$out_dir/xksm"
"$out_dir/xksm" --version
echo "static binary ready: $out_dir/xksm ($(wc -c < "$out_dir/xksm" | tr -d ' ') bytes)"
