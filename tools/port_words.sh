#!/bin/sh
# port_words.sh: natural-language word list for tools/port_build --words=FILE, harvested from
# local text (documentation, man pages); nothing is downloaded. Every regular file under the
# given directories is read: *.gz (gzip/zcat), *.zst (zstd/zstdcat), *.xz (xz/xzcat), and
# uncompressed text files (checked for absence of NUL bytes).
# Words: lowercase ASCII letters, 3 to 30 long, one per line, sorted, unique.
# usage: tools/port_words.sh OUT DIR...   e.g. tools/port_words.sh words.txt /usr/share/doc /usr/share/man
set -eu
[ $# -ge 2 ] || { echo "usage: $0 OUT DIR..." >&2; exit 2; }
out=$1
shift
export LC_ALL=C
have() { command -v "$1" > /dev/null 2>&1; }

is_text() {
    # POSIX-safe binary check: inspect the first 8 KiB for NUL bytes (no GNU grep -I dependency).
    # If tr removes any NUL byte, byte count changes -> treat as binary.
    f=$1
    n1=$(dd if="$f" bs=8192 count=1 2>/dev/null | wc -c)
    [ "$n1" -gt 0 ] || return 1
    n2=$(dd if="$f" bs=8192 count=1 2>/dev/null | tr -d '\000' | wc -c)
    [ "$n1" = "$n2" ]
}

find "$@" -type f -print | while IFS= read -r f; do
    case $f in
    *.gz)
        if have zcat; then zcat -- "$f" 2>/dev/null || true
        elif have gzip; then gzip -dc -- "$f" 2>/dev/null || true
        fi
        ;;
    *.zst)
        if have zstdcat; then zstdcat -- "$f" 2>/dev/null || true
        elif have zstd; then zstd -dc -- "$f" 2>/dev/null || true
        fi
        ;;
    *.xz)
        if have xzcat; then xzcat -- "$f" 2>/dev/null || true
        elif have xz; then xz -dc -- "$f" 2>/dev/null || true
        fi
        ;;
    *)
        if is_text "$f"; then cat -- "$f"; fi
        ;;
    esac
done | tr 'A-Z' 'a-z' | tr -c 'a-z\n' '\n' | grep -E '^[a-z]{3,30}$' | sort -u > "$out"
wc -l < "$out" | sed "s|^|$out: |; s|\$| words|"
