#!/bin/sh
# tui_golden.sh: headless golden and regression test of xksm-tui. Builds the fixture store
# with the CLI, runs the key scripts in tests/tui and compares every screen (text + styled
# runs) byte for byte with tests/tui/golden (in UTF-8 and C locales plus 79x19 small screen),
# then runs targeted regression checks: 80x20 Help overlay borders, delete-last-row clamping,
# NO_COLOR=1 rendering, empty-store onboarding box, and Tab 6 Backup (local snapshot + verify).
# usage: tui_golden.sh XKSM_TUI XKSM_CLI SCRATCH_DIR   (UPDATE=1 rewrites the golden files)
set -u
abs() { case $1 in /*) echo "$1" ;; *) echo "$(pwd)/$1" ;; esac; }
T=$(abs "$1")
XKSM_CLI=$(abs "$2")
D=$(abs "$3")
G=$(cd "$(dirname "$0")/tui" && pwd)
export XKSM_CLI TZ=UTC XKSM_HOME=root
# session files are written (into ./root of each run) so the integrity screens have files
unset XKSM_STORE NO_COLOR XKSM_MIRROR
mkdir -p "$D"
fails=0
run() { # run NAME LOCALE SIZE SCRIPT
    w=$D/$1
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap"
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        LC_ALL=$2 XKSM_STORE=fixture.xksm "$T" --script "$G/$4" --snapshot snap --size "$3" fixture.xksm > /dev/null) ||
        { echo "FAIL: $1: the run itself failed"; fails=$((fails + 1)); return; }
}
run utf8 C.UTF-8 200x50 golden.script
run c C 200x50 golden.script
run small C.UTF-8 79x19 small.script
if [ "${UPDATE-}" = 1 ] && [ "$fails" = 0 ]; then
    find "$G/golden" -name '*.txt' -type f -delete
    cp "$D"/utf8/snap/*.txt "$D"/small/snap/*.txt "$G/golden/"
    echo "tui_golden: golden files rewritten ($(ls "$G/golden" | wc -l | tr -d ' '))"
    exit 0
fi
n=0
for f in "$G"/golden/*.txt; do
    b=$(basename "$f")
    for r in utf8 c small; do
        [ -f "$D/$r/snap/$b" ] || continue
        n=$((n + 1))
        if ! cmp -s "$f" "$D/$r/snap/$b"; then
            fails=$((fails + 1))
            echo "FAIL: $r/$b differs from the golden file:"
            diff "$f" "$D/$r/snap/$b" | head -n 20
        fi
    done
done
want=$(($(ls "$G"/golden/*.txt | wc -l) * 2 - 1))
[ "$n" = "$want" ] || { echo "FAIL: $n screens compared, expected $want"; fails=$((fails + 1)); }

# ---- regression checks (v0.4.0) -----------------------------------------------------------
reg_ok=0
reg_total=0

check_reg() { # check_reg NAME
    reg_total=$((reg_total + 1))
    if "$@"; then
        reg_ok=$((reg_ok + 1))
    else
        echo "FAIL: regression $1"
        fails=$((fails + 1))
    fi
}

# 1. 80x20 Help overlay fits inside borders + 6-tab header does not clip right border
reg_help_80x20() {
    w=$D/reg_help80
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap"
    cat > "$w/s.script" << 'EOF'
Snap:header
?
Snap:help
Esc
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 80x20 fixture.xksm > /dev/null) || return 1
    grep -q '6 Backup' "$w/snap/header.txt" || return 1
    # row 2 of header box must end with right border '│' (not clipped by separator)
    sed -n '2p' "$w/snap/header.txt" | grep -q '│$' || return 1
    # help overlay at 80x20 must keep bottom box corner intact on line 19 (0-based row 18)
    sed -n '19p' "$w/snap/help.txt" | grep -q '└.*┘' || return 1
    grep -q 'Backup' "$w/snap/help.txt" || return 1
}

# 2. Delete-last-row clamping (no OOB panic after deleting last item in turns/search/memories)
reg_delete_last() {
    w=$D/reg_dellast
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap"
    cat > "$w/s.script" << 'EOF'
3
Enter
End
d
y
Down
Enter
Esc
Snap:after-del
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 120x30 fixture.xksm > /dev/null) || return 1
    grep -q 'deleted' "$w/snap/after-del.txt" || return 1
}

# 3. NO_COLOR=1 clean run
reg_no_color() {
    w=$D/reg_nocolor
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap"
    printf '5\nSnap:store\n6\nSnap:backup\n' > "$w/s.script"
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        NO_COLOR=1 LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 120x30 fixture.xksm > /dev/null) || return 1
    grep -q 'SIMD ' "$w/snap/store.txt" || return 1
    grep -q 'Backup and Export' "$w/snap/backup.txt" || return 1
}

# 4. Empty-store onboarding box
reg_empty_onboarding() {
    w=$D/reg_empty
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap"
    printf 'Snap:empty\n' > "$w/s.script"
    (cd "$w" && "$XKSM_CLI" init empty.xksm > /dev/null &&
        LC_ALL=C.UTF-8 XKSM_STORE=empty.xksm "$T" --script s.script --snapshot snap --size 100x26 empty.xksm > /dev/null) || return 1
    grep -q 'Welcome to XKS-Memory (0 memories stored)' "$w/snap/empty.txt" || return 1
    grep -q 'xksm backup --github' "$w/snap/empty.txt" || return 1
}

# 5. Tab 6 Backup: local live-safe backup (B) + verify backup (V)
reg_backup_tab() {
    w=$D/reg_backup
    [ -d "$w" ] && find "$w" -depth -delete
    mkdir -p "$w/snap"
    cat > "$w/s.script" << 'EOF'
6
B
Snap:after-backup
V
Snap:after-verify
EOF
    (cd "$w" && sh "$G/fixture.sh" "$XKSM_CLI" fixture.xksm &&
        LC_ALL=C.UTF-8 XKSM_STORE=fixture.xksm "$T" --script s.script --snapshot snap --size 140x32 fixture.xksm > /dev/null) || return 1
    grep -q 'backup written to ' "$w/snap/after-backup.txt" || return 1
    grep -q 'agents-.*\.xksm' "$w/snap/after-backup.txt" || return 1
    grep -q 'backup verified ' "$w/snap/after-verify.txt" || return 1
    grep -q 'xksm backup --github' "$w/snap/after-verify.txt" || return 1
}

check_reg reg_help_80x20
check_reg reg_delete_last
check_reg reg_no_color
check_reg reg_empty_onboarding
check_reg reg_backup_tab

echo "tui_golden: $((n - fails + reg_total - reg_ok))/$n golden screens + $reg_ok/$reg_total regressions passed"
[ "$fails" = 0 ]
