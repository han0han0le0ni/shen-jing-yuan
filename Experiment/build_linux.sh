#!/usr/bin/env bash
# M9.6 L0 Linux support: build and run 11 logic/unit cases with native gcc.
# Pre-registration: audit/m9_6_linux_prereg_2026-12-01.md (X1-X6).
# No PowerShell, no source edits; all artifacts go to a temp dir.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC="${CC:-gcc}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

PASSES=0
FAILS=0

build() {
    local out="$1"
    shift
    "$CC" -O2 -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L -include time.h \
        -I "$ROOT/core" -I "$ROOT/runtime" \
        "$@" -o "$WORK/$out" -lm
}

case_run() {
    local name="$1"
    local expect="$2"
    local out="$3"
    shift 3
    local log="$WORK/$name.log"
    if "$WORK/$out" "$@" >"$log" 2>&1 && grep -Eq "$expect" "$log"; then
        echo "PASS $name"
        PASSES=$((PASSES + 1))
    else
        echo "FAIL $name"
        tail -20 "$log" | sed 's/^/  /'
        FAILS=$((FAILS + 1))
    fi
}

echo "==> environment"
"$CC" --version | head -1
uname -r

echo "==> build"
build t_m0     "$ROOT/core/test_m0.c" "$ROOT/core/neuro_id.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_m5     "$ROOT/core/test_m5.c" "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_m5c    "$ROOT/core/test_runtime.c" "$ROOT/runtime/neuro_dyn.c" "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_m6prep "$ROOT/core/test_m6_prep.c" "$ROOT/runtime/neuro_dyn.c" "$ROOT/runtime/neuro_forge.c" "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_m6txn  "$ROOT/core/test_m6_txn.c" "$ROOT/runtime/neuro_dyn.c" "$ROOT/runtime/neuro_forge.c" "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_pdc    "$ROOT/tests/pdc.c" "$ROOT/runtime/neuro_pdc.c" || exit 1
build t_ppm    "$ROOT/tests/ppm.c" "$ROOT/runtime/neuro_ppm.c" || exit 1
build t_dec    "$ROOT/tests/abi_decode.c" "$ROOT/runtime/neuro_decode.c" || exit 1
build t_sleep  "$ROOT/tests/abi_sleep.c" "$ROOT/runtime/neuro_sleep.c" "$ROOT/runtime/neuro_decode.c" || exit 1
build t_prim   "$ROOT/tests/abi_prim.c" "$ROOT/runtime/neuro_prim.c" || exit 1
build t_mem    "$ROOT/tests/abi_mem.c" "$ROOT/runtime/neuro_mem.c" "$ROOT/core/neuro_io.c" || exit 1

echo "==> run"
case_run M0       'checks=96 failed=0'   t_m0
case_run M5       'checks=128 failed=0'  t_m5
case_run M5c      'checks=48 failed=0'   t_m5c "$WORK"
case_run M6-prep  'checks=46 failed=0'   t_m6prep "$WORK"
case_run M6-txn   'checks=55 failed=0'   t_m6txn "$WORK"
case_run PDc      'CHECKS 42 FAIL 0'     t_pdc
case_run PPm      'CHECKS 3109 FAIL 0'   t_ppm
case_run ABI-dec  'CHECKS 18 FAIL 0'     t_dec
case_run ABI-sleep 'CHECKS 16 FAIL 0'    t_sleep
case_run ABI-prim 'CHECKS 8 FAIL 0'      t_prim
case_run ABI-mem  'CHECKS 20 FAIL 0'     t_mem

echo ""
echo "L0 RESULT pass=$PASSES fail=$FAILS"
if [ "$FAILS" -ne 0 ]; then
    exit 1
fi
echo "==> M9.6 L0 PASS"
