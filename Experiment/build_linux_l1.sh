#!/usr/bin/env bash
# M9.6 L1 Linux support: container (M5b) + B3 (M7.1/M7.2) build and run.
# Pre-registration: audit/m9_6_linux_l1_prereg_2026-12-02.md (Y1-Y7).
# No PowerShell, no source edits; artifacts in a temp dir.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC="${CC:-gcc}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

PASSES=0
FAILS=0
COMMON=(-O2 -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L -include time.h
        -I "$ROOT/core" -I "$ROOT/runtime")

ok()  { echo "PASS $1"; PASSES=$((PASSES + 1)); }
bad() { echo "FAIL $1"; tail -15 "$2" 2>/dev/null | sed 's/^/  /'; FAILS=$((FAILS + 1)); }

build() {
    local out="$1"
    shift
    if ! "$CC" "${COMMON[@]}" "$@" -o "$WORK/$out" -lm >"$WORK/build_$out.log" 2>&1; then
        bad "build $out" "$WORK/build_$out.log"
        return 1
    fi
    return 0
}

run_check() {
    local name="$1"
    local log="$2"
    local pattern="$3"
    shift 3
    "$@" >"$log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ] && grep -Eq "$pattern" "$log"; then
        ok "$name"
    else
        bad "$name" "$log"
    fi
}

err_check() {
    local name="$1"
    local log="$2"
    shift 2
    "$@" >"$log" 2>&1
    if [ $? -ne 0 ]; then ok "$name"; else bad "$name" "$log"; fi
}

echo "==> environment"
"$CC" --version | head -1
uname -r

echo "==> build"
build t_m5b     "$ROOT/core/test_m5b.c" "$ROOT/core/config_digest.c" "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_play    "$ROOT/runtime/play_main.c" "$ROOT/runtime/neuro_core.c" "$ROOT/runtime/neuro_dyn.c" "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_forge   "$ROOT/runtime/forge_main.c" "$ROOT/runtime/neuro_forge.c" "$ROOT/runtime/neuro_dyn.c" "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" || exit 1
build t_migrate "$ROOT/tools/neuro_migrate.c" "$ROOT/core/neuro_io.c" || exit 1
build t_b3      "$ROOT/tools/b3_m71.c" "$ROOT/runtime/neuro_b3.c" "$ROOT/runtime/neuro_mem.c" \
                "$ROOT/runtime/neuro_decode.c" "$ROOT/runtime/neuro_sleep.c" \
                "$ROOT/runtime/neuro_prim.c" "$ROOT/runtime/neuro_b3_state.c" \
                "$ROOT/core/neuro_io.c" "$ROOT/core/seed_bundle.c" \
                "$ROOT/core/config_digest.c" || exit 1
build t_b3play  "$ROOT/tools/b3_play.c" "$ROOT/runtime/neuro_mem.c" \
                "$ROOT/runtime/neuro_decode.c" "$ROOT/runtime/neuro_prim.c" \
                "$ROOT/core/neuro_io.c" || exit 1
ok "build 6 binaries"

mkdir -p "$WORK/m5b"
echo "==> M5b container"
run_check "M5b checks" "$WORK/m5b.log" 'M5b checks=42 failed=0' "$WORK/t_m5b" "$WORK/m5b"
if [ -f "$WORK/m5b/layers.neuro" ]; then ok "M5b layers.neuro"; else bad "M5b layers.neuro" "$WORK/m5b.log"; fi
run_check "play read-only" "$WORK/play.log" 'readonly=1' "$WORK/t_play" "$WORK/m5b/layers.neuro"
grep -Eq 'synapses=2048' "$WORK/play.log" && grep -Eq 'digest_ok=1' "$WORK/play.log" \
    && ok "play synapses/digest" || bad "play synapses/digest" "$WORK/play.log"
run_check "forge rollback" "$WORK/forge.log" 'restored=1' "$WORK/t_forge" "$WORK/m5b/forge.neuro" "$WORK/m5b"
run_check "migrate valid" "$WORK/migrate.log" 'migrate: ok' "$WORK/t_migrate" "$WORK/m5b/layers.neuro"
err_check "migrate bad version" "$WORK/mig_badver.log" "$WORK/t_migrate" "$WORK/m5b/bad_version.neuro"
err_check "migrate bad crc" "$WORK/mig_badcrc.log" "$WORK/t_migrate" "$WORK/m5b/bad_crc.neuro"

echo "==> B3"
run_check "b3 build" "$WORK/b3build.log" 'OK built' "$WORK/t_b3" build "$WORK/b3.neuro" 2001
run_check "b3 inspect format" "$WORK/b3inspect.log" 'format_version=1 block_count=5' "$WORK/t_b3" inspect "$WORK/b3.neuro"
grep -Eq 'INFO abi b3=1 mem=1 dec=1 sleep=1 prim=1' "$WORK/b3inspect.log" \
    && ok "b3 inspect ABI" || bad "b3 inspect ABI" "$WORK/b3inspect.log"
run_check "b3 train METRIC" "$WORK/b3train.log" '"stage":3' "$WORK/t_b3" train "$WORK/b3.neuro" --seed 2001
grep -Eq '"n_pairs":1002' "$WORK/b3train.log" && ok "b3 train n_pairs" || bad "b3 train n_pairs" "$WORK/b3train.log"

SHA_BEFORE=$(sha256sum "$WORK/b3.neuro" | cut -d' ' -f1)
run_check "b3 play" "$WORK/b3play.log" 'PLAY ' "$WORK/t_b3play" "$WORK/b3.neuro"
grep -Eq '"readonly":1' "$WORK/b3play.log" && grep -Eq '"stage":1' "$WORK/b3play.log" \
    && grep -Eq '"decoder_stage":3' "$WORK/b3play.log" \
    && ok "b3 play stage/readonly" || bad "b3 play stage/readonly" "$WORK/b3play.log"

if python3 - "$WORK/b3train.log" "$WORK/b3play.log" <<'PY'
import json, sys
def line(fn, prefix):
    for ln in open(fn, encoding="utf-8", errors="replace"):
        if ln.startswith(prefix):
            return json.loads(ln[len(prefix):])
    raise SystemExit("missing " + prefix)
m = line(sys.argv[1], "METRIC ")
p = line(sys.argv[2], "PLAY ")
if abs(m["clean_inter"] - p["acc"]) >= 1e-9:
    raise SystemExit("acc mismatch %r vs %r" % (m["clean_inter"], p["acc"]))
PY
then ok "b3 play acc == clean_inter"; else bad "b3 play acc == clean_inter" "$WORK/b3play.log"; fi

SHA_AFTER=$(sha256sum "$WORK/b3.neuro" | cut -d' ' -f1)
if [ "$SHA_BEFORE" = "$SHA_AFTER" ]; then ok "container unchanged by play"; else bad "container unchanged by play" "$WORK/b3play.log"; fi

echo "--- B3 metrics (Linux, non-bitwise reference) ---"
grep '^METRIC ' "$WORK/b3train.log" || true
grep '^PLAY ' "$WORK/b3play.log" || true

echo ""
echo "L1 RESULT pass=$PASSES fail=$FAILS"
[ "$FAILS" -eq 0 ]
