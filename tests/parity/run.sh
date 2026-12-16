#!/bin/bash
# Test-suite parity: runs the full test suites (unit, integration, doc tests,
# `#[should_panic]`) of popular crates with plain cargo and with `forge test`,
# in dev and in release, and compares the outcome test by test.
#
#   tests/parity/run.sh [crate ...]          # default: every crate below
#
# Environment:
#   PARITY_DIR     where the crates, target dirs and logs go (default: target-parity)
#   PARITY_MODES   "dev release" by default
#   PARITY_JOBS    -j for each cargo (default 4)
#   PARITY_PAR     crates run at the same time (default 1)
#   PARITY_TABLE_ONLY=1  run nothing: print the table again from the logs of the last run
#   FORGE          the forge binary (default: target-plugin/release/forge)
#   FORGE_BACKEND  the plugin (default: target-plugin/release/librustc_codegen_forge.dylib)
#
# Prints one line per crate and mode:
#   crate mode | cargo pass/fail/ignored | forge pass/fail/ignored | SAME, DIFF or INCOMPLETE
# Differences and incomplete runs are recorded in $PARITY_DIR/logs/*.diff.
# Exits 1 for a difference or when either backend never reached a test summary.
#
# Tests that fail with cargo too (trybuild UI tests against a newer nightly)
# count as SAME. No known difference. The one of 2026-11-15,
#   memchr dev      memmem::tests::{forward,qc_fwd_matches_naive}: the crate's
#                   test profile (opt-level 3 with debug assertions) made
#                   `Finder::new(b"ab").find(&[b'#'; 17])` return Some(0),
# was the emitter's `merge_jump_tails` sending a `b` that other code
# branches to into a merged tail; fixed by 3eccb8a (found by bisecting with
# a differential check of memmem against a naive search, 2026-11-17).

set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
FORGE=${FORGE:-$ROOT/target-plugin/release/forge}
export FORGE_BACKEND=${FORGE_BACKEND:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
DIR=${PARITY_DIR:-$ROOT/target-parity}
MODES=${PARITY_MODES:-dev release}
JOBS=${PARITY_JOBS:-4}
PAR=${PARITY_PAR:-1}
CARGO="$HOME/.cargo/bin/cargo"
export FORGE_HOME=${FORGE_HOME:-$DIR/forge-home}
unset RUSTFLAGS CARGO_TARGET_DIR RUSTC_WRAPPER
[ -x "$FORGE" ] || { echo "no forge binary at $FORGE"; exit 2; }
[ -f "$FORGE_BACKEND" ] || { echo "no plugin at $FORGE_BACKEND"; exit 2; }
mkdir -p "$DIR/crates" "$DIR/logs"

# name | github repository | tag | extra `cargo test` arguments
CRATES='
serde_json|serde-rs/json|v1.0.128|
regex|rust-lang/regex|1.11.1|
itoa|dtolnay/itoa|1.0.11|
memchr|BurntSushi/memchr|2.8.3|
smallvec|servo/rust-smallvec|v1.13.2|
hashbrown|rust-lang/hashbrown|v0.15.1|
bytes|tokio-rs/bytes|v1.9.0|
rand|rust-random/rand|0.8.5|
base64|marshallpierce/rust-base64|v0.22.1|
unicode-segmentation|unicode-rs/unicode-segmentation|v1.12.0|
anyhow|dtolnay/anyhow|1.0.93|
thiserror|dtolnay/thiserror|2.0.3|
clap|clap-rs/clap|v4.5.21|
'
DEFAULT="serde_json regex itoa memchr smallvec hashbrown bytes rand base64 unicode-segmentation anyhow thiserror"

# The outcome of every test, one per line and sorted: "<name> ok|FAILED|ignored".
# Timings and the order tests ran in are not part of the comparison.
outcomes() {
  sed -En 's/^test (.*) \.\.\. (ok|FAILED|ignored).*$/\1 \2/p' "$1" | sort
}
count() { # count <log> <word>
  outcomes "$1" | grep -c " $2\$"
}
summary() { # "pass/fail/ignored", and "+build-error" when a test target did not compile or link
  s="$(count "$1" ok)/$(count "$1" FAILED)/$(count "$1" ignored)"
  grep -Eq '^error: could not compile|^error: linking with' "$1" && s="$s+build-error"
  echo "$s"
}

run_crate() {
  name=$1
  line=$(echo "$CRATES" | grep "^$name|") || { echo "$name: unknown crate"; return 2; }
  repo=$(echo "$line" | cut -d'|' -f2); tag=$(echo "$line" | cut -d'|' -f3); extra=$(echo "$line" | cut -d'|' -f4)
  src=$DIR/crates/$name
  [ -d "$src" ] || git clone -q --depth 1 --branch "$tag" "https://github.com/$repo" "$src" || { echo "$name: clone failed"; return 2; }
  rc=0
  for mode in $MODES; do
    flag=; [ "$mode" = release ] && flag=--release
    cl=$DIR/logs/$name.$mode.cargo.log; fl=$DIR/logs/$name.$mode.forge.log
    if [ -z "${PARITY_TABLE_ONLY:-}" ]; then
    (cd "$src" && CARGO_TARGET_DIR=$DIR/target/$name.cargo "$CARGO" +nightly test -j"$JOBS" $flag --no-fail-fast $extra) > "$cl" 2>&1
    (cd "$src" && CARGO_TARGET_DIR=$DIR/target/$name.forge "$FORGE" test -j"$JOBS" $flag --no-fail-fast $extra) > "$fl" 2>&1
    fi
    outcomes "$cl" > "$cl.out"; outcomes "$fl" > "$fl.out"
    diagnostics="$DIR/logs/$name.$mode.diff"
    if ! grep -q '^test result:' "$cl" || ! grep -q '^test result:' "$fl"; then
      printf 'Expected a test summary from both backends. See %s and %s.\n' "$cl" "$fl" > "$diagnostics"
      verdict=INCOMPLETE
      rc=1
    elif diff "$cl.out" "$fl.out" > "$diagnostics" && [ "$(summary "$cl")" = "$(summary "$fl")" ]; then
      verdict=SAME
    else
      verdict=DIFF
      rc=1
    fi
    printf '%-22s %-8s | cargo %-22s | forge %-22s | %s\n' "$name" "$mode" "$(summary "$cl")" "$(summary "$fl")" "$verdict"
  done
  return $rc
}

[ $# -gt 0 ] || set -- $DEFAULT
if [ "$PAR" -le 1 ]; then
  status=0
  for c in "$@"; do run_crate "$c" || status=1; done
else
  export -f run_crate outcomes count summary
  export CRATES DIR MODES JOBS CARGO FORGE
  printf '%s\n' "$@" | xargs -P "$PAR" -I{} bash -c 'run_crate {}'
  status=$?
  [ $status -eq 0 ] || status=1
fi
[ $status -eq 0 ] || echo "See parity diagnostics in $DIR/logs/*.diff."
exit $status
