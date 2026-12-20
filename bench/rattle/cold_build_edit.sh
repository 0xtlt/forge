#!/usr/bin/env bash
# usage: cold_build_edit.sh <cargo|forge> <project dir> [--release]
# Cold build (empty target/ and, for forge, empty store), no-op rebuild, three
# leaf edits, then a copy of the project in a second directory.
set -euo pipefail
forge_home=${FORGE_HOME:-$HOME/.forge}
export PATH="$forge_home/bin:$PATH"
tool=$1; dir=$(cd "$2" && pwd); shift 2; prof=("$@")
cd "$dir"
TIMEFORMAT='%R %U %S'
t() { { time "$@" >/dev/null 2>&1; } 2>&1 | awk '{printf "%.3f wall %.2f cpu\n",$1,$2+$3}'; }
rm -rf target
if [ "$tool" = forge ]; then rm -rf "$forge_home/store"; fi
echo "cold : $(t "$tool" build -q "${prof[@]}")"
echo "noop : $(t "$tool" build -q "${prof[@]}")"
for i in 1 2 3; do
  # A value built before is a store hit, not an edit: every value is new.
  sed -i "s/println!(\"{} {} {} {}[^\"]*\"/println!(\"{} {} {} {}c$(date +%s%N)\"/" src/main.rs
  echo "edit$i: $(t "$tool" build -q "${prof[@]}")"
done
wt2="$dir.wt2"
rm -rf "$wt2"; mkdir -p "$wt2"
cp -r src Cargo.toml Cargo.lock "$wt2"/
[ -f rust-toolchain.toml ] && cp rust-toolchain.toml "$wt2"/
cd "$wt2"; echo "wt2  : $(t "$tool" build -q "${prof[@]}")"
