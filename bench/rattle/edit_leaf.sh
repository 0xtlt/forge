#!/usr/bin/env bash
# usage: edit_leaf.sh <project dir> <n> [build args]
# n edits of the `println!` format string in src/main.rs (the leaf binary),
# each followed by a timed build. TOOL=cargo measures Cargo instead.
set -euo pipefail
export PATH="${FORGE_HOME:-$HOME/.forge}/bin:$PATH"
tool=${TOOL:-forge}
dir=$1; n=$2; shift 2
cd "$dir"; "$tool" build -q "$@" >/dev/null 2>&1
ts=()
for _ in $(seq "$n"); do
  sed -i "s/println!(\"{} {} {} {}[^\"]*\"/println!(\"{} {} {} {}e$(date +%s%N)\"/" src/main.rs
  s=$(date +%s%N); "$tool" build -q "$@" >/dev/null 2>&1; e=$(date +%s%N)
  ts+=($(( (e - s) / 1000000 )))
done
printf '%s\n' "${ts[@]}" | sort -n |
  awk '{a[NR]=$1} END{printf "edit min %d ms  med %d ms  max %d ms (n=%d)\n",a[1],a[int((NR+1)/2)],a[NR],NR}'
