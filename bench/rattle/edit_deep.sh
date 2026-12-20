#!/usr/bin/env bash
# usage: edit_deep.sh <project dir> <file> <n> [build args]
# n edits of the line `let _forge_edit = core::hint::black_box(<N>u64); // FORGE_EDIT`
# in <file> (a function body inside a dependency), each followed by a timed
# build. TOOL=cargo measures Cargo instead.
set -euo pipefail
export PATH="${FORGE_HOME:-$HOME/.forge}/bin:$PATH"
tool=${TOOL:-forge}
dir=$1; file=$2; n=$3; shift 3
cd "$dir"; "$tool" build -q "$@" >/dev/null 2>&1
ts=()
for _ in $(seq "$n"); do
  sed -i "s/black_box([0-9]*u64); \/\/ FORGE_EDIT/black_box($(date +%s%N | cut -c10-)u64); \/\/ FORGE_EDIT/" "$file"
  s=$(date +%s%N); "$tool" build -q "$@" >/dev/null 2>&1; e=$(date +%s%N)
  ts+=($(( (e - s) / 1000000 )))
done
printf '%s\n' "${ts[@]}" | sort -n |
  awk '{a[NR]=$1} END{printf "edit min %d ms  med %d ms  max %d ms (n=%d)\n",a[1],a[int((NR+1)/2)],a[NR],NR}'
