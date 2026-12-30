#!/usr/bin/env bash
# Run C11 and C++11 clients against the Cargo, Forge and ASan libraries.
set -euo pipefail
repo=$(realpath "${1:-.}")
cd "$repo"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
export CARGO_BUILD_JOBS=2 FORGE_THREADS=2 FORGE_JOBS=2 FORGE_CODEGEN_THREADS=2
export FORGE_SCHEDULER=0 FORGE_HOME="$tmp/home" FORGE_STORE="$tmp/store"
export FORGE_NO_LLVM_FALLBACK=1 ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
host=x86_64-unknown-linux-gnu
test "$(rustc -vV | sed -n 's/^host: //p')" = "$host"
export CARGO_TARGET_DIR="$tmp/asan"
RUSTFLAGS=-Zsanitizer=address cargo test --locked --offline --target "$host" \
    -p forge-rt -p forge-serde -p forge-json -p forge-yaml -p forge-toml \
    -p forge-std -p forge-std-json --lib --tests
for mode in cargo forge asan; do
    echo "ABI mode $mode"
    export CARGO_TARGET_DIR="$tmp/$mode"
    lib="$CARGO_TARGET_DIR/release"
    common=(build --release --locked --offline -p forge-std-json)
    extras=()
    case "$mode" in
        cargo) cargo "${common[@]}" ;;
        forge) "$repo/target/release/forge" "${common[@]}" --no-llvm-fallback ;;
        asan)
            RUSTFLAGS=-Zsanitizer=address cargo "${common[@]}" --target "$host"
            lib="$CARGO_TARGET_DIR/$host/release"
            extras=(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie)
            ;;
    esac
    (
        cd crates/forge-std-json
        flags=(-pedantic -Wall -Wextra -Werror -Iinclude "${extras[@]}" examples/event.c)
        cc -std=c11 "${flags[@]}" -L"$lib" -lforge_std_json -Wl,-rpath,"$lib" -o "$tmp/dynamic"
        "$tmp/dynamic"
        c++ -x c++ -std=c++11 "${flags[@]}" -x none "$lib/libforge_std_json.a" \
            -ldl -lpthread -lm -o "$tmp/static"
        "$tmp/static"
        python3 -B - "$lib/libforge_std_json.so" <<'PY'
from pathlib import Path
import re, subprocess, sys
symbols = subprocess.check_output(["nm","-D","--defined-only",sys.argv[1]],text=True)
header = Path("include/forge_std_json.h").read_text()
names = set(re.findall(r"\b(forge_(?:rt_str|std_json)_[A-Za-z0-9_]+)\s*\(", header))
loaded = {line.split()[-1] for line in symbols.splitlines() if line}
assert len(names) == 10 and names <= loaded, sorted(names - loaded)
print("All ten C functions exported:", ", ".join(sorted(names)))
PY
    )
done
