#!/usr/bin/env bash
# Exercise automatic ccache integration. Requires ccache and native compilers.
set -euo pipefail
forge=$(command -v "${1:-forge}")
forge=$(cd "$(dirname "$forge")" && pwd)/$(basename "$forge")
ccache=$(command -v ccache)
host=$(rustc -vV | sed -n 's/^host: //p')
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
export FORGE_HOME="$tmp/forge" FORGE_STORE="$tmp/store" CARGO_TARGET_DIR="$tmp/target"
export CCACHE_DIR="$tmp/ccache" CCACHE_CONFIGPATH="$tmp/ccache.conf"
unset FORGE_NATIVE_CACHE CCACHE_DISABLE CCACHE_COMPILER CCACHE_PATH
unset TEST_NATIVE_CC TEST_NATIVE_CXX TEST_NATIVE_LAUNCHER
touch "$CCACHE_CONFIGPATH"

cat > Cargo.toml <<'EOF'
[package]
name = "native-cache-check"
version = "0.1.0"
edition = "2024"
links = "fixture"
EOF
mkdir -p src
cat > src/main.rs <<'EOF'
unsafe extern "C" {
    fn answer() -> i32;
    fn bonus() -> i32;
}
fn main() {
    println!("{}", unsafe { answer() + bonus() });
}
EOF
cat > src/answer.c <<'EOF'
#if __has_include("value.h")
#include "value.h"
#else
#define VALUE 39
#endif
int answer(void) { return VALUE; }
EOF
cat > src/bonus.cpp <<'EOF'
extern "C" int bonus() { return 3; }
EOF
cat > build.rs <<'EOF'
use std::{env, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let launcher = env::var_os("TEST_NATIVE_LAUNCHER");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-env-changed=TEST_NATIVE_LAUNCHER");
    for (name, default, source, object) in [
        ("TEST_NATIVE_CC", "cc", "src/answer.c", "answer.o"),
        ("TEST_NATIVE_CXX", "c++", "src/bonus.cpp", "bonus.o"),
    ] {
        println!("cargo:rerun-if-env-changed={name}");
        let compiler = env::var_os(name).unwrap_or_else(|| default.into());
        let mut cmd = match &launcher {
            Some(launcher) => {
                let mut cmd = Command::new(launcher);
                cmd.arg(compiler);
                cmd
            }
            None => Command::new(compiler),
        };
        assert!(cmd.args(["-c", source, "-o"]).arg(out.join(object)).status().unwrap().success());
    }
    assert!(Command::new("ar").arg("crs").arg(out.join("libfixture.a"))
        .args([out.join("answer.o"), out.join("bonus.o")]).status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fixture");
}
EOF

stats() {
    "$ccache" --print-stats | awk '$1=="cache_miss"{miss=$2}
        $1=="preprocessed_cache_hit"{hit=$2} END{print hit+0, miss+0}'
}
check() {
    local before after hits misses
    read -r before after < <(stats)
    "$forge" build --offline --release --llvm --target "$host" "${@:4}"
    test "$("$CARGO_TARGET_DIR/$host/release/native-cache-check")" = "$1"
    read -r hits misses < <(stats)
    test "$((hits-before)) $((misses-after))" = "$2 $3"
}

check 42 0 2
rm -rf "$CARGO_TARGET_DIR"
check 42 2 0
echo '#define VALUE 40' > src/value.h
check 43 1 1
export TEST_NATIVE_LAUNCHER="$ccache"
check 43 2 0
unset TEST_NATIVE_LAUNCHER
export TEST_NATIVE_CC=/usr/bin/cc TEST_NATIVE_CXX=/usr/bin/c++
check 43 0 0
unset TEST_NATIVE_CC TEST_NATIVE_CXX
rm -rf "$CARGO_TARGET_DIR"
FORGE_NATIVE_CACHE=0 check 43 0 0
rm -rf "$CARGO_TARGET_DIR"
CCACHE_COMPILER=/usr/bin/false check 43 0 0
rm -rf "$CARGO_TARGET_DIR"
check 43 0 0 --no-store
echo "automatic native cache passed"
