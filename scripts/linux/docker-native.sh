#!/bin/sh
# `forge docker` with the Forge backend, end to end, with a real `docker
# build`: generates a Dockerfile for a small crate (a registry dependency
# with a proc-macro, a build script), builds it for linux/arm64
# (FORGE_LINUX_ARCH=amd64: linux/amd64) from this checkout, and checks that
#
# * the image builds `forge` and librustc_codegen_forge.so, `forge setup`
#   installs them and `forge doctor` passes, in the container;
# * `cook` and `forge build` compile without `--llvm`, and the executable
#   is not the one LLVM gives (the `--llvm` Dockerfile is built too);
# * after an edit of src/main.rs the recipe has the same bytes and Docker
#   keeps the `cook` layer;
# * the scratch image runs, before and after the edit.
#
# usage: scripts/linux/docker-native.sh [FORGE]   (default: target/release/forge)
#
# Everything goes through a buildx builder of its own (its cache mounts
# included); the builder, the images and the temporary files are removed
# at the end, whatever happens.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ARCH=${FORGE_LINUX_ARCH:-arm64}
FORGE=${1:-$ROOT/target/release/forge}
[ -x "$FORGE" ] || { echo "error: $FORGE not found: cargo build --release -p forge-tool, or pass the path of forge" >&2; exit 2; }
FORGE=$(cd "$(dirname "$FORGE")" && pwd)/$(basename "$FORGE")
NAME=forge-docker-native-$ARCH-$(date +%s)-$$
WORK=$(mktemp -d)
CREATED=0
cleanup() {
    docker rm -f "$NAME-forge" "$NAME-llvm" >/dev/null 2>&1 || true
    docker rmi -f "$NAME:first" "$NAME:forge" "$NAME:llvm" >/dev/null 2>&1 || true
    if [ "$CREATED" = 1 ]; then
        docker buildx rm -f "$NAME" >/dev/null 2>&1 || true
    fi
    rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

# Forge's sources without what a build left there: the whole directory is
# sent to Docker.
mkdir -p "$WORK/forge-src" "$WORK/app/src"
tar -C "$ROOT" --exclude=./target --exclude='./target-*' --exclude=./.git --exclude=./bench/out -cf - . | tar -C "$WORK/forge-src" -xf -

cd "$WORK/app"
cat > Cargo.toml <<'EOF'
[package]
name = "hello-forge"
version = "0.1.0"
edition = "2021"

[dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = "1"
EOF
cat > build.rs <<'EOF'
fn main() {
    println!("cargo:rustc-env=HELLO_BUILT_BY=build-script");
}
EOF
main_rs() {
    cat > src/main.rs <<EOF
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Greeting {
    message: String,
    tags: Vec<String>,
}

fn fib(n: u64) -> u64 {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}

fn main() {
    let g = Greeting { message: "$1".into(), tags: vec![env!("HELLO_BUILT_BY").into()] };
    let json = serde_json::to_string(&g).unwrap();
    assert_eq!(serde_json::from_str::<Greeting>(&json).unwrap(), g);
    let sums: Vec<u64> = (0..4u64)
        .map(|t| std::thread::spawn(move || (0..1000u64).map(|i| i * t).sum::<u64>()))
        .map(|h| h.join().unwrap())
        .collect();
    let caught = std::panic::catch_unwind(|| -> u8 { panic!("caught") }).is_err();
    println!("{json} fib(25)={} sums={sums:?} caught={caught}", fib(25));
}
EOF
}
expected() {
    printf '{"message":"%s","tags":["build-script"]} fib(25)=75025 sums=[0, 499500, 999000, 1498500] caught=true' "$1"
}
main_rs "first"
"$FORGE" generate-lockfile

"$FORGE" docker init --base scratch
"$FORGE" docker init --base scratch --llvm --output Dockerfile.llvm
# What Docker runs has no `--llvm`: the comments alone name the flag.
if grep -v '^#' Dockerfile | grep -q -e '--llvm'; then
    echo "error: the generated Dockerfile compiles with --llvm" >&2
    exit 1
fi
grep -q -e 'forge docker cook --release --llvm --locked' Dockerfile.llvm

docker buildx create --name "$NAME" --driver docker-container >/dev/null
CREATED=1
export BUILDX_BUILDER="$NAME"
for file in Dockerfile Dockerfile.llvm; do
    docker build --check -f "$file" . 2>&1 | grep -q 'no warnings found' || { echo "error: docker build --check $file has warnings" >&2; exit 1; }
done

# forge docker build [-f FILE] -t TAG, its log in $WORK/<log>.
build() {
    log=$WORK/$1
    shift
    "$FORGE" docker build "$@" --platform "linux/$ARCH" --forge-src "$WORK/forge-src" . -- --load --progress=plain > "$log" 2>&1 || { cat "$log" >&2; exit 1; }
}
runs() {
    # (The panic it catches goes to stderr.)
    out=$(docker run --rm --platform "linux/$ARCH" "$1" 2>/dev/null)
    [ "$out" = "$(expected "$2")" ] || { echo "error: $1 printed: $out" >&2; exit 1; }
}
# The executable of an image.
extract() {
    docker create --name "$NAME-$1" --platform "linux/$ARCH" "$NAME:$1" >/dev/null
    docker cp "$NAME-$1:/usr/local/bin/hello-forge" "$WORK/hello-$1"
    docker rm "$NAME-$1" >/dev/null
}

# (A tag for each build: none is left without one, and all are removed.)
build first.log -t "$NAME:first"
grep -q 'forge setup --backend /opt/forge/librustc_codegen_forge.so' "$WORK/first.log"
grep -q 'pass  host .*native Linux host, rustc loads librustc_codegen_forge.so' "$WORK/first.log"
grep -q 'pass  plugin .*/root/.forge/backend/librustc_codegen_forge.so, built for this rustc' "$WORK/first.log"
grep -q 'Forge works' "$WORK/first.log"
grep -q 'forge docker: dependencies cooked' "$WORK/first.log"
runs "$NAME:first" first

# An edit of a source: the same recipe, and Docker keeps the cooked layer.
"$FORGE" docker prepare --recipe-path "$WORK/recipe-1.json" 2>/dev/null
main_rs "second, after an edit"
"$FORGE" docker prepare --recipe-path "$WORK/recipe-2.json" 2>/dev/null
cmp "$WORK/recipe-1.json" "$WORK/recipe-2.json" || { echo "error: the recipe changed with src/main.rs" >&2; exit 1; }
build second.log -t "$NAME:forge"
step=$(grep -e '^#[0-9]* \[builder [0-9/]*\] RUN .*forge docker cook' "$WORK/second.log" | head -n 1 | cut -d' ' -f1)
[ -n "$step" ] && grep -q "^$step CACHED\$" "$WORK/second.log" || { echo "error: the cook layer was not cached after an edit of src/main.rs" >&2; cat "$WORK/second.log" >&2; exit 1; }
if grep -q 'Compiling serde' "$WORK/second.log"; then
    echo "error: the dependencies were compiled again after an edit of src/main.rs" >&2
    exit 1
fi
runs "$NAME:forge" "second, after an edit"

# LLVM's executable from the same sources is another one.
build llvm.log -f Dockerfile.llvm -t "$NAME:llvm"
runs "$NAME:llvm" "second, after an edit"
extract forge
extract llvm
if cmp -s "$WORK/hello-forge" "$WORK/hello-llvm"; then
    echo "error: the Forge image has the executable LLVM gives" >&2
    exit 1
fi
size=$(docker image inspect "$NAME:forge" --format '{{.Size}}')
echo "forge docker: linux/$ARCH image built by the Forge backend ($size bytes): setup, doctor, cook cached after an edit, run pass"
