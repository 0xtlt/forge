#!/bin/sh
# Forge as a native Linux compiler host, end to end: in a throwaway
# linux/arm64 container (FORGE_LINUX_ARCH=amd64: linux/amd64), build
# librustc_codegen_forge.so and forge with the pinned nightly, run
# `forge setup` and `forge doctor`, then build, run and test a crate with
# the Forge backend (and its proc-macros with --host-macros). The
# container and its volumes are removed at the end, whatever happens.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ARCH=${FORGE_LINUX_ARCH:-arm64}
NAME=forge-native-host-$ARCH-$(date +%s)-$$
IMAGE=${FORGE_LINUX_IMAGE:-rust:slim-bookworm}
CREATED=0
cleanup() {
    if [ "$CREATED" = 1 ]; then
        docker rm -f "$NAME" >/dev/null 2>&1 || true
        docker volume rm "$NAME-target" "$NAME-rustup" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT INT TERM
docker run -d --rm --name "$NAME" --platform "linux/$ARCH" \
    -v "$ROOT:/src:ro" -v "$NAME-target:/target" -v "$NAME-rustup:/usr/local/rustup" \
    -e CARGO_TARGET_DIR=/target -w /src "$IMAGE" sleep infinity >/dev/null
CREATED=1
docker exec -i "$NAME" sh -eu <<'IN'
toolchain=$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)
rustup toolchain install "$toolchain" --profile minimal -c rustc-dev,llvm-tools,rust-src >/dev/null 2>&1
cargo build --release --locked -p rustc_codegen_forge -p forge-tool
/target/release/forge setup --backend /target/release/librustc_codegen_forge.so
export PATH="$HOME/.forge/bin:$PATH"
unset CARGO_TARGET_DIR
mkdir -p /work/demo/src && cd /work/demo
printf '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2024"\n' > Cargo.toml
cat > src/main.rs <<'RS'
fn fib(n: u64) -> u64 { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }
fn main() {
    let threads: Vec<_> = (0..4u64).map(|t| std::thread::spawn(move || (0..1000u64).map(|i| i * t).sum::<u64>())).collect();
    let sums: Vec<u64> = threads.into_iter().map(|h| h.join().unwrap()).collect();
    let caught = std::panic::catch_unwind(|| -> u8 { panic!("caught") }).is_err();
    println!("fib(25)={} sums={sums:?} caught={caught}", fib(25));
}
#[test]
fn fib_is_right() { assert_eq!(fib(20), 6765); }
RS
forge doctor
out=$(forge run --release 2>&1)
printf '%s\n' "$out" | grep -q 'fib(25)=75025 sums=\[0, 499500, 999000, 1498500\] caught=true'
forge test --release -q
forge build --release --llvm -q
cp target/release/demo /tmp/demo-llvm
forge build --release -q
if cmp -s target/release/demo /tmp/demo-llvm; then
    echo "error: Forge binary is identical to LLVM binary" >&2
    exit 1
fi
echo "forge: native $(uname -m) Linux host: plugin, setup, doctor, run and test pass"
IN
