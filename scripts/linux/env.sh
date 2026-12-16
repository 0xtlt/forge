# Source this to cross-compile to aarch64 Linux from a Mac, with Forge or
# with LLVM (x86_64 Linux: `export FORGE_LINUX_ARCH=amd64` first and use
# x86_64-unknown-linux-gnu below; that container is emulated):
#
#   rustup target add aarch64-unknown-linux-gnu --toolchain nightly
#   . scripts/linux/env.sh
#   cargo +nightly build --release --target aarch64-unknown-linux-gnu   # links in the container
#   cargo +nightly run   --release --target aarch64-unknown-linux-gnu   # runs in the container
#   rustc +nightly --target aarch64-unknown-linux-gnu -C linker=$FORGE_LINUX_CC ...
#   $FORGE_LINUX_RUN ./program
#
# Add RUSTFLAGS="-Zcodegen-backend=<plugin dylib>" for Forge (and
# -Cpanic=abort for the fastest code).
# The target directory must be inside the repository (the container mounts
# it), e.g. CARGO_TARGET_DIR=$PWD/target-linux.
_forge_linux=$(cd "$(dirname "${BASH_SOURCE:-$0}")" && pwd)
_forge_root=$(cd "$_forge_linux/../.." && pwd)
"$_forge_linux/container.sh" up >/dev/null
export FORGE_LINUX_CC="$_forge_linux/cc.sh"
export FORGE_LINUX_RUN="$_forge_linux/exec.sh"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$_forge_linux/cc.sh"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="$_forge_linux/exec.sh"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$_forge_linux/cc.sh"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="$_forge_linux/exec.sh"
# rustc's temporary link inputs (symbols.o, response files) must be visible
# in the container.
export TMPDIR="$_forge_root/target-linux/tmp"
mkdir -p "$TMPDIR"
