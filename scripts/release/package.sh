#!/bin/sh
# Packs one release archive: forge-$TAG-$TARGET.tar.gz with
#   bin/forge
#   backend/librustc_codegen_forge.{dylib,so}
#   manifest.json    (version, channel, git sha, rustc toolchain, target)
#   README.md, LICENSE* (when present)
#
#   TAG=v0.1.0 CHANNEL=stable TARGET=aarch64-apple-darwin \
#   TARGET_DIR=target-release/release OUT_DIR=dist scripts/release/package.sh
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
: "${TAG:?TAG is required (v0.1.0, nightly)}"
: "${TARGET:?TARGET is required (aarch64-apple-darwin, ...)}"
CHANNEL=${CHANNEL:-stable}
TARGET_DIR=${TARGET_DIR:-$ROOT/target/release}
OUT_DIR=${OUT_DIR:-$ROOT/dist}
GIT_SHA=${GIT_SHA:-$(git -C "$ROOT" rev-parse HEAD)}
case "$TARGET" in
    *-apple-darwin) PLUGIN=librustc_codegen_forge.dylib ;;
    *-linux-*) PLUGIN=librustc_codegen_forge.so ;;
    *) echo "package.sh: unsupported target $TARGET" >&2; exit 1 ;;
esac
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
NAME="forge-$TAG-$TARGET"

for f in "$TARGET_DIR/forge" "$TARGET_DIR/$PLUGIN"; do
    [ -f "$f" ] || { echo "package.sh: missing $f (build with --release first)" >&2; exit 1; }
done

mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/forge-package.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p "$STAGE/bin" "$STAGE/backend"
cp "$TARGET_DIR/forge" "$STAGE/bin/forge"
cp "$TARGET_DIR/$PLUGIN" "$STAGE/backend/$PLUGIN"
chmod 755 "$STAGE/bin/forge"
chmod 644 "$STAGE/backend/$PLUGIN"
for f in "$ROOT"/README.md "$ROOT"/LICENSE*; do
    [ -f "$f" ] && cp "$f" "$STAGE/"
done
cat > "$STAGE/manifest.json" <<JSON
{
  "name": "forge",
  "version": "$TAG",
  "channel": "$CHANNEL",
  "git_sha": "$GIT_SHA",
  "rustc_toolchain": "$TOOLCHAIN",
  "target": "$TARGET",
  "built_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON

# Stable entry order and owner so the archive does not depend on the builder.
(cd "$STAGE" && find . -type f | LC_ALL=C sort > "$STAGE.list")
if tar --version 2>/dev/null | grep -q 'GNU tar'; then
    tar -C "$STAGE" --owner=0 --group=0 --numeric-owner -czf "$OUT_DIR/$NAME.tar.gz" -T "$STAGE.list"
else
    tar -C "$STAGE" --uid 0 --gid 0 -czf "$OUT_DIR/$NAME.tar.gz" -T "$STAGE.list"
fi
rm -f "$STAGE.list"
echo "$OUT_DIR/$NAME.tar.gz"
