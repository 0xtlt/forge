#!/bin/sh
# The Linux container used to link and run Forge's Linux output from a Mac.
# FORGE_LINUX_ARCH selects the architecture: arm64 (the default; Docker's VM
# is linux/arm64 on Apple silicon, so it runs natively) or amd64 (emulated).
#
#   scripts/linux/container.sh up      build the image if needed, start the container
#   scripts/linux/container.sh down    remove the container
#   scripts/linux/container.sh name    print the container name
#
# The repository and ~/.rustup (read-only, for the target's std rlibs) are
# mounted at their host paths, so host paths in link commands work
# unchanged inside. Extra directories: FORGE_LINUX_MOUNTS="/a /b".
# rustc must write its temporary files under a mounted directory too: see
# env.sh.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ARCH=${FORGE_LINUX_ARCH:-arm64}
IMAGE=${FORGE_LINUX_IMAGE:-forge-linux-$ARCH}
SUFFIX=$(printf %s "$ROOT" | cksum | cut -d' ' -f1)
[ "$ARCH" = arm64 ] || SUFFIX=$ARCH-$SUFFIX
NAME=${FORGE_LINUX_CONTAINER:-forge-linux-$SUFFIX}
case "${1:-up}" in
name)
    echo "$NAME"
    ;;
up)
    docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build --platform "linux/$ARCH" -t "$IMAGE" "$HERE"
    if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
        docker rm -f "$NAME" >/dev/null 2>&1 || true
        set -- -v "$ROOT:$ROOT" -v "$HOME/.rustup:$HOME/.rustup:ro"
        for m in $FORGE_LINUX_MOUNTS; do set -- "$@" -v "$m:$m"; done
        docker run -d --platform "linux/$ARCH" --name "$NAME" "$@" "$IMAGE" sleep infinity >/dev/null
    fi
    echo "$NAME"
    ;;
down)
    docker rm -f "$NAME"
    ;;
*)
    echo "usage: $0 up|down|name" >&2
    exit 2
    ;;
esac
