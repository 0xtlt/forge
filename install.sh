#!/bin/sh
# Forge installer.
#
#   curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
#   curl --proto '=https' --tlsv1.2 -fsSL .../install.sh | sh -s -- --version v0.1.0
#   curl --proto '=https' --tlsv1.2 -fsSL .../install.sh | sh -s -- --nightly
#
# Environment:
#   FORGE_VERSION  release tag (v0.1.0), `latest` (default) or `nightly`
#   FORGE_HOME     install root (default ~/.forge)
#   FORGE_REPO     GitHub repository (default 0xtlt/forge)
#
# Downloads forge-<tag>-<target>.tar.gz and SHA256SUMS.txt from the GitHub
# release, checks the archive's SHA-256, unpacks it into $FORGE_HOME and runs
# `forge setup`. Updates later: `forge self-update`.
set -eu

# Everything runs from main, so a truncated `curl | sh` download runs nothing.
main() {
    say() { printf 'forge-install: %s\n' "$*" >&2; }
    die() { say "error: $*"; exit 1; }


    FORGE_REPO=${FORGE_REPO:-0xtlt/forge}
    case "$FORGE_REPO" in
        */*/*|/*|*/|.*|*/.*|*[!A-Za-z0-9._/-]*) die "FORGE_REPO must look like owner/repo, got '$FORGE_REPO'" ;;
        */*) ;;
        *) die "FORGE_REPO must look like owner/repo, got '$FORGE_REPO'" ;;
    esac
    FORGE_HOME=${FORGE_HOME:-$HOME/.forge}
    VERSION=${FORGE_VERSION:-latest}

    usage() {
        cat <<'USAGE'
usage: install.sh [--version TAG | --nightly] [--help]
  --version TAG   install that release (v0.1.0; also FORGE_VERSION)
  --nightly       install the rolling nightly pre-release (FORGE_VERSION=nightly)
environment: FORGE_HOME (default ~/.forge), FORGE_REPO (default 0xtlt/forge)
USAGE
    }

    while [ $# -gt 0 ]; do
        case "$1" in
            --version) [ $# -ge 2 ] || die "--version needs a tag"; VERSION=$2; shift 2 ;;
            --version=*) VERSION=${1#--version=}; shift ;;
            --nightly) VERSION=nightly; shift ;;
            -h|--help) usage; exit 0 ;;
            *) usage >&2; die "unknown argument: $1" ;;
        esac
    done

    need() { command -v "$1" >/dev/null 2>&1 || die "$1 is required"; }
    need curl
    need tar
    need uname
    need mktemp

    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64|Darwin-aarch64) TARGET=aarch64-apple-darwin; EXT=dylib ;;
        Linux-x86_64|Linux-amd64) TARGET=x86_64-unknown-linux-gnu; EXT=so ;;
        Linux-aarch64|Linux-arm64) TARGET=aarch64-unknown-linux-gnu; EXT=so ;;
        *) die "no prebuilt Forge for $(uname -s) $(uname -m): build it from source (https://github.com/$FORGE_REPO#quick-start)" ;;
    esac
    if [ "$TARGET" != aarch64-apple-darwin ] && command -v ldd >/dev/null 2>&1 && ldd --version 2>&1 | grep -qi musl; then
        die "the Linux release needs glibc; build Forge from source on musl systems"
    fi

    # -q first: no ~/.curlrc (a proxy, `insecure`) in the way of the download.
    fetch() { curl -q --proto '=https' --tlsv1.2 -fsSL --retry 3 --connect-timeout 15 --max-time 300 "$@"; }

    case "$VERSION" in
        latest|stable|"")
            url=$(fetch -o /dev/null -w '%{url_effective}' "https://github.com/$FORGE_REPO/releases/latest") \
                || die "could not reach github.com/$FORGE_REPO"
            case "$url" in
                */releases/tag/*) TAG=${url##*/releases/tag/} ;;
                *) die "$FORGE_REPO has no stable release yet; try --nightly" ;;
            esac
            ;;
        nightly|NIGHTLY) TAG=nightly ;;
        [0-9]*) TAG=v$VERSION ;;
        *) TAG=$VERSION ;;
    esac
    case "$TAG" in
        *[!A-Za-z0-9._+-]*|-*|.*) die "not a release tag: $TAG" ;;
    esac

    if command -v sha256sum >/dev/null 2>&1; then
        sha256() { sha256sum "$1" | cut -d' ' -f1; }
    elif command -v shasum >/dev/null 2>&1; then
        sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
    else
        die "sha256sum or shasum is required to verify the download"
    fi

    ASSET="forge-$TAG-$TARGET.tar.gz"
    BASE="https://github.com/$FORGE_REPO/releases/download/$TAG"

    # Private, and on the same file system as $FORGE_HOME so the final moves
    # are renames.
    umask 077
    mkdir -p "$FORGE_HOME"
    chmod 700 "$FORGE_HOME"
    STAGE=$(mktemp -d "$FORGE_HOME/.install.XXXXXX")
    trap 'rm -rf "$STAGE"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM

    say "installing Forge $TAG for $TARGET into $FORGE_HOME"
    fetch -o "$STAGE/SHA256SUMS.txt" "$BASE/SHA256SUMS.txt" || die "could not download $BASE/SHA256SUMS.txt"
    fetch -o "$STAGE/$ASSET" "$BASE/$ASSET" || die "could not download $BASE/$ASSET"

    expected=$(awk -v f="$ASSET" '{ n = $2; sub(/^\*/, "", n); if (n == f) { print tolower($1); exit } }' "$STAGE/SHA256SUMS.txt")
    [ -n "$expected" ] || die "SHA256SUMS.txt does not list $ASSET"
    actual=$(sha256 "$STAGE/$ASSET" | tr 'A-F' 'a-f')
    if [ "$expected" != "$actual" ]; then
        die "SHA-256 MISMATCH for $ASSET
  expected $expected
  got      $actual
The download is corrupt or has been tampered with. Nothing was installed."
    fi
    say "SHA-256 verified ($actual)"

    mkdir "$STAGE/unpacked"
    tar -xzf "$STAGE/$ASSET" -C "$STAGE/unpacked" || die "could not unpack $ASSET"
    PLUGIN="librustc_codegen_forge.$EXT"
    for d in bin backend; do
        [ -d "$STAGE/unpacked/$d" ] && [ ! -L "$STAGE/unpacked/$d" ] || die "$ASSET has an invalid $d directory"
    done
    for f in bin/forge "backend/$PLUGIN"; do
        [ -f "$STAGE/unpacked/$f" ] && [ ! -L "$STAGE/unpacked/$f" ] || die "$ASSET has no $f"
    done
    chmod 755 "$STAGE/unpacked/bin/forge"
    chmod 644 "$STAGE/unpacked/backend/$PLUGIN"
    "$STAGE/unpacked/bin/forge" --forge-version >/dev/null 2>&1 || die "the forge binary in $ASSET does not run on this machine"

    # Each mv is a rename over the old file: a build that runs meanwhile loads
    # the old file or the new one, never half of one.
    mkdir -p "$FORGE_HOME/bin" "$FORGE_HOME/backend"
    for extra in "$STAGE"/unpacked/backend/*/"$PLUGIN"; do
        [ -e "$extra" ] || continue
        extra_dir=$(dirname "$extra")
        [ -d "$extra_dir" ] && [ ! -L "$extra_dir" ] || die "$ASSET has an invalid backend directory: $extra_dir"
        [ -f "$extra" ] && [ ! -L "$extra" ] || die "$ASSET has an invalid backend file: $extra"
        sub=$(basename "$extra_dir")
        case "$sub" in
            *[!A-Za-z0-9._+-]*|-*|.*) die "$ASSET has an invalid backend directory: $sub" ;;
        esac
        chmod 644 "$extra"
        mkdir -p "$FORGE_HOME/backend/$sub"
        [ ! -L "$FORGE_HOME/backend/$sub" ] || die "refusing to install into symlinked directory: $FORGE_HOME/backend/$sub"
        mv -f "$extra" "$FORGE_HOME/backend/$sub/$PLUGIN"
    done
    mv -f "$STAGE/unpacked/backend/$PLUGIN" "$FORGE_HOME/backend/$PLUGIN"
    mv -f "$STAGE/unpacked/bin/forge" "$FORGE_HOME/bin/forge"
    # An archive without a manifest must not leave the previous release's.
    if [ -f "$STAGE/unpacked/manifest.json" ]; then
        mv -f "$STAGE/unpacked/manifest.json" "$FORGE_HOME/manifest.json"
    else
        rm -f "$FORGE_HOME/manifest.json"
    fi

    # Install the primary rustc toolchain the backend needs (stable 1.100.1 on
    # multi-toolchain releases; other bundled toolchains such as 1.99.1 and
    # nightly are picked up automatically when present).
    TOOLCHAIN=$(sed -n 's/.*"rustc_toolchain": *"\([^"]*\)".*/\1/p' "$FORGE_HOME/manifest.json" 2>/dev/null || true)
    if [ -n "$TOOLCHAIN" ]; then
        if command -v rustup >/dev/null 2>&1; then
            say "installing the $TOOLCHAIN toolchain the backend needs (rustup)"
            # clippy and rustfmt: `forge clippy` and `forge fmt` run them.
            case "$TOOLCHAIN" in
                *nightly*)
                    rustup toolchain install "$TOOLCHAIN" --profile minimal --component rustc-dev --component llvm-tools --component rust-src --component clippy --component rustfmt >&2 \
                        || say "warning: rustup could not install $TOOLCHAIN"
                    ;;
                *)
                    rustup toolchain install "$TOOLCHAIN" --profile minimal --component llvm-tools --component clippy --component rustfmt >&2 \
                        || say "warning: rustup could not install $TOOLCHAIN"
                    ;;
            esac
        else
            say "warning: rustup not found; Forge needs the $TOOLCHAIN toolchain (https://rustup.rs)"
        fi
    fi

    umask 022
    export FORGE_HOME
    unset FORGE_BACKEND
    "$FORGE_HOME/bin/forge" setup \
        || die "forge setup failed; run \`$FORGE_HOME/bin/forge doctor\` for details"

    say "Forge $TAG is installed."
    case ":${PATH:-}:" in
        *":$FORGE_HOME/bin:"*) ;;
        *)
            case "${SHELL:-}" in
                */fish) rc="$HOME/.config/fish/config.fish"; line="fish_add_path $FORGE_HOME/bin" ;;
                */zsh) rc="$HOME/.zshrc"; line="export PATH=\"$FORGE_HOME/bin:\$PATH\"" ;;
                *) rc="$HOME/.bashrc or $HOME/.profile"; line="export PATH=\"$FORGE_HOME/bin:\$PATH\"" ;;
            esac
            printf '\nAdd Forge to your PATH (in %s):\n\n    %s\n\n' "$rc" "$line"
            ;;
    esac
    printf "Then run \`forge doctor\`. Update later with \`forge self-update\`.\n"
}

main "$@"
