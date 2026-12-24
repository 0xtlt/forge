# Sourced by the x86 and differential test scripts.
#
# Forge exposes AVX-512 F, DQ, IFMA, BW and VL where the OS saves their
# state, and GFNI, VAES and AVX-VNNI, but masks the other AVX-512 bits of
# CPUID (CD, VBMI, VNNI, BF16, ...), so a Forge program never detects those,
# and its `--emulated` runs call the functions that enable them whatever the
# CPU.
# Forge emulates their instructions, but keeps 512-bit vectors in `zmm`
# registers in AVX-512 functions, so those runs need a CPU with AVX-512; its
# `FORGE_NO_V512=1` builds have no AVX-512 instruction and run on any CPU.
#
# `host_has FEATURE...` reads the host's features from the OS instead (the
# Linux /proc/cpuinfo names; macOS has sysctls for AVX-512 F, VL and IFMA
# only). HOST_AVX512=1 or 0 overrides it, for a RUNNER that emulates another
# CPU.
host_has() {
    case "${HOST_AVX512:-}" in
        1) return 0 ;;
        0) return 1 ;;
    esac
    for _feat in "$@"; do
        case "$(uname -s)" in
            Darwin) [ "$(sysctl -n "hw.optional.$(printf %s "$_feat" | tr -d _)" 2>/dev/null)" = 1 ] || return 1 ;;
            *) grep -qw "$_feat" /proc/cpuinfo 2>/dev/null || return 1 ;;
        esac
    done
}

# `x86_init [OUT_SUBDIR]` sets TOOLCHAIN, PLUGIN, RUSTC, RUNNER, TARGET
# (defaulting to the host's x86-64 triple unless X86_NO_DEFAULT_TARGET=1),
# and creates OUT when OUT_SUBDIR is given.
x86_init() {
    # The plugin links against the pinned nightly's rustc (rust-toolchain.toml).
    TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
    case "$(uname -s)" in
        Darwin) _default_target=x86_64-apple-darwin; _dylib=dylib ;;
        *) _default_target=x86_64-unknown-linux-gnu; _dylib=so ;;
    esac
    PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.$_dylib}
    RUSTC=${RUSTC:-${RUSTC_BIN:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}}
    RUNNER=${RUNNER:-}
    if [ "${X86_NO_DEFAULT_TARGET:-0}" = 1 ]; then
        TARGET=${TARGET:-}
    else
        TARGET=${TARGET:-$_default_target}
    fi
    if [ -n "${1:-}" ]; then
        OUT=${OUT:-$ROOT/target-tests/$1}
        mkdir -p "$OUT"
    fi
}

# Under Rosetta on Apple Silicon, advertise AVX to x86-64 binaries.
x86_rosetta_avx() {
    if [ "$(uname -m)" = "arm64" ]; then
        export ROSETTA_ADVERTISE_AVX=1
    fi
}

# `x86_compile BACKEND OPT SRC OUT_BIN [VAR=VAL...]` compiles SRC with `llvm`
# or `forge` at `-Copt-level=OPT` (passing `--target "$TARGET"` when TARGET is
# non-empty and any `RUSTFLAGS_EXTRA`). Trailing `VAR=VAL` pairs are passed to
# `env` so they never leak into the caller's shell.
x86_compile() {
    _backend=$1 _opt=$2 _src=$3 _out=$4
    shift 4
    _z=
    [ "$_backend" = llvm ] || _z="-Zcodegen-backend=$PLUGIN"
    # shellcheck disable=SC2086
    env "$@" "$RUSTC" "+$TOOLCHAIN" --edition=2021 \
        ${TARGET:+--target} ${TARGET:+"$TARGET"} \
        -Copt-level="$_opt" ${RUSTFLAGS_EXTRA:-} \
        ${_z:+"$_z"} \
        "$_src" -o "$_out"
}

# `x86_compile_3 OPT SRC [TAG]` builds `$OUT/{llvm,forge,forge-nov512}-${TAG}${OPT}`.
x86_compile_3() {
    _c3_opt=$1 _c3_src=$2 _c3_tag=${3:-}
    x86_compile llvm "$_c3_opt" "$_c3_src" "$OUT/llvm-${_c3_tag}$_c3_opt"
    x86_compile forge "$_c3_opt" "$_c3_src" "$OUT/forge-${_c3_tag}$_c3_opt"
    x86_compile forge "$_c3_opt" "$_c3_src" "$OUT/forge-nov512-${_c3_tag}$_c3_opt" FORGE_NO_V512=1
}

# Prints the path to `llvm-objdump` ($LLVM_OBJDUMP, PATH, or the toolchain's
# llvm-tools component), or empty if unavailable.
find_llvm_objdump() {
    if [ -n "${LLVM_OBJDUMP:-}" ]; then
        printf '%s\n' "$LLVM_OBJDUMP"
        return 0
    fi
    if llvm-objdump --version >/dev/null 2>&1; then
        printf '%s\n' llvm-objdump
        return 0
    fi
    _sysroot=$("$RUSTC" "+$TOOLCHAIN" --print sysroot)
    for _f in "$_sysroot"/lib/rustlib/*/bin/llvm-objdump; do
        if [ -x "$_f" ]; then
            printf '%s\n' "$_f"
            return 0
        fi
    done
    return 0
}

# `disasm_intel BIN OUT_ASM` disassembles BIN with Intel syntax using objdump.
disasm_intel() {
    objdump -d -M intel "$1" > "$2" 2>/dev/null \
        || objdump -d --x86-asm-syntax=intel "$1" > "$2"
}

# `disasm_avx512 BIN OUT_ASM` disassembles BIN with AVX-512 attributes using $OBJDUMP.
disasm_avx512() {
    "$OBJDUMP" -d --no-show-raw-insn --x86-asm-syntax=intel \
        --mattr=+avx512f,+avx512bw,+avx512dq,+avx512vl "$1" > "$2"
}

# `own_asm FILE NAME` prints the functions of the disassembly FILE whose
# symbol contains NAME: the test program's own, not those of std.
own_asm() {
    awk -v name="$2" '/^[0-9a-f]+ <.*>:$/ { keep = index($0, name) > 0 } keep' "$1"
}

# `funcs_asm FILE PATTERN` prints instructions of functions in disassembly FILE
# whose symbol (with any leading Mach-O `_` stripped) matches extended regex
# PATTERN, up to each function's inline literal pool (the lowest forward
# RIP-relative target address read by its instructions).
funcs_asm() {
    awk -v pat="$2" '
        function hex(s,   i, v, c) {
            v = 0
            s = tolower(s)
            sub(/^0x/, "", s)
            for (i = 1; i <= length(s); i++) {
                c = index("0123456789abcdef", substr(s, i, 1))
                if (c == 0) break
                v = v * 16 + c - 1
            }
            return v
        }
        function flush(   i) {
            for (i = 1; i <= n; i++) if (addr[i] < lim) print text[i]
            n = 0; lim = 1e300; pend = 0
        }
        BEGIN { flush() }
        />:$/ {
            flush()
            name = $0; sub(/.*</, "", name); sub(/>:$/, "", name); sub(/^_/, "", name)
            on = (name ~ pat)
            next
        }
        on && /^ *[0-9a-f]+:/ {
            a = $1; sub(/:$/, "", a); a = hex(a)
            if (pend) { if (disp > 0 && a + disp < lim) lim = a + disp; pend = 0 }
            n++; addr[n] = a; text[n] = $0
            if (match($0, /\[rip [+-] 0x[0-9a-f]+\]/)) {
                d = substr($0, RSTART, RLENGTH)
                neg = (d ~ /rip -/)
                sub(/.*0x/, "", d); sub(/\]/, "", d)
                disp = neg ? -hex(d) : hex(d)
                pend = 1
            }
        }
        END { flush() }' "$1"
}

# Extracts the trailing `digest=<hex>` value from a test output file.
x86_digest() {
    sed -n 's/.* digest=\([0-9a-f]*\)$/\1/p' "$1"
}
