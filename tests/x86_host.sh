# Sourced by the x86 test scripts.
#
# Forge masks the AVX-512 (and GFNI, VNNI, ...) bits of CPUID, so a Forge
# program never detects them, and its `--emulated` runs call the functions
# that enable them whatever the CPU. Forge emulates their instructions, but
# keeps 512-bit vectors in `zmm` registers in AVX-512 functions, so those
# runs need a CPU with AVX-512; its `FORGE_NO_V512=1` builds have no AVX-512
# instruction and run on any CPU.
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
    for feat in "$@"; do
        case "$(uname -s)" in
            Darwin) [ "$(sysctl -n "hw.optional.$(printf %s "$feat" | tr -d _)" 2>/dev/null)" = 1 ] || return 1 ;;
            *) grep -qw "$feat" /proc/cpuinfo 2>/dev/null || return 1 ;;
        esac
    done
}

# `own_asm FILE NAME` prints the functions of the disassembly FILE whose
# symbol contains NAME: the test program's own, not those of std.
own_asm() {
    awk -v name="$2" '/^[0-9a-f]+ <.*>:$/ { keep = index($0, name) > 0 } keep' "$1"
}
