#!/bin/sh
# Smoke test for wasm32 `-C opt-level=3 -C debuginfo=2 -C panic=abort` built
# with rustc_codegen_forge and processed by Binaryen 129 `wasm-opt --debuginfo`
# and `wasm-opt -Oz --debuginfo`.
#
# Also materializes an empty `else` arm on every void `if ... end` without
# `else` (matching `walrus` / `wasm-bindgen --keep-debug`) and runs `wasm-opt`
# on that rewritten module as well, so any branch targeting an `if` label trips
# Binaryen 129's `AddrExprMap::add` assertion.
#
#   PLUGIN=target-plugin/release/librustc_codegen_forge.so \
#     WASM_OPT=wasm-opt \
#     tests/run_wasm_opt_debuginfo.sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.so}
OUT=${OUT:-$ROOT/target-tests/wasm-opt-debuginfo}
if [ -z "${RUSTC_BIN:-}" ]; then
    if [ -x "$HOME/.cargo/bin/rustc" ]; then
        RUSTC_BIN="$HOME/.cargo/bin/rustc"
    else
        RUSTC_BIN=$(command -v rustc)
    fi
fi
WASM_OPT=${WASM_OPT:-$(command -v wasm-opt || true)}

if [ ! -f "$PLUGIN" ]; then
    echo "no plugin at $PLUGIN" >&2
    exit 2
fi
if [ -z "$WASM_OPT" ] || [ ! -x "$WASM_OPT" ]; then
    echo "wasm-opt not found (set WASM_OPT or put wasm-opt on PATH)" >&2
    exit 2
fi

rm -rf "$OUT"
mkdir -p "$OUT"
trap '[ -n "${KEEP:-}" ] || rm -rf "$OUT"' EXIT

"$WASM_OPT" --version

"$RUSTC_BIN" "+${TOOLCHAIN:-nightly}" --edition=2021 \
    --target wasm32-unknown-unknown --crate-type=cdylib \
    -Copt-level=3 -Cdebuginfo=2 -Cpanic=abort \
    "-Zcodegen-backend=$PLUGIN" \
    "$ROOT/tests/rust/wasm_debuginfo_smoke.rs" \
    -o "$OUT/smoke.wasm"

python3 - "$OUT/smoke.wasm" "$OUT/smoke-empty-else.wasm" <<'PY'
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]

def read_uleb(buf, p):
    v = s = 0
    while True:
        b = buf[p]; p += 1
        v |= (b & 0x7f) << s
        if not (b & 0x80):
            return v, p
        s += 7

def skip_sleb(buf, p):
    while True:
        b = buf[p]; p += 1
        if not (b & 0x80):
            return p

def write_uleb(v):
    out = bytearray()
    while True:
        b = v & 0x7f
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)

def is_valtype(b):
    return b in (0x7F, 0x7E, 0x7D, 0x7C, 0x7B, 0x70, 0x6F)

def skip_memarg(buf, p):
    align, p = read_uleb(buf, p)
    if align & 0x40:
        _, p = read_uleb(buf, p)
    _, p = read_uleb(buf, p)
    return p

def materialize_empty_else(body):
    p = 0
    groups, p = read_uleb(body, p)
    for _ in range(groups):
        _, p = read_uleb(body, p)
        p += 1
    out = bytearray(body[:p])
    stack = [(0x00, False)]
    inserted = 0
    n = len(body)
    while p < n:
        start = p
        op = body[p]; p += 1
        if op == 0x05:
            if stack and stack[-1][0] == 0x04:
                stack[-1] = (0x04, False)
            out.append(op)
        elif op == 0x0B:
            kind, needs_else = stack.pop()
            if kind == 0x04 and needs_else:
                out.append(0x05)
                inserted += 1
            out.append(op)
        elif op in (0x02, 0x03, 0x04):
            bt = body[p]
            if bt == 0x40 or is_valtype(bt):
                p += 1
            else:
                p = skip_sleb(body, p)
            stack.append((op, op == 0x04 and bt == 0x40))
            out.extend(body[start:p])
        elif op in (0x00, 0x01, 0x0F, 0x1A, 0x1B, 0xD1) or (0x45 <= op <= 0xC4):
            out.extend(body[start:p])
        elif op in (0x0C, 0x0D):
            depth, p = read_uleb(body, p)
            if depth >= len(stack):
                raise ValueError(f"branch depth {depth} out of range at {start}")
            if stack[-1 - depth][0] == 0x04:
                raise ValueError(f"branch op 0x{op:02x} at {start} targets `if` label (depth {depth})")
            out.extend(body[start:p])
        elif op in (0x10, 0x12, 0x3F, 0x40, 0xD2) or (0x20 <= op <= 0x26):
            _, p = read_uleb(body, p)
            out.extend(body[start:p])
        elif op == 0x0E:
            cnt, p = read_uleb(body, p)
            for _ in range(cnt + 1):
                depth, p = read_uleb(body, p)
                if depth >= len(stack):
                    raise ValueError(f"br_table depth {depth} out of range at {start}")
                if stack[-1 - depth][0] == 0x04:
                    raise ValueError(f"br_table at {start} targets `if` label (depth {depth})")
            out.extend(body[start:p])
        elif op in (0x11, 0x13):
            _, p = read_uleb(body, p)
            _, p = read_uleb(body, p)
            out.extend(body[start:p])
        elif op == 0x1C:
            cnt, p = read_uleb(body, p)
            p += cnt
            out.extend(body[start:p])
        elif 0x28 <= op <= 0x3E:
            p = skip_memarg(body, p)
            out.extend(body[start:p])
        elif op in (0x41, 0x42, 0xD0):
            p = skip_sleb(body, p)
            out.extend(body[start:p])
        elif op == 0x43:
            p += 4
            out.extend(body[start:p])
        elif op == 0x44:
            p += 8
            out.extend(body[start:p])
        elif op == 0xFC:
            sub, p = read_uleb(body, p)
            if sub in (9, 11, 13, 15, 16, 17):
                _, p = read_uleb(body, p)
            elif sub in (8, 10, 12, 14):
                _, p = read_uleb(body, p)
                _, p = read_uleb(body, p)
            out.extend(body[start:p])
        elif op == 0xFD:
            sub, p = read_uleb(body, p)
            if sub <= 11 or sub in (92, 93):
                p = skip_memarg(body, p)
            elif sub in (12, 13):
                p += 16
            elif 21 <= sub <= 34:
                p += 1
            elif 84 <= sub <= 91:
                p = skip_memarg(body, p)
                p += 1
            out.extend(body[start:p])
        elif op == 0xFE:
            sub, p = read_uleb(body, p)
            if sub == 0x03:
                p += 1
            elif sub <= 0x02 or (0x10 <= sub <= 0x4E):
                p = skip_memarg(body, p)
            out.extend(body[start:p])
        else:
            raise ValueError(f"unsupported opcode 0x{op:02x} at {start}")
    if stack:
        raise ValueError(f"unclosed control frames: {stack}")
    return bytes(out), inserted

data = open(src_path, "rb").read()
if data[:8] != b"\0asm\x01\0\0\0":
    raise SystemExit("invalid wasm header")

out = bytearray(data[:8])
p = 8
debug_info_bytes = 0
inserted_total = 0
while p < len(data):
    sid = data[p]; p += 1
    slen, p = read_uleb(data, p)
    payload = data[p:p + slen]; p += slen
    if sid == 0:
        nlen, np = read_uleb(payload, 0)
        name = payload[np:np + nlen].decode("utf-8", "replace")
        if name == ".debug_info":
            debug_info_bytes += len(payload) - (np + nlen)
        out.append(sid)
        out.extend(write_uleb(slen))
        out.extend(payload)
    elif sid == 10:
        cp = 0
        count, cp = read_uleb(payload, cp)
        new_payload = bytearray(write_uleb(count))
        for _ in range(count):
            blen, cp = read_uleb(payload, cp)
            body = payload[cp:cp + blen]; cp += blen
            new_body, ins = materialize_empty_else(body)
            inserted_total += ins
            new_payload.extend(write_uleb(len(new_body)))
            new_payload.extend(new_body)
        out.append(sid)
        out.extend(write_uleb(len(new_payload)))
        out.extend(new_payload)
    else:
        out.append(sid)
        out.extend(write_uleb(slen))
        out.extend(payload)

if debug_info_bytes == 0:
    raise SystemExit("expected non-empty .debug_info custom section in compiled wasm")
if inserted_total == 0:
    raise SystemExit("expected at least one void `if ... end` to materialize an empty `else`")

# DWARF code offsets are left unremapped after inserting empty `else` bytes;
# Binaryen 129's `AddrExprMap::add` only requires valid DWARF sections and
# `if ... else ... end` blocks to exercise its expression-location bookkeeping.
open(dst_path, "wb").write(out)
print(f"smoke.wasm: .debug_info={debug_info_bytes} bytes, empty-else materialized={inserted_total}")
PY

"$WASM_OPT" --debuginfo "$OUT/smoke.wasm" -o "$OUT/smoke-g.wasm"
"$WASM_OPT" -Oz --debuginfo "$OUT/smoke.wasm" -o "$OUT/smoke-oz-g.wasm"
"$WASM_OPT" --debuginfo "$OUT/smoke-empty-else.wasm" -o "$OUT/smoke-empty-else-g.wasm"
"$WASM_OPT" -Oz --debuginfo "$OUT/smoke-empty-else.wasm" -o "$OUT/smoke-empty-else-oz-g.wasm"

if command -v node >/dev/null 2>&1; then
    node --no-warnings - "$OUT/smoke.wasm" "$OUT/smoke-oz-g.wasm" "$OUT/smoke-empty-else-oz-g.wasm" <<'JS'
const assert = require("node:assert/strict");
const fs = require("node:fs");

for (const path of process.argv.slice(2)) {
    const bytes = fs.readFileSync(path);
    assert.ok(WebAssembly.validate(bytes), `WebAssembly.validate failed for ${path}`);
    const mod = new WebAssembly.Module(bytes);
    const e = new WebAssembly.Instance(mod, {}).exports;
    assert.equal(e.rot_two_latches_a(0) >>> 0, 0);
    assert.equal(e.rot_two_latches_a(6) >>> 0, ((0 ^ 7) + 1 * 3 + (2 ^ 7) + 3 * 3 + (4 ^ 7) + 5 * 3) >>> 0);
    assert.equal(e.rot_single_latch_early_return(0, 0) >>> 0, 0);
    assert.equal(e.rot_single_latch_early_return(5, 3) >>> 0, 0 + 1 + 2 + 10);
    assert.equal(e.rot_single_latch_early_return(5, 9) >>> 0, 0 + 1 + 2 + 3 + 4);
    assert.equal(e.nested_rot_loops(4, 5) >>> 0, (0+1+0+3+0) + (1+1+1+3+1) + (2+1+2+3+2) + (3+1+3+3+3));
    assert.equal(e.nested_if_else_guard_a(0, 1, 7), 8);
    assert.equal(e.nested_if_else_guard_a(0, 5, 7), -2);
    assert.equal(e.nested_if_else_guard_a(1, 5, 1), 5);
    assert.equal(e.nested_if_else_guard_a(1, 5, 3), 2);
    assert.equal(e.nested_if_else_guard_b(-1, 2, 7), 10);
    assert.equal(e.nested_if_else_guard_b(1, 5, 2), 12);
    assert.equal(e.p_continue_two(0) >>> 0, 0);
    assert.equal(e.p_continue_two(10) >>> 0, 161);
    assert.equal(e.p_match_loop(0) >>> 0, 0);
    assert.equal(e.p_match_loop(10) >>> 0, 15);
    assert.ok((e.std_dwarf_anchor(8) >>> 0) > 0);
}
JS
fi

echo "wasm-opt --debuginfo smoke: all checks passed"
