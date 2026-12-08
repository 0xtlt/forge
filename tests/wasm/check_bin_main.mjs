// Verifies that each linked `wasm32-unknown-unknown` bin module built from
// `tests/rust/wasm_bin_main.rs` exports `main` with WebAssembly function type
// `(i32, i32) -> (i32)` (matching LLVM and expected by `wasm-bindgen`) and
// executes `fn main` when called with `(0, 0)`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const I32 = 0x7f;

function readUleb(buf, state) {
    let val = 0;
    let shift = 0;
    while (true) {
        const b = buf[state.p++];
        val |= (b & 0x7f) << shift;
        if ((b & 0x80) === 0) return val >>> 0;
        shift += 7;
    }
}

function readStr(buf, state) {
    const len = readUleb(buf, state);
    const s = buf.subarray(state.p, state.p + len).toString("utf8");
    state.p += len;
    return s;
}

function exportFuncType(buf, exportName) {
    assert.equal(buf.subarray(0, 4).toString("latin1"), "\0asm", "invalid wasm magic");
    const state = { p: 8 };
    const types = [];
    const funcTypes = [];
    let targetIdx = null;
    while (state.p < buf.length) {
        const id = buf[state.p++];
        const len = readUleb(buf, state);
        const end = state.p + len;
        if (id === 1) {
            const count = readUleb(buf, state);
            for (let i = 0; i < count; i++) {
                assert.equal(buf[state.p++], 0x60);
                const np = readUleb(buf, state);
                const params = [...buf.subarray(state.p, state.p + np)];
                state.p += np;
                const nr = readUleb(buf, state);
                const results = [...buf.subarray(state.p, state.p + nr)];
                state.p += nr;
                types.push({ params, results });
            }
        } else if (id === 2) {
            const count = readUleb(buf, state);
            for (let i = 0; i < count; i++) {
                readStr(buf, state);
                readStr(buf, state);
                const kind = buf[state.p++];
                if (kind === 0) {
                    funcTypes.push(readUleb(buf, state));
                } else if (kind === 1) {
                    state.p += 1;
                    const flags = readUleb(buf, state);
                    readUleb(buf, state);
                    if (flags & 1) readUleb(buf, state);
                } else if (kind === 2) {
                    const flags = readUleb(buf, state);
                    readUleb(buf, state);
                    if (flags & 1) readUleb(buf, state);
                } else if (kind === 3) {
                    state.p += 2;
                } else if (kind === 4) {
                    state.p += 1;
                    readUleb(buf, state);
                }
            }
        } else if (id === 3) {
            const count = readUleb(buf, state);
            for (let i = 0; i < count; i++) {
                funcTypes.push(readUleb(buf, state));
            }
        } else if (id === 7) {
            const count = readUleb(buf, state);
            for (let i = 0; i < count; i++) {
                const name = readStr(buf, state);
                const kind = buf[state.p++];
                const idx = readUleb(buf, state);
                if (kind === 0 && name === exportName) targetIdx = idx;
            }
        }
        state.p = end;
    }
    assert.notEqual(targetIdx, null, `missing exported function ${exportName}`);
    return types[funcTypes[targetIdx]];
}

for (const path of process.argv.slice(2)) {
    const bytes = readFileSync(path);
    const sig = exportFuncType(bytes, "main");
    assert.deepEqual(
        sig,
        { params: [I32, I32], results: [I32] },
        `${path}: expected main: (i32, i32) -> (i32), got (${sig.params}) -> (${sig.results})`,
    );
    const seen = [];
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod, {
        host: { record: x => seen.push(x) },
    });
    assert.equal(inst.exports.main(0, 0), 0, `${path}: main(0, 0) returned non-zero`);
    assert.deepEqual(seen, [11, 31], `${path}: main did not record expected calls`);
}
