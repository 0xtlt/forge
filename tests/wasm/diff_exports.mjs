// Calls every export of two builds of tests/rust/wasm_exports.rs with the
// same arguments: `node diff_exports.mjs reference.wasm candidate.wasm`.
// A trap is an outcome like any other: both builds must trap together.
import { readFileSync } from "node:fs";

const I32 = [0, 1, -1, 2, -2, 3, 7, -7, 100, 0x7fffffff, -0x80000000, 0x12345678];
const I64 = [0n, 1n, -1n, 2n, 3n, -3n, 1n << 32n, (1n << 63n) - 1n, -(1n << 63n), 0x1234_5678_9abc_def0n, -0x0fed_cba9_8765_4321n];
const F64 = [0, -0, 1.5, -2.5, 1e10, -1e10, 1e19, -1e19, 1e30, 1e39, -1e39, NaN, Infinity, -Infinity];
const pairs = xs => xs.flatMap(a => xs.map(b => [a, b]));
const quads = pairs(I64).flatMap(([a, b]) => [[a, b, 3n, 0n], [a, b, b, a], [a, b, -1n, -1n], [a, b, 0n, 0n], [a, 0n, b, 0n]]);
const shifts = [0, 1, 31, 32, 63, 64, 65, 127, 128, 200];
const small = [...Array(40).keys()];
const cases = {
    div_s32: pairs(I32), rem_s32: pairs(I32), div_u32: pairs(I32), rem_u32: pairs(I32),
    div_s64: pairs(I64), rem_s64: pairs(I64), div_u64: pairs(I64), rem_u64: pairs(I64),
    wdiv_s32: pairs(I32), wrem_s32: pairs(I32), wdiv_s64: pairs(I64), wrem_s64: pairs(I64),
    div_s8: pairs([0, 1, -1, 7, 127, -128]), rem_s8: pairs([0, 1, -1, 7, 127, -128]),
    div_u16: pairs([0, 1, 7, 65535]), rem_s16: pairs([0, 1, -1, 7, 32767, -32768]),
    div_s128: quads, rem_s128: quads, div_u128: quads, rem_u128: quads, mul_128: quads, mulo_128: quads,
    shl_128: pairs(I64).flatMap(([a, b]) => shifts.map(s => [a, b, s])),
    sar_128: pairs(I64).flatMap(([a, b]) => shifts.map(s => [a, b, s])),
    rotl_128: pairs(I64).flatMap(([a, b]) => shifts.map(s => [a, b, s])),
    f64_to_128: F64.map(x => [x]), i128_to_f64: pairs(I64),
    indirect: small.flatMap(s => [[s, 12345], [s, -7]]),
    stack_align: [[0, 1], [1, 2], [7, 3], [100, 4]],
    relocs: small.map(i => [i % 5, i * 37 - 100]),
    fields: small.map(i => [i * 0x01010101]),
    switchy: [...Array(300).keys()].map(i => [i * 2654435761 >>> 0]),
    custom_ref_sum: [[]],
};

function load(path) {
    const mod = new WebAssembly.Module(readFileSync(path));
    const exports = new WebAssembly.Instance(mod, {}).exports;
    const call = (name, args) => {
        try {
            const r = exports[name](...args);
            // A returned pointer designates two 64-bit halves in memory.
            if (/128$/.test(name) && name !== "mulo_128") {
                const m = new DataView(exports.memory.buffer);
                return `${m.getBigUint64(r, true)}:${m.getBigUint64(r + 8, true)}`;
            }
            return Object.is(r, -0) ? "-0" : String(r);
        } catch (e) {
            if (!(e instanceof WebAssembly.RuntimeError)) throw e;
            return "trap";
        }
    };
    return { mod, call };
}

const [reference, candidate] = process.argv.slice(2).map(load);
let calls = 0, traps = 0, failures = 0;
for (const [name, argLists] of Object.entries(cases)) {
    for (const args of argLists) {
        // A trap leaves the instance's shadow stack unwound, which is fine for these leaf calls.
        const [want, got] = [reference.call(name, args), candidate.call(name, args)];
        calls++;
        traps += want === "trap";
        if (want !== got && failures++ < 20) console.error(`${name}(${args.join(", ")}): reference ${want}, candidate ${got}`);
    }
}
for (const sec of ["__wasm_bindgen_unstable", "custom_used", "custom_ref"]) {
    const want = WebAssembly.Module.customSections(reference.mod, sec).map(b => Buffer.from(b).toString("hex"));
    const got = WebAssembly.Module.customSections(candidate.mod, sec).map(b => Buffer.from(b).toString("hex"));
    if (want.length === 0 || JSON.stringify(want) !== JSON.stringify(got)) {
        failures++;
        console.error(`custom section ${sec}: reference ${JSON.stringify(want)}, candidate ${JSON.stringify(got)}`);
    }
}
if (failures) {
    console.error(`${failures} of ${calls} calls differ`);
    process.exit(1);
}
console.log(`${calls} calls agree (${traps} trap in both)`);
