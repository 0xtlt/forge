import assert from 'node:assert/strict';
import * as dsp from './forge/dsp.mjs';
import * as values from './forge/values.mjs';

assert.equal(dsp.gain(7), 21);
assert.deepEqual(dsp.flip({left: 1, right: 2}), {left: 2, right: 1});
assert.equal(dsp.small(-128, true), -128);
assert.equal(dsp.views('a', new Uint8Array([0, 2]).subarray(1), new Uint32Array([3])), 105n);
assert.equal(dsp.views('a\0é🍂', new Uint8Array(), new Uint32Array()), 105n);
assert.equal(dsp.views('', new Uint8Array(), new Uint32Array()), 0n);
assert.equal(dsp.first(new Uint32Array()), null);
assert.equal(dsp.first(new Uint32Array([0])), 0);
assert.equal(dsp.read(4), 5);
assert.equal(dsp.lookup(1), null);
assert.deepEqual(dsp.lookup(2), {left: 1, right: 2});
assert.throws(() => dsp.lookup(0), e => e instanceof dsp.FaultError && e.code === dsp.Fault.invalid);
assert.throws(() => dsp.read(0), e => e instanceof dsp.FaultError && e.code === dsp.Fault.empty);
assert.equal(dsp.ready(), undefined);

const max = 18446744073709551615n;
const sample = {yes: true, small: -128, wide: max, kind: values.Kind.last, value: 1.25};
for (const item of [
    {tag: values.Item.empty},
    {tag: values.Item.number, payload: -123},
    {tag: values.Item.sample, payload: sample},
]) {
    assert.deepEqual(values.echo_item(item), item);
    assert.deepEqual(values.last_item([{tag: 0}, item]), item);
}
assert.equal(values.last_item([]), null);
assert.equal(values.mixed(new Float32Array([1.5]), new Float64Array([2.25]), new BigUint64Array([max])), 3.75);
assert.equal(values.echo_kind(values.Kind.last), 4294967295);
assert.equal(values.echo_bool(false), false);
assert.equal(values.signed64(-9223372036854775808n), -9223372036854775808n);
assert.equal(values.unsigned64(max), max);
assert.equal(values.offset(-42n), -42n);
assert.equal(values.floats(1.5, 2.25), 3.75);
assert.equal(values.narrow(255, -32768, 65535, -2147483648), -2147483648);
assert.equal(values.flags(new Uint8Array([1]), new Uint32Array([values.Kind.last])), true);
assert.equal(values.flags(new Uint8Array(), new Uint32Array()), true);
assert.deepEqual(values.records([sample]), sample);
assert.equal(values.records([]), null);
assert.equal(values.noop(), undefined);

// A later getter must not invalidate an earlier view or make its bytes change.
const bytes = new Uint8Array([3]);
const mutating = {...sample, get wide() { bytes[0] = 100; return 5n; }};
assert.equal(values.words(new BigInt64Array([2n]), bytes, mutating), 10n);
const view = new BigInt64Array([7n]);
const detaching = {...sample, get wide() { structuredClone(view.buffer, {transfer: [view.buffer]}); return 2n; }};
assert.equal(values.words(view, new Uint8Array(), detaching), 9n);
assert.throws(() => values.words(view, new Uint8Array(), sample), TypeError);
assert.throws(() => dsp.first(new Uint32Array(new SharedArrayBuffer(4))), TypeError);
assert.throws(() => values.records([{get yes() {throw Error('getter');}}]), /getter/);

// Each element has its own handle scope. Node.js aborts if one stays open.
const trap = [sample, sample];
Object.defineProperty(trap, 1, {get() { throw Error('element'); }});
assert.throws(() => values.records(trap), /element/);
assert.throws(() => values.records([sample, {...sample, small: 128}]), TypeError);
assert.deepEqual(values.records(Array(100_000).fill(sample)), sample);

for (const fail of [
    () => dsp.gain(-1), () => dsp.gain(4294967296), () => dsp.gain(1.5),
    () => dsp.gain('3'), () => dsp.gain(NaN), () => dsp.gain(), () => dsp.gain(1, 2),
    () => dsp.flip({left: 1}), () => dsp.flip(null), () => dsp.small(128, true),
    () => dsp.first(new Int32Array([1])), () => dsp.first([1]),
    () => dsp.views('\ud800', new Uint8Array(), new Uint32Array()),
    () => values.echo_bool(1), () => values.echo_kind(2),
    () => values.echo_item({tag: 99}), () => values.echo_item({tag: 1}),
    () => values.signed64(9223372036854775808n), () => values.unsigned64(-1n),
    () => values.unsigned64(max + 1n), () => values.unsigned64(1),
    () => values.floats(1e40, 0), () => values.flags(new Uint8Array([2]), new Uint32Array()),
    () => values.mixed(new Float32Array([NaN]), new Float64Array(), new BigUint64Array()),
    () => values.mixed(new Float32Array(), new Float64Array([Infinity]), new BigUint64Array()),
    () => values.flags(new Uint8Array(), new Uint32Array([3])),
    () => values.records([{...sample, small: 128}]),
]) assert.throws(fail, TypeError, fail.toString());

console.log(process.argv.slice(2).join('|'));
