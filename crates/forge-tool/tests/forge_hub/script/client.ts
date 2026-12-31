import * as dsp from './forge/dsp.mjs';
import { type Sample, Kind, Item, echo_item, unsigned64, records, words, flags } from './forge/values.mjs';

declare const process: { argv: string[] };
function verify(ok: boolean): void {
    if (!ok) throw new Error('contract assertion failed');
}

const pair: dsp.Pair = dsp.flip({left: 1, right: 2});
verify(pair.right === 1 && dsp.small(-128, true) === -128);
const length: bigint = dsp.views('a\0é🍂', new Uint8Array(), new Uint32Array());
verify(length === 105n);
const x: number | null = dsp.first(new Uint32Array([0]));
verify(x === 0 && dsp.first(new Uint32Array()) === null);
const maybe: dsp.Pair | null = dsp.lookup(1);
verify(maybe === null && dsp.lookup(2)?.right === 2);
try {
    dsp.read(0);
    throw new Error('missing fault');
} catch (e) {
    if (!(e instanceof dsp.FaultError)) throw e;
    const fault: dsp.Fault = e.code;
    verify(fault === dsp.Fault.empty);
}
dsp.ready();

const max: bigint = 18446744073709551615n;
const sample: Sample = {yes: true, small: -128, wide: max, kind: Kind.last, value: 1.25};
const item: Item = echo_item({tag: Item.sample, payload: sample});
verify(item.tag === Item.sample && item.payload.wide === max);
verify(unsigned64(max) === max && records([sample])?.kind === Kind.last);
verify(words(new BigInt64Array([2n]), new Uint8Array([3]), sample) === 4n);
verify(flags(new Uint8Array([1]), new Uint32Array([Kind.last])));
console.log(process.argv.slice(2).join('|'));
