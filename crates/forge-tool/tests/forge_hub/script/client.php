<?php
declare(strict_types=1);
use Forge\dsp;
use Forge\values;

function verify(bool $ok): void {
    if (!$ok) throw new RuntimeException('contract assertion failed');
}

verify(dsp\gain(7) === 21);
verify(dsp\flip(new dsp\Pair(1, 2)) == new dsp\Pair(2, 1));
verify(dsp\small(-128, true) === -128);
verify(dsp\views("a", "\x02", [3]) === 105);
verify(dsp\views("a\0é🍂", "", []) === 105);
verify(dsp\views("", "", []) === 0);
verify(dsp\first([]) === null);
verify(dsp\first([0]) === 0);
verify(dsp\read(4) === 5);
verify(dsp\lookup(1) === null);
verify(dsp\lookup(2) == new dsp\Pair(1, 2));
try {
    dsp\lookup(0);
    throw new RuntimeException('expected an exception');
} catch (dsp\FaultError $e) {
    verify($e->error === dsp\Fault::invalid && $e->getCode() === 9);
}
dsp\ready();

$max = '18446744073709551615';
$sample = new values\Sample(true, -128, $max, values\Kind::last, 1.25);
foreach ([values\Item::empty(), values\Item::number(-123), values\Item::sample($sample)] as $item) {
    verify(values\echo_item($item) == $item);
    verify(values\last_item([values\Item::empty(), $item]) == $item);
}
verify(values\last_item([]) === null);
verify(values\mixed([1.5], [2.25], [$max]) === 3.75);
verify(values\echo_kind(values\Kind::last) === values\Kind::last);
verify(values\echo_bool(false) === false);
verify(values\signed64(PHP_INT_MIN) === PHP_INT_MIN);
foreach ([0, PHP_INT_MAX, '9223372036854775808', $max] as $n) {
    verify(values\unsigned64($n) === $n);
}
verify(values\offset(-42) === -42);
verify(values\floats(1.5, 2.25) === 3.75);
verify(values\narrow(255, -32768, 65535, -2147483648) === -2147483648);
verify(values\flags([true], [values\Kind::last]));
verify(values\flags([], []));
verify(values\records([$sample]) == $sample);
verify(values\records([]) === null);
verify(values\words([2], "\x03", $sample) === 4);
values\noop();

foreach ([
    fn() => dsp\gain(-1), fn() => dsp\gain(4294967296),
    fn() => dsp\small(128, true), fn() => dsp\views("\xff", "", []),
    fn() => dsp\first([-1]), fn() => dsp\first([1 => 2]), fn() => dsp\first(['1']),
    fn() => values\echo_bool(1), fn() => values\echo_kind(3),
    fn() => values\unsigned64(-1), fn() => values\unsigned64("18446744073709551616"),
    fn() => values\unsigned64("1e3"), fn() => values\floats(1e40, 0),
    fn() => values\mixed([NAN], [], []), fn() => values\mixed([], [INF], []),
    fn() => values\flags([2], []), fn() => values\flags([], [1]),
    fn() => values\records([new values\Sample(true, 128, 0, values\Kind::first, 0)]),
] as $fail) {
    try {
        $fail();
        throw new RuntimeException('expected rejection');
    } catch (TypeError|ValueError $expected) {}
}
echo implode('|', array_slice($argv, 1)), "\n";
