const d = @import("forge/dsp.zig");
const check = @import("std").debug.assert;
pub fn main() void {
    check(d.domain_address() == @intFromPtr(d.fh1_domain()));
    var b = d.make_bytes();
    var x = d.pass_bytes(&b);
    check(x.slice()[0] == 42);
    x.deinit();
    x.deinit();
    var t = d.make_text();
    var text = d.pass_text(&t);
    check(@import("std").mem.eql(u8, text.slice(), "A\x00B"));
    text.deinit();
    var v = d.make_vec();
    var vec = d.pass_vec(&v);
    check(vec.slice()[0].value == 42);
    vec.deinit();
    var m = d.create_meter();
    var h = d.relay_meter(&m);
    check(d.read_meter(&h) == 42);
    h.deinit();
    h.deinit();
    m = d.create_meter();
    b = d.make_bytes();
    if (d.fail_after(&b, &m)) |_| unreachable else |err| check(err == error.invalid);
    check(d.fh1_live() == 0);
}
