const api = @import("root");
pub fn make_bytes() api.OwnedBytes {
    return api.OwnedBytes.copyFrom(&.{42}, 4).?;
}
pub fn pass_bytes(b: *api.OwnedBytes) api.OwnedBytes {
    return b.take();
}
pub fn make_text() api.OwnedString {
    return api.OwnedString.copyFrom("A\x00B", 12).?;
}
pub fn pass_text(b: *api.OwnedString) api.OwnedString {
    return b.take();
}
const Vec = api.OwnedVec(api.AlignedRecord);
pub fn make_vec() Vec {
    return Vec.copyFrom(&.{.{ .value = 42 }}, 4).?;
}
pub fn pass_vec(b: *Vec) Vec {
    return b.take();
}
const Meter = api.Own(api.Meter);
var sample: u64 = 42;
fn dispose(_: ?*anyopaque) callconv(.c) void {}
pub fn create_meter() Meter {
    return Meter.create(&sample, dispose).?;
}
pub fn relay_meter(m: *Meter) Meter {
    return m.take();
}
pub fn read_meter(m: api.Borrow(api.Meter)) u64 {
    const p: *u64 = @ptrCast(@alignCast(m.context().?));
    return p.*;
}
pub fn fail_after(_: *api.OwnedBytes, _: *Meter) api.FaultError!api.OwnedBytes {
    return error.invalid;
}
pub fn domain_address() usize {
    return @intFromPtr(api.fh1_domain());
}
