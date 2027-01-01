const std = @import("std");
const forge_alloc = @import("forge_alloc.zig");

extern fn fa_v1_layout_id() u64;

pub fn main() !void {
    const allocator = forge_alloc.allocator();
    var bytes = try allocator.alloc(u8, 64);
    defer allocator.free(bytes);
    @memset(bytes, 42);
    bytes = try allocator.realloc(bytes, 65536);
    if (bytes[63] != 42) return error.BadAllocation;
    _ = std.c.printf("%llu\n", fa_v1_layout_id());
}
