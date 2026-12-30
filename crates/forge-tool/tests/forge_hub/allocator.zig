const std = @import("std");
const sdk = @import("root").forge_alloc;

extern fn check_domain(*anyopaque) c_int;
extern fn release_on_thread(*anyopaque, [*]u8, usize, usize) c_int;

pub fn exercise() u32 {
    run() catch return 1;
    return 0;
}

fn run() !void {
    const a = sdk.allocator();
    if (check_domain(a.ptr) == 0) return error.Domain;

    const empty = try a.alignedAlloc(u8, .fromByteUnits(4096), 0);
    if (empty.len != 0 or a.resize(empty, 1)) return error.Empty;
    a.free(empty);
    a.free(try a.alloc(void, 100));

    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(a);
    var map = std.AutoHashMap(u32, u32).init(a);
    defer map.deinit();
    for (0..4096) |i| {
        const key: u32 = @intCast(i);
        try list.append(a, key);
        try map.put(key, key + 1);
    }
    for (list.items, 0..) |key, i| {
        if (key != i or map.get(key) != key + 1) return error.Collection;
    }

    inline for (.{ 64, 4096 }) |alignment| {
        var b = try a.alignedAlloc(u8, .fromByteUnits(alignment), 37);
        if (@intFromPtr(b.ptr) % alignment != 0) return error.Alignment;
        b[0] = 17;
        if (!a.resize(b, 23)) return error.Shrink;
        b.len = 23;
        b = a.remap(b, 32) orelse return error.Remap;
        b[31] = 99;
        if (a.resize(b, 1024 * 1024) or a.remap(b, 1024 * 1024) != null) return error.UnexpectedGrowth;
        if (b[0] != 17 or b[31] != 99) return error.Lost;
        b = try a.realloc(b, 1024 * 1024);
        if (b[0] != 17 or b[31] != 99 or @intFromPtr(b.ptr) % alignment != 0) return error.Copy;
        if (!a.resize(b, 0)) return error.Free;
        const remote = try a.alignedAlloc(u8, .fromByteUnits(alignment), 49);
        remote[48] = 42;
        if (release_on_thread(a.ptr, remote.ptr, remote.len, alignment) == 0) return error.Remote;
    }

    // Avoid std.mem.Allocator's diagnostic fills touching every page.
    const n = 256 * 1024 * 1024;
    const page: std.mem.Alignment = .fromByteUnits(4096);
    const sparse = a.rawAlloc(n, page, 0) orelse return error.OutOfMemory;
    defer a.rawFree(sparse[0..n], page, 0);
    sparse[0] = 42;
    sparse[n - 1] = 77;
    if (a.rawRemap(sparse[0..n], page, std.math.maxInt(usize), 0) != null) return error.Oversize;
    if (sparse[0] != 42 or sparse[n - 1] != 77) return error.Sparse;
}
