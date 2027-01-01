pub const fa_buffer_v1 = extern struct {
    version: u32 = 1,
    struct_bytes: u32 = @sizeOf(@This()),
    owner: ?*anyopaque = null,
    data: ?*anyopaque = null,
    len: usize = 0,
    capacity: usize = 0,
    alignment: usize = 1,
    release: ?*const fn (?*anyopaque, ?*anyopaque, usize, usize) callconv(.c) void = null,
};
extern fn fh1_alloc(*fa_buffer_v1, usize, usize, usize) c_int;
extern fn fh1_destroy(*fa_buffer_v1) void;
const DropFn = *const fn (?*anyopaque) callconv(.c) void;
extern fn fh1_create(u64, ?*anyopaque, DropFn, c_int) u64;
extern fn fh1_context(u64, u64) ?*anyopaque;
extern fn fh1_close(*u64) void;
pub extern fn fh1_live() usize;
pub extern fn fh1_domain() ?*anyopaque;
pub const OwnedBytes = OwnedVec(u8);
pub const OwnedString = Buffer(u8, true);
pub fn OwnedVec(comptime T: type) type {
    return Buffer(T, false);
}
fn Buffer(comptime T: type, comptime utf8: bool) type {
    return struct {
        raw: fa_buffer_v1,
        pub fn copyFrom(src: []const T, capacity: usize) ?@This() {
            if (src.len > capacity or capacity > @import("std").math.maxInt(usize) / @sizeOf(T)) return null;
            if (utf8 and !@import("std").unicode.utf8ValidateSlice(src)) return null;
            var raw: fa_buffer_v1 = undefined;
            if (fh1_alloc(&raw, src.len * @sizeOf(T), capacity * @sizeOf(T), @alignOf(T)) == 0) return null;
            if (src.len > 0) {
                const dst: [*]T = @ptrCast(@alignCast(raw.data.?));
                @memcpy(dst[0..src.len], src);
            }
            return .{ .raw = raw };
        }
        pub fn slice(self: *const @This()) []const T {
            if (self.raw.len == 0) return &.{};
            const ptr: [*]const T = @ptrCast(@alignCast(self.raw.data.?));
            return ptr[0 .. self.raw.len / @sizeOf(T)];
        }
        pub fn take(self: *@This()) @This() {
            const b = self.*;
            self.raw = .{};
            return b;
        }
        pub fn deinit(self: *@This()) void {
            fh1_destroy(&self.raw);
        }
    };
}
pub fn Own(comptime R: type) type {
    return struct {
        raw: u64,
        pub fn create(p: ?*anyopaque, drop: DropFn) ?@This() {
            const h = fh1_create(R.tag, p, drop, 0);
            return if (h == 0) null else .{ .raw = h };
        }
        pub fn take(self: *@This()) @This() {
            const h = self.*;
            self.raw = 0;
            return h;
        }
        pub fn deinit(self: *@This()) void {
            fh1_close(&self.raw);
        }
    };
}
pub fn Borrow(comptime R: type) type {
    return struct {
        raw: u64,
        pub fn handle(value: anytype) u64 {
            const T = @TypeOf(value);
            if (T != @This() and T != Own(R) and T != *Own(R) and T != *const Own(R))
                @compileError("expected an owner or borrow of " ++ @typeName(R));
            return value.raw;
        }
        pub fn context(self: @This()) ?*anyopaque {
            return fh1_context(self.raw, R.tag);
        }
    };
}
