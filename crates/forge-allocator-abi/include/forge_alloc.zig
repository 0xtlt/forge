//! Zig 0.16 and 0.17 adapter for the v1 C ABI in forge_alloc.h.
const std = @import("std");
const Alignment = std.mem.Alignment;

extern fn fa_v1_default_domain() *anyopaque;
extern fn fa_v1_alloc(*anyopaque, usize, usize) ?[*]u8;
extern fn fa_v1_resize_in_place(*anyopaque, [*]u8, usize, usize, usize) c_int;
extern fn fa_v1_remap(*anyopaque, [*]u8, usize, usize, usize) ?[*]u8;
extern fn fa_v1_free_sized(*anyopaque, [*]u8, usize, usize) void;

/// Borrows the linked image's domain. Keep that image loaded until all
/// allocations have been freed, including those handed to another thread.
pub fn allocator() std.mem.Allocator {
    return .{ .ptr = fa_v1_default_domain(), .vtable = &vtable };
}

const vtable: std.mem.Allocator.VTable = .{
    .alloc = alloc,
    .resize = resize,
    .remap = remap,
    .free = free,
};

// std.mem.Allocator handles empty slices and resize-to-zero before the
// vtable. Never pass an empty slice's sentinel pointer to the C ABI.
fn alloc(domain: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
    if (len == 0) return null;
    return fa_v1_alloc(domain, len, alignment.toByteUnits());
}

fn resize(domain: *anyopaque, buf: []u8, alignment: Alignment, len: usize, _: usize) bool {
    if (buf.len == 0 or len == 0) return false;
    return fa_v1_resize_in_place(domain, buf.ptr, buf.len, alignment.toByteUnits(), len) != 0;
}

fn remap(domain: *anyopaque, buf: []u8, alignment: Alignment, len: usize, _: usize) ?[*]u8 {
    if (buf.len == 0 or len == 0) return null;
    // On failure Zig's realloc owns the allocate-copy-free fallback.
    return fa_v1_remap(domain, buf.ptr, buf.len, alignment.toByteUnits(), len);
}

fn free(domain: *anyopaque, buf: []u8, alignment: Alignment, _: usize) void {
    if (buf.len != 0) fa_v1_free_sized(domain, buf.ptr, buf.len, alignment.toByteUnits());
}
