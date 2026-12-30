const std = @import("std");
const c = @cImport({
    @cInclude("forge_std_json.h");
});

fn view(text: []const u8) c.forge_bytes {
    return .{ .ptr = text.ptr, .len = text.len };
}

fn check(ok: bool) !void {
    if (!ok) return error.UnexpectedResult;
}

pub fn main() !void {
    try check(c.forge_std_json_abi_version() == c.FORGE_STD_JSON_ABI_VERSION);
    try check(@sizeOf(c.forge_rt_str) == 24 and @alignOf(c.forge_rt_str) == 8);
    const input = view("{\"type\":\"PullRequestReviewCommentEvent\",\"nested\":[false,1]}");
    var raw: c.forge_bytes = undefined;
    var err: c.forge_json_error = undefined;
    try check(c.forge_std_json_get(input, view("type"), &raw, &err) == c.FORGE_OK);

    var text: c.forge_rt_str = undefined;
    try check(c.forge_std_json_decode_string(raw, &text, &err) == c.FORGE_OK);
    defer c.forge_rt_str_drop(&text);
    const decoded = c.forge_rt_str_view(&text);
    try check(std.mem.eql(u8, decoded.ptr[0..decoded.len], "PullRequestReviewCommentEvent"));
    var encoded: c.forge_rt_str = undefined;
    try check(c.forge_std_json_encode_string(decoded, &encoded) == c.FORGE_OK);
    defer c.forge_rt_str_drop(&encoded);
    const bytes = c.forge_rt_str_view(&encoded);
    try check(std.mem.eql(u8, bytes.ptr[0..bytes.len], raw.ptr[0..raw.len]));
    try check(c.forge_std_json_validate(view("[0,]"), &err) == c.FORGE_INVALID_JSON and err.offset == 3);
    std.debug.print("Zig OK\n", .{});
}
