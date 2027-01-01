// Formatting a panic can itself emit a protected frame and recurse into
// compiler-rt's __stack_chk_fail alias on x86-64 Linux. Keep safety traps
// minimal and write explicit @panic messages directly to stderr.
const std = @import("std");
const trap = std.debug.no_panic;

extern "c" fn _write(fd: c_int, data: [*]const u8, len: c_uint) c_int;

fn stderr(bytes: []const u8) void {
    if (@import("builtin").os.tag == .windows) {
        _ = _write(2, bytes.ptr, @truncate(bytes.len));
    } else {
        _ = std.c.write(2, bytes.ptr, bytes.len);
    }
}

pub const panic = struct {
    pub fn call(message: []const u8, _: ?usize) noreturn {
        @branchHint(.cold);
        stderr("panic: ");
        stderr(message);
        stderr("\n");
        @trap();
    }

    pub const sentinelMismatch = trap.sentinelMismatch;
    pub const unwrapError = trap.unwrapError;
    pub const outOfBounds = trap.outOfBounds;
    pub const startGreaterThanEnd = trap.startGreaterThanEnd;
    pub const inactiveUnionField = trap.inactiveUnionField;
    pub const sliceCastLenRemainder = trap.sliceCastLenRemainder;
    pub const reachedUnreachable = trap.reachedUnreachable;
    pub const unwrapNull = trap.unwrapNull;
    pub const castToNull = trap.castToNull;
    pub const incorrectAlignment = trap.incorrectAlignment;
    pub const invalidErrorCode = trap.invalidErrorCode;
    pub const unexpectedErrorCode = trap.unexpectedErrorCode;
    pub const loadUninstantiableType = trap.loadUninstantiableType;
    pub const integerOutOfBounds = trap.integerOutOfBounds;
    pub const integerOverflow = trap.integerOverflow;
    pub const shlOverflow = trap.shlOverflow;
    pub const shrOverflow = trap.shrOverflow;
    pub const divideByZero = trap.divideByZero;
    pub const exactDivisionRemainder = trap.exactDivisionRemainder;
    pub const integerPartOutOfBounds = trap.integerPartOutOfBounds;
    pub const corruptSwitch = trap.corruptSwitch;
    pub const shiftRhsTooBig = trap.shiftRhsTooBig;
    pub const invalidEnumValue = trap.invalidEnumValue;
    pub const forLenMismatch = trap.forLenMismatch;
    pub const copyLenMismatch = trap.copyLenMismatch;
    pub const memcpyAlias = trap.memcpyAlias;
    pub const noreturnReturned = trap.noreturnReturned;
};
