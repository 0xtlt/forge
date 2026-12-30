//! The registers Swift's calling convention adds to the C one, and the
//! functions of its asynchronous code, whose last call is a jump.

use forge_aarch64::abi::{ArgLoc, Platform, classify};
use forge_aarch64::regs::{v, x};
use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, LibCall, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::parse::parse_module;
use forge_ir::{AbiParam, ArgPurpose, CallConv, Signature, Type};

#[test]
fn self_and_error_have_registers_of_their_own() {
    let own = |purpose| AbiParam::with_purpose(Type::I64, purpose);
    let mut sig = Signature::new(&[Type::I64, Type::F64], &[Type::I64, Type::F64]);
    sig.params.insert(1, own(ArgPurpose::SwiftSelf));
    sig.params.push(own(ArgPurpose::SwiftError));
    sig.params.push(AbiParam::new(Type::I64));
    sig.returns.push(own(ArgPurpose::SwiftError));
    for platform in [Platform::Darwin, Platform::Linux] {
        let abi = classify(&sig, &[], platform).unwrap();
        // The two take no register of the others.
        let args = [ArgLoc::Reg(x(0)), ArgLoc::Reg(x(20)), ArgLoc::Reg(v(0)), ArgLoc::Reg(x(21)), ArgLoc::Reg(x(1))];
        assert_eq!(abi.args.as_slice(), args);
        assert_eq!(abi.rets.as_slice(), [ArgLoc::Reg(x(0)), ArgLoc::Reg(v(0)), ArgLoc::Reg(x(21))]);
    }
}

// ------------------------------------------------ asynchronous functions

fn compile(triple: &str, ir: &str, name: &str) -> Result<CompiledFunction, CodegenError> {
    let m = parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
    forge_aarch64::isa(Triple::parse(triple).unwrap()).compile_function(&m.decls, f, &mut CodegenContext::default())
}

fn words(cf: &CompiledFunction) -> Vec<u32> {
    cf.code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

const MACOS: &str = "arm64-apple-macosx14.0.0";
const SET_BIT_60: u32 = 0xb244_03bd; // orr x29, x29, #0x1000000000000000
const CLEAR_BIT_60: u32 = 0x9243_fbbd; // and x29, x29, #0xefffffffffffffff
const RET: u32 = 0xd65f_03c0;

fn is_b(w: u32) -> bool {
    w >> 26 == 0b000101
}

#[test]
fn the_context_has_a_register_of_its_own() {
    let mut sig = Signature::new(&[Type::I64, Type::I64], &[]);
    sig.call_conv = CallConv::SwiftTail;
    sig.params.insert(1, AbiParam::with_purpose(Type::I64, ArgPurpose::SwiftAsync));
    sig.params.push(AbiParam::with_purpose(Type::I64, ArgPurpose::SwiftSelf));
    let abi = classify(&sig, &[], Platform::Darwin).unwrap();
    assert_eq!(abi.args.as_slice(), [ArgLoc::Reg(x(0)), ArgLoc::Reg(x(22)), ArgLoc::Reg(x(1)), ArgLoc::Reg(x(20))]);
}

/// A function that calls another, notes its context and goes on in a third.
const HOP: &str = "decl @work(i64) -> i64 import
decl @next(i64, i64 swiftasync) swifttailcc import
decl @__forge_swift_async_context(i64) import
func @hop(i64, i64 swiftasync) swifttailcc export {
block0(v0: i64, v1: i64):
  call @__forge_swift_async_context(v1)
  v2 = call @work(v0)
  v3 = load.i64 v1
  call @next(v2, v3)
  return
}
";

#[test]
fn an_asynchronous_frame_keeps_its_context_for_debuggers() {
    let cf = compile(MACOS, HOP, "hop").unwrap();
    let w = words(&cf);
    // The bit that says what the frame is, the frame record, the context below it.
    assert_eq!(w[0], SET_BIT_60, "{w:#x?}");
    let record = w.iter().position(|&w| w & 0xffc0_7fff == 0xa900_7bfd).expect("no stp x29, x30, [sp, #n]");
    let fp = w.iter().position(|&w| w & 0xff80_03ff == 0x9100_03fd).expect("no add x29, sp, #n");
    let context = w.iter().position(|&w| w & !0x1f == 0xf81f_83a0).expect("no stur xN, [x29, #-8]");
    assert!(record < fp && fp < context, "{w:#x?}");
    // It ends in a jump, the bit cleared and the frame gone.
    assert!(is_b(*w.last().unwrap()) && !w.contains(&RET), "{w:#x?}");
    assert!(w.contains(&CLEAR_BIT_60), "{w:#x?}");
    // Nothing but the frame record is to be restored.
    assert!(matches!(cf.unwind, UnwindInfo::CompactUnwind(0x0400_0000)), "{:?}", cf.unwind);
}

/// Compact unwind has the first saved registers right below the frame record,
/// where an asynchronous frame has its context: DWARF says where they are.
#[test]
fn registers_saved_below_the_context_are_described_in_dwarf() {
    let ir = HOP.replace("  v2 = call @work(v0)\n", "  v4 = call @work(v0)\n  v5 = call @work(v4)\n  v2 = iadd v5, v0\n  v6 = call @work(v2)\n  v7 = call @work(v0)\n");
    let cf = compile(MACOS, &ir, "hop").unwrap();
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
    let has = |op: &[u8]| cfi.windows(op.len()).any(|w| w == op);
    // The address is x29 + 16, x30 and x29 are 8 and 16 below it, and x19 or
    // x20 more than the 24 the context takes.
    assert!(has(&[0x0c, 29, 16]) && has(&[0x9e, 1]) && has(&[0x9d, 2]), "{cfi:x?}");
    assert!(cfi.windows(2).any(|w| matches!(w[0], 0x93 | 0x94) && w[1] > 3), "{cfi:x?}");
}

#[test]
fn older_systems_say_whether_they_know_asynchronous_frames() {
    let flag = "data @swift_async_extendedFramePointerFlags weak_import data align 8 = \"\"\n".to_string() + HOP;
    for (triple, always) in [("arm64-apple-macosx11.0.0", false), ("arm64-apple-macosx12.0.0", true), ("arm64-apple-ios14.0.0", false), ("arm64-apple-ios15.0.0", true)] {
        let cf = compile(triple, &flag, "hop").unwrap();
        assert_eq!(words(&cf)[0] == SET_BIT_60, always, "{triple}");
        let got = cf.relocs.iter().filter(|r| matches!(r.target, RelocTarget::Data(_)) && matches!(r.kind, RelocKind::Arm64GotPage21 | RelocKind::Arm64GotPageOff12)).count();
        assert_eq!(got, if always { 0 } else { 2 }, "{triple}");
    }
    // Without the symbol, nothing can ask.
    assert!(compile("arm64-apple-macosx11.0.0", HOP, "hop").is_err());
}

#[test]
fn a_chain_of_calls_is_jumps_without_a_frame() {
    let ir = "decl @next(i64, i64 swiftasync) swifttailcc import
func @direct(i64, i64 swiftasync) swifttailcc export {
block0(v0: i64, v1: i64):
  v2 = iadd v0, v0
  call @next(v2, v1)
  return
}
func @indirect(i64, i64 swiftasync) swifttailcc export {
  sig0 = (i64, i64 swiftasync) swifttailcc
block0(v0: i64, v1: i64):
  v2 = load.i64 v1+8
  v3 = load.i64 v1
  call_indirect sig0, v2(v0, v3)
  return
}
";
    let direct = words(&compile(MACOS, ir, "direct").unwrap());
    assert!(direct.len() == 2 && is_b(direct[1]), "{direct:#x?}");
    let indirect = words(&compile(MACOS, ir, "indirect").unwrap());
    // ldp x22, x9, [x22]; br x9
    assert!(indirect.last().unwrap() & 0xffff_fc1f == 0xd61f_0000 && indirect.len() == 2, "{indirect:#x?}");
}

/// A function takes its stack arguments away, and the one it goes on in finds
/// its own in their place, whichever are longer.
#[test]
fn stack_arguments_go_with_the_function() {
    let ints = |n: usize| vec!["i64"; n].join(", ");
    let params = (0..12).map(|i| format!("v{i}: i64")).collect::<Vec<_>>().join(", ");
    let args = |n: usize| (0..n).map(|i| format!("v{i}")).collect::<Vec<_>>().join(", ");
    let ir = format!(
        "decl @fewer({}) swifttailcc import\ndecl @more({}) swifttailcc import\n\
         func @done({}) swifttailcc export {{\nblock0({params}):\n  return\n}}\n\
         func @shrinks({}) swifttailcc export {{\nblock0({params}):\n  call @fewer({})\n  return\n}}\n\
         func @grows({}) swifttailcc export {{\nblock0({params}):\n  call @more({})\n  return\n}}\n",
        ints(9), ints(16), ints(12), ints(12), args(9), ints(12),
        [args(12), args(4)].join(", ")
    );
    // add sp, sp, #32; ret
    assert_eq!(words(&compile(MACOS, &ir, "done").unwrap()), [0x9100_83ff, RET]);
    // One argument of 8 bytes is left of 32: sp goes up by 16.
    let shrinks = words(&compile(MACOS, &ir, "shrinks").unwrap());
    assert!(is_b(*shrinks.last().unwrap()) && !shrinks.contains(&RET), "{shrinks:#x?}");
    let cf = compile(MACOS, &ir, "grows").unwrap();
    // The room for 32 bytes more is above the frame record: 16 + 32 to the caller's stack.
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
    assert!(cfi.windows(3).any(|w| w == [0x0c, 29, 48]), "{cfi:x?}");
    assert!(is_b(*words(&cf).last().unwrap()));
}

/// The stack arguments of the next function are stored from the frame record,
/// so it has to be this function's, even when nothing else asks for one: the
/// `x29` a function finds is its caller's.
#[test]
fn stack_arguments_are_stored_from_a_frame_of_its_own() {
    let ints = ["i64"; 9].join(", ");
    let params = (0..9).map(|i| format!("v{i}: i64")).collect::<Vec<_>>().join(", ");
    let args = (0..8).map(|i| format!("v{i}")).collect::<Vec<_>>().join(", ");
    for (last, register) in [("v0", 0), ("v9", 31)] {
        let ir = format!(
            "decl @next({ints}) swifttailcc import\nfunc @f({ints}) swifttailcc export {{\nblock0({params}):\n  v9 = iconst.i64 0\n  call @next({args}, {last})\n  return\n}}\n"
        );
        let w = words(&compile(MACOS, &ir, "f").unwrap());
        let expected = [
            0xa9bf_7bfd,            // stp x29, x30, [sp, #-16]!
            0x9100_03fd,            // mov x29, sp
            0xf900_0ba0 | register, // str x0 or xzr, [x29, #16]
            0xa940_7bfd,            // ldp x29, x30, [sp]
            0x9100_43ff,            // add sp, sp, #16
            0x1400_0000,            // b _next
        ];
        assert_eq!(w, expected, "{w:#010x?}");
    }
}

#[test]
fn what_cannot_be_a_jump_is_refused() {
    let not_last = "decl @next(i64) swifttailcc import\nfunc @f(i64) -> i64 export {\nblock0(v0: i64):\n  call @next(v0)\n  return v0\n}\n";
    assert!(compile(MACOS, not_last, "f").is_err());
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        assert!(compile(triple, HOP, "hop").is_err(), "{triple}");
    }
    let wide = format!("decl @next({0}) swifttailcc import\nfunc @f(i64) swifttailcc export {{\nblock0(v0: i64):\n  call @next({1})\n  return\n}}\n", vec!["i64"; 60].join(", "), vec!["v0"; 60].join(", "));
    assert!(compile(MACOS, &wide, "f").is_err());
}

/// The canary is checked before the jump: after it the frame is gone.
#[test]
fn the_stack_protector_checks_before_the_jump() {
    let ir = "decl @fill(i64) import
decl @next(i64 swiftasync) swifttailcc import
func @f(i64 swiftasync) swifttailcc export {
  stack_protector all
  ss0 = slot 32 align 1
block0(v0: i64):
  v1 = stack_addr ss0
  call @fill(v1)
  call @next(v0)
  return
}
";
    let cf = compile(MACOS, ir, "f").unwrap();
    let w = words(&cf);
    let calls = |lc| cf.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(lc)).map(|r| r.offset as usize / 4).collect::<Vec<_>>();
    let jump = w.iter().rposition(|&w| is_b(w)).unwrap();
    let last_guard = calls(LibCall::StackChkGuard).into_iter().max().expect("no canary");
    assert!(last_guard < jump && calls(LibCall::StackChkFail).len() == 1, "{w:#x?}");
}

// ----------------------------------------------------------------- self

/// Whether `w` loads or stores x20: `stp`, `ldp`, `str` or `ldr` of 64 bits.
fn moves_x20_to_memory(w: u32) -> bool {
    let (rt, rt2) = (w & 31, w >> 10 & 31);
    let pair = w >> 25 == 0b1010100;
    let single = w >> 27 == 0b11111 && w >> 24 & 7 != 0b010;
    pair && (rt == 20 || rt2 == 20) || single && rt == 20
}

#[test]
fn a_method_that_only_passes_self_on_does_not_save_it() {
    // The register of `self` is the caller's to find again. A function that
    // never writes to it has nothing to save.
    let ir = |body: &str| {
        format!(
            "decl @next(i64, i64 swiftself) -> i64 import
decl @hop(i64, i64 swiftself) swifttailcc import
func @method(i64, i64 swiftself) -> i64 export {{
block0(v0: i64, v1: i64):
{body}}}
"
        )
    };
    let passes = "  v2 = call @next(v0, v1)\n  v3 = load.i64 v1+8\n  v4 = iadd v2, v3\n  v5 = call @next(v4, v1)\n  return v5\n";
    let other = "  v2 = call @next(v0, v1)\n  v3 = load.i64 v1+8\n  v5 = call @next(v2, v3)\n  return v5\n";
    for triple in [MACOS, "aarch64-unknown-linux-gnu"] {
        let kept = compile(triple, &ir(passes), "method").unwrap();
        assert!(!words(&kept).iter().any(|&w| moves_x20_to_memory(w)), "{triple}: {:x?}", words(&kept));
        // Another `self` for a callee: the caller's comes back at the end.
        let written = compile(triple, &ir(other), "method").unwrap();
        assert!(words(&written).iter().filter(|&&w| moves_x20_to_memory(w)).count() >= 2, "{triple}: {:x?}", words(&written));
    }
}

#[test]
fn a_function_without_self_saves_the_register() {
    // x20 holds what lives across the call, and is a register like another.
    let ir = "decl @next(i64) -> i64 import
func @plain(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = call @next(v0)
  v3 = call @next(v1)
  v4 = iadd v2, v3
  v5 = iadd v4, v0
  return v5
}
";
    let cf = compile(MACOS, ir, "plain").unwrap();
    assert!(words(&cf).iter().filter(|&&w| moves_x20_to_memory(w)).count() >= 2, "{:x?}", words(&cf));
}
