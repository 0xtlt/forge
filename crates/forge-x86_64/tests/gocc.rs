//! Code that runs inside a Go function (`gocc`): Go's registers for arguments
//! and results, none of those Go reserves, spills in a frame that is there
//! already, constants without a literal pool, calls of other Go functions, and a
//! refusal of what would need more.

use std::fmt::Write as _;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, TargetIsa, Triple};
use forge_x86_64::X64Isa;

fn compile(ir: &str) -> Result<Vec<u8>, CodegenError> {
    let f = compiled(ir)?;
    assert!(f.relocs.is_empty());
    Ok(f.code)
}

fn compiled(ir: &str) -> Result<CompiledFunction, CodegenError> {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut CodegenContext::default())
}

fn has(code: &[u8], bytes: &[u8]) -> bool {
    code.windows(bytes.len()).any(|w| w == bytes)
}

/// `n` numbers loaded from the first argument, then combined so that all of
/// them live at once: more than the registers.
fn many(n: usize) -> String {
    let mut ir = String::from("func @k(i64, i64) -> i64 gocc export {\nblock0(p: i64, q: i64):\n");
    for i in 0..n {
        writeln!(ir, "  a{i} = load.i64 p+{}", i * 8).unwrap();
    }
    ir += "  s0 = iadd q, q\n";
    // Each is used twice, in two orders, so none can wait to be loaded.
    for (i, k) in (0..n).chain((0..n).rev()).enumerate() {
        writeln!(ir, "  x{i} = imul s{i}, a{k}\n  s{} = bxor x{i}, a{}", i + 1, (k + n / 2) % n).unwrap();
    }
    write!(ir, "  store s{}, p\n  return s{}\n}}\n", 2 * n, 2 * n).unwrap();
    ir
}

#[test]
fn go_ctz_uses_only_the_declared_instruction_set() {
    // The Go object validator checks the encoding even when REP BSF and
    // TZCNT agree on the result. The high bit makes the operand nonzero.
    let ir = r#"
func @k(i64) -> i64 gocc export {
block0(x: i64):
  high = iconst.i64 -9223372036854775808
  v = bor x, high
  t = ctz.i64 v
  return t
}
"#;
    let base = compile(ir).unwrap();
    let bmi = compile(&ir.replace("export {", "export target_features \"bmi1\" {")).unwrap();
    let maybe_zero = compile(&ir.replace("ctz.i64 v", "ctz.i64 x")).unwrap();
    let prefixed = |code: &[u8]| code.windows(4).any(|w| w[0] == 0xf3 && w[2..] == [0x0f, 0xbc]);
    assert!(has(&base, &[0x0f, 0xbc]) && !prefixed(&base), "{base:02x?}");
    assert!(!has(&base, &[0x0f, 0x44]), "{base:02x?}");
    assert!(prefixed(&bmi), "{bmi:02x?}");
    assert!(!prefixed(&maybe_zero) && has(&maybe_zero, &[0x0f, 0x44]), "{maybe_zero:02x?}");
}

#[test]
fn arguments_and_results_are_in_gos_registers() {
    // rax, rbx, rcx, rdi: the fourth, and the third.
    let code = compile("func @k(i64, i64, i64, i64) -> i64, i64 gocc export {\nblock0(v0: i64, v1: i64, v2: i64, v3: i64):\n  return v3, v2\n}\n").unwrap();
    // mov rax, rdi; mov rbx, rcx; ret
    assert!(has(&code, &[0x48, 0x89, 0xf8]) && has(&code, &[0x48, 0x89, 0xcb]), "{code:02x?}");
    let end = code.iter().position(|&b| b == 0xc3);
    assert_eq!(end, Some(6), "{code:02x?}");
}

#[test]
fn spills_are_in_a_frame_the_caller_made() {
    let code = compile(&many(30)).unwrap();
    // mov [rsp + disp8], r64 and back, of a register of either half.
    let uses = |op: u8| code.windows(4).filter(|w| w[0] & 0xfb == 0x48 && w[1] == op && w[2] & 0xc7 == 0x44 && w[3] == 0x24).count();
    assert!(uses(0x89) > 10, "{code:02x?}");
    // sub rsp, add rsp; push rbp, rbx, r12 to r15
    for bytes in [&[0x48, 0x83, 0xec][..], &[0x48, 0x81, 0xec], &[0x48, 0x83, 0xc4], &[0x48, 0x81, 0xc4]] {
        assert!(!has(&code, bytes), "{bytes:02x?} in {code:02x?}");
    }
    assert!(!matches!(code[0], 0x50..=0x57) && !(code[0] == 0x41 && matches!(code[1], 0x50..=0x57)), "{code:02x?}");
}

#[test]
fn constants_are_made_where_they_are_used() {
    // A pool, which Go's assembler would not know, makes a relocation or
    // follows the code.
    let ir = format!("func @k(f64) -> f64 gocc export {{\nblock0(v0: f64):\n  v1 = fconst.f64 {:#x}\n  v2 = fmul v0, v1\n  return v2\n}}\n", 1.1f64.to_bits());
    let code = compile(&ir).unwrap();
    assert!(has(&code, &1.1f64.to_bits().to_le_bytes()), "{code:02x?}");
    // Nothing is relative to rip: no ModRM of it after an SSE opcode.
    assert!(!code.windows(3).any(|w| w[0] == 0x0f && w[2] & 0xc7 == 0x05), "{code:02x?}");
}

/// A function that keeps its second argument across a call of `callee`.
fn around(callee: &str) -> String {
    format!(
        "decl @{callee}() -> i64 gocc import\nfunc @k(i64, i64) -> i64 gocc export {{\nblock0(v0: i64, v1: i64):\n  v2 = call @{callee}()\n  v3 = iadd v2, v1\n  return v3\n}}\n"
    )
}

/// Two slots, each used on one side of a call alone.
const SLOTS: &str = "decl @g(i64) gocc import\nfunc @k(i64) -> i64 gocc export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  store v0, v1\n  v2 = load.i64 v1\n  call @g(v2)\n  v3 = stack_addr ss1\n  v4 = iconst.i64 7\n  store v4, v3\n  v5 = load.i64 v3\n  return v5\n}\n";

#[test]
fn a_call_of_a_go_function_keeps_nothing_in_a_register() {
    for (callee, kept) in [("c0", true), ("__forge_go_light_0", false)] {
        let f = compiled(&around(callee)).unwrap();
        let [call] = &f.relocs[..] else { panic!("{:?}", f.relocs) };
        let (before, after) = f.code.split_at(call.offset as usize);
        // rbx goes to the frame before the call and is read from it after:
        // Go's write barrier alone keeps it. Nothing moves the stack pointer.
        let store = before.windows(4).any(|w| w[..2] == [0x48, 0x89] && matches!(w[2..], [0x5c | 0x1c, 0x24]));
        assert_eq!(store, kept, "{callee}: {:02x?}", f.code);
        assert_eq!(after[4..].windows(2).any(|w| matches!(w, [0x44 | 0x04 | 0x5c | 0x1c, 0x24])), kept, "{callee}: {:02x?}", f.code);
        for bytes in [&[0x48, 0x83, 0xec][..], &[0x48, 0x81, 0xec], &[0x48, 0x83, 0xc4], &[0x48, 0x81, 0xc4]] {
            assert!(!has(&f.code, bytes), "{bytes:02x?} in {:02x?}", f.code);
        }
        assert!(!matches!(f.code[0], 0x50..=0x57), "{:02x?}", f.code);
    }
}

/// Go's stack maps name the slots by their place.
#[test]
fn each_slot_has_its_own_place() {
    let f = compiled(SLOTS).unwrap();
    let mut places = f.debug_slots.clone();
    places.sort_unstable();
    assert!(matches!(places[..], [(0, a), (1, b)] if a != b && a % 8 == 0 && b % 8 == 0), "{places:?}");
}

#[test]
fn what_needs_a_frame_of_its_own_is_refused() {
    let arguments = ["i64"; 12].join(", ");
    let params: Vec<String> = (0..12).map(|i| format!("v{i}: i64")).collect();
    for ir in [
        // A call of a C function, which keeps some registers and wants the
        // stack aligned.
        "decl @g(i64) -> i64 import\nfunc @k(i64) -> i64 gocc export {\nblock0(v0: i64):\n  v1 = call @g(v0)\n  v2 = iadd v1, v0\n  return v2\n}\n".to_string(),
        // One of a Go function with an argument on the stack.
        format!("decl @g({arguments}) gocc import\nfunc @k(i64) -> i64 gocc export {{\nblock0(v0: i64):\n  call @g({})\n  return v0\n}}\n", ["v0"; 12].join(", ")),
        // An argument on the stack, a wide one.
        format!("func @k({arguments}) -> i64 gocc export {{\nblock0({}):\n  return v11\n}}\n", params.join(", ")),
        "func @k(i128) -> i64 gocc export {\nblock0(v0: i128):\n  v1 = trunc.i64 v0\n  return v1\n}\n".to_string(),
        // The return address, in a frame record.
        "func @k() -> i64 gocc export noinline {\nblock0:\n  v0 = return_address\n  return v0\n}\n".to_string(),
    ] {
        assert!(compile(&ir).is_err(), "{ir}");
    }
}
