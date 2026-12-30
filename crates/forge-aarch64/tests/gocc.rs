//! Code that runs inside a Go function (`gocc`): Go's registers for arguments
//! and results, none of those Go reserves, spills in a frame that is there
//! already, calls of other Go functions, and a refusal of what would need more.

use std::fmt::Write as _;

use forge_codegen::{CodegenError, CompiledFunction, RelocKind, Triple};

fn compile(ir: &str) -> Result<Vec<u32>, CodegenError> {
    let f = compiled(ir)?;
    assert!(f.relocs.is_empty());
    Ok(words(&f))
}

fn words(f: &CompiledFunction) -> Vec<u32> {
    f.code.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

fn compiled(ir: &str) -> Result<CompiledFunction, CodegenError> {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default())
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
fn arguments_and_results_are_in_gos_registers() {
    // The tenth integer is in x9, where C has its first on the stack, and the
    // seventeenth in x19, which C's callee saves.
    let params: Vec<String> = (0..17).map(|i| format!("v{i}: i64")).collect();
    let types = ["i64"; 17].join(", ");
    let ir = format!("func @k({types}, f64, f64) -> i64, f64, i64 gocc export {{\nblock0({}, f0: f64, f1: f64):\n  return v9, f1, v16\n}}\n", params.join(", "));
    let mut words = compile(&ir).unwrap();
    words.sort_unstable();
    // mov x0, x9; mov x1, x19; fmov d0, d1 (or mov.16b); ret
    assert_eq!(words.len(), 4, "{words:08x?}");
    for w in [0xaa0903e0, 0xaa1303e1, 0xd65f03c0] {
        assert!(words.contains(&w), "{w:08x}: {words:08x?}");
    }
}

#[test]
fn spills_are_in_a_frame_the_caller_made() {
    let words = compile(&many(40)).unwrap();
    let (mut stores, mut loads) = (0, 0);
    for &w in &words {
        let (rd, rn) = (w & 31, w >> 5 & 31);
        match w & 0xffc0_0000 {
            0xf900_0000 if rn == 31 => stores += 1, // str x, [sp, #]
            0xf940_0000 if rn == 31 => loads += 1,  // ldr x, [sp, #]
            0xa900_0000 if rn == 31 => stores += 2, // stp
            0xa940_0000 if rn == 31 => loads += 2,  // ldp
            0xd100_0000 | 0x9100_0000 => assert!(rd != 31 && rn != 31, "{w:08x} moves sp"),
            _ => assert!(w & 0x3b20_0c00 != 0x3820_0c00 && !(w & 0x3a80_0000 == 0x2880_0000 && rn == 31), "{w:08x} moves sp"),
        }
        // Whatever it is, its destination is none of Go's: x18, x26 to x30.
        if w != 0xd65f_03c0 {
            assert!(!matches!(rd, 18 | 26..=30), "{w:08x}");
        }
    }
    assert!(stores > 10 && loads > 10, "{stores} stores, {loads} loads: {words:08x?}");
    assert_eq!(words.iter().filter(|&&w| w == 0xd65f_03c0).count(), 1);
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
    let offset = |w: u32| w >> 10 & 0xfff;
    for (callee, kept) in [("c0", true), ("__forge_go_light_0", false)] {
        let f = compiled(&around(callee)).unwrap();
        let words = words(&f);
        let bl = words.iter().position(|w| w >> 26 == 0x25).unwrap();
        assert!(matches!(&f.relocs[..], [r] if r.kind == RelocKind::Arm64Call26 && r.offset as usize == 4 * bl && r.addend == 0), "{:?}", f.relocs);
        // x1 goes to the frame before the call and comes back after it: Go's
        // write barrier alone keeps it. Nothing saves x30: Go's compiler does.
        let store: Vec<u32> = words[..bl].iter().filter(|&&w| w & 0xffc0_03ff == 0xf900_03e1).map(|&w| offset(w)).collect();
        let load: Vec<u32> = words[bl..].iter().filter(|&&w| w & 0xffc0_03e0 == 0xf940_03e0).map(|&w| offset(w)).collect();
        assert_eq!((store.len(), &store), (usize::from(kept), &load), "{callee}: {words:08x?}");
        assert_eq!(words.len(), if kept { 5 } else { 3 }, "{callee}: {words:08x?}");
    }
}

/// Go's stack maps name the slots by their place.
#[test]
fn each_slot_has_its_own_place() {
    let f = compiled(SLOTS).unwrap();
    let mut places = f.debug_slots.clone();
    places.sort_unstable();
    assert!(matches!(places[..], [(0, a), (1, b)] if a != b && a % 8 == 0 && b % 8 == 0), "{places:?}");
    let stores: Vec<i64> = words(&f).iter().filter(|&&w| w & 0xffc0_03e0 == 0xf900_03e0).map(|&w| i64::from(w >> 10 & 0xfff) * 8).collect();
    assert_eq!(stores, [places[0].1, places[1].1]);
}

#[test]
fn what_needs_a_frame_of_its_own_is_refused() {
    let arguments = ["i64"; 24].join(", ");
    let params: Vec<String> = (0..24).map(|i| format!("v{i}: i64")).collect();
    for ir in [
        // A call of a C function, which keeps some registers and needs the
        // link register saved.
        "decl @g(i64) -> i64 import\nfunc @k(i64) -> i64 gocc export {\nblock0(v0: i64):\n  v1 = call @g(v0)\n  v2 = iadd v1, v0\n  return v2\n}\n".to_string(),
        // One of a Go function with an argument on the stack.
        format!("decl @g({arguments}) gocc import\nfunc @k(i64) -> i64 gocc export {{\nblock0(v0: i64):\n  call @g({})\n  return v0\n}}\n", ["v0"; 24].join(", ")),
        // An argument on the stack, a wide one.
        format!("func @k({arguments}) -> i64 gocc export {{\nblock0({}):\n  return v23\n}}\n", params.join(", ")),
        "func @k(i128) -> i64 gocc export {\nblock0(v0: i128):\n  v1 = trunc.i64 v0\n  return v1\n}\n".to_string(),
        // The return address, in a frame record.
        "func @k() -> i64 gocc export noinline {\nblock0:\n  v0 = return_address\n  return v0\n}\n".to_string(),
    ] {
        assert!(compile(&ir).is_err(), "{ir}");
    }
}
