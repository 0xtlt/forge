use forge_ir::parse::parse_module;
use forge_ir::verify::verify_module;

use super::*;

fn run(src: &str, name: &str, args: &[Val]) -> Result<Vec<Val>, Trap> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}"));
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    it.call(name, args)
}

#[test]
fn loop_sum() {
    let src = r#"
func @sum(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  jump block1(v1, v1)
block1(v2: i64, v3: i64):
  v4 = icmp ult v2, v0
  brif v4, block2, block3
block2:
  v5 = iadd v3, v2
  v6 = iconst.i64 1
  v7 = iadd v2, v6
  jump block1(v7, v5)
block3:
  return v3
}
"#;
    assert_eq!(run(src, "sum", &[Val::i64(10)]).unwrap(), vec![Val::i64(45)]);
}

#[test]
fn memory_and_calls() {
    let src = r#"
decl @malloc(i64) -> i64 import
data @g local data align 8 = "\01\00\00\00\00\00\00\00"
func @callee(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = imul v0, v1
  return v2
}
func @main(i64) -> i64, i8 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  store v0, v1+8
  v2 = load.i64 v1+8
  v3 = symbol_addr @g
  v4 = load.i64 v3
  v5 = call @callee(v2, v4)
  v6 = iconst.i64 3
  v7 = iadd v5, v6
  store v7, v3
  v8 = iconst.i64 16
  v9 = call @malloc(v8)
  store v7, v9
  v10 = load.i8 v9
  return v7, v10
}
"#;
    let r = run(src, "main", &[Val::i64(4)]).unwrap();
    assert_eq!(r, vec![Val::i64(7), Val::i8(7)]);
}

#[test]
fn oversized_allocation_returns_a_trap() {
    let mut memory = Memory::default();
    assert_eq!(
        memory.malloc(u64::MAX),
        Err(Trap::Host("out of heap memory".into()))
    );
    assert!(memory.heap.is_empty());
    assert!(memory.heap_sizes.is_empty());
}

#[test]
fn semantics_edge_cases() {
    use eval::*;
    use forge_ir::{BinaryOp::*, Type::*, UnaryOp::*};
    assert_eq!(binary(Ishl, I32, 1, 33).unwrap(), 2);
    assert_eq!(binary(Sshr, I8, 0x80, 7).unwrap(), 0xff);
    assert_eq!(binary(Rotl, I8, 0x81, 1).unwrap(), 0x03);
    assert_eq!(binary(Rotr, I8, 0x81, 1).unwrap(), 0xc0);
    assert_eq!(binary(Sdiv, I32, (-7i32) as u32 as u128, 2).unwrap(), (-3i32) as u32 as u128);
    assert_eq!(binary(Srem, I32, (-7i32) as u32 as u128, 2).unwrap(), (-1i32) as u32 as u128);
    assert_eq!(binary(Udiv, I8, 5, 0), Err(Trap::DivByZero));
    assert_eq!(binary(Sdiv, I8, 0x80, 0xff), Err(Trap::IntOverflow));
    assert_eq!(binary(Umulhi, I64, u64::MAX as u128, 2).unwrap(), 1);
    assert_eq!(binary(Smulhi, I64, u64::MAX as u128, 2).unwrap(), u64::MAX as u128);
    assert_eq!(binary(Umulhi, I128, u128::MAX, 2).unwrap(), 1);
    assert_eq!(binary(Smulhi, I128, u128::MAX, 2).unwrap(), u128::MAX);
    assert_eq!(unary(Clz, I32, I32, 1), 31);
    assert_eq!(unary(Ctz, I16, I16, 0), 16);
    assert_eq!(unary(Bswap, I32, I32, 0x11223344), 0x44332211);
    assert_eq!(unary(Bitrev, I8, I8, 1), 0x80);
    assert_eq!(unary(Sext, I8, I32, 0x80), 0xffffff80);
    assert_eq!(unary(FToSSat, F64, I8, (1000.0f64).to_bits() as u128), 127);
    assert_eq!(unary(FToUSat, F64, I8, (-5.0f64).to_bits() as u128), 0);
    assert_eq!(unary(FToSSat, F64, I32, f64::NAN.to_bits() as u128), 0);
    assert_eq!(overflow(forge_ir::OverflowOp::Sadd, I8, 127, 1), (0x80, true));
    assert_eq!(overflow(forge_ir::OverflowOp::Usub, I8, 0, 1), (0xff, true));
    assert_eq!(overflow(forge_ir::OverflowOp::Umul, I64, 1 << 32, 1 << 32), (0, true));
    assert!(icmp(forge_ir::IntCC::Slt, I8, 0xff, 0));
    assert!(fcmp(forge_ir::FloatCC::Ne, F64, f64::NAN.to_bits() as u128, 0));
    assert!(!fcmp(forge_ir::FloatCC::Eq, F64, f64::NAN.to_bits() as u128, f64::NAN.to_bits() as u128));
}

#[test]
fn trap_and_oob() {
    let src = r#"
func @t(i64) -> i64 export {
block0(v0: i64):
  v1 = load.i64 v0
  return v1
}
func @u() export {
block0:
  trap 7
}
"#;
    assert!(matches!(run(src, "t", &[Val::i64(0)]), Err(Trap::OutOfBounds { .. })));
    assert_eq!(run(src, "u", &[]), Err(Trap::User(7)));
}

#[test]
fn imports_enforce_their_declared_arity() {
    let src = "decl @malloc(i64) -> i64 import\ndecl @sum(i64, ...) -> i64 import";
    let m = parse_module(src).unwrap();
    verify_module(&m).unwrap();
    let mut it = Interpreter::new(&m);
    assert_eq!(it.call("malloc", &[]), Err(Trap::BadArity));
    assert_eq!(it.call("malloc", &[Val::i64(1), Val::i64(2)]), Err(Trap::BadArity));
    assert!(it.mem.heap.is_empty());
    assert_eq!(it.call("sum", &[]), Err(Trap::BadArity));
    assert_eq!(it.call("sum", &[Val::i64(1), Val::i64(2)]).unwrap().len(), 1);
}

#[test]
fn generated_programs_verify_and_run() {
    let mut ran = 0;
    for seed in 0..300 {
        let p = progen::generate(seed, &progen::GenConfig::default());
        if let Err(e) = verify_module(&p.module) {
            panic!("seed {seed}: {e}\n{}", p.module);
        }
        for (f, args) in &p.cases {
            let o = run_outcome(&p.module, *f, args, 1_000_000);
            if o.result.is_ok() {
                ran += 1;
            }
        }
    }
    assert!(ran > 100, "too few successful runs: {ran}");
}

#[test]
fn vector_ops() {
    // Round-trips through the printer and checks lane semantics.
    let src = r#"
func @v(i64, f64) -> i64, f64, i32, i64 export {
block0(v0: i64, v1: f64):
  v2 = splat.i64x2 v0
  v3 = vconst 0x5, 0xfffffffffffffffd
  v4 = viadd.i64x2 v2, v3
  v5 = extractlane.i64x2 v4, 1
  v6 = splat.f64x2 v1
  v7 = vfmul.f64x2 v6, v6
  v8 = insertlane.f64x2 v7, v1, 0
  v9 = vreduce_fadd.f64x2 v8
  v10 = vconst 0x200000001, 0x400000003
  v11 = vicmp.i32x4 ugt v10, v10
  v12 = vbnot.i32x4 v11
  v13 = vselect v12, v10, v11
  v14 = shuffle v13, v13, [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
  v15 = vreduce_umax.i32x4 v14
  v16 = extractlane.i32x4 v14, 0
  v17 = vstof.f64x2 v4
  v18 = vftos_sat.i64x2 v17
  v19 = vreduce_iadd.i64x2 v18
  return v5, v9, v16, v19
}
"#;
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}"));
    verify_module(&m).unwrap();
    let printed = forge_ir::print::module_to_string(&m);
    let m2 = parse_module(&printed).unwrap_or_else(|e| panic!("{e}\n{printed}"));
    assert_eq!(printed, forge_ir::print::module_to_string(&m2));
    let r = run(src, "v", &[Val::i64(10), Val::f64(3.0)]).unwrap();
    assert_eq!(r[0], Val::i64(7));
    assert_eq!(r[1], Val::f64(3.0 + 9.0));
    assert_eq!(r[2], Val::i32(4));
    assert_eq!(r[3], Val::i64(15 + 7));
}

#[test]
fn stack_object_provenance_allows_accesses_within_an_object() {
    let mut m = Memory::default();
    m.stack.resize(32, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.add_stack_object(STACK_BASE + 8, 8);
    assert!(m.slice(STACK_BASE, 8).is_ok());
    assert!(m.slice(STACK_BASE + 8, 8).is_ok());
    assert!(m.slice_mut(STACK_BASE + 2, 6).is_ok());
}

#[test]
fn stack_object_provenance_only_checks_the_object_an_access_starts_in() {
    let mut m = Memory::default();
    m.stack.resize(48, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.add_stack_object(STACK_BASE + 16, 8);
    // Starts in the gap between two objects: no provenance to extend past.
    assert!(m.slice(STACK_BASE + 8, 16).is_ok());
}

#[test]
fn stack_object_provenance_forgets_finished_frames() {
    let mut m = Memory::default();
    m.stack.resize(32, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.pop_stack_objects(0);
    // The object is gone: a would-be crossing access is no longer checked.
    assert!(m.slice(STACK_BASE + 4, 8).is_ok());
}

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "extends past it"))]
fn stack_object_provenance_traps_a_cross_object_access() {
    let mut m = Memory::default();
    m.stack.resize(32, 0);
    m.add_stack_object(STACK_BASE, 8);
    m.add_stack_object(STACK_BASE + 8, 8);
    // Starts in the first object and ends in the second.
    let _ = m.slice(STACK_BASE + 4, 8);
}

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "extends past it"))]
fn stack_provenance_traps_a_load_crossing_a_slot() {
    let src = r#"
func @main() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  v0 = stack_addr ss0
  v1 = load.i64 v0+4
  return v1
}
"#;
    let _ = run(src, "main", &[]);
}

#[test]
fn stack_provenance_allows_a_load_within_a_slot() {
    let src = r#"
func @main() -> i64 export {
  ss0 = slot 16 align 8
block0:
  v0 = stack_addr ss0
  v1 = load.i64 v0+8
  return v1
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(0)]);
}

#[test]
fn data_object_provenance_allows_accesses_within_an_object() {
    let mut m = Memory::default();
    m.data.resize(32, 0);
    m.add_data_object(DATA_BASE, 8);
    m.add_data_object(DATA_BASE + 8, 8);
    assert!(m.slice(DATA_BASE, 8).is_ok());
    assert!(m.slice(DATA_BASE + 8, 8).is_ok());
    assert!(m.slice_mut(DATA_BASE + 2, 6).is_ok());
}

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "extends past it"))]
fn data_object_provenance_traps_a_cross_object_access() {
    let mut m = Memory::default();
    m.data.resize(32, 0);
    m.add_data_object(DATA_BASE, 8);
    m.add_data_object(DATA_BASE + 8, 8);
    // Starts in the first object and ends in the second.
    let _ = m.slice(DATA_BASE + 4, 8);
}

#[test]
fn heap_object_provenance_allows_accesses_within_an_object() {
    let mut m = Memory::default();
    let a = m.malloc(16).unwrap();
    let b = m.malloc(16).unwrap();
    assert!(m.slice(a, 16).is_ok());
    assert!(m.slice(b + 4, 12).is_ok());
    assert!(m.slice_mut(a + 2, 6).is_ok());
}

#[test]
fn heap_object_provenance_only_checks_the_object_an_access_starts_in() {
    let mut m = Memory::default();
    let a = m.malloc(8).unwrap();
    let b = m.malloc(8).unwrap();
    // Starts in the alignment gap between two blocks: no provenance.
    assert!(m.slice(a + 8, b - a - 8).is_ok());
}

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "extends past it"))]
fn heap_object_provenance_traps_a_cross_object_access() {
    let mut m = Memory::default();
    let a = m.malloc(8).unwrap();
    let _ = m.malloc(8).unwrap();
    // Starts in the first block and extends past its end.
    let _ = m.slice(a + 4, 8);
}

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "extends past it"))]
fn heap_provenance_traps_a_load_crossing_an_allocation() {
    let src = r#"
decl @malloc(i64) -> i64 import
func @main() -> i64 export {
block0:
  v0 = iconst.i64 16
  v1 = call @malloc(v0)
  v2 = call @malloc(v0)
  v3 = load.i64 v1+12
  return v3
}
"#;
    let _ = run(src, "main", &[]);
}

#[test]
fn heap_provenance_allows_a_load_within_an_allocation() {
    let src = r#"
decl @malloc(i64) -> i64 import
func @main() -> i64 export {
block0:
  v0 = iconst.i64 16
  v1 = call @malloc(v0)
  v2 = load.i64 v1+8
  return v2
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(0)]);
}

#[test]
fn heap_provenance_follows_realloc() {
    let src = r#"
decl @malloc(i64) -> i64 import
decl @realloc(i64, i64) -> i64 import
func @main() -> i64 export {
block0:
  v0 = iconst.i64 8
  v1 = call @malloc(v0)
  v2 = iconst.i64 32
  v3 = call @realloc(v1, v2)
  v4 = load.i64 v3+24
  return v4
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(0)]);
}

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "extends past it"))]
fn data_provenance_traps_a_load_crossing_a_global() {
    let src = r#"
data @g0 local data align 1 = "\01\02\03\04"
data @g1 local data align 1 = "\05\06\07\08"
func @main() -> i64 export {
block0:
  v0 = symbol_addr @g0
  v1 = load.i64 v0+2
  return v1
}
"#;
    let _ = run(src, "main", &[]);
}

#[test]
fn data_provenance_allows_a_load_within_a_global() {
    let src = r#"
data @g local data align 8 = "\01\00\00\00\00\00\00\00"
func @main() -> i64 export {
block0:
  v0 = symbol_addr @g
  v1 = load.i64 v0
  return v1
}
"#;
    assert_eq!(run(src, "main", &[]).unwrap(), vec![Val::i64(1)]);
}

#[test]
fn scalar_variadic_cursor_starts_after_named_arguments() {
    let src = "func @sum(i32, ...) -> i64 export {
block0(tag: i32):
  p = variadic_start
  a = load.i32 p
  b = load.i64 p+8
  c = uext.i64 a
  r = iadd c, b
  return r
}";
    let m = parse_module(src).unwrap();
    let text = forge_ir::print::module_to_string(&m);
    assert_eq!(run(&text, "sum", &[Val::i32(42), Val::i32(7), Val::i64(11)]).unwrap(), vec![Val::i64(18)]);
    assert!(verify_module(&parse_module(&src.replace("i32, ...", "i32")).unwrap()).is_err());
}
