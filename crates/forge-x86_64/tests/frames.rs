//! Leaf frames, narrow bit scans and loop entries on x86-64.

use forge_codegen::{CompiledFunction, Triple, UnwindInfo};

const LINUX: &str = "x86_64-unknown-linux-gnu";

fn compile(ir: &str, triple: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn count(code: &[u8], bytes: &[u8]) -> usize {
    code.windows(bytes.len()).filter(|w| *w == bytes).count()
}

/// Ten values live around a loop that calls nothing, besides the counter:
/// more than the caller-saved registers hold. Two arguments come on the
/// stack.
const PRESSURE: &str = r#"
func @spin(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(n: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):
  z = iconst.i64 0
  jump block1(z, a1, a2, a3, a4, a5, a6, a7, n, a1, a7)
block1(i: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64, s6: i64, s7: i64, s8: i64, s9: i64, s10: i64):
  t1 = iadd s1, s2
  t2 = bxor s2, s3
  t3 = iadd s3, s4
  t4 = bxor s4, s5
  t5 = iadd s5, s6
  t6 = bxor s6, s7
  t7 = iadd s7, s8
  t8 = bxor s8, s9
  t9 = iadd s9, s10
  t10 = bxor s10, s1
  one = iconst.i64 1
  i1 = iadd i, one
  c = icmp ult i1, n
  brif c, block1(i1, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10), block2
block2:
  r1 = iadd s1, s2
  r2 = iadd r1, s3
  r3 = iadd r2, s4
  r4 = iadd r3, s5
  r5 = iadd r4, s6
  r6 = iadd r5, s7
  r7 = iadd r6, s8
  r8 = iadd r7, s9
  r9 = iadd r8, s10
  return r9
}
"#;

/// The DWARF call frame instructions in `cfi`, as `(opcode, operands)`;
/// `DW_CFA_advance_loc` and `DW_CFA_offset` keep their low bits in the
/// opcode.
fn cfi_ops(cfi: &[u8]) -> Vec<(u8, Vec<u64>)> {
    let mut ops = Vec::new();
    let mut k = 0;
    let uleb = |k: &mut usize| {
        let (mut v, mut shift) = (0u64, 0);
        loop {
            let b = cfi[*k];
            *k += 1;
            v |= u64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return v;
            }
        }
    };
    while k < cfi.len() {
        let op = cfi[k];
        k += 1;
        let args = match op {
            0x00 => vec![],                                    // DW_CFA_nop
            0x40..=0x7f => vec![],                             // DW_CFA_advance_loc
            0x02 => {
                k += 1;
                vec![u64::from(cfi[k - 1])]
            }
            0x0e | 0x0d => vec![uleb(&mut k)],                 // def_cfa_offset, def_cfa_register
            0x0c => vec![uleb(&mut k), uleb(&mut k)],          // def_cfa
            0x80..=0xbf => vec![uleb(&mut k)],                 // DW_CFA_offset
            _ => panic!("unexpected CFA opcode {op:#x} in {cfi:02x?}"),
        };
        ops.push((op, args));
    }
    ops
}

#[test]
fn elf_leaf_saves_registers_without_a_frame_record() {
    let cf = compile(PRESSURE, LINUX);
    let code = &cf.code;
    // push rbx, or push r12..r15: no push rbp, no mov rbp, rsp.
    assert!(code[0] == 0x53 || (code[0] == 0x41 && (0x54..=0x57).contains(&code[1])), "{code:02x?}");
    assert_eq!(count(code, &[0x48, 0x89, 0xe5]), 0, "mov rbp, rsp: {code:02x?}");
    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("expected DWARF CFI, got {:?}", cf.unwind) };
    let ops = cfi_ops(cfi);
    // The CFA stays rsp + n, one step of 8 per push, each push saving
    // its register at the new CFA - n.
    assert!(ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)), "{ops:?}");
    let offs: Vec<u64> = ops.iter().filter(|(op, _)| *op == 0x0e).map(|(_, a)| a[0]).collect();
    let saves: Vec<u64> = ops.iter().filter(|(op, _)| op & 0xc0 == 0x80).map(|(_, a)| a[0] * 8).collect();
    assert!(saves.len() >= 2, "{ops:?}");
    assert_eq!(saves, (0..saves.len() as u64).map(|k| 16 + 8 * k).collect::<Vec<_>>(), "{ops:?}");
    assert_eq!(offs[..saves.len()], saves[..], "{ops:?}");
}

#[test]
fn darwin_leaf_keeps_its_frame_record() {
    let cf = compile(PRESSURE, "x86_64-apple-darwin");
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
    assert!(matches!(cf.unwind, UnwindInfo::CompactUnwind(_) | UnwindInfo::CompactUnwindAt { .. }), "{:?}", cf.unwind);
}

#[test]
fn elf_function_with_a_call_keeps_its_frame_record() {
    let ir = r#"
decl @g(i64) -> i64 import
func @f(i64) -> i64 export {
block0(a: i64):
  r = call @g(a)
  s = iadd r, a
  return s
}
"#;
    let cf = compile(ir, LINUX);
    assert_eq!(cf.code[0], 0x55, "push rbp: {:02x?}", cf.code);
}

/// `ctz` of an `i16` that the branch into its block tested for zero.
const CTZ16_TESTED: &str = r#"
func @low(i16) -> i64 export {
block0(m: i16):
  z = iconst.i16 0
  c = icmp ne m, z
  brif c, block1, block2
block1:
  t = ctz.i16 m
  r = uext.i64 t
  return r
block2:
  k = iconst.i64 99
  return k
}
"#;

const CTZ16: &str = r#"
func @low(i16) -> i64 export {
block0(m: i16):
  t = ctz.i16 m
  r = uext.i64 t
  return r
}
"#;

#[test]
fn narrow_ctz_of_a_tested_value_is_a_plain_bit_scan() {
    // `or r32, 0x10000` stops the scan of a zero `i16` at 16; a value the
    // branch proved nonzero needs no stop: its lowest set bit is among
    // its 16 bits whatever the register holds above them.
    let stop = [0x00, 0x00, 0x01, 0x00];
    let tested = compile(CTZ16_TESTED, LINUX);
    assert_eq!(count(&tested.code, &stop), 0, "{:02x?}", tested.code);
    assert_eq!(count(&tested.code, &[0x0f, 0xbc]), 1, "bsf: {:02x?}", tested.code);
    let any = compile(CTZ16, LINUX);
    assert_eq!(count(&any.code, &stop), 1, "{:02x?}", any.code);
    // No `cmov` fix-up for a zero input either way.
    for cf in [&tested, &any] {
        assert_eq!(count(&cf.code, &[0x0f, 0x44]) + count(&cf.code, &[0x0f, 0x45]), 0, "cmov: {:02x?}", cf.code);
    }
}

#[test]
fn loop_is_entered_through_a_copy_of_its_test() {
    // `while i < n`: the entry runs a copy of the test at the bottom of
    // the loop and falls into the body; no jump to the test.
    let ir = r#"
func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, seed)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  k = iconst.i64 3
  t = imul i, k
  acc1 = bxor acc, t
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, acc1)
block3:
  return acc
}
"#;
    let cf = compile(ir, LINUX);
    let code = &cf.code;
    // cmp of i with n, twice: rex.w 39/3b with a register-direct ModRM.
    let cmps = code.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && matches!(w[1], 0x39 | 0x3b) && w[2] >= 0xc0).count();
    assert_eq!(cmps, 2, "{code:02x?}");
    // The first branch is a forward jcc past the loop, not a jmp.
    let first = code.iter().position(|&b| matches!(b, 0x70..=0x7f | 0xeb | 0xe9) || b == 0x0f).unwrap();
    let jcc = matches!(code[first], 0x70..=0x7f) || (code[first] == 0x0f && (0x80..=0x8f).contains(&code[first + 1]));
    assert!(jcc, "first branch at {first}: {code:02x?}");
}
