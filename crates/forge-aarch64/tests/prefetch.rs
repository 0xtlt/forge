//! Data and instruction cache hints consume the address and produce no value.

use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

#[test]
fn prefetch_encodes_the_hint_and_address_on_both_platforms() {
    let source = "
decl @__forge_a64_prefetch(i64, i32, i32, i32) import
func @hints(i64, i64) export {
block0(v0: i64, v1: i64):
  v2 = iconst.i32 0
  v3 = iconst.i32 1
  v4 = iconst.i32 2
  v5 = iconst.i32 3
  call @__forge_a64_prefetch(v0, v2, v5, v3)
  v6 = iconst.i64 64
  v7 = iadd v0, v6
  call @__forge_a64_prefetch(v7, v2, v4, v3)
  v8 = iadd v0, v1
  call @__forge_a64_prefetch(v8, v2, v3, v3)
  call @__forge_a64_prefetch(v0, v3, v2, v3)
  call @__forge_a64_prefetch(v0, v2, v5, v2)
  return
}
";
    let m = parse_module(source).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in ["arm64-apple-macosx14.0.0", "aarch64-unknown-linux-gnu"] {
        let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
        let compiled = isa
            .compile_function(&m.decls, f, &mut CodegenContext::default())
            .unwrap();
        let hints: Vec<_> = compiled
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .filter(|&w| w & 0xfec0_0000 == 0xf880_0000)
            .collect();
        assert_eq!(
            hints.iter().map(|&w| w & 31).collect::<Vec<_>>(),
            [0, 2, 4, 17, 8]
        );
        assert_eq!(hints[1] & !0x3ff, 0xf980_2000);
        assert_eq!(hints[2] & 0xffe0_fc00, 0xf8a0_6800);
        assert!(compiled.relocs.is_empty());
    }
}

#[test]
fn an_inline_hint_does_not_pin_a_multiplier_in_the_loop() {
    let source = "
decl @__forge_a64_prefetch(i64, i32, i32, i32) import
func @walk(i64, i32) -> i32 export {
block0(start: i64, n: i32):
  zero = iconst.i32 0
  jump block1(start, n, zero)
block1(ptr: i64, count: i32, sum: i32):
  one = iconst.i32 1
  three = iconst.i32 3
  call @__forge_a64_prefetch(ptr, zero, three, one)
  value = load.i32 ptr
  multiplier = iconst.i32 305419897
  part = imul value, multiplier
  next = iadd part, sum
  stride = iconst.i64 4
  address = iadd ptr, stride
  left = isub count, one
  brif left, block1(address, left, next), block2
block2:
  return next
}
";
    let m = parse_module(source).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in ["arm64-apple-macosx14.0.0", "aarch64-unknown-linux-gnu"] {
        let isa = forge_aarch64::isa(Triple::parse(triple).unwrap());
        let compiled = isa
            .compile_function(&m.decls, f, &mut CodegenContext::default())
            .unwrap();
        let code: Vec<_> = compiled
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        let start = code
            .iter()
            .enumerate()
            .find_map(|(idx, &w)| {
                if w & 0x7e00_0000 != 0x3400_0000 && w & 0xff00_0010 != 0x5400_0000 {
                    return None;
                }
                let delta = (w as i32) << 8 >> 13;
                (delta < 0).then(|| (idx as i32 + delta) as usize)
            })
            .expect("loop backedge");
        // A 32-bit literal load or the upper half of MOVZ/MOVK.
        let materializes =
            |&w: &u32| w & 0xff00_0000 == 0x1800_0000 || w & 0xff80_0000 == 0x7280_0000;
        assert!(code[..start].iter().any(materializes), "{code:08x?}");
        assert!(!code[start..].iter().any(materializes), "{code:08x?}");
    }
}
