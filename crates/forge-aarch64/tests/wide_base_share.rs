//! Native execution of constants shared across blocks.

mod common;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn shared_wide_constant_is_correct_on_arm64() {
    let ir = r#"func @f(i64, i64) -> i64 export {
block0(x: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero)
block1(acc1: i64):
  base = iconst.i64 70373039144960
  s1 = iadd acc1, base
  jump block2(s1)
block2(acc2: i64):
  base2 = iconst.i64 70373039144960
  s2 = iadd acc2, base2
  brif n, block3(s2), block5(s2)
block3(acc3: i64):
  base3 = iconst.i64 70373039144960
  s3 = iadd acc3, base3
  jump block4(s3)
block4(acc4: i64):
  base4 = iconst.i64 70373039144960
  s4 = iadd acc4, base4
  jump block5(s4)
block5(acc5: i64):
  s5 = iadd acc5, x
  s6 = iadd s5, one
  return s6
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let cf = forge_aarch64::isa(forge_codegen::Triple::parse("aarch64-apple-darwin").unwrap())
        .compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default())
        .unwrap();
    let code: Vec<u32> = cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let base = 70373039144960u64;
    let jit = common::guards::Jit::new(&code);
    for (x, n) in [(0u64, 0u64), (7, 1), (u64::MAX, 1), (0x8000_0000_0000_0000, 0)] {
        let count = if n == 0 { 2 } else { 4 };
        let want = base.wrapping_mul(count).wrapping_add(x).wrapping_add(1);
        assert_eq!(jit.call([x, n, 0, 0]), want, "x={x:#x} n={n}");
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn shared_wide_constant_add_sub_offsets_are_correct_on_arm64() {
    let ir = r#"func @f(i64) -> i64 export {
block0(x: i64):
  jump block1(x)
block1(acc1: i64):
  b1 = iconst.i64 70373039144960
  s1 = iadd acc1, b1
  jump block2(s1)
block2(acc2: i64):
  b2 = iconst.i64 70373039144960
  s2 = isub acc2, b2
  jump block3(s2)
block3(acc3: i64):
  b3 = iconst.i64 70373039144960
  s3 = iadd acc3, b3
  jump block4(s3)
block4(acc4: i64):
  b4 = iconst.i64 70373039144960
  s4 = isub acc4, b4
  jump block5(s4)
block5(acc5: i64):
  b5 = iconst.i64 70373039145008
  s5 = iadd acc5, b5
  jump block6(s5)
block6(acc6: i64):
  b6 = iconst.i64 70373039144952
  s6 = iadd acc6, b6
  jump block7(s6)
block7(acc7: i64):
  b7 = iconst.i64 70373039145016
  s7 = isub acc7, b7
  return s7
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let cf = forge_aarch64::isa(forge_codegen::Triple::parse("aarch64-apple-darwin").unwrap())
        .compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default())
        .unwrap();
    let code: Vec<u32> = cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let jit = common::guards::Jit::new(&code);
    let base = 70373039144960u64;
    for x in [0u64, 1, 0x1234_5678_9abc_def0, u64::MAX, 0x8000_0000_0000_0000] {
        // x + b - b + b + (b + 48) - b + (b - 8) - (b + 56) = x + b - 16.
        let want = x.wrapping_add(base).wrapping_sub(16);
        assert_eq!(jit.call([x, 0, 0, 0]), want, "x={x:#x}");
    }
}
