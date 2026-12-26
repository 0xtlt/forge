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

#[test]
fn shared_wide_base_loads_and_stores_at_expected_addresses() {
    // Use an ordinary allocated buffer rather than requesting a mapping at a
    // fixed virtual address. The caller rebases its aligned pointer into an
    // index; the JIT reconstructs the actual address using wrapping arithmetic.
    // Four exact base constants in separate blocks trigger sharing. Exercise
    // local scaled indices, a hoisted index, and nonzero displacements.
    let ir = r#"func @f(i64, i64) -> i64 export {
block0(i: i64, v: i64):
  three = iconst.i64 3
  x = ishl i, three
  jump block1
block1:
  base1 = iconst.i64 70373039144960
  x1 = ishl i, three
  p1 = iadd base1, x1
  a = load.i64 p1
  s1 = bxor a, v
  jump block2(s1)
block2(s2: i64):
  base2 = iconst.i64 70373039144960
  p2 = iadd base2, x
  store s2, p2-8
  jump block3(s2)
block3(s3: i64):
  base3 = iconst.i64 70373039144960
  p3 = iadd base3, x
  b = load.i64 p3+16
  s4 = bxor s3, b
  jump block4(s4)
block4(s5: i64):
  base4 = iconst.i64 70373039144960
  x4 = ishl i, three
  p4 = iadd base4, x4
  store s5, p4
  jump block5
block5:
  base5 = iconst.i64 70373039144952
  p5 = iadd base5, x
  r = load.i64 p5
  return r
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"] {
        let cf = forge_aarch64::isa(forge_codegen::Triple::parse(triple).unwrap())
            .compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default())
            .unwrap();
        assert!(cf.relocs.is_empty());
        let code: Vec<u32> = cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        // Verify the optimization actually fires, not just that a fallback
        // implementation produces correct load and store results.
        let base_movs = code.iter().filter(|&&w| w & !31 == 0xd2c8_0020).count();
        assert_eq!(base_movs, 1, "{triple}: {code:08x?}");
        let shared_reg = code.iter().find(|&&w| w & !31 == 0xd2c8_0020).unwrap() & 31;
        let uses_base = |w: u32, op: u32| w & 0xffe0_fc00 == op && (w >> 5) & 31 == shared_reg;
        assert!(code.iter().any(|&w| uses_base(w, 0xf860_7800)), "{triple}: {code:08x?}");
        assert!(code.iter().any(|&w| uses_base(w, 0xf820_7800)), "{triple}: {code:08x?}");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if triple == "aarch64-apple-darwin" {
            let jit = common::guards::Jit::new(&code);
            let base = 70373039144960u64;
            for center in 1..6 {
                for v in [0u64, 1, 0x1234_5678_9abc_def0, u64::MAX] {
                    let mut buffer = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];
                    let mut want = buffer;
                    want[center - 1] = buffer[center] ^ v;
                    want[center] = want[center - 1] ^ buffer[center + 2];
                    let addr = buffer.as_mut_ptr().wrapping_add(center) as u64;
                    let i = addr.wrapping_sub(base) >> 3;
                    assert_eq!(jit.call([i, v, 0, 0]), want[center - 1], "center={center} v={v:#x}");
                    assert_eq!(buffer, want, "center={center} v={v:#x}");
                }
            }
        }
    }
}

#[test]
fn shared_wide_constant_trunc_alias_is_defined_inside_call_free_loop() {
    // 0x0001_0001_0001_0001 is a single logical-immediate materialization;
    // its low word is also nonzero and cheap. Four distinct hot blocks make
    // the wide value eligible for sharing, while the preheader truncation
    // is used as a stored value inside a loop that cannot rematerialize it.
    let ir = r#"func @f(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  b0 = iconst.i64 281479271743489
  low = trunc.i32 b0
  a0 = iadd n, b0
  one = iconst.i64 1
  jump block1(a0)
block1(a: i64):
  b1 = iconst.i64 281479271743489
  a1 = iadd a, b1
  jump block2(a1)
block2(b: i64):
  b2 = iconst.i64 281479271743489
  a2 = iadd b, b2
  jump block3(a2)
block3(c: i64):
  b3 = iconst.i64 281479271743489
  a3 = iadd c, b3
  jump block4(n, a3)
block4(k: i64, acc: i64):
  store low, p
  next = isub k, one
  brif next, block4(next, acc), block5(acc)
block5(result: i64):
  return result
}
"#;
    let m = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let cf = forge_aarch64::isa(forge_codegen::Triple::parse(triple).unwrap())
            .compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default())
            .unwrap();
        assert!(cf.relocs.is_empty());
        let code: Vec<u32> = cf
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        // The fix must retain sharing, not merely fall back to rematerializing
        // each wide constant. Ignore only the allocated destination register.
        let mut wide_encoding = Vec::new();
        forge_aarch64::encode::materialize_const(
            0,
            281479271743489,
            forge_aarch64::inst::Size::X,
            |w| wide_encoding.push(w),
        );
        assert_eq!(wide_encoding.len(), 1);
        assert_eq!(
            code.iter().filter(|&&w| w & !31 == wide_encoding[0]).count(),
            1,
            "{triple}: {code:08x?}"
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if triple == "aarch64-apple-darwin" {
            let jit = common::guards::Jit::new(&code);
            for n in [1u64, 2, 7, 31] {
                let mut buf = [0x12345678u32, 0xdeadbeef, 0x87654321];
                let result = jit.call([buf.as_mut_ptr().wrapping_add(1) as u64, n, 0, 0]);
                assert_eq!(result, n.wrapping_add(281479271743489u64.wrapping_mul(4)));
                assert_eq!(buf, [0x12345678, 0x00010001, 0x87654321]);
            }
        }
    }
}
