//! Narrow integer bit operations, including dirty upper register bits.

mod common;

fn compile(triple: &str, src: &str) -> Vec<u32> {
    let m = forge_ir::parse::parse_module(src).unwrap();
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let cf = forge_aarch64::isa(forge_codegen::Triple::parse(triple).unwrap())
        .compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default())
        .unwrap();
    assert!(cf.relocs.is_empty());
    cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

const TARGETS: [&str; 3] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "aarch64-pc-windows-msvc"];

fn source(name: &str, bits: u32) -> String {
    match name {
        "rotl" | "rotr" | "ushr" => format!("func @f(i{bits}, i{bits}) -> i64 export {{\nblock0(x: i{bits}, n: i{bits}):\n  r = {name} x, n\n  z = uext.i64 r\n  return z\n}}"),
        "bswap" => "func @f(i64) -> i64 export {\nblock0(p: i64):\n  x = load.i16 p\n  r = bswap.i16 x\n  z = uext.i64 r\n  return z\n}".to_owned(),
        _ => format!("func @f(i{bits}) -> i64 export {{\nblock0(x: i{bits}):\n  r = {name}.i{bits} x\n  z = uext.i64 r\n  return z\n}}"),
    }
}

fn assert_limit(op: &str, bits: u32, limit: usize) {
    let ir = source(op, bits);
    for triple in TARGETS {
        let code = compile(triple, &ir);
        assert!(code.len() <= limit, "{op}{bits} {triple}: {code:08x?}");
    }
}

#[test]
fn narrow_variable_rotates_use_a_repeated_value() {
    assert_limit("rotl", 8, 5);
    assert_limit("rotl", 16, 5);
    assert_limit("rotr", 8, 5);
    assert_limit("rotr", 16, 4);
}

#[test]
fn narrow_counts_are_already_zero_extended() {
    for bits in [8, 16] {
        assert_limit("clz", bits, 4);
        assert_limit("ctz", bits, 4);
    }
    assert_limit("popcnt", 16, 6);
}

#[test]
fn byte_population_count_needs_no_horizontal_reduction() {
    for triple in TARGETS {
        let byte = compile(triple, &source("popcnt", 8));
        let word = compile(triple, &source("popcnt", 16));
        let addv = |&w: &u32| w & 0xffff_fc00 == 0x0e31_b800;
        assert!(!byte.iter().any(addv), "{triple}: {byte:08x?}");
        assert!(word.iter().any(addv), "{triple}: {word:08x?}");
        assert!(byte.len() <= 5, "{triple}: {byte:08x?}");
    }
}

#[test]
fn narrow_logical_shift_and_clean_byte_swap_need_no_result_mask() {
    assert_limit("ushr", 8, 4);
    assert_limit("ushr", 16, 4);
    assert_limit("bswap", 16, 3);
}

const RAW_SWAP: &str = "func @f(i16) -> i64 export {\nblock0(x: i16):\n  r = bswap.i16 x\n  z = uext.i64 r\n  return z\n}";

fn constant_rotate(op: &str, bits: u32, count: u32) -> String {
    format!("func @f(i{bits}) -> i64 export {{\nblock0(x: i{bits}):\n  n = iconst.i{bits} {count}\n  r = {op} x, n\n  z = uext.i64 r\n  return z\n}}")
}

#[test]
fn dirty_raw_swap_and_constant_rotates_keep_their_result_mask() {
    for triple in TARGETS {
        let raw = compile(triple, RAW_SWAP);
        // REV16 preserves the dirty upper halfword of an unextended input.
        // The raw input must still have its upper bits cleared on return.
        assert!(raw.iter().any(|&w| w & 0xffff_fc00 == 0x5300_3c00), "{triple}: {raw:08x?}");
        for bits in [8, 16] {
            for op in ["rotl", "rotr"] {
                for n in [0, 1, bits - 1, bits, bits + 1] {
                    let code = compile(triple, &constant_rotate(op, bits, n));
                    assert!(!code.iter().any(|&w| w & 0xffe0_fc00 == 0x1ac0_2c00), "{triple}: {code:08x?}");
                    if n % bits == 0 {
                        // Constant zero is a register move, not the new
                        // zero-extending variable rotate path.
                        let mask = if bits == 8 { 0x5300_1c00 } else { 0x5300_3c00 };
                        assert!(code.iter().any(|&w| w & 0xffff_fc00 == mask), "{triple}: {code:08x?}");
                    }
                }
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn narrow_scalar_bits_match_rust_on_native_arm64() {
    let triple = TARGETS[0];
    for bits in [8, 16] {
        let mask = (1u64 << bits) - 1;
        let values = [0, 1, 2, 0x55, 0xaa, 0x1234, mask >> 1, (mask >> 1) + 1, mask];
        let counts = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 255, 256, 0xffff, u64::MAX];
        for op in ["rotl", "rotr", "ushr", "clz", "ctz", "popcnt", "bitrev"] {
            let code = compile(triple, &source(op, bits));
            let jit = common::guards::Jit::new(&code);
            for value in values {
                let value = value & mask;
                for count in counts {
                    let n = (count & (bits as u64 - 1)) as u32;
                    let want = match (bits, op) {
                        (8, "rotl") => u64::from((value as u8).rotate_left(n)),
                        (8, "rotr") => u64::from((value as u8).rotate_right(n)),
                        (16, "rotl") => u64::from((value as u16).rotate_left(n)),
                        (16, "rotr") => u64::from((value as u16).rotate_right(n)),
                        (_, "ushr") => value >> n,
                        (_, "clz") => u64::from(value.leading_zeros() - (64 - bits)),
                        (_, "ctz") => u64::from(value.trailing_zeros().min(bits)),
                        (_, "popcnt") => u64::from(value.count_ones()),
                        (_, "bitrev") => value.reverse_bits() >> (64 - bits),
                        _ => unreachable!(),
                    };
                    for dirty in [0, 0xdead_beef_1234_5678, !mask] {
                        let x = value | (dirty & !mask);
                        let n = (count & mask) | (dirty & !mask);
                        assert_eq!(jit.call([x, n, 0, 0]), want, "{op}{bits}: x={x:#x} n={n:#x}");
                    }
                }
            }
        }
        for op in ["rotl", "rotr"] {
            for n in [0, 1, bits - 1, bits, bits + 1] {
                let jit = common::guards::Jit::new(&compile(triple, &constant_rotate(op, bits, n)));
                for x in values {
                    let want = match (bits, op) {
                        (8, "rotl") => u64::from((x as u8).rotate_left(n)),
                        (8, "rotr") => u64::from((x as u8).rotate_right(n)),
                        (16, "rotl") => u64::from((x as u16).rotate_left(n)),
                        (16, "rotr") => u64::from((x as u16).rotate_right(n)),
                        _ => unreachable!(),
                    };
                    assert_eq!(jit.call([(x & mask) | !mask, 0, 0, 0]), want);
                }
            }
            // The repeated register's high bits are not the sign extension
            // of its narrow result; widening to signed must still extend.
            let ir = source(op, bits).replace("uext.i64", "sext.i64");
            let jit = common::guards::Jit::new(&compile(triple, &ir));
            for x in values {
                for n in counts {
                    let want = match (bits, op) {
                        (8, "rotl") => (x as u8).rotate_left(n as u32) as i8 as i64 as u64,
                        (8, "rotr") => (x as u8).rotate_right(n as u32) as i8 as i64 as u64,
                        (16, "rotl") => (x as u16).rotate_left(n as u32) as i16 as i64 as u64,
                        (16, "rotr") => (x as u16).rotate_right(n as u32) as i16 as i64 as u64,
                        _ => unreachable!(),
                    };
                    assert_eq!(jit.call([(x & mask) | !mask, (n & mask) | !mask, 0, 0]), want);
                }
            }
        }
    }
    let jit = common::guards::Jit::new(&compile(triple, &source("bswap", 16)));
    let raw = common::guards::Jit::new(&compile(triple, RAW_SWAP));
    let live_ir = "func @f(i16, i16) -> i64 export {\nblock0(x: i16, n: i16):\n  r = rotr x, n\n  z = uext.i64 r\n  a = uext.i64 x\n  s = iadd z, a\n  return s\n}";
    let live = common::guards::Jit::new(&compile(triple, live_ir));
    for x in [0u16, 1, 0x1234, 0x8000, u16::MAX] {
        assert_eq!(jit.call([&x as *const u16 as u64, 0, 0, 0]), u64::from(x.swap_bytes()));
        assert_eq!(raw.call([u64::from(x) | 0xffff_ffff_ffff_0000, 0, 0, 0]), u64::from(x.swap_bytes()));
        for n in [0, 1, 15, 16, 17, 31, 32, u16::MAX] {
            let want = u64::from(x.rotate_right(u32::from(n))) + u64::from(x);
            assert_eq!(live.call([u64::from(x) | 0xdead_beef_cafe_0000, u64::from(n), 0, 0]), want);
        }
    }
}
