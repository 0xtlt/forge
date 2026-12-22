//! Loop header alignment with a profile: the padding before a header that
//! the code before it falls into runs on every entry, so it is left out
//! when that code runs more than a fifth as often as the header.

use forge_codegen::{CompiledFunction, Triple};

// 0: i = 0, acc = x * 12345    1: do { acc = acc * 3 + i; i++ } while (i < n)    2: return acc
const FALLS_IN: &str = "func @f(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n z = iconst.i64 0\n k = iconst.i64 12345\n x2 = imul x, k\n jump block1(z, x2)\n\
    block1(i: i64, acc: i64):\n three = iconst.i64 3\n m = imul acc, three\n nacc = iadd m, i\n one = iconst.i64 1\n i2 = iadd i, one\n c = icmp ult i2, n\n brif c, block1(i2, nacc), block2\n\
    block2:\n return nacc\n}\n";

// The same loop (block 2), where block 0 branches over block 1 to it and
// block 1, laid out before it, falls into it.
const JUMPED_TO: &str = "func @f(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n z = iconst.i64 0\n k = iconst.i64 12345\n c0 = icmp eq x, z\n brif c0, block1, block2(z, x)\n\
    block1:\n x2 = imul n, k\n jump block2(z, x2)\n\
    block2(i: i64, acc: i64):\n three = iconst.i64 3\n m = imul acc, three\n nacc = iadd m, i\n one = iconst.i64 1\n i2 = iadd i, one\n c = icmp ult i2, n\n brif c, block2(i2, nacc), block3\n\
    block3:\n return nacc\n}\n";

fn compile(ir: &str, counts: Option<&[u64]>) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let mut body = body.clone();
    body.emit_order = body.layout.clone();
    if let Some(counts) = counts {
        body.pgo_entry_count = Some(counts[0]);
        body.pgo_block_counts = counts.to_vec();
    }
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, &body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// The code of `f` without any multi-byte NOP.
fn unpadded(code: &[u8]) -> bool {
    !code.windows(2).any(|w| w == [0x0f, 0x1f])
}

#[test]
fn a_hot_fall_through_entry_leaves_the_header_unpadded() {
    let plain = compile(FALLS_IN, None);
    assert!(!unpadded(&plain.code), "{:02x?}", plain.code);
    // Two trips a visit: no padding, and nothing else changes.
    let hot = compile(FALLS_IN, Some(&[1000, 2000, 1000]));
    assert!(unpadded(&hot.code), "{:02x?}", hot.code);
    assert_eq!(hot.code, compile(FALLS_IN, Some(&[1000, 2000, 1000])).code);
    // Ten trips a visit, or a count the profile does not know: padded as
    // without a profile.
    for counts in [[1000, 10_000, 1000], [u64::MAX, 2000, 1000], [1000, u64::MAX, 1000]] {
        assert_eq!(compile(FALLS_IN, Some(&counts)).code, plain.code, "{counts:?}");
    }
}

#[test]
fn the_count_is_the_one_of_the_block_laid_out_before_the_header() {
    let plain = compile(JUMPED_TO, None);
    assert!(!unpadded(&plain.code), "{:02x?}", plain.code);
    // Block 0 enters the loop often, but by a jump; block 1 falls in.
    let cold_fall_in = compile(JUMPED_TO, Some(&[1000, 1, 2000, 1000]));
    assert_eq!(cold_fall_in.code, plain.code);
    let hot_fall_in = compile(JUMPED_TO, Some(&[1000, 999, 2000, 1000]));
    assert!(unpadded(&hot_fall_in.code), "{:02x?}", hot_fall_in.code);
}
