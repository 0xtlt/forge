//! 128-bit arithmetic in loops: the carry goes from `add` to `adc` in the
//! flags when the sum feeds the back edge, and with BMI2 an unsigned product
//! is a `mulx` (`src/lower/ops.rs`, `add_with_carry` and `mul_both_words`).
//! The code, and what it computes where x86-64 programs run.

#[path = "common/run.rs"]
mod run;

use forge_codegen::{CompiledFunction, Triple};
use run::run;

/// `body` as the function of two words `f`, with `attrs`.
fn compile_with(attrs: &str, size: forge_ir::OptSize, body: &str) -> CompiledFunction {
    let ir = format!("func @f(i64, i64) -> i64 export{attrs} {{\n{body}\n}}\n");
    let mut module = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    module.bodies.iter_mut().flatten().next().unwrap().opt_size = size;
    let body = module.body(module.decls.func_by_name("f").unwrap()).unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

fn compile(body: &str) -> CompiledFunction {
    compile_with("", forge_ir::OptSize::None, body)
}

const BMI2: &str = " target_features \"bmi2\"";

/// Whether `mulx` can run here.
fn host_has_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    let has = std::arch::is_x86_feature_detected!("bmi2");
    #[cfg(not(target_arch = "x86_64"))]
    let has = false;
    has
}

/// `setb r8`: `0F 92 /0`, register form.
fn setbs(f: &CompiledFunction) -> usize {
    f.code.windows(3).filter(|w| w[0] == 0x0f && w[1] == 0x92 && w[2] >= 0xc0).count()
}

/// `mulx`: a three-byte VEX prefix of map 0F38 with F2, then `F6`.
fn mulxs(f: &CompiledFunction) -> usize {
    f.code.windows(4).filter(|w| w[0] == 0xc4 && w[1] & 0x1f == 2 && w[2] & 7 == 3 && w[3] == 0xf6).count()
}

const WORDS: [u64; 9] = [0, 1, 2, 0x7fff_ffff, 0xffff_ffff, 1 << 63, (1 << 63) - 1, u64::MAX - 1, u64::MAX];

fn cases(f: impl Fn(u64, u64) -> u64) -> Vec<(u64, u64, u64)> {
    WORDS.iter().flat_map(|&a| WORDS.map(|b| (a, b, f(a, b)))).collect()
}

/// Both words of `x` in one.
fn mix(x: u128) -> u64 {
    x as u64 ^ ((x >> 64) as u64).rotate_left(7)
}

const MIX: &str = "  n64 = iconst.i128 64\n  s = ushr r, n64\n  h = trunc.i64 s\n  l = trunc.i64 r\n  \
                   n7 = iconst.i64 7\n  t = rotl h, n7\n  z = bxor l, t\n  return z";

/// Five turns of `acc = acc op x`, `x` a 128-bit word in memory with the
/// halves `a` and `b`. `turn` computes `next` from `acc` and `p`.
fn accumulate(turn: &str) -> String {
    format!(
        "  ss0 = slot 32 align 16\nblock0(a: i64, b: i64):\n  p = stack_addr ss0\n  store a, p\n  store b, p+8\n  store b, p+16\n  store a, p+24\n  \
         n0 = iconst.i64 5\n  one = iconst.i64 1\n  x0 = uext.i128 b\n  jump block1(n0, x0)\n\
         block1(n: i64, acc: i128):\n{turn}\n  m = isub n, one\n  brif m, block2, block3\n\
         block2:\n  jump block1(m, next)\nblock3:\n  r = iadd next, acc\n{MIX}"
    )
}

#[test]
fn a_loop_carried_sum_keeps_its_carry_in_the_flags() {
    let fold = |op: fn(u128, u128) -> u128| {
        cases(move |a, b| {
            let x = u128::from(b) << 64 | u128::from(a);
            let (mut acc, mut prev) = (u128::from(b), 0);
            for _ in 0..5 {
                prev = acc;
                acc = op(acc, x);
            }
            mix(acc.wrapping_add(prev))
        })
    };
    let mut funcs = Vec::new();
    for (turn, op) in [
        ("  x = load.i128 p\n  next = iadd acc, x", u128::wrapping_add as fn(u128, u128) -> u128),
        ("  x = load.i128 p\n  next = iadd x, acc", u128::wrapping_add),
        ("  x = load.i128 p\n  next = isub acc, x", u128::wrapping_sub),
        // The loaded value is the left operand: no memory form.
        ("  x = load.i128 p\n  next = isub x, acc", |acc, x| x.wrapping_sub(acc)),
    ] {
        let f = compile(&accumulate(turn));
        assert_eq!(setbs(&f), 0, "{turn}: {:02x?}", f.code);
        funcs.push((f, fold(op)));
    }
    // The single-block loop of the accumulator: the sum and the count are
    // arguments of the jump the addition is sunk into, on either side.
    for (params, args) in [("n: i64, acc: i128", "m, next"), ("acc: i128, n: i64", "next, m")] {
        let first = if params.starts_with('n') { "n0, x0" } else { "x0, n0" };
        let f = compile(&format!(
            "  ss0 = slot 32 align 16\nblock0(a: i64, b: i64):\n  p = stack_addr ss0\n  store a, p\n  store b, p+8\n  \
             n0 = iconst.i64 5\n  zero = iconst.i64 0\n  x0 = uext.i128 b\n  jump block1({first})\n\
             block1({params}):\n  done = icmp eq n, zero\n  brif done, block3, block2\n\
             block2:\n  x = load.i128 p\n  next = iadd acc, x\n  one = iconst.i64 1\n  m = isub n, one\n  jump block1({args})\n\
             block3:\n  r = iadd acc, x0\n{MIX}"
        ));
        assert_eq!(setbs(&f), 0, "{args}: {:02x?}", f.code);
        let want = cases(|a, b| {
            let x = u128::from(b) << 64 | u128::from(a);
            mix((0..5).fold(u128::from(b), |acc, _| acc.wrapping_add(x)).wrapping_add(u128::from(b)))
        });
        funcs.push((f, want));
    }
    run("carry-loop", &funcs);
}

#[test]
fn mixed_carry_operations_preserve_the_low_opcode_and_operand_order() {
    let mut funcs = Vec::new();
    for (args, add_borrow) in [
        ("a, loaded", cases(|a, b| 7 + u64::from(a < b))),
        ("loaded, a", cases(|a, b| 7 + u64::from(b < a))),
    ] {
        let compile_pair = |low, high| {
            let f = compile(&format!(
                "  ss0 = slot 8 align 8
block0(a: i64, b: i64):
  p = stack_addr ss0
  store b, p
  counter = iconst.i64 7
  loaded = load.i64 p
  lo, flag = {low} {args}
  c = uext.i64 flag
  r = {high} counter, c
  return r"
            ));
            assert_eq!(setbs(&f), 0, "{low} {args}: {:02x?}", f.code);
            f
        };
        let sub_carry = cases(|a, b| 7 - u64::from(a.overflowing_add(b).1));
        funcs.push((compile_pair("usub_overflow", "iadd"), add_borrow));
        funcs.push((compile_pair("uadd_overflow", "isub"), sub_carry));
    }
    run("mixed-carry", &funcs);
}

#[test]
fn a_low_word_read_before_the_carry_stays_defined_first() {
    // Another argument of the jump, computed before the sum's high word or
    // after it, reads the low word.
    let mut funcs = Vec::new();
    for (params, first, args) in [("acc: i128, k: i64", "x0, b", "next, w"), ("k: i64, acc: i128", "b, x0", "w, next")] {
        let f = compile(&format!(
            "block0(a: i64, b: i64):\n  x0 = uext.i128 a\n  y = sext.i128 b\n  n0 = iconst.i64 3\n  zero = iconst.i64 0\n  jump block1({first}, n0)\n\
             block1({params}, n: i64):\n  done = icmp eq n, zero\n  brif done, block3, block2\n\
             block2:\n  next = iadd acc, y\n  lo = trunc.i64 next\n  w = bxor lo, k\n  one = iconst.i64 1\n  m = isub n, one\n  jump block1({args}, m)\n\
             block3:\n  e = uext.i128 k\n  r = bxor acc, e\n{MIX}"
        ));
        let want = cases(|a, b| {
            let (mut acc, mut k) = (u128::from(a), b);
            for _ in 0..3 {
                acc = acc.wrapping_add(b as i64 as i128 as u128);
                k ^= acc as u64;
            }
            mix(acc ^ u128::from(k))
        });
        funcs.push((f, want));
    }
    // A store between the load and the addition: the load stays before it.
    let f = compile(&format!(
        "  ss0 = slot 16 align 16\nblock0(a: i64, b: i64):\n  p = stack_addr ss0\n  store a, p\n  store b, p+8\n  x = load.i128 p\n  \
         store b, p\n  store a, p+8\n  y = load.i128 p\n  k = uext.i128 a\n  u = iadd x, k\n  v = iadd y, k\n  r = isub u, v\n{MIX}"
    ));
    funcs.push((f, cases(|a, b| {
        let pair = |lo: u64, hi: u64| u128::from(hi) << 64 | u128::from(lo);
        mix(pair(a, b).wrapping_sub(pair(b, a)))
    })));
    run("carry-order", &funcs);
}

/// `sum(x[i] * y[i])` of products that are alive together, from memory and
/// from registers, and a square.
const PRODUCTS: &str = "  ss0 = slot 16 align 16\nblock0(a: i64, b: i64):\n  p = stack_addr ss0\n  store b, p\n  store a, p+8\n  \
                        m0 = load.i64 p\n  m1 = load.i64 p+8\n  c = iconst.i64 -7\n  na = bxor a, c\n  nb = bxor b, c\n  \
                        wa = uext.i128 a\n  wb = uext.i128 b\n  w0 = uext.i128 m0\n  w1 = uext.i128 m1\n  wna = uext.i128 na\n  wnb = uext.i128 nb\n  \
                        p0 = imul wa, w0\n  p1 = imul w1, wnb\n  p2 = imul wna, wnb\n  p3 = imul wb, wb\n  \
                        s0 = iadd p0, p1\n  s1 = iadd p2, p3\n  s2 = bxor s0, p2\n  s3 = iadd s1, p1\n  r = iadd s2, s3\n";

fn products(a: u64, b: u64) -> u64 {
    let wide = |x: u64, y: u64| u128::from(x) * u128::from(y);
    let (na, nb) = (a ^ -7i64 as u64, b ^ -7i64 as u64);
    let (p0, p1, p2, p3) = (wide(a, b), wide(a, nb), wide(na, nb), wide(b, b));
    mix((p0.wrapping_add(p1) ^ p2).wrapping_add(p2.wrapping_add(p3).wrapping_add(p1)))
}

#[test]
fn unsigned_products_are_mulx_with_bmi2_only() {
    let body = format!("{PRODUCTS}{MIX}");
    let wide = compile_with(BMI2, forge_ir::OptSize::None, &body);
    assert_eq!(mulxs(&wide), 4, "{:02x?}", wide.code);
    // The caller's processor may not have the instruction.
    let baseline = compile(&body);
    assert_eq!(mulxs(&baseline), 0, "{:02x?}", baseline.code);
    let avx2 = compile_with(" target_features \"avx2\"", forge_ir::OptSize::None, &body);
    assert_eq!(mulxs(&avx2), 0, "{:02x?}", avx2.code);
    // `mul` is shorter.
    for size in [forge_ir::OptSize::Size, forge_ir::OptSize::MinSize] {
        assert_eq!(mulxs(&compile_with(BMI2, size, &body)), 0, "{size:?}");
    }
    // `mulx` is unsigned.
    let signed = body.replace("uext.i128", "sext.i128");
    assert_eq!(mulxs(&compile_with(BMI2, forge_ir::OptSize::None, &signed)), 0);

    let mut funcs = vec![(baseline, cases(products))];
    let narrow = "block0(a: i64, b: i64):\n  x = trunc.i32 a\n  y = trunc.i32 b\n  l = imul x, y\n  h = umulhi x, y\n  \
                  wl = uext.i64 l\n  wh = uext.i64 h\n  n = iconst.i64 32\n  s = ishl wh, n\n  r = bor s, wl\n  return r";
    let f = compile_with(BMI2, forge_ir::OptSize::None, narrow);
    assert_eq!(mulxs(&f), 1, "{:02x?}", f.code);
    if host_has_bmi2() {
        funcs.push((wide, cases(products)));
        funcs.push((f, cases(|a, b| u64::from(a as u32) * u64::from(b as u32))));
    }
    run("wide-products", &funcs);
}
