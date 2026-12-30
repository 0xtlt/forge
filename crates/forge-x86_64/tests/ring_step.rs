//! `x >= c ? x - c : x` reads the borrow of its subtraction
//! (`src/lower/ops.rs`, `select_on_borrow`): the code, and what it computes
//! where x86-64 programs run.

#[path = "common/run.rs"]
mod run;

use std::collections::VecDeque;

use forge_codegen::{CompiledFunction, Triple};
use run::run;

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let body = module.body(module.decls.func_by_name("f").unwrap()).unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// The test of `x` against `c`, and the arms: the difference first where the
/// test holds for `x >= c`.
const STEPS: [(&str, &str); 4] = [("uge x, c", "d, x"), ("ule c, x", "d, x"), ("ult x, c", "x, d"), ("ugt c, x", "x, d")];

/// Values around `c`, around the sign and at both ends.
fn around(c: u64, max: u64) -> Vec<u64> {
    let sign = max / 2 + 1;
    let mut all = vec![0, 1, 2, c.wrapping_sub(1), c, c.wrapping_add(1), c.wrapping_mul(2), sign - 1, sign, sign + 1, max - 1, max];
    all.iter_mut().for_each(|x| *x &= max);
    all.sort_unstable();
    all.dedup();
    all
}

#[test]
fn four_orientations_take_no_compare() {
    let mut funcs = Vec::new();
    for (test, arms) in STEPS {
        for (ty, len, max) in [("i64", 11, u64::MAX), ("i32", 8, u64::from(u32::MAX))] {
            let f = compile(&format!(
                "func @f({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, c: {ty}):\n d = isub x, c\n ok = icmp {test}\n r = select ok, {arms}\n return r\n}}\n"
            ));
            // mov; sub; cmovb; ret
            assert_eq!(f.code.len(), len, "{ty} {test}: {:02x?}", f.code);
            let mut cases = Vec::new();
            for c in [0, 1, 2, 3, 7, 100, 1000, max / 3, max / 2, max / 2 + 1, max - 1, max] {
                for x in around(c, max) {
                    cases.push((x, c, if x >= c { x - c } else { x }));
                }
            }
            funcs.push((f, cases));
        }
    }
    run("ring-step", &funcs);
}

#[test]
fn a_constant_capacity_and_a_step_before_a_jump() {
    let mut funcs = Vec::new();
    for (test, arms) in STEPS {
        for (ty, max) in [("i64", u64::MAX), ("i32", u64::from(u32::MAX))] {
            for c in [1_i64, 100, 4095, i64::from(i32::MIN), -1] {
                // The step is an argument of a jump, next to its operands.
                let ir = format!(
                    "func @f({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, y: {ty}):\n c = iconst.{ty} {c}\n d = isub x, c\n ok = icmp {test}\n r = select ok, {arms}\n \
                     brif y, block1(r, x), block1(x, r)\nblock1(p: {ty}, q: {ty}):\n three = iconst.{ty} 3\n m = imul p, three\n s = iadd m, q\n return s\n}}\n"
                );
                let f = compile(&ir);
                let c = c as u64 & max;
                let mut cases = Vec::new();
                for x in around(c, max) {
                    let r = if x >= c { x - c } else { x };
                    cases.push((x, 1, r.wrapping_mul(3).wrapping_add(x) & max));
                    cases.push((x, 0, x.wrapping_mul(3).wrapping_add(r) & max));
                }
                funcs.push((f, cases));
            }
        }
    }
    run("ring-jump", &funcs);
}

/// A queue in `1 + a % 29` slots. Each of 200 turns puts a word in or takes
/// one out, as the bits of a generator started from `b` say.
fn queue(push: (&str, &str), pop: (&str, &str)) -> String {
    let test = |(t, arms): (&str, &str), x: &str, d: &str| {
        let name = |s: &str| {
            s.chars().fold(String::new(), |s, c| match c {
                'x' => s + x,
                'd' => s + d,
                'c' => s + "cap",
                c => s + c.encode_utf8(&mut [0; 4]),
            })
        };
        (name(t), name(arms))
    };
    let (push_test, push_arms) = test(push, "at", "back");
    let (pop_test, pop_arms) = test(pop, "next", "less");
    format!(
        "func @f(i64, i64) -> i64 export {{
  ss0 = slot 256 align 16
block0(a: i64, b: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  turns = iconst.i64 200
  most = iconst.i64 29
  shift = iconst.i64 33
  mul = iconst.i64 6364136223846793005
  add = iconst.i64 1442695040888963407
  rest = urem a, most
  cap = iadd rest, one
  ring = stack_addr ss0
  jump block1(zero, b, zero, zero, zero)
block1(turn: i64, seed: i64, head: i64, len: i64, sum: i64):
  more = icmp ult turn, turns
  brif more, block2, block8
block2:
  turn2 = iadd turn, one
  mixed = imul seed, mul
  seed2 = iadd mixed, add
  high = ushr seed2, shift
  take = band high, three
  brif take, block3, block5
block3:
  room = icmp ult len, cap
  brif room, block4, block5
block4:
  at = iadd head, len
  back = isub at, cap
  wraps = icmp {push_test}
  slot = select wraps, {push_arms}
  off = ishl slot, three
  to = iadd ring, off
  store seed2, to
  len2 = iadd len, one
  jump block1(turn2, seed2, head, len2, sum)
block5:
  brif len, block6, block7
block6:
  off2 = ishl head, three
  from = iadd ring, off2
  word = load.i64 from
  next = iadd head, one
  less = isub next, cap
  ends = icmp {pop_test}
  head2 = select ends, {pop_arms}
  len3 = isub len, one
  scaled = imul sum, three
  sum2 = iadd scaled, word
  jump block1(turn2, seed2, head2, len3, sum2)
block7:
  jump block1(turn2, seed2, head, len, sum)
block8:
  return sum
}}
"
    )
}

fn queue_model(a: u64, b: u64) -> u64 {
    let cap = 1 + a % 29;
    let (mut ring, mut seed, mut sum) = (VecDeque::new(), b, 0u64);
    for _ in 0..200 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        if seed >> 33 & 3 != 0 && (ring.len() as u64) < cap {
            ring.push_back(seed);
        } else if let Some(word) = ring.pop_front() {
            sum = sum.wrapping_mul(3).wrapping_add(word);
        }
    }
    sum
}

#[test]
fn a_queue_of_any_capacity_goes_round() {
    let mut funcs = Vec::new();
    for push in STEPS {
        for pop in STEPS {
            let f = compile(&queue(push, pop));
            let cases = (0..29).flat_map(|a| [0, 1, a * 77, u64::MAX].map(|b| (a, b, queue_model(a, b)))).collect();
            funcs.push((f, cases));
        }
    }
    run("ring-queue", &funcs);
}
