//! A word read in one block and written in the next, through two scaled
//! addresses (`src/store_addr.rs`), run where x86-64 programs run.

#[path = "common/run.rs"]
mod run;

use forge_codegen::{CompiledFunction, FramePointers, TlsOptions, Triple};
use run::run;

fn compile(ir: &str) -> CompiledFunction {
    compile_with(FramePointers::default(), ir)
}

fn compile_with(frame_pointers: FramePointers, ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let body = module.body(module.decls.func_by_name("f").unwrap()).unwrap();
    let isa = forge_x86_64::isa_with_options(Triple::parse("x86_64-unknown-linux-gnu").unwrap(), TlsOptions::default(), frame_pointers);
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

/// Draws from `n = 1 + a % 32` words, started from `b`: the first draw of a
/// word marks it with the turn, the others add its mark up. `by` is the size
/// of a mark as a shift, `at` how far into the slot the table is, `param`
/// whether its address comes through a block param.
fn marks(by: u32, at: i32, param: bool) -> String {
    let ty = ["i8", "i16", "i32", "i64"][by as usize];
    // The constant is behind the sum here, and in the access there.
    let (behind, offset) = if at % 16 == 0 { (at, 0) } else { (0, at) };
    let (cut, wide) = if ty == "i64" { ("iadd turn, zero".into(), "iadd old, zero".into()) } else { (format!("trunc.{ty} turn"), String::from("uext.i64 old")) };
    let scaled = if by == 0 { "k".into() } else { format!("k{by}") };
    let table = if param { "table" } else { "slot" };
    format!(
        "func @f(i64, i64) -> i64 export {{
  ss0 = slot 1024 align 16
block0(a: i64, b: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  by = iconst.i64 {by}
  behind = iconst.i64 {behind}
  unset = iconst.{ty} -1
  eight = iconst.i64 8
  words = iconst.i64 128
  ones = iconst.i64 -1
  turns = iconst.i64 100
  most = iconst.i64 32
  shift = iconst.i64 33
  mul = iconst.i64 6364136223846793005
  add = iconst.i64 1442695040888963407
  slot = stack_addr ss0
  rest = urem a, most
  n = iadd rest, one
  jump block6(zero, slot)
block6(w: i64, to: i64):
  store ones, to
  to2 = iadd to, eight
  w2 = iadd w, one
  fill = icmp ult w2, words
  brif fill, block6(w2, to2), block1(slot, zero, b, zero)
block1(table: i64, turn: i64, seed: i64, sum: i64):
  mixed = imul seed, mul
  seed2 = iadd mixed, add
  high = ushr seed2, shift
  k = urem high, n
  k{by} = ishl k, by
  p = iadd {table}, {scaled}
  q = iadd p, behind
  old = load.{ty} q{offset:+}
  new = icmp eq old, unset
  brif new, block2, block3
block2:
  mark = {cut}
  store mark, q{offset:+}
  jump block4(k)
block3:
  seen = {wide}
  jump block4(seen)
block4(more: i64):
  scaled = imul sum, mul
  sum1 = iadd scaled, more
  sum2 = bxor sum1, k
  turn2 = iadd turn, one
  go = icmp ult turn2, turns
  brif go, block1(table, turn2, seed2, sum2), block5
block5:
  return sum2
}}
"
    )
}

fn marks_model(a: u64, b: u64) -> u64 {
    let (mut marks, mut seed, mut sum) = ([None; 32], b, 0u64);
    for turn in 0..100 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let k = (seed >> 33) % (1 + a % 32);
        let more = match marks[k as usize] {
            Some(mark) => mark,
            None => {
                marks[k as usize] = Some(turn);
                k
            }
        };
        sum = sum.wrapping_mul(6364136223846793005).wrapping_add(more) ^ k;
    }
    sum
}

#[test]
fn first_visits_are_marked_once() {
    let mut funcs = Vec::new();
    for by in 0..4 {
        for at in [0, 8, 256, 520] {
            for param in [false, true] {
                let f = compile(&marks(by, at, param));
                let cases = (0..32).flat_map(|a| [0, 1, a * 99, u64::MAX].map(|b| (a, b, marks_model(a, b)))).collect();
                funcs.push((f, cases));
            }
        }
    }
    run("store-addr", &funcs);
}

/// An access as far behind its address as a displacement reaches, through the
/// address of a stack slot: where the slot is addressed from rsp and above
/// it, both together do not fit in 32 bits, and cut to them they are 4 GiB
/// below. From rsp: without a frame pointer, or in a frame that is aligned
/// further than rbp.
#[test]
fn the_last_displacement_from_a_slot_is_added_in_64_bits() {
    const LAST: i64 = 2147483647;
    const READ: i64 = 2147400000;
    let ir = |slots: [&str; 2], slot: &str, scaled: bool| {
        let index = if scaled { "x" } else { "k" };
        format!(
            "func @f(i64, i64) -> i64 export {{
  ss0 = slot {}
  ss1 = slot {}
block0(k: i64, t: i64):
  unset = iconst.i64 -1
  by = iconst.i64 3
  small = stack_addr {slot_small}
  store k, small
  q = stack_addr {slot}
  store unset, q
  x = ishl k, by
  a = iadd q, {index}
  old = load.i64 a+{READ}
  new = icmp eq old, unset
  brif new, block1, block2
block1:
  store t, a+{LAST}
  jump block2
block2:
  kept = load.i64 small
  last = load.i64 q+{}
  other = bxor kept, k
  r = iadd last, other
  return r
}}
",
            slots[0],
            slots[1],
            LAST - READ,
            slot_small = if slot == "ss0" { "ss1" } else { "ss0" },
        )
    };
    let mut funcs = Vec::new();
    for small in ["16 align 16", "64 align 64"] {
        let big = "83664 align 16";
        for (slots, slot) in [([small, big], "ss1"), ([big, small], "ss0")] {
            for scaled in [false, true] {
                for frame_pointers in [FramePointers::Always, FramePointers::MayOmit] {
                    let k = if scaled { -READ / 8 } else { -READ } as u64;
                    let f = compile_with(frame_pointers, &ir(slots, slot, scaled));
                    funcs.push((f, [0, 1, 0x1234_5678_9abc_def0, u64::MAX].map(|t| (k, t, t)).to_vec()));
                }
            }
        }
    }
    run("store-addr-slot", &funcs);
}

/// `cmp [rdi + rsi*8], -1`, then `mov [rdi + rsi*8], rdx`, and no address in
/// a register for them.
#[test]
fn a_mark_takes_two_indexed_accesses() {
    let f = compile(
        "func @f(i64, i64, i64) -> i64 export {
block0(table: i64, k: i64, t: i64):
  unset = iconst.i64 -1
  by = iconst.i64 3
  x = ishl k, by
  a = iadd table, x
  old = load.i64 a
  new = icmp eq old, unset
  brif new, block1, block2
block1:
  store t, a
  jump block2
block2:
  last = load.i64 table
  r = iadd k, last
  return r
}
",
    );
    let has = |bytes: &[u8]| f.code.windows(bytes.len()).any(|w| w == bytes);
    assert!(has(&[0x48, 0x83, 0x3c, 0xf7, 0xff]), "{:02x?}", f.code);
    assert!(has(&[0x48, 0x89, 0x14, 0xf7]), "{:02x?}", f.code);
}
