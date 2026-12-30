//! An inner loop that goes back to the loop around it through a block of
//! copies (`src/emit/edge_place.rs`) has that block right behind it.
//!
//! Every function is compiled with `FORGE_RELAX_VERIFY=1` (the code after
//! branch relaxation is the code emitted with those branches short) and,
//! where x86-64 programs run (under Rosetta on an Apple host), run against
//! what it computes.

#[path = "common/run.rs"]
mod run;

use std::fmt::Write as _;
use std::sync::Once;

use forge_codegen::{CompiledFunction, Triple};
use run::run;

/// Function `f` of `ir`, with the blocks emitted in the order of the text.
fn compile(triple: &str, ir: &str) -> CompiledFunction {
    static VERIFY: Once = Once::new();
    // SAFETY: before any code is compiled, and every test comes through here.
    VERIFY.call_once(|| unsafe { std::env::set_var("FORGE_RELAX_VERIFY", "1") });
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let mut body = module.body(module.decls.func_by_name("f").unwrap()).unwrap().clone();
    body.emit_order = body.layout.clone();
    let isa = forge_x86_64::isa(Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, &body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
}

const LINUX: &str = "x86_64-unknown-linux-gnu";

/// Rows of `(b ^ (row * 5)) & 7` turns (none for some), `a & 15` of them.
/// `cur`, the value of the outer loop, is read on every turn of the inner
/// one and replaced by `next` after it: copies on the way back.
///
/// `outer` and `exit` steps in the outer loop before the inner one, which
/// the way back goes over, and after both. `end` is the last block from
/// `VALUE`, what these compute, on.
fn rows(outer: usize, exit: usize, end: &str) -> String {
    let steps = |s: &mut String, name: &str, n: usize| {
        let mut v = String::from("cur");
        for k in 0..n {
            writeln!(s, " {name}m{k} = imul {v}, seven\n {name}{k} = iadd {name}m{k}, a").unwrap();
            v = format!("{name}{k}");
        }
        v
    };
    let mut s = String::from(
        "func @f(i64, i64) -> i64 export {\n\
         block0(a: i64, b: i64):\n zero = iconst.i64 0\n one = iconst.i64 1\n five = iconst.i64 5\n seven = iconst.i64 7\n fifteen = iconst.i64 15\n \
         n = band a, fifteen\n jump block1(zero, b)\n\
         block1(row: i64, cur: i64):\n more = icmp ult row, n\n brif more, block2, block4\n\
         block2:\n row2 = iadd row, one\n m = imul row, five\n x = bxor b, m\n len = band x, seven\n",
    );
    let start = steps(&mut s, "p", outer);
    write!(
        s,
        " brif len, block3(zero, {start}), block1(row2, cur)\n\
         block3(j: i64, next: i64):\n t = imul next, five\n u = iadd t, cur\n next2 = bxor u, j\n j2 = iadd j, one\n again = icmp ult j2, len\n \
         brif again, block3(j2, next2), block1(row2, next2)\n\
         block4:\n",
    )
    .unwrap();
    let v = steps(&mut s, "q", exit);
    s + &end.replace("VALUE", &v)
}

const RETURN: &str = " return VALUE\n}\n";

fn rows_model(outer: usize, exit: usize, a: u64, b: u64) -> u64 {
    let steps = |v: u64, n: usize| (0..n).fold(v, |v, _| v.wrapping_mul(7).wrapping_add(a));
    let mut cur = b;
    for row in 0..a & 15 {
        let len = (b ^ (row * 5)) & 7;
        if len == 0 {
            continue;
        }
        let mut next = steps(cur, outer);
        for j in 0..len {
            next = next.wrapping_mul(5).wrapping_add(cur) ^ j;
        }
        cur = next;
    }
    steps(cur, exit)
}

/// What follows the first `cmp r64, r64; jb` back: the end of the inner
/// loop.
fn after_the_inner_loop(code: &[u8]) -> &[u8] {
    let end = |w: &[u8]| matches!(w, [0x48 | 0x49 | 0x4c | 0x4d, 0x39 | 0x3b, _, 0x72, 0x80..=0xff]);
    let at = code.windows(5).position(end).unwrap_or_else(|| panic!("no loop in {code:02x?}"));
    &code[at + 5..]
}

/// The copies (`mov r64, r64`), and no jump to them.
fn falls_into_copies(code: &[u8]) -> bool {
    matches!(code, [0x48 | 0x49 | 0x4c | 0x4d, 0x89 | 0x8b, 0xc0..=0xff, ..])
}

#[test]
fn rows_with_and_without_turns_keep_the_outer_value() {
    // The jumps over the steps are short for the first ones and long past
    // some number of them: each length in between, for the way back and for
    // the way out.
    let mut funcs = Vec::new();
    let mut back = [0; 2];
    for (outer, exit) in (0..30).map(|n| (n, 1)).chain((0..30).map(|n| (0, n))) {
        let f = compile(LINUX, &rows(outer, exit, RETURN));
        let after = after_the_inner_loop(&f.code);
        assert!(falls_into_copies(after), "{outer} {exit}: {:02x?}", f.code);
        // Behind the copies of three bytes each: a jump to the test of the
        // outer loop, or where the exit comes next, a copy of it.
        let mut way = &after[3 * after.chunks(3).take_while(|c| falls_into_copies(c)).count()..];
        if let [0x48 | 0x49 | 0x4c | 0x4d, 0x39 | 0x3b, _, jcc @ ..] = way {
            way = jcc;
        }
        match way[0] {
            0xeb | 0x70..0x80 => back[0] += 1,
            0xe9 | 0x0f => back[1] += 1,
            _ => panic!("{outer} {exit}: {:02x?}", f.code),
        }
        let mut cases = Vec::new();
        for a in [0, 1, 2, 3, 8, 15, 31] {
            for b in (0..9).chain([u64::MAX, 1 << 63]) {
                cases.push((a, b, rows_model(outer, exit, a, b)));
            }
        }
        funcs.push((f, cases));
    }
    assert!(back[0] > 0 && back[1] > 0, "{back:?}");
    run("rows", &funcs);
}

#[test]
fn a_call_that_unwinds_elsewhere_changes_nothing() {
    let end = " call @g(VALUE)\n invoke block5, unwind block6\nblock5:\n return VALUE\nblock6: cold\n pad = landingpad\n call @_Unwind_Resume(pad)\n trap 1\n}\n";
    let ir = format!("unwind\ndecl @g(i64) import\ndecl @_Unwind_Resume(i64) import cold\n{}", rows(0, 3, end));
    for triple in [LINUX, "x86_64-apple-darwin", "x86_64-pc-windows-gnu"] {
        let f = compile(triple, &ir);
        assert!(falls_into_copies(after_the_inner_loop(&f.code)), "{triple}: {:02x?}", f.code);
        assert!(!f.lsda.is_empty(), "{triple}");
    }
}

/// [`rows`] where the outer loop has more values than there are registers
/// left over by the inner one: the way back reloads what it carries, and
/// stays where it was.
#[test]
fn a_way_back_that_reloads_stays_behind() {
    // `kept` values of the outer loop, each read and stepped once per row;
    // `busy` ones, read on every turn.
    let ir = |kept: usize, busy: usize| {
        let list = |f: &dyn Fn(usize) -> String, n: usize| (0..n).map(f).collect::<String>();
        let params = list(&|k| format!(", k{k}: i64"), kept);
        let args = list(&|k| format!(", l{k}"), kept);
        format!(
            "func @f(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
 zero = iconst.i64 0
 one = iconst.i64 1
 five = iconst.i64 5
 seven = iconst.i64 7
 fifteen = iconst.i64 15
 n = band a, fifteen
{} jump block1(zero, b{})
block1(row: i64, cur: i64{params}):
 more = icmp ult row, n
 brif more, block2, block4
block2:
 row2 = iadd row, one
 m = imul row, five
 x = bxor b, m
 len = band x, seven
{} brif len, block3(zero, cur), block1(row2, cur{args})
block3(j: i64, next0: i64):
{} u = bxor next{busy}, j
 j2 = iadd j, one
 again = icmp ult j2, len
 brif again, block3(j2, u), block1(row2, u{args})
block4:
{} return s{kept}
}}
",
            list(&|k| format!(" h{k} = iconst.i64 {}\n i{k} = iadd b, h{k}\n b{k} = imul i{k}, five\n", 3 + 2 * k), kept.max(busy)),
            list(&|k| format!(", i{k}"), kept),
            list(&|k| format!(" l{k} = iadd k{k}, row2\n"), kept),
            list(&|k| format!(" t{k} = iadd next{k}, b{k}\n next{} = bxor t{k}, cur\n", k + 1), busy),
            " s0 = iadd cur, zero\n".to_string() + &list(&|k| format!(" w{k} = imul s{k}, seven\n s{} = iadd w{k}, k{k}\n", k + 1), kept),
        )
    };
    let model = |kept: usize, busy: usize, a: u64, b: u64| {
        let start = |k: usize| b.wrapping_add(3 + 2 * k as u64);
        let mut keep: Vec<u64> = (0..kept).map(start).collect();
        let mut cur = b;
        for row in 0..a & 15 {
            keep.iter_mut().for_each(|k| *k = k.wrapping_add(row + 1));
            let mut next = cur;
            for j in 0..(b ^ (row * 5)) & 7 {
                for k in 0..busy {
                    next = next.wrapping_add(start(k).wrapping_mul(5)) ^ cur;
                }
                next ^= j;
            }
            cur = next;
        }
        keep.iter().fold(cur, |s, k| s.wrapping_mul(7).wrapping_add(*k))
    };
    let mut funcs = Vec::new();
    let mut reloads = 0;
    for kept in 4..11 {
        for busy in 6..12 {
            let f = compile(LINUX, &ir(kept, busy));
            // `mov r64, [rbp + disp8]`, with or without a copy before it,
            // behind a `jb` back.
            let reload = |code: &[u8]| matches!(code, [0x48 | 0x4c, 0x8b, m, ..] if m & 0xc7 == 0x45);
            let way_back = |at: usize| {
                let after = match &f.code[at..] {
                    [0x72, 0x80..=0xff, after @ ..] | [0x0f, 0x82, _, _, 0xff, 0xff, after @ ..] => after,
                    _ => return false,
                };
                reload(after) || (falls_into_copies(after) && reload(&after[3..]))
            };
            reloads += usize::from((0..f.code.len()).any(way_back));
            let cases = (0..16).flat_map(|a| [0, 1, 6, u64::MAX].map(|b| (a, b, model(kept, busy, a, b)))).collect();
            funcs.push((f, cases));
        }
    }
    assert_eq!(reloads, 0);
    run("reloads", &funcs);
}
