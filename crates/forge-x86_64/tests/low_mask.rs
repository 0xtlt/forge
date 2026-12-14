//! `x & (2^n - 1)` for 32 < n < 63 (a mask no immediate holds) is
//! `shl; shr` when the constant's only uses are at most two such masks:
//! NaN-boxed pointers' 48-bit payloads. Other widths (63 included), masks
//! that are not low bits, a constant of three uses or of other uses keep
//! `movabs; and`; flag readers after the mask see its result. Every case
//! runs (on x86-64 Linux / macOS a failure to build or run fails the test).

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{CompiledFunction, Triple};

fn compile(ir: &str) -> CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let f = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap_or_else(|e| panic!("{e:?}\n{ir}"));
    assert!(f.relocs.is_empty());
    f
}

/// `shl r64, imm8` / `shr r64, imm8` (REX.W C1 /4 ib, /5 ib) by `amt`
fn shifts(f: &CompiledFunction, amt: u8) -> (usize, usize) {
    let n = |ext: u8| f.code.windows(4).filter(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xc1 && w[2] & 0xf8 == 0xc0 | ext << 3 && w[3] == amt).count();
    (n(4), n(5))
}

/// `movabs r64, imm64` (REX.W B8+r)
fn movabs(f: &CompiledFunction) -> usize {
    f.code.windows(2).filter(|w| w[0] & 0xf8 == 0x48 && w[1] & 0xf8 == 0xb8).count()
}

fn mask(n: u32) -> u64 {
    if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
}

fn probes() -> Vec<u64> {
    let mut v = vec![0, 1, u64::MAX, 0x8000_0000_0000_0000, 0xfffb_1234_5678_9abc, 0x0000_8000_0000_0000, 0x0001_0000_0000_0000];
    for k in [31, 32, 33, 47, 48, 62, 63] {
        v.push(1u64 << k);
        v.push((1u64 << k) - 1);
        v.push(!((1u64 << k) - 1));
    }
    v
}

type Runs = Vec<(CompiledFunction, Vec<(u64, u64, u64)>)>;

/// Runs each function (two i64 arguments) on its cases.
fn run(name: &str, funcs: &Runs) {
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, cases)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        let bytes: Vec<_> = f.code.iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "uint64_t f{i}(uint64_t, uint64_t);\nstatic const uint64_t t{i}[][3] = {{").unwrap();
        for (x, y, r) in cases {
            writeln!(c, "{{{x}u, {y}u, {r}u}},").unwrap();
        }
        writeln!(c, "}};").unwrap();
        writeln!(
            main,
            " for (int k = 0; k < {}; k++) {{ uint64_t r = f{i}(t{i}[k][0], t{i}[k][1]); if (r != t{i}[k][2]) {{ bad = 1;\n\
             printf(\"f{i}(%llx, %llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)t{i}[k][1], (long long)r, (long long)t{i}[k][2]); }} }}",
            cases.len()
        )
        .unwrap();
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-lowmask-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        eprintln!("x86-64 programs do not run here: {name} only compiled");
        return;
    };
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output().expect("cc");
    assert!(built.status.success(), "cc failed: {}\n{}", built.status, String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).output().expect("running the test program");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}

/// One `band x, m` (and nothing else of `m`).
fn one_mask(m: u64) -> CompiledFunction {
    compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n r = band x, m\n return r\n}}\n", m as i64))
}

#[test]
fn masks_of_every_width() {
    let mut runs: Runs = vec![];
    for n in [0, 1, 31, 32, 33, 47, 48, 62, 63, 64] {
        let m = mask(n);
        let f = one_mask(m);
        let amt = (64 - n.min(63)) as u8;
        if (33..=62).contains(&n) {
            assert_eq!((shifts(&f, amt), movabs(&f)), ((1, 1), 0), "mask of {n} bits: shl; shr, {:02x?}", f.code);
        } else if n == 63 {
            // `movabs; and` as before (no `shl 1; shr 1`)
            assert_eq!((shifts(&f, 1), movabs(&f)), ((0, 0), 1), "mask of 63 bits: {:02x?}", f.code);
        } else {
            assert_eq!(shifts(&f, amt), (0, 0), "mask of {n} bits: no shifts, {:02x?}", f.code);
            assert_eq!(movabs(&f), 0, "mask of {n} bits: an immediate or none, {:02x?}", f.code);
        }
        runs.push((f, probes().into_iter().map(|x| (x, 0, x & m)).collect()));
    }
    run("widths", &runs);
}

#[test]
fn masks_that_are_not_low_bits_keep_movabs() {
    let mut runs: Runs = vec![];
    for m in [0x0000_ffff_0000_ffffu64, 0xffff_ffff_ffff_0000, 0x0001_ffff_ffff_fffe, 0x00ff_ffff_ffff_fff0, 0x8000_ffff_ffff_ffff] {
        let f = one_mask(m);
        for amt in 1..64 {
            assert_eq!(shifts(&f, amt), (0, 0), "{m:#x}: no shift pair, {:02x?}", f.code);
        }
        runs.push((f, probes().into_iter().map(|x| (x, 0, x & m)).collect()));
    }
    run("not-low", &runs);
}

#[test]
fn a_mask_of_two_masks_is_shifts_of_three_a_register() {
    // Two masks: the shifts are no longer than `movabs; and; and`. Three: one constant in a register and `and`s.
    let m = mask(48);
    let two = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n b = band y, m\n r = bxor a, b\n return r\n}}\n",
        m as i64
    ));
    assert_eq!((shifts(&two, 16), movabs(&two)), ((2, 2), 0), "two masks: shifts, {:02x?}", two.code);
    let three = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n b = band y, m\n s = iadd x, y\n c = band s, m\n t = bxor a, b\n r = bxor t, c\n return r\n}}\n",
        m as i64
    ));
    assert_eq!((shifts(&three, 16), movabs(&three)), ((0, 0), 1), "three masks: the constant in a register, {:02x?}", three.code);
    let p = probes();
    let c2 = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m) ^ (y & m))).collect();
    let c3 = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m) ^ (y & m) ^ (x.wrapping_add(y) & m))).collect();
    run("reused", &vec![(two, c2), (three, c3)]);
}

#[test]
fn a_mask_constant_with_other_uses_keeps_movabs() {
    // The constant is materialized for its other use: the mask is a register `and` (3 bytes), not shifts.
    let m = mask(48);
    let add = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n s = iadd y, m\n r = bxor a, s\n return r\n}}\n",
        m as i64
    ));
    let ret = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1, block2\nblock1:\n return m\nblock2:\n return a\n}}\n",
        m as i64
    ));
    for (f, what) in [(&add, "add"), (&ret, "return")] {
        assert_eq!(shifts(f, 16), (0, 0), "mask and {what}: no shifts, {:02x?}", f.code);
        assert!(movabs(f) >= 1, "mask and {what}: the constant, {:02x?}", f.code);
    }
    let p = probes();
    let ca = p.iter().zip(p.iter().rev()).map(|(&x, &y)| (x, y, (x & m) ^ y.wrapping_add(m))).collect();
    let cr = p.iter().map(|&x| (x, 0, if x & m == 0 { m } else { x & m })).collect();
    run("mixed", &vec![(add, ca), (ret, cr)]);
}

#[test]
fn flags_after_the_mask_are_its_results() {
    // `x & m == 0` branches, and an unsigned compare of the masked value: CF of the `shr` must not stand for the
    // comparison's.
    let m = mask(48);
    let branch = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp eq a, z\n brif c, block1, block2\nblock1:\n k1 = iconst.i64 1\n return k1\nblock2:\n k2 = iconst.i64 2\n return k2\n}}\n",
        m as i64
    ));
    let select = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n c = icmp ult a, y\n r = select c, a, y\n return r\n}}\n",
        m as i64
    ));
    let signed = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n m = iconst.i64 {}\n a = band x, m\n z = iconst.i64 0\n c = icmp sgt a, z\n r = select c, x, y\n return r\n}}\n",
        m as i64
    ));
    let p = probes();
    let br = p.iter().map(|&x| (x, 0, if x & m == 0 { 1 } else { 2 })).collect();
    let sel = p.iter().flat_map(|&x| p.iter().map(move |&y| (x, y, if x & m < y { x & m } else { y }))).collect();
    let sg = p.iter().map(|&x| (x, 7, if (x & m) as i64 > 0 { x } else { 7 })).collect();
    run("flags", &vec![(branch, br), (select, sel), (signed, sg)]);
}

/// `acc = (x & m) + (acc & m)`, `y` times (at least once), with `m` placed by `def` ("out": before the loop, "in": in its
/// body); when `outer`, `x & m` is computed once before the loop (two masks: one outside, one inside).
fn loop_mask(m: u64, def: &str, outer: bool) -> CompiledFunction {
    let k = format!(" m = iconst.i64 {}\n", m as i64);
    let (top, body) = if def == "out" { (k.as_str(), "") } else { ("", k.as_str()) };
    let (pre, a) = if outer { (" o = band x, m\n", "") } else { ("", " a = band x, m\n") };
    let sum = if outer { "o" } else { "a" };
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{top}{pre} z = iconst.i64 0\n jump block1(z, z)\n\
         block1(i: i64, acc: i64):\n{body}{a} b = band acc, m\n s = iadd {sum}, b\n one = iconst.i64 1\n i1 = iadd i, one\n\
         c = icmp ult i1, y\n brif c, block1(i1, s), block2\nblock2:\n return s\n}}\n"
    ))
}

fn loop_cases(m: u64) -> Vec<(u64, u64, u64)> {
    let p = probes();
    let mut v = vec![];
    for &x in &p {
        for y in [0, 1, 2, 5] {
            let mut acc = 0u64;
            for _ in 0..y.max(1) {
                acc = (x & m).wrapping_add(acc & m);
            }
            v.push((x, y, acc));
        }
    }
    v
}

#[test]
fn a_mask_in_a_deeper_loop_than_its_constant_keeps_movabs() {
    // Shifts in the loop would put two serial instructions on the chain through `acc` where the hoisted constant
    // gives one `and`; with a use before the loop too, rewriting only that use would not save the constant's load.
    let m = mask(48);
    let hoisted = loop_mask(m, "out", false);
    let in_body = loop_mask(m, "in", false);
    let both = loop_mask(m, "out", true);
    for (f, what) in [(&hoisted, "constant before the loop"), (&in_body, "constant hoisted from the body"), (&both, "one mask before the loop, one in it")] {
        assert_eq!(shifts(f, 16), (0, 0), "{what}: no shifts, {:02x?}", f.code);
        assert_eq!(movabs(f), 1, "{what}: one constant, {:02x?}", f.code);
    }
    run("loop", &vec![(hoisted, loop_cases(m)), (in_body, loop_cases(m)), (both, loop_cases(m))]);
}

#[test]
fn a_mask_outside_the_loop_of_a_looping_function_is_shifts() {
    let m = mask(48);
    let f = compile(&format!(
        "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n z = iconst.i64 0\n jump block1(z, x)\n\
         block1(i: i64, acc: i64):\n s = bxor acc, i\n one = iconst.i64 1\n i1 = iadd i, one\n c = icmp ult i1, y\n\
         brif c, block1(i1, s), block2\nblock2:\n m = iconst.i64 {}\n r = band s, m\n return r\n}}\n",
        m as i64
    ));
    assert_eq!((shifts(&f, 16), movabs(&f)), ((1, 1), 0), "after the loop: shl; shr, {:02x?}", f.code);
    let mut cases = vec![];
    for &x in &probes() {
        for y in [0u64, 1, 2, 5] {
            let mut acc = x;
            for i in 0..y.max(1) {
                acc ^= i;
            }
            cases.push((x, y, acc & m));
        }
    }
    run("after-loop", &vec![(f, cases)]);
}
