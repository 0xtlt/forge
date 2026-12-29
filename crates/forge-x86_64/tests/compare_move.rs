//! `cmp` and `cmov` of assembly (`X86_COMPARE_MOVE_PREFIX` calls) are these two instructions.

#[path = "common/run.rs"]
mod run;

use forge_codegen::Triple;
use forge_ir::IntCC;

/// A comparison and the conditional move that reads its flags: these two
/// instructions, whatever is compared and moved, and no branch.
#[test]
fn compare_and_move_is_two_instructions() {
    const WORDS: [u64; 8] = [0, 1, 7, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x8000_0000_0000_0000, u64::MAX];
    let mut funcs = Vec::new();
    for (at, &cc) in IntCC::ALL.iter().enumerate() {
        for (compared, moved) in [(32, 32), (32, 64), (64, 32), (64, 64)] {
            // The right side: an argument, or a constant.
            for bound in [None, Some(0u64), Some(7), Some(0x8000_0000)] {
                let right = bound.map_or(String::new(), |k| format!("  k = iconst.i{compared} {}\n", if compared == 32 { i64::from(k as u32 as i32) } else { k as i64 }));
                let of = |v: &str, bits: u32| if bits == 32 { format!("{v}32") } else { v.to_string() };
                let [l, r, x, y] = [of("a", compared), bound.map_or(of("b", compared), |_| "k".into()), of("a", moved), of("b", moved)];
                let widened = if moved == 32 { "  z = uext.i64 v\n  return z\n" } else { "  return v\n" };
                let name = format!("__forge_x86_cmpcmov_{compared}_{moved}_{at}");
                let ir = format!(
                    "decl @{name}(i{compared}, i{compared}, i{moved}, i{moved}) -> i{moved} import\nfunc @f(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n\
                     \x20 a32 = trunc.i32 a\n  b32 = trunc.i32 b\n{right}  v = call @{name}({l}, {r}, {x}, {y})\n{widened}}}\n"
                );
                let module = forge_ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
                forge_ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("{e}\n{ir}"));
                let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
                let f = isa.compile_function(&module.decls, module.defined_funcs().next().unwrap().1, &mut Default::default()).unwrap();
                assert!(f.relocs.is_empty(), "no call: {:?}", f.relocs);
                // cmovcc is 0f 40 to 0f 4f; jcc is 70 to 7f, or 0f 80 to 0f 8f.
                assert_eq!(f.code.windows(2).filter(|w| w[0] == 0x0f && w[1] >> 4 == 4).count(), 1, "{:02x?}", f.code);
                assert!(!f.code.windows(2).any(|w| w[0] == 0x0f && w[1] >> 4 == 8) && !f.code.iter().any(|b| b >> 4 == 7), "{:02x?}", f.code);
                let low = |v: u64, bits: u32| if bits == 32 { v & 0xffff_ffff } else { v };
                let signed = |v: u64| if compared == 32 { i64::from(v as u32 as i32) } else { v as i64 };
                let mut cases = Vec::new();
                for a in WORDS {
                    for b in WORDS {
                        let (l, r) = (low(a, compared), low(bound.unwrap_or(b), compared));
                        let yes = match cc {
                            IntCC::Eq => l == r,
                            IntCC::Ne => l != r,
                            IntCC::Slt => signed(l) < signed(r),
                            IntCC::Sle => signed(l) <= signed(r),
                            IntCC::Sgt => signed(l) > signed(r),
                            IntCC::Sge => signed(l) >= signed(r),
                            IntCC::Ult => l < r,
                            IntCC::Ule => l <= r,
                            IntCC::Ugt => l > r,
                            IntCC::Uge => l >= r,
                        };
                        cases.push((a, b, low(if yes { a } else { b }, moved)));
                    }
                }
                funcs.push((f, cases));
            }
        }
    }
    run::run("compare-move", &funcs);
}

#[test]
fn narrow_select_extends_the_chosen_value() {
    let isa = forge_x86_64::isa(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
    let mut funcs = Vec::new();
    for (ext, signed) in [("uext", false), ("sext", true)] {
        for (yes, no) in [("small", "byte"), ("byte", "small"), ("small", "small")] {
            let ir = format!(
                "func @f(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  k = iconst.i64 127
  masked = band a, k
  small = trunc.i8 masked
  byte = trunc.i8 b
  cond = icmp ult a, b
  result = select cond, {yes}, {no}
  wide = {ext}.i64 result
  return wide
}}"
            );
            let m = forge_ir::parse::parse_module(&ir).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = isa.compile_function(&m.decls, m.defined_funcs().next().unwrap().1, &mut Default::default()).unwrap();
            let mut cases = Vec::new();
            for a in [0, 127, 128, 256, u64::MAX] {
                for b in [0, 127, 128, 255, 0x1234, u64::MAX] {
                    let arm = if a < b { yes } else { no };
                    let v = if arm == "small" { a & 127 } else { b & 255 };
                    cases.push((a, b, if signed { v as i8 as u64 } else { v }));
                }
            }
            funcs.push((f, cases));
        }
    }
    run::run("extend-select", &funcs);
}
