//! Structured vector loads and stores (`ld2`/`ld3`/`ld4`, `st2`/`st3`/`st4`,
//! `ld1` of 2..4 registers): the `__forge_a64_ldst_<encoding>` calls the
//! Rust frontend emits for `vld4q_u8` and friends become that one
//! instruction on consecutive registers.

use forge_aarch64::abi::Platform;
use forge_aarch64::inst::*;
use forge_aarch64::lower::{Lower, LowerCtx};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use forge_codegen::{CodegenContext, Triple};
use forge_ir::parse::parse_module;

fn lower(src: &str) -> Result<Vec<MInst>, String> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .map_err(|e| format!("{e:?}"))?;
    Ok(std::mem::take(&mut c.insts))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn compile(src: &str) -> Vec<u32> {
    let m = parse_module(src).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// `vldN`: load `n` vectors from `p`, store their sum (so every one is used)
/// to `o`.
fn load(word: u32, n: usize) -> String {
    let rets = vec!["v128"; n].join(", ");
    let names: Vec<String> = (0..n).map(|k| format!("r{k}")).collect();
    let mut sum = String::from("  s0 = viadd.i8x16 r0, r1\n");
    for k in 2..n {
        sum += &format!("  s{} = viadd.i8x16 s{}, r{k}\n", k - 1, k - 2);
    }
    format!(
        "decl @__forge_a64_ldst_{word:08x}(i64) -> {rets} import
func @f(i64, i64) export {{
block0(p: i64, o: i64):
  {} = call @__forge_a64_ldst_{word:08x}(p)
{sum}  store s{}, o
  return
}}
",
        names.join(", "),
        n - 2
    )
}

/// `vstN`: store `n` vectors loaded from `p + 16k` to `o`.
fn store(word: u32, n: usize) -> String {
    let params = vec!["v128"; n].join(", ");
    let mut body = String::new();
    for k in 0..n {
        body += &format!("  x{k} = load.v128 notrap p+{}\n", 16 * k);
    }
    let args: Vec<String> = (0..n).map(|k| format!("x{k}")).collect();
    format!(
        "decl @__forge_a64_ldst_{word:08x}({params}, i64) import
func @f(i64, i64) export {{
block0(p: i64, o: i64):
{body}  call @__forge_a64_ldst_{word:08x}({}, o)
  return
}}
",
        args.join(", ")
    )
}

/// Encoding of "load/store multiple structures" with its register fields zero.
fn word(q: bool, load: bool, opcode: u32, size: u32) -> u32 {
    0x0C00_0000 | (u32::from(q) << 30) | (u32::from(load) << 22) | (opcode << 12) | (size << 10)
}

/// ld4/st4 0000, ld3/st3 0100, ld2/st2 1000, ld1 x4 0010, x3 0110, x2 1010.
const OPCODES: [(u32, u8); 6] = [(0b0000, 4), (0b0100, 3), (0b1000, 2), (0b0010, 4), (0b0110, 3), (0b1010, 2)];

#[test]
fn valid_words_are_exactly_the_structured_forms() {
    for q in [false, true] {
        for load in [false, true] {
            for (opcode, n) in OPCODES {
                for size in 0..4 {
                    let w = word(q, load, opcode, size);
                    // `.1d` has no de-interleaving form: ld2/ld3/ld4 are reserved there.
                    let reserved = !q && size == 3 && opcode & 0b0011 == 0;
                    assert_eq!(ldst_valid(w), !reserved, "{w:08x}");
                    assert_eq!(ldst_regs(w), n, "{w:08x}");
                    assert_eq!(ldst_is_load(w), load, "{w:08x}");
                }
            }
        }
    }
    // Register fields set, post-index form, other opcodes, other classes.
    for w in [0x4C40_0001, 0x4C40_0020, 0x4CC0_0000, 0x4C40_1000, 0x4C40_7000, 0x0D40_0000, 0x4E20_8400] {
        assert!(!ldst_valid(w), "{w:08x}");
    }
}

#[test]
fn loads_and_stores_lower_to_one_instruction_on_consecutive_registers() {
    for (opcode, n) in OPCODES {
        for (q, size) in [(true, 0), (true, 2), (true, 3), (false, 1)] {
            let w = word(q, true, opcode, size);
            if !ldst_valid(w) {
                continue;
            }
            let insts = lower(&load(w, usize::from(n))).unwrap();
            let ld: Vec<_> = insts.iter().filter(|i| matches!(i, MInst::VecLdSt { .. })).collect();
            assert_eq!(ld.len(), 1, "{w:08x}: {insts:?}");
            let MInst::VecLdSt { word: got, first, .. } = *ld[0] else { unreachable!() };
            assert_eq!(got, w);
            assert!(first + n <= 32);
            let w = word(q, false, opcode, size);
            let insts = lower(&store(w, usize::from(n))).unwrap();
            let st: Vec<_> = insts.iter().filter(|i| matches!(i, MInst::VecLdSt { .. })).collect();
            assert_eq!(st.len(), 1, "{w:08x}: {insts:?}");
            assert!(matches!(*st[0], MInst::VecLdSt { word: got, .. } if got == w));
        }
    }
}

#[test]
fn malformed_calls_are_refused() {
    // Reserved `ld4 {.1d}`, a word with register bits set, a short tuple.
    assert!(lower(&load(word(false, true, 0b0000, 3), 4)).is_err());
    assert!(lower(&load(word(true, true, 0b0000, 0) | 5, 4)).is_err());
    assert!(lower(&load(word(true, true, 0b0000, 0), 3)).is_err());
    assert!(lower(&store(word(true, false, 0b0100, 0), 2)).is_err());
}

/// Encoded with the address register and the first vector register in
/// place; the vectors loaded go straight to their uses, the vectors
/// stored come straight from their loads.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn encodes_with_its_registers_and_no_stack() {
    for (opcode, n) in OPCODES {
        for load_form in [true, false] {
            let w = word(true, load_form, opcode, 0);
            let src = if load_form { load(w, usize::from(n)) } else { store(w, usize::from(n)) };
            let code = compile(&src);
            let hits: Vec<u32> = code.iter().copied().filter(|&c| c & !0x3FF == w).collect();
            assert_eq!(hits.len(), 1, "{w:08x}: {code:08x?}");
            let base = (hits[0] >> 5) & 31;
            assert_eq!(base, if load_form { 0 } else { 1 }, "{w:08x}: {code:08x?}");
            assert!(hits[0] & 31 <= 32 - u32::from(n));
            // No spill: no store or load off `sp` (base register 31).
            assert!(!code.iter().any(|&c| (c & 0x3B00_0000 == 0x3900_0000 || c & 0x3A00_0000 == 0x2800_0000) && (c >> 5) & 31 == 31), "{w:08x}: {code:08x?}");
        }
    }
}
