//! Raw AdvSIMD instructions that read only the low 64 bits of their
//! sources (Q=0 "three same" and "two-register miscellaneous") take an
//! 8-byte vector's `splat.f64x2` straight from its `f64` register: no `dup`
//! in front of `vpadal_u16`, `vabd_s16`, `vpmax_f32`.

use forge_aarch64::inst::raw_reads_low64;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use forge_codegen::{CodegenContext, Triple};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use forge_ir::parse::parse_module;

#[test]
fn low64_readers() {
    for (enc, low) in [
        (0x2E60_6800, true),  // uadalp v.2s, v.4h
        (0x2E20_2800, true),  // uaddlp v.4h, v.8b
        (0x6E20_2800, false), // uaddlp v.8h, v.16b
        (0x0E60_7400, true),  // sabd v.4h
        (0x2E20_D400, true),  // faddp v.2s
        (0x2EA0_F400, true),  // fminp v.2s
        (0x0E21_2800, false), // xtn: reads a whole .8h source
        (0x0E21_4800, false), // sqxtn
        (0x0E21_6800, false), // fcvtn
        (0x2E20_1000, false), // uaddw: three different, `Vn` is 128-bit
        (0x0E00_0000, false), // tbl: the table is 16 bytes
        (0x0C40_8000, false), // ld2
    ] {
        assert_eq!(raw_reads_low64(enc), low, "{enc:08x}");
    }
}

/// `acc + pairwise(widen(x))` on 8-byte vectors held as `f64`, as the Rust
/// frontend emits `vpadal_u16(acc, x)`: one `uadalp`, no `dup`.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn eight_byte_sources_skip_the_splat() {
    let src = "decl @__forge_a64_raw_2e606800_Dnt_v128v128v128(v128, v128) -> v128 import
func @f(f64, f64) -> f64 export {
block0(acc: f64, x: f64):
  a = splat.f64x2 acc
  b = splat.f64x2 x
  r = call @__forge_a64_raw_2e606800_Dnt_v128v128v128(b, a)
  l = extractlane.f64x2 r, 0
  return l
}
";
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap();
    let (_, f) = m.defined_funcs().next().unwrap();
    let isa = forge_aarch64::isa(Triple::parse("aarch64-apple-darwin").unwrap());
    let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
    let words: Vec<u32> = cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    assert_eq!(words.iter().filter(|&&w| w & 0xFFFF_FC00 == 0x2E60_6800).count(), 1, "{words:08x?}");
    // `dup v.2d, v.d[0]` (and any other element `dup`).
    assert!(!words.iter().any(|&w| w & 0xBFE0_FC00 == 0x0E00_0400), "{words:08x?}");
}
