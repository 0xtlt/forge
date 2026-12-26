//! Native SSE4.2 packed string-compare (`pcmp{e,i}str{m,i,z,c,s,o,a}`)
//! encoding, register-allocation, AVX VEX.128 re-encoding, AVX-512VL upper-XMM
//! exclusion, and exhaustive native hardware execution tests.

#[cfg(target_arch = "x86_64")]
mod common;

use forge_codegen::{CodegenContext, CompiledFunction, Reg, TargetIsa, Triple};
use forge_x86_64::emit::{encode_inst, encode_inst_avx};
use forge_x86_64::inst::MInst;
use forge_x86_64::regs::xmm;
use forge_x86_64::X64Isa;

const LINUX: &str = "x86_64-unknown-linux-gnu";
const DARWIN: &str = "x86_64-apple-darwin";
const WIN64_GNU: &str = "x86_64-pc-windows-gnu";
const WIN64_MSVC: &str = "x86_64-pc-windows-msvc";

const ALL_TRIPLES: [&str; 4] = [LINUX, DARWIN, WIN64_GNU, WIN64_MSVC];

const ALL_NAMES: [(&str, bool, bool); 14] = [
    ("pcmpistrm", false, true),
    ("pcmpistri", false, false),
    ("pcmpistrz", false, false),
    ("pcmpistrc", false, false),
    ("pcmpistrs", false, false),
    ("pcmpistro", false, false),
    ("pcmpistra", false, false),
    ("pcmpestrm", true, true),
    ("pcmpestri", true, false),
    ("pcmpestrz", true, false),
    ("pcmpestrc", true, false),
    ("pcmpestrs", true, false),
    ("pcmpestro", true, false),
    ("pcmpestra", true, false),
];

fn compile_ir(triple: &str, ir: &str) -> CompiledFunction {
    let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("IR parse failed: {e}\n{ir}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("IR verify failed: {e}\n{ir}"));
    let isa = X64Isa::new(Triple::parse(triple).unwrap());
    let (_, f) = m.defined_funcs().next().unwrap();
    isa.compile_function(&m.decls, f, &mut CodegenContext::default())
        .unwrap_or_else(|e| panic!("compile failed for {triple}: {e}\n{ir}"))
}

fn has_legacy_pcmpstr(code: &[u8], opc: u8, imm: u8) -> bool {
    // 66 [REX] 0F 3A <opc> <modrm> <imm>
    code.windows(6).any(|w| w[0] == 0x66 && w[1] == 0x0F && w[2] == 0x3A && w[3] == opc && (w[4] & 0xC0) == 0xC0 && w[5] == imm)
        || code.windows(7).any(|w| {
            w[0] == 0x66
                && (w[1] & 0xF8) == 0x40
                && w[2] == 0x0F
                && w[3] == 0x3A
                && w[4] == opc
                && (w[5] & 0xC0) == 0xC0
                && w[6] == imm
        })
}

fn has_vex128_pcmpstr(code: &[u8], opc: u8, imm: u8) -> bool {
    // C4 <R'X'B'00011> 79 <opc> <modrm> <imm>  (W=0, vvvv=1111, L=0, pp=66)
    code.windows(6).any(|w| {
        w[0] == 0xC4
            && (w[1] & 0x5F) == 0x43
            && w[2] == 0x79
            && w[3] == opc
            && (w[4] & 0xC0) == 0xC0
            && w[5] == imm
    })
}

fn has_vzeroupper(code: &[u8]) -> bool {
    code.windows(3).any(|w| w == [0xC5, 0xF8, 0x77])
}

#[test]
fn pcmpstr_exact_legacy_and_vex128_bytes() {
    let x = |n: u8| Reg::preg(xmm(n));

    // Legacy SSE4.2 (`66 [REX] 0F 3A 60..63 /r ib`, REX.W = 0).
    assert_eq!(encode_inst(&MInst::Pcmpstr { explicit: true, mask: true, rn: x(0), rm: x(1), imm: 0x08 }, false).unwrap(), [0x66, 0x0F, 0x3A, 0x60, 0xC1, 0x08]);
    assert_eq!(encode_inst(&MInst::Pcmpstr { explicit: true, mask: true, rn: x(8), rm: x(9), imm: 0x1A }, false).unwrap(), [0x66, 0x45, 0x0F, 0x3A, 0x60, 0xC1, 0x1A]);
    assert_eq!(encode_inst(&MInst::Pcmpstr { explicit: true, mask: false, rn: x(1), rm: x(2), imm: 0x0C }, false).unwrap(), [0x66, 0x0F, 0x3A, 0x61, 0xCA, 0x0C]);
    assert_eq!(encode_inst(&MInst::Pcmpstr { explicit: true, mask: false, rn: x(9), rm: x(2), imm: 0x4F }, false).unwrap(), [0x66, 0x44, 0x0F, 0x3A, 0x61, 0xCA, 0x4F]);
    assert_eq!(encode_inst(&MInst::Pcmpstr { explicit: false, mask: true, rn: x(2), rm: x(11), imm: 0x00 }, false).unwrap(), [0x66, 0x41, 0x0F, 0x3A, 0x62, 0xD3, 0x00]);
    assert_eq!(encode_inst(&MInst::Pcmpstr { explicit: false, mask: false, rn: x(14), rm: x(15), imm: 0x35 }, false).unwrap(), [0x66, 0x45, 0x0F, 0x3A, 0x63, 0xF7, 0x35]);

    // AVX VEX.128 (`VEX.128.66.0F3A.W0 60..63 /r ib`: C4 b1 79 opc modrm imm).
    assert_eq!(encode_inst_avx(&MInst::Pcmpstr { explicit: true, mask: true, rn: x(0), rm: x(1), imm: 0x08 }, false, false, false).unwrap(), [0xC4, 0xE3, 0x79, 0x60, 0xC1, 0x08]);
    assert_eq!(encode_inst_avx(&MInst::Pcmpstr { explicit: true, mask: true, rn: x(8), rm: x(9), imm: 0x1A }, false, false, false).unwrap(), [0xC4, 0x43, 0x79, 0x60, 0xC1, 0x1A]);
    assert_eq!(encode_inst_avx(&MInst::Pcmpstr { explicit: true, mask: false, rn: x(8), rm: x(1), imm: 0x0C }, false, false, false).unwrap(), [0xC4, 0x63, 0x79, 0x61, 0xC1, 0x0C]);
    assert_eq!(encode_inst_avx(&MInst::Pcmpstr { explicit: false, mask: true, rn: x(1), rm: x(8), imm: 0x40 }, false, false, false).unwrap(), [0xC4, 0xC3, 0x79, 0x62, 0xC8, 0x40]);
    assert_eq!(encode_inst_avx(&MInst::Pcmpstr { explicit: false, mask: false, rn: x(14), rm: x(15), imm: 0xFF }, false, false, false).unwrap(), [0xC4, 0x43, 0x79, 0x63, 0xF7, 0xFF]);
}

#[test]
fn all_14_intrinsics_compile_cleanly_across_abis_and_avx_without_vzeroupper() {
    for &(name, explicit, mask) in &ALL_NAMES {
        let imm = 0x4Cu8;
        let opc = match (explicit, mask) {
            (true, true) => 0x60,
            (true, false) => 0x61,
            (false, true) => 0x62,
            (false, false) => 0x63,
        };
        let (decl_sig, fn_sig, params, call_args) = if explicit {
            let ret = if mask { "v128" } else { "i32" };
            (
                format!("(v128, i32, v128, i32) -> {ret}"),
                format!("(v128, i32, v128, i32) -> {ret}"),
                "a: v128, la: i32, b: v128, lb: i32",
                "a, la, b, lb",
            )
        } else {
            let ret = if mask { "v128" } else { "i32" };
            (
                format!("(v128, v128) -> {ret}"),
                format!("(v128, v128) -> {ret}"),
                "a: v128, b: v128",
                "a, b",
            )
        };
        for &triple in &ALL_TRIPLES {
            for (feat, is_avx) in [("", false), ("avx", true)] {
                let attrs = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
                let ir = format!(
                    "decl @__forge_x86_{name}_{imm}{decl_sig} import\n\
                     func @f{fn_sig} export{attrs} {{\n\
                     block0({params}):\n\
                       r = call @__forge_x86_{name}_{imm}({call_args})\n\
                       return r\n\
                     }}\n"
                );
                let cf = compile_ir(triple, &ir);
                assert!(cf.relocs.is_empty(), "{triple} {feat} {name}: unexpected relocs {:?}", cf.relocs);
                assert!(!has_vzeroupper(&cf.code), "{triple} {feat} {name}: VEX.128 pcmpstr must not emit vzeroupper: {:02x?}", cf.code);
                if is_avx {
                    assert!(
                        has_vex128_pcmpstr(&cf.code, opc, imm),
                        "{triple} {feat} {name}: missing VEX.128 opcode {opc:#x} in {:02x?}",
                        cf.code
                    );
                } else {
                    assert!(
                        has_legacy_pcmpstr(&cf.code, opc, imm),
                        "{triple} {feat} {name}: missing legacy SSE4.2 opcode {opc:#x} in {:02x?}",
                        cf.code
                    );
                }
            }
        }
    }
}

#[test]
fn pcmpstr_never_uses_upper_xmm_under_avx512vl_register_pressure() {
    // Mix 512-bit vector arithmetic (which puts values into xmm16..xmm31 under
    // AVX-512VL) with both explicit and implicit pcmpstr calls. If pcmpstr were
    // mistakenly marked `takes_upper`, `hw()` would panic during encoding.
    let ir = r#"
decl @__forge_x86_pcmpestrm_76(v128, i32, v128, i32) -> v128 import
decl @__forge_x86_pcmpestri_12(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpistrm_64(v128, v128) -> v128 import
decl @__forge_x86_pcmpistri_8(v128, v128) -> i32 import
decl @__forge_x86_pcmpestrz_12(v128, i32, v128, i32) -> i32 import
func @with_avx512(ptr, ptr, i32, i32) -> i32 export target_features "avx,avx2,avx512f,avx512vl" {
block0(inp: ptr, out: ptr, la: i32, lb: i32):
  z0 = load.v512 inp
  z1 = load.v512 inp+64
  z2 = load.v512 inp+128
  z3 = load.v512 inp+192
  z4 = load.v512 inp+256
  z5 = load.v512 inp+320
  z6 = load.v512 inp+384
  z7 = load.v512 inp+448
  a = load.v128 inp+512
  b = load.v128 inp+528
  m0 = call @__forge_x86_pcmpestrm_76(a, la, b, lb)
  i0 = call @__forge_x86_pcmpestri_12(a, la, b, lb)
  m1 = call @__forge_x86_pcmpistrm_64(m0, b)
  i1 = call @__forge_x86_pcmpistri_8(a, m1)
  zf = call @__forge_x86_pcmpestrz_12(m0, i0, m1, i1)
  s0 = viadd.i64x8 z0, z1
  s1 = viadd.i64x8 z2, z3
  s2 = viadd.i64x8 z4, z5
  s3 = viadd.i64x8 z6, z7
  s4 = viadd.i64x8 s0, s1
  s5 = viadd.i64x8 s2, s3
  s6 = viadd.i64x8 s4, s5
  store s6, out
  store m1, out+64
  t = iadd i0, i1
  res = iadd t, zf
  return res
}
"#;
    for &triple in &[LINUX, WIN64_MSVC] {
        let cf = compile_ir(triple, ir);
        assert!(cf.relocs.is_empty());
        assert!(has_vex128_pcmpstr(&cf.code, 0x60, 76), "{triple}: missing vpcmpestrm");
        assert!(has_vex128_pcmpstr(&cf.code, 0x61, 12), "{triple}: missing vpcmpestri");
        assert!(has_vex128_pcmpstr(&cf.code, 0x62, 64), "{triple}: missing vpcmpistrm");
        assert!(has_vex128_pcmpstr(&cf.code, 0x63, 8), "{triple}: missing vpcmpistri");
    }
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn exhaustive_native_execution_matches_sdm_model() {
    #[cfg(target_arch = "x86_64")]
    native::run_exhaustive();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("this test runs x86-64 code");
}

#[test]
#[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
fn live_fixed_registers_and_high_pressure_preserved() {
    #[cfg(target_arch = "x86_64")]
    native::run_register_pressure();
    #[cfg(not(target_arch = "x86_64"))]
    panic!("this test runs x86-64 code");
}

#[cfg(target_arch = "x86_64")]
mod native {
    use super::*;

    const HOST: &str = if cfg!(windows) { WIN64_MSVC } else { LINUX };

    struct Model {
        r2: u32,
        la: usize,
        lb: usize,
        n: usize,
        words: bool,
    }

    fn elem(x: &[u8; 16], i: usize, words: bool, signed: bool) -> i32 {
        match (words, signed) {
            (false, false) => x[i] as i32,
            (false, true) => x[i] as i8 as i32,
            (true, false) => u16::from_le_bytes([x[2 * i], x[2 * i + 1]]) as i32,
            (true, true) => i16::from_le_bytes([x[2 * i], x[2 * i + 1]]) as i32,
        }
    }

    /// Intel SDM Vol. 2B Section 4.1 reference model for PCMP{I,E}STR{I,M}.
    fn model(a: &[u8; 16], b: &[u8; 16], lens: Option<(i32, i32)>, imm: u8) -> Model {
        let words = imm & 1 != 0;
        let signed = imm & 2 != 0;
        let mode = (imm >> 2) & 3;
        let polarity = (imm >> 4) & 3;
        let n = if words { 8 } else { 16 };
        let length = |x: &[u8; 16], explicit: Option<i32>| match explicit {
            Some(l) => l.unsigned_abs().min(n as u32) as usize,
            None => (0..n).find(|&i| elem(x, i, words, false) == 0).unwrap_or(n),
        };
        let la = length(a, lens.map(|l| l.0));
        let lb = length(b, lens.map(|l| l.1));
        let bool_res = |j: usize, i: usize| -> bool {
            let (av, bv) = (elem(a, i, words, signed), elem(b, j, words, signed));
            let (a_ok, b_ok) = (i < la, j < lb);
            match (a_ok, b_ok) {
                (false, false) => mode >= 2,
                (false, true) => mode == 3,
                (true, false) => false,
                (true, true) => match mode {
                    0 | 2 | 3 => av == bv,
                    _ => if i % 2 == 0 { bv >= av } else { bv <= av },
                },
            }
        };
        let mut r1 = 0u32;
        for j in 0..n {
            let bit = match mode {
                0 => (0..n).any(|i| bool_res(j, i)),
                1 => (0..n).step_by(2).any(|i| bool_res(j, i) && bool_res(j, i + 1)),
                2 => bool_res(j, j),
                _ => (j..n).all(|k| bool_res(k, k - j)),
            };
            r1 |= (bit as u32) << j;
        }
        let full = (1u32 << n) - 1;
        let r2 = match polarity {
            0 | 2 => r1,
            1 => !r1 & full,
            _ => (0..n).fold(0, |acc, j| acc | ((((r1 >> j) & 1) ^ (j < lb) as u32) << j)),
        };
        Model { r2, la, lb, n, words }
    }

    impl Model {
        fn index(&self, imm: u8) -> i32 {
            if self.r2 == 0 {
                self.n as i32
            } else if imm & 0x40 != 0 {
                31 - self.r2.leading_zeros() as i32
            } else {
                self.r2.trailing_zeros() as i32
            }
        }
        fn mask(&self, imm: u8) -> [u8; 16] {
            let mut out = [0u8; 16];
            if imm & 0x40 == 0 {
                out[..2].copy_from_slice(&(self.r2 as u16).to_le_bytes());
            } else {
                let size = if self.words { 2 } else { 1 };
                for j in 0..self.n {
                    if (self.r2 >> j) & 1 != 0 {
                        out[j * size..(j + 1) * size].fill(0xFF);
                    }
                }
            }
            out
        }
        // [z, c, s, o, a]
        fn flags(&self) -> [i32; 5] {
            let z = (self.lb < self.n) as i32;
            let c = (self.r2 != 0) as i32;
            let s = (self.la < self.n) as i32;
            let o = (self.r2 & 1) as i32;
            let a = (c == 0 && z == 0) as i32;
            [z, c, s, o, a]
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct AllOut {
        im: [u8; 16],
        em: [u8; 16],
        ii: i32,
        iz: i32,
        ic: i32,
        is_: i32,
        io: i32,
        ia: i32,
        ei: i32,
        ez: i32,
        ec: i32,
        es: i32,
        eo: i32,
        ea: i32,
    }

    // Passes la/lb as u64 with upper-32-bit garbage, truncated to i32 inside IR
    // (or directly passed as i32 where hardware must read only EAX/EDX).
    type AllKernel = unsafe extern "C" fn(*const [u8; 16], *const [u8; 16], u64, u64, *mut AllOut);

    fn map_code<F>(cf: &CompiledFunction) -> F {
        let image = common::image(cf);
        let at = pages::new(image.len().max(1));
        unsafe {
            at.copy_from_nonoverlapping(image.as_ptr(), image.len());
            pages::protect(at, image.len().max(1), pages::READ_EXECUTE);
            std::mem::transmute_copy::<*mut u8, F>(&at)
        }
    }

    fn build_all_kernel(imm: u8, features: &str) -> CompiledFunction {
        let attrs = if features.is_empty() { String::new() } else { format!(" target_features \"{features}\"") };
        let ir = format!(
            r#"
decl @__forge_x86_pcmpistrm_{imm}(v128, v128) -> v128 import
decl @__forge_x86_pcmpistri_{imm}(v128, v128) -> i32 import
decl @__forge_x86_pcmpistrz_{imm}(v128, v128) -> i32 import
decl @__forge_x86_pcmpistrc_{imm}(v128, v128) -> i32 import
decl @__forge_x86_pcmpistrs_{imm}(v128, v128) -> i32 import
decl @__forge_x86_pcmpistro_{imm}(v128, v128) -> i32 import
decl @__forge_x86_pcmpistra_{imm}(v128, v128) -> i32 import
decl @__forge_x86_pcmpestrm_{imm}(v128, i32, v128, i32) -> v128 import
decl @__forge_x86_pcmpestri_{imm}(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestrz_{imm}(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestrc_{imm}(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestrs_{imm}(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestro_{imm}(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestra_{imm}(v128, i32, v128, i32) -> i32 import
func @run_all(ptr, ptr, i64, i64, ptr) export{attrs} {{
block0(pa: ptr, pb: ptr, la64: i64, lb64: i64, out: ptr):
  a = load.v128 pa
  b = load.v128 pb
  la = trunc.i32 la64
  lb = trunc.i32 lb64
  im = call @__forge_x86_pcmpistrm_{imm}(a, b)
  em = call @__forge_x86_pcmpestrm_{imm}(a, la, b, lb)
  ii = call @__forge_x86_pcmpistri_{imm}(a, b)
  iz = call @__forge_x86_pcmpistrz_{imm}(a, b)
  ic = call @__forge_x86_pcmpistrc_{imm}(a, b)
  is_ = call @__forge_x86_pcmpistrs_{imm}(a, b)
  io = call @__forge_x86_pcmpistro_{imm}(a, b)
  ia = call @__forge_x86_pcmpistra_{imm}(a, b)
  ei = call @__forge_x86_pcmpestri_{imm}(a, la, b, lb)
  ez = call @__forge_x86_pcmpestrz_{imm}(a, la, b, lb)
  ec = call @__forge_x86_pcmpestrc_{imm}(a, la, b, lb)
  es = call @__forge_x86_pcmpestrs_{imm}(a, la, b, lb)
  eo = call @__forge_x86_pcmpestro_{imm}(a, la, b, lb)
  ea = call @__forge_x86_pcmpestra_{imm}(a, la, b, lb)
  store im, out
  store em, out+16
  store ii, out+32
  store iz, out+36
  store ic, out+40
  store is_, out+44
  store io, out+48
  store ia, out+52
  store ei, out+56
  store ez, out+60
  store ec, out+64
  store es, out+68
  store eo, out+72
  store ea, out+76
  return
}}
"#
        );
        compile_ir(HOST, &ir)
    }

    fn str16(s: &[u8]) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..s.len()].copy_from_slice(s);
        out
    }

    fn words16(w: &[u16]) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, v) in w.iter().enumerate() {
            out[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn test_vectors() -> Vec<[u8; 16]> {
        vec![
            [0u8; 16],
            str16(b"hello world 1234"),
            str16(b"hello\0world\0abc\0"),
            str16(b"AZaz09"),
            str16(b"abc"),
            str16(b"xxabcxxabcxxxxab"),
            str16(b":;<=>?@[\\]^_`abc"),
            str16(b"\x80\xff\x01\x7f\0"),
            str16(b"\xff\xfe\xfd\xfc\xfb\xfa\xf9\xf8\xf7\xf6\xf5\xf4\xf3\xf2\xf1\xf0"),
            str16(b"aaaaaaaaaaaaaaaa"),
            str16(b"aaaaaaaaaaaaaaab"),
            words16(&[0x41, 0x42, 0x43]),
            words16(&[0x0041, 0x0000, 0x0042]),
            words16(&[0x8000, 0x7FFF, 0xFFFF, 0x0001, 0xFFFE, 0x8001, 0x7FFE, 0x0002]),
        ]
    }

    const LENGTHS: [i32; 15] = [
        i32::MIN, -1000, -17, -16, -5, -1, 0, 1, 3, 8, 15, 16, 17, 100, i32::MAX,
    ];

    pub fn run_exhaustive() {
        assert!(std::arch::is_x86_feature_detected!("sse4.2"), "host CPU lacks SSE4.2");
        let has_avx = std::arch::is_x86_feature_detected!("avx");
        let vectors = test_vectors();

        // Test every control byte 0..=127 plus bit-7-set bytes (0x80 | k) under
        // SSE4.2, and representative full coverage across all 4 modes / widths /
        // signs / polarities / output selections under AVX VEX.128 as well.
        let imms: Vec<u8> = (0..=127u8).chain((0..16u8).map(|k| 0x80 | (k * 9))).collect();

        let feature_sets: &[(&str, &str)] = if has_avx {
            &[("sse4.2", ""), ("avx", "avx")]
        } else {
            &[("sse4.2", "")]
        };

        for &(label, features) in feature_sets {
            for &imm in &imms {
                let cf = build_all_kernel(imm, features);
                assert!(!has_vzeroupper(&cf.code), "{label} imm={imm:#04x}: unexpected vzeroupper");
                let f: AllKernel = map_code(&cf);

                let mut pair = 0usize;
                for a in &vectors {
                    for b in &vectors {
                        // Also inject non-zero garbage in upper 32 bits of la64/lb64
                        // to prove REX.W=0 / VEX.W=0 reads only 32-bit EAX/EDX.
                        let la = LENGTHS[pair % LENGTHS.len()];
                        let lb = LENGTHS[(pair * 7 + 3) % LENGTHS.len()];
                        let la64 = (0xDEAD_BEEF_u64 << 32) | u64::from(la as u32);
                        let lb64 = (0xCAFE_BABE_u64 << 32) | u64::from(lb as u32);
                        let mut out = AllOut::default();
                        unsafe { f(a, b, la64, lb64, &mut out) };

                        let mi = model(a, b, None, imm);
                        assert_eq!(out.ii, mi.index(imm), "{label} pcmpistri imm={imm:#04x} a={a:02x?} b={b:02x?}");
                        assert_eq!(out.im, mi.mask(imm), "{label} pcmpistrm imm={imm:#04x} a={a:02x?} b={b:02x?}");
                        assert_eq!(
                            [out.iz, out.ic, out.is_, out.io, out.ia],
                            mi.flags(),
                            "{label} pcmpistr* flags imm={imm:#04x} a={a:02x?} b={b:02x?}"
                        );

                        let me = model(a, b, Some((la, lb)), imm);
                        assert_eq!(out.ei, me.index(imm), "{label} pcmpestri imm={imm:#04x} la={la} lb={lb} a={a:02x?} b={b:02x?}");
                        assert_eq!(out.em, me.mask(imm), "{label} pcmpestrm imm={imm:#04x} la={la} lb={lb} a={a:02x?} b={b:02x?}");
                        assert_eq!(
                            [out.ez, out.ec, out.es, out.eo, out.ea],
                            me.flags(),
                            "{label} pcmpestr* flags imm={imm:#04x} la={la} lb={lb} a={a:02x?} b={b:02x?}"
                        );
                        pair += 1;
                    }
                }
            }
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct PressureOut {
        gprs: [u64; 8],
        vecs: [[u8; 16]; 8],
        results: [i32; 8],
    }

    type PressureKernel = unsafe extern "C" fn(*const u64, *const [u8; 16], *mut PressureOut);

    pub fn run_register_pressure() {
        assert!(std::arch::is_x86_feature_detected!("sse4.2"), "host CPU lacks SSE4.2");
        let has_avx = std::arch::is_x86_feature_detected!("avx");
        // Keep 8 live GPRs (forcing live values into rax/rcx/rdx and callee-saved regs)
        // and 8 live XMM vectors (forcing live values into xmm0..xmm7) across back-to-back
        // explicit & implicit pcmpstr calls, including aliased inputs (a == b, la == lb).
        let build = |features: &str| {
            let attrs = if features.is_empty() { String::new() } else { format!(" target_features \"{features}\"") };
            let ir = format!(
                r#"
decl @__forge_x86_pcmpestrm_76(v128, i32, v128, i32) -> v128 import
decl @__forge_x86_pcmpestri_12(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestrz_12(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestrc_12(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestrs_12(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestro_12(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpestra_12(v128, i32, v128, i32) -> i32 import
decl @__forge_x86_pcmpistrm_64(v128, v128) -> v128 import
decl @__forge_x86_pcmpistri_8(v128, v128) -> i32 import
func @pressure(ptr, ptr, ptr) export{attrs} {{
block0(gp: ptr, vp: ptr, out: ptr):
  g0 = load.i64 gp
  g1 = load.i64 gp+8
  g2 = load.i64 gp+16
  g3 = load.i64 gp+24
  g4 = load.i64 gp+32
  g5 = load.i64 gp+40
  g6 = load.i64 gp+48
  g7 = load.i64 gp+56
  v0 = load.v128 vp
  v1 = load.v128 vp+16
  v2 = load.v128 vp+32
  v3 = load.v128 vp+48
  v4 = load.v128 vp+64
  v5 = load.v128 vp+80
  v6 = load.v128 vp+96
  v7 = load.v128 vp+112
  la = trunc.i32 g0
  lb = trunc.i32 g1
  m0 = call @__forge_x86_pcmpestrm_76(v0, la, v1, lb)
  i0 = call @__forge_x86_pcmpestri_12(v0, la, v1, lb)
  z0 = call @__forge_x86_pcmpestrz_12(v0, la, v1, lb)
  c0 = call @__forge_x86_pcmpestrc_12(v0, la, v1, lb)
  s0 = call @__forge_x86_pcmpestrs_12(v0, la, v1, lb)
  o0 = call @__forge_x86_pcmpestro_12(v0, la, v1, lb)
  a0 = call @__forge_x86_pcmpestra_12(v0, la, v1, lb)
  ; Aliased inputs: same vector and same length in both positions.
  m1 = call @__forge_x86_pcmpistrm_64(v2, v2)
  i1 = call @__forge_x86_pcmpistri_8(v2, v2)
  i2 = call @__forge_x86_pcmpestri_12(v3, la, v3, la)
  ; Preserve every live GPR and XMM vector across all calls above.
  store g0, out
  store g1, out+8
  store g2, out+16
  store g3, out+24
  store g4, out+32
  store g5, out+40
  store g6, out+48
  store g7, out+56
  store v0, out+64
  store v1, out+80
  store v2, out+96
  store v3, out+112
  store v4, out+128
  store v5, out+144
  store m0, out+160
  store m1, out+176
  store i0, out+192
  store z0, out+196
  store c0, out+200
  store s0, out+204
  store o0, out+208
  store a0, out+212
  store i1, out+216
  store i2, out+220
  ; Keep v6 and v7 live past the pcmpstr sequence too.
  x = vbxor.i64x2 v6, v7
  y = extractlane.i64x2 x, 0
  g7x = bxor g7, y
  store g7x, out+56
  return
}}
"#
            );
            compile_ir(HOST, &ir)
        };

        let gprs: [u64; 8] = [
            0x1111_2222_0000_0003, // la = 3
            0x3333_4444_0000_000F, // lb = 15
            0x5555_6666_7777_8888,
            0x9999_AAAA_BBBB_CCCC,
            0xDDDD_EEEE_FFFF_0123,
            0x0123_4567_89AB_CDEF,
            0xFEDC_BA98_7654_3210,
            0x0F0E_0D0C_0B0A_0908,
        ];
        let vecs: [[u8; 16]; 8] = [
            str16(b"\r\n\t ignore this "),
            str16(b"Split \r\n\t line  "),
            str16(b"abcd\0efgh"),
            str16(b"xyz1234567890123"),
            [0x44; 16],
            [0x55; 16],
            [0x66; 16],
            [0x77; 16],
        ];
        let expected_v6_xor_v7 = u64::from_le_bytes([0x66 ^ 0x77; 8]);

        let sets: &[&str] = if has_avx { &["", "avx"] } else { &[""] };
        for &feat in sets {
            let cf = build(feat);
            let f: PressureKernel = map_code(&cf);
            let mut out = PressureOut::default();
            unsafe { f(gprs.as_ptr(), vecs.as_ptr(), &mut out) };

            assert_eq!(&out.gprs[..7], &gprs[..7], "feat={feat}: live GPRs corrupted");
            assert_eq!(out.gprs[7], gprs[7] ^ expected_v6_xor_v7, "feat={feat}: live v6/v7/g7 corrupted");
            assert_eq!(&out.vecs[..6], &vecs[..6], "feat={feat}: live XMMs corrupted");

            let me = model(&vecs[0], &vecs[1], Some((3, 15)), 12);
            assert_eq!(out.vecs[6], model(&vecs[0], &vecs[1], Some((3, 15)), 76).mask(76));
            assert_eq!(out.vecs[7], model(&vecs[2], &vecs[2], None, 64).mask(64));
            let flags = me.flags();
            assert_eq!(
                out.results,
                [
                    me.index(12),
                    flags[0],
                    flags[1],
                    flags[2],
                    flags[3],
                    flags[4],
                    model(&vecs[2], &vecs[2], None, 8).index(8),
                    model(&vecs[3], &vecs[3], Some((3, 3)), 12).index(12),
                ],
                "feat={feat}: pcmpstr results under register pressure mismatch"
            );
        }
    }

    #[cfg(unix)]
    mod pages {
        use std::ffi::c_void;

        pub const READ_EXECUTE: i32 = 5;

        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        }

        pub fn new(len: usize) -> *mut u8 {
            let map_anon = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
            let at = unsafe { mmap(std::ptr::null_mut(), len, 3, 2 | map_anon, -1, 0) };
            assert!(at.addr() != usize::MAX, "mmap: {}", std::io::Error::last_os_error());
            at.cast()
        }

        pub unsafe fn protect(at: *mut u8, len: usize, access: i32) {
            let failed = unsafe { mprotect(at.cast(), len, access) };
            assert_eq!(failed, 0, "mprotect: {}", std::io::Error::last_os_error());
        }
    }

    #[cfg(windows)]
    mod pages {
        use std::ffi::c_void;

        pub const READ_EXECUTE: u32 = 0x20;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut c_void, len: usize, kind: u32, access: u32) -> *mut c_void;
            fn VirtualProtect(addr: *mut c_void, len: usize, access: u32, old: *mut u32) -> i32;
        }

        pub fn new(len: usize) -> *mut u8 {
            let at = unsafe { VirtualAlloc(std::ptr::null_mut(), len, 0x3000, 0x04) };
            assert!(!at.is_null(), "VirtualAlloc: {}", std::io::Error::last_os_error());
            at.cast()
        }

        pub unsafe fn protect(at: *mut u8, len: usize, access: u32) {
            let mut old = 0;
            let done = unsafe { VirtualProtect(at.cast(), len, access, &mut old) };
            assert!(done != 0, "VirtualProtect: {}", std::io::Error::last_os_error());
        }
    }
}
