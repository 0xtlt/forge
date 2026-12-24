//! Consolidated AVX, AVX2, FMA3, AVX-512, and SIMD vector lowering/execution tests.

mod common;

use std::fmt::Write as _;

use common::{
    DARWIN, DisLine, LINUX, VZEROUPPER, WIN64, compile, compile_for, compile_mod_fast, compile_named,
    count, count_vzeroupper, disasm_llvm, disasm_objdump, has, image, parse_verify, run_c_asm,
    try_compile, try_compile_named,
};
use forge_codegen::{CodegenError, CompiledFunction, UnwindInfo};

/// Checks that a Win64 unwind record includes at least one `UWOP_SAVE_XMM128` for `xmm6..=15`.
fn assert_win64_xmm_save(unwind: &UnwindInfo) {
    let UnwindInfo::WindowsX64 { ref record, .. } = *unwind else { panic!("expected WindowsX64 unwind info") };
    let (n, mut i, mut saw) = (record[2] as usize, 0, false);
    while i < n {
        let (op, info) = (record[4 + 2 * i + 1] & 0x0f, record[4 + 2 * i + 1] >> 4);
        match op {
            8 => { assert!((6..=15).contains(&info), "unexpected saved xmm{info}"); saw = true; i += 2; }
            9 => { saw = true; i += 3; }
            1 => i += if info == 0 { 2 } else { 3 },
            _ => i += 1,
        }
    }
    assert!(saw, "expected UWOP_SAVE_XMM128 for xmm6..15 in {record:02x?}");
}

// ========================================================================= AVX-512 ZMM

mod avx512 {
    use super::*;

    const F: &str = "target_features \"avx512f\"";
    const FULL: &str = "target_features \"avx512f,avx512vl,avx512bw,avx512dq\"";

    fn listing(lines: &[DisLine]) -> String { lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n") }
    fn has_op(lines: &[DisLine], m: &str, opd: &str) -> bool { lines.iter().any(|l| l.text.split(' ').next() == Some(m) && l.text.contains(opd)) }
    fn assert_clean(tag: &str, lines: &[DisLine]) {
        for l in lines {
            assert!(!l.text.is_empty() && !l.text.contains("<unknown>") && !l.text.contains("(bad)"), "{tag}: undecodable at {:#x}:\n{}", l.addr, listing(lines));
            if l.bytes.first() == Some(&0x62) {
                assert_eq!((l.bytes[3] >> 5) & 3, 2, "{tag}: EVEX not EVEX.512 at {:#x}: {}\n{}", l.addr, l.text, listing(lines));
            }
        }
    }
    fn expect(tag: &str, cf: &CompiledFunction, want: &[(&str, &str)]) -> Option<Vec<DisLine>> {
        let lines = disasm_llvm(&format!("zmm-{tag}"), &cf.code)?;
        assert_clean(tag, &lines);
        for (m, opd) in want { assert!(has_op(&lines, m, opd), "{tag}: expected `{m} ..{opd}..` in:\n{}", listing(&lines)); }
        Some(lines)
    }
    fn disasm(tag: &str, cf: &CompiledFunction) -> Option<Vec<DisLine>> { disasm_llvm(&format!("zmm-{tag}"), &cf.code) }
    fn loop_body(lines: &[DisLine]) -> &[DisLine] {
        let target = |l: &DisLine| {
            let (m, rest) = l.text.split_once(' ')?;
            (m.starts_with('j') && m != "jmp").then_some(())?;
            u64::from_str_radix(rest.split_whitespace().next()?.trim_start_matches("0x"), 16).ok()
        };
        let (end, start) = lines.iter().enumerate().rev().find_map(|(k, l)| target(l).filter(|&t| t < l.addr).map(|t| (k, t))).expect("loop");
        &lines[lines.iter().position(|l| l.addr == start).expect("head")..=end]
    }
    fn is_reg_move(l: &DisLine) -> bool {
        let mut w = l.text.split([' ', ',']).filter(|s| !s.is_empty());
        w.next().unwrap_or("").starts_with("vmov") && w.all(|s| s.starts_with("xmm") || s.starts_with("ymm") || s.starts_with("zmm"))
    }
    fn pressure(n: usize, feat: &str) -> String {
        let mut ir = format!("func @press(i64) export {feat} {{\nblock0(p: i64):\n");
        for i in 0..n { writeln!(ir, "  v{i} = load.v512 p+{}", i * 64).unwrap(); }
        for i in 0..n { writeln!(ir, "  w{i} = vfmul.f32x16 v{i}, v{}", (i + 1) % n).unwrap(); }
        for i in 0..n { writeln!(ir, "  store w{i}, p+{}", 4096 + i * 64).unwrap(); }
        ir + "  return\n}\n"
    }
    fn zmm_spills(lines: &[DisLine]) -> usize {
        lines.iter().filter(|l| l.text.starts_with("vmov") && (l.text.contains("zmmword ptr [rsp") || l.text.contains("zmmword ptr [rbp"))).count()
    }

    #[test]
    fn v512_gating_loads_stores_and_spills() {
        let templates = [
            "func @p(v512) -> v512 export {feat} {\nblock0(v0: v512):\n  return v0\n}\n",
            "func @w(i32) -> i32 export {feat} {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n",
            "func @m(i64) export {feat} {\nblock0(p: i64):\n  v0 = load.v512 p\n  store v0, p+64\n  return\n}\n",
            "func @c(i64) -> f64 export {feat} {\nblock0(p: i64):\n  a = load.v256 p\n  b = vconcat a, a\n  c = vfadd.f64x8 b, b\n  d = vreduce_fadd.f64x8 c\n  return d\n}\n",
        ];
        for triple in [LINUX, DARWIN, WIN64] {
            for tmpl in templates {
                for feat in ["target_features \"avx2\"", "target_features \"avx2,fma,f16c,bmi2\""] {
                    match try_compile(triple, &tmpl.replace("{feat}", feat)) {
                        Err(CodegenError::Unsupported(why)) => assert!(why.contains("avx512f"), "{triple} {feat}: {why}"),
                        other => panic!("{triple} {feat}: expected Unsupported, got {other:?}"),
                    }
                }
                for feat in [F, FULL] {
                    expect(&format!("gate-{}", triple.split('-').nth(2).unwrap()), &compile_for(triple, &tmpl.replace("{feat}", feat)), &[]);
                }
            }
        }
        // Basic ZMM loads/stores/moves + vzeroupper
        let copy = format!("func @copy(i64, i64) export {F} {{\nblock0(src: i64, dst: i64):\n  a = load.v512 src\n  b = load.v512 src+64\n  store b, dst\n  store a, dst+64\n  return\n}}\n");
        for triple in [LINUX, WIN64] {
            let cf = compile_for(triple, &copy);
            assert_eq!(count_vzeroupper(&cf.code), 1, "{triple}");
            expect("copy", &cf, &[("vmovdqu64", "zmmword ptr"), ("vmovdqu64", "+ 0x40]")]);
        }
        // 20 live v512 across a call: 64B unaligned spills, no aligned mem access, no Win64 RSP realign.
        let mut ir = format!("decl @barrier() import\nfunc @spill20(i64, i64) export {F} {{\nblock0(src: i64, dst: i64):\n");
        for i in 0..20 { writeln!(ir, "  v{i} = load.v512 src+{}", i * 64).unwrap(); }
        writeln!(ir, "  call @barrier()\n  a0 = viadd.i32x16 v0, v1").unwrap();
        for i in 2..20 { writeln!(ir, "  a{} = viadd.i32x16 a{}, v{i}", i - 1, i - 2).unwrap(); }
        ir.push_str("  store a18, dst\n  return\n}\n");
        for triple in [LINUX, WIN64] {
            let cf = compile_for(triple, &ir);
            assert!(count_vzeroupper(&cf.code) >= 2, "{triple}");
            if triple == WIN64 { assert!(matches!(cf.unwind, UnwindInfo::WindowsX64 { ref record, .. } if !record.is_empty())); }
            let Some(lines) = expect("spill20", &cf, &[("vpaddd", "zmm")]) else { continue };
            let spills = lines.iter().filter(|l| l.text.starts_with("vmovups") && l.text.contains("zmmword ptr") && (l.text.contains("[rsp") || l.text.contains("[rbp"))).count();
            assert!(spills >= 10, "{triple}:\n{}", listing(&lines));
            assert!(!lines.iter().any(|l| (l.text.starts_with("vmovaps") || l.text.starts_with("vmovdqa")) && l.text.contains("ptr")));
            if triple == WIN64 { assert!(!lines.iter().any(|l| l.text.starts_with("and") && l.text.contains("rsp"))); }
        }
    }

    #[test]
    fn pressure_and_upper_register_allocation() {
        for (n, feat, want_spills) in [(36, FULL, true), (18, F, true), (18, FULL, false)] {
            let ir = pressure(n, feat);
            for triple in [LINUX, WIN64] {
                let cf = compile_for(triple, &ir);
                let Some(lines) = expect("press", &cf, &[("vmulps", "zmm")]) else { continue };
                if want_spills { assert!(zmm_spills(&lines) > 0, "{triple} {n}:\n{}", listing(&lines)); }
                else {
                    assert_eq!(zmm_spills(&lines), 0, "{triple}:\n{}", listing(&lines));
                    assert!(lines.iter().any(|l| l.text.starts_with("vmulps") && (16..32).any(|k| l.text.contains(&format!("zmm{k}")))));
                }
            }
        }
        // Mixed VEX-only + EVEX on 24 live v256 values across a call.
        let n = 24;
        let mut ir = format!("decl @barrier() import\ndecl @__forge_x86_vpsignd_256(v256, v256) -> v256 import\ndecl @__forge_x86_vpblendd_256_90(v256, v256) -> v256 import\ndecl @__forge_x86_vpblendd_256_48(v256, v256) -> v256 import\nfunc @mix(i64) export {FULL} {{\nblock0(p: i64):\n");
        for i in 0..n { writeln!(ir, "  v{i} = load.v256 p+{}", i * 32).unwrap(); }
        for i in 0..n { writeln!(ir, "  a{i} = viadd.i64x4 v{i}, v{}", (i + 1) % n).unwrap(); }
        for i in 0..n / 2 { writeln!(ir, "  b{i} = call @__forge_x86_vpsignd_256(v{}, v{})", 2 * i, 2 * i + 1).unwrap(); }
        for i in 0..n { writeln!(ir, "  c{i} = call @__forge_x86_vpblendd_256_90(a{i}, a{})", (i + 3) % n).unwrap(); }
        ir.push_str("  k0 = iconst.i64 0\n  z = splat.i64x4 k0\n");
        for i in 0..n { writeln!(ir, "  d{i} = call @__forge_x86_vpblendd_256_48(z, a{i})").unwrap(); }
        ir.push_str("  call @barrier()\n");
        for i in 0..n / 2 { writeln!(ir, "  store b{i}, p+{}", 1024 + i * 32).unwrap(); }
        for i in 0..n { writeln!(ir, "  store c{i}, p+{}\n  store d{i}, p+{}\n  store a{i}, p+{}", 4096 + i * 32, 8192 + i * 32, 2048 + i * 32).unwrap(); }
        ir.push_str("  return\n}\n");
        if let Some(lines) = disasm("upper-mix", &compile_for(LINUX, &ir)) {
            let upper = |t: &str| (16..32).find(|k| t.contains(&format!("mm{k}")));
            assert!(lines.iter().any(|l| l.text.starts_with("vpsignd")) && lines.iter().any(|l| upper(&l.text).is_some()));
            for l in lines.iter().filter(|l| l.text.starts_with("vpsignd") || l.text.starts_with("vpblendd")) {
                assert!(upper(&l.text).is_none(), "VEX-only on upper: {}", l.text);
            }
            assert!(lines.iter().any(|l| l.text.starts_with("vpternlogq") && upper(&l.text).is_some()));
            assert!(lines.iter().any(|l| l.text.starts_with("vpand") && l.text.contains("[rip") && upper(&l.text).is_some()));
            let call = lines.iter().position(|l| l.text.starts_with("call")).expect("call");
            let mut written = [false; 32];
            for l in &lines[call + 1..] {
                let Some((_, ops)) = l.text.split_once(' ') else { continue };
                for (k, o) in ops.split(',').map(str::trim).enumerate() {
                    let Some(r) = upper(o) else { continue };
                    if k == 0 && !o.contains("ptr") { written[r] = true; } else { assert!(written[r], "ymm{r} read before write: {}", l.text); }
                }
            }
        }
        // Global AVX-512VL upper xmm pressure across fast & opt on SysV & Win64.
        let mut body = String::new();
        for i in 0..20 { writeln!(body, "  v{i} = load.v256 p+{}", i * 32).unwrap(); }
        body.push_str("  c_lo = vconst 0x0102030405060708, 0x1112131415161718\n  c_hi = vconst 0x2122232425262728, 0x3132333435363738\n  c0 = vconcat c_lo, c_hi\n  z_h = vconst 0, 0\n  z0 = vconcat z_h, z_h\n  o_h = vconst -1, -1\n  o0 = vconcat o_h, o_h\n");
        for i in 0..20 {
            let prev = if i == 0 { "c0".into() } else { format!("s{}", i - 1) };
            writeln!(body, "  t{i} = viadd.i64x4 v{i}, {prev}\n  s{i} = vbxor.i64x4 t{i}, o0").unwrap();
        }
        body.push_str("  acc = vbxor.i64x4 s19, z0\n");
        for i in 0..20 { writeln!(body, "  acc{i} = viadd.i64x4 {}, v{i}", if i == 0 { "acc".into() } else { format!("acc{}", i - 1) }).unwrap(); }
        body.push_str("  lo = vhalf.lo acc19\n  hi = vhalf.hi acc18\n  cat = vconcat lo, hi\n  bl = call @__forge_x86_vpblendd_256_170(cat, acc17)\n  store bl, p+640\n");
        let m = parse_verify(&format!("decl @__forge_x86_vpblendd_256_170(v256, v256) -> v256 import\nfunc @upper_pressure(i64) export {FULL} {{\nblock0(p: i64):\n{body}  return\n}}\n"));
        for triple in [LINUX, WIN64] {
            for fast in [false, true] {
                let cf = compile_mod_fast(&m, None, triple, fast).unwrap();
                if let Some(lines) = disasm(&format!("up-{triple}-{fast}"), &cf) {
                    assert!(lines.iter().any(|l| (16..32).any(|k| l.text.contains(&format!("ymm{k}")))), "{triple} fast={fast}");
                }
            }
        }
    }

    #[test]
    fn blend_zero_shift_one_vconcat_vhalf_and_constants() {
        for (args, imm) in [("z, a", 48), ("a, z", 3)] {
            let cf = compile_for(LINUX, &format!("decl @__forge_x86_vpblendd_256_{imm}(v256, v256) -> v256 import\nfunc @b(v256) -> v256 export {FULL} {{\nblock0(a: v256):\n  k = iconst.i64 0\n  z = splat.i64x4 k\n  r = call @__forge_x86_vpblendd_256_{imm}({args})\n  return r\n}}\n"));
            if let Some(lines) = disasm(&format!("bz-{imm}"), &cf) {
                let n = |m: &str| lines.iter().filter(|l| l.text.starts_with(m)).count();
                assert_eq!((n("vpblendd"), n("vpand"), n("vpxor") + n("vxorps") + n("vmov")), (0, 1, 0));
                assert!(lines.iter().any(|l| l.text.starts_with("vpand") && l.text.contains("[rip")));
            }
        }
        for (ty, lane, shape, add) in [("v128", "i64", "i64x2", "vpaddq"), ("v256", "i32", "i32x8", "vpaddd"), ("v512", "i16", "i16x32", "vpaddw"), ("v512", "i64", "i64x8", "vpaddq")] {
            for (k, want) in [(1, add), (2, "vpsll")] {
                let cf = compile_for(LINUX, &format!("func @s({ty}) -> {ty} export {FULL} {{\nblock0(a: {ty}):\n  k = iconst.{lane} {k}\n  s = splat.{shape} k\n  r = vishl.{shape} a, s\n  return r\n}}\n"));
                if let Some(lines) = disasm(&format!("shl-{shape}-{k}"), &cf) {
                    assert!(lines.iter().any(|l| l.text.starts_with(want)) && lines.iter().any(|l| l.text.starts_with("vpsll")) == (k != 1));
                }
            }
        }
        let cat = compile_for(LINUX, &format!("func @cat(v256, v256) -> v512 export {F} {{\nblock0(a: v256, b: v256):\n  c = vconcat a, b\n  return c\n}}\n"));
        assert_eq!(count_vzeroupper(&cat.code), 0);
        expect("cat", &cat, &[("vinserti64x4", "zmm0, zmm0, ymm1, 0x1")]);
        expect("hi", &compile_for(LINUX, &format!("func @hi(v512) -> v256 export {F} {{\nblock0(a: v512):\n  h = vhalf.hi a\n  return h\n}}\n")), &[("vextracti64x4", "ymm0, zmm0, 0x1")]);
        if let Some(lines) = disasm("lo", &compile_for(LINUX, &format!("func @lo(v512) -> v256 export {F} {{\nblock0(a: v512):\n  h = vhalf.lo a\n  return h\n}}\n"))) {
            assert_clean("lo", &lines);
            assert!(!lines.iter().any(|l| l.text.contains("zmm")));
        }
        expect("quarter", &compile_for(LINUX, &format!("func @q(v512) -> v128 export {F} {{\nblock0(a: v512):\n  h = vhalf.hi a\n  q = vhalf.hi h\n  return q\n}}\n")), &[("vextracti32x4", "xmm0, zmm0, 0x3")]);

        // 512-bit constants
        for (c, tag, m, opd) in [(0, "zero", "vpxord", "zmm"), (-1, "ones", "vpternlogd", "0xff"), (7, "bcast", "vbroadcasti32x4", "xmmword ptr [rip")] {
            expect(tag, &compile_for(LINUX, &format!("func @k(i64) export {F} {{\nblock0(p: i64):\n  c = iconst.i32 {c}\n  v = splat.i32x16 c\n  store v, p\n  return\n}}\n")), &[(m, opd)]);
        }
        let full = format!("func @k(i64) export {F} {{\nblock0(p: i64):\n  a = vconst 0x0706050403020100, 0x0f0e0d0c0b0a0908\n  b = vconst 0x1716151413121110, 0x1f1e1d1c1b1a1918\n  c = vconst 0x2726252423222120, 0x2f2e2d2c2b2a2928\n  d = vconst 0x3736353433323130, 0x3f3e3d3c3b3a3938\n  ab = vconcat a, b\n  cd = vconcat c, d\n  v = vconcat ab, cd\n  store v, p\n  return\n}}\n");
        let literal: Vec<u8> = (0..64).collect();
        for triple in [LINUX, WIN64] {
            let cf = compile_for(triple, &full);
            let [c] = &cf.constants[..] else { panic!("{triple}: {:?}", cf.constants) };
            assert_eq!((&c.bytes, c.align, c.refs.len()), (&literal, 64, 1));
            assert!(cf.align < 64);
            expect("literal", &cf, &[("vmovdqu64", "zmmword ptr [rip")]);
        }
    }

    #[test]
    fn lane_ops_f_only_fallback_compares_and_reductions() {
        let ops = [
            ("viadd.i32x16", "vpaddd"), ("viadd.i8x64", "vpaddb"), ("visub.i64x8", "vpsubq"), ("visub.i16x32", "vpsubw"),
            ("vimul.i32x16", "vpmulld"), ("vimul.i16x32", "vpmullw"), ("vimul.i64x8", "vpmullq"), ("vband.i64x8", "vpandq"),
            ("vbor.i32x16", "vporq"), ("vbxor.i8x64", "vpxorq"), ("vsmin.i32x16", "vpminsd"), ("vumax.i64x8", "vpmaxuq"),
            ("vsmax.i8x64", "vpmaxsb"), ("vfadd.f32x16", "vaddps"), ("vfsub.f64x8", "vsubpd"), ("vfmul.f32x16", "vmulps"), ("vfdiv.f64x8", "vdivpd"),
        ];
        let mut ir = format!("func @ops(i64) export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n");
        for (i, (op, _)) in ops.iter().enumerate() { writeln!(ir, "  r{i} = {op} a, b\n  store r{i}, p+{}", 128 + 64 * i).unwrap(); }
        let n = ops.len();
        writeln!(ir, "  s = vsqrt.f32x16 a\n  store s, p+{}\n  k = iconst.i32 3\n  ks = splat.i32x16 k\n  t = vsshr.i32x16 a, ks\n  store t, p+{}\n  u = vishl.i64x8 a, b\n  store u, p+{}\n  x = vbnot.i64x8 a\n  y = vband.i64x8 x, b\n  store y, p+{}\n  return\n}}", 128 + 64 * n, 192 + 64 * n, 256 + 64 * n, 320 + 64 * n).unwrap();
        let mut want: Vec<(&str, &str)> = ops.iter().map(|&(_, m)| (m, "zmm")).collect();
        want.extend([("vsqrtps", "zmm"), ("vpsrad", "zmm"), ("vpsllvq", "zmm"), ("vpandnq", "zmm")]);
        for triple in [LINUX, WIN64] { expect("ops", &compile_for(triple, &ir), &want); }

        // F-only fallback without BW/DQ
        let cf = compile_for(LINUX, &format!("func @f(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = viadd.i8x64 a, b\n  store c, p+128\n  d = vimul.i64x8 a, b\n  store d, p+192\n  e = vicmp.i16x32 eq a, b\n  store e, p+256\n  return\n}}\n"));
        if let Some(lines) = expect("f-only", &cf, &[("vpaddb", "ymm"), ("vinserti64x4", "zmm"), ("vpmuludq", "zmm"), ("vpcmpeqw", "ymm")]) {
            for bw_dq in ["vpmullq", "vpmovm2", "vpaddb zmm", "vpcmpw", "vpcmpeqw zmm"] { assert!(!lines.iter().any(|l| l.text.contains(bw_dq)), "{bw_dq}"); }
        }
        // Compares, selects, bitmasks, lanes & reductions
        let cmp_ir = |feat: &str| format!("func @c(i64) -> i32 export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  m = vicmp.i32x16 slt a, b\n  store m, p+128\n  f = vfcmp.f64x8 lt a, b\n  store f, p+192\n  s = vselect m, a, b\n  store s, p+256\n  k = vbitmask.i32x16 a\n  return k\n}}\n");
        expect("cmp-full", &compile_for(LINUX, &cmp_ir(FULL)), &[("vpcmpltd", "k1, zmm"), ("vpmovm2d", "zmm"), ("vcmpltpd", "k1, zmm"), ("vpternlogq", "0xca"), ("vpmovd2m", "k1, zmm"), ("kmovw", "k1")]);
        expect("cmp-f", &compile_for(LINUX, &cmp_ir(F)), &[("vpcmpltd", "k1, zmm"), ("vpternlogd", "{k1} {z}"), ("vcmpltpd", "k1, zmm"), ("kmovw", "k1")]);
        expect("lanes", &compile_for(LINUX, &format!("func @l(i64, i32) -> i32 export {F} {{\nblock0(p: i64, x: i32):\n  a = load.v512 p\n  e = extractlane.i32x16 a, 13\n  b = insertlane.i32x16 a, x, 6\n  store b, p+64\n  s = vreduce_iadd.i32x16 a\n  t = iadd.i32 e, s\n  return t\n}}\n")), &[("vextracti32x4", "0x3"), ("vpextrd", "0x1"), ("vinserti32x4", "0x1")]);
    }

    #[test]
    fn sysv_win64_m512_abi_vzeroupper_and_blocks() {
        // SysV caller + callee with 10 v512 args
        let cf = compile_for(LINUX, &format!("decl @many(v512, v512, v512, v512, v512, v512, v512, v512, v512, v512) -> v512 import\nfunc @caller(v512) -> v512 export {F} {{\nblock0(v: v512):\n  r = call @many(v, v, v, v, v, v, v, v, v, v)\n  return r\n}}\n"));
        assert_eq!(count_vzeroupper(&cf.code), 0);
        if let Some(lines) = expect("sysv-many", &cf, &[("vmovdqu64", "zmmword ptr [rsp + 0x40]")]) {
            assert!(lines.iter().any(|l| l.text.starts_with("and rsp") && (l.text.contains("-0x40") || l.text.contains("0xffffffffffffffc0"))));
        }
        let callee = compile_for(LINUX, &format!("func @callee(v512, v512, v512, v512, v512, v512, v512, v512, v512, v512) -> v512 export {F} {{\nblock0(a0: v512, a1: v512, a2: v512, a3: v512, a4: v512, a5: v512, a6: v512, a7: v512, a8: v512, a9: v512):\n  x = vbxor.i64x8 a0, a8\n  y = vbxor.i64x8 x, a9\n  z = vbxor.i64x8 y, a7\n  return z\n}}\n"));
        assert_eq!(count_vzeroupper(&callee.code), 0);
        expect("sysv-callee", &callee, &[("vpxorq", "zmm0"), ("vpternlogq", "0x96")]);

        // Win64 by-ref v512 + xmm6..15 unwind save + callee side
        let w = compile_for(WIN64, &format!("decl @consume(v512) -> v512 import\nfunc @w(v512, i64) -> v512 export {F} {{\nblock0(a: v512, p: i64):\n  v0 = load.v512 p\n  v1 = load.v512 p+64\n  v2 = load.v512 p+128\n  v3 = load.v512 p+192\n  v4 = load.v512 p+256\n  v5 = load.v512 p+320\n  v6 = load.v512 p+384\n  v7 = load.v512 p+448\n  r = call @consume(a)\n  s0 = viadd.i32x16 v0, v1\n  s1 = viadd.i32x16 v2, v3\n  s2 = viadd.i32x16 v4, v5\n  s3 = viadd.i32x16 v6, v7\n  s4 = viadd.i32x16 s0, s1\n  s5 = viadd.i32x16 s2, s3\n  s6 = viadd.i32x16 s4, s5\n  out = viadd.i32x16 s6, r\n  return out\n}}\n"));
        assert_eq!(count_vzeroupper(&w.code), 1);
        assert_win64_xmm_save(&w.unwind);
        if let Some(lines) = expect("win64-byref", &w, &[("vmovdqu64", "zmmword ptr [rdx]")]) {
            assert!(lines.iter().any(|l| l.text.starts_with("and") && !l.text.contains("rsp") && (l.text.contains("-0x40") || l.text.contains("0xffffffffffffffc0"))));
            assert!(!lines.iter().any(|l| l.text.starts_with("and") && l.text.contains("rsp")));
        }
        let wc = compile_for(WIN64, &format!("func @id(v512) -> v512 export {F} {{\nblock0(a: v512):\n  b = viadd.i64x8 a, a\n  return b\n}}\n"));
        assert_eq!(count_vzeroupper(&wc.code), 0);
        expect("win64-callee", &wc, &[("vmovdqu64", "zmmword ptr [rcx]"), ("vpaddq", "zmm0")]);

        // Variadic v512: ABI error on SysV/Darwin, valid on Win64.
        let va = format!("decl @vf(i64, ... v512) import\nfunc @c(i64) export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  call @vf(p, v)\n  return\n}}\n");
        for triple in [LINUX, DARWIN] {
            match try_compile(triple, &va) { Err(CodegenError::Abi(w)) => assert!(w.contains("512"), "{triple}: {w}"), other => panic!("{triple}: {other:?}") }
        }
        compile_for(WIN64, &va);

        // vzeroupper rules around zmm code
        assert_eq!(count_vzeroupper(&compile_for(LINUX, &format!("func @r(i64) -> i32 export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  x = extractlane.i32x16 v, 1\n  return x\n}}\n")).code), 1);
        assert_eq!(count_vzeroupper(&compile_for(LINUX, &format!("func @r(i64) -> v512 export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  return v\n}}\n")).code), 0);
        assert_eq!(count_vzeroupper(&compile_for(LINUX, &format!("decl @ext() import\nfunc @c(i64) export {F} {{\nblock0(p: i64):\n  v = load.v512 p\n  store v, p+64\n  call @ext()\n  store v, p+128\n  return\n}}\n")).code), 2);
        assert!(count_vzeroupper(&compile_for(LINUX, &format!("decl @get() -> v512 import\nfunc @c(i64) -> i32 export {F} {{\nblock0(p: i64):\n  v = call @get()\n  store v, p\n  z = iconst.i32 0\n  return z\n}}\n")).code) >= 1);
        assert_eq!(count_vzeroupper(&compile_for(LINUX, &format!("func @s(i64) -> i64 export {F} {{\nblock0(p: i64):\n  return p\n}}\n")).code), 0);

        // v512 through block params and 64B stack slots
        let blk = format!("func @b(i64, i32) export {F} {{\n  ss0 = slot 64 align 64\nblock0(p: i64, n: i32):\n  a = load.v512 p\n  b = load.v512 p+64\n  z = iconst.i32 0\n  c = icmp ne n, z\n  brif c, block1(a), block2(b)\nblock1(x: v512):\n  y = viadd.i64x8 x, a\n  jump block2(y)\nblock2(w: v512):\n  q = stack_addr ss0\n  store w, q\n  r = load.v512 q\n  store r, p+128\n  return\n}}\n");
        for triple in [LINUX, WIN64] {
            let cf = compile_for(triple, &blk);
            assert!(count_vzeroupper(&cf.code) >= 1);
            expect("blocks", &cf, &[("vpaddq", "zmm"), ("vmovdqu64", "zmmword ptr")]);
        }
    }

    #[test]
    fn mask_pseudo_ops_vl_compares_and_blended_masks() {
        let ir = format!(r#"decl @__forge_x86_vpcompressd_512(v512, v512, i16) -> v512 import
decl @__forge_x86_vpexpandq_512(v512, v512, i8) -> v512 import
decl @__forge_x86_vpblendmb_512(i64, v512, v512) -> v512 import
decl @__forge_x86_vpcmpub_mask_512_6(v512, v512) -> i64 import
decl @__forge_x86_vpcmpd_mask_512_1(v512, v512) -> i16 import
decl @__forge_x86_vpmovsdb_512(v512, v128, i16) -> v128 import
decl @__forge_x86_vpmovqw_512(v512, v128, i8) -> v128 import
decl @__forge_x86_maskload_epi32_512(i64, i16, v512) -> v512 import
decl @__forge_x86_maskload_epi8_512(i64, i64, v512) -> v512 import
decl @__forge_x86_maskstore_epi16_512(i64, i32, v512) import
decl @__forge_x86_vpternlogq_512_150(v512, v512, v512) -> v512 import
decl @__forge_x86_vpermi2d_512(v512, v512, v512) -> v512 import
decl @__forge_x86_vpermvarw_512(v512, v512) -> v512 import
func @masks(i64, i64, i16, i8) -> i64 export {FULL} {{
block0(p: i64, m64: i64, m16: i16, m8: i8):
  a = load.v512 p
  b = load.v512 p+64
  z128 = vconst 0, 0
  z256 = vconcat z128, z128
  zero = vconcat z256, z256
  c0 = call @__forge_x86_vpcompressd_512(a, b, m16)
  c1 = call @__forge_x86_vpcompressd_512(b, zero, m16)
  e0 = call @__forge_x86_vpexpandq_512(c0, c1, m8)
  bl = call @__forge_x86_vpblendmb_512(m64, e0, a)
  k = call @__forge_x86_vpcmpub_mask_512_6(bl, b)
  kd = call @__forge_x86_vpcmpd_mask_512_1(a, bl)
  n0 = call @__forge_x86_vpmovsdb_512(bl, z128, kd)
  x = load.v128 p+128
  n1 = call @__forge_x86_vpmovqw_512(a, x, m8)
  store n0, p+192
  store n1, p+208
  l0 = call @__forge_x86_maskload_epi32_512(p, m16, zero)
  l1 = call @__forge_x86_maskload_epi8_512(p, m64, a)
  t = call @__forge_x86_vpternlogq_512_150(l0, l1, bl)
  pi = call @__forge_x86_vpermi2d_512(t, b, a)
  pw = call @__forge_x86_vpermvarw_512(pi, b)
  m32 = trunc.i32 m64
  call @__forge_x86_maskstore_epi16_512(p, m32, pw)
  r = iadd k, m64
  return r
}}
"#);
        if let Some(lines) = expect("masks", &compile_for(LINUX, &ir), &[
            ("kmovw", "k1, "), ("kmovq", "k1, "), ("kmovd", "k1, "), ("kmovq", ", k1"), ("kmovw", ", k1"),
            ("vpcompressd", "{k1}, zmm"), ("vpcompressd", "{k1} {z}, zmm"), ("vpexpandq", "{k1}, zmm"),
            ("vpblendmb", "{k1}, zmm"), ("vpcmpnleub", "k1, zmm"), ("vpcmpltd", "k1, zmm"), ("vpmovsdb", "{k1} {z}, zmm"),
            ("vpmovqw", "{k1}, zmm"), ("vmovdqu32", "{k1} {z}, zmmword ptr"), ("vmovdqu8", "{k1}, zmmword ptr"),
            ("vmovdqu16", "zmmword ptr [rdi] {k1}, zmm"), ("vpternlogq", ", 0x96"), ("vpermt2d", "zmm"), ("vpermw", "zmm"),
        ]) {
            for l in &lines {
                for k in ["k0", "k2", "k3", "k4", "k5", "k6", "k7"] { assert!(!l.text.split([' ', ',', '{', '}']).any(|w| w == k), "{k} in {}", l.text); }
            }
        }
        assert!(matches!(try_compile(LINUX, &ir.replace(FULL, F)), Err(CodegenError::Unsupported(_))));

        // VL pseudo-ops
        let vl = |feat: &str| format!("decl @__forge_x86_vpermi2w_256(v256, v256, v256) -> v256 import\ndecl @__forge_x86_vprolq_128_13(v128) -> v128 import\ndecl @__forge_x86_vpcmpq_mask_256_4(v256, v256) -> i8 import\nfunc @vl(i64) -> i8 export {feat} {{\nblock0(p: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  c = call @__forge_x86_vpermi2w_256(a, b, a)\n  store c, p+64\n  x = load.v128 p\n  y = call @__forge_x86_vprolq_128_13(x)\n  store y, p+96\n  k = call @__forge_x86_vpcmpq_mask_256_4(a, b)\n  return k\n}}\n");
        assert!(matches!(try_compile(LINUX, &vl("target_features \"avx512f,avx512bw,avx512dq\"")), Err(CodegenError::Unsupported(_))));
        if let Some(lines) = disasm("vl", &compile_for(LINUX, &vl(FULL))) {
            for (m, opd) in [("vpermi2w", "ymm"), ("vprolq", "xmm"), ("vpcmpneqq", "k1, ymm"), ("kmovb", ", k1")] { assert!(has_op(&lines, m, opd), "{m} {opd}"); }
        }

        // Bitmask of compare & blended lane mask on masked load/store
        let cmpmask = compile_for(LINUX, &format!("func @c(i64) -> i64 export {FULL} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  m = vicmp.i8x64 ugt a, b\n  k = vbitmask.i8x64 m\n  f = vfcmp.f32x16 ge a, b\n  kf = vbitmask.i32x16 f\n  kf64 = uext.i64 kf\n  q = vicmp.i64x8 ne a, b\n  kq = vbitmask.i64x8 q\n  kq64 = uext.i64 kq\n  r0 = iadd k, kf64\n  r = iadd r0, kq64\n  return r\n}}\n"));
        if let Some(lines) = expect("cmpmask", &cmpmask, &[("vpcmpnleub", "k1, zmm"), ("kmovq", ", k1"), ("vcmpleps", "k1, zmm"), ("vpcmpneqq", "k1, zmm"), ("kmovw", ", k1")]) {
            for l in &lines { assert!(!l.text.contains("2m ") && !l.text.starts_with("vpmovm2"), "{}", l.text); }
        }
        let blendmask = compile_for(LINUX, &format!("decl @__forge_x86_vpblendmd_512(i16, v512, v512) -> v512 import\ndecl @__forge_x86_vpblendmb_512(i64, v512, v512) -> v512 import\ndecl @__forge_x86_maskload_epi32_512(i64, i32, v512) -> v512 import\ndecl @__forge_x86_maskstore_epi8_512(i64, i64, v512) import\nfunc @ml(i64, i16, i64) export {FULL} {{\nblock0(p: i64, k: i16, kb: i64):\n  z128 = vconst 0, 0\n  z256 = vconcat z128, z128\n  zero = vconcat z256, z256\n  o128 = vconst -1, -1\n  o256 = vconcat o128, o128\n  ones = vconcat o256, o256\n  md = call @__forge_x86_vpblendmd_512(k, zero, ones)\n  kd = vbitmask.i32x16 md\n  src = load.v512 p+64\n  v = call @__forge_x86_maskload_epi32_512(p, kd, src)\n  mb = call @__forge_x86_vpblendmb_512(kb, zero, ones)\n  kq = vbitmask.i8x64 mb\n  call @__forge_x86_maskstore_epi8_512(p, kq, v)\n  return\n}}\n"));
        if let Some(lines) = expect("blendmask", &blendmask, &[("kmovw", "k1, "), ("vmovdqu32", "{k1}, zmmword ptr"), ("kmovq", "k1, "), ("vmovdqu8", "zmmword ptr [rdi] {k1}, zmm")]) {
            for l in &lines { assert!(!l.text.starts_with("vpblendm") && !l.text.contains("2m ") && !l.text.starts_with("vpmovm2"), "{}", l.text); }
        }
        // Masked load/store on stack slot with shrink-wrap
        let slot_ir = format!("decl @__forge_x86_maskload_epi32_512(i64, i16, v512) -> v512 import\ndecl @__forge_x86_maskstore_epi32_512(i64, i16, v512) import\ndecl @cold_helper(i64) -> i64 import\nfunc @masked_slot(i64, i16, i64) -> i64 export {FULL} {{\n  ss0 = slot 64 align 64\nblock0(cond: i64, k: i16, out_p: i64):\n  zero = iconst.i64 0\n  p = stack_addr ss0\n  z128 = vconst 0, 0\n  z256 = vconcat z128, z128\n  v0 = vconcat z256, z256\n  call @__forge_x86_maskstore_epi32_512(p, k, v0)\n  v1 = call @__forge_x86_maskload_epi32_512(p, k, v0)\n  store v1, out_p\n  c = icmp eq cond, zero\n  brif c, block1, block2\nblock1:\n  return zero\nblock2:\n  r = call @cold_helper(cond)\n  return r\n}}\n");
        for triple in [LINUX, WIN64] {
            if let Some(lines) = disasm(&format!("mslot-{triple}"), &compile_for(triple, &slot_ir)) {
                assert!(has_op(&lines, "vmovdqu32", "zmm"));
                if triple == LINUX {
                    let pro = lines.iter().position(|l| l.text.starts_with("sub rsp") || l.text.starts_with("push rbp"));
                    let ev = lines.iter().position(|l| l.text.starts_with("vmovdqu32"));
                    assert!(pro.zip(ev).is_some_and(|(p, e)| p < e));
                }
            }
        }
    }

    #[test]
    fn ternlog_ifma_vpclmulqdq_splat_pool_and_loops() {
        // 3-way xor -> vpternlogq
        for feat in [F, FULL] {
            let cf = compile_for(LINUX, &format!("func @x3(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  t = vbxor.i64x8 a, b\n  r = vbxor.i64x8 c, t\n  store r, p\n  return\n}}\n"));
            if let Some(lines) = expect("xor3-512", &cf, &[("vpternlogq", "0x96")]) { assert!(!has_op(&lines, "vpxorq", "zmm")); }
        }
        let shared = compile_for(LINUX, &format!("func @x2(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  t = vbxor.i32x16 a, b\n  r = vbxor.i32x16 t, c\n  store r, p\n  store t, p+64\n  return\n}}\n"));
        if let Some(lines) = expect("xor3-sh", &shared, &[("vpxorq", "zmm")]) {
            assert!(!has_op(&lines, "vpternlogq", "zmm") && lines.iter().filter(|l| l.text.starts_with("vpxorq")).count() == 2);
        }
        let narrow = |feat: &str| format!("func @n(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  c = load.v256 p+64\n  t = vbxor.i64x4 a, b\n  r = vbxor.i64x4 t, c\n  store r, p\n  x = load.v128 p+96\n  y = load.v128 p+112\n  z = load.v128 p+128\n  u = vbxor.i32x4 x, y\n  w = vbxor.i32x4 z, u\n  store w, p+96\n  return\n}}\n");
        if let Some(lines) = disasm("xor3-vl", &compile_for(LINUX, &narrow(FULL))) {
            assert!(has_op(&lines, "vpternlogq", "ymm") && has_op(&lines, "vpternlogq", "xmm") && !lines.iter().any(|l| l.text.starts_with("vpxor")));
        }
        for feat in [F, "target_features \"avx2\""] {
            if let Some(lines) = disasm("xor3-novl", &compile_for(LINUX, &narrow(feat))) {
                assert!(!lines.iter().any(|l| l.bytes.first() == Some(&0x62)) && lines.iter().filter(|l| l.text.starts_with("vpxor")).count() == 4);
            }
        }

        // IFMA + VPCLMULQDQ gating
        let wide = |feat: &str| format!("decl @__forge_x86_vpmadd52luq_512(v512, v512, v512) -> v512 import\ndecl @__forge_x86_vpmadd52huq_512(v512, v512, v512) -> v512 import\nfunc @ifma512(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n  l = call @__forge_x86_vpmadd52luq_512(a, b, c)\n  h = call @__forge_x86_vpmadd52huq_512(l, b, c)\n  store h, p\n  return\n}}\n");
        expect("ifma512", &compile_for(LINUX, &wide("target_features \"avx512ifma\"")), &[("vpmadd52luq", "zmm"), ("vpmadd52huq", "zmm")]);
        for feat in [FULL, F] { assert!(matches!(try_compile(LINUX, &wide(feat)), Err(CodegenError::Unsupported(w)) if w.contains("vpmadd52"))); }
        let vl = |feat: &str| format!("decl @__forge_x86_vpmadd52luq_256(v256, v256, v256) -> v256 import\ndecl @__forge_x86_vpmadd52huq_128(v128, v128, v128) -> v128 import\nfunc @ifmavl(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  c = load.v256 p+64\n  l = call @__forge_x86_vpmadd52luq_256(a, b, c)\n  store l, p\n  x = load.v128 p+96\n  y = load.v128 p+112\n  z = load.v128 p+128\n  h = call @__forge_x86_vpmadd52huq_128(x, y, z)\n  store h, p+96\n  return\n}}\n");
        if let Some(lines) = disasm("ifmavl", &compile_for(LINUX, &vl("target_features \"avx512ifma,avx512vl\""))) {
            assert!(has_op(&lines, "vpmadd52luq", "ymm") && has_op(&lines, "vpmadd52huq", "xmm") && !lines.iter().any(|l| l.text.contains("zmm") || l.text.contains(" k")));
        }
        for feat in ["target_features \"avx512ifma\"", FULL, "target_features \"avx2,avxifma\""] {
            assert!(matches!(try_compile(LINUX, &vl(feat)), Err(CodegenError::Unsupported(_))));
        }
        let clmul = |feat: &str| format!("decl @__forge_x86_vpclmulqdq_512_0(v512, v512) -> v512 import\ndecl @__forge_x86_vpclmulqdq_512_17(v512, v512) -> v512 import\nfunc @clmul(i64) export {feat} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  lo = call @__forge_x86_vpclmulqdq_512_0(a, b)\n  hi = call @__forge_x86_vpclmulqdq_512_17(a, b)\n  r = vbxor.i64x8 lo, hi\n  store r, p\n  return\n}}\n");
        if let Some(lines) = expect("clmul512", &compile_for(LINUX, &clmul("target_features \"avx512f,vpclmulqdq\"")), &[("vpxorq", "zmm")]) {
            let ops: Vec<&str> = lines.iter().filter(|l| l.text.starts_with("vpclmulqdq zmm")).map(|l| l.text.as_str()).collect();
            assert!(ops.len() == 2 && ops.iter().any(|t| t.ends_with(", 0x0")) && ops.iter().any(|t| t.ends_with(", 0x11")));
        }
        assert!(matches!(try_compile(LINUX, &clmul(FULL)), Err(CodegenError::Unsupported(w)) if w.contains("vpclmulqdq")));

        // IFMA zero accumulators (straight-line and across loop)
        for (i, (bits, v, zero)) in [
            (256, "v256", "  z = vconst 0x0, 0x0\n  zz = vconcat z, z\n"),
            (512, "v512", "  z = vconst 0x0, 0x0\n  zh = vconcat z, z\n  zz = vconcat zh, zh\n"),
            (256, "v256", "  z = iconst.i64 0\n  zz = splat.i64x4 z\n"),
            (512, "v512", "  z = iconst.i64 0\n  zz = splat.i64x8 z\n"),
        ].into_iter().enumerate() {
            let ir = format!("decl @__forge_x86_vpmadd52luq_{bits}({v}, {v}, {v}) -> {v} import\nfunc @acc(i64) export target_features \"avx512ifma,avx512vl\" {{\nblock0(p: i64):\n{zero}  a = load.{v} p\n  b = load.{v} p+64\n  c = load.{v} p+128\n  l0 = call @__forge_x86_vpmadd52luq_{bits}(zz, a, b)\n  l1 = call @__forge_x86_vpmadd52luq_{bits}(zz, a, c)\n  l2 = call @__forge_x86_vpmadd52luq_{bits}(zz, b, c)\n  l3 = call @__forge_x86_vpmadd52luq_{bits}(zz, c, c)\n  store l0, p\n  store l1, p+64\n  store l2, p+128\n  store l3, p+192\n  return\n}}\n");
            if let Some(lines) = disasm(&format!("ifma-z-{i}"), &compile_for(LINUX, &ir)) {
                assert!(lines.iter().filter(|l| l.text.starts_with("vpmadd52luq")).count() == 4 && !lines.iter().any(is_reg_move));
            }
        }
        if let Some(lines) = disasm("ifma-zl", &compile_for(LINUX, "decl @__forge_x86_vpmadd52luq_256(v256, v256, v256) -> v256 import\nfunc @acc(i64, i64) export target_features \"avx512ifma,avx512vl\" {\nblock0(p: i64, n: i64):\n  z = iconst.i64 0\n  zz = splat.i64x4 z\n  jump block1(n)\nblock1(m: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  c = load.v256 p+64\n  l0 = call @__forge_x86_vpmadd52luq_256(zz, a, b)\n  l1 = call @__forge_x86_vpmadd52luq_256(zz, a, c)\n  l2 = call @__forge_x86_vpmadd52luq_256(zz, b, c)\n  s = viadd.i64x4 l0, l1\n  t = viadd.i64x4 s, l2\n  store t, p\n  one = iconst.i64 -1\n  m2 = iadd m, one\n  zero = iconst.i64 0\n  k = icmp ne m2, zero\n  brif k, block1(m2), block2\nblock2:\n  return\n}\n")) {
            let body = loop_body(&lines);
            assert!(body.iter().filter(|l| l.text.starts_with("vpmadd52luq")).count() == 3 && !body.iter().any(is_reg_move) && !body.iter().any(|l| l.text.contains("rsp")));
        }

        // Integer constant splats -> pool constants & hoisted outside loop
        for (i, (feat, v, lane, splat, load)) in [("avx2", "v256", "i64", "splat.i64x4", "ymmword ptr [rip"), ("avx2", "v256", "i32", "splat.i32x8", "ymmword ptr [rip"), ("avx2", "v128", "i64", "splat.i64x2", "xmmword ptr [rip"), ("avx512f,avx512vl", "v256", "i64", "splat.i64x4", "ymmword ptr [rip")].into_iter().enumerate() {
            let cf = compile_for(LINUX, &format!("func @mask(i64) export target_features \"{feat}\" {{\nblock0(p: i64):\n  c = iconst.{lane} 0x7ffffff\n  m = {splat} c\n  a = load.{v} p\n  r = vband.{} a, m\n  store r, p\n  return\n}}\n", &splat[6..]));
            if let Some(lines) = disasm(&format!("sc-{i}"), &cf) {
                assert!(lines.iter().any(|l| l.text.starts_with("vmov") && l.text.contains(load)) && lines.iter().any(|l| l.text.starts_with("vpand")));
                assert!(!lines.iter().any(|l| l.text.starts_with("movabs") || l.text.starts_with("vmovq") || l.text.starts_with("vpbroadcast")));
            }
        }
        for inside in [false, true] {
            let masks = (0..20).map(|i| format!("  c{i} = iconst.i64 {}\n  m{i} = splat.i64x4 c{i}\n", 0x1000 + i)).collect::<String>();
            let mut ir = format!("func @masks(i64, i64) export target_features \"avx512f,avx512vl\" {{\nblock0(p: i64, k: i64):\n{}  jump block1(k)\nblock1(j: i64):\n  a = load.v256 p\n{}", if !inside { &masks } else { "" }, if inside { &masks } else { "" });
            for i in 0..20 { writeln!(ir, "  r{i} = vband.i64x4 a, m{i}\n  store r{i}, p+{}", 32 + 32 * i).unwrap(); }
            ir.push_str("  one = iconst.i64 -1\n  j2 = iadd j, one\n  zero = iconst.i64 0\n  t = icmp ne j2, zero\n  brif t, block1(j2), block2\nblock2:\n  return\n}\n");
            if let Some(lines) = disasm(&format!("scl-{inside}"), &compile_for(LINUX, &ir)) {
                assert!(!loop_body(&lines).iter().any(|l| l.text.contains("[rip") || l.text.contains("[rsp")));
                assert!(lines.iter().any(|l| l.text.starts_with("vmovdqu64") && l.text.contains("[rip")));
            }
        }

        // Clmul fold loop: folded load in vpternlogq, zero moves
        let fold = compile_for(LINUX, "decl @__forge_x86_vpclmulqdq_512_0(v512, v512) -> v512 import\ndecl @__forge_x86_vpclmulqdq_512_17(v512, v512) -> v512 import\nfunc @fold(i64, i64, v512) -> v512 export target_features \"avx512f,avx512vl,vpclmulqdq\" {\nblock0(p: i64, n: i64, k: v512):\n  v0 = load.v512 p\n  jump block1(p, n, v0)\nblock1(q: i64, m: i64, v: v512):\n  lo = call @__forge_x86_vpclmulqdq_512_0(v, k)\n  hi = call @__forge_x86_vpclmulqdq_512_17(v, k)\n  d = load.v512 q+64\n  t = vbxor.i64x8 lo, d\n  r = vbxor.i64x8 hi, t\n  step = iconst.i64 64\n  q2 = iadd q, step\n  one = iconst.i64 -1\n  m2 = iadd m, one\n  zero = iconst.i64 0\n  c = icmp ne m2, zero\n  brif c, block1(q2, m2, r), block2\nblock2:\n  return r\n}\n");
        if let Some(lines) = expect("clmul-fold", &fold, &[("vpternlogq", "zmmword ptr"), ("vpclmulqdq", "zmm")]) {
            let body = loop_body(&lines);
            assert!(body.iter().any(|l| l.text.starts_with("vpternlogq") && l.text.contains("zmmword ptr")) && !body.iter().any(|l| l.text.starts_with("vmovdqu64")) && !body.iter().any(is_reg_move));
        }
    }

    #[test]
    fn inline_copy_asm_clobber_evex_fma_xxh3_quantize_and_bf16() {
        // Inline memcpy width scaling
        for (feat, v, reg, limit) in [(FULL, "v512", "zmm", 512u32), ("target_features \"avx2\"", "v256", "ymm", 256), ("", "", "xmm", 128)] {
            let touch = if v.is_empty() { String::new() } else { format!("  t = load.{v} s\n  store t, d\n") };
            for n in [160, 200, limit, limit + 8] {
                let cf = compile_for(LINUX, &format!("func @cp(i64, i64) export {feat} {{\nblock0(d: i64, s: i64):\n{touch}  n = iconst.i64 {n}\n  memcpy d, s, n\n  return\n}}\n"));
                assert_eq!(!cf.relocs.is_empty(), n > limit, "{reg} {n}");
                if n > limit { continue; }
                let Some(lines) = disasm(&format!("cp-{reg}-{n}"), &cf) else { continue };
                assert!(has_op(&lines, "vmovdqu64", reg) || has_op(&lines, "vmovups", reg) || has_op(&lines, "movups", reg));
                let moved: u32 = lines.iter().filter(|l| l.text.contains("word ptr [rdi")).map(|l| if l.text.contains("zmmword") { 64 } else if l.text.contains("ymmword") { 32 } else { 16 }).sum();
                let touched = match v { "v512" => 64, "v256" => 32, _ => 0 };
                assert!(moved >= n + touched && moved < n + touched + 16);
            }
        }
        // Inline asm clobbers upper XMM registers
        if let Some(lines) = disasm("asm-up", &compile_for(LINUX, &format!("decl @__forge_x86_asm_90_kx0_kx1_kx2_kx3_kx4_kx5_kx6_kx7_kx8_kx9_kx10_kx11_kx12_kx13_kx14_kx15() import\nfunc @asm_upper(i64) export {FULL} {{\nblock0(p: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  c = load.v256 p+64\n  d = load.v256 p+96\n  e = load.v256 p+128\n  s0 = viadd.i64x4 a, b\n  s1 = viadd.i64x4 b, c\n  s2 = viadd.i64x4 c, d\n  s3 = viadd.i64x4 d, e\n  call @__forge_x86_asm_90_kx0_kx1_kx2_kx3_kx4_kx5_kx6_kx7_kx8_kx9_kx10_kx11_kx12_kx13_kx14_kx15()\n  store s0, p+256\n  store s1, p+288\n  store s2, p+320\n  store s3, p+352\n  return\n}}\n"))) {
            let nop = lines.iter().position(|l| l.text == "nop").expect("nop");
            let reloads = lines[nop + 1..].iter().filter(|l| (l.text.contains("rsp") || l.text.contains("rbp")) && l.text.starts_with("vmov") && l.text.contains("ptr")).count();
            assert!(reloads >= 4);
        }
        // EVEX FMA fneg folding
        for (ty, shape) in [("ps", "f32x16"), ("pd", "f64x8")] {
            for (na, nb, nc, want) in [(false, false, false, "vfmadd231"), (false, false, true, "vfmsub231"), (true, false, false, "vfnmadd231"), (false, true, true, "vfnmsub231"), (true, true, false, "vfmadd231")] {
                let mut body = String::new();
                let mut op = |nm: &str, neg: bool| if neg { writeln!(body, "  n{nm} = vfneg.{shape} {nm}").unwrap(); format!("n{nm}") } else { nm.into() };
                let (a, b, c) = (op("a", na), op("b", nb), op("c", nc));
                let cf = compile_for(LINUX, &format!("decl @__forge_x86_vfmadd{ty}_512(v512, v512, v512) -> v512 import\nfunc @f(i64) export {F} {{\nblock0(p: i64):\n  a = load.v512 p\n  b = load.v512 p+64\n  c = load.v512 p+128\n{body}  r = call @__forge_x86_vfmadd{ty}_512({a}, {b}, {c})\n  store r, p\n  return\n}}\n"));
                if let Some(lines) = expect(&format!("fma-{ty}-{na}-{nb}-{nc}"), &cf, &[(&format!("{want}{ty}"), "zmm")]) {
                    assert!(!lines.iter().any(|l| l.text.starts_with("vpxor") || l.text.starts_with("vxorp")));
                }
            }
        }
        // XXH3 512-bit accumulate loop
        let xxh3 = parse_verify("decl @__forge_x86_vpshufd_512_78(v512) -> v512 import\ndecl @__forge_x86_vpshufd_512_49(v512) -> v512 import\nfunc @xxh3_acc(i64, i64, i64, i64) export target_features \"avx512f,avx512vl,avx512bw,avx512dq,avx512ifma\" {\nblock0(acc_p: i64, inp_p: i64, sec_p: i64, n: i64):\n  a0 = load.v512 acc_p\n  m32 = iconst.i64 0xffffffff\n  mask = splat.i64x8 m32\n  jump block1(inp_p, sec_p, n, a0)\nblock1(ip: i64, sp: i64, rem: i64, acc: v512):\n  data = load.v512 ip\n  key = load.v512 sp\n  keyed = vbxor.i64x8 data, key\n  swapped = call @__forge_x86_vpshufd_512_78(data)\n  hi = call @__forge_x86_vpshufd_512_49(keyed)\n  klo = vband.i64x8 keyed, mask\n  hlo = vband.i64x8 hi, mask\n  prod = vimul.i64x8 klo, hlo\n  acc1 = viadd.i64x8 acc, swapped\n  acc2 = viadd.i64x8 acc1, prod\n  c64 = iconst.i64 64\n  c8 = iconst.i64 8\n  c1 = iconst.i64 1\n  ip2 = iadd ip, c64\n  sp2 = iadd sp, c8\n  rem2 = isub rem, c1\n  z = iconst.i64 0\n  more = icmp ne rem2, z\n  brif more, block1(ip2, sp2, rem2, acc2), block2\nblock2:\n  store acc2, acc_p\n  return\n}\n");
        for triple in [LINUX, WIN64] {
            for fast in [false, true] {
                let cf = compile_mod_fast(&xxh3, None, triple, fast).unwrap();
                if let Some(lines) = disasm(&format!("xxh3-{triple}-{fast}"), &cf) {
                    assert!((has_op(&lines, "vpxorq", "zmm") || has_op(&lines, "vpxord", "zmm")) && (has_op(&lines, "vpmullq", "zmm") || has_op(&lines, "vpmuludq", "zmm")) && has_op(&lines, "vpaddq", "zmm"));
                    if !fast && triple == LINUX { assert!(!loop_body(&lines).iter().any(|l| l.text.contains("rsp") || l.text.contains("rbp"))); }
                }
            }
        }
        // Packed float->byte saturation (VPMOVUSDB + VCVTTPS2UDQ)
        let qir = "func @quantize(i64, i64) export target_features \"avx512f,avx512vl\" {\nblock0(p: i64, q: i64):\n  x = load.v128 notrap p\n  cast = vftou_sat.i32x4 x\n  cap = vconst 0x000000ff000000ff, 0x000000ff000000ff\n  clipped = vumin.i32x4 cast, cap\n  zero = vconst 0, 0\n  packed = shuffle clipped, zero, [0, 4, 8, 12, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16]\n  store packed, q\n  return\n}\n";
        let has_pack = |c: &[u8]| c.windows(6).any(|w| w[0] == 0x62 && w[1] & 7 == 2 && w[2] & 0x83 == 2 && w[3] & 0xf7 == 0 && w[4] == 0x11);
        let qf = compile_for(LINUX, qir);
        assert!(has_pack(&qf.code) && qf.code.windows(6).any(|w| w[0] == 0x62 && w[1] & 7 == 1 && w[2] & 0x83 == 0 && w[3] & 0xf7 == 0 && w[4] == 0x78));
        for bad in [
            qir.replace("avx512f,avx512vl", "avx512f"), qir.replace("0x000000ff000000ff", "0x0000007f0000007f"),
            qir.replace("[0, 4, 8, 12,", "[0, 8, 4, 12,"), qir.replace("  store packed, q", "  store clipped, q+16\n  store packed, q"),
            qir.replace("  store packed, q", "  store cast, q+16\n  store packed, q"), qir.replace("zero = vconst 0, 0", "zero = vconst 1, 0"),
        ] { assert!(!has_pack(&compile_for(LINUX, &bad).code)); }

        // BF16 dot: gating, load/broadcast folding, tied accumulator loop
        let dot = "decl @__forge_x86_vdpbf16ps_512(v512, v512, v512) -> v512 import\nfunc @dot(i64, i64, v512, v512) -> v512 export target_features \"avx512bf16\" {\nblock0(p: i64, q: i64, acc: v512, a: v512):\n  b = load.v512 q+64\n  r = call @__forge_x86_vdpbf16ps_512(acc, a, b)\n  store r, p\n  return r\n}\n";
        let bf16 = |c: &[u8]| {
            let ops: Vec<u8> = c.windows(6).filter_map(|w| (w[0] == 0x62 && w[1] & 7 == 2 && w[2] & 0x83 == 2 && w[3] & 0xe7 == 0x40 && w[4] == 0x52).then_some(w[5])).collect();
            assert_eq!(ops.len(), 1, "{c:02x?}");
            ops[0]
        };
        let cf = compile_for(LINUX, dot);
        assert_eq!(bf16(&cf.code) >> 6, 1);
        expect("bf16-dot", &cf, &[("vdpbf16ps", "zmmword ptr")]);
        let bcst = dot.replace("b = load.v512 q+64", "pair = load.i32 q+4\n  b = splat.i32x16 pair");
        assert!(compile_for(LINUX, &bcst).code.windows(7).any(|w| w[0] == 0x62 && w[1] & 7 == 2 && w[2] & 0x83 == 2 && w[3] & 0xf7 == 0x50 && w[4] == 0x52 && w[5] >> 6 == 1 && w[6] == 1));
        assert_eq!(bf16(&compile_for(LINUX, &bcst.replace("r = call", "store a, q+4\n  r = call")).code) >> 6, 3);
        for neg in [dot.replace(" b = load.v512 q+64", " b = load.v512 volatile q+64"), dot.replace(" b = load.v512 q+64", " b = load.v512 q+64\n  store a, q+64"), dot.replace("(acc, a, b)", "(acc, b, a)")] {
            assert_eq!(bf16(&compile_for(LINUX, &neg).code) >> 6, 3);
        }
        for to in ["avx512f,avx512vl", "avx2"] { assert!(matches!(try_compile(LINUX, &dot.replace("avx512bf16", to)), Err(CodegenError::Unsupported(_)))); }
        let dloop = compile_for(LINUX, "decl @__forge_x86_vdpbf16ps_512(v512, v512, v512) -> v512 import\nfunc @dot_loop(i64, i64, v512, v512) -> v512 export target_features \"avx512bf16\" {\nblock0(p: i64, n: i64, a: v512, seed: v512):\n  jump block1(p, n, seed)\nblock1(q: i64, m: i64, acc: v512):\n  b = load.v512 q\n  r = call @__forge_x86_vdpbf16ps_512(acc, a, b)\n  step = iconst.i64 64\n  one = iconst.i64 -1\n  zero = iconst.i64 0\n  q2 = iadd q, step\n  m2 = iadd m, one\n  c = icmp ne m2, zero\n  brif c, block1(q2, m2, r), block2\nblock2:\n  return r\n}\n");
        if let Some(lines) = expect("bf16-loop", &dloop, &[("vdpbf16ps", "zmmword ptr")]) { assert!(!loop_body(&lines).iter().any(is_reg_move)); }
    }
}

// ========================================================================= AVX / AVX2 YMM & FMA3

mod avx_ymm {
    use super::*;

    fn dis(tag: &str, code: &[u8]) -> Option<String> { disasm_objdump(&format!("avx-{tag}"), code, true) }

    #[test]
    fn gating_spills_abi_and_vzeroupper() {
        for triple in [LINUX, WIN64] {
            for tmpl in [
                "func @p(v256) -> v256 export{feat} {\nblock0(v0: v256):\n  return v0\n}\n",
                "func @c(v128) -> v128 export{feat} {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n",
                "func @w(i32) -> i32 export{feat} {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n",
                "func @m(i64) export{feat} {\nblock0(p: i64):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n",
            ] {
                assert!(matches!(try_compile(triple, &tmpl.replace("{feat}", "")), Err(CodegenError::Unsupported(_))));
                for feat in [" target_features \"avx\"", " target_features \"avx2\""] { assert!(!compile_for(triple, &tmpl.replace("{feat}", feat)).code.is_empty()); }
            }
        }
        // 20 live v256 across call
        let mut ir = String::from("decl @barrier() import\nfunc @spill20(i64, i64) export target_features \"avx2\" {\nblock0(src: i64, dst: i64):\n");
        for i in 0..20 { writeln!(ir, "  v{i} = load.v256 src+{}", i * 32).unwrap(); }
        ir.push_str("  call @barrier()\n  a0 = viadd.i32x8 v0, v1\n");
        for i in 2..20 { writeln!(ir, "  a{} = viadd.i32x8 a{}, v{i}", i - 1, i - 2).unwrap(); }
        ir.push_str("  store a18, dst\n  return\n}\n");
        for (tag, triple) in [("sysv-s20", LINUX), ("win64-s20", WIN64)] {
            let cf = compile_for(triple, &ir);
            assert!(count_vzeroupper(&cf.code) >= 2);
            if triple == WIN64 { assert!(matches!(cf.unwind, UnwindInfo::WindowsX64 { ref record, .. } if !record.is_empty())); }
            if let Some(asm) = dis(tag, &cf.code) {
                assert!(!asm.contains("<bad>") && asm.lines().any(|l| (l.contains("vmovups") || l.contains("vmovdqu")) && l.contains("ymmword ptr") && (l.contains("[rbp") || l.contains("[rsp"))));
                assert!(!asm.lines().any(|l| (l.contains("vmovaps") || l.contains("vmovdqa")) && l.contains("ptr")));
                if triple == WIN64 { assert!(!asm.lines().any(|l| l.contains("and") && l.contains("rsp"))); }
            }
        }
        // Win64 xmm6..14 partial save + v256 by-ref ABI
        let w = compile_for(WIN64, "decl @consume_v256(v256) -> v256 import\nfunc @win64_abi_test(v256, i64) -> v256 export target_features \"avx2\" {\nblock0(a: v256, p: i64):\n  v0 = load.v256 p\n  v1 = load.v256 p+32\n  v2 = load.v256 p+64\n  v3 = load.v256 p+96\n  v4 = load.v256 p+128\n  v5 = load.v256 p+160\n  v6 = load.v256 p+192\n  v7 = load.v256 p+224\n  r = call @consume_v256(a)\n  s0 = viadd.i32x8 v0, v1\n  s1 = viadd.i32x8 v2, v3\n  s2 = viadd.i32x8 v4, v5\n  s3 = viadd.i32x8 v6, v7\n  s4 = viadd.i32x8 s0, s1\n  s5 = viadd.i32x8 s2, s3\n  s6 = viadd.i32x8 s4, s5\n  out = viadd.i32x8 s6, r\n  return out\n}\n");
        assert_eq!(count_vzeroupper(&w.code), 1);
        assert_win64_xmm_save(&w.unwind);
        if let Some(asm) = dis("win64-byref", &w.code) {
            assert!(!asm.contains("<bad>") && asm.lines().any(|l| l.contains("and") && (l.contains("-0x20") || l.contains("0xffffffffffffffe0"))));
            assert!(!asm.lines().any(|l| l.contains("and") && l.contains("rsp")));
            assert!(!asm.lines().any(|l| (l.contains("vmovaps") || l.contains("vmovdqa")) && l.contains("ptr")));
        }
        // SysV 10 v256 stack args align RSP to 32
        let many = compile_for(LINUX, "decl @many(v256, v256, v256, v256, v256, v256, v256, v256, v256, v256) -> v256 import\nfunc @caller(v256) -> v256 export target_features \"avx\" {\nblock0(v: v256):\n  r = call @many(v, v, v, v, v, v, v, v, v, v)\n  return r\n}\n");
        assert_eq!(count_vzeroupper(&many.code), 0);
        if let Some(asm) = dis("sysv-many", &many.code) {
            assert!(!asm.contains("<bad>") && asm.lines().any(|l| l.contains("and") && l.contains("rsp") && (l.contains("-0x20") || l.contains("0xffffffffffffffe0"))));
        }
        // vzeroupper emission & skip rules
        for (ir, want) in [
            ("func @ret_i32(i64) -> i32 export target_features \"avx\" {\nblock0(p: i64):\n  v = load.v256 p\n  x = extractlane.i32x8 v, 5\n  return x\n}\n", 1),
            ("func @ret_v256(i64) -> v256 export target_features \"avx\" {\nblock0(p: i64):\n  v = load.v256 p\n  return v\n}\n", 0),
            ("decl @ext() import\nfunc @with_calls(i64, i64) export target_features \"avx\" {\n  sig0 = ()\nblock0(p: i64, fp: i64):\n  v = load.v256 p\n  store v, p+32\n  call @ext()\n  call_indirect sig0, fp()\n  store v, p+64\n  return\n}\n", 3),
            ("func @tail_ind(i64, i64) export target_features \"avx\" {\n  sig0 = ()\nblock0(p: i64, fp: i64):\n  v = load.v256 p\n  store v, p+32\n  call_indirect sig0, fp()\n  return\n}\n", 1),
            ("decl @tail_target(i32) -> i32 import\nfunc @tail_scalar(i64) -> i32 export target_features \"avx\" {\nblock0(p: i64):\n  v = load.v256 p\n  x = extractlane.i32x8 v, 6\n  r = call @tail_target(x)\n  return r\n}\n", 1),
            ("decl @tail_ymm(v256) -> i32 import\nfunc @tail_ymm_caller(i64) -> i32 export target_features \"avx\" {\nblock0(p: i64):\n  v = load.v256 p\n  r = call @tail_ymm(v)\n  return r\n}\n", 0),
            ("decl @__forge_x86_asm_90() import\nfunc @with_inline_asm(i64) -> v256 export target_features \"avx\" {\nblock0(p: i64):\n  v = load.v256 p\n  call @__forge_x86_asm_90()\n  return v\n}\n", 0),
            ("decl @ext() import\nfunc @plain_sse(i64) -> v128 export {\nblock0(p: i64):\n  v = load.v128 p\n  call @ext()\n  return v\n}\n", 0),
        ] { assert_eq!(count_vzeroupper(&compile_for(LINUX, ir).code), want, "{ir}"); }
        let l0 = compile_for(LINUX, "func @avx_v128_only(v128, v128, f64, f64) -> v128 export target_features \"avx\" {\nblock0(a: v128, b: v128, x: f64, y: f64):\n  s = viadd.i32x4 a, b\n  f = fadd x, y\n  t = insertlane.f64x2 s, f, 0\n  return t\n}\n");
        assert_eq!(count_vzeroupper(&l0.code), 0);
        if let Some(asm) = dis("avx-l0", &l0.code) { for m in ["vpaddd", "vaddsd", "vmovsd"] { assert!(asm.contains(m), "{m}"); } }

        // 32B literal pool for vconcat of vconst
        let c256 = compile_named(LINUX, "func @const256() -> v256 export target_features \"avx\" {\nblock0:\n  lo = vconst 0x1111222233334444, 0x5555666677778888\n  hi = vconst 0x9999aaaabbbbcccc, 0xddddeeeeffff0000\n  v = vconcat lo, hi\n  return v\n}\n", "const256");
        let [c] = &c256.constants[..] else { panic!("{:?}", c256.constants) };
        let exp: Vec<u8> = [0x1111222233334444u64, 0x5555666677778888, 0x9999aaaabbbbcccc, 0xddddeeeeffff0000].into_iter().flat_map(u64::to_le_bytes).collect();
        assert_eq!((&c.bytes[..], c.align, c.refs.len(), count_vzeroupper(&c256.code)), (&exp[..], 32, 1, 0));
    }

    #[test]
    fn sysv_calls_win64_spills_v256_and_win64_tls_skips_vzeroupper() {
        for (tag, triple, ir) in [
            ("linux-win64cc", LINUX, "decl @w() win64cc import\nfunc @f(i64, i64) export target_features \"avx\" {\nblock0(src: i64, dst: i64):\n  v0 = load.v256 src\n  v1 = load.v256 src+32\n  v2 = load.v256 src+64\n  v3 = load.v256 src+96\n  call @w()\n  a0 = vfadd.f32x8 v0, v1\n  a1 = vfadd.f32x8 v2, v3\n  a2 = vfadd.f32x8 a0, a1\n  store a2, dst\n  return\n}\n"),
            ("win-sysv64", WIN64, "decl @w() import\nfunc @f(i64, i64) sysv64 export target_features \"avx\" {\nblock0(src: i64, dst: i64):\n  v0 = load.v256 src\n  v1 = load.v256 src+32\n  v2 = load.v256 src+64\n  v3 = load.v256 src+96\n  call @w()\n  a0 = vfadd.f32x8 v0, v1\n  a1 = vfadd.f32x8 v2, v3\n  a2 = vfadd.f32x8 a0, a1\n  store a2, dst\n  return\n}\n"),
        ] {
            let cf = compile_for(triple, ir);
            assert_eq!(count_vzeroupper(&cf.code), 2, "{tag}");
            let pos = cf.code.windows(5).position(|w| w[..3] == VZEROUPPER && (w[3] == 0xE8 || w[3..] == [0xFF, 0x15])).expect(tag);
            assert!(pos > 0);
            if let Some(asm) = dis(tag, &cf.code) {
                assert!(!asm.contains("<bad>"));
                let lines: Vec<&str> = asm.lines().collect();
                let vz = lines.iter().position(|l| l.contains("vzeroupper")).unwrap();
                let ci = lines[vz..].iter().position(|l| l.contains("\tcall") || l.contains(" call ")).map(|o| vz + o).unwrap();
                assert_eq!(ci, vz + 1);
                let is_sp = |l: &&str, st: bool| l.split("vmovups").nth(1).and_then(|o| o.split_once(',')).is_some_and(|(d, s)| {
                    let (m, r) = if st { (d, s) } else { (s, d) };
                    m.contains("ymmword ptr") && (m.contains("[rbp") || m.contains("[rsp")) && r.contains("ymm")
                });
                assert!(lines[..vz].iter().filter(|l| is_sp(l, true)).count() >= 4 && lines[ci + 1..].iter().filter(|l| is_sp(l, false)).count() >= 4);
                let has_reg = |hay: &str, reg: &str| hay.match_indices(reg).any(|(p, _)| hay.as_bytes().get(p + reg.len()).is_none_or(|b| !b.is_ascii_alphanumeric()));
                let mut def = [false; 16];
                for &line in &lines[ci + 1..] {
                    let Some(idx) = line.find("ymm") else { continue };
                    let mut parts = line[idx..].split(',');
                    let dst = parts.next().unwrap_or("");
                    for s in parts {
                        for (r, &d) in def.iter().enumerate().skip(6) { assert!(!has_reg(s, &format!("ymm{r}")) || d, "{tag}: ymm{r} in {line}"); }
                    }
                    if !dst.contains("ptr") { for (r, d) in def.iter_mut().enumerate() { if has_reg(dst, &format!("ymm{r}")) { *d = true; } } }
                }
            }
        }
        // Win64 TLS: no vzeroupper before gs:[0x58]
        const GS_TEB_TLS: [u8; 9] = [0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0, 0, 0];
        let cf = compile_for(WIN64, "data @tl local tls align 32 zero 32\nfunc @f(i64) -> i32 export target_features \"avx\" {\nblock0(src: i64):\n  v0 = load.v256 src\n  v1 = load.v256 src+32\n  p = tls_addr @tl\n  s = vfadd.f32x8 v0, v1\n  store s, p\n  x = extractlane.i32x8 s, 7\n  return x\n}\n");
        let teb = cf.code.windows(9).position(|w| w == GS_TEB_TLS).expect("gs:[0x58]");
        assert_eq!((count_vzeroupper(&cf.code[..teb]), count_vzeroupper(&cf.code[teb..])), (0, 1));
    }

    #[test]
    fn v256_core_avx2_hotset_avx1_float_and_fma3() {
        let core = "func @v256_ops(v256, v256, v128, i32, f32) -> i32 export target_features \"{feat}\" {\nblock0(a: v256, b: v256, lo128: v128, s: i32, sf: f32):\n  c = vconcat lo128, lo128\n  hi = vhalf.hi a\n  lo = vhalf.lo b\n  rebuilt = vconcat lo, hi\n  sp_i = splat.i32x8 s\n  sp_f = splat.f32x8 sf\n  sum_i = viadd.i32x8 rebuilt, sp_i\n  xor_v = vbxor.i32x8 sum_i, c\n  and_v = vband.i32x8 xor_v, b\n  fsum = vfadd.f32x8 sp_f, a\n  mask = vicmp.i32x8 eq and_v, sum_i\n  sel = vselect mask, sum_i, fsum\n  bm = vbitmask.i32x8 mask\n  red = vreduce_iadd.i32x8 sel\n  lane = extractlane.i32x8 sel, 5\n  ins = insertlane.i32x8 sel, lane, 6\n  lane6 = extractlane.i32x8 ins, 6\n  t0 = iadd bm, red\n  t1 = iadd t0, lane6\n  return t1\n}\n";
        for triple in [LINUX, WIN64] {
            for feat in ["avx", "avx2"] {
                let cf = compile_for(triple, &core.replace("{feat}", feat));
                assert!(count_vzeroupper(&cf.code) >= 1);
                if let Some(asm) = dis(&format!("core-{triple}-{feat}"), &cf.code) { assert!(!asm.contains("<bad>")); }
            }
        }
        // AVX2 integer hotset + AVX1 negative check
        let hot = "decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import\ndecl @__forge_x86_vpmaddubsw_256(v256, v256) -> v256 import\ndecl @__forge_x86_vpermd_256(v256, v256) -> v256 import\ndecl @__forge_x86_vpermq_256_147(v256) -> v256 import\ndecl @__forge_x86_vperm2i128_256_33(v256, v256) -> v256 import\ndecl @__forge_x86_vpsllvd_256(v256, v256) -> v256 import\ndecl @__forge_x86_vpalignr_256_4(v256, v256) -> v256 import\ndecl @__forge_x86_vpblendd_256_90(v256, v256) -> v256 import\ndecl @__forge_x86_vpmovsxbd_256(v128) -> v256 import\ndecl @__forge_x86_vptestz_256(v256, v256) -> i32 import\ndecl @__forge_x86_vpaddusb_256(v256, v256) -> v256 import\ndecl @__forge_x86_vinserti128_256_1(v256, v128) -> v256 import\nfunc @hotset(v256, v256, v128, i32) -> i32 export target_features \"avx2\" {\nblock0(a: v256, b: v256, x128: v128, s: i32):\n  z128 = vconst 0, 0\n  zero = vconcat z128, z128\n  ones128 = vconst 0xffffffffffffffff, 0xffffffffffffffff\n  ones = vconcat ones128, ones128\n  sp = splat.i32x8 s\n  add_v = viadd.i32x8 a, b\n  not_a = vbxor.i32x8 a, ones\n  andn_v = vband.i32x8 not_a, add_v\n  shuf = call @__forge_x86_vpshufb_256(andn_v, b)\n  madd = call @__forge_x86_vpmaddubsw_256(shuf, sp)\n  permd = call @__forge_x86_vpermd_256(madd, b)\n  permq = call @__forge_x86_vpermq_256_147(permd)\n  p2 = call @__forge_x86_vperm2i128_256_33(permq, a)\n  vshl = call @__forge_x86_vpsllvd_256(p2, sp)\n  al = call @__forge_x86_vpalignr_256_4(vshl, b)\n  bld = call @__forge_x86_vpblendd_256_90(al, a)\n  ext = call @__forge_x86_vpmovsxbd_256(x128)\n  sat = call @__forge_x86_vpaddusb_256(bld, ext)\n  ins = call @__forge_x86_vinserti128_256_1(sat, x128)\n  neg_ins = vineg.i8x32 ins\n  lt0 = vicmp.i8x32 slt ins, zero\n  abs_v = vselect lt0, neg_ins, ins\n  min_v = vsmin.i8x32 abs_v, b\n  eq_v = vicmp.i8x32 eq min_v, a\n  blv = vselect eq_v, min_v, a\n  bm = vbitmask.i8x32 eq_v\n  pt = call @__forge_x86_vptestz_256(blv, min_v)\n  out = iadd bm, pt\n  return out\n}\n";
        for (tag, triple) in [("sysv-hot", LINUX), ("win64-hot", WIN64)] {
            let cf = compile_for(triple, hot);
            assert!(count_vzeroupper(&cf.code) >= 1);
            if let Some(asm) = dis(tag, &cf.code) {
                assert!(!asm.contains("<bad>"));
                for m in ["vpbroadcastd", "vpaddd", "vpandn", "vpshufb", "vpmaddubsw", "vpermd", "vpermq", "vperm2i128", "vpsllvd", "vpalignr", "vpblendd", "vpmovsxbd", "vpaddusb", "vinserti128", "vpabsb", "vpminsb", "vpcmpeqb", "vpblendvb", "vpmovmskb", "vptest"] {
                    assert!(asm.lines().any(|l| l.contains(m) && l.contains("ymm")), "{triple}: {m}");
                }
            }
        }
        let avx1_int = compile_for(LINUX, "func @avx1_int(v256, v256, i32) -> i32 export target_features \"avx\" {\nblock0(a: v256, b: v256, s: i32):\n  sp = splat.i32x8 s\n  sum = viadd.i32x8 a, b\n  x = vbxor.i32x8 sum, sp\n  m = vicmp.i8x32 eq x, b\n  sel = vselect m, x, a\n  bm = vbitmask.i8x32 m\n  lane = extractlane.i32x8 sel, 5\n  r = iadd bm, lane\n  return r\n}\n");
        if let Some(asm) = dis("avx1-no2", &avx1_int.code) {
            for f in ["vpaddd", "vpand", "vpor", "vpxor", "vpcmpeqb", "vpmovmskb", "vpbroadcast", "vextracti128", "vinserti128"] {
                assert!(!asm.lines().any(|l| l.contains(f) && l.contains("ymm")), "{f}");
            }
        }
        assert!(matches!(try_compile(LINUX, "decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import\nfunc @bad(v256, v256) -> v256 export target_features \"avx\" {\nblock0(a: v256, b: v256):\n  r = call @__forge_x86_vpshufb_256(a, b)\n  return r\n}\n"), Err(CodegenError::Unsupported(_))));

        // FMA3 gating, fneg fusion, and live-input preservation
        for (tag, tmpl, want) in [
            ("fma-ss", "decl @__forge_x86_vfmadd_ss(f32, f32, f32) -> f32 import\nfunc @f(f32, f32, f32) -> f32 export{feat} {\nblock0(a: f32, b: f32, c: f32):\n  r = call @__forge_x86_vfmadd_ss(a, b, c)\n  return r\n}\n", "vfmadd"),
            ("fma-sd", "decl @__forge_x86_vfmadd_sd(f64, f64, f64) -> f64 import\nfunc @f(f64, f64, f64) -> f64 export{feat} {\nblock0(a: f64, b: f64, c: f64):\n  nc = fneg.f64 c\n  r = call @__forge_x86_vfmadd_sd(a, b, nc)\n  return r\n}\n", "vfmsub"),
            ("fma-ps", "decl @__forge_x86_vfmadd_ps_128(v128, v128, v128) -> v128 import\nfunc @f(v128, v128, v128) -> v128 export{feat} {\nblock0(a: v128, b: v128, c: v128):\n  na = vfneg.f32x4 a\n  r = call @__forge_x86_vfmadd_ps_128(na, b, c)\n  return r\n}\n", "vfnmadd"),
            ("fma-pd", "decl @__forge_x86_vfmadd_pd_256(v256, v256, v256) -> v256 import\nfunc @f(v256, v256, v256) -> v256 export{feat} {\nblock0(a: v256, b: v256, c: v256):\n  na = vfneg.f64x4 a\n  nc = vfneg.f64x4 c\n  r = call @__forge_x86_vfmadd_pd_256(na, b, nc)\n  return r\n}\n", "vfnmsub"),
        ] {
            for bad in ["", " target_features \"avx\"", " target_features \"avx2\""] {
                assert!(matches!(try_compile(LINUX, &tmpl.replace("{feat}", bad)), Err(CodegenError::Unsupported(_))));
            }
            if let Some(asm) = dis(tag, &compile_for(LINUX, &tmpl.replace("{feat}", " target_features \"fma\"")).code) {
                assert!(!asm.contains("<bad>") && asm.contains(want), "{tag}");
            }
        }
        if let Some(asm) = dis("fma-live", &compile_for(LINUX, "decl @__forge_x86_vfmadd_ps_256(v256, v256, v256) -> v256 import\nfunc @p(v256, v256, v256) -> v256 export target_features \"fma\" {\nblock0(a: v256, b: v256, c: v256):\n  r = call @__forge_x86_vfmadd_ps_256(a, b, c)\n  s1 = vfadd.f32x8 r, a\n  s2 = vfadd.f32x8 s1, b\n  s3 = vfadd.f32x8 s2, c\n  return s3\n}\n").code) {
            assert!(!asm.contains("<bad>") && asm.contains("vfmadd") && asm.contains("vmovaps"));
        }

        // AVX1-only float suite
        let flt = compile_for(LINUX, "decl @__forge_x86_unpcklpd_256(v256, v256) -> v256 import\ndecl @__forge_x86_unpckhpd_256(v256, v256) -> v256 import\ndecl @__forge_x86_blendps_256_85(v256, v256) -> v256 import\ndecl @__forge_x86_blendvps_256(v256, v256, v256) -> v256 import\ndecl @__forge_x86_vtestz_ps_256(v256, v256) -> i32 import\ndecl @__forge_x86_cvtps2pd_256(v128) -> v256 import\ndecl @__forge_x86_cvtpd2ps_256(v256) -> v128 import\ndecl @__forge_x86_maskload_ps_256(i64, v256) -> v256 import\ndecl @__forge_x86_maskstore_ps_256(i64, v256, v256) import\nfunc @avx1_float_suite(v256, v256, v128, i64, f32) -> i32 export target_features \"avx\" {\nblock0(a: v256, b: v256, c128: v128, ptr: i64, s: f32):\n  sp = splat.f32x8 s\n  mn = vfmin.f32x8 a, b\n  mx = vfmax.f32x8 mn, sp\n  fl = vfloor.f32x8 mx\n  cmp = vfcmp.f32x8 lt fl, b\n  bl = call @__forge_x86_blendvps_256(a, b, cmp)\n  ld = call @__forge_x86_maskload_ps_256(ptr, cmp)\n  add = vfadd.f32x8 bl, ld\n  sub = vfsub.f32x8 bl, ld\n  as_ps = call @__forge_x86_blendps_256_85(add, sub)\n  call @__forge_x86_maskstore_ps_256(ptr, cmp, as_ps)\n  lo = call @__forge_x86_unpcklpd_256(a, b)\n  hi = call @__forge_x86_unpckhpd_256(a, b)\n  hd = vfadd.f64x4 lo, hi\n  w = call @__forge_x86_cvtps2pd_256(c128)\n  hd2 = vfadd.f64x4 hd, w\n  n128 = call @__forge_x86_cvtpd2ps_256(hd2)\n  nm = vbitmask.f32x4 n128\n  m = vbitmask.f32x8 as_ps\n  t = call @__forge_x86_vtestz_ps_256(as_ps, cmp)\n  r0 = iadd.i32 m, t\n  res = iadd.i32 r0, nm\n  return res\n}\n");
        if let Some(asm) = dis("avx1-flt", &flt.code) {
            assert!(!asm.contains("<bad>"));
            for e in ["vminps", "vmaxps", "vroundps", "vcmpltps", "vblendvps", "vmaskmovps", "vaddsubps", "vhaddpd", "vcvtps2pd", "vcvtpd2ps", "vmovmskps", "vtestps", "vinsertf128"] { assert!(asm.contains(e), "{e}"); }
            for f in ["vpand\tymm", "vpor\tymm", "vpxor\tymm", "vinserti128", "vbroadcastss\tymm"] { assert!(!asm.contains(f), "{f}"); }
        }
    }

    #[test]
    fn avx2_vicmp_mem_fold_vpermps_and_dequant() {
        let cf = compile_for(LINUX, "func @scan_eq(i64, i8) -> i32 export target_features \"avx,avx2\" {\nblock0(ptr: i64, needle: i8):\n  splat128 = splat.i8x16 needle\n  v128 = load.v128 notrap ptr\n  eq128 = vicmp.i8x16 eq v128, splat128\n  m128 = vbitmask.i8x16 eq128\n  splat256 = splat.i8x32 needle\n  v256 = load.v256 notrap ptr+16\n  eq256 = vicmp.i8x32 eq v256, splat256\n  m256 = vbitmask.i8x32 eq256\n  res = bor m128, m256\n  return res\n}\n");
        if let Some(asm) = dis("vicmp-mem", &cf.code) {
            let norm = asm.split_whitespace().collect::<Vec<_>>().join(" ");
            assert!(norm.contains("vpbroadcastb xmm") && norm.contains("vpcmpeqb xmm") && norm.contains("xmmword ptr") && norm.contains("vpcmpeqb ymm") && norm.contains("ymmword ptr"));
            assert!(!norm.contains("vmovdqu") && !norm.contains("vmovups") && !norm.contains("vmovupd") && !norm.contains("vpshufb"));
        }
        // vpermps vvvv/rm order + gating
        let perm = |feat: &str| format!("decl @__forge_x86_vpermps_256(v256, v256) -> v256 import\nfunc @permps(v256, v256) -> v256 export target_features \"{feat}\" {{\nblock0(src: v256, idx: v256):\n  r = call @__forge_x86_vpermps_256(src, idx)\n  return r\n}}\nfunc @permps_mem(i64, i64, i64) export target_features \"{feat}\" {{\nblock0(src_p: i64, idx_p: i64, out: i64):\n  src = load.v256 notrap src_p\n  idx = load.v256 notrap idx_p\n  r = call @__forge_x86_vpermps_256(src, idx)\n  store notrap r, out\n  return\n}}\n");
        assert_eq!(compile_named(LINUX, &perm("avx2"), "permps").code, [0xC4, 0xE2, 0x75, 0x16, 0xC0, 0xC3]);
        if let Some(asm) = dis("vpermps-mem", &compile_named(LINUX, &perm("avx2"), "permps_mem").code) {
            let insns: Vec<(&str, Vec<&str>)> = asm.lines().filter_map(|l| {
                let m = l.split_whitespace().find(|w| w.starts_with('v') && w.chars().all(|c| c.is_ascii_alphanumeric()))?;
                Some((m, l[l.find(m)? + m.len()..].split(',').map(str::trim).filter(|o| !o.is_empty()).collect()))
            }).collect();
            for (m, ops) in &insns { assert!(!matches!(*m, "vmovss" | "vextractps" | "vinsertps") && !ops.iter().any(|o| o.contains("rsp"))); }
            let loaded = |b: &str| insns.iter().find(|(m, ops)| *m == "vmovups" && ops.get(1).is_some_and(|o| o.contains(&format!("[{b}]")))).map(|(_, ops)| ops[0]).unwrap();
            let perms: Vec<_> = insns.iter().filter(|(m, _)| *m == "vpermps").map(|(_, ops)| ops).collect();
            assert!(perms.len() == 1 && perms[0][1..] == [loaded("rsi"), loaded("rdi")]);
        }
        assert!(matches!(try_compile_named(LINUX, &perm("avx"), Some("permps")), Err(CodegenError::Unsupported(_))));

        // v256 vutof, varshifts, vpmovzx, vshufps
        let dq = "func @dequant(v128, v256, v256, v256) -> v256 export target_features \"avx2\" {\nblock0(bytes8: v128, shl: v256, shr: v256, sra: v256):\n  z = vconst 0, 0\n  lo = shuffle bytes8, z, [0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16]\n  hi = shuffle bytes8, z, [4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7, 16, 16, 16]\n  w = vconcat lo, hi\n  a = vishl.i32x8 w, shl\n  b = vushr.i32x8 a, shr\n  c = vsshr.i32x8 b, sra\n  f = vutof.f32x8 c\n  return f\n}\nfunc @deinterleave(v128, v128) -> v128 export target_features \"avx2\" {\nblock0(a: v128, b: v128):\n  r = shuffle a, b, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27]\n  return r\n}\n";
        if let Some(asm) = dis("dequant", &compile_named(LINUX, dq, "dequant").code) {
            for w in ["vpmovzxbd", "vpsllvd", "vpsrlvd", "vpsravd", "vcvtdq2ps", "ymm"] { assert!(asm.contains(w), "{w}"); }
        }
        if let Some(asm) = dis("shufps128", &compile_named(LINUX, dq, "deinterleave").code) { assert!(asm.contains("vshufps")); }
    }
}

// ========================================================================= Signed Dword to Double (`cvtdq2pd` + `pshufd 0x50`)

mod signed_dword_to_double {
    use super::*;
    use forge_ir::IntCC;

    const HOST: &str = if cfg!(windows) { WIN64 } else { LINUX };
    const SETS: [(&str, &str); 2] = [("sse2", ""), ("avx", "avx")];
    const NA_REAL: u64 = 0x7ff0_0000_0000_07a2;

    struct Source { name: &'static str, load: &'static str, after: &'static str, folds: bool }
    const SOURCES: [Source; 7] = [
        Source { name: "register", load: "  v = load.v128 p\n", after: "", folds: false },
        Source { name: "memory", load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n", after: "", folds: true },
        Source { name: "volatile", load: "  l = load.i64 volatile p\n  v = insertlane.i64x2 z, l, 0\n", after: "", folds: false },
        Source { name: "write before the insert", load: "  l = load.i64 p\n  n = iconst.i64 7\n  store n, p\n  v = insertlane.i64x2 z, l, 0\n", after: "", folds: false },
        Source { name: "write after the insert", load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n  n = iconst.i64 7\n  store n, p\n", after: "", folds: false },
        Source { name: "shared load", load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n", after: "  store l, q+16\n", folds: false },
        Source { name: "shared insert", load: "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n", after: "  store v, q+16\n", folds: false },
    ];

    fn widen(v: &str, y: &str) -> String {
        format!("  {y}w = shuffle {v}, z, [0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16]\n  {y}x = vbxor.i64x2 {y}w, k\n  {y} = visub.i64x2 {y}x, k\n")
    }
    fn convert(s: &Source) -> String { format!("{}{}  r = vstof.f64x2 y\n  store r, q\n{}  return\n", s.load, widen("v", "y"), s.after) }
    fn mask(cc: IntCC, as_double: bool) -> String {
        let res = if as_double { "  r = vstof.f64x2 y\n  store r, q\n" } else { "  store y, q\n" };
        format!("  a = load.v128 p\n  b = load.v128 p+16\n  v = vicmp.i32x4 {} a, b\n{}{res}  return\n", cc.name(), widen("v", "y"))
    }
    fn sign_extend() -> String { format!("  v = load.v128 p\n{}  store y, q\n  return\n", widen("v", "y")) }
    fn na_aware() -> String {
        format!("  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n  na = vconst 0x8000000080000000, 0x8000000080000000\n  e = vicmp.i32x4 eq v, na\n{}{}  c = vstof.f64x2 y\n  nr = vconst {NA_REAL}, {NA_REAL}\n  r = vselect m, nr, c\n  store r, q\n  return\n", widen("e", "m"), widen("v", "y"))
    }
    fn build(triple: &str, sig: &str, feat: &str, params: &str, body: &str) -> CompiledFunction {
        let attrs = if feat.is_empty() { String::new() } else { format!(" target_features \"{feat}\"") };
        let f = compile_for(triple, &format!("func @f{sig} export{attrs} {{\nblock0({params}):\n  z = vconst 0, 0\n  k = vconst 0x80000000, 0x80000000\n{body}}}\n"));
        assert!(f.relocs.is_empty());
        f
    }
    fn build_host(feat: &str, body: &str) -> CompiledFunction { build(HOST, "(i64, i64)", feat, "p: i64, q: i64", body) }
    fn operands(code: &[u8], vex: bool, pfx: u8, op: u8) -> Option<&[u8]> {
        let vb = if pfx == 0x66 { 0x79 } else { 0x7a };
        match *code {
            [0xc5, b, o, ref r @ ..] if vex && b & 0x7f == vb && o == op => Some(r),
            [0xc4, m, b, o, ref r @ ..] if vex && m & 0x1f == 1 && b == vb && o == op => Some(r),
            [p, 0x0f, o, ref r @ ..] if !vex && p == pfx && o == op => Some(r),
            [p, 0x40..=0x4f, 0x0f, o, ref r @ ..] if !vex && p == pfx && o == op => Some(r),
            _ => None,
        }
    }
    fn cvtdq2pd(code: &[u8], vex: bool) -> (usize, usize) {
        let m: Vec<u8> = (0..code.len()).filter_map(|i| operands(&code[i..], vex, 0xf3, 0xe6)?.first().copied()).collect();
        let reg = m.iter().filter(|&&b| b >= 0xc0).count();
        (reg, m.len() - reg)
    }
    fn pshufd_0x50(code: &[u8], vex: bool) -> usize {
        (0..code.len()).filter(|&i| matches!(operands(&code[i..], vex, 0x66, 0x70), Some([0xc0..=0xff, 0x50, ..]))).count()
    }

    #[test]
    fn cvtdq2pd_and_pshufd_lowering() {
        let mem = "  l = load.i64 p\n  v = insertlane.i64x2 z, l, 0\n";
        for (feat, params, load, code) in [
            ("", "v: v128", "", [0xf3u8, 0x0f, 0xe6, 0xc0, 0xc3]), ("", "p: i64", mem, [0xf3, 0x0f, 0xe6, 0x07, 0xc3]),
            ("avx", "v: v128", "", [0xc5, 0xfa, 0xe6, 0xc0, 0xc3]), ("avx", "p: i64", mem, [0xc5, 0xfa, 0xe6, 0x07, 0xc3]),
        ] {
            let f = build(LINUX, &format!("({}) -> v128", &params[3..]), feat, params, &format!("{load}{}  r = vstof.f64x2 y\n  return r\n", widen("v", "y")));
            assert_eq!(f.code, code);
        }
        for (set, feat) in SETS {
            for s in &SOURCES {
                assert_eq!(cvtdq2pd(&build_host(feat, &convert(s)).code, set == "avx"), if s.folds { (0, 1) } else { (1, 0) }, "{set} {}", s.name);
            }
            let cnt = |b: &str| { let c = build_host(feat, b).code; (pshufd_0x50(&c, set == "avx"), cvtdq2pd(&c, set == "avx")) };
            for &cc in IntCC::ALL {
                assert_eq!(cnt(&mask(cc, false)), (1, (0, 0)), "{set} {}", cc.name());
                assert_eq!(cnt(&mask(cc, true)), (0, (1, 0)), "{set} {} f64", cc.name());
            }
            assert_eq!(cnt(&sign_extend()), (0, (0, 0)));
            assert_eq!(cnt(&na_aware()), (1, (1, 0)));
        }
    }

    #[test]
    #[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
    fn conversions_and_masks_execute_on_x86_64() {
        #[cfg(target_arch = "x86_64")]
        native::run_all();
        #[cfg(not(target_arch = "x86_64"))]
        panic!("this test runs x86-64 code");
    }

    #[cfg(target_arch = "x86_64")]
    mod native {
        use std::io::Write as _;
        use super::*;
        use crate::common::{executable, pages};

        type Kernel = unsafe extern "C" fn(*mut u8, *mut u64);
        const VALUES: [i32; 4] = [i32::MIN, -1, 0, i32::MAX];
        const CANARY: u64 = 0x5ca1_ab1e_5ca1_ab1e;
        const READABLE: usize = 0x4000;

        fn report(line: &str) { writeln!(std::io::stderr().lock(), "signed_dword_to_double: {line}").unwrap(); }
        fn available(test: &str, set: &str) -> bool {
            if set != "avx" || std::arch::is_x86_feature_detected!("avx") { return true; }
            report(&format!("SKIPPED {test}, {set}: no AVX on this CPU"));
            let required = std::env::var("FORGE_TEST_REQUIRE_AVX").is_ok_and(|v| !v.is_empty() && v != "0");
            assert!(!required, "FORGE_TEST_REQUIRE_AVX is set and this CPU has no AVX");
            false
        }
        fn kernel(cf: &CompiledFunction) -> Kernel {
            let at = executable(&image(cf));
            // SAFETY: `at` is an executable mapping of `cf`'s image matching `Kernel`.
            unsafe { std::mem::transmute::<*mut std::ffi::c_void, Kernel>(at) }
        }
        fn input_pages() -> &'static mut [u8] {
            let at = pages::new(2 * READABLE);
            // SAFETY: guard page after `READABLE` writable bytes.
            unsafe { pages::protect(at.add(READABLE), READABLE, pages::NO_ACCESS); std::slice::from_raw_parts_mut(at, READABLE) }
        }
        fn call(f: Kernel, input: &mut [u8]) -> [u64; 4] {
            let mut out = [CANARY; 4];
            // SAFETY: `f` accesses only `input` and `out`.
            unsafe { f(input.as_mut_ptr(), out.as_mut_ptr()) };
            out
        }
        fn word(b: &[u8]) -> u64 { u64::from_le_bytes(*b.first_chunk().unwrap()) }
        fn sweep(name: &str, cf: &CompiledFunction, size: usize, want: impl Fn([i32; 2], u64) -> ([u64; 4], u64), wrong: &mut Vec<String>) -> usize {
            let (f, mem, mut calls) = (kernel(cf), input_pages(), 0);
            for x in VALUES {
                for y in VALUES {
                    let mut inp = [0x5a; 16];
                    inp[..4].copy_from_slice(&x.to_le_bytes());
                    inp[4..8].copy_from_slice(&y.to_le_bytes());
                    let exp = want([x, y], word(&inp));
                    for at in (0..64).chain([READABLE - size]) {
                        mem[at..at + size].copy_from_slice(&inp[..size]);
                        let got = (call(f, &mut mem[at..]), word(&mem[at..]));
                        calls += 1;
                        if got != exp { wrong.push(format!("{name}, {x},{y} @{at}: got {got:x?}, want {exp:x?}")); }
                    }
                }
            }
            calls
        }
        fn holds(cc: IntCC, a: i32, b: i32) -> bool {
            let (ua, ub) = (a as u32, b as u32);
            match cc { IntCC::Eq => a == b, IntCC::Ne => a != b, IntCC::Slt => a < b, IntCC::Sle => a <= b, IntCC::Sgt => a > b, IntCC::Sge => a >= b, IntCC::Ult => ua < ub, IntCC::Ule => ua <= ub, IntCC::Ugt => ua > ub, IntCC::Uge => ua >= ub }
        }

        pub fn run_all() {
            let mut wrong = Vec::new();
            for (set, feat) in SETS {
                if !available("conversions", set) { continue; }
                let (mut calls, mut folded) = (0, 0);
                for s in &SOURCES {
                    let cf = build_host(feat, &convert(s));
                    folded += cvtdq2pd(&cf.code, set == "avx").1;
                    let size = if s.name == "register" { 16 } else { 8 };
                    calls += sweep(&format!("{set}, {}", s.name), &cf, size, |[x, y], w| {
                        let (t, f, l) = match s.name { "write before the insert" | "write after the insert" => (CANARY, CANARY, 7), "shared load" => (w, CANARY, w), "shared insert" => (w, 0, w), _ => (CANARY, CANARY, w) };
                        ([f64::from(x).to_bits(), f64::from(y).to_bits(), t, f], l)
                    }, &mut wrong);
                }
                let real = |x: i32| if x == i32::MIN { NA_REAL } else { f64::from(x).to_bits() };
                calls += sweep(&format!("{set}, NA"), &build_host(feat, &na_aware()), 8, |[x, y], w| ([real(x), real(y), CANARY, CANARY], w), &mut wrong);
                report(&format!("EXECUTED conversions, {set}: {calls} calls, {folded} of 8 functions convert from memory"));

                let mut mcalls = sweep(&format!("{set}, no mask"), &build_host(feat, &sign_extend()), 16, |[x, y], w| ([i64::from(x) as u64, i64::from(y) as u64, CANARY, CANARY], w), &mut wrong);
                let (mem, mut shufs) = (input_pages(), 0);
                for &cc in IntCC::ALL {
                    for as_double in [false, true] {
                        let cf = build_host(feat, &mask(cc, as_double));
                        shufs += pshufd_0x50(&cf.code, set == "avx");
                        let f = kernel(&cf);
                        for n in 0..256usize {
                            let v = |d: usize| VALUES[(n >> (2 * d)) & 3];
                            let (a, b) = ([v(0), v(1), v(0), v(1)], [v(2), v(3), v(3), v(2)]);
                            let at = n % 64;
                            for (lane, val) in a.iter().chain(&b).enumerate() { mem[at + 4 * lane..][..4].copy_from_slice(&val.to_le_bytes()); }
                            let got = call(f, &mut mem[at..]);
                            let ln = |i: usize| match (holds(cc, a[i], b[i]), as_double) { (false, _) => 0, (true, false) => u64::MAX, (true, true) => (-1.0f64).to_bits() };
                            let exp = [ln(0), ln(1), CANARY, CANARY];
                            mcalls += 1;
                            if got != exp { wrong.push(format!("{set}, {} f64={as_double} @{at}: {got:x?} != {exp:x?}", cc.name())); }
                        }
                    }
                }
                report(&format!("EXECUTED masks, {set}: {mcalls} calls, {shufs} of 10 masks widen with pshufd"));
            }
            assert!(wrong.is_empty(), "{} wrong results:\n{}", wrong.len(), wrong[..wrong.len().min(8)].join("\n"));
        }
    }
}

// ========================================================================= Float `vselect` Lowering

mod vec_select_float {
    use super::*;

    fn is_f64(shape: &str) -> bool { shape.starts_with("f64") }
    fn words(shape: &str) -> usize { if matches!(shape, "f32x4" | "f64x2") { 2 } else { 4 } }
    fn splat_w(shape: &str, bits: u64) -> u64 { if is_f64(shape) { bits } else { let b = bits as u32; u64::from(b) | (u64::from(b) << 32) } }
    fn has_cmp(asm: &str) -> bool { ["cmpps", "cmppd", "cmpeqps", "cmpeqpd", "cmpltps", "cmpltpd", "cmpleps", "cmplepd", "cmpneqps", "cmpneqpd", "cmpnltps", "cmpnltpd", "cmpnleps", "cmpnlepd", "cmpordps", "cmpordpd", "cmpunordps", "cmpunordpd"].iter().any(|m| asm.contains(m)) }
    fn has_sel(asm: &str) -> bool { asm.split_whitespace().any(|t| matches!(t, "pand" | "pandn" | "por" | "vpand" | "vpandn" | "vpor")) }
    fn fgrid(f64: bool) -> Vec<u64> {
        if f64 { [0.0f64, -0.0, 1.0, -1.0, 20.0, 1e300, -2.5, f64::MIN_POSITIVE / 2.0, f64::INFINITY, f64::NEG_INFINITY].iter().map(|v| v.to_bits()).chain([0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0001, 0x7ff0_0000_0000_0001]).collect() }
        else { [0.0f32, -0.0, 1.0, -1.0, 20.0, 3e38, -2.5, f32::MIN_POSITIVE / 2.0, f32::INFINITY, f32::NEG_INFINITY].iter().map(|v| u64::from(v.to_bits())).chain([0x7fc0_0000, 0xffc0_0001, 0x7f80_0001]).collect() }
    }
    fn fcmp(f64: bool, cc: &str, x: u64, y: u64) -> bool {
        let (ord, eq, lt, le, gt, ge) = if f64 { let (a, b) = (f64::from_bits(x), f64::from_bits(y)); (!a.is_nan() && !b.is_nan(), a == b, a < b, a <= b, a > b, a >= b) }
            else { let (a, b) = (f32::from_bits(x as u32), f32::from_bits(y as u32)); (!a.is_nan() && !b.is_nan(), a == b, a < b, a <= b, a > b, a >= b) };
        match cc { "eq" => eq, "ne" => !eq, "lt" => lt, "le" => le, "gt" => gt, "ge" => ge, "ord" => ord, "uno" => !ord, _ => unreachable!() }
    }
    fn prep(shape: &str) -> &'static str { if is_f64(shape) { "  xf = bitcast.f64 a\n  yf = bitcast.f64 b\n" } else { "  ai = trunc.i32 a\n  bi = trunc.i32 b\n  xf = bitcast.f32 ai\n  yf = bitcast.f32 bi\n" } }
    fn zdecl(shape: &str) -> &'static str { if matches!(shape, "f32x4" | "f64x2") { "  z = vconst 0x0, 0x0\n" } else { "  z0 = vconst 0x0, 0x0\n  z = vconcat z0, z0\n" } }
    fn run_splat(name: &str, funcs: &[(CompiledFunction, &'static str, Vec<(u64, u64, u64)>)]) {
        let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
        let mut main = String::from("int main(void) {\n int bad = 0;\n");
        for (i, (_, shape, cases)) in funcs.iter().enumerate() {
            writeln!(c, "extern void f{i}(uint64_t, uint64_t, uint64_t *);\nstatic const uint64_t t{i}[][3] = {{").unwrap();
            for &(x, y, want) in cases { writeln!(c, "{{{x}ull, {y}ull, {want}ull}},").unwrap(); }
            c.push_str("};\n");
            writeln!(main, " for (int k = 0; k < {}; k++) {{ uint64_t out[4] = {{0}}; f{i}(t{i}[k][0], t{i}[k][1], out);", cases.len()).unwrap();
            for w in 0..words(shape) { writeln!(main, "  if (out[{w}] != t{i}[k][2]) {{ bad = 1; printf(\"f{i} case %d w{w}=%llx want %llx\\n\", k, (long long)out[{w}], (long long)t{i}[k][2]); break; }}").unwrap(); }
            main.push_str(" }\n");
        }
        c.push_str(&main);
        c.push_str(" if (!bad) puts(\"ok\");\n return bad;\n}\n");
        let refs: Vec<&CompiledFunction> = funcs.iter().map(|(f, _, _)| f).collect();
        run_c_asm(&format!("vsf-{name}"), &refs, &c, &[]);
    }

    #[test]
    fn strict_minmax_zero_arm_clamp_and_reused_cmp() {
        let shapes = [("f32x4", ""), ("f32x4", " target_features \"avx\""), ("f64x2", ""), ("f64x2", " target_features \"avx\""), ("f32x8", " target_features \"avx2\""), ("f64x4", " target_features \"avx2\"")];
        let mut mm = Vec::new();
        for (shape, feat) in shapes {
            let (f64, grid) = (is_f64(shape), fgrid(is_f64(shape)));
            for cc in ["lt", "gt"] {
                for swap in [false, true] {
                    let (a, b) = if swap { ("y", "x") } else { ("x", "y") };
                    let f = compile(&format!("func @f(i64, i64, i64) export{feat} {{\nblock0(a: i64, b: i64, out: i64):\n{}  x = splat.{shape} xf\n  y = splat.{shape} yf\n  c = vfcmp.{shape} {cc} x, y\n  m = vselect c, {a}, {b}\n  store m, out\n  return\n}}\n", prep(shape)));
                    if let Some(asm) = disasm_objdump(&format!("mm-{shape}-{cc}-{swap}"), &f.code, true) {
                        let (mn, mx) = if f64 { ("minpd", "maxpd") } else { ("minps", "maxps") };
                        let (want, other) = if (cc == "gt") != swap { (mx, mn) } else { (mn, mx) };
                        assert!(asm.contains(want) && !asm.contains(other) && !has_cmp(&asm) && !has_sel(&asm));
                    }
                    let cases = grid.iter().flat_map(|&x| grid.iter().map(move |&y| (x, y, splat_w(shape, if fcmp(f64, cc, x, y) { if swap { y } else { x } } else if swap { x } else { y })))).collect();
                    mm.push((f, shape, cases));
                }
            }
        }
        for shape in ["f32x8", "f64x4"] {
            let f = compile(&format!("func @f(i64, i64, i64) export target_features \"avx\" {{\nblock0(a: i64, b: i64, out: i64):\n{}  x = splat.{shape} xf\n  y = splat.{shape} yf\n  c = vfcmp.{shape} lt x, y\n  m = vselect c, x, y\n  store m, out\n  return\n}}\n", prep(shape)));
            if let Some(asm) = disasm_objdump(&format!("mm-avx1-{shape}"), &f.code, true) {
                assert!(asm.contains(if is_f64(shape) { "vminpd" } else { "vminps" }) && !has_sel(&asm));
            }
        }
        run_splat("minmax", &mm);

        let mut zf = Vec::new();
        for (shape, feat) in shapes {
            let (f64, grid) = (is_f64(shape), fgrid(is_f64(shape)));
            for (nm, cc, rhs, a, b, za, uy) in [("ne_zx", "ne", "x", "z", "x", true, false), ("eq_xz", "eq", "x", "x", "z", false, false), ("ord_xz", "ord", "x", "x", "z", false, false), ("uno_zx", "uno", "x", "z", "x", true, false), ("ne_xz", "ne", "x", "x", "z", false, false), ("ord_zx", "ord", "x", "z", "x", true, false), ("gt_xz", "gt", "y", "x", "z", false, true)] {
                let f = compile(&format!("func @f(i64, i64, i64) export{feat} {{\nblock0(a: i64, b: i64, out: i64):\n{}  x = splat.{shape} xf\n  y = splat.{shape} yf\n{}  c = vfcmp.{shape} {cc} x, {rhs}\n  m = vselect c, {a}, {b}\n  store m, out\n  return\n}}\n", prep(shape), zdecl(shape)));
                if let Some(asm) = disasm_objdump(&format!("z-{shape}-{nm}"), &f.code, true) {
                    assert!(has_cmp(&asm) && asm.contains("andps") && !has_sel(&asm) && !asm.contains("blend"));
                }
                let cases = if uy { grid.iter().flat_map(|&x| grid.iter().map(move |&y| (x, y, splat_w(shape, if fcmp(f64, cc, x, y) { x } else { 0 })))).collect() }
                    else { grid.iter().map(|&x| (x, 0, splat_w(shape, if fcmp(f64, cc, x, x) { if za { 0 } else { x } } else if za { x } else { 0 }))).collect() };
                zf.push((f, shape, cases));
            }
        }
        run_splat("zero", &zf);

        let mut cl = Vec::new();
        for (shape, feat) in [("f32x4", ""), ("f32x8", " target_features \"avx2\"")] {
            let f = compile(&format!("func @f(i64, i64, i64) export{feat} {{\nblock0(a: i64, b: i64, out: i64):\n{}  x = splat.{shape} xf\n  y = splat.{shape} yf\n{}  lof = fconst.f32 0xbf800000\n  lo = splat.{shape} lof\n  hif = fconst.f32 0x3f800000\n  hi = splat.{shape} hif\n  nan = vfcmp.{shape} ne x, x\n  xz = vselect nan, z, x\n  c1 = vfcmp.{shape} lt xz, lo\n  t = vselect c1, lo, xz\n  c2 = vfcmp.{shape} gt t, hi\n  r = vselect c2, hi, t\n  store r, out\n  return\n}}\n", prep(shape), zdecl(shape)));
            if let Some(asm) = disasm_objdump(&format!("cl-{shape}"), &f.code, true) {
                assert!(asm.contains("minps") && asm.contains("maxps") && asm.contains("andps") && has_cmp(&asm) && !has_sel(&asm) && !asm.contains("blend"));
            }
            let cases = fgrid(false).into_iter().map(|x| {
                let xv = f32::from_bits(x as u32);
                (x, 0, splat_w(shape, u64::from(if xv.is_nan() { 0.0f32.to_bits() } else { xv.clamp(-1.0, 1.0).to_bits() })))
            }).collect();
            cl.push((f, shape, cases));
        }
        run_splat("clamp", &cl);

        // Reused comparison must stay unfused
        let ru = compile("func @f(i64, i64, i64) export target_features \"avx2\" {\nblock0(a: i64, b: i64, out: i64):\n  ai = trunc.i32 a\n  bi = trunc.i32 b\n  xf = bitcast.f32 ai\n  yf = bitcast.f32 bi\n  x = splat.f32x8 xf\n  y = splat.f32x8 yf\n  c = vfcmp.f32x8 lt x, y\n  m = vselect c, x, y\n  store m, out\n  store c, out+32\n  return\n}\n");
        if let Some(asm) = disasm_objdump("reused-cmp", &ru.code, true) { assert!(has_cmp(&asm) && has_sel(&asm)); }
    }
}

// ========================================================================= Win64 YMM Reload Across Call

mod win64_ymm_reload {
    use super::*;
    use forge_codegen::Triple;

    const PIVOT: u8 = 0x5b;
    const TEMPS: std::ops::Range<usize> = 0..10;
    const SIDE: usize = 512;
    const JOIN: usize = 544;
    const SECOND: usize = 576;

    struct Caller { name: &'static str, triple: &'static str, conv: &'static str }
    const SYSV: Caller = Caller { name: "sysv-calls-win64", triple: LINUX, conv: "" };
    const CALLERS: [Caller; 3] = [
        SYSV,
        Caller { name: "win64cc-calls-win64", triple: LINUX, conv: " win64cc" },
        Caller { name: "windows-calls-win64", triple: WIN64, conv: "" },
    ];

    fn build(caller: &Caller, temps: usize, second_call: bool) -> CompiledFunction {
        let mut ir = format!("func @f(i64, i64, i64) -> i64{} export target_features \"avx2\" {{\n  sig0 = (i64) -> i64 win64cc\nblock0(p: i64, g: i64, x: i64):\n  v = load.v256 p\n  r0 = call_indirect sig0, g(x)\n  k = iconst.i64 {PIVOT}\n  c = icmp eq r0, k\n  brif c, block2, block1\nblock1:\n", caller.conv);
        if second_call { writeln!(ir, "  r1 = call_indirect sig0, g(r0)\n  store r1, p+{SECOND}").unwrap(); }
        for i in 0..temps { writeln!(ir, "  t{i} = load.v256 p+{}", 32 * (i + 1)).unwrap(); }
        writeln!(ir, "  a0 = viadd.i64x4 v, v").unwrap();
        for i in 0..temps { writeln!(ir, "  a{} = vbxor.i64x4 a{i}, t{i}", i + 1).unwrap(); }
        for i in 0..temps { writeln!(ir, "  a{} = viadd.i64x4 a{}, t{i}", temps + i + 1, temps + i).unwrap(); }
        writeln!(ir, "  store a{}, p+{SIDE}\n  jump block2\nblock2:\n  z = viadd.i64x4 v, v\n  store z, p+{JOIN}\n  return r0\n}}", 2 * temps).unwrap();
        let m = parse_verify(&ir);
        let mut body = m.defined_funcs().next().unwrap().1.clone();
        body.emit_order = body.layout.clone();
        let f = forge_x86_64::isa(Triple::parse(caller.triple).unwrap()).compile_function(&m.decls, &body, &mut Default::default()).unwrap();
        assert!(f.relocs.is_empty());
        f
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    struct Reload { ymm: u8, base: u8, disp: i32 }
    fn reload(code: &[u8]) -> Option<(Reload, usize)> {
        let (high, modrm, rest) = match *code { [0xc5, 0xfc, 0x10, m, ref r @ ..] => (0, m, r), [0xc5, 0x7c, 0x10, m, ref r @ ..] => (8, m, r), _ => return None };
        let (base, rest, len) = match (modrm & 7, modrm >> 6) { (4, _) if rest.first() == Some(&0x24) => (4, &rest[1..], 5), (5, 1 | 2) => (5, rest, 4), _ => return None };
        let (disp, len) = match modrm >> 6 { 0 => (0, len), 1 => (i32::from(*rest.first()? as i8), len + 1), 2 => (i32::from_le_bytes(*rest.first_chunk::<4>()?), len + 4), _ => return None };
        Some((Reload { ymm: high + ((modrm >> 3) & 7), base, disp }, len))
    }
    fn reloads(code: &[u8]) -> Vec<Reload> { (0..code.len()).filter_map(|i| reload(&code[i..])).map(|(r, _)| r).collect() }
    fn find_at(code: &[u8], from: usize, p: impl Fn(&[u8]) -> bool) -> Option<usize> { (from..code.len()).find(|&i| p(&code[i..])) }
    fn branch(code: &[u8]) -> (usize, Vec<Reload>) {
        let call = find_at(code, 0, |c| c.starts_with(&VZEROUPPER)).unwrap();
        let cmp = find_at(code, call, |c| matches!(c, [0x48 | 0x49, 0x83, 0xf8..=0xff, PIVOT, ..])).unwrap();
        let mut at = cmp + 4;
        while let Some((_, len)) = reload(&code[at..]) { at += len; }
        assert!(matches!(code[at..], [0x74 | 0x75, ..] | [0x0f, 0x84 | 0x85, ..]));
        (at, reloads(&code[call..at]))
    }
    fn exposed(code: &[u8]) -> Option<Reload> { branch(code).1.into_iter().find(|r| r.ymm >= 6) }

    #[test]
    fn reload_stays_after_win64_call_and_drops_without_call() {
        for caller in &CALLERS {
            let mut regs = Vec::new();
            for temps in TEMPS {
                let f = build(caller, temps, true);
                let Some(before) = exposed(&f.code) else { continue };
                let second = find_at(&f.code, branch(&f.code).0, |c| c.starts_with(&VZEROUPPER)).expect("second vzeroupper");
                assert!(reloads(&f.code[second..]).contains(&before), "{}, {temps}: {before:?} missing", caller.name);
                regs.push(before.ymm);
            }
            assert!(!regs.is_empty(), "{}: no ymm6..15 reload before branch", caller.name);
            // Without the second call, edge hoisting drops the repeated reload.
            let dropped = TEMPS.filter(|&temps| {
                let f = build(caller, temps, false);
                let (at, before) = branch(&f.code);
                let after = reloads(&f.code[at..]);
                !before.is_empty() && before.iter().all(|r| !after.contains(r))
            }).count();
            assert!(dropped > 0, "{}: expected dropped reload without second call", caller.name);
        }
    }

    #[test]
    #[cfg_attr(not(target_arch = "x86_64"), ignore = "runs x86-64 code")]
    fn the_upper_half_survives_a_win64_call() {
        #[cfg(target_arch = "x86_64")]
        native::run();
        #[cfg(not(target_arch = "x86_64"))]
        panic!("this test runs x86-64 code");
    }

    #[cfg(target_arch = "x86_64")]
    mod native {
        use std::ffi::c_void;
        use std::io::Write as _;
        use super::*;
        use crate::common::executable;

        type Callee = unsafe extern "win64" fn(u64) -> u64;
        const WORDS: usize = 80;
        #[repr(C, align(32))]
        struct Buffer([u64; WORDS]);

        #[target_feature(enable = "avx")]
        unsafe extern "win64" fn callee(x: u64) -> u64 { std::arch::x86_64::_mm256_zeroupper(); x + 1 }
        fn report(line: &str) { writeln!(std::io::stderr().lock(), "win64_ymm_reload: {line}").unwrap(); }
        fn input() -> [u64; WORDS] { std::array::from_fn(|i| if i < SIDE / 8 { (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) } else { !0 }) }
        fn expected(temps: usize, x: u64) -> [u64; WORDS] {
            let start = input();
            let mut b = start;
            for lane in 0..4 {
                let twice = start[lane].wrapping_mul(2);
                if x + 1 != u64::from(PIVOT) {
                    let t = |i: usize| start[4 * (i + 1) + lane];
                    let xored = (0..temps).fold(twice, |a, i| a ^ t(i));
                    b[SIDE / 8 + lane] = (0..temps).fold(xored, |a, i| a.wrapping_add(t(i)));
                    b[SECOND / 8] = x + 2;
                }
                b[JOIN / 8 + lane] = twice;
            }
            b
        }

        pub fn run() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                report("SKIPPED, no AVX2 on this CPU: no 256-bit code ran");
                let required = std::env::var("FORGE_TEST_REQUIRE_AVX2").is_ok_and(|v| !v.is_empty() && v != "0");
                assert!(!required, "FORGE_TEST_REQUIRE_AVX2 is set and this CPU has no AVX2");
                return;
            }
            let mut wrong = Vec::new();
            for caller in &CALLERS {
                let sysv = caller.name == SYSV.name;
                if sysv && cfg!(windows) { continue; }
                let (mut calls, mut regs) = (0, Vec::new());
                for temps in TEMPS {
                    let f = build(caller, temps, true);
                    regs.extend(exposed(&f.code).map(|r| r.ymm));
                    let at = executable(&image(&f));
                    for x in [u64::from(PIVOT) - 1, 7] {
                        let mut buf = Buffer(input());
                        // SAFETY: `at` is compiled for `caller`'s ABI and accesses only `buf`.
                        let res = unsafe {
                            if sysv { std::mem::transmute::<*mut c_void, unsafe extern "sysv64" fn(*mut u64, Callee, u64) -> u64>(at)(buf.0.as_mut_ptr(), callee, x) }
                            else { std::mem::transmute::<*mut c_void, unsafe extern "win64" fn(*mut u64, Callee, u64) -> u64>(at)(buf.0.as_mut_ptr(), callee, x) }
                        };
                        calls += 1;
                        let want = expected(temps, x);
                        if res != x + 1 || buf.0 != want { wrong.push(format!("{}, {temps} f({x})={res}", caller.name)); }
                    }
                }
                report(&format!("EXECUTED {}: {calls} calls, 256-bit reloads in ymm{regs:?}", caller.name));
                assert!(!regs.is_empty(), "{}", caller.name);
            }
            assert!(wrong.is_empty(), "{} wrong results:\n{}", wrong.len(), wrong.join("\n"));
        }
    }
}

// ========================================================================= NV12 Lowering, Halves, Concat, Gather & Cycles

mod nv12_and_vectors {
    use super::*;

    const ROW_KERNEL: &str = r#"decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
decl @__forge_x86_vpermd_256(v256, v256) -> v256 import
func @row(i64, i64, i64, i64) export target_features "avx2" {
block0(y: i64, uv: i64, out: i64, width_d2: i64):
  two = iconst.i64 2
  blocks = ushr width_d2, two
  zero = iconst.i64 0
  idx0 = vconst 0x0, 0x100000001
  idx1 = vconst 0x200000002, 0x300000003
  dup = vconcat idx0, idx1
  sh0 = vconst 0x800000008, 0x800000008
  sh8 = vconcat sh0, sh0
  jump block1(zero)
block1(i: i64):
  c = icmp ugt blocks, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  three = iconst.i64 3
  off = ishl i, three
  yp = iadd y, off
  yl = load.f64 notrap yp
  ys = splat.f64x2 yl
  l = call @__forge_x86_vpmovzxbd_256(ys)
  uvp = iadd uv, off
  uvl = load.f64 notrap uvp
  uvs = splat.f64x2 uvl
  z = vconst 0, 0
  w = shuffle uvs, z, [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23]
  wc = vconcat w, w
  p = call @__forge_x86_vpermd_256(wc, dup)
  sh = vishl.i32x8 p, sh8
  r = vbor.i32x8 l, sh
  five = iconst.i64 5
  o32 = ishl i, five
  op = iadd out, o32
  store r, op
  jump block1(i1)
block3:
  return
}
"#;

    fn dis_lines(tag: &str, code: &[u8]) -> Option<Vec<String>> {
        if let Some(ls) = disasm_llvm(&format!("nv12-{tag}"), code) {
            let mut out: Vec<String> = ls.into_iter().map(|l| l.text).collect();
            if let Some(end) = out.iter().position(|l| l == "ret") { out.truncate(end + 1); }
            return Some(out);
        }
        let dis = disasm_objdump(&format!("nv12-{tag}"), code, true)?;
        let mut out: Vec<String> = dis.lines().map(str::trim).filter(|l| l.contains(':') && !l.starts_with("disassembly") && !l.ends_with(':')).map(str::to_string).collect();
        if let Some(end) = out.iter().position(|l| l.ends_with("ret")) { out.truncate(end + 1); }
        Some(out)
    }

    #[test]
    fn nv12_row_lowering_parity_and_negatives() {
        let cf = compile(ROW_KERNEL);
        if let Some(lines) = dis_lines("row", &cf.code) {
            let any = |n: &str| lines.iter().any(|l| l.contains(n));
            let widen: Vec<_> = lines.iter().filter(|l| l.contains("vpmovzxbd")).collect();
            assert!(widen.len() == 2 && widen.iter().all(|l| l.contains("qword ptr [r") && !l.contains("rsp") && l.contains("ymm")));
            let shuf: Vec<_> = lines.iter().filter(|l| l.contains("vpshufb")).collect();
            assert!(shuf.len() == 1 && shuf[0].contains("ymm") && !shuf[0].contains("rip") && !shuf[0].contains("ptr ["));
            let mlds: Vec<_> = lines.iter().filter(|l| (l.contains("vmovups") || l.contains("vmovdqu")) && l.contains("ptr [rip")).collect();
            assert_eq!(mlds.len(), 1);
            assert!(lines.iter().position(|l| l == mlds[0]).unwrap() < lines.iter().position(|l| l.contains("vpshufb")).unwrap());
            for bad in ["vpmovzxwd", "vpermd", "vpslld", "vmovddup", "vmovsd", "vinserti128"] { assert!(!any(bad), "{bad}"); }
            assert!(lines.iter().filter(|l| !l.contains("nop") && !l.contains("int3")).count() <= 21);
        }
        run_c_asm("nv12-row", &[&cf], r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern void f0(const uint8_t*, const uint8_t*, uint8_t*, uint64_t);
static int check(uint64_t width) {
  uint8_t *y = malloc(width * 2 + 1), *uv = malloc(width * 2 + 1), *out = malloc(width * 8 + 1);
  for (uint64_t i = 0; i < width * 2; i++) { y[i] = (uint8_t)(i * 37 + 11); uv[i] = (uint8_t)(i * 53 + 7); }
  memset(out, 0, width * 8);
  f0(y, uv, out, width);
  for (uint64_t x = 0; x < width; x++) {
    uint32_t u = ((uint32_t)(uv[2 * x] | ((uint32_t)uv[2 * x + 1] << 8))) << 8;
    uint32_t a = (uint32_t)y[2 * x] | u, b = (uint32_t)y[2 * x + 1] | u;
    for (int k = 0; k < 4; k++) if (out[8 * x + k] != ((uint8_t*)&a)[k] || out[8 * x + 4 + k] != ((uint8_t*)&b)[k]) { free(y); free(uv); free(out); return 1; }
  }
  free(y); free(uv); free(out); return 0;
}
int main(void) { uint64_t w[] = {0, 4, 8, 12, 16, 20, 28, 32, 64, 256}; for (int i = 0; i < 10; i++) if (check(w[i])) return 1; puts("ok"); return 0; }"#, &[]);

        // Multi-use load stays unfolded; wrong permute idx / shift stays generic
        if let Some(lines) = dis_lines("multi", &compile("decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import\nfunc @row(i64) -> v256 export target_features \"avx2\" {\nblock0(p: i64):\n  yl = load.f64 notrap p\n  ys = splat.f64x2 yl\n  a = call @__forge_x86_vpmovzxbd_256(ys)\n  b = call @__forge_x86_vpmovzxbd_256(ys)\n  r = vbor.i32x8 a, b\n  return r\n}\n").code) {
            let w: Vec<_> = lines.iter().filter(|l| l.contains("vpmovzxbd")).collect();
            assert!(w.len() == 2 && w.iter().all(|l| !l.contains("qword ptr [")) && lines.iter().any(|l| l.contains("vmovddup")));
        }
        let wi = ROW_KERNEL.replace("idx0 = vconst 0x0, 0x100000001", "idx0 = vconst 0x400000004, 0x500000005").replace("idx1 = vconst 0x200000002, 0x300000003", "idx1 = vconst 0x600000006, 0x700000007");
        if let Some(lines) = dis_lines("widx", &compile(&wi).code) { assert!(lines.iter().any(|l| l.contains("vpermd")) && !lines.iter().any(|l| l.contains("vpshufb"))); }
        let ws = ROW_KERNEL.replace("sh0 = vconst 0x800000008, 0x800000008", "sh0 = vconst 0x400000004, 0x400000004");
        if let Some(lines) = dis_lines("wsh", &compile(&ws).code) { assert!(lines.iter().any(|l| l.contains("vpermd")) && lines.iter().any(|l| l.contains("vpslld")) && !lines.iter().any(|l| l.contains("vpshufb"))); }
    }

    #[derive(Clone, Copy)]
    struct Vex { at: usize, map: u8, l: bool, pp: u8, op: u8, modrm: u8, next: u8 }
    fn vex_insts(code: &[u8]) -> Vec<Vex> {
        (0..code.len()).filter_map(|i| match code[i] {
            0xC5 if i + 4 < code.len() => Some((1, code[i + 1], &code[i + 2..])),
            0xC4 if i + 5 < code.len() => Some((code[i + 1] & 0x1F, code[i + 2], &code[i + 3..])),
            _ => None,
        }.map(|(map, b, r)| Vex { at: i, map, l: b & 4 != 0, pp: b & 3, op: r[0], modrm: r[1], next: r[2] })).collect()
    }
    fn spills_nothing(c: &[u8]) -> bool { c[0] != 0x55 && !has(c, &[0x48, 0x83, 0xEC]) && !has(c, &[0x48, 0x81, 0xEC]) }
    fn vcopies(c: &[u8]) -> usize { vex_insts(c).iter().filter(|v| v.map == 1 && matches!(v.op, 0x28 | 0x29 | 0x10 | 0x11 | 0x6F | 0x7F) && v.modrm >= 0xC0).count() }

    #[test]
    fn vector_halves_vconcat_gather_and_cycles() {
        const AVX2: &str = "target_features \"avx2\"";
        let loads = |ir: &mut String, nm: &str, n: usize, base: usize| { for i in 0..n { writeln!(ir, "  {nm}{i} = load.v256 p+{}", base + 32 * i).unwrap(); } };

        // Low-half transpose & 128-bit consumer without copies or spills
        let mut ir = format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n");
        loads(&mut ir, "e", 5, 512); loads(&mut ir, "x", 8, 0);
        for k in 0..4 { writeln!(ir, "  la{k} = vhalf.lo x{}\n  lb{k} = vhalf.lo x{}\n  l{k} = vconcat la{k}, lb{k}\n  store l{k}, q+{}\n  ha{k} = vhalf.hi x{}\n  hb{k} = vhalf.hi x{}\n  h{k} = vconcat ha{k}, hb{k}\n  store h{k}, q+{}", 2 * k, 2 * k + 1, 64 * k, 2 * k, 2 * k + 1, 64 * k + 32).unwrap(); }
        for i in 0..5 { writeln!(ir, "  store e{i}, q+{}", 256 + 32 * i).unwrap(); }
        let c = compile(&(ir + "  return\n}\n")).code;
        let v = vex_insts(&c);
        assert!(v.iter().filter(|v| v.map == 3 && v.op == 0x38 && v.modrm >= 0xC0).count() == 4 && v.iter().filter(|v| v.map == 3 && v.op == 0x46 && v.modrm >= 0xC0).count() == 4 && vcopies(&c) == 0 && spills_nothing(&c));
        assert_eq!(vcopies(&compile(&format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  x = load.v256 p\n  y = load.v128 p+32\n  l = vhalf.lo x\n  s = viadd.i32x4 l, y\n  store s, q\n  w = viadd.i32x8 x, x\n  store w, q+32\n  return\n}}\n")).code), 0);

        // High halves extracted right next to use
        let mut ir = format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n");
        loads(&mut ir, "e", 4, 512); loads(&mut ir, "x", 8, 0); ir.push_str("  c = load.v128 p+768\n");
        for i in 0..8 { writeln!(ir, "  h{i} = vhalf.hi x{i}").unwrap(); }
        for i in 0..8 { writeln!(ir, "  l{i} = vhalf.lo x{i}\n  s{i} = viadd.i32x4 c, l{i}\n  store s{i}, q+{}", 16 * i).unwrap(); }
        for i in 0..8 { writeln!(ir, "  t{i} = viadd.i32x4 c, h{i}\n  store t{i}, q+{}", 128 + 16 * i).unwrap(); }
        for i in 0..4 { writeln!(ir, "  store e{i}, q+{}", 256 + 32 * i).unwrap(); }
        let c = compile(&(ir + "  return\n}\n")).code;
        let ext: Vec<usize> = vex_insts(&c).iter().filter(|v| v.map == 3 && v.op == 0x39 && v.modrm >= 0xC0).map(|v| v.at).collect();
        assert!(ext.len() == 8 && vcopies(&c) == 0 && spills_nothing(&c));
        for at in ext { let nx = &c[at + 6..]; assert!(matches!(nx[0], 0xC4 | 0xC5) && (if nx[0] == 0xC5 { nx[2] } else { nx[3] }) == 0xFE); }

        // vpalignr self-dword -> vpshufd
        let pal_ir = |k: u8, b: &str| format!("decl @__forge_x86_vpalignr_256_{k}(v256, v256) -> v256 import\nfunc @r(v256, v256) -> v256 export {AVX2} {{\nblock0(a: v256, b: v256):\n  r = call @__forge_x86_vpalignr_256_{k}(a, {b})\n  return r\n}}\n");
        let shufd = |c: &[u8]| -> Vec<u8> { vex_insts(c).iter().filter(|v| v.map == 1 && v.op == 0x70 && v.l && v.pp == 1 && v.modrm >= 0xC0).map(|v| v.next).collect() };
        let pal = |c: &[u8]| vex_insts(c).iter().filter(|v| v.map == 3 && v.op == 0x0F && v.l && v.modrm >= 0xC0).count();
        for (k, sel) in [(4u8, 0x39u8), (8, 0x4E), (12, 0x93)] {
            let ca = compile(&pal_ir(k, "a")).code;
            let cb = compile(&pal_ir(k, "b")).code;
            assert!(shufd(&ca) == [sel] && pal(&ca) == 0 && shufd(&cb).is_empty() && pal(&cb) == 1);
        }
        for k in [1u8, 6, 15] { let c = compile(&pal_ir(k, "a")).code; assert!(shufd(&c).is_empty() && pal(&c) == 1); }

        // AVX2 broadcast / insert / extract / ALU memory folds
        for (ir, map, op) in [
            (format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  a = load.v128 p\n  w = vconcat a, a\n  store w, q\n  return\n}}\n"), 2u8, 0x5Au8),
            (format!("data @k local rodata align 16 = \"0123456789abcdef\"\nfunc @t(i64) export {AVX2} {{\nblock0(q: i64):\n  p = symbol_addr @k\n  a = load.v128 p\n  w = vconcat a, a\n  store w, q\n  return\n}}\n"), 2, 0x5A),
            (format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  a = load.v128 p\n  b = load.v128 p+16\n  w = vconcat a, b\n  store w, q\n  return\n}}\n"), 3, 0x38),
            (format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  w = load.v256 p\n  h = vhalf.hi w\n  store h, q\n  return\n}}\n"), 3, 0x39),
            (format!("func @t(i64, i64) export {AVX2} {{\nblock0(p: i64, q: i64):\n  a = load.v256 p\n  b = load.v256 p+32\n  s = viadd.i64x4 a, b\n  store s, q\n  return\n}}\n"), 1, 0xD4),
        ] {
            let c = compile(&ir).code;
            assert_eq!(vex_insts(&c).iter().filter(|v| v.map == map && v.op == op && v.l && v.modrm < 0xC0).count(), 1, "{c:02x?}");
        }

        // vconcat of halves -> vperm2i128 / vperm2f128 + stride-2 interleaved shuffles
        let vex3a = |c: &[u8], op: u8| -> Vec<u8> { (3..c.len().saturating_sub(2)).filter(|&i| c[i - 3] == 0xC4 && c[i - 2] & 0x1F == 3 && c[i - 1] & 7 == 5 && c[i] == op && c[i + 1] >= 0xC0).map(|i| c[i + 2]).collect() };
        for (lo, hi, imm) in [("vhalf.hi a", "vhalf.hi b", 0x31u8), ("vhalf.lo a", "vhalf.hi b", 0x30), ("vhalf.hi a", "vhalf.lo b", 0x21)] {
            for (feat, op, other) in [("avx2", 0x46u8, 0x06u8), ("avx", 0x06, 0x46)] {
                let c = compile(&format!("func @f(v256, v256) -> v256 export target_features \"{feat}\" {{\nblock0(a: v256, b: v256):\n  x = {lo}\n  y = {hi}\n  z = vconcat x, y\n  return z\n}}\n")).code;
                assert!(vex3a(&c, op) == [imm] && vex3a(&c, other).is_empty() && [0x39, 0x19, 0x38, 0x18].iter().all(|&o| vex3a(&c, o).is_empty()));
            }
        }
        assert!(!compile("func @f(i64, i64) export {\nblock0(src: i64, dst: i64):\n  raw0 = load.v128 src\n  raw1 = load.v128 src+16\n  ev = shuffle raw0, raw1, [0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27]\n  od = shuffle raw0, raw1, [4,5,6,7,12,13,14,15,20,21,22,23,28,29,30,31]\n  lo = shuffle ev, od, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]\n  hi = shuffle ev, od, [8,9,10,11,24,25,26,27,12,13,14,15,28,29,30,31]\n  store lo, dst\n  store hi, dst+16\n  return\n}\n").code.is_empty());
        assert!(!compile("func @f(i64, i64) export target_features \"avx2\" {\nblock0(src: i64, dst: i64):\n  v0 = load.v256 src\n  v1 = load.v256 src+32\n  q0 = vhalf.lo v0\n  q1 = vhalf.hi v0\n  q2 = vhalf.lo v1\n  q3 = vhalf.hi v1\n  ev_lo = shuffle q0, q1, [0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27]\n  ev_hi = shuffle q2, q3, [0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27]\n  ev = vconcat ev_lo, ev_hi\n  od_lo = shuffle q0, q1, [4,5,6,7,12,13,14,15,20,21,22,23,28,29,30,31]\n  od_hi = shuffle q2, q3, [4,5,6,7,12,13,14,15,20,21,22,23,28,29,30,31]\n  od = vconcat od_lo, od_hi\n  el = vhalf.lo ev\n  eh = vhalf.hi ev\n  ol = vhalf.lo od\n  oh = vhalf.hi od\n  o0 = shuffle el, ol, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]\n  o1 = shuffle el, ol, [8,9,10,11,24,25,26,27,12,13,14,15,28,29,30,31]\n  o2 = shuffle eh, oh, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]\n  o3 = shuffle eh, oh, [8,9,10,11,24,25,26,27,12,13,14,15,28,29,30,31]\n  w0 = vconcat o0, o1\n  w1 = vconcat o2, o3\n  store w0, dst\n  store w1, dst+32\n  return\n}\n").code.is_empty());

        // AVX2 vpgatherdd256 encoding, gating, and distinct registers
        for ((dst, base, index, mask, shift), expected) in [
            ((0, 0, 4, 7, 0), &[0xc4, 0xe2, 0x45, 0x90, 0x04, 0x20][..]), ((9, 12, 1, 10, 1), &[0xc4, 0x42, 0x2d, 0x90, 0x0c, 0x4c]),
            ((1, 4, 12, 3, 2), &[0xc4, 0xa2, 0x65, 0x90, 0x0c, 0xa4]), ((14, 13, 2, 15, 3), &[0xc4, 0x42, 0x05, 0x90, 0x74, 0xd5, 0x00]),
        ] {
            let mut c = Vec::new();
            forge_x86_64::encode::vpgatherdd256(&mut c, dst, base, index, mask, shift);
            assert_eq!(c, expected);
        }
        let gir = |feat: &str| {
            let (wl, ws) = if feat.contains("avx512") { ("  a = load.v512 inputs+64\n  b = load.v512 inputs+128\n  c = viadd.i32x16 a, b\n", "  store c, output+64\n") } else { ("", "") };
            format!("decl @__forge_x86_vpgatherdd_256_2(i64, v256, v256, v256) -> v256 import\nfunc @gather(i64, i64, i64) export target_features \"{feat}\" {{\nblock0(base: i64, inputs: i64, output: i64):\n  v = load.v256 inputs\n{wl}  r = call @__forge_x86_vpgatherdd_256_2(base, v, v, v)\n  store r, output\n  store v, output+32\n{ws}  return\n}}\n")
        };
        for triple in [LINUX, WIN64] {
            assert!(matches!(try_compile(triple, &gir("avx")), Err(CodegenError::Unsupported(_))));
            for feat in ["avx2", "avx2,avx512f,avx512vl"] {
                let c = compile_for(triple, &gir(feat)).code;
                let ops: Vec<_> = c.windows(6).filter(|w| w[0] == 0xc4 && w[1] & 0x1f == 2 && w[2] & 0x87 == 5 && w[3] == 0x90).collect();
                assert_eq!(ops.len(), 1);
                let w = ops[0];
                let (d, i, m) = (((w[4] >> 3) & 7) | ((!w[1] >> 4) & 8), ((w[5] >> 3) & 7) | ((!w[1] >> 3) & 8), (!w[2] >> 3) & 15);
                assert!(d != i && d != m && i != m && w[5] >> 6 == 2);
            }
        }

        // Vector parallel-move cycle uses xmm15 scratch without spills
        let swap = compile("func @swap(v128, v128, i64) -> v128 export {\nblock0(a: v128, b: v128, n: i64):\n  z = iconst.i64 0\n  jump block1(z, a, b)\nblock1(i: i64, x: v128, y: v128):\n  one = iconst.i64 1\n  i1 = iadd i, one\n  c = icmp ult i1, n\n  brif c, block1(i1, y, x), block2\nblock2:\n  r = visub.i32x4 x, y\n  return r\n}\n").code;
        assert!(count(&swap, &[0x0f, 0x11]) + count(&swap, &[0x0f, 0x29]) == 0 && count(&swap, &[0x48, 0x83, 0xec]) == 0 && count(&swap, &[0x44, 0x0f, 0x28]) >= 1 && count(&swap, &[0x41, 0x0f, 0x28]) >= 1);
    }
}
