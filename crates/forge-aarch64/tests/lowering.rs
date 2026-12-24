//! Consolidated AArch64 NEON, SIMD, and scalar instruction-selection lowering tests.

mod common;

use common::*;

mod neon_long {
    use super::*;
    use common::RET;
    use forge_aarch64::abi::Platform;
    use forge_aarch64::encode::*;
    use forge_aarch64::inst::*;
    use forge_aarch64::regs::vr;

    fn accums(v: &[MInst]) -> Vec<(VecAccOp, u8, bool)> {
        v.iter().filter_map(|i| if let MInst::VecAccum { op, size, hi, .. } = *i { Some((op, size, hi)) } else { None }).collect()
    }
    fn mulls(v: &[MInst]) -> Vec<(bool, u8, bool)> {
        v.iter().filter_map(|i| if let MInst::VecMull { signed, size, hi, .. } = *i { Some((signed, size, hi)) } else { None }).collect()
    }
    fn pairs(v: &[MInst]) -> Vec<(VecOp2, u8)> {
        v.iter().filter_map(|i| if let MInst::VecRR { op: op @ (VecOp2::Uaddlp | VecOp2::Saddlp), size, .. } = *i { Some((op, size)) } else { None }).collect()
    }
    fn generic(v: &[MInst], size: u8) -> usize {
        v.iter().filter(|i| matches!(**i, MInst::VecRRR { op: VecOp3::Mul | VecOp3::Add, size: s, .. } if s == size)).count()
    }
    fn assert_no_scalar(v: &[MInst]) {
        assert!(!v.iter().any(|i| matches!(
            i,
            MInst::AluRRRR { op: Alu3Op::Madd | Alu3Op::Msub | Alu3Op::Smaddl | Alu3Op::Umaddl | Alu3Op::Smsubl | Alu3Op::Umsubl, .. }
                | MInst::MovFromFpu { .. } | MInst::VecGetHi { .. } | MInst::VecUmov { .. } | MInst::VecInsGpr { .. }
        )));
    }

    const STRIPE: &str = "func @stripe(i64, i64, i64) export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = load.v128 notrap v1
  v4 = load.v128 notrap v1+16
  v5 = load.v128 notrap v2
  v6 = load.v128 notrap v2+16
  v7 = shuffle v3, v3, [8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7]
  v8 = shuffle v4, v4, [8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7]
  v9 = vbxor.i64x2 v3, v5
  v10 = vbxor.i64x2 v4, v6
  v11 = shuffle v9, v10, [0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27]
  v12 = shuffle v9, v10, [4,5,6,7,12,13,14,15,20,21,22,23,28,29,30,31]
  v13 = extractlane.f64x2 v11, 0
  v14 = extractlane.f64x2 v12, 0
  v15 = splat.f64x2 v13
  v16 = vconst 0x0, 0x0
  v17 = shuffle v15, v16, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]
  v18 = splat.f64x2 v14
  v19 = shuffle v18, v16, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]
  v20 = vimul.i64x2 v17, v19
  v21 = viadd.i64x2 v7, v20
  v22 = extractlane.f64x2 v11, 1
  v23 = extractlane.f64x2 v12, 1
  v24 = splat.f64x2 v22
  v25 = shuffle v24, v16, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]
  v26 = splat.f64x2 v23
  v27 = shuffle v26, v16, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]
  v28 = vimul.i64x2 v25, v27
  v29 = viadd.i64x2 v8, v28
  v30 = load.v128 notrap v0
  v31 = viadd.i64x2 v30, v21
  store notrap v31, v0
  v32 = load.v128 notrap v0+16
  v33 = viadd.i64x2 v32, v29
  store notrap v33, v0+16
  return
}";
    const U32_LO: &str = "[0,1,2,3,16,17,18,19,4,5,6,7,16,17,18,19]";
    const U32_HI: &str = "[8,9,10,11,16,17,18,19,12,13,14,15,16,17,18,19]";
    const S32_LO: &str = "[16,16,16,16,0,1,2,3,16,16,16,16,4,5,6,7]";
    const S32_HI: &str = "[16,16,16,16,8,9,10,11,16,16,16,16,12,13,14,15]";

    fn pairwise_ir(from: u32, levels: u32, signed: bool, acc: bool) -> String {
        let (mut body, mut w, mut t) = (String::new(), from, "t".to_string());
        for l in 0..levels {
            let shape = format!("i{}x{}", 2 * w, 128 / (2 * w));
            let splat = |x: u64| (0..64 / (2 * w)).fold(0u64, |a, k| a | x << (k * 2 * w));
            body += &format!("  by{l} = vconst {0:#x}, {0:#x}\n", splat(w as u64));
            if signed {
                body += &format!("  up{l} = vishl.{shape} {t}, by{l}\n  even{l} = vsshr.{shape} up{l}, by{l}\n  odd{l} = vsshr.{shape} {t}, by{l}\n");
            } else {
                body += &format!("  low{l} = vconst {0:#x}, {0:#x}\n  even{l} = vband.{shape} {t}, low{l}\n  odd{l} = vushr.{shape} {t}, by{l}\n", splat((1 << w) - 1));
            }
            body += &format!("  sum{l} = viadd.{shape} even{l}, odd{l}\n");
            (w, t) = (2 * w, format!("sum{l}"));
        }
        body += &if acc { format!("  r = viadd.i{w}x{} acc, {t}\n  return r\n", 128 / w) } else { format!("  return {t}\n") };
        format!("func @f(v128, v128) -> v128 export {{\nblock0(acc: v128, t: v128):\n{body}}}")
    }

    #[test]
    fn long_multiplies_pairwise_widening_and_subtract_accum() {
        let is_enc = |w: u32, e: u32| w & 0xffe0_fc00 == e & 0xffe0_fc00;
        // XXH3 stripe -> umlal + umlal2; subtracted -> umlsl + umlsl2
        let v = lower_dp(STRIPE);
        assert!(accums(&v) == [(VecAccOp::Umlal, 2, false), (VecAccOp::Umlal, 2, true)] && !v.iter().any(|i| matches!(i, MInst::VecInsGpr { .. })) && generic(&v, 3) == 2);
        let c = compile(STRIPE);
        assert_eq!((count(&c, |w| is_enc(w, enc_vec_mlal(false, 2, false, 0, 0, 0))), count(&c, |w| is_enc(w, enc_vec_mlal(false, 2, true, 0, 0, 0)))), (1, 1));
        let sub = STRIPE.replace("viadd.i64x2 v7, v20", "visub.i64x2 v7, v20").replace("viadd.i64x2 v8, v28", "visub.i64x2 v8, v28");
        assert_eq!(accums(&lower_dp(&sub)), [(VecAccOp::Umlsl, 2, false), (VecAccOp::Umlsl, 2, true)]);
        let cs = compile(&sub);
        for opc in [0x2ea0_a000, 0x6ea0_a000] { assert_eq!(count(&cs, |w| w & 0xffe0_fc00 == opc), 1); }

        // Signed/unsigned extended halves -> smlal/smull/umull/umlal/smlsl + negative guards
        let signed = "func @f(f64, f64, v128) -> v128 export {\nblock0(v0: f64, v1: f64, v2: v128):\n  v3 = splat.f64x2 v0\n  v4 = shuffle v3, v3, [0,1,2,3,0,1,2,3,4,5,6,7,4,5,6,7]\n  v5 = vconst 0x20, 0x20\n  v6 = vsshr.i64x2 v4, v5\n  v7 = splat.f64x2 v1\n  v8 = shuffle v7, v7, [0,1,2,3,0,1,2,3,4,5,6,7,4,5,6,7]\n  v9 = vsshr.i64x2 v8, v5\n  v10 = vimul.i64x2 v6, v9\n  v11 = viadd.i64x2 v2, v10\n  return v11\n}";
        assert_eq!((accums(&lower_dp(signed)), generic(&lower_dp(signed), 3)), (vec![(VecAccOp::Smlal, 2, false)], 0));
        let v = lower_dp(&signed.replace("  v11 = viadd.i64x2 v2, v10\n  return v11", "  return v10"));
        assert_eq!((mulls(&v), accums(&v)), (vec![(true, 2, false)], vec![]));
        let v = lower_dp(&signed.replace("v9 = vsshr.i64x2 v8, v5", "v9 = vushr.i64x2 v8, v5"));
        assert_eq!((mulls(&v), accums(&v)), (vec![], vec![]));

        let high = "func @f(v128, v128) -> v128 export {\nblock0(v0: v128, v1: v128):\n  v2 = extractlane.f64x2 v0, 1\n  v3 = extractlane.f64x2 v1, 1\n  v4 = splat.f64x2 v2\n  v5 = vconst 0x0, 0x0\n  v6 = shuffle v4, v5, [0,1,16,17,2,3,18,19,4,5,20,21,6,7,22,23]\n  v7 = splat.f64x2 v3\n  v8 = shuffle v7, v5, [0,1,16,17,2,3,18,19,4,5,20,21,6,7,22,23]\n  v9 = vimul.i32x4 v6, v8\n  return v9\n}";
        assert_eq!(mulls(&lower_dp(high)), [(false, 1, true)]);
        assert_eq!(mulls(&lower_dp(&high.replace("v3 = extractlane.f64x2 v1, 1", "v3 = extractlane.f64x2 v1, 0"))), [(false, 1, false)]);
        let v = lower_dp(&high.replace("[0,1,16,17,2,3,18,19,4,5,20,21,6,7,22,23]", "[0,1,2,3,2,3,18,19,4,5,20,21,6,7,22,23]"));
        assert!(mulls(&v).is_empty() && generic(&v, 2) == 1);

        let by_c = "func @f(v128, v128) -> v128 export {\nblock0(v0: v128, v1: v128):\n  v2 = shuffle v0, v0, [0,1,2,3,8,9,10,11,0,1,2,3,8,9,10,11]\n  v3 = vconst 0x0, 0x0\n  v4 = shuffle v2, v3, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]\n  v5 = vconst 0x9e3779b1, 0x9e3779b1\n  v6 = vimul.i64x2 v4, v5\n  v7 = viadd.i64x2 v1, v6\n  return v7\n}";
        assert_eq!((accums(&lower_dp(by_c)), generic(&lower_dp(by_c), 3)), (vec![(VecAccOp::Umlal, 2, false)], 0));
        assert!(accums(&lower_dp(&by_c.replace("0x9e3779b1, 0x9e3779b1", "0x19e3779b1, 0x9e3779b1"))).is_empty());

        let s_sub = "func @f(v128, v128, v128) -> v128 export {\nblock0(acc: v128, x: v128, y: v128):\n  a = shuffle x, x, [0,1,0,1,2,3,2,3,4,5,4,5,6,7,6,7]\n  b = shuffle y, y, [0,1,0,1,2,3,2,3,4,5,4,5,6,7,6,7]\n  shift = vconst 0x1000000010, 0x1000000010\n  a1 = vsshr.i32x4 a, shift\n  b1 = vsshr.i32x4 b, shift\n  p = vimul.i32x4 a1, b1\n  r = visub.i32x4 acc, p\n  return r\n}";
        assert_eq!(accums(&lower_dp(s_sub)), [(VecAccOp::Smlsl, 1, false)]);
        assert_eq!(count(&compile(s_sub), |w| w & 0xffe0_fc00 == 0x0e60_a000), 1);
        for bad in [s_sub.replace("acc, p", "p, acc"), s_sub.replace("return r", "z = vbxor.i32x4 r, p\n  return z"), s_sub.replace("vsshr.i32x4 b,", "vushr.i32x4 b,")] {
            assert!(accums(&lower_dp(&bad)).is_empty());
        }

        // Pairwise widening adds: addlp / adalp / udot / sdot + negatives
        for signed in [false, true] {
            let (addlp, adalp, dot) = if signed { (VecOp2::Saddlp, VecAccOp::Sadalp, VecAccOp::Sdot) } else { (VecOp2::Uaddlp, VecAccOp::Uadalp, VecAccOp::Udot) };
            for (from, sz) in [(8, 0u8), (16, 1), (32, 2)] {
                let v = lower_dp(&pairwise_ir(from, 1, signed, false));
                assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, sz)], vec![]));
                let v = lower_dp(&pairwise_ir(from, 1, signed, true));
                assert_eq!((pairs(&v), accums(&v), generic(&v, sz + 1)), (vec![], vec![(adalp, sz, false)], 0));
            }
            for (from, sz) in [(8, 0u8), (16, 1)] {
                let two = pairwise_ir(from, 2, signed, true);
                let v = lower_with(&two, Platform::Darwin, false, false);
                assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, sz)], vec![(adalp, sz + 1, false)]));
                let v = lower_dp(&two);
                if from == 8 { assert_eq!((pairs(&v), accums(&v)), (vec![], vec![(dot, 0, false)])); }
                else { assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, sz)], vec![(adalp, sz + 1, false)])); }
            }
            let v = lower_with(&pairwise_ir(8, 3, signed, true), Platform::Darwin, false, false);
            assert_eq!((pairs(&v), accums(&v)), (vec![(addlp, 0), (addlp, 1)], vec![(adalp, 2, false)]));
        }
        let u8p = pairwise_ir(8, 1, false, true);
        for bad in [
            u8p.replace("odd0 = vushr.i16x8 t, by0", "odd0 = vushr.i16x8 acc, by0"),
            u8p.replace("low0 = vconst 0xff00ff00ff00ff, 0xff00ff00ff00ff", "low0 = vconst 0x7f00ff00ff00ff, 0xff00ff00ff00ff"),
            u8p.replace("by0 = vconst 0x8000800080008, 0x8000800080008", "by0 = vconst 0x8000800080007, 0x8000800080008"),
            pairwise_ir(16, 1, true, true).replace("odd0 = vsshr.i32x4 t, by0", "odd0 = vushr.i32x4 t, by0"),
        ] {
            let v = lower_dp(&bad);
            assert!(pairs(&v).is_empty() && accums(&v).is_empty());
        }
        let v = lower_dp(&u8p.replace("  r = viadd.i16x8 acc, sum0\n", "  q = viadd.i16x8 acc, sum0\n  r = vbxor.i16x8 q, sum0\n"));
        assert_eq!((pairs(&v), accums(&v)), (vec![(VecOp2::Uaddlp, 0)], vec![]));

        // Emitter-shaped widening products, self-squares & negative fallbacks
        for signed in [false, true] {
            let op = if signed { VecAccOp::Smlal } else { VecAccOp::Umlal };
            let (lo, hi, sh) = if signed { (S32_LO, S32_HI, "  c = vconst 0x20, 0x20\n") } else { (U32_LO, U32_HI, "") };
            let ext = |dst, src| if signed { format!("  {dst} = vsshr.i64x2 {src}, c\n") } else { String::new() };
            let (xa, xb, ya, yb) = if signed { ("ea", "eb", "ga", "gb") } else { ("la", "lb", "ha", "hb") };
            let prod = format!("func @f(v128, v128, v128) -> v128 export {{\nblock0(a: v128, b: v128, acc: v128):\n  z = vconst 0x0, 0x0\n{sh}  la = shuffle a, z, {lo}\n  lb = shuffle b, z, {lo}\n{}{}  p0 = vimul.i64x2 {xa}, {xb}\n  a1 = viadd.i64x2 acc, p0\n  ha = shuffle a, z, {hi}\n  hb = shuffle b, z, {hi}\n{}{}  p1 = vimul.i64x2 {ya}, {yb}\n  a2 = viadd.i64x2 a1, p1\n  return a2\n}}", ext("ea", "la"), ext("eb", "lb"), ext("ga", "ha"), ext("gb", "hb"));
            let sq = format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, acc: v128):\n  z = vconst 0x0, 0x0\n{sh}  la = shuffle a, z, {lo}\n{}  p0 = vimul.i64x2 {xa}, {xa}\n  a1 = viadd.i64x2 acc, p0\n  ha = shuffle a, z, {hi}\n{}  p1 = vimul.i64x2 {ya}, {ya}\n  a2 = viadd.i64x2 a1, p1\n  return a2\n}}", ext("ea", "la"), ext("ga", "ha"));
            for src in [&prod, &sq] {
                let v = lower_dp(src);
                assert_eq!((accums(&v), mulls(&v), generic(&v, 3)), (vec![(op, 2, false), (op, 2, true)], vec![], 0));
                assert_no_scalar(&v);
                assert!(!v.iter().any(|i| matches!(i, MInst::VecRR { op: VecOp2::Xtn, .. } | MInst::VecRRR { op: VecOp3::Tbl, .. })));
                let code = compile(src);
                assert_eq!((count(&code, |w| is_enc(w, enc_vec_mlal(signed, 2, false, 0, 0, 0))), count(&code, |w| is_enc(w, enc_vec_mlal(signed, 2, true, 0, 0, 0)))), (1, 1));
            }
            for (h, idx) in [(false, lo), (true, hi)] {
                let src = format!("func @f(v128) -> v128 export {{\nblock0(a: v128):\n  z = vconst 0x0, 0x0\n{sh}  la = shuffle a, z, {idx}\n{}  p = vimul.i64x2 {xa}, {xa}\n  return p\n}}", ext("ea", "la"));
                let v = lower_dp(&src);
                assert_eq!((mulls(&v), accums(&v), generic(&v, 3)), (vec![(signed, 2, h)], vec![], 0));
                assert_no_scalar(&v);
                assert!(!v.iter().any(|i| matches!(i, MInst::VecRR { op: VecOp2::Xtn, .. } | MInst::VecRRR { op: VecOp3::Tbl, .. })));
                assert_eq!(count(&compile(&src), |w| is_enc(w, enc_vec_mull(signed, 2, h, 0, 0, 0))), 1);
            }
        }
        let vm = lower_dp(&format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  z = vconst 0x0, 0x0\n  c = vconst 0x20, 0x20\n  la = shuffle a, z, {U32_LO}\n  sb = shuffle b, z, {S32_LO}\n  eb = vsshr.i64x2 sb, c\n  p = vimul.i64x2 la, eb\n  return p\n}}"));
        assert!(mulls(&vm).is_empty() && accums(&vm).is_empty() && vm.iter().any(|i| matches!(i, MInst::AluRRRR { op: Alu3Op::Madd, .. })) && vm.iter().any(|i| matches!(i, MInst::MovFromFpu { .. })));
        let vmu = lower_dp(&format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, acc: v128):\n  z = vconst 0x0, 0x0\n  lo = shuffle a, z, {U32_LO}\n  x = vbxor.i64x2 lo, acc\n  p = vimul.i64x2 lo, lo\n  r = viadd.i64x2 x, p\n  return r\n}}"));
        assert_eq!((vmu.iter().filter(|i| matches!(i, MInst::VecRR { op: VecOp2::Xtn, .. })).count(), accums(&vmu)), (2, vec![(VecAccOp::Umlal, 2, false)]));
        assert!(vmu.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })));
    }

    #[test]
    fn accumulating_and_dot_mmla_shared_register_emission() {
        use VecAccOp::*;
        let ew = |i: MInst| { let c = emit(&[&[i, RET]]); c[..c.len() - 1].to_vec() };
        let acc = |op, sz, hi, rd, a, rn, rm| MInst::VecAccum { op, size: sz, hi, rd: vr(rd), acc: vr(a), rn: vr(rn), rm: vr(rm) };
        assert_eq!(ew(acc(Umlal, 2, true, 1, 1, 2, 3)), [enc_vec_mlal(false, 2, true, 1, 2, 3)]);
        assert_eq!(ew(acc(Sadalp, 1, false, 1, 1, 2, 2)), [enc_vec_adalp(true, 1, 1, 2)]);
        assert_eq!(ew(acc(Udot, 0, false, 1, 1, 2, 3)), [enc_vec_dot(false, 1, 2, 3)]);
        assert_eq!(ew(acc(Smlal, 0, false, 4, 1, 2, 3)), [enc_vmov16b(4, 1), enc_vec_mlal(true, 0, false, 4, 2, 3)]);
        assert_eq!(ew(acc(Uadalp, 2, false, 4, 1, 2, 2)), [enc_vmov16b(4, 1), enc_vec_adalp(false, 2, 4, 2)]);
        assert_eq!(ew(acc(Umlal, 1, false, 2, 1, 2, 3)), [enc_vec_mull(false, 1, false, 2, 2, 3), enc_vec_rrr(VecOp3::Add, 2, 2, 2, 1)]);
        assert_eq!(ew(acc(Smlal, 2, true, 3, 1, 2, 3)), [enc_vec_mull(true, 2, true, 3, 2, 3), enc_vec_rrr(VecOp3::Add, 3, 3, 3, 1)]);
        assert_eq!(ew(acc(Uadalp, 0, false, 2, 1, 2, 2)), [enc_vec_rr(VecOp2::Uaddlp, 0, 2, 2), enc_vec_rrr(VecOp3::Add, 1, 2, 2, 1)]);
        assert_eq!(ew(acc(Sdot, 0, false, 2, 1, 2, 3)), [enc_vec_rr(VecOp2::Saddlp, 0, 2, 2), enc_vec_rr(VecOp2::Saddlp, 1, 2, 2), enc_vec_rrr(VecOp3::Add, 2, 2, 2, 1)]);
        assert_eq!(ew(acc(Umlsl, 1, false, 2, 1, 2, 3)), [enc_vec_mull(false, 1, false, 2, 2, 3), enc_vec_rrr(VecOp3::Sub, 2, 2, 1, 2)]);
        assert_eq!(ew(acc(Smlsl, 2, true, 3, 1, 2, 3)), [enc_vec_mull(true, 2, true, 3, 2, 3), enc_vec_rrr(VecOp3::Sub, 3, 3, 1, 3)]);
        assert_eq!(ew(acc(Umlsl, 2, true, 1, 1, 2, 3)), [enc_vec_mlsl(false, 2, true, 1, 2, 3)]);
        assert_eq!(ew(acc(Udot, 0, false, 3, 1, 2, 3)), [enc_vec_rr(VecOp2::Uaddlp, 0, 3, 2), enc_vec_rr(VecOp2::Uaddlp, 1, 3, 3), enc_vec_rrr(VecOp3::Add, 2, 3, 3, 1)]);

        let dm = |op, rd, a, rn, rm| MInst::VecDotMmla { op, rd: vr(rd), acc: vr(a), rn: vr(rn), rm: vr(rm) };
        assert_eq!(ew(dm(DotMmlaOp::Smmla, 1, 1, 2, 3)), [enc_vec_dot_mmla(DotMmlaOp::Smmla, 1, 2, 3)]);
        assert_eq!(ew(dm(DotMmlaOp::Sdot4s, 1, 1, 1, 2)), [enc_vec_dot_mmla(DotMmlaOp::Sdot4s, 1, 1, 2)]);
        assert_eq!(ew(dm(DotMmlaOp::Ummla, 4, 1, 2, 3)), [enc_vmov16b(4, 1), enc_vec_dot_mmla(DotMmlaOp::Ummla, 4, 2, 3)]);
        for (op, rd, a, rn, rm) in [(DotMmlaOp::Smmla, 2, 1, 2, 3), (DotMmlaOp::Usmmla, 3, 1, 1, 3)] {
            assert_eq!(ew(dm(op, rd, a, rn, rm)), [
                enc_umov(3, 16, a.into(), 0), enc_umov(3, 17, a.into(), 1), enc_vec_dot_mmla(op, a.into(), rn.into(), rm.into()),
                enc_vmov16b(rd.into(), a.into()), enc_ins_gpr(3, a.into(), 16, 0), enc_ins_gpr(3, a.into(), 17, 1),
            ]);
        }
    }
}

mod structured_deinterleave {
    use super::*;
    use forge_aarch64::abi::Platform;
    use forge_aarch64::inst::*;
    use forge_codegen::{OperandKind, Reg};
    use std::collections::HashSet;

    fn shuf4(lanes: [u8; 4]) -> String { (0..16).map(|b| (4 * lanes[b / 4] + (b % 4) as u8).to_string()).collect::<Vec<_>>().join(", ") }
    fn at(base: &str, off: usize) -> String { if off == 0 { base.into() } else { format!("{base}+{off}") } }
    fn vc(insts: &[MInst], op: VecOp3, sz: u8) -> usize { insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: o, size: s, .. } if *o == op && *s == sz)).count() }
    fn shufs(insts: &[MInst]) -> usize {
        insts.iter().filter(|i| matches!(i, MInst::VecRRR { op: VecOp3::Zip1 | VecOp3::Zip2 | VecOp3::Uzp1 | VecOp3::Uzp2 | VecOp3::Trn1 | VecOp3::Trn2 | VecOp3::Tbl, .. } | MInst::VecTbl2 { .. } | MInst::VecExt { .. } | MInst::VecInsElem { .. })).count()
    }
    fn q_loads(insts: &[MInst]) -> usize { insts.iter().map(|i| match i { MInst::Load { op: LoadOp::Q128, .. } => 1, MInst::LoadPair { op: LoadOp::Q128, .. } => 2, _ => 0 }).sum() }
    fn ld_count(insts: &[MInst], word: u32) -> usize { insts.iter().filter(|i| matches!(i, MInst::VecLdSt { word: w, first: 28, .. } if *w == word)).count() }

    #[test]
    fn f32x4_ld4_and_rows_plans() {
        let mk = |parts: usize, fields: usize, flags: &str, hdr: &str, consume: &dyn Fn(usize) -> String| {
            let mut s = format!("func @f(i64, i64) export {{\n{hdr}block0(p: i64, q: i64):\n");
            for u in 0..parts {
                for k in 0..4 { s += &format!("  l{u}_{k} = load.v128 {flags} {}\n", at("p", 64 * u + 16 * k)); }
                for (j, pick) in [[0, 4, 1, 5], [2, 6, 3, 7]].into_iter().enumerate() {
                    let idx = shuf4(pick);
                    s += &format!("  l{u}_lo{j} = shuffle l{u}_0, l{u}_1, [{idx}]\n  l{u}_hi{j} = shuffle l{u}_2, l{u}_3, [{idx}]\n");
                }
                for k in 0..fields {
                    let idx = shuf4(if k % 2 == 0 { [0, 1, 4, 5] } else { [2, 3, 6, 7] });
                    s += &format!("  o{u}_{k} = shuffle l{u}_lo{}, l{u}_hi{}, [{idx}]\n", k / 2, k / 2);
                }
                s += &consume(u);
            }
            s + "  return\n}"
        };
        let split = |fields: usize| move |u: usize| (0..fields).map(|k| format!("  store notrap o{u}_{k}, {}\n", at("q", 64 * u + 16 * k))).collect::<String>();
        let per = |body: &'static str| move |u: usize| {
            let mut s = String::new();
            for line in body.lines() {
                let row: Vec<String> = line.split(' ').map(|tok| {
                    let (n, c) = tok.strip_suffix(',').map_or((tok, ""), |t| (t, ","));
                    let m = match n {
                        "X" => format!("o{u}_0"), "Y" => format!("o{u}_1"), "Z" => format!("o{u}_2"), "W" => format!("o{u}_3"), "R" => format!("r_{u}"),
                        n if n.len() <= 2 && n.chars().all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit()) => format!("{n}_{u}"),
                        _ => n.into(),
                    };
                    format!("{m}{c}")
                }).collect();
                s += &format!("  {}\n", row.join(" "));
            }
            s + &format!("  store notrap r_{u}, {}\n", at("q", 16 * u))
        };
        let zips = |v: &[MInst]| v.iter().filter(|i| matches!(i, MInst::VecRRR { op: VecOp3::Zip1 | VecOp3::Zip2, .. })).count();
        let rows = |v: &[MInst], p: usize| assert_eq!((ld_count(v, 0x4c40_0800), zips(v), q_loads(v)), (0, 0, 4 * p));
        let (fmap, fsub, umap, fsum, fpairs, usum, upairs, umax) = (
            "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nR = vfadd.f32x4 a, b",
            "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nR = vfsub.f32x4 a, b",
            "a = vimul.i32x4 X, Y\nb = vimul.i32x4 Z, W\nR = viadd.i32x4 a, b",
            "a = vfadd.f32x4 X, Y\nb = vfadd.f32x4 a, Z\nR = vfadd.f32x4 b, W",
            "a = vfadd.f32x4 X, Y\nb = vfadd.f32x4 Z, W\nR = vfadd.f32x4 a, b",
            "a = viadd.i32x4 X, Y\nb = viadd.i32x4 Z, a\nR = viadd.i32x4 W, b",
            "a = viadd.i32x4 Y, X\nb = viadd.i32x4 W, Z\nR = viadd.i32x4 b, a",
            "a = vumax.i32x4 X, Z\nb = vumax.i32x4 a, W\nR = vumax.i32x4 Y, b",
        );

        for parts in [1, 2, 16] {
            for pl in [Platform::Darwin, Platform::Linux, Platform::Windows] {
                let v = lower_with(&mk(parts, 4, "notrap", "  opt_size s\n", &split(4)), pl, false, false);
                assert_eq!((ld_count(&v, 0x4c40_0800), shufs(&v), q_loads(&v)), (parts, 0, 0));
                let v = lower_with(&mk(parts, 4, "notrap", "", &split(4)), pl, false, false);
                assert_eq!((ld_count(&v, 0x4c40_0800), zips(&v), q_loads(&v)), (0, 8 * parts, 4 * parts));
            }
            for (body, op) in [(usum, VecOp3::Addp), (upairs, VecOp3::Addp), (umax, VecOp3::Umaxp)] {
                let v = lower(&mk(parts, 4, "notrap", "", &per(body)));
                rows(&v, parts);
                assert_eq!((shufs(&v), vc(&v, op, 2)), (0, 3 * parts));
            }
        }
        for hdr in ["  opt_size s\n", "  opt_size z\n"] {
            for b in [fmap, usum, fsum] {
                let v = lower(&mk(2, 4, "notrap", hdr, &per(b)));
                assert_eq!((ld_count(&v, 0x4c40_0800), shufs(&v)), (2, 0));
            }
        }
        for parts in [1, 2, 9] {
            let v = lower(&mk(parts, 4, "notrap", "", &per(fmap)));
            rows(&v, parts);
            assert_eq!((vc(&v, VecOp3::Uzp1, 2), vc(&v, VecOp3::Uzp2, 2), vc(&v, VecOp3::Fmul, 2), vc(&v, VecOp3::Faddp, 2), vc(&v, VecOp3::Fadd, 2)), (2 * parts, 2 * parts, 2 * parts, parts, 0));
            let even = v.iter().find_map(|i| if let MInst::VecRRR { op: VecOp3::Uzp1, rd, .. } = i { Some(*rd) } else { None });
            assert!(v.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Fmul, rn, .. } if Some(*rn) == even)));
            let v = lower(&mk(parts, 4, "notrap", "", &per(umap)));
            rows(&v, parts);
            assert_eq!((shufs(&v), vc(&v, VecOp3::Mul, 2), vc(&v, VecOp3::Addp, 2)), (4 * parts, 2 * parts, parts));
        }
        let v = lower(&mk(2, 4, "notrap", "", &per(fsub)));
        rows(&v, 2);
        assert_eq!((vc(&v, VecOp3::Uzp1, 2), vc(&v, VecOp3::Uzp2, 2), vc(&v, VecOp3::Fsub, 2)), (6, 6, 2));
        for i in &v {
            if let MInst::VecRRR { op: VecOp3::Fsub, rn, rm, .. } = i {
                let def = |r| v.iter().find_map(|d| if let MInst::VecRRR { op, rd, .. } = d { (*rd == r).then_some(*op) } else { None });
                assert_eq!((def(*rn), def(*rm)), (Some(VecOp3::Uzp1), Some(VecOp3::Uzp2)));
            }
        }
        let v = lower(&mk(2, 4, "notrap", "", &per(fsum)));
        rows(&v, 2);
        assert_eq!((vc(&v, VecOp3::Uzp1, 3), vc(&v, VecOp3::Uzp2, 3), vc(&v, VecOp3::Faddp, 2), vc(&v, VecOp3::Uzp1, 2), vc(&v, VecOp3::Uzp2, 2), vc(&v, VecOp3::Fadd, 2)), (4, 4, 2, 2, 2, 4));
        let faddp: Vec<_> = v.iter().filter_map(|i| if let MInst::VecRRR { op: VecOp3::Faddp, rd, .. } = i { Some(*rd) } else { None }).collect();
        let z_regs: Vec<_> = v.iter().filter_map(|i| if let MInst::VecRRR { op: VecOp3::Uzp1, size: 2, rd, .. } = i { Some(*rd) } else { None }).collect();
        assert_eq!(v.iter().filter(|i| matches!(i, MInst::VecRRR { op: VecOp3::Fadd, rn, rm, .. } if faddp.contains(rn) && z_regs.contains(rm))).count(), 2);

        let v = lower(&mk(2, 4, "notrap", "", &per(fpairs)));
        rows(&v, 2);
        assert_eq!((shufs(&v), vc(&v, VecOp3::Faddp, 2), vc(&v, VecOp3::Fadd, 2)), (0, 6, 0));

        // Commutative integer trees, float field pairings, single pairwise pair, generic fallbacks
        for body in ["a = vimul.i32x4 Y, X\nb = vimul.i32x4 W, Z\nR = viadd.i32x4 a, b", "a = vimul.i32x4 X, Y\nb = vimul.i32x4 Z, W\nR = viadd.i32x4 b, a", "a = vimul.i32x4 X, Z\nb = vimul.i32x4 Y, W\nR = viadd.i32x4 a, b"] {
            let v = lower(&mk(1, 4, "notrap", "", &per(body)));
            rows(&v, 1);
            assert_eq!((shufs(&v), vc(&v, VecOp3::Addp, 2)), (4, 1));
        }
        let v = lower(&mk(1, 4, "notrap", "", &per("a = vfmul.f32x4 Y, X\nb = vfmul.f32x4 W, Z\nR = vfadd.f32x4 a, b")));
        rows(&v, 1);
        assert_eq!((vc(&v, VecOp3::Uzp1, 2) + vc(&v, VecOp3::Uzp2, 2), vc(&v, VecOp3::Faddp, 2)), (4, 1));
        let v = lower(&mk(1, 4, "notrap", "", &per("a = vfmul.f32x4 X, Z\nb = vfmul.f32x4 Y, W\nR = vfadd.f32x4 a, b")));
        rows(&v, 1);
        assert_eq!((vc(&v, VecOp3::Uzp1, 3) + vc(&v, VecOp3::Uzp2, 3), vc(&v, VecOp3::Faddp, 2)), (4, 1));
        for body in ["a = vimul.i32x4 X, Y\nb = viadd.i32x4 Z, W\nR = viadd.i32x4 a, b", "a = vfadd.f32x4 Z, W\nb = vfmul.f32x4 X, Y\nR = vfmul.f32x4 a, b"] {
            let v = lower(&mk(2, 4, "notrap", "", &per(body)));
            rows(&v, 2);
            assert_eq!((shufs(&v), vc(&v, VecOp3::Addp, 2) + vc(&v, VecOp3::Faddp, 2)), (12, 2));
        }
        for body in [
            "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nc = vfadd.f32x4 a, b\nR = vfadd.f32x4 c, X",
            "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nc = vfadd.f32x4 a, b\nR = vfadd.f32x4 c, a",
            "a = vfmul.f32x4 X, W\nb = vfmul.f32x4 Y, Z\nR = vfadd.f32x4 a, b",
            "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 Z, W\nR = vfadd.f32x4 b, a",
            "a = vfadd.f32x4 X, W\nb = vfadd.f32x4 a, Z\nR = vfadd.f32x4 b, Y",
            "a = vfadd.f32x4 Y, X\nb = vfadd.f32x4 a, Z\nR = vfadd.f32x4 b, W",
            "a = vfmin.f32x4 X, Y\nb = vfmin.f32x4 Z, W\nR = vfmin.f32x4 a, b",
            "a = vfmul.f32x4 X, Y\nb = vfmul.f32x4 a, Z\nR = vfmul.f32x4 b, W",
        ] {
            let v = lower(&mk(1, 4, "notrap", "", &per(body)));
            assert_eq!((ld_count(&v, 0x4c40_0800), zips(&v), vc(&v, VecOp3::Faddp, 2) + vc(&v, VecOp3::Addp, 2)), (0, 8, 0));
        }
        let v = lower(&mk(1, 4, "notrap", "", &|u| format!("{}  a_{u} = vfmul.f32x4 o{u}_2, o{u}_3\n  store notrap a_{u}, q+64\n", split(2)(u))));
        assert_eq!((ld_count(&v, 0x4c40_0800), zips(&v)), (0, 8));

        // Reject partial/permuted/volatile/escaping/barrier/gap/fast/ptr32
        let base = mk(1, 4, "notrap", "  opt_size s\n", &split(4));
        for src in [
            mk(1, 3, "notrap", "  opt_size s\n", &split(3)),
            mk(1, 4, "volatile notrap", "  opt_size s\n", &split(4)),
            base.replace(&format!("o0_3 = shuffle l0_lo1, l0_hi1, [{}]", shuf4([2, 3, 6, 7])), &format!("o0_3 = shuffle l0_lo1, l0_hi1, [{}]", shuf4([2, 6, 3, 7]))),
            base.replace("  return", "  store notrap l0_lo0, q+80\n  return"),
            base.replace("  l0_1 =", "  z = iconst.i64 0\n  store notrap z, q+80\n  l0_1 ="),
            base.replace("load.v128 notrap p+48", "load.v128 notrap p+64"),
        ] { assert_eq!(ld_count(&lower(&src), 0x4c40_0800), 0); }
        assert_eq!(ld_count(&lower_with(&base, Platform::Darwin, false, true), 0x4c40_0800), 0);
        for b in [fmap, usum, fsum] {
            let f = lower_with(&mk(1, 4, "notrap", "", &per(b)), Platform::Darwin, false, true);
            assert_eq!(vc(&f, VecOp3::Faddp, 2) + vc(&f, VecOp3::Addp, 2), 0);
            for src in [format!("ptr32\n{}", mk(1, 4, "notrap", "", &per(b)).replace("i64", "i32")), mk(1, 4, "volatile notrap", "", &per(b)), mk(1, 4, "notrap", "", &per(b)).replace("load.v128 notrap p+48", "load.v128 notrap p+64")] {
                let v = lower(&src);
                assert_eq!((ld_count(&v, 0x4c40_0800), vc(&v, VecOp3::Faddp, 2) + vc(&v, VecOp3::Addp, 2)), (0, 0));
            }
        }

        // Plain field anchor never fused into consumer (no undefined vregs)
        let (lo, hi) = (shuf4([0, 4, 1, 5]), shuf4([2, 6, 3, 7]));
        let anchor = format!("func @f(i64, i64) export {{\nblock0(p: i64, q: i64):\n  l0 = load.v128 notrap p\n  l1 = load.v128 notrap p+16\n  l2 = load.v128 notrap p+32\n  l3 = load.v128 notrap p+48\n  t0 = shuffle l0, l2, [{lo}]\n  t1 = shuffle l0, l2, [{hi}]\n  t2 = shuffle l1, l3, [{lo}]\n  t3 = shuffle l1, l3, [{hi}]\n  x = shuffle t0, t2, [{lo}]\n  y = shuffle t0, t2, [{hi}]\n  z = shuffle t1, t3, [{lo}]\n  w = shuffle t1, t3, [{hi}]\n  c32 = vconst 0x20, 0x20\n  s = vsshr.i64x2 x, c32\n  k = vconst 0x7, 0x3\n  m = vimul.i64x2 s, k\n  pz = viadd.i32x4 z, w\n  store notrap m, q\n  store notrap pz, q+16\n  store notrap y, q+32\n  return\n}}");
        for pl in [Platform::Darwin, Platform::Linux, Platform::Windows] {
            let c = lower_ctx(&anchor, pl, false, false).unwrap();
            let (mut defs, mut undef) = (HashSet::<Reg>::new(), Vec::new());
            for i in &c.insts { i.visit_operands_ref(&c.call_infos, |r, k| if k != OperandKind::Use && r.is_virtual() { defs.insert(r); }); }
            for i in &c.insts { i.visit_operands_ref(&c.call_infos, |r, k| if k == OperandKind::Use && r.is_virtual() && !defs.contains(&r) { undef.push(r); }); }
            assert!(undef.is_empty());
            rows(&c.insts, 1);
            assert_eq!(vc(&c.insts, VecOp3::Addp, 2), 1);
        }
        assert!(!compile(&anchor).is_empty());
    }

    #[test]
    fn f32x3_ld3_and_triple_ldst_and_structured_intrinsics() {
        // f32x3 LD3
        const STEPS: [([usize; 3], [[u8; 4]; 3]); 3] = [([0, 1, 2], [[0, 1, 6, 3], [0, 5, 2, 3], [0, 3, 2, 1]]), ([1, 0, 2], [[0, 5, 2, 3], [0, 1, 6, 3], [1, 0, 3, 2]]), ([2, 1, 0], [[0, 5, 2, 3], [0, 1, 6, 3], [2, 1, 0, 3]])];
        let lsh = |lanes: [u8; 4]| std::array::from_fn::<u8, 16, _>(|b| lanes[b / 4] * 4 + (b % 4) as u8);
        let il = |idx: [u8; 16]| idx.iter().map(u8::to_string).collect::<Vec<_>>().join(", ");
        let can = |fields: &[usize], flags: &str, parts: usize| {
            let mut s = String::from("func @f(i64, i64) export {\nblock0(p: i64, q: i64):\n");
            for u in 0..parts {
                for k in 0..3 { s += &format!("  l{u}_{k} = load.v128 {flags} {}\n", at("p", 48 * u + 16 * k)); }
                for (k, &([a, b, c], st)) in STEPS.iter().enumerate() {
                    if !fields.contains(&k) { continue; }
                    let [s0, s1, s2] = st.map(lsh);
                    s += &format!("  t{u}_{k}_0 = shuffle l{u}_{a}, l{u}_{b}, [{}]\n  t{u}_{k}_1 = shuffle t{u}_{k}_0, l{u}_{c}, [{}]\n  o{u}_{k} = shuffle t{u}_{k}_1, t{u}_{k}_1, [{}]\n  store notrap o{u}_{k}, {}\n", il(s0), il(s1), il(s2), at("q", 48 * u + 16 * k));
                }
            }
            s + "  return\n}"
        };
        for parts in [1, 2, 16] {
            let src = can(&[0, 1, 2], "notrap", parts);
            for pl in [Platform::Darwin, Platform::Linux, Platform::Windows] {
                let v = lower_with(&src, pl, false, false);
                assert_eq!((ld_count(&v, 0x4c40_4800), shufs(&v) + v.iter().filter(|i| matches!(i, MInst::VecRR { .. })).count(), v.iter().filter(|i| matches!(i, MInst::VMov { .. })).count()), (parts, 0, 3 * parts));
            }
        }
        let base = can(&[0, 1, 2], "notrap", 1);
        let swapped = base.replace(&format!("shuffle t0_0_0, l0_2, [{}]", il(lsh(STEPS[0].1[1]))), &format!("shuffle l0_2, t0_0_0, [{}]", il(lsh(STEPS[0].1[1]).map(|i| i ^ 16))));
        assert_eq!(ld_count(&lower(&swapped), 0x4c40_4800), 1);
        assert_eq!(ld_count(&lower(&base.replacen("  l0_2 =", "  k = iconst.i64 7\n  l0_2 =", 1)), 0x4c40_4800), 1);
        assert_eq!(ld_count(&lower(&base.replacen("  return", "  store notrap o0_2, q+32\n  return", 1)), 0x4c40_4800), 1);

        let gap: String = (0..64).map(|k| format!("  gap{k} = iconst.i64 {k}\n")).collect();
        for bad in [
            can(&[0, 1], "notrap", 1), can(&[0, 2], "notrap", 1), can(&[1, 2], "notrap", 1), can(&[0], "notrap", 1),
            format!("decl @g() import\n{}", base.replacen("  l0_1 =", "  call @g()\n  l0_1 =", 1)),
            base.replace("  t0_0_0 =", &format!("{gap}  t0_0_0 =")),
            base.replace("notrap p\n", "notrap p+2147483616\n").replace("p+16", "p+2147483632").replace("p+32", "p-2147483648"),
            format!("ptr32\n{}", base.replace("i64", "i32")),
            base.replacen("0, 1, 2, 3, 12, 13, 14, 15,", "12, 13, 14, 15, 0, 1, 2, 3,", 1),
            base.replacen(", 13, 14, 15]", ", 13, 14, 13]", 1),
            base.replace("p+16", "p+17"), base.replace("p+16", "q+16"),
            can(&[0, 1, 2], "", 1), can(&[0, 1, 2], "notrap volatile", 1),
            base.replace("notrap p+16", "notrap aligned p+16"),
            base.replacen("  l0_1 =", "  store notrap p, q\n  l0_1 =", 1),
            base.replacen("  l0_1 =", "  x = load.i64 notrap q\n  l0_1 =", 1),
            base.replacen("  l0_1 =", "  fence seqcst\n  l0_1 =", 1),
            base.replacen("  l0_1 =", "  x = atomic_load.i64 relaxed q\n  l0_1 =", 1),
            base.replacen("  l0_1 =", "  x = udiv p, q\n  l0_1 =", 1),
            base.replacen("  return", "  store notrap l0_0, q\n  return", 1),
            base.replacen("  return", "  store notrap t0_0_0, q\n  return", 1),
            base.replacen("  return", "  store notrap t0_0_1, q\n  return", 1),
        ] { assert_eq!(ld_count(&lower(&bad), 0x4c40_4800), 0); }
        assert_eq!(ld_count(&lower_with(&base, Platform::Darwin, false, true), 0x4c40_4800), 0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let ir = base.replace("(i64, i64) export", "(i64, i64, i64, i64) -> i64 export").replace("q: i64)", "q: i64, a: i64, b: i64)").replace("  return\n", "  return a\n").replace("notrap p\n", "notrap p+4\n").replace("p+16", "p+20").replace("p+32", "p+36");
            let ws = compile(&ir);
            assert_eq!(count(&ws, |w| w & 0xffff_fc1f == 0x4c40_481c), 1);
            let jit = Jit::new(&ws);
            #[repr(align(16))] struct Buf([u32; 16]);
            let bits = [0x8000_0000, 0x7fc1_2345, 1, 0, 0x7f80_0000, 0xff80_0000, 3, 4, 5, 6, 7, 0x7f80_0001];
            for shift in 0..4 {
                let (mut src, mut dst, mut want) = (Buf([0; 16]), Buf([42; 16]), [42; 16]);
                src.0[shift + 1..shift + 13].copy_from_slice(&bits);
                assert_eq!(jit.call([src.0[shift..].as_ptr() as u64, dst.0[shift..].as_mut_ptr() as u64, 123, 0]), 123);
                for j in 0..12 { want[shift + j] = bits[3 * (j % 4) + j / 4]; }
                assert_eq!(dst.0, want);
            }
        }

        // Triple byte-stream LD3/ST3
        for split in [true, false] {
            let mut src = String::from("func @f(i64, i64, i64, i64) export {\nblock0(p: i64, a: i64, b: i64, c: i64):\n");
            let (from, to) = if split { (["p+4", "p+20", "p+36"], ["a", "b", "c"]) } else { (["a", "b", "c"], ["p+4", "p+20", "p+36"]) };
            for (k, addr) in from.iter().enumerate() { src += &format!("  l{k} = load.v128 notrap {addr}\n"); }
            for (k, addr) in to.iter().enumerate() {
                let (mut ab, mut out) = ([0; 16], [0; 16]);
                for j in 0..16 {
                    let g = 16 * k + j;
                    let i = if split { 3 * j + k } else { (g % 3) * 16 + g / 3 };
                    if i < 32 { ab[j] = i; out[j] = j; } else { out[j] = i - 16; }
                }
                src += &format!("  ab{k} = shuffle l0, l1, {ab:?}\n  v{k} = shuffle ab{k}, l2, {out:?}\n  store notrap v{k}, {addr}\n");
            }
            src += "  return\n}";
            let ops = |s: &str| lower(s).into_iter().filter_map(|i| if let MInst::VecLdSt { word, first: 28, .. } = i { Some(word) } else { None }).collect::<Vec<_>>();
            assert_eq!(ops(&src), [if split { 0x4c40_4000 } else { 0x4c00_4000 }]);
            for bad in [
                src.replacen("[0,", "[1,", 1), src.replace("p+36", "p+37"), src.replace("  l2 =", "  store notrap l0, a\n  l2 ="),
                src.replace("  return", "  store notrap ab0, b\n  return"), src.replacen("notrap", "volatile", 1),
                src.replace("  store notrap v1,", "  fence seqcst\n  store notrap v1,"),
                src.replace("  return", "  return l0").replace(") export", ") -> v128 export"),
            ] { assert!(ops(&bad).is_empty()); }
        }

        // Structured ldst intrinsics (__forge_a64_ldst_*)
        let mk_w = |q: bool, ld: bool, opc: u32, sz: u32| 0x0C00_0000 | (u32::from(q) << 30) | (u32::from(ld) << 22) | (opc << 12) | (sz << 10);
        let opcodes = [(0b0000u32, 4u8), (0b0100, 3), (0b1000, 2), (0b0010, 4), (0b0110, 3), (0b1010, 2)];
        let ld_ir = |w: u32, n: usize| {
            let mut sum = String::from("  s0 = viadd.i8x16 r0, r1\n");
            for k in 2..n { sum += &format!("  s{} = viadd.i8x16 s{}, r{k}\n", k - 1, k - 2); }
            format!("decl @__forge_a64_ldst_{w:08x}(i64) -> {} import\nfunc @f(i64, i64) export {{\nblock0(p: i64, o: i64):\n  {} = call @__forge_a64_ldst_{w:08x}(p)\n{sum}  store s{}, o\n  return\n}}", vec!["v128"; n].join(", "), (0..n).map(|k| format!("r{k}")).collect::<Vec<_>>().join(", "), n - 2)
        };
        let st_ir = |w: u32, n: usize| {
            let body: String = (0..n).map(|k| format!("  x{k} = load.v128 notrap p+{}\n", 16 * k)).collect();
            format!("decl @__forge_a64_ldst_{w:08x}({}, i64) import\nfunc @f(i64, i64) export {{\nblock0(p: i64, o: i64):\n{body}  call @__forge_a64_ldst_{w:08x}({}, o)\n  return\n}}", vec!["v128"; n].join(", "), (0..n).map(|k| format!("x{k}")).collect::<Vec<_>>().join(", "))
        };
        for q in [false, true] {
            for ld in [false, true] {
                for (opc, n) in opcodes {
                    for sz in 0..4 {
                        let w = mk_w(q, ld, opc, sz);
                        assert_eq!((ldst_valid(w), ldst_regs(w), ldst_is_load(w)), (!(!q && sz == 3 && opc & 3 == 0), n, ld));
                    }
                }
            }
        }
        for bad in [0x4C40_0001, 0x4C40_0020, 0x4CC0_0000, 0x4C40_1000, 0x4C40_7000, 0x0D40_0000, 0x4E20_8400] { assert!(!ldst_valid(bad)); }
        for (opc, n) in opcodes {
            for (q, sz) in [(true, 0), (true, 2), (true, 3), (false, 1)] {
                let wl = mk_w(q, true, opc, sz);
                if !ldst_valid(wl) { continue; }
                let v = lower(&ld_ir(wl, n.into()));
                assert!(matches!(v.iter().filter(|i| matches!(i, MInst::VecLdSt { .. })).collect::<Vec<_>>().as_slice(), [MInst::VecLdSt { word, first, .. }] if *word == wl && *first + n <= 32));
                let ws = mk_w(q, false, opc, sz);
                let v = lower(&st_ir(ws, n.into()));
                assert!(matches!(v.iter().filter(|i| matches!(i, MInst::VecLdSt { .. })).collect::<Vec<_>>().as_slice(), [MInst::VecLdSt { word, .. }] if *word == ws));
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            for lf in [true, false] {
                let w = mk_w(true, lf, opc, 0);
                let c = compile(&if lf { ld_ir(w, n.into()) } else { st_ir(w, n.into()) });
                let hits: Vec<u32> = c.iter().copied().filter(|&x| x & !0x3ff == w).collect();
                assert!(hits.len() == 1 && (hits[0] >> 5) & 31 == u32::from(!lf) && hits[0] & 31 <= 32 - u32::from(n));
                assert!(!c.iter().any(|&x| (x & 0x3b00_0000 == 0x3900_0000 || x & 0x3a00_0000 == 0x2800_0000) && (x >> 5) & 31 == 31));
            }
        }
        for bad in [ld_ir(mk_w(false, true, 0, 3), 4), ld_ir(mk_w(true, true, 0, 0) | 5, 4), ld_ir(mk_w(true, true, 0, 0), 3), st_ir(mk_w(true, false, 4, 0), 2)] {
            assert!(lower_ctx(&bad, Platform::Darwin, false, false).is_err());
        }
    }
}

mod pmull {
    use super::*;

    const DECL: &str = "decl @__forge_a64_pmull64(i64, i64) -> v128 import nounwind\n";
    fn is_pmull(w: u32) -> bool { w & 0xffe0_fc00 == 0x0ee0_e000 }
    fn is_pmull2(w: u32) -> bool { w & 0xffe0_fc00 == 0x4ee0_e000 }
    fn is_eor(w: u32) -> bool { w & 0xffe0_fc00 == 0x6e20_1c00 }
    fn crosses(w: u32) -> bool { matches!(w & 0xffff_fc00, 0x9e66_0000 | 0x9e67_0000) || matches!(w & 0xffef_fc00, 0x4e08_3c00 | 0x4e08_1c00) }
    fn clmul(a: u64, b: u64) -> u128 { (0..64).filter(|i| b >> i & 1 == 1).fold(0, |r, i| r ^ (a as u128) << i) }
    fn lanes(v: u128) -> [u64; 2] { [v as u64, (v >> 64) as u64] }

    fn pmull_inputs() -> Vec<[u128; 3]> {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x as u128) << 64 | x.rotate_left(29).wrapping_mul(0xD6E8_FEB8_6659_FD93) as u128 };
        let mut v = vec![[0, 0, 0], [u128::MAX; 3], [1, 1 << 64, 0], [1 << 127 | 1 << 63, u64::MAX as u128, 7]];
        v.extend((0..64).map(|_| [next(), next(), next()]));
        v
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn run_p(w: &[u32], [a, k, b]: [u128; 3]) -> Option<[u128; 2]> {
        let (a, k, b, mut out) = (a.to_le_bytes(), k.to_le_bytes(), b.to_le_bytes(), [0u8; 32]);
        Jit::new(w).call([a.as_ptr() as u64, k.as_ptr() as u64, b.as_ptr() as u64, out.as_mut_ptr() as u64]);
        Some([u128::from_le_bytes(out[..16].try_into().unwrap()), u128::from_le_bytes(out[16..].try_into().unwrap())])
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn run_p(_: &[u32], _: [u128; 3]) -> Option<[u128; 2]> { None }

    #[test]
    fn pmull64_in_place_lanes_cross_block_and_eor_fusion() {
        let srcs = [Some(0u8), Some(1), None];
        let ir_of = |s: Option<u8>, n: &str, p: &str| match s {
            Some(l) => format!("  {n}v = load.v128 {p}\n  {n} = extractlane.i64x2 {n}v, {l}\n"),
            None => format!("  {n} = load.i64 {p}\n"),
        };
        let val_of = |s: Option<u8>, v: u128| s.map_or(v as u64, |l| lanes(v)[l as usize]);
        for x in srcs {
            for y in srcs {
                let w = compile(&format!("{DECL}func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(pa: i64, pk: i64, pb: i64, po: i64):\n{}{}  p = call @__forge_a64_pmull64(x, y)\n  store p, po\n  z = iconst.i64 0\n  return z\n}}", ir_of(x, "x", "pa"), ir_of(y, "y", "pk")));
                let (lo, hi) = (count(&w, is_pmull), count(&w, is_pmull2));
                assert_eq!((lo + hi, hi == 1), (1, matches!((x, y), (Some(1), Some(1)) | (Some(1), None) | (None, Some(1)))));
                if x.is_some() && y.is_some() { assert_eq!(count(&w, crosses), 0); }
                for inp in pmull_inputs() { if let Some([g, _]) = run_p(&w, inp) { assert_eq!(g, clmul(val_of(x, inp[0]), val_of(y, inp[1]))); } }
            }
        }
        // Multi-use & cross-block lane extraction
        let w = compile(&format!("{DECL}func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(pa: i64, pk: i64, pb: i64, po: i64):\n  a = load.v128 pa\n  k = load.v128 pk\n  a1 = extractlane.i64x2 a, 1\n  k1 = extractlane.i64x2 k, 1\n  p = call @__forge_a64_pmull64(a1, k1)\n  store p, po\n  store a1, po+16\n  store k1, po+24\n  z = iconst.i64 0\n  return z\n}}"));
        assert_eq!((count(&w, is_pmull), count(&w, is_pmull2)), (0, 1));
        for inp in pmull_inputs() { if let Some(g) = run_p(&w, inp) { assert_eq!(g, [clmul(lanes(inp[0])[1], lanes(inp[1])[1]), lanes(inp[0])[1] as u128 | (lanes(inp[1])[1] as u128) << 64]); } }

        let w = compile(&format!("{DECL}func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(pa: i64, pk: i64, pb: i64, po: i64):\n  a = load.v128 pa\n  k = load.v128 pk\n  a1 = extractlane.i64x2 a, 1\n  k0 = extractlane.i64x2 k, 0\n  c = load.i64 pb\n  z = iconst.i64 0\n  store z, pa\n  store z, pk\n  brif c, block1, block2\nblock1:\n  p = call @__forge_a64_pmull64(a1, k0)\n  store p, po\n  return z\nblock2:\n  store a1, po\n  store k0, po+8\n  return z\n}}"));
        for [a, k, b] in pmull_inputs() {
            if let Some([g, _]) = run_p(&w, [a, k, b | 1]) { assert_eq!(g, clmul(lanes(a)[1], lanes(k)[0])); }
            if let Some([g, _]) = run_p(&w, [a, k, 0]) { assert_eq!(g, lanes(a)[1] as u128 | (lanes(k)[0] as u128) << 64); }
        }

        // Folded pmull + eor orders, shared products, and no-intrinsic control
        let fold = |order: &str| compile(&format!("{DECL}func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(pa: i64, pk: i64, pb: i64, po: i64):\n  a = load.v128 pa\n  k = load.v128 pk\n  b = load.v128 pb\n  a0 = extractlane.i64x2 a, 0\n  k0 = extractlane.i64x2 k, 0\n  a1 = extractlane.i64x2 a, 1\n  k1 = extractlane.i64x2 k, 1\n  lo = call @__forge_a64_pmull64(a0, k0)\n  hi = call @__forge_a64_pmull64(a1, k1)\n{order}  store r, po\n  z = iconst.i64 0\n  return z\n}}"));
        for order in ["  x = vbxor.i64x2 lo, hi\n  r = vbxor.i64x2 x, b\n", "  x = vbxor.i64x2 lo, hi\n  r = vbxor.i8x16 b, x\n", "  x = vbxor.i64x2 b, lo\n  r = vbxor.i64x2 x, hi\n", "  x = vbxor.i64x2 hi, b\n  r = vbxor.i64x2 lo, x\n"] {
            let w = fold(order);
            assert_eq!((count(&w, is_pmull), count(&w, is_pmull2), count(&w, is_eor), count(&w, crosses)), (1, 1, 2, 0));
            for (i, &m) in w.iter().enumerate() {
                if is_pmull(m) || is_pmull2(m) {
                    let e = w[i + 1];
                    assert!(is_eor(e) && (e & 31) == (m & 31) && ((e >> 5) & 31 == (m & 31) || (e >> 16) & 31 == (m & 31)));
                }
            }
            for [a, k, b] in pmull_inputs() { if let Some([g, _]) = run_p(&w, [a, k, b]) { assert_eq!(g, b ^ clmul(lanes(a)[0], lanes(k)[0]) ^ clmul(lanes(a)[1], lanes(k)[1])); } }
        }
        for (body, eors, pairs) in [("  r = vbxor.i64x2 lo, hi\n", 1, 1), ("  x = vbxor.i64x2 lo, b\n  r = vbxor.i64x2 x, hi\n  store lo, po+16\n", 2, 1), ("  x = vbxor.i64x2 lo, hi\n  r = vbxor.i64x2 x, b\n  store x, po+16\n", 2, 1)] {
            let w = fold(body);
            assert_eq!((count(&w, is_pmull), count(&w, is_pmull2), count(&w, is_eor)), (1, 1, eors));
            assert_eq!(w.windows(2).filter(|p| (is_pmull(p[0]) || is_pmull2(p[0])) && is_eor(p[1]) && (p[1] & 31) == (p[0] & 31)).count(), pairs);
            for [a, k, b] in pmull_inputs() {
                if let Some([g, al]) = run_p(&w, [a, k, b]) {
                    let (lo, hi) = (clmul(lanes(a)[0], lanes(k)[0]), clmul(lanes(a)[1], lanes(k)[1]));
                    let want = if eors == 1 { (lo ^ hi, 0) } else if body.contains("store lo") { (lo ^ hi ^ b, lo) } else { (lo ^ hi ^ b, lo ^ hi) };
                    assert_eq!((g, al), want);
                }
            }
        }
        let w = compile("func @f(i64, i64, i64, i64) -> i64 export {\nblock0(pa: i64, pk: i64, pb: i64, po: i64):\n  a = load.v128 pa\n  k = load.v128 pk\n  b = load.v128 pb\n  a1 = extractlane.i64x2 a, 1\n  k1 = extractlane.i64x2 k, 1\n  m = imul a1, k1\n  s = splat.i64x2 m\n  x = vbxor.i64x2 a, k\n  y = vbxor.i64x2 x, b\n  r = vbxor.i64x2 y, s\n  store r, po\n  z = iconst.i64 0\n  return z\n}");
        let crypto = |w: u32| w & 0xff3e_0c00 == 0x4e28_0800 || w & 0xff20_8c00 == 0x5e00_0000 || w & 0xff3e_0c00 == 0x5e28_0800 || w & 0xff00_0000 == 0xce00_0000 || w & 0x7fe0_e000 == 0x1ac0_4000;
        assert_eq!((count(&w, is_pmull), count(&w, is_pmull2), count(&w, is_eor), count(&w, crypto)), (0, 0, 3, 0));
        for [a, k, b] in pmull_inputs() {
            if let Some([g, _]) = run_p(&w, [a, k, b]) { let m = lanes(a)[1].wrapping_mul(lanes(k)[1]) as u128; assert_eq!(g, a ^ k ^ b ^ (m | m << 64)); }
        }
    }
}

mod neon_ops {
    use super::*;
    use common::RET;
    use forge_aarch64::abi::Platform;
    use forge_aarch64::encode::*;
    use forge_aarch64::inst::*;
    use forge_aarch64::regs::vr;

    #[test]
    fn packed_shift_accumulate_usra_ssra() {
        let splat = |bits: u32, lb: u32| {
            let v = (0..128 / lb).fold(0u128, |a, l| a | ((u128::from(bits) & ((1u128 << lb) - 1)) << (l * lb)));
            format!("vconst {:#x}, {:#x}", v as u64, (v >> 64) as u64)
        };
        let func = |sh: &str, op: &str, cnt: &str, rev: bool| {
            let (l, r) = if rev { ("shifted", "acc") } else { ("acc", "shifted") };
            format!("func @f(v128, v128) -> v128 export {{\nblock0(x: v128, acc: v128):\n  c = {cnt}\n  shifted = v{op}.{sh} x, c\n  out = viadd.{sh} {l}, {r}\n  return out\n}}")
        };
        let mask = !(31 | (31 << 5) | (0x3f << 16));
        let sra = |c: &[u32], s: bool, sz: u8, amt: u8| count(c, |w| w & mask == enc_vec_shift_acc(s, sz, 0, 0, amt) & mask);
        for (sh, sz, lb, amts) in [("i8x16", 0, 8, [1, 3]), ("i16x8", 1, 16, [1, 7]), ("i32x4", 2, 32, [1, 25]), ("i64x2", 3, 64, [1, 57])] {
            for (op, signed) in [("ushr", false), ("sshr", true)] {
                for amt in amts {
                    for rev in [false, true] {
                        assert_eq!(sra(&compile(&func(sh, op, &splat(amt, lb), rev)), signed, sz, amt as u8), 1);
                    }
                }
            }
        }
        for amt in [0, 8, 16, 32, 64] { assert_eq!(sra(&compile(&func("i8x16", "ushr", &splat(amt, 8), false)), false, 0, 0), 0); }
        assert_eq!(sra(&compile(&func("i32x4", "ushr", "vconst 0x1900000019, 0x190000001a", false)), false, 2, 25), 0);
        assert!(sra(&compile(&func("i32x4", "ushr", "vconst 0x3900000019, 0x5900000079", false)), false, 2, 25) >= 1);
        assert_eq!(sra(&compile(&format!("func @f(v128, v128) -> v128 export {{\nblock0(x: v128, acc: v128):\n  c = {}\n  shifted = vushr.i32x4 x, c\n  sum = viadd.i32x4 acc, shifted\n  other = vbxor.i32x4 shifted, x\n  out = vbxor.i32x4 sum, other\n  return out\n}}", splat(25, 32))), false, 2, 25), 0);
        let uaddlp_c = compile("func @f(v128) -> v128 export {\nblock0(x: v128):\n  low = vconst 0xff00ff00ff00ff, 0xff00ff00ff00ff\n  count = vconst 0x8000800080008, 0x8000800080008\n  even = vband.i16x8 x, low\n  odd = vushr.i16x8 x, count\n  sum = viadd.i16x8 even, odd\n  return sum\n}");
        assert!(uaddlp_c.iter().any(|w| w & !0x3ff == enc_vec_rr(VecOp2::Uaddlp, 0, 0, 0) & !0x3ff));
        for signed in [false, true] {
            for d in 1..=3u8 { for acc in 1..=3u8 { for rn in 1..=3u8 {
                let code = emit(&[&[MInst::VecShiftAccum { signed, size: 2, rd: vr(d), acc: vr(acc), rn: vr(rn), amt: 25 }, RET]]);
                let want = if d == acc { vec![enc_vec_shift_acc(signed, 2, d.into(), rn.into(), 25)] }
                    else if d == rn { vec![enc_vec_shift_imm(if signed { VecShiftOp::Sshr } else { VecShiftOp::Ushr }, 2, d.into(), rn.into(), 25), enc_vec_rrr(VecOp3::Add, 2, d.into(), d.into(), acc.into())] }
                    else { vec![enc_vmov16b(d.into(), acc.into()), enc_vec_shift_acc(signed, 2, d.into(), rn.into(), 25)] };
                assert_eq!(&code[..code.len() - 1], want);
            }}}
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            #[repr(align(16))] struct V([u8; 16]);
            for (sh, op, lb, cnt, signed) in [("i8x16", "ushr", 8u32, 3u32, false), ("i8x16", "sshr", 8, 3, true), ("i16x8", "ushr", 16, 7, false), ("i16x8", "sshr", 16, 7, true), ("i32x4", "ushr", 32, 25, false), ("i32x4", "sshr", 32, 25, true), ("i64x2", "ushr", 64, 57, false), ("i64x2", "sshr", 64, 57, true)] {
                let c = compile(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(xp: i64, ap: i64, op: i64):\n  x = load.v128 notrap xp\n  acc = load.v128 notrap ap\n  c = {}\n  shifted = v{op}.{sh} x, c\n  sum = viadd.{sh} acc, shifted\n  store notrap sum, op\n  z = iconst.i64 0\n  return z\n}}", splat(cnt, lb)));
                let (mut x, mut a, mut out) = (V([0; 16]), V([0; 16]), V([0; 16]));
                for i in 0..16 { x.0[i] = (i as u8).wrapping_mul(37).wrapping_add(0x91); a.0[i] = (i as u8).wrapping_mul(19).wrapping_add(0xf3); }
                Jit::new(&c).call([x.0.as_ptr() as u64, a.0.as_ptr() as u64, out.0.as_mut_ptr() as u64, 0]);
                let lby = (lb / 8) as usize;
                let mask = if lb == 64 { u64::MAX } else { (1u64 << lb) - 1 };
                for i in (0..16).step_by(lby) {
                    let rd = |s: &[u8]| { let mut b = [0u8; 8]; b[..lby].copy_from_slice(&s[i..i + lby]); u64::from_le_bytes(b) };
                    let (xl, al) = (rd(&x.0), rd(&a.0));
                    let shv = if signed { (((xl << (64 - lb)) as i64 >> (64 - lb)) >> cnt) as u64 } else { xl >> cnt };
                    assert_eq!(rd(&out.0), al.wrapping_add(shv) & mask);
                }
            }
        }
    }

    #[test]
    fn pairwise_arithmetic_bitrev_bitmask_join_and_gray_pairwise() {
        // Pairwise NEON ops (addp/umaxp/uminp/smaxp/sminp/faddp)
        let pw_ops = |v: &[MInst]| v.iter().filter_map(|i| match *i { MInst::VecRRR { op: op @ (VecOp3::Addp | VecOp3::Umaxp | VecOp3::Uminp | VecOp3::Smaxp | VecOp3::Sminp | VecOp3::Faddp), size, .. } => Some((op, size)), _ => None }).collect::<Vec<_>>();
        let lanes_s = |lb: usize, odd: usize, single: bool| (0..16).map(|k| { let x = (2 * (k / lb) + odd) * lb + k % lb; (if single { x % 16 } else { x }).to_string() }).collect::<Vec<_>>().join(", ");
        let pfunc = |op: &str, sh: &str, f: &str, s: &str, same: bool, ex: &str| format!("func @f(i64, i64, i64) export {{\nblock0(p: i64, q: i64, o: i64):\n  x = load.v128 notrap p\n  y = load.v128 notrap q\n  a = shuffle x, {}, [{f}]\n  b = shuffle x, {}, [{s}]\n  r = v{op}.{sh} a, b\n  store r, o\n{ex}  return\n}}", if same { "x" } else { "y" }, if same { "x" } else { "y" });
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let run_pw = |src: &str, op: &str, lb: usize, signed: bool, fp: bool, same: bool| {
            let jit = Jit::new(&compile(src));
            for seed in 0..64u64 {
                let mk = |sd: u64| {
                    let (mut s, mut v) = (sd.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1, [0u8; 16]);
                    let mut nx = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
                    if fp && lb == 4 { for c in v.chunks_mut(4) { c.copy_from_slice(&((nx() % 2001) as f32 * 0.375 - 300.0).to_le_bytes()); } }
                    else if fp { for c in v.chunks_mut(8) { c.copy_from_slice(&((nx() % 20001) as f64 * 0.0625 - 600.0).to_le_bytes()); } }
                    else { let ed = [0u8, 1, 0x7f, 0x80, 0x81, 0xfe, 0xff]; for b in &mut v { let r = nx(); *b = if r & 3 == 0 { ed[(r >> 8) as usize % ed.len()] } else { (r >> 16) as u8 }; } }
                    v
                };
                let (x, mut out) = (mk(seed), [0u8; 32]);
                let y = if same { x } else { mk(seed + 1000) };
                jit.call([x.as_ptr() as u64, y.as_ptr() as u64, out.as_mut_ptr() as u64, 0]);
                let (xy, bits, mut want) = ([x.as_slice(), y.as_slice()].concat(), 8 * lb as u32, [0u8; 16]);
                let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let gl = |i: usize| { let mut b = [0u8; 8]; b[..lb].copy_from_slice(&xy[i * lb..(i + 1) * lb]); u64::from_le_bytes(b) };
                let sx = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
                for i in 0..16 / lb {
                    let (a, b) = (gl(2 * i), gl(2 * i + 1));
                    let r = match (op, fp, signed, lb) {
                        ("iadd", ..) => a.wrapping_add(b) & mask, ("umax", ..) => a.max(b), ("umin", ..) => a.min(b),
                        ("smax", ..) => sx(a).max(sx(b)) as u64 & mask, ("smin", ..) => sx(a).min(sx(b)) as u64 & mask,
                        ("fadd", true, _, 4) => (f32::from_bits(a as u32) + f32::from_bits(b as u32)).to_bits() as u64,
                        ("fadd", true, _, 8) => (f64::from_bits(a) + f64::from_bits(b)).to_bits(),
                        _ => unreachable!(),
                    };
                    want[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]);
                }
                assert_eq!(out[..16], want);
            }
        };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let run_pw = |_: &str, _: &str, _: usize, _: bool, _: bool, _: bool| {};
        for &(op, sh, lb, signed, fp, want) in &[
            ("iadd", "i8x16", 1usize, false, false, Some(VecOp3::Addp)), ("iadd", "i16x8", 2, false, false, Some(VecOp3::Addp)),
            ("iadd", "i32x4", 4, false, false, Some(VecOp3::Addp)), ("iadd", "i64x2", 8, false, false, Some(VecOp3::Addp)),
            ("umax", "i8x16", 1, false, false, Some(VecOp3::Umaxp)), ("umax", "i32x4", 4, false, false, Some(VecOp3::Umaxp)),
            ("umin", "i16x8", 2, false, false, Some(VecOp3::Uminp)), ("smax", "i16x8", 2, true, false, Some(VecOp3::Smaxp)),
            ("smin", "i8x16", 1, true, false, Some(VecOp3::Sminp)), ("smin", "i32x4", 4, true, false, Some(VecOp3::Sminp)),
            ("fadd", "f32x4", 4, false, true, Some(VecOp3::Faddp)), ("fadd", "f64x2", 8, false, true, Some(VecOp3::Faddp)),
            ("umax", "i64x2", 8, false, false, None), ("smin", "i64x2", 8, true, false, None),
        ] {
            let sz = lb.trailing_zeros() as u8;
            let (e, o) = (lanes_s(lb, 0, false), lanes_s(lb, 1, false));
            let s1 = pfunc(op, sh, &e, &o, false, "");
            assert_eq!(pw_ops(&lower(&s1)), want.map(|x| (x, sz)).into_iter().collect::<Vec<_>>());
            run_pw(&s1, op, lb, signed, fp, false);
            let s2 = pfunc(op, sh, &o, &e, false, "");
            assert_eq!(pw_ops(&lower(&s2)), want.filter(|&x| x != VecOp3::Faddp).map(|x| (x, sz)).into_iter().collect::<Vec<_>>());
            run_pw(&s2, op, lb, signed, fp, false);
            for single in [false, true] {
                let s3 = pfunc(op, sh, &lanes_s(lb, 0, single), &lanes_s(lb, 1, single), true, "");
                assert_eq!(pw_ops(&lower(&s3)), want.map(|x| (x, sz)).into_iter().collect::<Vec<_>>());
                run_pw(&s3, op, lb, signed, fp, true);
            }
        }
        let (e, o) = (lanes_s(1, 0, false), lanes_s(1, 1, false));
        let swp = (0..16).map(|k| ((2 * k + 17) % 32).to_string()).collect::<Vec<_>>().join(", ");
        for (a, b) in [("0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23", "8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31"), (e.as_str(), e.as_str()), (e.as_str(), swp.as_str())] {
            assert!(pw_ops(&lower(&pfunc("iadd", "i8x16", a, b, false, ""))).is_empty());
        }
        let sh = pfunc("umax", "i8x16", &e, &o, false, "  store a, o+16\n");
        assert!(pw_ops(&lower(&sh)).is_empty());
        run_pw(&sh, "umax", 1, false, false, false);

        // Bitrev: rbit.16b + rev16/rev32 + unsupported shapes + native exec
        let is_rbit = |w: u32| w & 0xffff_fc00 == 0x6e60_5800;
        let br_body = |w: usize| if w == 1 { "  r = vbitrev.i8x16 v\n".into() } else { format!("  s = shuffle v, v, [{}]\n  r = vbitrev.i8x16 s\n", (0..16).map(|i| (i ^ (w - 1)).to_string()).collect::<Vec<_>>().join(", ")) };
        for (w, want) in [(1usize, vec![(VecOp2::Rbit, 0u8)]), (2, vec![(VecOp2::Rev16, 0), (VecOp2::Rbit, 0)]), (4, vec![(VecOp2::Rev32, 0), (VecOp2::Rbit, 0)])] {
            let vir = format!("func @f(v128) -> v128 export {{\nblock0(v: v128):\n{}  return r\n}}", br_body(w));
            let v = lower_dp(&vir);
            let rr: Vec<_> = v.iter().filter_map(|i| if let MInst::VecRR { op, size, .. } = *i { Some((op, size)) } else { None }).collect();
            assert!(rr == want && !v.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })) && count(&compile(&vir), is_rbit) == 1);
            let mir = format!("func @f(i64, i64) -> i64 export {{\nblock0(src: i64, dst: i64):\n  v = load.v128 notrap src\n{}  store notrap r, dst\n  zero = iconst.i64 0\n  return zero\n}}", br_body(w));
            let ws = compile(&mir);
            assert_eq!(count(&ws, is_rbit), 1);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                const IN: [u8; 16] = [0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x80, 0x7f, 0xff, 0x00, 0x55, 0xaa, 0x37];
                #[repr(align(16))] struct A16([u8; 16]);
                #[repr(align(16))] struct A48([u8; 48]);
                let (inp, mut out, mut exp) = (A16(IN), A48([0xa5; 48]), [0u8; 16]);
                for l in 0..16 / w { for b in 0..w { exp[l * w + b] = IN[l * w + (w - 1 - b)].reverse_bits(); } }
                assert_eq!(Jit::new(&ws).call([inp.0.as_ptr() as u64, out.0[16..].as_mut_ptr() as u64, 0, 0]), 0);
                assert_eq!((&out.0[..16], &out.0[16..32], &out.0[32..]), (&[0xa5; 16][..], &exp[..], &[0xa5; 16][..]));
            }
        }
        for (sh, needle) in [("i16x8", "vbitrev.i16x8"), ("i32x4", "vbitrev.i32x4"), ("i64x2", "vbitrev.i64x2"), ("f32x4", "vbitrev.f32x4"), ("i8x32", "not supported on aarch64"), ("i8x64", "not supported on aarch64")] {
            let m = forge_ir::parse::parse_module(&format!("func @f(v128) -> v128 export {{\nblock0(v: v128):\n  r = vbitrev.{sh} v\n  return r\n}}")).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let mut c = forge_aarch64::lower::LowerCtx::default();
            let err = forge_aarch64::lower::Lower { f, decls: &m.decls, c: &mut c, platform: Platform::Darwin, lse: true, crc: true, dotprod: true, fp16: true, x18: false, cur_block: 0 }.run().unwrap_err();
            assert!(err.to_string().contains(needle), "{sh}: {err}");
        }

        // NEON bitmask join (addp.16b)
        let join = " x = vbitmask.i8x16 a\n y = vbitmask.i8x16 b\n k = iconst.i32 16\n hi = ishl y, k\n r = bor hi, x";
        let cjoin = " xcmp = vicmp.i8x16 ugt a, b\n ycmp = vicmp.i8x16 ugt b, a\n x = vbitmask.i8x16 xcmp\n y = vbitmask.i8x16 ycmp\n xt = trunc.i16 x\n yt = trunc.i16 y\n x0 = uext.i32 xt\n y0 = uext.i32 yt\n k = iconst.i32 16\n hi = ishl y0, k\n r = bor x0, hi";
        let lj = |b: &str, e: &str, r: &str| lower(&format!("func @join(v128, v128, i64){r} export {{\nblock0(a: v128, b: v128, p: i64):\n{b}\n{e}\n}}"));
        let addp0 = |v: &[MInst]| v.iter().filter_map(|i| if let MInst::VecRRR { op: VecOp3::Addp, size: 0, rd, rn, rm } = *i { Some((rd, rn, rm)) } else { None }).collect::<Vec<_>>();
        let v = lj(join, " return r", " -> i32");
        let ps = addp0(&v);
        assert!(ps.len() == 3 && ps[0].1 != ps[0].2 && (ps[1].1, ps[1].2) == (ps[0].0, ps[0].0) && (ps[2].1, ps[2].2) == (ps[1].0, ps[1].0));
        assert_eq!(v.iter().filter(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Sshr, size: 0, amt: 7, .. })).count(), 2);
        assert!(v.iter().any(|i| matches!(i, MInst::MovFromFpu { sz: FSize::S, rn, .. } if *rn == ps[2].0)));
        let v = lj(cjoin, " store notrap r, p\n return", "");
        let ps = addp0(&v);
        assert!(ps.len() == 3 && !v.iter().any(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Sshr, .. } | MInst::MovFromFpu { .. })) && v.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::F32, rt, .. } if *rt == ps[2].0)));
        let v = lj(cjoin, " store volatile r, p\n return", "");
        let ps = addp0(&v);
        assert!(ps.len() == 3 && !v.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::F32, .. })) && v.iter().any(|i| matches!(i, MInst::MovFromFpu { sz: FSize::S, rn, .. } if *rn == ps[2].0)) && v.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::W32, .. })));
        assert!(addp0(&lj(&join.replace("i32 16", "i32 15"), " return r", " -> i32")).is_empty());
        assert!(addp0(&lj(join, " store x, p\n return r", " -> i32")).is_empty());

        // Gray pairwise (uaddlp/uadalp/rshrn) & rounded average (urhadd)
        let l2 = |body: &str| lower(&format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n{body}\n return r\n}}"));
        let gp = " z = vconst 0, 0\n e = shuffle a, z, [0,2,4,6,8,10,12,14,16,16,16,16,16,16,16,16]\n o = shuffle a, z, [1,3,5,7,9,11,13,15,16,16,16,16,16,16,16,16]\n x = shuffle e, z, [0,16,1,16,2,16,3,16,4,16,5,16,6,16,7,16]\n y = shuffle o, z, [0,16,1,16,2,16,3,16,4,16,5,16,6,16,7,16]\n r = viadd.i16x8 y, x";
        let vs = l2(&gp.replace(" r = viadd.i16x8 y, x", " t = viadd.i16x8 b, x\n r = viadd.i16x8 t, y"));
        assert!(vs.iter().any(|i| matches!(i, MInst::VecAccum { op: VecAccOp::Uadalp, size: 0, .. })) && !vs.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })));
        let vp = l2(gp);
        let is_ua = |i: &MInst| matches!(i, MInst::VecRR { op: VecOp2::Uaddlp, size: 0, .. });
        assert!(vp.iter().filter(|i| is_ua(i)).count() == 1 && !vp.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Tbl, .. })));
        for bad in [gp.replace("shuffle a, z, [1,", "shuffle b, z, [1,"), gp.replace("[1,3,5,7", "[1,2,5,7"), gp.replace("0,16,1,16,2", "0,8,1,16,2").replace("vconst 0, 0", "vconst 255, 255"), gp.replace(" r = viadd.i16x8 y, x", " t = viadd.i16x8 y, x\n r = vbxor.i16x8 t, x")] {
            assert!(!l2(&bad).iter().any(is_ua));
        }
        for (sz, sh, sp, enc) in [(0, "i16x8", 1, 0x0f0e_8c20), (1, "i32x4", 2, 0x0f1e_8c20), (2, "i64x2", 4, 0x0f3e_8c20)] {
            let spl = (0..4 / sp).map(|i| 2u64 << (16 * sp * i)).sum::<u64>();
            let m = (0..8).map(|i| 2 * (i / sp) * sp + i % sp).chain([16; 8]).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
            let ir = format!(" z = vconst 0, 0\n k = vconst {spl}, {spl}\n x = viadd.{sh} a, k\n y = vushr.{sh} x, k\n r = shuffle y, z, [{m}]");
            assert!(l2(&ir).iter().any(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Rshrn, size: s, amt: 2, .. } if *s == sz)));
            assert_eq!(enc_vec_shift_imm(VecShiftOp::Rshrn, sz, 0, 1, 2), enc);
            assert!(!l2(&ir.replace(&format!("x = viadd.{sh} a, k"), &format!("x = viadd.{sh} a, z"))).iter().any(|i| matches!(i, MInst::VecShiftImm { op: VecShiftOp::Rshrn, .. })));
        }
        let urh = |v: &[MInst]| v.iter().filter_map(|i| if let MInst::VecRRR { op: VecOp3::Urhadd, size, .. } = *i { Some(size) } else { None }).collect::<Vec<_>>();
        for (sz, sh, one) in [(0, "i8x16", 0x0101_0101_0101_0101u64), (1, "i16x8", 0x0001_0001_0001_0001), (2, "i32x4", 0x0000_0001_0000_0001)] {
            let leaves = format!("  k1 = vconst {one}, {one}\n  k2 = vconst {}, {}\n  x = vbxor.{sh} b, a\n  c = vband.{sh} a, b\n  h = vushr.{sh} x, k1\n  p = vband.{sh} k1, x", 2 * one, 2 * one);
            for (x, y, z) in [("h", "c", "p"), ("p", "h", "c"), ("c", "p", "h")] {
                let body = format!("{leaves}\n  s = viadd.{sh} {x}, {y}\n  r = viadd.{sh} {z}, s");
                let v = l2(&body);
                assert!(urh(&v) == [sz] && !v.iter().any(|i| matches!(i, MInst::VecRRR { op: VecOp3::Add | VecOp3::Eor | VecOp3::And, .. })));
                for bad in [body.replace("x, k1", "x, k2"), body.replace("k1, x", "k2, x"), body.replace("a, b", "a, a"), body.replace("vushr", "vsshr")] { assert!(urh(&l2(&bad)).is_empty()); }
                let vs = l2(&(body.replace("  r =", "  avg =") + &format!("\n  r = vbxor.{sh} avg, x")));
                assert_eq!((urh(&vs), vs.iter().filter(|i| matches!(i, MInst::VecRRR { op: VecOp3::Eor, .. })).count()), (vec![sz], 2));
            }
            assert_eq!(enc_vec_rrr(VecOp3::Urhadd, sz, 0, 1, 2), [0x6e22_1420, 0x6e62_1420, 0x6ea2_1420][sz as usize]);
        }
        assert!(urh(&l2("  one = vconst 1, 1\n  x = vbxor.i64x2 a, b\n  c = vband.i64x2 a, b\n  h = vushr.i64x2 x, one\n  p = vband.i64x2 x, one\n  s = viadd.i64x2 h, c\n  r = viadd.i64x2 s, p")).is_empty());
    }

    #[test]
    fn packed_logic_imm_bit_test_abs_absdiff_clz_and_element_muls() {
        // Packed logic immediate (ORR/BIC #imm)
        let is_li = |w: u32| matches!(w & 0xdff8_9c00, 0x4f00_1400 | 0x4f00_9400) && (w >> 12) & 15 <= 11;
        let li_k = |op: &str, m: [u64; 2], ex: &str| format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, dst: i64):\n  x = load.v128 notrap p\n  k = vconst {}, {}\n  r = {op}.i32x4 x, k\n  store notrap r, dst\n{ex}  zero = iconst.i64 0\n  return zero\n}}", m[0], m[1]);
        for (bits, cmode, imm) in [(0x0000_00ff_0000_00ffu64, 1, 0xff), (0x0000_5a00_0000_5a00, 3, 0x5a), (0x005a_0000_005a_0000, 5, 0x5a), (0x5a00_0000_5a00_0000, 7, 0x5a), (0x005a_005a_005a_005a, 9, 0x5a), (0x5a00_5a00_5a00_5a00, 11, 0x5a)] {
            for (op, bic) in [("vbor", false), ("vband", true)] {
                let c = compile(&li_k(op, [if bic { !bits } else { bits }; 2], ""));
                assert_eq!(count(&c, is_li), 1);
                let w = c.into_iter().find(|&w| is_li(w)).unwrap();
                assert_eq!(w & 0xffff_ffe0, enc_vec_modimm(0, u8::from(bic), cmode, imm));
            }
        }
        for (m, ex) in [([0x005a_0000_005a_0000, 0], ""), ([0x0101_0101_0101_0101; 2], ""), ([0x005a_0000_005a_0000; 2], "  store notrap x, dst+16\n"), ([0x005a_0000_005a_0000; 2], "  store notrap k, dst+16\n")] {
            assert_eq!(count(&compile(&li_k("vbor", m, ex)), is_li), 0);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            #[repr(align(16))] struct L([u32; 4]);
            let (x, mut out, mask) = (L([0, u32::MAX, 0x4321_7654, 0x7654_3210]), L([7; 4]), 0x005a_0000u32);
            for (op, k) in [("vbor", mask), ("vband", !mask)] {
                assert_eq!(Jit::new(&compile(&li_k(op, [u64::from(k) * 0x0000_0001_0000_0001; 2], ""))).call([x.0.as_ptr() as u64, out.0.as_mut_ptr() as u64, 0, 0]), 0);
                assert_eq!(out.0, x.0.map(|v| if op == "vbor" { v | k } else { v & k }));
            }
        }

        // Packed bit test (CMTST)
        let (is_and, is_cmtst) = (|w: u32| w & 0xffe0_fc00 == 0x4e20_1c00, |w: u32| w & 0xff20_fc00 == 0x4e20_8c00);
        let bt_k = |as_: &str, cs: &str, cmp: &str, z: u64, ex: &str| format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(p: i64, q: i64, dst: i64):\n  x = load.v128 notrap p\n  y = load.v128 notrap q\n  m = vband.{as_} x, y\n  z = vconst {z}, 0\n  r = vicmp.{cs} {cmp}\n  store notrap r, dst\n{ex}  zero = iconst.i64 0\n  return zero\n}}");
        for (sz, sh) in ["i8x16", "i16x8", "i32x4", "i64x2"].into_iter().enumerate() {
            for cmp in ["ne m, z", "ne z, m", "ugt m, z", "ult z, m"] {
                let c = compile(&bt_k(sh, sh, cmp, 0, ""));
                assert_eq!((count(&c, is_and), count(&c, is_cmtst)), (0, 1));
                assert_eq!(((c.into_iter().find(|&w| is_cmtst(w)).unwrap() >> 22) & 3) as usize, sz);
            }
        }
        for (as_, cmp, z, ex) in [("i32x4", "eq m, z", 0, ""), ("i32x4", "ne m, z", 1, ""), ("i32x4", "sgt m, z", 0, ""), ("i16x8", "ne m, z", 0, ""), ("i32x4", "ne m, z", 0, "  store notrap m, dst+16\n")] {
            assert_eq!(count(&compile(&bt_k(as_, "i32x4", cmp, z, ex)), is_and), 1);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            #[repr(align(16))] struct L([u32; 4]);
            let (x, y, mut out) = (L([1, 0, 1 << 31, 0x1010]), L([2, u32::MAX, 1 << 31, 0x11]), L([7; 4]));
            assert_eq!(Jit::new(&compile(&bt_k("i32x4", "i32x4", "ne m, z", 0, ""))).call([x.0.as_ptr() as u64, y.0.as_ptr() as u64, out.0.as_mut_ptr() as u64, 0]), 0);
            assert_eq!(out.0, [0, 0, u32::MAX, u32::MAX]);
        }

        // Packed wrapping ABS
        let is_abs = |w: u32| w & 0xff3f_fc00 == 0x4e20_b800;
        let abs_k = |sh: &str, ns: &str, cmp: &str, arms: &str, ex: &str| format!("func @f(i64, i64) -> i64 export {{\nblock0(src: i64, dst: i64):\n  x = load.v128 notrap src\n  z = vconst 0, 0\n  m = vicmp.{sh} {cmp}\n  n = vineg.{ns} x\n  r = vselect m, {arms}\n  store notrap r, dst\n{ex}  zero = iconst.i64 0\n  return zero\n}}");
        for (sz, sh) in ["i8x16", "i16x8", "i32x4", "i64x2"].into_iter().enumerate() {
            for (cmp, arms) in [("slt x, z", "n, x"), ("sle x, z", "n, x"), ("sgt x, z", "x, n"), ("sle z, x", "x, n")] {
                let c = compile(&abs_k(sh, sh, cmp, arms, ""));
                assert_eq!(count(&c, is_abs), 1);
                assert_eq!(((c.into_iter().find(|&w| is_abs(w)).unwrap() >> 22) & 3) as usize, sz);
            }
        }
        for (ns, cmp, arms, ex) in [("i32x4", "ult x, z", "n, x", ""), ("i32x4", "slt x, z", "x, n", ""), ("i16x8", "slt x, z", "n, x", ""), ("i32x4", "slt x, z", "n, x", "  store notrap n, dst+16\n"), ("i32x4", "slt x, z", "n, x", "  store notrap m, dst+16\n")] {
            assert_eq!(count(&compile(&abs_k("i32x4", ns, cmp, arms, ex)), is_abs), 0);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            #[repr(align(16))] struct L([i32; 4]);
            let (inp, mut out) = (L([i32::MIN, -1234567, 0, i32::MAX]), L([7; 4]));
            assert_eq!(Jit::new(&compile(&abs_k("i32x4", "i32x4", "slt x, z", "n, x", ""))).call([inp.0.as_ptr() as u64, out.0.as_mut_ptr() as u64, 0, 0]), 0);
            assert_eq!(out.0, inp.0.map(i32::wrapping_abs));
        }

        // Absdiff select (SABD/UABD)
        let abd_cnt = |c: &[u32], s: bool, sz: u32| count(c, |w| w & 0xffe0_fc00 == ((if s { 0x4e20_7400 } else { 0x6e20_7400 }) | (sz << 22)));
        let abd_c = |sh: &str, cc: &str, arms: &str, ex: &str| words(&compile_cf_verified(DARWIN, &format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  m = vicmp.{sh} {cc} a, b\n  x = visub.{sh} a, b\n  y = visub.{sh} b, a\n  z = vselect m, {arms}\n  {ex}\n}}"), None).unwrap());
        for (sz, sh) in ["i8x16", "i16x8", "i32x4"].into_iter().enumerate() {
            for (cc, arms, s) in [("ult", "y, x", false), ("uge", "x, y", false), ("sgt", "x, y", true), ("sle", "y, x", true)] {
                let c = abd_c(sh, cc, arms, "return z");
                assert_eq!((abd_cnt(&c, s, sz as u32), c.len()), (1, 2));
            }
        }
        for (sh, cc, arms, ex) in [("i8x16", "ult", "x, y", "return z"), ("i8x16", "slt", "x, y", "return z"), ("i8x16", "sge", "y, x", "return z"), ("i8x16", "eq", "x, y", "return z"), ("i64x2", "ult", "y, x", "return z"), ("i8x16", "ult", "y, x", "r = viadd.i8x16 z, x\n  return r")] {
            let c = &abd_c(sh, cc, arms, ex);
            assert_eq!([false, true].into_iter().flat_map(|s| (0..4).map(move |z| abd_cnt(c, s, z))).sum::<usize>(), 0);
        }

        // CLZ
        for (sh, exp) in [("i8x16", 0x6e20_4800), ("i16x8", 0x6e60_4800), ("i32x4", 0x6ea0_4800)] {
            assert_eq!(count(&compile(&format!("func @f(v128) -> v128 export {{\nblock0(x: v128):\n  y = vclz.{sh} x\n  return y\n}}")), |w| w & 0xffff_fc00 == exp), 1);
        }
        assert!(forge_ir::verify::verify_module(&forge_ir::parse::parse_module("func @f(v128) -> v128 export {\nblock0(x: v128):\n  y = vclz.i64x2 x\n  return y\n}").unwrap()).is_err());

        // Element multiplies (f32x4 & i32x4)
        let (is_dup, is_fmul_e, is_fmul_v, is_imul_e, is_imul_v) = (|w: u32| w & 0xbfe0_fc00 == 0x0e00_0400, |w: u32| w & 0xffc0_f400 == 0x4f80_9000, |w: u32| w & 0xffe0_fc00 == 0x6e20_dc00, |w: u32| w & 0xffc0_f400 == 0x4f80_8000, |w: u32| w & 0xffe0_fc00 == 0x4ea0_9c00);
        let fk = |src: &str, args: &str, ex: &str| compile(&format!("func @f(i64, i64, i64) export {{\nblock0(p: i64, q: i64, o: i64):\n  x = load.v128 notrap p\n{src}\n  scale = splat.f32x4 k\n  r = vfmul.f32x4 {args}\n  store r, o\n{ex}  return\n}}"));
        for lane in 0..4u32 {
            let c = fk(&format!("  y = load.v128 notrap q\n  k = extractlane.f32x4 y, {lane}"), "x, scale", "");
            let w: Vec<_> = c.iter().copied().filter(|&x| is_fmul_e(x)).collect();
            assert_eq!((w.len(), ((w[0] >> 21) & 1) | (((w[0] >> 11) & 1) << 1), count(&c, is_dup), count(&c, is_fmul_v)), (1, lane, 0, 0));
        }
        let c = compile("func @f(i64, f32, i64) export {\nblock0(p: i64, k: f32, o: i64):\n  x = load.v128 notrap p\n  scale = splat.f32x4 k\n  r = vfmul.f32x4 x, scale\n  store r, o\n  return\n}");
        assert_eq!((count(&c, is_fmul_e), count(&c, is_dup)), (1, 0));
        let fsrc = "  y = load.v128 notrap q\n  k = extractlane.f32x4 y, 3";
        for (src, args, ex) in [(fsrc, "scale, x", ""), (fsrc, "x, scale", "  store scale, o+16\n"), ("  k = load.f32 notrap q", "x, scale", "")] {
            let c = fk(src, args, ex);
            assert_eq!((count(&c, is_fmul_e), count(&c, is_fmul_v)), (0, 1));
        }
        let ik = |idx: &str, ex: &str, args: &str| compile(&format!("func @f(i64, i64, i64) export {{\nblock0(p: i64, q: i64, o: i64):\n  x = load.v128 notrap p\n  y = load.v128 notrap q\n  s = shuffle x, y, [{idx}]\n  r = vimul.i32x4 {args}\n  store r, o\n{ex}  return\n}}"));
        for lane in 0..4usize {
            for (base, ops) in [(16, "x, s"), (0, "s, y")] {
                let idx = (0..16).map(|i| (base + lane * 4 + i % 4).to_string()).collect::<Vec<_>>().join(", ");
                let c = ik(&idx, "", ops);
                let w: Vec<_> = c.iter().copied().filter(|&x| is_imul_e(x)).collect();
                assert_eq!((w.len(), ((w[0] >> 21) & 1) | (((w[0] >> 11) & 1) << 1), count(&c, is_dup), count(&c, is_imul_v)), (1, lane as u32, 0, 0));
            }
        }
        let li = (0..16).map(|i| (4 + i % 4).to_string()).collect::<Vec<_>>().join(", ");
        let ns = (0..16).map(|i| (i / 4 * 4 + 4 + i % 4).to_string()).collect::<Vec<_>>().join(", ");
        for (idx, ex) in [(li.as_str(), "  store s, o+16\n"), (ns.as_str(), "")] {
            let c = ik(idx, ex, "x, s");
            assert_eq!((count(&c, is_imul_e), count(&c, is_imul_v)), (0, 1));
        }
    }

    #[test]
    fn shuffles_high_fused_raw_low64_and_float_cmp() {
        // High-half & by-element NEON fusion
        assert_eq!(count(&compile("decl @__forge_a64_raw_0e617800_Dn_v128v128(v128) -> v128 import\nfunc @f(v128) -> v128 export {\nblock0(a: v128):\n  x = extractlane.f64x2 a, 1\n  v = splat.f64x2 x\n  r = call @__forge_a64_raw_0e617800_Dn_v128v128(v)\n  return r\n}"), |w| w & 0xffff_fc00 == 0x4e61_7800), 1);
        for (sh, vop, width, lanes) in [("f32x4", "4e20cc00", 32u32, 4u32), ("f64x2", "4e60cc00", 64, 2)] {
            let nm = format!("__forge_a64_raw_{vop}_Dnmt_v128v128v128v128");
            for lane in 0..lanes {
                for neg in [false, true] {
                    let w = compile(&format!("decl @{nm}(v128, v128, v128) -> v128 import\nfunc @f(v128, v128, v128) -> v128 export {{\nblock0(acc: v128, a: v128, x: v128):\n  k = extractlane.{sh} x, {lane}\n  s = splat.{sh} k\n{}  r = call @{nm}({}, s, acc)\n  return r\n}}", if neg { format!("  n = vfneg.{sh} a\n") } else { String::new() }, if neg { "n" } else { "a" }));
                    let lb = if width == 64 { 1 << 22 | lane << 11 } else { (lane & 1) << 21 | (lane >> 1) << 11 };
                    assert_eq!(count(&w, |x| x & 0xffe0_fc00 == (0x4f80_1000 | u32::from(neg) << 14 | lb)), 1);
                }
            }
        }
        assert_eq!(count(&compile("decl @__forge_a64_raw_2e207400_Dnm_v128v128v128(v128, v128) -> v128 import\nfunc @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  x = extractlane.f64x2 a, 1\n  y = extractlane.f64x2 b, 1\n  sx = splat.f64x2 x\n  sy = splat.f64x2 y\n  d = call @__forge_a64_raw_2e207400_Dnm_v128v128v128(sx, sy)\n  l = extractlane.f64x2 d, 0\n  s = splat.f64x2 l\n  z = vconst 0, 0\n  r = shuffle s, z, [0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23]\n  return r\n}"), |w| w & 0xffe0_fc00 == 0x6e20_7000), 1);
        for (decl, nar, op) in [("", "shuffle b, b, [0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29]", 0x4e61_2800), ("decl @__forge_a64_raw_0e614800_Dn_v128v128(v128) -> v128 import\n", "call @__forge_a64_raw_0e614800_Dn_v128v128(b)", 0x4e61_4800)] {
            assert_eq!(count(&compile(&format!("{decl}func @f(f64, v128) -> v128 export {{\nblock0(a: f64, b: v128):\n  l = splat.f64x2 a\n  n = {nar}\n  h0 = extractlane.f64x2 n, 0\n  h = splat.f64x2 h0\n  r = shuffle l, h, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]\n  return r\n}}")), |w| w & 0xffff_fc00 == op), 1);
        }
        let w = compile("decl @__forge_a64_raw_0e614800_Dn_v128v128(v128) -> v128 import\nfunc @f(f64, v128, i64) -> v128 export {\nblock0(a: f64, b: v128, p: i64):\n  l = splat.f64x2 a\n  n = call @__forge_a64_raw_0e614800_Dn_v128v128(b)\n  store b, p\n  h0 = extractlane.f64x2 n, 0\n  h = splat.f64x2 h0\n  r = shuffle l, h, [0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23]\n  return r\n}");
        assert_eq!((count(&w, |x| x & 0xffff_fc00 == 0x0e61_4800), count(&w, |x| x & 0xffff_fc00 == 0x4e61_4800)), (1, 0));
        let w = compile("decl @__forge_a64_raw_4e20cc00_Dnmt_v128v128v128v128(v128, v128, v128) -> v128 import\nfunc @f(v128, v128, v128, i64) -> v128 export {\nblock0(a: v128, b: v128, c: v128, p: i64):\n  k = extractlane.f32x4 c, 1\n  s = splat.f32x4 k\n  store s, p\n  r = call @__forge_a64_raw_4e20cc00_Dnmt_v128v128v128v128(b, s, a)\n  return r\n}");
        assert_eq!((count(&w, |x| x & 0xffe0_fc00 == 0x4e20_cc00), count(&w, |x| x & 0xffc0_f400 == 0x4f80_1000)), (1, 0));

        // Shuffle load splat (ld1r vs ldr+dup)
        let splat_chk = |sz: u8, lane: usize, flags: &str, base: u8, off: &str, same: bool, eff: bool, esc: bool, fold: bool| {
            let es = 1 << sz;
            let pl = (0..16).map(|i| (lane * es + i % es + if same { 0 } else { 16 }).to_string()).collect::<Vec<_>>().join(", ");
            let (data, slot, def, addr) = match base {
                0 => ("", "", "", "p"), 1 => ("", " ss0 = slot 16 align 16\n", " a = stack_addr ss0\n", "a"),
                2 => ("data @tbl local rodata align 16 zero 16\n", "", " a = symbol_addr @tbl\n", "a"),
                _ => ("", "", " k = iconst.i64 16\n a = iadd p, k\n", "a"),
            };
            let ir = format!("{data}func @splat(i64) -> v128 export {{\n{slot}block0(p: i64):\n{def} v = load.v128 {flags} {addr}{off}\n{}{} r = shuffle {}, [{pl}]\n{} return r\n}}",
                if same { "" } else { " zero = vconst 0, 0\n" }, if eff { " q = iconst.i64 3\n store q, p\n" } else { "" }, if same { "v, v" } else { "zero, v" }, if esc { " store v, p\n" } else { "" });
            for t in TARGETS {
                let ws = words(&compile_cf_verified(t, &ir, None).unwrap());
                let (l, l0, d) = (ws.iter().any(|w| w & !0x3ff == enc_ld1r(sz, 0, 0)), ws.iter().any(|w| w & !0x1f == enc_ld1r(sz, 0, 0)), ws.iter().any(|w| w & !0x3ff == enc_dup_elem(sz, 0, 0, lane as u8, false)));
                assert!(if fold { l0 && !d } else { !l && d }, "{t}: {ws:08x?}");
            }
        };
        for sz in 0..4u8 {
            let last = 16 / (1 << sz) - 1;
            for same in [false, true] {
                splat_chk(sz, 0, "notrap", 0, "", same, false, false, true);
                splat_chk(sz, last, "notrap", 0, "", same, false, false, false);
                splat_chk(sz, 0, "notrap", 0, "+16", same, false, false, false);
            }
            for base in 1..=3 { splat_chk(sz, 0, "notrap", base, "", true, false, false, false); }
        }
        splat_chk(2, 1, "notrap", 0, "-4", true, false, false, true);
        for (fl, ef, es) in [("", false, false), ("notrap volatile", false, false), ("notrap", false, true), ("notrap", true, false)] {
            splat_chk(1, 0, fl, 0, "", true, ef, es, false);
        }

        // Register reversal (rev64 + ext, no literal) & shuffle_zero_half (scalar dup)
        for (sz, es) in [1usize, 2, 4].into_iter().enumerate() {
            let mask = (0..16).map(|i| (i ^ (16 - es)).to_string()).collect::<Vec<_>>().join(", ");
            let ir = format!("func @rev(v128) -> v128 export {{\nblock0(v: v128):\n r = shuffle v, v, [{mask}]\n return r\n}}");
            for t in TARGETS {
                let ws = words(&compile_cf_verified(t, &ir, None).unwrap());
                assert!(ws.iter().any(|w| w & !0x3ff == enc_vec_rr(VecOp2::Rev64, sz as u8, 0, 0)) && ws.iter().any(|w| w & !0x1f_03ff == enc_vec_ext(0, 0, 0, 8)) && !ws.iter().any(|w| w & 0xff00_0000 == enc_ldr_fp_literal(4, 0, 0)));
            }
        }
        for lane in 0..2u8 {
            for swap in [false, true] {
                for zero in [false, true] {
                    let (data, pad) = if swap { (16, 0) } else { (0, 16) };
                    let mask = (data + lane * 8..data + lane * 8 + 8).chain((0..8).map(|i| pad + (i * 7) % 16)).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
                    let ir = format!("func @keep(v128) -> v128 export {{\nblock0(v: v128):\n z = vconst {}\n r = shuffle {}, [{mask}]\n return r\n}}", if zero { "0, 0" } else { "0xffff, 0xffff" }, if swap { "z, v" } else { "v, z" });
                    for t in TARGETS {
                        let ws = words(&compile_cf_verified(t, &ir, None).unwrap());
                        assert_eq!(ws.iter().any(|w| w & !0x3ff == enc_dup_elem(3, 0, 0, lane, true)), zero);
                    }
                }
            }
        }

        // Raw low64 readers
        for (enc, low) in [(0x2E60_6800, true), (0x2E20_2800, true), (0x6E20_2800, false), (0x0E60_7400, true), (0x2E20_D400, true), (0x2EA0_F400, true), (0x0E21_2800, false), (0x0E21_4800, false), (0x0E21_6800, false), (0x2E20_1000, false), (0x0E00_0000, false), (0x0C40_8000, false)] {
            assert_eq!(raw_reads_low64(enc), low, "{enc:08x}");
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let ws = words(&compile_cf_verified(DARWIN, "decl @__forge_a64_raw_2e606800_Dnt_v128v128v128(v128, v128) -> v128 import\nfunc @f(f64, f64) -> f64 export {\nblock0(acc: f64, x: f64):\n  a = splat.f64x2 acc\n  b = splat.f64x2 x\n  r = call @__forge_a64_raw_2e606800_Dnt_v128v128v128(b, a)\n  l = extractlane.f64x2 r, 0\n  return l\n}", None).unwrap());
            assert!(count(&ws, |w| w & 0xffff_fc00 == 0x2e60_6800) == 1 && !ws.iter().any(|&w| w & 0xbfe0_fc00 == 0x0e00_0400));
        }

        // Float order cmp & signed zero cmp
        let fcmp = |sh: &str, p: &str, prep: &str, args: &str| compile(&format!("func @f(i64, i64, i64) export {{\nblock0(p: i64, q: i64, o: i64):\n  x = load.v128 notrap p\n{prep}\n  r = vfcmp.{sh} {p} {args}\n  store r, o\n  return\n}}"));
        for (sh, spl, mix, qn, sn) in [
            ("f32x4", "  k = fconst.f32 0xff800000\n  z = splat.f32x4 k", "  z = vconst 0xff80000080000000, 0x7f8000003f800000", "  z = vconst 0x7fc000003f800000, 0", "  z = vconst 0x7f8000013f800000, 0"),
            ("f64x2", "  k = fconst.f64 0x7ff0000000000000\n  z = splat.f64x2 k", "  z = vconst 0xfff0000000000000, 0x3ff0000000000000", "  z = vconst 0x7ff8000000000001, 0", "  z = vconst 0x7ff0000000000001, 0"),
        ] {
            for p in ["ord", "uno"] {
                let exp = fcmp(sh, p, "", "x, x");
                assert_eq!(count(&exp, |w| w & 0xffa0_fc00 == 0x4e20_e400), 1);
                for prep in [spl, mix] { for args in ["x, z", "z, x"] { assert_eq!(fcmp(sh, p, prep, args), exp); } }
                for prep in [qn, sn, "  z = load.v128 notrap q"] { assert_eq!(count(&fcmp(sh, p, prep, "x, z"), |w| w & 0xffa0_fc00 == 0x4e20_e400), 2); }
            }
        }
        for (sh, neg, mix, nz) in [
            ("f32x4", "  k = fconst.f32 0x80000000\n  z = splat.f32x4 k", "  z = vconst 0x8000000000000000, 0x0000000080000000", "  z = vconst 0x800000003f800000, 0"),
            ("f64x2", "  k = fconst.f64 0x8000000000000000\n  z = splat.f64x2 k", "  z = vconst 0, 0x8000000000000000", "  z = vconst 0xbff0000000000000, 0"),
        ] {
            for p in ["eq", "ne", "lt", "le", "gt", "ge"] {
                for args in ["x, z", "z, x"] {
                    let pos = fcmp(sh, p, "  z = vconst 0, 0", args);
                    assert_eq!(fcmp(sh, p, neg, args), pos);
                    assert_eq!(fcmp(sh, p, mix, args), pos);
                    assert_ne!(fcmp(sh, p, nz, args), pos);
                }
            }
        }
    }
}

mod scalar_lowering {
    use super::*;
    use forge_codegen::RelocKind;

    #[test]
    fn const_operands_scalar_count_neg_sext_shifted_invert_and_pageoff() {
        // Const operands behind extensions
        let x64 = [0u64, 1, 1 << 63, 0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, u64::MAX];
        let is_vs = |w: u32| w & 0x7fe0_f000 == 0x1ac0_2000;
        let is_neg = |w: u32| w & 0x7f20_03e0 == 0x4b00_03e0;
        let is_ror = |w: u32| w & 0xffe0_0000 == 0x93c0_0000 && (w >> 16) & 31 == (w >> 5) & 31;
        let ops: [(&str, fn(u64, u32) -> u64); 5] = [("rotl", u64::rotate_left), ("rotr", u64::rotate_right), ("ishl", |x, k| x << k), ("ushr", |x, k| x >> k), ("sshr", |x, k| ((x as i64) >> k) as u64)];
        for (op, m) in ops {
            for k in [1u32, 13, 32, 63, 64, 77] {
                for ext in ["uext", "sext"] {
                    let w = compile(&format!("func @f(i64) -> i64 export {{\nblock0(x: i64):\n  c = iconst.i32 {k}\n  n = {ext}.i64 c\n  r = {op} x, n\n  return r\n}}"));
                    assert_eq!((count(&w, is_vs), count(&w, is_neg)), (0, 0));
                    if op.starts_with("rot") && k % 64 != 0 { assert_eq!(count(&w, is_ror), 1); }
                    jit_run(&w, x64.map(|x| ([x, 0, 0, 0], m(x, k % 64))));
                }
            }
        }
        for k in [3u32, 31, 35] {
            let w = compile(&format!("func @f(i32) -> i32 export {{\nblock0(x: i32):\n  c = iconst.i8 {k}\n  n = uext.i32 c\n  r = rotl x, n\n  return r\n}}"));
            assert_eq!(count(&w, is_vs), 0);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            { let j = Jit::new(&w); for x in x64 { assert_eq!(j.call([x, 0, 0, 0]) & 0xffff_ffff, u64::from((x as u32).rotate_left(k % 32))); } }
        }
        let ecases: [(&str, &str, fn(u64) -> u64); 5] = [
            ("iadd", "c = iconst.i32 -5\n  n = sext.i64 c", |x| x.wrapping_sub(5)),
            ("iadd", "c = iconst.i32 -1\n  n = uext.i64 c", |x| x.wrapping_add(0xffff_ffff)),
            ("band", "c = iconst.i8 -16\n  n = sext.i64 c", |x| x & !15),
            ("band", "c = iconst.i8 -16\n  n = uext.i64 c", |x| x & 0xf0),
            ("isub", "c = iconst.i16 -32768\n  n = sext.i64 c", |x| x.wrapping_add(32768)),
        ];
        for (op, def, m) in ecases {
            let w = compile(&format!("func @f(i64) -> i64 export {{\nblock0(x: i64):\n  {def}\n  r = {op} x, n\n  return r\n}}"));
            assert!(w.len() <= 3);
            jit_run(&w, x64.map(|x| ([x, 0, 0, 0], m(x))));
        }
        for k in [-91i8, -86, -61] {
            let mask = (k as i16) as u16 as u64;
            for tail in ["  out = uext.i64 r\n  return out", "  jump block1(r)\nblock1(y: i16):\n  out = uext.i64 y\n  return out"] {
                let w = compile(&format!("func @f(i64) -> i64 export {{\nblock0(p: i64):\n  x = trunc.i16 p\n  c = iconst.i8 {k}\n  n = sext.i16 c\n  r = band x, n\n{tail}\n}}"));
                jit_run(&w, x64.map(|p| ([p, 0, 0, 0], (p & 0xffff) & mask)));
            }
        }

        // scalar_count: ldpsw pairing, sbfx/cls, bounded noalias copy, bfxil, ldpsw writeback loop
        let sp = "func @f(i64) -> i64 export {\nblock0(p: i64):\n  a = load.i32 p\n  b = load.i32 p+4\n  x = sext.i64 a\n  y = sext.i64 b\n  r = iadd x, y\n  return r\n}";
        assert!(compile(sp).iter().any(|&w| w & 0xffc0_0000 == 0x6940_0000));
        for no in [sp.replace("p+4", "p+8"), sp.replace("y = sext", "y = uext")] { assert!(!compile(&no).iter().any(|&w| w & 0xffc0_0000 == 0x6940_0000)); }
        assert_eq!(compile("func @f(i64) -> i64 export {\nblock0(v: i64):\n  l = iconst.i64 31\n  r = iconst.i64 53\n  x = ishl v, l\n  y = sshr x, r\n  return y\n}"), [0x9356_8000, RET_WORD]);
        let cls = "func @f(i64) -> i32 export {\nblock0(v: i64):\n  sh = iconst.i64 63\n  arith_sign = sshr v, sh\n  x = bxor v, arith_sign\n  y = clz.i64 x\n  z = trunc.i32 y\n  one = iconst.i32 1\n  r = isub z, one\n  return r\n}";
        assert_eq!(compile(cls), [0xdac0_1400, RET_WORD]);
        assert_ne!(compile(&cls.replace("63", "62")), [0xdac0_1400, RET_WORD]);
        let cp = "func @f(i64, i64) export {\n  noalias_args 0 1\n  deref_args 0 32 1 32\nblock0(d: i64, s: i64):\n  a = load.i64 notrap s\n  b = load.i64 notrap s+8\n  c = load.i64 notrap s+16\n  e = load.i64 notrap s+24\n  store notrap a, d\n  store notrap b, d+8\n  store notrap c, d+16\n  store notrap e, d+24\n  return\n}";
        let has_q = |v: &[u32]| v.iter().any(|&w| w & 0xffc0_0000 == 0xad40_0000);
        assert!(has_q(&compile(cp)) && !has_q(&compile(&cp.replace("  noalias_args 0 1\n", ""))) && !has_q(&compile(&cp.replace("0 32 1 32", "0 32 1 31"))));
        assert_eq!(compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  im = iconst.i64 -256\n  mask = iconst.i64 255\n  shift = iconst.i64 23\n  d = band a, im\n  x = ushr b, shift\n  y = band x, mask\n  z = bor d, y\n  return z\n}"), [0xb357_7820, RET_WORD]);
        let code = compile("func @f(i64, i64, i64) export {\nblock0(src: i64, dst: i64, pairs: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  step = iconst.i64 8\n  wide = iconst.i64 16\n  jump block1(src, dst, pairs)\nblock1(p: i64, q: i64, n: i64):\n  a = load.i32 p\n  b = load.i32 p+4\n  x = sext.i64 a\n  y = sext.i64 b\n  next = iadd p, step\n  store x, q\n  store y, q+8\n  out = iadd q, wide\n  rem = isub n, one\n  more = icmp ne rem, zero\n  brif more, block1(next, out, rem), block2\nblock2:\n  return\n}");
        assert!(code.iter().any(|&w| w & 0xffff_8000 == 0x68c1_0000));
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let (inp, mut out) = ([-1i32, i32::MIN, 17, -23], [0i64; 4]);
            Jit::new(&code).call([inp.as_ptr() as u64, out.as_mut_ptr() as u64, 2, 0]);
            assert_eq!(out, inp.map(i64::from));
        }

        // Neg fusion (shifted neg, mneg, smnegl/umnegl, madd preserved)
        for ty in ["i32", "i64"] {
            let nc = |op: &str, m: bool| compile(&format!("func @f({ty}, {ty}, i64) -> {ty} export {{\nblock0(x: {ty}, y: {ty}, p: i64):\n  k = iconst.{ty} 5\n  v = {op}\n  r = ineg.{ty} v\n{}  return r\n}}", if m { "  store v, p\n" } else { "" }));
            for (op, kind) in [("ishl", 0u32), ("ushr", 1), ("sshr", 2)] {
                let is_ns = |w: u32| w & 0x7fe0_ffe0 == 0x4b00_17e0 | (kind << 22);
                assert_eq!((count(&nc(&format!("{op} x, k"), false), is_ns), count(&nc(&format!("{op} x, k"), true), is_ns)), (1, 0));
            }
            let is_mn = |w: u32| w & 0x7fe0_fc00 == 0x1b00_fc00;
            assert_eq!((count(&nc("imul x, y", false), is_mn), count(&nc("imul x, y", true), is_mn), count(&nc("imul x, k", false), is_mn)), (1, 0, 0));
        }
        for (ext, opc) in [("sext", 0x9b20_fc00), ("uext", 0x9ba0_fc00)] {
            for rhs in ["a", "b"] {
                assert_eq!(count(&compile(&format!("func @f(i32, i32) -> i64 export {{\nblock0(x: i32, y: i32):\n  a = {ext}.i64 x\n  b = {ext}.i64 y\n  product = imul a, {rhs}\n  r = ineg.i64 product\n  return r\n}}")), |w| w & 0xffe0_fc00 == opc), 1);
            }
        }
        assert_eq!(count(&compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  one = iconst.i64 1\n  b = iadd y, one\n  product = imul x, b\n  r = ineg.i64 product\n  return r\n}"), |w| w & 0xffe0_8000 == 0x9b00_0000 && (w >> 10) & 31 != 31), 1);

        // Sext right shift (sbfm)
        for (from, to) in [(8, 32), (8, 64), (16, 32), (16, 64), (32, 64)] {
            for (amt, k) in [(1, 1), (from + 3, 3), (from, 0)] {
                for multi in [false, true] {
                    let tgt = if to == 64 { 0x9340_0000 } else { 0x1300_0000 };
                    let w = compile(&format!("func @f(i{from}, i64) -> i{to} export {{\nblock0(x: i{from}, p: i64):\n  n = iconst.i{from} {amt}\n  shifted = sshr x, n\n  result = sext.i{to} shifted\n{}  return result\n}}", if multi { "  store shifted, p\n" } else { "" }));
                    if multi && to == 32 && k != 0 { assert_eq!(count(&w, |x| x & 0xffff_fc00 == tgt | ((from - 1) << 10)), 1); }
                    else { assert_eq!(count(&w, |x| x & 0xffff_fc00 == tgt | (k << 16) | ((from - 1) << 10)), usize::from(!multi || k == 0)); }
                }
            }
        }

        // Shifted invert (bic/orn/eon shifted)
        for ty in ["i32", "i64"] {
            for (logic, base) in [("band", 0x0a20_0000), ("bor", 0x2a20_0000), ("bxor", 0x4a20_0000)] {
                for (sh, kind) in [("ishl", 0u32), ("ushr", 1), ("sshr", 2), ("rotr", 3)] {
                    let is_f = |w: u32| w & 0x7fe0_fc00 == base | (kind << 22) | (5 << 10);
                    for multi in [false, true] {
                        let w = compile(&format!("func @f({ty}, {ty}, i64) -> {ty} export {{\nblock0(x: {ty}, y: {ty}, p: i64):\n  k = iconst.{ty} 5\n  shifted = {sh} y, k\n  inverse = bnot.{ty} shifted\n  result = {logic} inverse, x\n{}  return result\n}}", if multi { "  store shifted, p\n" } else { "" }));
                        assert_eq!(count(&w, is_f), usize::from(!multi));
                    }
                }
            }
        }

        // Pageoff load alignment
        for (align, off, folded) in [(8, 8, true), (8, 1, false), (1, 0, false)] {
            let cf = compile_cf(DARWIN, &format!("data @buf local data align {align} zero 24\nfunc @get() -> i64 export {{\nblock0:\n  v0 = symbol_addr @buf\n  v1 = load.i64 v0+{off}\n  return v1\n}}"), "get");
            let r = cf.relocs.iter().find(|r| r.kind == RelocKind::Arm64PageOff12).unwrap();
            let w = u32::from_le_bytes(cf.code[r.offset as usize..r.offset as usize + 4].try_into().unwrap());
            assert_eq!((w & 0xffc0_0000 == 0xf940_0000, r.addend), (folded, if folded { off } else { 0 }));
        }
    }
}
