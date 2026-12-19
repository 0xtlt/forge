//! Lowering for the canonical fully-used four-field 32-bit deinterleave.
use forge_aarch64::abi::Platform;
use forge_aarch64::inst::{MInst, VecOp3};
use forge_aarch64::lower::{Lower, LowerCtx};
use forge_ir::parse::parse_module;

fn shuffle(lanes: [u8; 4]) -> String {
    (0..16).map(|b| (4 * lanes[b / 4] + (b % 4) as u8).to_string()).collect::<Vec<_>>().join(", ")
}

fn canonical(parts: usize, fields: usize, flags: &str) -> String {
    let mut s = String::from("func @f(i64, i64) export {\nblock0(p: i64, q: i64):\n");
    for u in 0..parts {
        let base = 64 * u;
        for k in 0..4 {
            let off = base + 16 * k;
            let addr = if off == 0 { "p".to_string() } else { format!("p+{off}") };
            s.push_str(&format!("  l{u}_{k} = load.v128 {flags} {addr}\n"));
        }
        for (j, pick) in [[0, 4, 1, 5], [2, 6, 3, 7]].into_iter().enumerate() {
            let idx = shuffle(pick);
            s.push_str(&format!("  l{u}_lo{j} = shuffle l{u}_0, l{u}_1, [{idx}]\n"));
            s.push_str(&format!("  l{u}_hi{j} = shuffle l{u}_2, l{u}_3, [{idx}]\n"));
        }
        for k in 0..fields {
            let j = k / 2;
            let idx = shuffle(if k % 2 == 0 { [0, 1, 4, 5] } else { [2, 3, 6, 7] });
            let out = base + 16 * k;
            let addr = if out == 0 { "q".to_string() } else { format!("q+{out}") };
            s.push_str(&format!("  o{u}_{k} = shuffle l{u}_lo{j}, l{u}_hi{j}, [{idx}]\n"));
            s.push_str(&format!("  store notrap o{u}_{k}, {addr}\n"));
        }
    }
    s.push_str("  return\n}\n");
    s
}

fn lower(src: &str, platform: Platform, fast: bool) -> Vec<MInst> {
    let m = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (_, f) = m.defined_funcs().next().unwrap();
    let mut c = LowerCtx::default();
    c.fast = fast;
    Lower { f, decls: &m.decls, c: &mut c, platform, lse: true, crc: true, dotprod: false, fp16: true, x18: false, cur_block: 0 }
        .run()
        .unwrap();
    std::mem::take(&mut c.insts)
}

fn ld4_count(insts: &[MInst]) -> usize {
    insts.iter().filter(|i| matches!(i, MInst::VecLdSt { word: 0x4c40_0800, first: 28, .. })).count()
}

#[test]
fn full_four_field_cones_select_one_ld4_per_group() {
    for parts in [1, 2, 16] {
        let src = canonical(parts, 4, "notrap");
        for platform in [Platform::Darwin, Platform::Linux, Platform::Windows] {
            let insts = lower(&src, platform, false);
            assert_eq!(ld4_count(&insts), parts, "{platform:?}: {insts:?}");
            assert!(!insts.iter().any(|i| matches!(i,
                MInst::VecRRR { op: VecOp3::Zip1 | VecOp3::Zip2 | VecOp3::Trn1 | VecOp3::Trn2 | VecOp3::Tbl, .. }
                    | MInst::VecTbl2 { .. }
            )), "{insts:?}");
        }
    }
}

#[test]
fn ld4_rejects_partial_permuted_volatile_and_escaping_cones() {
    let base = canonical(1, 4, "notrap");
    let wrong = base.replace(
        &format!("o0_3 = shuffle l0_lo1, l0_hi1, [{}]", shuffle([2, 3, 6, 7])),
        &format!("o0_3 = shuffle l0_lo1, l0_hi1, [{}]", shuffle([2, 6, 3, 7])),
    );
    assert_ne!(base, wrong);
    let escape = base.replace("  return", "  store notrap l0_lo0, q+80\n  return");
    let barrier = base.replace("  l0_1 =", "  z = iconst.i64 0\n  store notrap z, q+80\n  l0_1 =");
    let gap = base.replace("load.v128 notrap p+48", "load.v128 notrap p+64");
    for src in [canonical(1, 3, "notrap"), canonical(1, 4, "volatile notrap"), wrong, escape, barrier, gap] {
        assert_eq!(ld4_count(&lower(&src, Platform::Darwin, false)), 0, "{src}");
    }
    assert_eq!(ld4_count(&lower(&base, Platform::Darwin, true)), 0);
}
