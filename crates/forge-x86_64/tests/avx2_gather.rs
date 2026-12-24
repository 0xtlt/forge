//! Native AVX2 VSIB gathers (all 16 128- and 256-bit integer and floating-point forms).

use forge_codegen::{CodegenContext, CodegenError, Reg, TargetIsa, Triple};
use forge_x86_64::encode::VexGatherOp;
use forge_x86_64::inst::MInst;
use forge_x86_64::regs::{RAX, RBP, R12, R13, RSP, xmm};
use forge_x86_64::X64Isa;

/// `(op, dst, base, index, mask, shift)` and the expected encoding.
type GatherCase<'a> = ((VexGatherOp, u8, u8, u8, u8, u8), &'a [u8]);

#[test]
fn gather_encoding_covers_all_16_ops_scales_and_vsib_extensions() {
    // All 16 instructions at (dst=0, base=rax, idx=4, mask=7, shift=0),
    // cross-checked with GNU as + objdump. Index 4 is XMM4/YMM4, not "no index".
    let baseline: [(VexGatherOp, &[u8]); 16] = [
        (VexGatherOp::Vpgatherdd128, &[0xc4, 0xe2, 0x41, 0x90, 0x04, 0x20]),
        (VexGatherOp::Vpgatherdd256, &[0xc4, 0xe2, 0x45, 0x90, 0x04, 0x20]),
        (VexGatherOp::Vpgatherdq128, &[0xc4, 0xe2, 0xc1, 0x90, 0x04, 0x20]),
        (VexGatherOp::Vpgatherdq256, &[0xc4, 0xe2, 0xc5, 0x90, 0x04, 0x20]),
        (VexGatherOp::Vpgatherqd128, &[0xc4, 0xe2, 0x41, 0x91, 0x04, 0x20]),
        (VexGatherOp::Vpgatherqd256, &[0xc4, 0xe2, 0x45, 0x91, 0x04, 0x20]),
        (VexGatherOp::Vpgatherqq128, &[0xc4, 0xe2, 0xc1, 0x91, 0x04, 0x20]),
        (VexGatherOp::Vpgatherqq256, &[0xc4, 0xe2, 0xc5, 0x91, 0x04, 0x20]),
        (VexGatherOp::Vgatherdps128, &[0xc4, 0xe2, 0x41, 0x92, 0x04, 0x20]),
        (VexGatherOp::Vgatherdps256, &[0xc4, 0xe2, 0x45, 0x92, 0x04, 0x20]),
        (VexGatherOp::Vgatherdpd128, &[0xc4, 0xe2, 0xc1, 0x92, 0x04, 0x20]),
        (VexGatherOp::Vgatherdpd256, &[0xc4, 0xe2, 0xc5, 0x92, 0x04, 0x20]),
        (VexGatherOp::Vgatherqps128, &[0xc4, 0xe2, 0x41, 0x93, 0x04, 0x20]),
        (VexGatherOp::Vgatherqps256, &[0xc4, 0xe2, 0x45, 0x93, 0x04, 0x20]),
        (VexGatherOp::Vgatherqpd128, &[0xc4, 0xe2, 0xc1, 0x93, 0x04, 0x20]),
        (VexGatherOp::Vgatherqpd256, &[0xc4, 0xe2, 0xc5, 0x93, 0x04, 0x20]),
    ];
    for (op, expected) in baseline {
        let mut code = Vec::new();
        forge_x86_64::encode::vex_gather(&mut code, op, 0, 0, 4, 7, 0);
        assert_eq!(code, expected, "{op:?}");
    }

    // Special base registers (rbp=5, r13=13 need mod=01 + disp8=0; rsp=4, r12=12
    // use SIB base=4 with mod=00), all 4 scale shifts, and extended XMM/YMM regs.
    let extended: [GatherCase<'_>; 7] = [
        ((VexGatherOp::Vpgatherdd256, 9, 12, 1, 10, 1), &[0xc4, 0x42, 0x2d, 0x90, 0x0c, 0x4c]),
        ((VexGatherOp::Vpgatherdd256, 1, 4, 12, 3, 2), &[0xc4, 0xa2, 0x65, 0x90, 0x0c, 0xa4]),
        ((VexGatherOp::Vpgatherdd256, 14, 13, 2, 15, 3), &[0xc4, 0x42, 0x05, 0x90, 0x74, 0xd5, 0x00]),
        ((VexGatherOp::Vpgatherqd256, 9, 5, 12, 15, 2), &[0xc4, 0x22, 0x05, 0x91, 0x4c, 0xa5, 0x00]),
        ((VexGatherOp::Vpgatherdq256, 14, 13, 12, 15, 3), &[0xc4, 0x02, 0x85, 0x90, 0x74, 0xe5, 0x00]),
        ((VexGatherOp::Vgatherqps256, 1, 4, 12, 3, 1), &[0xc4, 0xa2, 0x65, 0x93, 0x0c, 0x64]),
        ((VexGatherOp::Vgatherdpd256, 1, 12, 12, 3, 2), &[0xc4, 0x82, 0xe5, 0x92, 0x0c, 0xa4]),
    ];
    for ((op, dst, base, index, mask, shift), expected) in extended {
        let mut code = Vec::new();
        forge_x86_64::encode::vex_gather(&mut code, op, dst, base, index, mask, shift);
        assert_eq!(code, expected, "{op:?} dst={dst} base={base} index={index} mask={mask} shift={shift}");
    }
}

#[test]
fn emitter_uses_matching_copy_width_and_domain_for_all_16_ops() {
    // Verify the exact 3-instruction sequence emitted for MInst::VexGather:
    // vmovdqa/vmovaps (dst <- src), vmovdqa/vmovaps (xscratch <- mask), gather.
    // Crucially: qd_256/qps_256 use 128-bit copies (L=0) with L=1 gather, while
    // dq_256/dpd_256 use 256-bit copies (L=1) with L=1 gather.
    for op in VexGatherOp::ALL {
        for (base_reg, base_hw) in [(RAX, 0u8), (RSP, 4), (RBP, 5), (R12, 12), (R13, 13)] {
            for shift in 0..4u8 {
                let mi = MInst::VexGather {
                    op,
                    rd: Reg::preg(xmm(1)),
                    src: Reg::preg(xmm(0)),
                    idx: Reg::preg(xmm(4)),
                    mask: Reg::preg(xmm(2)),
                    base: Reg::preg(base_reg),
                    shift,
                };
                let got = forge_x86_64::emit::encode_inst_avx(&mi, false, true, op.vex_l()).unwrap();
                let mut expected = Vec::new();
                let (pp, copy_opc) = if op.is_fp() {
                    (forge_x86_64::encode::VexPp::None, 0x28)
                } else {
                    (forge_x86_64::encode::VexPp::P66, 0x6F)
                };
                forge_x86_64::encode::vex_rr(
                    &mut expected,
                    forge_x86_64::encode::VexMap::Of,
                    pp,
                    false,
                    op.dst_is_256(),
                    copy_opc,
                    1,
                    0,
                    0,
                );
                forge_x86_64::encode::vex_rr(
                    &mut expected,
                    forge_x86_64::encode::VexMap::Of,
                    pp,
                    false,
                    op.dst_is_256(),
                    copy_opc,
                    15,
                    0,
                    2,
                );
                forge_x86_64::encode::vex_gather(&mut expected, op, 1, base_hw, 4, 15, shift);
                assert_eq!(got, expected, "{op:?} base={base_reg:?} shift={shift}");
            }
        }
    }
}

#[test]
fn gather_respects_feature_gating_distinct_registers_and_vzeroupper_on_both_abis() {
    // Test all 16 forms across SysV and Win64, both with inputs live after the
    // gather and with inputs dying at the gather, under avx (rejected), avx2,
    // and avx2+avx512f+avx512vl (upper register interaction).
    for op in VexGatherOp::ALL {
        let name = op.intrinsic_name();
        let dst_ty = if op.dst_is_256() { "v256" } else { "v128" };
        let idx_ty = if op.idx_is_256() { "v256" } else { "v128" };
        let same_width = op.dst_is_256() == op.idx_is_256();
        let shift = (op as u8) & 3;

        for keep_inputs_live in [true, false] {
            let ir = |feat: &str| {
                let wide_loads = if feat.contains("avx512") {
                    "  a = load.v512 inputs+64\n  b = load.v512 inputs+128\n  c = viadd.i32x16 a, b"
                } else {
                    ""
                };
                let wide_store = if wide_loads.is_empty() { "" } else { "  store c, output+64" };
                let (loads, call_args, keep_store) = if same_width {
                    (
                        format!("  v = load.{dst_ty} inputs"),
                        "base, v, v, v",
                        if keep_inputs_live { "  store v, output+32" } else { "" },
                    )
                } else {
                    (
                        format!("  v = load.{dst_ty} inputs\n  i = load.{idx_ty} inputs+32"),
                        "base, v, i, v",
                        if keep_inputs_live { "  store v, output+32\n  store i, output+128" } else { "" },
                    )
                };
                format!(
                    r#"
decl @__forge_x86_{name}_{shift}(i64, {dst_ty}, {idx_ty}, {dst_ty}) -> {dst_ty} import
func @gather(i64, i64, i64) export target_features "{feat}" {{
block0(base: i64, inputs: i64, output: i64):
{loads}
{wide_loads}
  r = call @__forge_x86_{name}_{shift}({call_args})
  store r, output
{keep_store}
{wide_store}
  return
}}
"#
                )
            };

            for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
                let isa = X64Isa::new(Triple::parse(triple).unwrap());
                let expected_scratch = if triple.contains("windows") { 5u8 } else { 15u8 };
                let compile = |feature| {
                    let m = forge_ir::parse::parse_module(&ir(feature)).unwrap();
                    forge_ir::verify::verify_module(&m).unwrap();
                    let (_, f) = m.defined_funcs().next().unwrap();
                    isa.compile_function(&m.decls, f, &mut CodegenContext::default())
                };
                assert!(
                    matches!(compile("avx"), Err(CodegenError::Unsupported(_))),
                    "{op:?} {triple} must fail without avx2"
                );
                let expected_b2_low = (u8::from(op.vex_w()) << 7) | (u8::from(op.vex_l()) << 2) | 1;
                for feat in ["avx2", "avx2,avx512f,avx512vl"] {
                    let code = compile(feat).unwrap().code;
                    let ops: Vec<_> = code
                        .windows(6)
                        .filter(|w| {
                            w[0] == 0xc4
                                && (w[1] & 0x1f) == 2
                                && (w[2] & 0x87) == expected_b2_low
                                && w[3] == op.opcode()
                        })
                        .collect();
                    assert_eq!(ops.len(), 1, "{op:?} {triple} {feat} live={keep_inputs_live}: {code:02x?}");
                    let w = ops[0];
                    let d = ((w[4] >> 3) & 7) | ((!w[1] >> 4) & 8);
                    let i = ((w[5] >> 3) & 7) | ((!w[1] >> 3) & 8);
                    let m = (!w[2] >> 3) & 15;
                    assert!(d != i && d != m && i != m, "{op:?} {triple} {feat}: {w:02x?}");
                    assert_eq!(m, expected_scratch, "{op:?} {triple} {feat}: mask should be xscratch");
                    assert_eq!(w[5] >> 6, shift, "{op:?} {triple} {feat}: wrong scale shift");

                    if feat == "avx2" {
                        let has_vzeroupper = code.windows(3).any(|w| w == [0xc5, 0xf8, 0x77]);
                        assert_eq!(
                            has_vzeroupper,
                            op.vex_l(),
                            "{op:?} {triple} live={keep_inputs_live}: vzeroupper expectation mismatch ({code:02x?})"
                        );
                    }
                }
            }
        }
    }
}

/// JIT-compile and execute all 16 AVX2 gather forms natively on the host CPU
/// across all 4 scales, both SysV and Win64 ABIs, partial masks, negative and
/// duplicate indices, upper-half zeroing (`qd`/`qps` 128), ignored upper
/// indices (`dq`/`dpd` 128), aliased inputs, NaN/`-0.0` float bit-exactness,
/// and unmapped guard-page fault suppression.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn gather_executes_all_16_variants_natively_on_host_cpu() {
    use std::ffi::c_void;

    if !std::arch::is_x86_feature_detected!("avx2") {
        eprintln!("skipped native AVX2 gather execution test: host CPU lacks AVX2");
        return;
    }

    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    struct ExecBuf {
        ptr: *mut c_void,
        len: usize,
    }
    impl ExecBuf {
        fn new(code: &[u8]) -> Self {
            let page = unsafe { getpagesize() as usize };
            let len = code.len().max(1).div_ceil(page) * page;
            let ptr = unsafe { mmap(std::ptr::null_mut(), len, 3, 0x22, -1, 0) };
            assert_ne!(ptr.addr(), usize::MAX);
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), ptr.cast::<u8>(), code.len());
                assert_eq!(mprotect(ptr, len, 5), 0);
            }
            Self { ptr, len }
        }
    }
    impl Drop for ExecBuf {
        fn drop(&mut self) {
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }

    #[repr(align(32))]
    struct Buf([u8; 32]);

    fn compile_gather(triple: &str, op: VexGatherOp, shift: u8, alias: bool) -> ExecBuf {
        let name = op.intrinsic_name();
        let dst_ty = if op.dst_is_256() { "v256" } else { "v128" };
        let idx_ty = if op.idx_is_256() { "v256" } else { "v128" };
        let same_width = op.dst_is_256() == op.idx_is_256();
        let ir = if alias && same_width {
            // (base, shared, out_res, out_shared) -> ()
            format!(
                r#"
decl @__forge_x86_{name}_{shift}(i64, {dst_ty}, {idx_ty}, {dst_ty}) -> {dst_ty} import
func @run(i64, i64, i64, i64) export target_features "avx2" {{
block0(base: i64, shared: i64, out_res: i64, out_shared: i64):
  v = load.{dst_ty} shared
  r = call @__forge_x86_{name}_{shift}(base, v, v, v)
  store r, out_res
  store v, out_shared
  return
}}
"#
            )
        } else {
            // (base, src, idx, mask, out) -> ()
            format!(
                r#"
decl @__forge_x86_{name}_{shift}(i64, {dst_ty}, {idx_ty}, {dst_ty}) -> {dst_ty} import
func @run(i64, i64, i64, i64, i64) export target_features "avx2" {{
block0(base: i64, src_p: i64, idx_p: i64, mask_p: i64, out_p: i64):
  s = load.{dst_ty} src_p
  i = load.{idx_ty} idx_p
  m = load.{dst_ty} mask_p
  r = call @__forge_x86_{name}_{shift}(base, s, i, m)
  store r, out_p
  return
}}
"#
            )
        };
        let isa = X64Isa::new(Triple::parse(triple).unwrap());
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let cf = isa.compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap();
        assert!(cf.relocs.is_empty(), "{op:?} should have no relocations");
        ExecBuf::new(&cf.code)
    }

    fn expected_gather(op: VexGatherOp, base: *const u8, src: &[u8; 32], idx: &[u8; 32], mask: &[u8; 32], shift: u8) -> [u8; 32] {
        let scale = 1isize << shift;
        let elem_bytes = if op.vex_w() { 8usize } else { 4usize };
        let idx_bytes = if matches!(op.opcode(), 0x91 | 0x93) { 8usize } else { 4usize };
        let dst_bytes = if op.dst_is_256() { 32usize } else { 16usize };
        let idx_vec_bytes = if op.idx_is_256() { 32usize } else { 16usize };
        let dst_lanes = dst_bytes / elem_bytes;
        let idx_lanes = idx_vec_bytes / idx_bytes;
        let active = dst_lanes.min(idx_lanes);

        let mut out = [0u8; 32];
        for lane in 0..active {
            let m_off = lane * elem_bytes;
            let sign_bit = if elem_bytes == 4 {
                i32::from_le_bytes(mask[m_off..m_off + 4].try_into().unwrap()) < 0
            } else {
                i64::from_le_bytes(mask[m_off..m_off + 8].try_into().unwrap()) < 0
            };
            if sign_bit {
                let i_off = lane * idx_bytes;
                let offset: isize = if idx_bytes == 4 {
                    i32::from_le_bytes(idx[i_off..i_off + 4].try_into().unwrap()) as isize
                } else {
                    i64::from_le_bytes(idx[i_off..i_off + 8].try_into().unwrap()) as isize
                };
                unsafe {
                    let p = base.offset(offset * scale);
                    std::ptr::copy_nonoverlapping(p, out.as_mut_ptr().add(m_off), elem_bytes);
                }
            } else {
                out[m_off..m_off + elem_bytes].copy_from_slice(&src[m_off..m_off + elem_bytes]);
            }
        }
        // Lanes active..dst_lanes are zeroed (e.g., lanes 2..4 of vpgatherqd/vgatherqps 128).
        out
    }

    // 1. Functional correctness across all 16 ops x all 4 scales x SysV & Win64 ABIs.
    let mut data = [0u8; 1024];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i.wrapping_mul(101).wrapping_add(i >> 3) ^ 0x5A) as u8;
    }
    // Place special FP bit patterns (sNaN, qNaN, -0.0, subnormals) inside data around offset 512.
    let special_f32: [u32; 8] = [
        0x8000_0000, // -0.0
        0x7F80_0001, // +sNaN
        0xFFC0_1234, // -qNaN with payload
        0x0000_0001, // smallest subnormal
        0x3F80_0000, // +1.0
        0xBF80_0000, // -1.0
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
    ];
    for (k, &bits) in special_f32.iter().enumerate() {
        data[512 + k * 4..512 + k * 4 + 4].copy_from_slice(&bits.to_le_bytes());
    }
    let base = unsafe { data.as_ptr().add(512) };

    for op in VexGatherOp::ALL {
        let elem_bytes = if op.vex_w() { 8usize } else { 4usize };
        let idx_bytes = if matches!(op.opcode(), 0x91 | 0x93) { 8usize } else { 4usize };
        let dst_bytes = if op.dst_is_256() { 32usize } else { 16usize };
        let dst_lanes = dst_bytes / elem_bytes;

        // Distinct non-zero src payload in EVERY lane (including upper lanes 2..4 of qd/qps 128!).
        let mut src = Buf([0u8; 32]);
        for lane in 0..dst_lanes {
            if elem_bytes == 4 {
                let v: u32 = if op.is_fp() {
                    special_f32[(lane + 1) % special_f32.len()]
                } else {
                    0x1122_3300u32 + (lane as u32) * 0x17
                };
                src.0[lane * 4..lane * 4 + 4].copy_from_slice(&v.to_le_bytes());
            } else {
                let v: u64 = if op.is_fp() {
                    0xFFF0_0000_0000_0001u64 ^ ((lane as u64) << 12) // -sNaN payload
                } else {
                    0xCAFE_BABE_1000_0000u64 + (lane as u64) * 0x12345
                };
                src.0[lane * 8..lane * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
        }

        // Negative, zero, positive, and duplicate indices.
        let mut idx = Buf([0u8; 32]);
        let idx_vals: [i64; 8] = [-13, 0, 5, 5, -1, 7, -19, 0];
        let idx_lanes = (if op.idx_is_256() { 32 } else { 16 }) / idx_bytes;
        for lane in 0..idx_lanes {
            if idx_bytes == 4 {
                idx.0[lane * 4..lane * 4 + 4].copy_from_slice(&(idx_vals[lane] as i32).to_le_bytes());
            } else {
                idx.0[lane * 8..lane * 8 + 8].copy_from_slice(&idx_vals[lane].to_le_bytes());
            }
        }

        for shift in 0..4u8 {
            for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
                let exec = compile_gather(triple, op, shift, false);
                let mask_limit = 1u32 << dst_lanes;
                for bits in 0..mask_limit {
                    let mut mask = Buf([0u8; 32]);
                    for lane in 0..dst_lanes {
                        let set = (bits >> lane) & 1 != 0;
                        if elem_bytes == 4 {
                            // Use -0.0 / +0.0 / non-canonical sign-bit values to verify only MSB matters.
                            let mv: u32 = if set {
                                if lane % 2 == 0 { 0x8000_0000 } else { 0xFFFF_FFF9 }
                            } else if lane % 2 == 0 {
                                0x7FFF_FFFF
                            } else {
                                lane as u32
                            };
                            mask.0[lane * 4..lane * 4 + 4].copy_from_slice(&mv.to_le_bytes());
                        } else {
                            let mv: u64 = if set {
                                if lane % 2 == 0 { 0x8000_0000_0000_0000 } else { u64::MAX - lane as u64 }
                            } else if lane % 2 == 0 {
                                0x7FFF_FFFF_FFFF_FFFF
                            } else {
                                lane as u64
                            };
                            mask.0[lane * 8..lane * 8 + 8].copy_from_slice(&mv.to_le_bytes());
                        }
                    }
                    let mut out = Buf([0xAAu8; 32]);
                    unsafe {
                        if triple.contains("windows") {
                            let f: unsafe extern "win64" fn(*const u8, *const u8, *const u8, *const u8, *mut u8) =
                                std::mem::transmute(exec.ptr);
                            f(base, src.0.as_ptr(), idx.0.as_ptr(), mask.0.as_ptr(), out.0.as_mut_ptr());
                        } else {
                            let f: unsafe extern "sysv64" fn(*const u8, *const u8, *const u8, *const u8, *mut u8) =
                                std::mem::transmute(exec.ptr);
                            f(base, src.0.as_ptr(), idx.0.as_ptr(), mask.0.as_ptr(), out.0.as_mut_ptr());
                        }
                    }
                    let want = expected_gather(op, base, &src.0, &idx.0, &mask.0, shift);
                    assert_eq!(
                        &out.0[..dst_bytes],
                        &want[..dst_bytes],
                        "{op:?} {triple} shift={shift} mask_bits={bits:#x}"
                    );
                }
            }
        }

        // Aliasing test (src == idx == mask) for same-width forms: verify both
        // output and preservation of the aliased register.
        if op.dst_is_256() == op.idx_is_256() {
            let exec = compile_gather("x86_64-unknown-linux-gnu", op, 2, true);
            let mut shared = Buf([0u8; 32]);
            // Fill at index lane width so every index stays in-bounds even when
            // element width != index width (dq_128/dpd_128 and qd_128/qps_128).
            let vals: [i64; 8] = [-13, -1, 4, 0, -7, 9, -3, 2];
            let idx_lanes = (if op.idx_is_256() { 32 } else { 16 }) / idx_bytes;
            for lane in 0..idx_lanes {
                if idx_bytes == 4 {
                    shared.0[lane * 4..lane * 4 + 4].copy_from_slice(&(vals[lane] as i32).to_le_bytes());
                } else {
                    shared.0[lane * 8..lane * 8 + 8].copy_from_slice(&vals[lane].to_le_bytes());
                }
            }
            let mut out_res = Buf([0u8; 32]);
            let mut out_shared = Buf([0u8; 32]);
            unsafe {
                let f: unsafe extern "sysv64" fn(*const u8, *const u8, *mut u8, *mut u8) =
                    std::mem::transmute(exec.ptr);
                f(base, shared.0.as_ptr(), out_res.0.as_mut_ptr(), out_shared.0.as_mut_ptr());
            }
            let want = expected_gather(op, base, &shared.0, &shared.0, &shared.0, 2);
            assert_eq!(&out_res.0[..dst_bytes], &want[..dst_bytes], "alias result {op:?}");
            assert_eq!(&out_shared.0[..dst_bytes], &shared.0[..dst_bytes], "alias clobbered input {op:?}");
        }
    }

    // 2. Guard-page fault suppression for ALL 16 ops:
    //    [PROT_NONE page 0] [RW page 1] [PROT_NONE page 2]
    let page = unsafe { getpagesize() as usize };
    let mapping = unsafe { mmap(std::ptr::null_mut(), 3 * page, 3, 0x22, -1, 0) };
    assert_ne!(mapping.addr(), usize::MAX);
    unsafe {
        assert_eq!(mprotect(mapping, page, 0), 0);
        assert_eq!(mprotect(mapping.byte_add(2 * page), page, 0), 0);
        let page1 = mapping.byte_add(page).cast::<u8>();
        for i in 0..page {
            page1.add(i).write((i.wrapping_mul(37) ^ 0xA5) as u8);
        }

        for op in VexGatherOp::ALL {
            let elem_bytes = if op.vex_w() { 8usize } else { 4usize };
            let idx_bytes = if matches!(op.opcode(), 0x91 | 0x93) { 8usize } else { 4usize };
            let dst_bytes = if op.dst_is_256() { 32usize } else { 16usize };
            let idx_vec_bytes = if op.idx_is_256() { 32usize } else { 16usize };
            let dst_lanes = dst_bytes / elem_bytes;
            let idx_lanes = idx_vec_bytes / idx_bytes;
            let shift = if elem_bytes == 8 { 3 } else { 2 };
            let scale = 1i64 << shift;
            let max_valid = (page as i64) / scale - 1;

            let exec = compile_gather("x86_64-unknown-linux-gnu", op, shift, false);
            let f: unsafe extern "sysv64" fn(*const u8, *const u8, *const u8, *const u8, *mut u8) =
                std::mem::transmute(exec.ptr);

            let mut src = Buf([0x33u8; 32]);
            let mut idx = Buf([0u8; 32]);
            let mut mask = Buf([0u8; 32]);
            for lane in 0..dst_lanes {
                // Alternate masked-off (pointing into guard page!) and masked-on (valid boundary).
                let on = lane % 2 == 1;
                if elem_bytes == 4 {
                    src.0[lane * 4..lane * 4 + 4].copy_from_slice(&((0x7000_0000u32) + lane as u32).to_le_bytes());
                    let m: i32 = if on { i32::MIN } else { i32::MAX };
                    mask.0[lane * 4..lane * 4 + 4].copy_from_slice(&m.to_le_bytes());
                } else {
                    src.0[lane * 8..lane * 8 + 8].copy_from_slice(&((0x7000_0000_0000_0000u64) + lane as u64).to_le_bytes());
                    let m: i64 = if on { i64::MIN } else { i64::MAX };
                    mask.0[lane * 8..lane * 8 + 8].copy_from_slice(&m.to_le_bytes());
                }
            }
            for lane in 0..idx_lanes {
                // Even lanes point into page 0 (-1) or page 2 (max_valid + 1);
                // unused upper index lanes on dq_128/dpd_128 also point into guard pages!
                let off: i64 = if lane < dst_lanes && lane % 2 == 1 {
                    if lane == 1 { 0 } else { max_valid }
                } else if lane % 4 == 0 {
                    -1
                } else {
                    max_valid + 1
                };
                if idx_bytes == 4 {
                    idx.0[lane * 4..lane * 4 + 4].copy_from_slice(&(off as i32).to_le_bytes());
                } else {
                    idx.0[lane * 8..lane * 8 + 8].copy_from_slice(&off.to_le_bytes());
                }
            }

            let mut out = Buf([0xFFu8; 32]);
            f(page1, src.0.as_ptr(), idx.0.as_ptr(), mask.0.as_ptr(), out.0.as_mut_ptr());
            let want = expected_gather(op, page1, &src.0, &idx.0, &mask.0, shift);
            assert_eq!(&out.0[..dst_bytes], &want[..dst_bytes], "guard-page partial {op:?}");

            // Wholly masked-off gather with base directly in PROT_NONE page 0 must not fault.
            let zero_mask = Buf([0u8; 32]);
            let mut out2 = Buf([0xFFu8; 32]);
            f(mapping.cast::<u8>(), src.0.as_ptr(), idx.0.as_ptr(), zero_mask.0.as_ptr(), out2.0.as_mut_ptr());
            let want2 = expected_gather(op, mapping.cast::<u8>(), &src.0, &idx.0, &zero_mask.0, shift);
            assert_eq!(&out2.0[..dst_bytes], &want2[..dst_bytes], "guard-page all-off {op:?}");
        }

        assert_eq!(munmap(mapping, 3 * page), 0);
    }
}
