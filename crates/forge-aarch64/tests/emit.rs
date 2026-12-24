//! Consolidated AArch64 emit, peephole, CFG, switch, shrink-wrap, and layout tests.

mod common;

use common::*;

mod narrow_peephole {
    use super::*;

    fn bytes() -> Vec<u64> {
        (0..256).chain([0x100, 0x1ff, 0xffff_ff30, 0x1234_5678_9abc_def0, u64::MAX, 1 << 63]).collect()
    }

    fn narrow_op(op: &str, mx: u64, my: u64) -> Vec<u32> {
        compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 {mx}\n  v3 = band v0, v2\n  v4 = trunc.i8 v3\n  v5 = iconst.i64 {my}\n  v6 = band v1, v5\n  v7 = trunc.i8 v6\n  v8 = {op} v4, v7\n  v9 = uext.i64 v8\n  return v9\n}}"))
    }

    fn digit(check: u8, k: u8, bypass: bool) -> Vec<u32> {
        let entry = if bypass { "  v20 = iconst.i64 0\n  v21 = icmp ne v1, v20\n  brif v21, block1, block3\nblock3:\n" } else { "" };
        compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 255\n  v3 = band v0, v2\n  v4 = trunc.i8 v3\n  v5 = iconst.i8 208\n  v6 = iadd v4, v5\n  v7 = iconst.i8 {}\n  v8 = iadd v4, v7\n  v9 = iconst.i8 {k}\n{entry}  v10 = icmp ule v8, v9\n  brif v10, block1, block2\nblock1:\n  v11 = uext.i64 v6\n  return v11\nblock2:\n  v12 = iconst.i64 99\n  return v12\n}}", (256 - check as u32) as u8))
    }

    fn stores(ty: &str, first: i64, step: i64, n: i64, flags: &str, between: (i64, &str), ret: &str) -> Vec<u32> {
        let mut body = format!("  v1 = iconst.{ty} 0\n");
        for k in 0..n {
            if k == between.0 { body += between.1; }
            body += &format!("  store {flags}v1, v0+{}\n", first + k * step);
        }
        let ret = if ret.is_empty() { "  v99 = iconst.i64 0\n  return v99" } else { ret };
        compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v9: i64):\n{body}{ret}\n}}"))
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn on_buffer(w: &[u32], q_off: u64) -> Option<(u64, [u8; 32])> {
        let mut buf: [u8; 32] = std::array::from_fn(|i| 0xa0 + i as u8);
        let p = buf.as_mut_ptr() as u64;
        Some((Jit::new(w).call([p, p + q_off, 0, 0]), buf))
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn on_buffer(_: &[u32], _: u64) -> Option<(u64, [u8; 32])> { None }

    fn zeroed(zero: std::ops::Range<usize>) -> [u8; 32] {
        std::array::from_fn(|i| if zero.contains(&i) { 0 } else { 0xa0 + i as u8 })
    }

    fn branch_target(w: &[u32], k: usize) -> usize {
        let x = w[k];
        let off = if is_tbz(x) { (((x >> 5) & 0x3fff) as i32) << 18 >> 18 } else { assert!(is_b(x)); ((x & 0x03ff_ffff) as i32) << 6 >> 6 };
        (k as i64 + off as i64) as usize
    }

    #[test]
    fn byte_extracts_masks_sums_and_digits_skip_redundant_uxtb() {
        let w = compile("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 56\n  v2 = ushr v0, v1\n  v3 = trunc.i8 v2\n  v4 = uext.i64 v3\n  return v4\n}");
        assert_eq!(count(&w, is_uxtb), 0);
        jit_run(&w, bytes().into_iter().map(|x| { let a = x << 3 | x << 56; ([a, 0, 0, 0], a >> 56) }));

        let w = compile("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 8\n  v3 = ushr v0, v2\n  v4 = trunc.i8 v3\n  v5 = iconst.i8 200\n  v6 = icmp ugt v4, v5\n  v7 = uext.i64 v6\n  return v7\n}");
        assert_eq!(count(&w, is_uxtb), 0);
        jit_run(&w, bytes().into_iter().map(|x| ([x << 8 | 0xff | x << 40, 0, 0, 0], ((x & 0xff) > 200) as u64)));

        let w = compile("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 127\n  v3 = band v0, v2\n  v4 = trunc.i8 v3\n  v5 = trunc.i8 v1\n  v6 = icmp ult v4, v5\n  v7 = uext.i64 v6\n  return v7\n}");
        assert_eq!(count(&w, is_uxtb), 0);
        jit_run(&w, bytes().into_iter().flat_map(|a| [0u64, 1, 0x40, 0x7f, 0x80, 0xff, 0x101, u64::MAX].map(move |b| ([a, b, 0, 0], ((a & 0x7f) < (b & 0xff)) as u64))));

        let w = narrow_op("iadd", 0x3f, 0x3f);
        assert_eq!(count(&w, is_uxtb), 0);
        jit_run(&w, bytes().into_iter().map(|x| ([x, !x, 0, 0], (x & 0x3f) + (!x & 0x3f))));
        for op in ["bor", "bxor", "band"] { assert_eq!(count(&narrow_op(op, 0xff, 0xf0), is_uxtb), 0); }

        for (op, m, cases) in [
            ("iadd", 0xffu64, vec![([0xff, 0xff, 0, 0], 0xfe), ([0x80, 0x80, 0, 0], 0), ([3, 4, 0, 0], 7)]),
            ("isub", 0x3f, vec![([0, 1, 0, 0], 0xff), ([5, 3, 0, 0], 2)]),
            ("imul", 0x3f, vec![([0x3f, 0x3f, 0, 0], (0x3f * 0x3f) & 0xff)]),
        ] {
            let w = narrow_op(op, m, m);
            assert_eq!(count(&w, is_uxtb), 1, "{op}");
            jit_run(&w, cases);
        }

        for (chk, k) in [(48, 9), (49, 8), (48, 5)] {
            let w = digit(chk, k, false);
            assert_eq!(count(&w, is_uxtb), 0);
            jit_run(&w, bytes().into_iter().map(|x| { let c = x & 0xff; ([x, 0, 0, 0], if c.wrapping_sub(chk as u64) & 0xff <= k as u64 { c - 48 } else { 99 }) }));
        }
        let w = digit(48, 9, true);
        assert_eq!(count(&w, is_uxtb), 1);
        jit_run(&w, [([0x21, 1, 0, 0], 0xf1), ([0x35, 1, 0, 0], 5), ([0x35, 0, 0, 0], 5), ([0x21, 0, 0, 0], 99)]);
        let w = digit(47, 9, false);
        assert_eq!(count(&w, is_uxtb), 1);
        jit_run(&w, [([47, 0, 0, 0], 0xff), ([48, 0, 0, 0], 0), ([56, 0, 0, 0], 8), ([57, 0, 0, 0], 99)]);

        // Digit loop & block param fed by checked digits
        let w = compile("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  jump block1(v2, v2)\nblock1(v3: i64, v4: i64):\n  v5 = icmp eq v3, v1\n  brif v5, block4, block2\nblock2:\n  v6 = iadd v0, v3\n  v7 = load.i8 v6\n  v8 = iconst.i8 208\n  v9 = iadd v7, v8\n  v10 = iconst.i8 9\n  v11 = icmp ule v9, v10\n  brif v11, block3, block4\nblock3:\n  v12 = uext.i64 v9\n  v13 = iconst.i64 10\n  v14 = imul v4, v13\n  v15 = iadd v14, v12\n  v16 = iconst.i64 1\n  v17 = iadd v3, v16\n  jump block1(v17, v15)\nblock4:\n  return v4\n}");
        assert_eq!(count(&w, is_uxtb), 0);
        jit_run(&w, [&b"12345"[..], b"907x1", b"", b"/0", b"18446744"].into_iter().map(|s| ([s.as_ptr() as u64, s.len() as u64, 0, 0], s.iter().take_while(|c| c.is_ascii_digit()).fold(0u64, |n, &c| n * 10 + (c - b'0') as u64))));

        for (other, want_uxtb, bad_res) in [("v7", 0, 9), ("v6", 1, 0xf1)] {
            let w = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 255\n  v3 = band v0, v2\n  v4 = trunc.i8 v3\n  v5 = iconst.i8 208\n  v6 = iadd v4, v5\n  v7 = iconst.i8 9\n  v8 = icmp ule v6, v7\n  brif v8, block1(v6), block2\nblock2:\n  v9 = iconst.i64 0\n  v10 = icmp ne v1, v9\n  brif v10, block1({other}), block3\nblock1(v11: i8):\n  v12 = uext.i64 v11\n  return v12\nblock3:\n  v13 = iconst.i64 99\n  return v13\n}}"));
            assert_eq!(count(&w, is_uxtb), want_uxtb);
            jit_run(&w, [([0x35, 0, 0, 0], 5), ([0x21, 1, 0, 0], bad_res), ([0x21, 0, 0, 0], 99)]);
        }

        // Narrow unsigned icmp of known-zext uses plain cmp
        let is_ext = |x: u32| x & 0xffe0_001f == 0x6b20_001f;
        let is_reg = |x: u32| x & 0xff20_001f == 0x6b00_001f;
        let wl = compile("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  a = load.i8 v0\n  b = load.i8 v1\n  c = icmp eq a, b\n  r = uext.i64 c\n  return r\n}");
        assert_eq!((count(&wl, is_ext), count(&wl, is_reg)), (0, 1));
        let wm = compile("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  m = iconst.i64 255\n  a0 = band v0, m\n  b0 = band v1, m\n  a = trunc.i8 a0\n  b = trunc.i8 b0\n  c = icmp ult a, b\n  r = uext.i64 c\n  return r\n}");
        assert_eq!((count(&wm, is_ext), count(&wm, is_reg)), (0, 1));
        jit_run(&wm, [([0x1005, 0x2005, 0, 0], 0), ([0x1004, 0x2005, 0, 0], 1), ([0x00ff, 0x1000, 0, 0], 0), ([0x1000, 0x00ff, 0, 0], 1)]);
        let wu = compile("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  m = iconst.i64 255\n  a0 = band v0, m\n  a = trunc.i8 a0\n  b = trunc.i8 v1\n  c = icmp eq a, b\n  r = uext.i64 c\n  return r\n}");
        assert_eq!(count(&wu, is_ext), 1);
        jit_run(&wu, [([0x1042, 0x9942, 0, 0], 1), ([0x1042, 0x0043, 0, 0], 0)]);
    }

    #[test]
    fn zero_stores_merge_and_respect_barriers_loads_raw_and_aliasing() {
        for (first, n, want) in [(0, 4, vec![4]), (1, 7, vec![4, 4]), (0, 16, vec![16]), (3, 2, vec![2]), (8, 8, vec![8])] {
            let w = stores("i8", first, 1, n, "", (-1, ""), "");
            assert_eq!(zero_stores(&w), want);
            if let Some((_, b)) = on_buffer(&w, 0) { assert_eq!(b, zeroed(first as usize..(first + n) as usize)); }
        }
        assert_eq!(zero_stores(&stores("i16", 0, 2, 4, "", (-1, ""), "")), [8]);
        assert_eq!(zero_stores(&stores("i8", 0, 2, 3, "", (-1, ""), "")), [1, 1, 1]);
        let w = stores("i8", 0, 1, 4, "volatile ", (-1, ""), "");
        assert_eq!(zero_stores(&w), [1, 1, 1, 1]);
        if let Some((_, b)) = on_buffer(&w, 0) { assert_eq!(b, zeroed(0..4)); }

        let ret = "  v6 = uext.i64 v5\n  return v6";
        for (off, exp) in [(1, 0xa1), (0, 0)] {
            let w = stores("i8", 0, 1, 3, "", (1, &format!("  v5 = load.i8 v0+{off}\n")), ret);
            assert_eq!(zero_stores(&w), [1, 2]);
            if let Some(r) = on_buffer(&w, 0) { assert_eq!(r, (exp, zeroed(0..3))); }
        }
        let is_ldrb = |w: u32| w & 0xffc0_0000 == 0x3940_0000 || w & 0xffe0_0c00 == 0x3840_0000;
        let w = stores("i8", 0, 1, 2, "", (1, "  v5 = load.i8 v0+4\n"), ret);
        assert_eq!(zero_stores(&w), [1, 1]);
        assert!(w.iter().position(|&x| is_ldrb(x)).unwrap() < w.iter().rposition(|&x| zero_store_bytes(x).is_some()).unwrap());
        if let Some(r) = on_buffer(&w, 0) { assert_eq!(r, (0xa4, zeroed(0..2))); }
        let w = stores("i8", 0, 1, 4, "", (2, "  v5 = load.i8 v0+9\n"), ret);
        assert_eq!(zero_stores(&w), [2, 2]);
        if let Some(r) = on_buffer(&w, 0) { assert_eq!(r, (0xa9, zeroed(0..4))); }

        for pfx in ["raw", "asm"] {
            let w = compile(&format!("decl @__forge_a64_{pfx}_39400000_Dn(i64) -> i32 import\nfunc @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v9: i64):\n  v1 = iconst.i32 0\n  store v1, v0+0\n  v2 = call @__forge_a64_{pfx}_39400000_Dn(v0)\n  store v1, v0+4\n  v3 = uext.i64 v2\n  return v3\n}}"));
            assert!(w.iter().position(|&x| zero_store_bytes(x).is_some()).unwrap() < w.iter().position(|&x| x & 0xffc0_0000 == 0x3940_0000).unwrap());
            if let Some(r) = on_buffer(&w, 0) { assert_eq!(r, (0, zeroed(0..8))); }
        }
        let w = stores("i8", 0, 1, 4, "", (2, "  v5 = iconst.i8 85\n  store v5, v9\n"), "");
        assert_eq!(zero_stores(&w), [2, 2]);
        for q in [0, 1, 2, 5] {
            if let Some((_, b)) = on_buffer(&w, q) {
                let mut want = zeroed(0..4);
                if !(2..4).contains(&q) { want[q as usize] = 0x55; }
                assert_eq!(b, want);
            }
        }
        let mut s = String::from("func @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 1\nblock0(v0: i64, v9: i64):\n  v1 = iconst.i8 0\n  v2 = stack_addr ss0\n  v3 = iconst.i64 -1\n  store v3, v2\n");
        for k in 1..7 { s += &format!("  store v1, v2+{k}\n"); }
        let w = compile(&(s + "  v4 = load.i64 v2\n  return v4\n}"));
        assert_eq!(zero_stores(&w), [1, 2, 2, 1]);
        jit_run(&w, [([0, 0, 0, 0], 0xff00_0000_0000_00ff)]);
    }

    #[test]
    fn bit_tests_wide_masks_far_tbz_ccmp_and_16k_frames() {
        let bit_br = |mask: u64, cmp: bool| {
            let test = if cmp { "  v8 = iconst.i64 0\n  v9 = icmp ne v2, v8\n  brif v9, block1, block2" } else { "  brif v2, block1, block2" };
            compile(&format!("func @f(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = iconst.i64 {}\n  v2 = band v0, v1\n{test}\nblock1:\n  return v2\nblock2:\n  v3 = iconst.i64 7\n  return v3\n}}", mask as i64))
        };
        for cmp in [false, true] {
            for bit in [0, 4, 31, 32, 63] {
                let mask = 1u64 << bit;
                let w = bit_br(mask, cmp);
                assert_eq!((count(&w, is_tbz), count(&w, is_cbz)), (1, 0));
                jit_run(&w, bytes().into_iter().chain([mask, !mask]).map(|x| ([x, 0, 0, 0], if x & mask != 0 { x & mask } else { 7 })));
            }
        }
        let w = bit_br(0x18, false);
        assert_eq!((count(&w, is_tbz), count(&w, is_cbz), count(&w, is_and_imm)), (0, 1, 1));
        jit_run(&w, [([0x10, 0, 0, 0], 0x10), ([7, 0, 0, 0], 7), ([0x18, 0, 0, 0], 0x18)]);

        // Truncated wide mask in loop (plain and, bic, shifted and)
        let w = compile("func @f(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 65541\n  v3 = trunc.i8 v2\n  v4 = iconst.i64 0\n  jump block1(v4)\nblock1(v5: i64):\n  v6 = trunc.i8 v0\n  v7 = band v6, v3\n  v8 = iconst.i8 0\n  v9 = icmp ne v1, v4\n  v10 = select v9, v7, v8\n  v11 = uext.i64 v10\n  v12 = iconst.i64 1\n  v13 = iadd v5, v12\n  v14 = iconst.i64 3\n  v15 = icmp ult v13, v14\n  brif v15, block1(v13), block2\nblock2:\n  return v11\n}");
        jit_run(&w, [([0x10005, 1, 0, 0], 5), ([0x10005, 0, 0, 0], 0), ([0xffff_ffff, 1, 0, 0], 5), ([0x1_0002, 1, 0, 0], 0)]);
        for (ty, tmask) in [("i8", 0xffu64), ("i16", 0xffff)] {
            for shl in [false, true] {
                for swap in [false, true] {
                    let other = if shl { format!("v19 = iconst.{ty} 1\n  v20 = ishl v6, v19") } else { format!("v20 = bnot.{ty} v6") };
                    let (l, r) = if swap { ("v3", "v20") } else { ("v20", "v3") };
                    let w = compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 65541\n  v3 = trunc.{ty} v2\n  v4 = iconst.i64 0\n  jump block1(v4)\nblock1(v5: i64):\n  v6 = trunc.{ty} v0\n  {other}\n  v7 = band {l}, {r}\n  v8 = iconst.{ty} 0\n  v9 = icmp ne v1, v4\n  v10 = select v9, v7, v8\n  v11 = uext.i64 v10\n  v12 = iconst.i64 1\n  v13 = iadd v5, v12\n  v14 = iconst.i64 3\n  v15 = icmp ult v13, v14\n  brif v15, block1(v13), block2\nblock2:\n  return v11\n}}"));
                    let model = |x: u64| (if shl { x << 1 } else { !x }) & tmask & 5;
                    jit_run(&w, [0, 1, 2, 0x8002, 0xffff, 0x1_0002, u64::MAX].iter().flat_map(|&x| [([x, 1, 0, 0], model(x)), ([x, 0, 0, 0], 0)]));
                }
            }
        }

        // Far >32 KiB bit test + flag readers + far tbz with fused ccmp
        let chain = || (0..9000).map(|k| format!("  v{} = iadd {}, v3\n", 10 + k, if k == 0 { "v0".into() } else { format!("v{}", 9 + k) })).collect::<String>();
        let w = compile(&format!("func @f(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = iconst.i64 16\n  v2 = band v0, v1\n  brif v2, block2, block1\nblock1:\n  v3 = iconst.i64 3\n{}  return v9009\nblock2:\n  return v2\n}}", chain()));
        assert!(w.len() > 9000 && count(&w, is_cbz) == 0);
        let k = w.iter().position(|&x| is_tbz(x)).unwrap();
        assert_eq!(((w[k] >> 24) & 1, tested_bit(w[k]), branch_target(&w, k)), (0, Some(4), k + 2));
        assert!((k + 9001..w.len()).contains(&branch_target(&w, k + 1)));
        jit_run(&w, [([0x10, 0, 0, 0], 0x10), ([0x3f, 0, 0, 0], 0x10), ([0x2f, 0, 0, 0], 0x2f + 3 * 9000)]);

        let w = compile("func @f(i64, i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = iconst.i64 4\n  v4 = band v0, v3\n  v5 = iconst.i64 0\n  v6 = icmp eq v4, v5\n  v7 = select v6, v1, v2\n  brif v4, block1, block2\nblock1:\n  v8 = iadd v7, v4\n  return v8\nblock2:\n  return v7\n}");
        jit_run(&w, bytes().into_iter().map(|x| ([x, 100, 200, 0], if x & 4 != 0 { 204 } else { 100 })));

        let w = compile(&format!("func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(v0: i64, v1_in: i64, v2_in: i64, v3_in: i64):\n  v1 = iconst.i64 16\n  v2 = band v0, v1\n  brif v2, block_far, block_cmp1\nblock_cmp1:\n  c1 = icmp eq v1_in, v2_in\n  brif c1, block_hit, block_cmp2\nblock_cmp2:\n  c2 = icmp ult v0, v3_in\n  brif c2, block_hit, block_work\nblock_work:\n  v3 = iconst.i64 3\n{}  return v9009\nblock_hit:\n  ret_hit = iconst.i64 777\n  return ret_hit\nblock_far:\n  return v2\n}}", chain()));
        let k = w.iter().position(|&x| is_tbz(x)).unwrap();
        assert_eq!(branch_target(&w, k), k + 2);
        assert!(w.iter().any(|&x| x & 0x3fe0_0c10 == 0x3a40_0000));
        jit_run(&w, [([0x10, 5, 5, 100], 0x10), ([5, 5, 5, 1], 777), ([5, 5, 6, 100], 777), ([0x20, 5, 6, 10], 0x20 + 3 * 9000)]);

        for sz in [12288u32, 12288 + 256, 16384, 32768] {
            let last = sz - 8;
            let w = compile(&format!("func @f(i64, i64, i64, i64) -> i64 export {{\n  ss0 = slot {sz} align 16\nblock0(v0: i64, v1: i64, v2: i64, v3: i64):\n  p = stack_addr ss0\n  store v0, p\n  store v1, p+4096\n  store v2, p+{last}\n  a = load.i64 p\n  b = load.i64 p+4096\n  c = load.i64 p+{last}\n  s1 = iadd a, b\n  s2 = iadd s1, c\n  return s2\n}}"));
            jit_run(&w, [([11, 22, 33, 0], 66), ([100, (-50i64) as u64, 7, 0], 57)]);
        }
    }
}

mod codegen_peepholes {
    use super::*;

    fn is_sxt(w: u32) -> bool { matches!(w & 0x7fff_fc00, 0x1300_1c00 | 0x1300_3c00) || matches!(w & 0xffff_fc00, 0x9340_1c00 | 0x9340_3c00) }
    fn is_ldr_s(w: u32) -> bool { matches!(w & 0xffc0_0000, 0x3980_0000 | 0x39c0_0000 | 0x7980_0000 | 0x79c0_0000 | 0xb980_0000) }
    fn is_madd(w: u32) -> bool { w & 0x7fe0_0000 == 0x1b00_0000 }
    fn is_ldp(w: u32) -> bool { w & 0x3bc0_0000 == 0x2940_0000 }
    fn is_stp(w: u32) -> bool { w & 0x3bc0_0000 == 0x2900_0000 }

    #[test]
    fn narrow_ext_sign_branch_cmp_mul_csinc_and_ubfx_peepholes() {
        let w = compile("func @r(i64) -> i64 export {\nblock0(p: i64):\n  b0 = load.i8 p\n  b1 = load.i8 p+1\n  e0 = uext.i16 b0\n  e1 = uext.i16 b1\n  c8 = iconst.i16 8\n  hi = ishl e1, c8\n  v = bor e0, hi\n  res = uext.i64 v\n  return res\n}");
        assert_eq!((count(&w, is_uxth), count(&w, is_uxtb)), (0, 0));
        let (b1, b2) = ([0x34u8, 0x12], [0xffu8, 0x80]);
        jit_run(&w, [([b1.as_ptr() as u64, 0, 0, 0], 0x1234), ([b2.as_ptr() as u64, 0, 0, 0], 0x80ff)]);

        assert_eq!(count(&compile("func @s(i64, i32) -> i64 export {\nblock0(p: i64, cond: i32):\n  b = load.i8 p\n  z = iconst.i8 0\n  s = select cond, b, z\n  r = uext.i64 s\n  return r\n}"), is_uxtb), 0);
        let w2 = compile("func @u(i8, i8) -> i64 export {\nblock0(a: i8, b: i8):\n  m = umax a, b\n  r = uext.i64 m\n  return r\n}");
        assert!(count(&w2, is_uxtb) <= 2);
        jit_run(&w2, [([0x1205, 0x34f0, 0, 0], 0xf0), ([0x12ff, 0x3401, 0, 0], 0xff)]);

        // Cross-block sext load promotion & mixed sext+uext guard
        let wp = compile("func @f(i64, i32) -> i64 export {\nblock0(p: i64, c: i32):\n  v = load.i8 p\n  brif c, block1, block2\nblock1:\n  s1 = sext.i64 v\n  return s1\nblock2:\n  s2 = sext.i64 v\n  k = iconst.i64 1\n  r = iadd s2, k\n  return r\n}");
        assert!(count(&wp, is_ldr_s) >= 1 && count(&wp, is_sxt) == 0);
        let (neg, pos, byte): (i8, i8, u8) = (-7, 42, 0xfe);
        jit_run(&wp, [([&neg as *const i8 as u64, 1, 0, 0], (-7i64) as u64), ([&neg as *const i8 as u64, 0, 0, 0], (-6i64) as u64), ([&pos as *const i8 as u64, 1, 0, 0], 42)]);
        let wm = compile("func @f(i64, i32) -> i64 export {\nblock0(p: i64, c: i32):\n  v = load.i8 p\n  brif c, block1, block2\nblock1:\n  s = sext.i64 v\n  return s\nblock2:\n  u = uext.i64 v\n  return u\n}");
        jit_run(&wm, [([&byte as *const u8 as u64, 1, 0, 0], (-2i64) as u64), ([&byte as *const u8 as u64, 0, 0, 0], 0xfe)]);

        // Narrow & sext sign branches -> tbz/tbnz
        let wn = compile("func @f(i8) -> i64 export {\nblock0(x: i8):\n  z = iconst.i8 0\n  neg = icmp slt x, z\n  brif neg, block1, block2\nblock1:\n  r1 = iconst.i64 11\n  return r1\nblock2:\n  r2 = iconst.i64 22\n  return r2\n}");
        assert!(count(&wn, is_tbz) >= 1 && count(&wn, is_sxt) == 0);
        jit_run(&wn, [([0x0080, 0, 0, 0], 11), ([0xff7f, 0, 0, 0], 22)]);
        let ws = compile("func @f(i16) -> i64 export {\nblock0(x: i16):\n  s = sext.i64 x\n  z = iconst.i64 0\n  neg = icmp slt s, z\n  brif neg, block1, block2\nblock1:\n  r1 = iconst.i64 1\n  return r1\nblock2:\n  r2 = iconst.i64 0\n  return r2\n}");
        assert!(count(&ws, is_tbz) >= 1 && count(&ws, is_sxt) == 0);
        jit_run(&ws, [([0x8000, 0, 0, 0], 1), ([0x7fff, 0, 0, 0], 0)]);

        // xor == 0 -> cmp; cmp swaps for uxtb and shifted lhs
        let wx = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  x = bxor a, b\n  z = iconst.i64 0\n  eq = icmp eq x, z\n  brif eq, block1, block2\nblock1:\n  r1 = iconst.i64 7\n  return r1\nblock2:\n  r2 = iconst.i64 9\n  return r2\n}");
        assert_eq!(count(&wx, |w| w & 0x7f20_0000 == 0x4a00_0000), 0);
        jit_run(&wx, [([123, 123, 0, 0], 7), ([123, 124, 0, 0], 9)]);

        let wc = compile("func @f(i8, i64) -> i64 export {\nblock0(dirty: i8, p: i64):\n  clean = load.i8 p\n  lt = icmp ult dirty, clean\n  r = uext.i64 lt\n  return r\n}");
        assert!(count(&wc, is_uxtb) == 0 && count(&wc, |w| w & 0xffe0_fc1f == 0x6b20_001f) >= 1);
        let b10 = 10u8;
        jit_run(&wc, [([0xff05, &b10 as *const u8 as u64, 0, 0], 1), ([0xff0a, &b10 as *const u8 as u64, 0, 0], 0), ([0xff14, &b10 as *const u8 as u64, 0, 0], 0)]);
        let wsh = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  k = iconst.i64 3\n  s = ishl x, k\n  lt = icmp ult s, y\n  r = uext.i64 lt\n  return r\n}");
        assert!(count(&wsh, |w| w & 0x7f20_001f == 0x6b00_001f && (w >> 10) & 63 != 0) >= 1);
        jit_run(&wsh, [([2, 17, 0, 0], 1), ([2, 16, 0, 0], 0), ([3, 16, 0, 0], 0)]);

        // Constant mul strength reduction, csinc, multi-use ubfx+tbnz, swapped range check
        let wm24 = compile("func @f(i64, i64) -> i64 export {\nblock0(base: i64, idx: i64):\n  c = iconst.i64 24\n  p = imul idx, c\n  r = iadd base, p\n  return r\n}");
        assert_eq!(count(&wm24, is_madd), 0);
        jit_run(&wm24, [([1000, 7, 0, 0], 1168), ([1000, (-3i64) as u64, 0, 0], 1000u64.wrapping_add((-72i64) as u64))]);
        let wm14 = compile("func @f(i64, i64) -> i64 export {\nblock0(base: i64, idx: i64):\n  c = iconst.i64 14\n  p = imul idx, c\n  r = isub base, p\n  return r\n}");
        assert_eq!(count(&wm14, is_madd), 0);
        jit_run(&wm14, [([1000, 9, 0, 0], 874)]);

        let wci = compile("func @f(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  c = icmp eq a, b\n  e = uext.i64 c\n  k = iconst.i64 3\n  s = ishl e, k\n  one = iconst.i64 1\n  r = bor s, one\n  return r\n}");
        assert!(count(&wci, |w| w & 0x7fe0_0c00 == 0x1a80_0400) >= 1);
        jit_run(&wci, [([5, 5, 0, 0], 9), ([5, 6, 0, 0], 1)]);

        let wb = compile("func @f(i64, i64) -> i64 export {\nblock0(x: i64, dst: i64):\n  m = iconst.i64 256\n  a = band x, m\n  z = iconst.i64 0\n  flag = icmp ne a, z\n  store.i8 flag, dst\n  brif flag, block1, block2\nblock1:\n  r1 = iconst.i64 100\n  return r1\nblock2:\n  r2 = iconst.i64 200\n  return r2\n}");
        assert!(count(&wb, |w| w & 0x7f80_0000 == 0x5300_0000 && ((w >> 16) & 63) == ((w >> 10) & 63)) >= 1 && count(&wb, is_tbz) >= 1);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let mut out = 99u8;
            let j = Jit::new(&wb);
            assert_eq!((j.call([0x100, &mut out as *mut u8 as u64, 0, 0]), out), (100, 1));
            assert_eq!((j.call([0x2ff, &mut out as *mut u8 as u64, 0, 0]), out), (200, 0));
        }

        let wr = compile("func @f(i64) -> i64 export {\nblock0(p: i64):\n  ch = load.i8 p\n  c48 = iconst.i8 48\n  d = isub ch, c48\n  c9 = iconst.i8 9\n  ok = icmp uge c9, d\n  brif ok, block1, block2\nblock1:\n  r = uext.i64 d\n  return r\nblock2:\n  neg = iconst.i64 -1\n  return neg\n}");
        assert_eq!(count(&wr, is_uxtb), 0);
        let chs = [b'0', b'7', b'9', b'/', b':'];
        jit_run(&wr, [(0, 0), (1, 7), (2, 9), (3, u64::MAX), (4, u64::MAX)].map(|(i, e)| ([&chs[i] as *const u8 as u64, 0, 0, 0], e)));
    }

    #[test]
    fn pairing_cold_sinking_fp_countdown_and_madd_shift() {
        let w = compile("func @c(i64, i64) export {\nblock0(s: i64, d: i64):\n  a = load.i64 s\n  b = load.i64 s+8\n  store.i64 a, d\n  store.i64 b, d+8\n  return\n}");
        assert!(count(&w, is_ldp) >= 1 && count(&w, is_stp) >= 1);
        let wv = compile("func @c(i64, i64) export {\nblock0(s: i64, d: i64):\n  a = load.i64 volatile s\n  b = load.i64 volatile s+8\n  store.i64 volatile a, d\n  store.i64 volatile b, d+8\n  return\n}");
        assert_eq!((count(&wv, is_ldp), count(&wv, is_stp)), (0, 0));
        assert_eq!(count(&compile("func @c(i64, i64) -> i64 export {\nblock0(p: i64, v: i64):\n  store.i64 v, p\n  a = load.i64 p\n  b = load.i64 p+8\n  r = iadd a, b\n  return r\n}"), is_ldp), 0);
        assert!(count(&compile("func @c(i64, i64) export {\nblock0(s: i64, d: i64):\n  a = load.v128 s\n  b = load.v128 s+16\n  store.v128 a, d\n  store.v128 b, d+16\n  return\n}"), |w| w & 0xffc0_0000 == 0xad40_0000) >= 1);
        assert!(count(&compile("func @c(i64) -> f64 export {\nblock0(p: i64):\n  a = load.f64 p\n  b = load.f64 p+8\n  r = fadd a, b\n  return r\n}"), is_ldp) >= 1);
        let wc = compile("func @c(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  c = icmp eq a, b\n  z = iconst.i64 0\n  one = iconst.i64 1\n  r = select c, z, one\n  return r\n}");
        jit_run(&wc, [([42, 42, 0, 0], 0), ([42, 43, 0, 0], 1)]);
        assert_eq!(count(&compile("decl @__forge_a64_asm_b9000000_dn(i32, i64) import\ndecl @__forge_a64_asm_b9000400_dn(i32, i64) import\nfunc @mmio(i64, i32, i32, i64) -> i64 export {\nblock0(p: i64, a: i32, b: i32, c: i64):\n  call @__forge_a64_asm_b9000000_dn(a, p)\n  call @__forge_a64_asm_b9000400_dn(b, p)\n  brif c, block1, block2\nblock1:\n  k = iconst.i64 7\n  return k\nblock2:\n  z = iconst.i64 9\n  return z\n}"), is_stp), 0);

        let cold_ir = "data @cold_msg local rodata align 8 zero 16\ndecl @cold_sink(i64, i64) import cold\nfunc @loop(i64, i64) -> i64 export {\nblock0(ctx: i64, n: i64):\n  off = iconst.i64 72\n  fld = iadd ctx, off\n  nn = nonnull.i64 fld\n  msg = symbol_addr @cold_msg\n  z = iconst.i64 0\n  jump block1(z, z)\nblock1(i: i64, acc: i64):\n  done = icmp uge i, n\n  brif done, block3, block2\nblock2:\n  v = load.i64 ctx\n  acc2 = iadd acc, v\n  bad = icmp eq v, z\n  brif bad, block4, block5\nblock5:\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, acc2)\nblock4: cold\n  call @cold_sink(nn, msg)\n  return acc2\nblock3:\n  return acc\n}";
        let big_sym = "data @big local rodata align 8 zero 64\ndecl @cold_use(i64) import cold\nfunc @f(i32) -> i64 export {\nblock0(c: i32):\n  p = symbol_addr @big+2097152\n  brif c, block1, block2\nblock1: cold\n  call @cold_use(p)\n  z = iconst.i64 1\n  return z\nblock2:\n  z2 = iconst.i64 0\n  return z2\n}";
        for triple in TARGETS {
            let w = compile_triple(triple, cold_ir);
            let pos = w.iter().position(|&x| x & 0xffc0_0000 == 0x9100_0000 && (x >> 10) & 0xfff == 72).unwrap();
            assert!(pos > w.len() / 2, "{triple}");
            assert!(!compile_triple(triple, big_sym).is_empty());
        }

        let w = compile("func @count(i64) -> i64 export {\nblock0(n: i64):\n  z = iconst.i64 0\n  jump block1(n, z)\nblock1(rem: i64, acc: i64):\n  c = icmp ne rem, z\n  brif c, block2, block3\nblock2:\n  one = iconst.i64 1\n  na = iadd acc, rem\n  nr = isub rem, one\n  jump block1(nr, na)\nblock3:\n  return acc\n}");
        assert_eq!((count(&w, |x| x & 0x7f80_0000 == 0x7100_0000 && (x >> 10) & 0xfff == 1 && x & 31 == (x >> 5) & 31), count(&w, |x| is_bcond(x) && x & 15 == 1), count(&w, |x| x & 0x7f00_0000 == 0x3500_0000)), (1, 1, 0));
        jit_run(&w, [0u64, 1, 2, 5, 50].map(|n| ([n, 0, 0, 0], n * (n + 1) / 2)));

        let w = compile("func @f(i64, i64, i64, i64) -> i64 export {\nblock0(acc: i64, a: i64, b: i64, x: i64):\n  p = imul a, b\n  k = iconst.i64 11\n  s = ushr x, k\n  t = iadd p, s\n  r = iadd acc, t\n  return r\n}");
        assert!(count(&w, is_madd) >= 1);
        jit_run(&w, [(0u64, 0, 0, 0), (1, 2, 3, 1 << 11), (u64::MAX, 3, 5, u64::MAX), (0x1234_5678, u64::MAX, u64::MAX, 0xdead_beef_cafe_babe)].map(|(acc, a, b, x)| ([acc, a, b, x], acc.wrapping_add(a.wrapping_mul(b)).wrapping_add(x >> 11))));
    }
}

mod aarch64_polish {
    use super::*;

    fn is_mul(w: u32) -> bool { w & 0x7fe0_8000 == 0x1b00_0000 }
    fn is_umull(w: u32) -> bool { w & 0xffe0_fc00 == 0x9ba0_7c00 }
    fn is_smull(w: u32) -> bool { w & 0xffe0_fc00 == 0x9b20_7c00 }
    fn is_mov_x16(w: u32) -> bool { w & 0xffe0_ffff == 0xaa00_03f0 }

    #[test]
    fn small_const_mul_widening_mull_and_bfi_coalescing() {
        let in64 = [0u64, 1, 2, 7, 0x1234_5678_9abc_def0, i64::MAX as u64, i64::MIN as u64, u64::MAX, u64::MAX - 5];
        for c in [3i64, 5, 6, 7, 9, 10, 12, 15, 24, 25, 27, 40, 45, -3, -7, -15] {
            let w = compile(&format!("func @f(i64) -> i64 export {{\nblock0(x: i64):\n  k = iconst.i64 {c}\n  r = imul x, k\n  return r\n}}"));
            assert_eq!(count(&w, is_mul), 0, "i64 * {c}");
            jit_run(&w, in64.map(|x| ([x, 0, 0, 0], x.wrapping_mul(c as u64))));
        }
        let in32 = [0u32, 1, 2, 7, 0x1234_5678, i32::MAX as u32, i32::MIN as u32, u32::MAX];
        for c in [3i32, 5, 6, 7, 9, 10, 12, 15, 24, 25, 40, -3, -7] {
            let w = compile(&format!("func @f(i32) -> i32 export {{\nblock0(x: i32):\n  k = iconst.i32 {c}\n  r = imul x, k\n  return r\n}}"));
            assert_eq!(count(&w, is_mul), 0, "i32 * {c}");
            jit_run(&w, in32.map(|x| ([0xdead_beef_0000_0000 | x as u64, 0, 0, 0], x.wrapping_mul(c as u32) as u64)));
        }
        let w1 = compile("func @f(i32) -> i64 export {\nblock0(x: i32):\n  k = iconst.i32 1\n  r = imul x, k\n  z = uext.i64 r\n  return z\n}");
        assert_eq!(count(&w1, is_mul), 0);
        jit_run(&w1, in32.map(|x| ([0xdead_beef_0000_0000 | x as u64, 0, 0, 0], x as u64)));

        // umull / smull
        let vu = [0u32, 1, 2, 0x7fff_ffff, 0x8000_0000, u32::MAX];
        let wu = compile("func @f(i32, i32) -> i64 export {\nblock0(a: i32, b: i32):\n  ae = uext.i64 a\n  be = uext.i64 b\n  r = imul ae, be\n  return r\n}");
        assert_eq!((count(&wu, is_umull), count(&wu, is_mul)), (1, 0));
        jit_run(&wu, vu.into_iter().flat_map(|a| vu.map(move |b| ([0xface_b00c_0000_0000 | a as u64, 0xdead_beef_0000_0000 | b as u64, 0, 0], a as u64 * b as u64))));
        let wsq = compile("func @f(i32) -> i64 export {\nblock0(a: i32):\n  ae = uext.i64 a\n  r = imul ae, ae\n  return r\n}");
        assert_eq!(count(&wsq, is_umull), 1);
        jit_run(&wsq, vu.map(|a| ([0xbeef_cafe_0000_0000 | a as u64, 0, 0, 0], a as u64 * a as u64)));
        let wuc = compile("func @f(i32) -> i64 export {\nblock0(a: i32):\n  ae = uext.i64 a\n  k = iconst.i64 2654435761\n  r = imul ae, k\n  return r\n}");
        assert_eq!(count(&wuc, is_umull), 1);
        jit_run(&wuc, vu.map(|a| ([0x1122_3344_0000_0000 | a as u64, 0, 0, 0], a as u64 * 2_654_435_761)));
        let vs = [i32::MIN, -1000, -1, 0, 1, 1000, i32::MAX];
        let ws = compile("func @f(i32, i32) -> i64 export {\nblock0(a: i32, b: i32):\n  ae = sext.i64 a\n  be = sext.i64 b\n  r = imul ae, be\n  return r\n}");
        assert_eq!((count(&ws, is_smull), count(&ws, is_mul)), (1, 0));
        jit_run(&ws, vs.into_iter().flat_map(|a| vs.map(move |b| ([0x5555_aaaa_0000_0000 | a as u32 as u64, 0xaaaa_5555_0000_0000 | b as u32 as u64, 0, 0], (a as i64 * b as i64) as u64))));

        // bfi coalescing & 2-insn fallback
        let wc = compile("func @f(i64, i64) -> i64 export {\nblock0(c: i64, r: i64):\n  k31 = iconst.i64 31\n  k5 = iconst.i64 5\n  lo = band c, k31\n  hi = ishl r, k5\n  out = bor lo, hi\n  return out\n}");
        assert_eq!((count(&wc, |w| w & 0x7f80_0000 == 0x3300_0000), wc.len()), (1, 2));
        let wsw = compile("func @f(i64, i64) -> i64 export {\nblock0(r: i64, c: i64):\n  k31 = iconst.i64 31\n  k5 = iconst.i64 5\n  lo = band c, k31\n  hi = ishl r, k5\n  out = bor lo, hi\n  return out\n}");
        assert_eq!((count(&wsw, is_mov_x16), wsw.len()), (0, 3));
        jit_run(&wsw, [(0u64, 0u64), (1, 31), (0x1234, 0xabcd), (u64::MAX, u64::MAX)].map(|(r, c)| ([r, c, 0, 0], (c & 31) | (r << 5))));
        let wl = compile("func @f(i64, i64) -> i64 export {\nblock0(r: i64, c: i64):\n  k31 = iconst.i64 31\n  k5 = iconst.i64 5\n  lo = band c, k31\n  hi = ishl r, k5\n  packed = bor lo, hi\n  cr = ushr r, k5\n  cc = ushr c, k5\n  meta = iadd cr, cc\n  out = bxor packed, meta\n  return out\n}");
        assert_eq!(count(&wl, is_mov_x16), 0);
        let vs64 = [0u64, 1, 31, 32, 0x1234, u64::MAX];
        jit_run(&wl, vs64.into_iter().flat_map(|r| vs64.map(move |c| ([r, c, 0, 0], ((c & 31) | (r << 5)) ^ (r >> 5).wrapping_add(c >> 5)))));
    }

    #[test]
    fn hot_loop_hoists_stack_addr_wyrand_and_stride2_uzp_zip() {
        let ir = format!("decl @panic_cold(i64) import noreturn cold\nfunc @f(i64, i64) -> i64 export {{\n  ss0 = slot 64 align 8\nblock0(n: i64, seed: i64):\n  arr = stack_addr ss0\n  z = iconst.i64 0\n  k7 = iconst.i64 7\n  store z, arr+0\n  store z, arr+8\n  store z, arr+16\n  store z, arr+24\n  store z, arr+32\n  store z, arr+40\n  store z, arr+48\n  store z, arr+56\n  jump block1(z, seed, z)\nblock1(i: i64, rng: i64, acc: i64):\n  cond = icmp ult i, n\n  brif cond, block2, block4(acc)\nblock2:\n  ok = icmp ult i, n\n  brif ok, block3, block5\nblock3:\n  k_wy1 = iconst.i64 {}\n  k_wy2 = iconst.i64 {}\n  nrng = iadd rng, k_wy1\n  t = bxor nrng, k_wy2\n  idx = band nrng, k7\n  k3 = iconst.i64 3\n  off = ishl idx, k3\n  p = iadd arr, off\n  old = load.i64 p\n  nv = iadd old, t\n  store nv, p\n  idx2 = band t, k7\n  off2 = ishl idx2, k3\n  p2 = iadd arr, off2\n  v2 = load.i64 p2\n  nacc = iadd acc, v2\n  k1 = iconst.i64 1\n  ni = iadd i, k1\n  jump block1(ni, nrng, nacc)\nblock5: cold\n  call @panic_cold(i)\n  trap\nblock4(res: i64):\n  return res\n}}", 0xa076_1d64_78bd_642fu64 as i64, 0xe703_7ed1_a0b4_28dbu64 as i64);
        let w = compile_allow_relocs(&ir);
        let (end, start) = w.iter().enumerate().find_map(|(idx, &ins)| {
            let imm = if is_b(ins) { ((ins & 0x03ff_ffff) as i32) << 6 >> 6 }
                else if is_bcond(ins) || is_cbz(ins) { (((ins >> 5) & 0x7ffff) as i32) << 13 >> 13 }
                else { return None };
            (imm < 0).then_some((idx, (idx as isize + imm as isize) as usize))
        }).unwrap();
        let body = &w[start..=end];
        assert_eq!(count(body, |x| x & 0xff80_03e0 == 0x9100_03e0 && (x & 31) != 31), 0);
        assert_eq!(count(body, |x| x & 0xff00_0000 == 0x5800_0000), 0);
        let model = |n: u64, mut rng: u64| {
            let (mut arr, mut acc) = ([0u64; 8], 0u64);
            for _ in 0..n {
                rng = rng.wrapping_add(0xa076_1d64_78bd_642f);
                let t = rng ^ 0xe703_7ed1_a0b4_28db;
                arr[(rng & 7) as usize] = arr[(rng & 7) as usize].wrapping_add(t);
                acc = acc.wrapping_add(arr[(t & 7) as usize]);
            }
            acc
        };
        jit_run(&w, [(0, 42), (1, 42), (5, 12345), (32, 0x9e37_79b9)].map(|(n, s)| ([n, s, 0, 0], model(n, s))));

        // Stride-2 interleaved f32 -> uzp1/uzp2 + zip1/zip2
        let w = compile("func @f(i64, i64, i64, i64) -> i64 export {\nblock0(x_p: i64, cos_p: i64, sin_p: i64, out_p: i64):\n  raw0 = load.v128 x_p\n  raw1 = load.v128 x_p+16\n  x0 = shuffle raw0, raw1, [0,1,2,3,8,9,10,11,16,17,18,19,24,25,26,27]\n  x1 = shuffle raw0, raw1, [4,5,6,7,12,13,14,15,20,21,22,23,28,29,30,31]\n  c = load.v128 cos_p\n  s = load.v128 sin_p\n  t0 = vfmul.f32x4 c, x0\n  t1 = vfmul.f32x4 s, x1\n  r0 = vfsub.f32x4 t0, t1\n  t2 = vfmul.f32x4 s, x0\n  t3 = vfmul.f32x4 c, x1\n  r1 = vfadd.f32x4 t2, t3\n  lo = shuffle r0, r1, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]\n  hi = shuffle r0, r1, [8,9,10,11,24,25,26,27,12,13,14,15,28,29,30,31]\n  store lo, out_p\n  store hi, out_p+16\n  z = iconst.i64 0\n  return z\n}");
        for opc in [0b001u32, 0b101, 0b011, 0b111] { assert_eq!(count(&w, |i| i & 0xffe0_fc00 == (0x4e80_0800 | (opc << 12))), 1); }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let (x, cos, sin, mut out) = ([-0.0f32, f32::from_bits(1), 1.5, -2.25, 3.0, 4.0, -5.5, 6.25], [1.0f32, 0.0, 0.6, -0.8], [0.0f32, 1.0, 0.8, 0.6], [0.0f32; 8]);
            assert_eq!(Jit::new(&w).call([x.as_ptr() as u64, cos.as_ptr() as u64, sin.as_ptr() as u64, out.as_mut_ptr() as u64]), 0);
            for i in 0..4 {
                assert_eq!(out[2 * i].to_bits(), (cos[i] * x[2 * i] - sin[i] * x[2 * i + 1]).to_bits());
                assert_eq!(out[2 * i + 1].to_bits(), (sin[i] * x[2 * i] + cos[i] * x[2 * i + 1]).to_bits());
            }
        }
    }
}

mod edge_csel {
    use super::*;
    use forge_aarch64::inst::*;
    use forge_aarch64::regs::xr;

    fn csel_w(d: u32, n: u32, m: u32, c: Cond) -> u32 { 0x9a80_0000 | m << 16 | (c as u32) << 12 | n << 5 | d }
    const MOV_X2_X3: u32 = 0xaa03_03e2;

    fn triangle(c: Cond, on_taken: bool, j: &[MInst], e: &[MInst]) -> Vec<u32> {
        let mut ev = e.to_vec();
        ev.push(jump(2));
        emit(&[&[cmp(0, 1), if on_taken { br(c, 3, 1) } else { br(c, 1, 3) }], &[jump(2)], j, &ev])
    }

    #[test]
    fn edge_moves_convert_to_csel_and_preserve_flags_and_guards() {
        for c in CONDS {
            let w = triangle(c, true, &[add(0, 0, 2), RET], &[mov(2, 3)]);
            assert_eq!((&w[..2], count(&w, |x| is_b(x) || is_bcond(x))), (&[0xeb01_001f, csel_w(2, 3, 2, c)][..], 0));
            jit_check_inputs(&w, |[a, b, x, d]| a.wrapping_add(if holds(c, a, b) { d } else { x }));
            let w = triangle(c, false, &[add(0, 0, 2), RET], &[mov(2, 3)]);
            assert_eq!((&w[..2], count(&w, |x| is_b(x) || is_bcond(x))), (&[0xeb01_001f, csel_w(2, 3, 2, c.invert())][..], 0));
            jit_check_inputs(&w, |[a, b, x, d]| a.wrapping_add(if holds(c, a, b) { x } else { d }));

            let w = emit(&[&[cmp(0, 1), br(c, 3, 1)], &[add(0, 0, 2), RET], &[add(0, 2, 2), RET], &[mov(2, 3), jump(2)]]);
            assert!(w[..2] == [0xeb01_001f, csel_w(2, 3, 2, c)] && is_bcond(w[2]) && count(&w, is_b) == 0 && !w.contains(&MOV_X2_X3));
            jit_check_inputs(&w, |[a, b, x, d]| if holds(c, a, b) { d.wrapping_add(d) } else { a.wrapping_add(x) });

            for c2 in [Cond::Eq, Cond::Lo, Cond::Ge, Cond::Vs] {
                let w = emit(&[&[cmp(0, 1), br(c, 3, 1)], &[jump(2)], &[br(c2, 4, 5)], &[mov(2, 3), jump(2)], &[add(0, 0, 2), RET], &[add(0, 2, 1), RET]]);
                assert_eq!(w[1], csel_w(2, 3, 2, c));
                jit_check_inputs(&w, |[a, b, x, d]| { let x2 = if holds(c, a, b) { d } else { x }; if holds(c2, a, b) { a.wrapping_add(x2) } else { x2.wrapping_add(b) } });
            }

            let w = emit(&[&[mov(4, 1), cmp(0, 1), br(c, 1, 2)], &[mov(2, 3), jump(3)], &[mov(4, 2), jump(3)], &[add(0, 2, 4), RET]]);
            assert_eq!((count(&w, is_csel), count(&w, |x| is_b(x) || is_bcond(x))), (2, 0));
            jit_check_inputs(&w, |[a, b, x, d]| if holds(c, a, b) { d.wrapping_add(b) } else { x.wrapping_add(x) });
        }
        for c in [Cond::Eq, Cond::Hi, Cond::Lt] {
            let w = triangle(c, true, &[add(0, 2, 1), RET], &[mov(2, 3), mov(1, 0)]);
            assert_eq!((count(&w, is_csel), count(&w, |x| is_b(x) || is_bcond(x))), (2, 0));
            jit_check_inputs(&w, |[a, b, x, d]| if holds(c, a, b) { d.wrapping_add(a) } else { x.wrapping_add(b) });
        }
        // cbz/tbz keep edge block; cmp with zero stays cmp before csel; raw keeps live reg
        for (kind, take) in [(CondBrKind::Zero(xr(1), Size::X), (|b: u64| b == 0) as fn(u64) -> bool), (CondBrKind::TestBit(xr(1), 1, false), |b| b & 2 == 0)] {
            let w = emit(&[&[MInst::CondBr { kind, taken: 3, not_taken: 1 }], &[jump(2)], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
            assert!(w.contains(&MOV_X2_X3) && count(&w, is_csel) == 0);
            jit_check_inputs(&w, |[a, b, x, d]| a.wrapping_add(if take(b) { d } else { x }));
        }
        for c in [Cond::Eq, Cond::Ne, Cond::Lt, Cond::Ge] {
            let w = emit(&[&[MInst::LoadConst { sz: Size::X, rd: xr(1), value: 0 }, cmp(0, 1), br(c, 3, 1)], &[jump(2)], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
            assert!(w.contains(&csel_w(2, 3, 2, c)) && count(&w, |x| is_cbz(x) || is_tbz(x)) == 0);
            jit_check_inputs(&w, |[a, _, x, d]| a.wrapping_add(if holds(c, a, 0) { d } else { x }));
        }
        let w = emit(&[&[cmp(0, 1), br(Cond::Eq, 3, 1)], &[raw(0x9100_0440), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
        assert!(w.contains(&csel_w(2, 3, 2, Cond::Eq)));
        jit_check_inputs(&w, |[a, b, x, d]| if a == b { a.wrapping_add(d) } else { x.wrapping_add(1) });
    }

    #[test]
    fn ir_constants_stack_addrs_and_temp_liveness() {
        for (k, words) in [(0i64, 4), (1, 4), (-1, 4), (1234, 5), (-7777, 5), (0x1234_5678, 6)] {
            let w = compile(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64, v2: i64):\n  v3 = icmp slt v0, v1\n  brif v3, block1, block2(v2)\nblock1:\n  v4 = iconst.i64 {k}\n  jump block2(v4)\nblock2(v5: i64):\n  v6 = iadd v5, v0\n  return v6\n}}"));
            assert_eq!((count(&w, is_csel), count(&w, |x| is_b(x) || is_bcond(x)), w.len()), (1, 0, words));
            jit_check_inputs(&w, |[a, b, c, _]| if (a as i64) < (b as i64) { k as u64 } else { c }.wrapping_add(a));
        }
        let w = compile("func @f(i64, i64, i32) -> i64 export {\nblock0(v0: i64, v1: i64, v2: i32):\n  v3 = icmp ult v0, v1\n  brif v3, block1, block2(v2)\nblock1:\n  v4 = iconst.i32 -1\n  jump block2(v4)\nblock2(v5: i32):\n  v6 = uext.i64 v5\n  return v6\n}");
        jit_check_inputs(&w, |[a, b, c, _]| if a < b { 0xffff_ffff } else { c & 0xffff_ffff });

        let slot = |at: u64| compile(&format!("func @f(i64, i64, i64) -> i64 export {{\n  ss0 = slot {} align 8\nblock0(v0: i64, v1: i64, v2: i64):\n  v8 = stack_addr ss0+{at}\n  store v0, v8\n  v9 = stack_addr ss0+{}\n  store v1, v9\n  v3 = icmp slt v0, v1\n  brif v3, block2(v8), block2(v9)\nblock2(v5: i64):\n  v6 = load.i64 v5\n  return v6\n}}", at + 16, at + 8));
        let w = slot(0);
        assert_eq!((count(&w, is_csel), count(&w, |x| is_b(x) || is_bcond(x))), (1, 0));
        jit_check_inputs(&w, |[a, b, _, _]| if (a as i64) < (b as i64) { a } else { b });
        let w = slot(1 << 24);
        assert_eq!((count(&w, is_csel), count(&w, is_b)), (0, 1));

        let w = compile("func @f(i64, i64, i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64, v2: i64, v3: i64):\n  v20 = icmp ult v3, v2\n  brif v20, block5, block1\nblock5:\n  v21 = icmp ult v0, v3\n  v30 = iadd v0, v3\n  brif v21, block3(v30, v2), block4(v1)\nblock1:\n  v4 = icmp eq v0, v1\n  brif v4, block2, block6\nblock2:\n  jump block3(v3, v0)\nblock6:\n  v7 = iconst.i64 1234\n  jump block4(v7)\nblock3(v8: i64, v9: i64):\n  v10 = iadd v8, v9\n  v11 = iadd v10, v1\n  return v11\nblock4(v12: i64):\n  v13 = iadd v2, v12\n  return v13\n}");
        assert_eq!(count(&w, is_csel), 3);
        jit_check_inputs(&w, |[a, b, c, d]| match (d < c, a == b, a < d) {
            (true, _, true) => a.wrapping_add(d).wrapping_add(c).wrapping_add(b),
            (true, _, false) => c.wrapping_add(b),
            (false, true, _) => d.wrapping_add(a).wrapping_add(b),
            (false, false, _) => c.wrapping_add(1234),
        });
    }
}

mod ccmp_guard {
    use super::*;
    use forge_aarch64::encode::enc_mov_to_fpu;
    use forge_aarch64::inst::*;
    use forge_aarch64::regs::{vr, xr};

    fn other(far: bool) -> Vec<MInst> {
        let mut v = vec![add_imm(5, 5, 1); if far { 64 } else { 0 }];
        v.extend([add_imm(0, 0, 50), RET]);
        v
    }

    fn rotated_blocks(entry: u32, far: bool, c1: Cond, c2: Cond, guard: &[MInst], exit: &[MInst]) -> Vec<u32> {
        let (mut g, mut out, mut away) = (guard.to_vec(), exit.to_vec(), other(far));
        g.push(br(c2, 6, 7));
        out.push(RET);
        if entry != 4 { *away.last_mut().unwrap() = jump(entry); }
        let e2g = entry == 2;
        let split: &[MInst] = if e2g { &[jump(2)] } else { &[RET] };
        emit(&[
            &[MInst::CondBr { kind: CondBrKind::Zero(xr(3), Size::X), taken: 4, not_taken: 1 }], &[jump(3)], &g,
            &[add_imm(0, 0, 1), cmp(0, 2), br(c1, if e2g { 9 } else { 2 }, 8)], &away, &out, &[jump(5)], &[jump(3)], &[jump(5)], split,
        ])
    }

    fn adjacent_blocks(far: bool, c1: Cond, c2: Cond, guard: &[MInst], exit: &[MInst]) -> Vec<u32> {
        let (mut g, mut out) = (guard.to_vec(), exit.to_vec());
        g.push(br(c2, 7, 8));
        out.push(RET);
        emit(&[
            &[MInst::CondBr { kind: CondBrKind::Zero(xr(3), Size::X), taken: 4, not_taken: 1 }], &[jump(2)],
            &[add_imm(0, 0, 1), cmp(0, 2), br(c1, 6, 3)], &g, &other(far), &out, &[jump(5)], &[jump(2)], &[jump(5)],
        ])
    }

    fn loop_model(rot: bool, c1: Cond, c2: Cond, rhs: Option<u64>, [mut i, n, k, t]: [u64; 4], seen: &mut [bool; 4]) -> Option<u64> {
        if t == 0 { return Some(i.wrapping_add(50)); }
        for _ in 0..64 {
            i = i.wrapping_add(1);
            let (a, b) = (holds(c1, i, k), holds(c2, i, rhs.unwrap_or(n)));
            seen[usize::from(a) + 2 * usize::from(b)] = true;
            if if rot { !a || b } else { a || !b } { return Some(i.wrapping_add(100)); }
        }
        None
    }

    fn two_branches(tj: bool, c2: Cond, exit: &[MInst]) -> Vec<u32> {
        let mut out = exit.to_vec();
        out.push(RET);
        let alt = [add_imm(0, 0, 100), RET];
        let (x, l) = if tj { (3, 3) } else { (2, 3) };
        emit(&[&[cmp(0, 2), br(Cond::Hs, 4, 1)], &[cmp(0, 1), br(c2, 5, 6)], if tj { &alt } else { &out }, if tj { &out } else { &alt }, &[jump(x)], &[jump(l)], &[jump(2)]])
    }

    #[test]
    fn rotated_and_adjacent_guards_fuse_for_all_condition_pairs() {
        for rot in [true, false] {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let (mut seen, mut runs) = ([false; 4], 0usize);
            for (far, rhs) in [(false, None), (false, Some(7)), (true, None), (true, Some(7))] {
                let guard = rhs.map_or_else(|| cmp(0, 1), |k| cmp_imm(0, k as u16));
                for c1 in CONDS {
                    for c2 in CONDS {
                        let w = if rot { rotated_blocks(4, far, c1, c2, &[guard], &[add_imm(0, 0, 100)]) } else { adjacent_blocks(far, c1, c2, &[guard], &[add_imm(0, 0, 100)]) };
                        assert_eq!((count(&w, is_ccmp), count(&w, is_bcond)), (1, 1), "{rot} {c1:?} {c2:?}");
                        let bc = w.iter().position(|&x| is_bcond(x)).unwrap();
                        assert_eq!(far, is_b(w[bc + 1]));
                        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                        {
                            let jit = Jit::new(&w);
                            for args in inputs() {
                                if let Some(want) = loop_model(rot, c1, c2, rhs, args, &mut seen) {
                                    assert_eq!(jit.call(args), want);
                                    runs += 1;
                                }
                            }
                        }
                    }
                }
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            assert!(runs > 100_000 && seen == [true; 4]);
        }
        let w = rotated_blocks(4, false, Cond::Eq, Cond::Eq, &[cmp(1, 0)], &[add_imm(0, 0, 100)]);
        assert_eq!((w[0] & 0xff00_001f, &w[1..5]), (0xb400_0003, &[0x9100_0400, 0xeb02_001f, 0xfa40_0024, 0x54ff_ffa1][..]));
        let _ = loop_model;
    }

    #[test]
    fn unsafe_guards_flag_readers_local_calls_and_fccmp() {
        let exit = [add_imm(0, 0, 100)];
        let ld = MInst::Load { op: LoadOp::X64, rd: xr(9), mem: AMode::RegOff { rn: xr(4), off: 0 } };
        for w in [
            rotated_blocks(2, false, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &exit),
            rotated_blocks(3, false, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &exit),
            rotated_blocks(4, true, Cond::Lo, Cond::Eq, &[ld, cmp(0, 9)], &exit),
            adjacent_blocks(true, Cond::Hs, Cond::Eq, &[ld, cmp(0, 9)], &exit),
            rotated_blocks(4, true, Cond::Lo, Cond::Eq, &[add_imm(1, 1, 1), cmp(0, 1)], &exit),
            adjacent_blocks(true, Cond::Hs, Cond::Eq, &[add_imm(1, 1, 1), cmp(0, 1)], &exit),
        ] { assert_eq!(count(&w, is_ccmp), 0); }

        let cinc = |c| MInst::CSel { op: CselOp::Csinc, sz: Size::X, cond: c, rd: xr(0), rn: xr(0), rm: xr(0) };
        assert_eq!(count(&adjacent_blocks(true, Cond::Hs, Cond::Eq, &[cmp(0, 1)], &[cinc(Cond::Ne)]), is_ccmp), 0);
        for far in [false, true] {
            assert_eq!(count(&rotated_blocks(4, far, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &[cinc(Cond::Ne)]), is_ccmp), 0);
            assert_eq!(count(&rotated_blocks(4, far, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &[cmp(0, 2), cinc(Cond::Ne)]), is_ccmp), 1);
            assert_eq!(count(&adjacent_blocks(far, Cond::Hs, Cond::Eq, &[cmp(0, 1)], &[cmp(0, 2), cinc(Cond::Ne)]), is_ccmp), 1);
        }
        let (near, both) = (two_branches(false, Cond::Eq, &[cinc(Cond::Ne)]), two_branches(true, Cond::Eq, &[cinc(Cond::Hs)]));
        assert_eq!((count(&near, is_ccmp), count(&both, is_ccmp), count(&two_branches(false, Cond::Eq, &[cmp(0, 3), cinc(Cond::Ne)]), is_ccmp)), (0, 0, 1));
        jit_run(&near, [([1, 5, 1, 0], 2)]);
        jit_run(&both, [([1, 5, 1, 0], 1)]);

        // Local bl, blr, and authenticated blraa* prevent fusion
        let loc_exit: Vec<MInst> = [0xaa1e_03e9, 0x9400_0003, 0xaa09_03fe, 0xd65f_03c0, 0x9a9f_17e0].into_iter().map(raw).collect();
        for far in [false, true] {
            assert_eq!(count(&rotated_blocks(4, far, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &loc_exit), is_ccmp), 0);
            assert_eq!(count(&adjacent_blocks(far, Cond::Hs, Cond::Eq, &[cmp(0, 1)], &loc_exit), is_ccmp), 0);
            let blr = [raw(0xd63f_0120)];
            assert_eq!(count(&rotated_blocks(4, far, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &blr), is_ccmp), 0);
            assert_eq!(count(&adjacent_blocks(far, Cond::Hs, Cond::Eq, &[cmp(0, 1)], &blr), is_ccmp), 0);
            assert_eq!(count(&rotated_blocks(4, far, Cond::Lo, Cond::Eq, &[cmp(0, 1)], &[cmp(0, 2), blr[0]]), is_ccmp), 1);
        }
        let w_loc = two_branches(false, Cond::Eq, &loc_exit);
        assert_eq!(count(&w_loc, is_ccmp), 0);
        jit_run(&w_loc, [([1, 5, 1, 0], 1)]);

        for (seq, check_at) in [
            (vec![0xaa1e_03e9, 0x9400_0004, 0x9a9f_17e0, 0xaa09_03fe], 5usize),
            (vec![0xaa1e_03e9, 0x1000_00aa, 0xd63f_0140, 0x9a9f_17e0, 0xaa09_03fe], 6),
            (vec![0xaa1e_03e9, 0x1000_00aa, 0xd63f_095f, 0x9a9f_17e0, 0xaa09_03fe], 6),
            (vec![0xaa1e_03e9, 0x1000_00aa, 0xd63f_0d5f, 0x9a9f_17e0, 0xaa09_03fe], 6),
            (vec![0xaa1e_03e9, 0x1000_00aa, 0xd73f_094b, 0x9a9f_17e0, 0xaa09_03fe], 6),
            (vec![0xaa1e_03e9, 0x1000_00aa, 0xd73f_0d4b, 0x9a9f_17e0, 0xaa09_03fe], 6),
        ] {
            let caller: Vec<MInst> = seq.iter().copied().map(raw).chain([RET]).collect();
            let w = emit(&[&caller, &[cmp(0, 2), br(Cond::Hs, 5, 2)], &[cmp(0, 1), br(Cond::Eq, 6, 7)], &[RET], &[add_imm(0, 0, 100), RET], &[jump(3)], &[jump(4)], &[jump(3)]]);
            assert_eq!((w[check_at], count(&w, is_ccmp)), (0xeb02_001f, 0));
            if seq[2] == 0xd63f_0140 || check_at == 5 { jit_run(&w, [([1, 5, 1, 0], 1)]); }
        }

        // Guarded float compare -> fccmp
        for sz in [FSize::S, FSize::D] {
            let w = emit(&[
                &[raw(enc_mov_to_fpu(sz, 1, 0)), raw(enc_mov_to_fpu(sz, 2, 1)), cmp(2, 3), br(Cond::Hs, 4, 1)],
                &[MInst::FpuCmp { sz, rn: vr(1), rm: vr(2) }, br(Cond::Ls, 5, 6)],
                &[RET], &[add_imm(0, 0, 1), RET], &[jump(2)], &[jump(3)], &[jump(2)],
            ]);
            assert_eq!(count(&w, is_bcond), 1);
            assert!(w.iter().any(|&x| x & 0xffbf_fff0 == 0x1e22_3420));
            let bits = |x: f64| if sz == FSize::D { x.to_bits() } else { (x as f32).to_bits() as u64 };
            let cases = [f64::NEG_INFINITY, -0.0, 1.0, f64::INFINITY, f64::NAN].into_iter().flat_map(|a| {
                [0.0, 1.0, f64::NAN].into_iter().flat_map(move |b| [0u64, 1].map(move |k| ([bits(a), bits(b), k, 1], bits(a) + u64::from(k == 0 && a <= b))))
            });
            jit_run(&w, cases);
        }
    }
}

mod switch_tree {
    use super::*;
    use forge_codegen::CompiledFunction;
    use std::fmt::Write as _;

    fn compile_st(ir: &str) -> CompiledFunction {
        let cf = compile_cf_verified(if cfg!(target_os = "macos") { DARWIN } else { LINUX }, ir, None).unwrap();
        assert!(cf.relocs.is_empty());
        cf
    }

    fn cmp_imm_val(w: u32) -> Option<u64> {
        (w & 0x7f80_001f == 0x7100_001f).then(|| u64::from((w >> 10) & 0xfff) << if (w >> 22) & 1 != 0 { 12 } else { 0 })
    }

    fn assert_no_trampolines(code: &[u8]) {
        let ws = words_of(code);
        for (i, &w) in ws.iter().enumerate() {
            if !is_b(w) { continue; }
            let dst = i as isize + (((w as i32) << 6) >> 6) as isize;
            if dst >= 0 && (dst as usize) < ws.len() && dst as usize != i { assert!(!is_b(ws[dst as usize]), "trampoline at {i} -> {dst}"); }
        }
    }

    fn probes(bits: u32, keys: impl Iterator<Item = u64>) -> Vec<u64> {
        let mask = u64::MAX >> (64 - bits);
        let mut v: Vec<u64> = (0..140).chain([63, 64, 127, 128, 255, 256, 4095, 4096, 4097, 1 << 16, 1 << 31, 1 << 32, mask, mask >> 1, (mask >> 1) + 1]).collect();
        for k in keys { v.extend([k.wrapping_sub(1), k, k.wrapping_add(1), k ^ (1 << (bits - 1)), k.wrapping_add(32), k.wrapping_add(64)]); }
        for x in &mut v { *x &= mask; }
        v.sort_unstable();
        v.dedup();
        v
    }

    fn dirty(bits: u32, x: u64) -> u64 { if bits == 64 { x } else { x | 0xdead_beef_5a5a_a5a5 << bits } }

    fn dispatch_ir(bits: u32, cases: &[(u64, usize)], arms: usize) -> String {
        let list = cases.iter().map(|(k, a)| format!("{k}: block{}", a + 1)).collect::<Vec<_>>().join(", ");
        let mut ir = format!("func @f(i{bits}, i64) -> i64 export {{\nblock0(x: i{bits}, y: i64):\n switch x, block{} [{list}]\n", arms + 1);
        for a in 1..=arms + 1 { writeln!(ir, "block{a}:\n k{a} = iconst.i64 {}\n z{a} = bxor y, y\n r{a} = iadd z{a}, k{a}\n return r{a}", a * 100).unwrap(); }
        ir + "}"
    }

    fn run_cases(tag: &str, items: Vec<(CompiledFunction, Vec<(u64, u64)>)>) {
        if !cfg!(target_arch = "aarch64") { return; }
        let (mut funcs, mut c, mut main) = (Vec::new(), String::from("#include <stdio.h>\n#include <stdint.h>\n"), String::from("int main(void) {\n int bad = 0;\n"));
        for (i, (f, cases)) in items.into_iter().enumerate() {
            funcs.push((format!("f{i}"), f));
            writeln!(c, "uint64_t f{i}(uint64_t);\nstatic const uint64_t t{i}[][2] = {{").unwrap();
            for (x, y) in &cases { writeln!(c, "{{{x}ull, {y}ull}},").unwrap(); }
            writeln!(c, "}};").unwrap();
            writeln!(main, " for (int k=0;k<{};k++) {{ uint64_t y=f{i}(t{i}[k][0]); if (y!=t{i}[k][1]) {{ bad=1; printf(\"f{i}(%llx)=%llx!=%llx\\n\",(unsigned long long)t{i}[k][0],(unsigned long long)y,(unsigned long long)t{i}[k][1]); }} }}", cases.len()).unwrap();
        }
        c += &main;
        c += " return bad;\n}\n";
        run_c_asm(tag, &funcs, &c, None);
    }

    #[test]
    fn binary_tree_switches_and_dense_cluster_with_outlier() {
        let mut all = Vec::new();
        let ascii: [u64; 12] = (*b"!#&*<>[\\]_`~").map(u64::from);
        let ascii_c: Vec<_> = ascii.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        for bits in [8, 16, 32, 64] {
            let f = compile_st(&dispatch_ir(bits, &ascii_c, ascii_c.len()));
            assert_no_trampolines(&f.code);
            let cmps: Vec<u64> = words(&f).iter().filter_map(|&w| cmp_imm_val(w)).collect();
            assert_eq!(cmps.len(), ascii.len());
            for &k in &ascii { assert_eq!(cmps.iter().filter(|&&c| c == k).count(), 1); }
            let runs = probes(bits, ascii.iter().copied()).into_iter().map(|x| (dirty(bits, x), (ascii_c.iter().find(|c| c.0 == x).map_or(ascii_c.len(), |c| c.1) as u64 + 1) * 100)).collect();
            all.push((f, runs));
        }
        let tri = [10u64, 60, 120];
        let tri_c: Vec<_> = tri.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        for bits in [8, 32, 64] {
            let f = compile_st(&dispatch_ir(bits, &tri_c, 3));
            assert_no_trampolines(&f.code);
            let cmps: Vec<u64> = words(&f).iter().filter_map(|&w| cmp_imm_val(w)).collect();
            for &k in &tri { assert_eq!(cmps.iter().filter(|&&c| c == k).count(), 1); }
            let runs = probes(bits, tri.iter().copied()).into_iter().map(|x| (dirty(bits, x), (tri_c.iter().find(|c| c.0 == x).map_or(3, |c| c.1) as u64 + 1) * 100)).collect();
            all.push((f, runs));
        }
        let mut mixed = Vec::new();
        for (range, arm) in [(0..=2u64, 0), (10..=10, 1), (20..=25, 2), (40..=40, 3), (60..=65, 4), (90..=90, 5), (110..=115, 6), (127..=127, 7)] {
            for k in range { mixed.push((k, arm)); }
        }
        for bits in [8, 16, 32, 64] {
            let f = compile_st(&dispatch_ir(bits, &mixed, 8));
            assert_no_trampolines(&f.code);
            let cmps: Vec<u64> = words(&f).iter().filter_map(|&w| cmp_imm_val(w)).collect();
            for k in [10u64, 40, 90, 127] { assert_eq!(cmps.iter().filter(|&&c| c == k).count(), 1); }
            let runs = probes(bits, mixed.iter().map(|c| c.0)).into_iter().map(|x| (dirty(bits, x), (mixed.iter().find(|c| c.0 == x).map_or(8, |c| c.1) as u64 + 1) * 100)).collect();
            all.push((f, runs));
        }
        let bkeys: [u64; 11] = [0, 1, 4095, 4096, 4097, 0x7fff_ffff, 0x8000_0000, 1 << 40, i64::MAX as u64, i64::MIN as u64, u64::MAX];
        let bc: Vec<_> = bkeys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let f = compile_st(&dispatch_ir(64, &bc, bc.len()));
        assert_no_trampolines(&f.code);
        all.push((f, probes(64, bkeys.iter().copied()).into_iter().map(|x| (x, (bc.iter().find(|c| c.0 == x).map_or(bc.len(), |c| c.1) as u64 + 1) * 100)).collect()));

        let mut ir = String::from("func @f(i8, i64) -> i64 export {\nblock0(x: i8, y: i64):\n");
        for i in 0..ascii.len() { writeln!(ir, " k{i} = iconst.i64 {}\n v{i} = bxor y, y\n a{i} = iadd v{i}, k{i}", (i + 1) * 17).unwrap(); }
        ir += " kd = iconst.i64 999\n vd = bxor y, y\n ad = iadd vd, kd\n";
        let list = ascii.iter().enumerate().map(|(i, &k)| format!("{k}: block1(a{i})")).collect::<Vec<_>>().join(", ");
        writeln!(ir, " switch x, block1(ad) [{list}]\nblock1(res: i64):\n return res\n}}").unwrap();
        let fa = compile_st(&ir);
        assert_no_trampolines(&fa.code);
        let cmps: Vec<u64> = words(&fa).iter().filter_map(|&w| cmp_imm_val(w)).collect();
        for &k in &ascii { assert_eq!(cmps.iter().filter(|&&c| c == k).count(), 1); }
        all.push((fa, probes(8, ascii.iter().copied()).into_iter().map(|x| (dirty(8, x), ascii.iter().position(|&k| k == x).map_or(999, |i| (i as u64 + 1) * 17))).collect()));

        // Dense cluster + sparse outlier
        let outlier: Vec<_> = [1u64, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 255].into_iter().enumerate().map(|(i, k)| (k, i)).collect();
        let fo = compile_st(&dispatch_ir(8, &outlier, outlier.len()));
        assert_no_trampolines(&fo.code);
        assert!(words(&fo).iter().filter_map(|&w| cmp_imm_val(w)).count() <= 4);
        all.push((fo, (0u64..=255).map(|x| (dirty(8, x), (outlier.iter().find(|c| c.0 == x).map_or(outlier.len(), |c| c.1) as u64 + 1) * 100)).collect()));

        run_cases("switch-tree", all);
    }
}

mod shrink_wrap {
    use super::*;
    use forge_codegen::UnwindInfo;

    fn is_pro_stp(w: u32) -> bool { (w >> 5) & 0x1f == 31 && matches!(w & 0xffc0_0000, 0xa980_0000 | 0x6d80_0000) }

    const EARLY_RET: &str = "decl @slow(i64, i64) -> i64 import\nfunc @bloom(i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, bloom: i64):\n  brif bloom, block_body, block_ret\nblock_ret:\n  z = iconst.i64 0\n  return z\nblock_body:\n  r1 = call @slow(a, b)\n  r2 = call @slow(r1, a)\n  s = iadd r2, b\n  return s\n}";

    #[test]
    fn shrink_wrap_early_exits_chains_shared_ret_loops_and_exclusions() {
        for triple in [DARWIN, LINUX] {
            let cf = compile_cf_verified(triple, EARLY_RET, None).unwrap();
            let UnwindInfo::CompactUnwindAt { encoding, prologue_offset } = cf.unwind else { panic!("{triple}: {:?}", cf.unwind) };
            assert!(encoding & 0x0f00_0000 == 0x0400_0000 && prologue_offset > 0 && prologue_offset % 4 == 0);
            let ws = words(&cf);
            let p = prologue_offset as usize / 4;
            assert!(is_pro_stp(ws[p]) && ws[..p].iter().all(|&w| !is_pro_stp(w)) && ws[..p].contains(&RET_WORD));
        }

        let two = compile_cf_verified(DARWIN, "decl @slow(i64, i64) -> i64 import\nfunc @g(i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, c: i64):\n  brif a, block1, block_r0\nblock_r0:\n  z = iconst.i64 0\n  return z\nblock1:\n  brif b, block_body, block_r1\nblock_r1:\n  one = iconst.i64 1\n  return one\nblock_body:\n  r1 = call @slow(a, c)\n  r2 = call @slow(r1, b)\n  s = iadd r2, c\n  return s\n}", None).unwrap();
        let UnwindInfo::CompactUnwindAt { prologue_offset: p, .. } = two.unwind else { panic!("{:?}", two.unwind) };
        let ws = words(&two);
        assert!(is_pro_stp(ws[p as usize / 4]) && count(&ws[..p as usize / 4], |w| w == RET_WORD) == 2);

        let sh = compile_cf_verified(DARWIN, "decl @slow(i64) -> i64 import\nfunc @s(i64, i64) export {\nblock0(a: i64, b: i64):\n  brif a, block_body, block_done\nblock_body:\n  r = call @slow(b)\n  store r, a\n  jump block_done\nblock_done:\n  return\n}", None).unwrap();
        let UnwindInfo::CompactUnwindAt { prologue_offset: p, .. } = sh.unwind else { panic!("{:?}", sh.unwind) };
        let (ws, pi) = (words(&sh), p as usize / 4);
        assert!(is_pro_stp(ws[pi]) && ws[..pi].contains(&RET_WORD) && ws[pi..].contains(&RET_WORD));

        let lp = compile_cf_verified(DARWIN, "decl @work(i64) -> i64 import\nfunc @l(i64, i64) -> i64 export {\nblock0(n: i64, acc: i64):\n  z = iconst.i64 0\n  brif n, block_loop(z, acc), block_ret\nblock_ret:\n  return acc\nblock_loop(i: i64, sum: i64):\n  v = call @work(i)\n  ns = iadd sum, v\n  one = iconst.i64 1\n  ni = iadd i, one\n  more = icmp ult ni, n\n  brif more, block_loop(ni, ns), block_exit\nblock_exit:\n  return ns\n}", None).unwrap();
        let UnwindInfo::CompactUnwindAt { prologue_offset: p, .. } = lp.unwind else { panic!("{:?}", lp.unwind) };
        let (ws, pi) = (words(&lp), p as usize / 4);
        assert!(is_pro_stp(ws[pi]));
        for (idx, &w) in ws.iter().enumerate().skip(pi + 1) {
            if is_bcond(w) { assert!((idx as isize + ((((w >> 5) & 0x7ffff) as i32) << 13 >> 13) as isize) as usize > pi); }
        }

        let lg = compile_cf_verified(DARWIN, "decl @work(i64, i64) -> i64 import\nfunc @g(i64, i64) -> i64 export {\nblock0(ptr: i64, acc: i64):\n  len = load.i64 ptr\n  one = iconst.i64 1\n  many = icmp ugt len, one\n  brif many, block_body, block_ret\nblock_ret:\n  z = iconst.i64 0\n  return z\nblock_body:\n  r = call @work(ptr, acc)\n  s = iadd r, len\n  return s\n}", None).unwrap();
        let UnwindInfo::CompactUnwindAt { prologue_offset: p, .. } = lg.unwind else { panic!("{:?}", lg.unwind) };
        let (ws, pi) = (words(&lg), p as usize / 4);
        assert!(is_pro_stp(ws[pi]) && ws[..pi].iter().all(|&w| !is_pro_stp(w)) && ws[..pi].contains(&RET_WORD));

        // Windows SEH & entry stack slot skip shrink-wrapping
        let win = compile_cf_verified(WIN_ARM64, EARLY_RET, None).unwrap();
        assert!(matches!(win.unwind, UnwindInfo::WindowsArm64 { .. }) && is_pro_stp(words(&win)[0]));
        let slot = compile_cf_verified(DARWIN, "decl @slow(i64) -> i64 import\nfunc @u(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(x: i64):\n  p = stack_addr ss0\n  store x, p\n  brif x, block_body, block_ret\nblock_ret:\n  v = load.i64 p\n  return v\nblock_body:\n  r = call @slow(x)\n  return r\n}", None).unwrap();
        assert!(matches!(slot.unwind, UnwindInfo::CompactUnwind(_)) && is_pro_stp(words(&slot)[0]));
    }
}

mod forward_pairing {
    use super::*;
    use forge_aarch64::inst::MInst;

    fn pairs(v: &[MInst]) -> (usize, usize) {
        (v.iter().filter(|i| matches!(i, MInst::LoadPair { .. })).count(), v.iter().filter(|i| matches!(i, MInst::StorePair { .. })).count())
    }
    fn singles(v: &[MInst]) -> (usize, usize) {
        (v.iter().filter(|i| matches!(i, MInst::Load { .. })).count(), v.iter().filter(|i| matches!(i, MInst::Store { .. })).count())
    }

    fn run_reload(src: &str) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let jit = Jit::new(&compile(src));
            const FILL: u64 = 0x5555_5555_5555_5555;
            for a in [0u64, 2, u64::MAX, 0x0123_4567_89ab_cdef] {
                let mut buf = [FILL; 4];
                assert_eq!(jit.call([buf.as_mut_ptr().wrapping_add(1) as u64, a, 0, 0]), FILL ^ (a << 1));
                assert_eq!(buf, [FILL, FILL, a, FILL]);
            }
        }
        let _ = src;
    }

    #[test]
    fn store_forwarding_blocks_partial_reload_ldp_and_allows_safe_pairs() {
        let reload = "func @f(i64, i64) -> i64 export {\nblock0(p: i64, a: i64):\n  store a, p+8\n  x = load.i64 p\n  y = load.i64 p+8\n  k = iconst.i64 1\n  z = ishl y, k\n  r = bxor x, z\n  return r\n}";
        let across = "func @f(i64, i64) -> i64 export {\nblock0(p: i64, a: i64):\n  store a, p+8\n  jump block1\nblock1:\n  x = load.i64 p\n  y = load.i64 p+8\n  k = iconst.i64 1\n  z = ishl y, k\n  r = bxor x, z\n  return r\n}";
        let v = lower(reload);
        assert_eq!((pairs(&v), singles(&v)), ((0, 0), (2, 1)));
        run_reload(reload);
        assert_eq!(pairs(&lower(across)), (0, 0));
        run_reload(across);

        assert_eq!(pairs(&lower("func @f(i64, i64, i64, i64) -> i64 export {\nblock0(p: i64, q: i64, a: i64, b: i64):\n  store a, p\n  c = load.i64 q\n  store b, p+8\n  x = load.i64 p\n  y = load.i64 p+8\n  r = iadd x, y\n  s = iadd r, c\n  return s\n}")), (0, 0));
        assert_eq!(pairs(&lower("func @f(i64, i64, i64) -> i64 export {\nblock0(p: i64, a: i64, b: i64):\n  store a, p\n  store b, p+8\n  x = load.i64 p\n  y = load.i64 p+8\n  r = iadd x, y\n  return r\n}")), (1, 1));
        assert_eq!(pairs(&lower("func @f(i64, i64, i64) -> i64 export {\nblock0(p: i64, a: i64, b: i64):\n  store a, p\n  store b, p+8\n  x = load.i64 p+8\n  return x\n}")), (0, 1));
        assert_eq!(pairs(&lower("func @f(i64, i64) -> i64 export {\nblock0(p: i64, q: i64):\n  w = load.v128 q\n  store w, p\n  x = load.i64 p\n  y = load.i64 p+8\n  r = iadd x, y\n  return r\n}")).0, 1);
        assert_eq!(pairs(&lower("func @f(i64, i64) -> i64 export {\nblock0(p: i64, q: i64):\n  x = load.i64 p\n  y = load.i64 p+8\n  store x, q\n  store y, q+8\n  r = iadd x, y\n  return r\n}")), (1, 1));
        for st in ["store a, p+16", "store a, p-8", "store a, q"] {
            assert_eq!(pairs(&lower(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(p: i64, q: i64, a: i64):\n  {st}\n  x = load.i64 p\n  y = load.i64 p+8\n  r = iadd x, y\n  return r\n}}"))).0, 1);
        }
        for (st, n) in [("store a, p+8", 1), ("store a, p+4", 0)] {
            assert_eq!(pairs(&lower(&format!("func @f(i64, i32) -> i32 export {{\nblock0(p: i64, a: i32):\n  {st}\n  x = load.i32 p\n  y = load.i32 p+4\n  r = iadd x, y\n  return r\n}}"))).0, n);
        }
        assert_eq!(pairs(&lower("decl @g() import\nfunc @f(i64, i64) -> i64 export {\nblock0(p: i64, a: i64):\n  store a, p+8\n  call @g()\n  x = load.i64 p\n  y = load.i64 p+8\n  r = iadd x, y\n  return r\n}")).0, 1);
        let mut body = String::new();
        for k in 0..24 { body += &format!("  t{k} = imul {}, {}\n", if k == 0 { "a".into() } else { format!("t{}", k - 1) }, if k == 0 { "a".into() } else { format!("t{}", k - 1) }); }
        assert_eq!(pairs(&lower(&format!("func @f(i64, i64) -> i64 export {{\nblock0(p: i64, a: i64):\n  store a, p+8\n{body}  x = load.i64 p\n  y = load.i64 p+8\n  r = iadd x, y\n  s = iadd r, t23\n  return s\n}}"))).0, 1);
    }
}

mod word_bits {
    use super::*;

    fn x_lsr(w: u32, sub: bool) -> Option<u32> { (w & 0xffe0_0000 == if sub { 0xcb40_0000 } else { 0x8b40_0000 }).then_some((w >> 10) & 63) }
    fn is_lsr_x(w: u32) -> bool { w & 0xffc0_fc00 == 0xd340_fc00 }
    fn is_mov_w(w: u32) -> bool { w & 0xffe0_ffe0 == 0x2a00_03e0 }

    fn run_wb(w: &[u32], f: impl Fn(u64, u64, u64) -> u64) {
        let edge = [0u64, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 1 << 32, 0x1234_5678_9abc_def0, 0xdead_beef_ffff_ffff, 0xffff_ffff_0000_0001, 0x8000_0000_8000_0000, u64::MAX];
        let f = &f;
        jit_run(w, edge.into_iter().flat_map(|a| edge.into_iter().flat_map(move |b| [0u64, 1, 31, 32, 33, 63].map(move |n| ([a, b, n, 0], f(a, b, n))))));
    }

    #[test]
    fn shifted_word_addsub_and_zero_extended_w_shifts() {
        let word_op = |op: &str, k: u32, swap: bool| {
            let (p, q) = if swap { ("h", "x") } else { ("x", "h") };
            compile(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(a: i64, w: i64, n: i64):\n  x = trunc.i32 a\n  k = iconst.i64 {k}\n  s = ushr w, k\n  h = trunc.i32 s\n  r = {op} {p}, {q}\n  e = uext.i64 r\n  return e\n}}"))
        };
        for k in [1, 8, 31, 32, 40, 63] {
            for swap in [false, true] {
                let w = word_op("iadd", k, swap);
                assert_eq!((w.iter().filter_map(|&x| x_lsr(x, false)).collect::<Vec<_>>(), count(&w, is_lsr_x), count(&w, is_mov_w)), (vec![k], 0, 1));
                run_wb(&w, |a, b, _| (a as u32).wrapping_add((b >> k) as u32) as u64);
            }
        }
        for k in [1, 32, 47] {
            let w = word_op("isub", k, false);
            assert_eq!((w.iter().filter_map(|&x| x_lsr(x, true)).collect::<Vec<_>>(), count(&w, is_mov_w)), (vec![k], 1));
            run_wb(&w, |a, b, _| (a as u32).wrapping_sub((b >> k) as u32) as u64);
            let w = word_op("isub", k, true);
            assert!(w.iter().all(|&x| x_lsr(x, true).is_none() && x_lsr(x, false).is_none()));
            run_wb(&w, |a, b, _| ((b >> k) as u32).wrapping_sub(a as u32) as u64);
        }
        let w = compile("func @f(i64, i64, i64) -> i64 export {\nblock0(a: i64, w: i64, n: i64):\n  x = trunc.i32 a\n  k = iconst.i64 32\n  s = ushr w, k\n  h = trunc.i32 s\n  r = iadd x, h\n  t = bxor r, h\n  e = uext.i64 t\n  return e\n}");
        assert!(w.iter().all(|&x| x_lsr(x, false).is_none()));
        run_wb(&w, |a, b, _| ((a as u32).wrapping_add((b >> 32) as u32) ^ (b >> 32) as u32) as u64);

        let shift = |op: &str, amt: Option<u32>| {
            let m = amt.map_or_else(|| "  m = trunc.i32 n\n".into(), |k| format!("  m = iconst.i32 {k}\n"));
            compile(&format!("func @f(i64, i64, i64) -> i64 export {{\nblock0(a: i64, w: i64, n: i64):\n  x = trunc.i32 a\n{m}  r = {op} x, m\n  e = uext.i64 r\n  return e\n}}"))
        };
        let ops: [(&str, fn(u32, u32) -> u32); 4] = [("ishl", |x, n| x << (n & 31)), ("sshr", |x, n| ((x as i32) >> (n & 31)) as u32), ("rotl", u32::rotate_left), ("rotr", u32::rotate_right)];
        for (op, f) in ops {
            for amt in [Some(1), Some(13), Some(31), None] {
                let w = shift(op, amt);
                assert_eq!(count(&w, is_mov_w), 0);
                run_wb(&w, |a, _, n| f(a as u32, amt.unwrap_or(n as u32)) as u64);
            }
        }
        for op in ["rotl", "rotr"] { run_wb(&shift(op, Some(32)), |a, _, _| a as u32 as u64); }
    }
}

mod pow2_switch {
    use super::*;

    fn is_rbit(w: u32) -> bool { w & 0x7fff_fc00 == 0x5ac0_0000 }
    fn cond_brs(w: &[u32]) -> usize { count(w, |x| is_bcond(x) || is_cbz(x) || is_tbz(x)) }

    fn switch_ir(ty: &str, keys: &[u64], shifted: bool, trap: bool) -> String {
        let arms = keys.iter().enumerate().map(|(i, k)| format!("{k}: block{}", i + 2)).collect::<Vec<_>>().join(", ");
        let sel = if shifted { format!("  c = trunc.{ty} n\n  one = iconst.{ty} 1\n  x = ishl one, c\n") } else { format!("  x = trunc.{ty} n\n") };
        let def = if trap { "  trap 1\n" } else { "  d = iconst.i64 99\n  return d\n" };
        let mut s = format!("{}func @f(i64) -> i64 export {{\nblock0(n: i64):\n{sel}  switch x, block1 [{arms}]\nblock1:\n{def}", if trap { "unreachable_traps\n" } else { "" });
        for i in 0..keys.len() { s += &format!("block{}:\n  r{i} = iconst.i64 {}\n  return r{i}\n", i + 2, 10 + i); }
        s + "}"
    }

    #[test]
    fn power_of_two_switches_by_exponent_and_trailing_zeros() {
        let run_exp = |w: &[u32], bits: u32, keys: &[u64]| {
            jit_run(w, (0..200).chain([u64::MAX, 1 << 40, 0xffff_ff1f]).map(|n| {
                let bit = 1u64 << (n % bits as u64);
                ([n, 0, 0, 0], keys.iter().position(|&k| k == bit).map_or(99, |i| 10 + i as u64))
            }));
        };
        for (ty, bits) in [("i32", 32), ("i64", 64), ("i8", 8), ("i16", 16)] {
            let keys: Vec<u64> = (0..bits.min(9)).map(|k| 1 << k).collect();
            let w = compile(&switch_ir(ty, &keys, true, false));
            assert!(cond_brs(&w) <= 2 && count(&w, is_and_imm) == 1);
            run_exp(&w, bits, &keys);
        }
        for (ty, bits, keys) in [("i32", 32, &[1u64, 2, 4, 8, 24][..]), ("i64", 64, &[1, 1 << 30, 1 << 62])] {
            let w = compile(&switch_ir(ty, keys, true, false));
            assert_eq!(count(&w, is_and_imm), 0);
            run_exp(&w, bits, keys);
        }

        let run_vals = |w: &[u32], bits: u32, keys: &[u64]| {
            let mask = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
            let xs = (0..300u64).chain((0..64).flat_map(|k| [1 << k, (1 << k) | 1, (1 << k) | (1 << 63), (1u64 << k).wrapping_neg()]));
            jit_run(w, xs.map(|x| ([x, 0, 0, 0], keys.iter().position(|&k| k == x & mask).map_or(99, |i| 10 + i as u64))));
        };
        for (ty, bits, keys) in [
            ("i32", 32, (0..18).map(|k| 1 << k).collect::<Vec<u64>>()), ("i64", 64, (40..47).map(|k| 1 << k).collect()),
            ("i64", 64, vec![1 << 63, 1 << 62, 1 << 60, 1 << 59, 1 << 58, 1 << 57]),
            ("i16", 16, (8..16).map(|k| 1 << k).collect()), ("i8", 8, (0..8).map(|k| 1 << k).collect()),
        ] {
            let w = compile(&switch_ir(ty, &keys, false, false));
            assert!(count(&w, is_rbit) == 1 && cond_brs(&w) <= 2);
            run_vals(&w, bits, &keys);
        }
        let few = [1, 2, 4, 8, 16];
        let w = compile(&switch_ir("i32", &few, false, false));
        assert_eq!(count(&w, is_rbit), 0);
        run_vals(&w, 32, &few);

        let keys: Vec<u64> = (0..8).map(|k| 1 << k).collect();
        let w = compile(&switch_ir("i32", &keys, false, true));
        assert_eq!((count(&w, is_rbit), count(&w, |x| x & 0x7f20_001f == 0x6a00_001f), cond_brs(&w)), (1, 0, 0));
        jit_run(&w, keys.iter().enumerate().map(|(i, &k)| ([k, 0, 0, 0], 10 + i as u64)));
    }
}

mod narrow_halves {
    use super::*;
    use forge_aarch64::{encode::enc_vec_rrr, inst::VecOp3};
    use forge_opt::{InlinePolicy, OptLevel, optimize_module_hooked_for_target};

    fn compile_reconstruct(mask: u32) -> Vec<u32> {
        let ir = format!("func @reconstruct(i64, i64, i64, i64) -> i64 export {{\nblock0(src: i64, dst: i64, len: i64, params: i64):\n  limit = iconst.i64 8191\n  n = band len, limit\n  zero = iconst.i64 0\n  k = trunc.i32 params\n  mask = iconst.i32 {mask}\n  lowest = band k, mask\n  flag = iconst.i32 {}\n  f = band k, flag\n  z = iconst.i32 0\n  enabled = icmp ne f, z\n  q = uext.i32 enabled\n  hi = iconst.i64 32\n  bits = ushr params, hi\n  scale = trunc.i32 bits\n  step = bitcast.f32 scale\n  jump block1(zero)\nblock1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  three = iconst.i64 3\n  two = iconst.i64 2\n  a = ishl i, three\n  b = ishl i, two\n  from = iadd src, a\n  to = iadd dst, b\n  x = load.i64 notrap from\n  m = trunc.i32 x\n  top = iconst.i64 63\n  high = ushr x, top\n  s = trunc.i32 high\n  last = iconst.i32 31\n  polarity = ishl s, last\n  shifted = ushr m, lowest\n  inv = bnot.i32 shifted\n  delta = band q, inv\n  count = iadd lowest, delta\n  one = iconst.i32 1\n  bit = ishl one, count\n  twice = ishl m, one\n  refined = bor twice, bit\n  value = utof.f32 refined\n  scaled = fmul value, step\n  raw = bitcast.i32 scaled\n  flipped = bxor raw, polarity\n  result = select m, flipped, z\n  store notrap result, to\n  inc = iconst.i64 1\n  next = iadd i, inc\n  jump block1(next)\nblock3:\n  return n\n}}", mask + 1);
        let mut m = forge_ir::parse::parse_module(&ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        optimize_module_hooked_for_target(&mut m, OptLevel::O3, None, DARWIN, InlinePolicy::Default);
        forge_ir::verify::verify_module(&m).unwrap();
        let cf = compile_mod(&m, DARWIN, None, false).unwrap();
        assert!(cf.relocs.is_empty());
        words(&cf)
    }

    #[test]
    fn narrow_halves_vectorizes_and_matches_scalar_bits() {
        let is = |w: u32, op| w & 0xffe0_fc00 == enc_vec_rrr(op, 2, 0, 0, 0);
        for mask in [15, 31] {
            let ws = compile_reconstruct(mask);
            let body = ws.iter().enumerate().find_map(|(end, &w)| {
                let start = is_bcond(w).then(|| end.checked_add_signed((((w as i32) << 8) >> 13) as isize))??;
                let b = ws.get(start..=end)?;
                b.iter().any(|&x| is(x, VecOp3::Uzp1)).then_some(b)
            }).expect("no packed loop");
            assert!(body.len() <= 23 && count(body, |w| is(w, VecOp3::Uzp1)) == 1 && count(body, |w| is(w, VecOp3::Uzp2)) == 1 && count(body, |w| is(w, VecOp3::Fmul)) == 1 && count(body, |w| is(w, VecOp3::Ushl)) == 0 && count(body, |w| is(w, VecOp3::Tbl)) == 0 && count(body, |w| is(w, VecOp3::Cmtst)) >= 1);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let jit = Jit::new(&ws);
                let (mut seed, mut input, mut out) = (0xcafe_babe_1234_5678u64, [0u64; 4096], [0u32; 4098]);
                for x in &mut input { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; *x = seed; }
                input[..8].copy_from_slice(&[0, 1 << 63, 1, u64::MAX, 1 << 31, 1 << 30, 0x7fff_ffff, 0x8000_0000_0000_0001]);
                for n in [0, 1, 3, 4, 5, 23, 4096] {
                    for k in 0..2 * (mask + 1) {
                        let (l, q) = (k & mask, u32::from(k & (mask + 1) != 0));
                        for step in [0.375f32, -0.0, f32::from_bits(1), f32::from_bits(0x7fc1_2345)] {
                            out.fill(0xdead_beef);
                            assert_eq!(jit.call([input.as_ptr() as u64, out[1..].as_mut_ptr() as u64, n as u64, (u64::from(step.to_bits()) << 32) | u64::from(k)]), n as u64);
                            for (i, &x) in input[..n].iter().enumerate() {
                                let m = x as u32;
                                let scaled = ((m << 1) | 1u32.wrapping_shl(l + (q & !(m >> l)))) as f32 * step;
                                assert_eq!(out[i + 1], if m == 0 { 0 } else { scaled.to_bits() ^ (((x >> 63) as u32) << 31) });
                            }
                            assert!(out[0] == 0xdead_beef && out[n + 1..].iter().all(|&x| x == 0xdead_beef));
                        }
                    }
                }
            }
        }
    }
}

mod edge_hoist {
    use super::*;
    use forge_aarch64::inst::*;
    use forge_aarch64::regs::xr;

    fn hoisted(w: &[u32]) -> bool {
        let br = w.iter().position(|&x| is_bcond(x) || is_cbz(x) || is_tbz(x));
        w.iter().position(|&x| x == 0xaa03_03e2).is_some_and(|m| br.is_none_or(|b| m < b))
    }

    fn diamond(c: Cond, s: &[MInst]) -> Vec<u32> {
        emit(&[&[cmp(0, 1), br(c, 3, 1)], s, &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]])
    }

    #[test]
    fn dead_edge_moves_hoist_while_live_tested_raw_and_swaps_stay_sound() {
        for c in CONDS {
            let w = diamond(c, &[add(0, 0, 1), RET]);
            assert!(count(&w, is_b) == 0 && w[..2] == [0xaa03_03e2, 0xeb01_001f] && is_bcond(w[2]));
            jit_check_inputs(&w, |[a, b, _, d]| if holds(c, a, b) { a.wrapping_add(d) } else { a.wrapping_add(b) });

            let subs = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: xr(9), rn: xr(0), rm: xr(1) };
            let w = emit(&[&[subs, br(c, 3, 1)], &[add(0, 0, 1), RET], &[add(0, 9, 2), RET], &[mov(2, 3), jump(2)]]);
            let at = w.iter().position(|&x| is_bcond(x)).unwrap();
            assert!(count(&w, is_b) == 0 && w[at - 1] == 0xaa03_03e2);
            jit_check_inputs(&w, |[a, b, _, d]| if holds(c, a, b) { a.wrapping_sub(b).wrapping_add(d) } else { a.wrapping_add(b) });

            let w = emit(&[&[cmp(2, 1), br(c, 3, 1)], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
            assert!(count(&w, is_b) == 0 && w[..2] == [0xeb01_005f, 0xaa03_03e2]);
            jit_check_inputs(&w, |[a, b, x, d]| if holds(c, x, b) { a.wrapping_add(d) } else { a.wrapping_add(b) });
        }
        for c in [Cond::Eq, Cond::Lo, Cond::Gt] {
            let w = diamond(c, &[add(0, 0, 2), RET]);
            assert!(!hoisted(&w));
            jit_check_inputs(&w, |[a, b, x, d]| if holds(c, a, b) { a.wrapping_add(d) } else { a.wrapping_add(x) });
            let w = emit(&[&[cmp(0, 1), br(c, 3, 1)], &[jump(4)], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)], &[add(0, 2, 2), RET]]);
            assert!(!hoisted(&w));
            jit_check_inputs(&w, |[a, b, x, d]| if holds(c, a, b) { a.wrapping_add(d) } else { x.wrapping_add(x) });
        }
        for (kind, expect_hoist, cond_f) in [
            (CondBrKind::Zero(xr(2), Size::X), false, (|_: u64, x: u64| x == 0) as fn(u64, u64) -> bool),
            (CondBrKind::TestBit(xr(2), 1, false), false, |_, x| x & 2 == 0),
            (CondBrKind::Zero(xr(1), Size::X), true, |b, _| b == 0),
        ] {
            let w = emit(&[&[MInst::CondBr { kind, taken: 3, not_taken: 1 }], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
            assert_eq!(hoisted(&w), expect_hoist);
            if expect_hoist { assert_eq!(count(&w, is_b), 0); }
            jit_check_inputs(&w, |[a, b, x, d]| if cond_f(b, x) { a.wrapping_add(d) } else { a.wrapping_add(b) });
        }
        let w = emit(&[&[MInst::CondBr { kind: CondBrKind::NotZero(xr(1), Size::X), taken: 3, not_taken: 1 }], &[raw(0x9100_0440), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]);
        assert!(!hoisted(&w));
        jit_check_inputs(&w, |[a, b, x, d]| if b != 0 { a.wrapping_add(d) } else { x.wrapping_add(1) });
        jit_run(&w, [([0, 0, 7, 99], 8)]);

        let sub = MInst::AluRRR { op: AluOp::Sub, sz: Size::X, rd: xr(0), rn: xr(0), rm: xr(3) };
        let e = [mov(4, 2), mov(2, 3), mov(3, 4), jump(2)];
        let w = emit(&[&[cmp(0, 1), br(Cond::Lo, 3, 1)], &[add(0, 0, 1), RET], &[add(0, 0, 2), sub, RET], &e]);
        assert!(count(&w, is_b) == 0 && w[0] == 0xaa02_03e4);
        jit_check_inputs(&w, |[a, b, x, d]| if a < b { a.wrapping_add(d).wrapping_sub(x) } else { a.wrapping_add(b) });
        assert_eq!(emit(&[&[cmp(0, 1), br(Cond::Lo, 3, 1)], &[add(0, 0, 4), RET], &[add(0, 0, 2), sub, RET], &e])[0], 0xeb01_001f);
        let w = emit(&[&[mov(4, 0), cmp(0, 1), br(Cond::Lo, 3, 1)], &[add(0, 0, 4), RET], &[add(0, 0, 2), sub, RET], &e]);
        assert!(!hoisted(&w));
        jit_check_inputs(&w, |[a, b, x, d]| if a < b { a.wrapping_add(d).wrapping_sub(x) } else { a.wrapping_add(a) });
    }
}
