//! Consolidated frame layout, DWARF CFI, Win64 UNWIND_INFO, MSVC C++ EH funclets,
//! debug stack slots, indirect tail calls, shrink-wrapping, TLS, variadics, and stack protector tests.

mod common;

use common::{
    DARWIN, LINUX, WIN64, WIN64_GNU, attach_debug_vars, compile_for, compile_mod, compile_mod_fast,
    compile_named, count, has, parse_verify, try_compile,
};
use forge_codegen::{
    CodegenContext, CodegenError, CompiledFunction, CxxFuncInfo, CxxHandler, DebugFrameBase,
    FramePointers, LibCall, RelocKind, RelocTarget, TargetIsa, TlsModel, TlsOptions, Triple,
    UnwindInfo, Win64Range,
};

#[derive(Debug, Clone, Copy, PartialEq)]
enum WinUnwindOp { PushNonVol(u8), AllocLarge(u32), AllocSmall(u32), SaveXmm(u8, u32), SetFpreg }

fn decode_win64_ops(record: &[u8]) -> Vec<(u8, WinUnwindOp)> {
    assert!(record.len() >= 4 && record[0] == 1 && record[3] == 0, "bad UNWIND_INFO {record:02x?}");
    let n = usize::from(record[2]);
    assert!(record.len() >= 4 + 2 * n, "truncated UNWIND_INFO {record:02x?}");
    let (mut ops, mut i) = (Vec::new(), 0);
    while i < n {
        let at = 4 + 2 * i;
        let (off, op, info) = (record[at], record[at + 1] & 0xf, record[at + 1] >> 4);
        let decoded = match op {
            0 => WinUnwindOp::PushNonVol(info),
            1 if info == 0 => { i += 1; WinUnwindOp::AllocLarge(u32::from(u16::from_le_bytes([record[at + 2], record[at + 3]])) * 8) }
            1 => { i += 2; WinUnwindOp::AllocLarge(u32::from_le_bytes(record[at + 2..at + 6].try_into().unwrap())) }
            2 => WinUnwindOp::AllocSmall((u32::from(info) + 1) * 8),
            3 => WinUnwindOp::SetFpreg,
            8 => { i += 1; WinUnwindOp::SaveXmm(info, u32::from(u16::from_le_bytes([record[at + 2], record[at + 3]])) * 16) }
            9 => { i += 2; WinUnwindOp::SaveXmm(info, u32::from_le_bytes(record[at + 2..at + 6].try_into().unwrap())) }
            other => panic!("unexpected unwind op {other} in {record:02x?}"),
        };
        ops.push((off, decoded));
        i += 1;
    }
    ops
}

fn summarize_win64_unwind(record: &[u8]) -> (u32, u32, u32) {
    let (mut pushes, mut alloc, mut xmms) = (0, 0, 0);
    for (_, op) in decode_win64_ops(record) {
        match op {
            WinUnwindOp::PushNonVol(_) => pushes += 1,
            WinUnwindOp::AllocLarge(s) | WinUnwindOp::AllocSmall(s) => alloc += s,
            WinUnwindOp::SaveXmm(_, _) => xmms += 1,
            WinUnwindOp::SetFpreg => panic!("unexpected SetFpreg"),
        }
    }
    (pushes, alloc, xmms)
}

// ========================================================================= Frames, CFI, Policies & Bit Scans

mod frames {
    use super::*;

    fn compile_fp(ir: &str, fp: FramePointers) -> CompiledFunction {
        let m = parse_verify(ir);
        let (_, body) = m.defined_funcs().next().unwrap();
        forge_x86_64::isa_with_options(Triple::parse(LINUX).unwrap(), Default::default(), fp)
            .compile_function(&m.decls, body, &mut Default::default())
            .unwrap_or_else(|e| panic!("{e:?}\n{ir}"))
    }

    fn leaf_loop(n: usize, slot: Option<u32>) -> String {
        let mut s = String::from("decl @g(i64) -> i64 import\nfunc @exits(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {\n");
        if let Some(size) = slot { s += &format!("  ss0 = slot {size} align 8\n"); }
        s += "block0(n: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64):\n";
        if slot.is_some() { s += "  buf = stack_addr ss0\n  store n, buf\n"; }
        let init: Vec<String> = (1..=n).map(|k| if k % 8 == 0 { "n".into() } else { format!("a{}", k % 8) }).collect();
        let params: Vec<String> = (1..=n).map(|k| format!("s{k}: i64")).collect();
        let next: Vec<String> = (1..=n).map(|k| format!("t{k}")).collect();
        s += &format!("  z = iconst.i64 0\n  jump block1(z, {})\nblock1(i: i64, {}):\n", init.join(", "), params.join(", "));
        for k in 1..=n { s += &format!("  t{k} = {} s{k}, s{}\n", if k % 2 == 1 { "iadd" } else { "bxor" }, k % n + 1); }
        s += &format!("  one = iconst.i64 1\n  i1 = iadd i, one\n  c = icmp ult i1, n\n  brif c, block1(i1, {}), block2\nblock2:\n  r1 = iadd s1, s2\n", next.join(", "));
        for k in 3..=n { s += &format!("  r{} = iadd r{}, s{k}\n", k - 1, k - 2); }
        let mut last = format!("r{}", n - 1);
        if slot.is_some() { s += &format!("  ld = load.i64 buf\n  rl = iadd {last}, ld\n"); last = "rl".into(); }
        s + &format!("  k = iconst.i64 7\n  c2 = icmp ult {last}, k\n  brif c2, block3, block4\nblock3:\n  t = call @g(r2)\n  return t\nblock4:\n  c3 = icmp ult {last}, n\n  brif c3, block5, block6\nblock5:\n  return r1\nblock6:\n  return {last}\n}}\n")
    }

    fn cfi_ops(cfi: &[u8]) -> Vec<(u8, Vec<u64>)> {
        let (mut ops, mut k) = (Vec::new(), 0);
        let uleb = |k: &mut usize| {
            let (mut v, mut sh) = (0u64, 0);
            loop { let b = cfi[*k]; *k += 1; v |= u64::from(b & 0x7f) << sh; sh += 7; if b & 0x80 == 0 { return v; } }
        };
        while k < cfi.len() {
            let op = cfi[k];
            k += 1;
            let args = match op {
                0x00 | 0x0a | 0x0b | 0x40..=0x7f | 0xc0..=0xff => vec![],
                0x02 => { k += 1; vec![u64::from(cfi[k - 1])] }
                0x03 => { k += 2; vec![u64::from(u16::from_le_bytes([cfi[k - 2], cfi[k - 1]]))] }
                0x04 => { k += 4; vec![u64::from(u32::from_le_bytes(cfi[k - 4..k].try_into().unwrap()))] }
                0x0e | 0x0d | 0x80..=0xbf => vec![uleb(&mut k)],
                0x0c => vec![uleb(&mut k), uleb(&mut k)],
                0x10 => { let (r, l) = (uleb(&mut k), uleb(&mut k)); k += l as usize; vec![r, l] }
                _ => panic!("unexpected CFA opcode {op:#x} in {cfi:02x?}"),
            };
            ops.push((op, args));
        }
        ops
    }

    type CfiRow = (u32, u64, Vec<(u8, u64)>, u8);
    fn cfi_rows(cfi: &[u8]) -> Vec<CfiRow> {
        let (mut rows, mut stack, mut pc) = (vec![(0u32, 8u64, Vec::new(), 7u8)], Vec::new(), 0u32);
        for (op, args) in cfi_ops(cfi) {
            let (mut cfa, mut saved, mut reg) = rows.last().map(|r| (r.1, r.2.clone(), r.3)).unwrap();
            match op {
                0x40..=0x7f => { pc += u32::from(op & 0x3f); continue; }
                0x02..=0x04 => { pc += args[0] as u32; continue; }
                0x0e => cfa = args[0],
                0x0d => reg = args[0] as u8,
                0x0c => (reg, cfa) = (args[0] as u8, args[1]),
                0x80..=0xbf => { saved.retain(|&(r, _)| r != op & 0x3f); saved.push((op & 0x3f, args[0] * 8)); }
                0x10 => { saved.retain(|&(r, _)| u64::from(r) != args[0]); saved.push((args[0] as u8, u64::MAX)); }
                0xc0..=0xff => saved.retain(|&(r, _)| r != op & 0x3f),
                0x0a => { stack.push((cfa, saved.clone(), reg)); continue; }
                0x0b => (cfa, saved, reg) = stack.pop().expect("restore_state"),
                _ => panic!("unexpected CFA opcode {op:#x}"),
            }
            if rows.last().unwrap().0 == pc { *rows.last_mut().unwrap() = (pc, cfa, saved, reg); } else { rows.push((pc, cfa, saved, reg)); }
        }
        assert!(stack.is_empty());
        rows
    }

    fn prologue_cfa(cf: &CompiledFunction) -> (Vec<u64>, usize) {
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("{:?}", cf.unwind) };
        let ops = cfi_ops(cfi);
        assert!(ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)));
        let mut offs = Vec::new();
        for (op, a) in &ops {
            match op { 0x0e if offs.last().is_none_or(|&l| a[0] > l) => offs.push(a[0]), 0x0e | 0x0a => break, _ => {} }
        }
        (offs, ops.iter().filter(|(op, _)| op & 0xc0 == 0x80).count())
    }

    fn pushes(code: &[u8]) -> Vec<u8> {
        let (mut regs, mut pc) = (Vec::new(), 0);
        loop {
            match code[pc..] { [0x41, b @ 0x50..=0x57, ..] => { regs.push(b - 0x50 + 8); pc += 2; } [b @ 0x50..=0x57, ..] => { regs.push(b - 0x50); pc += 1; } _ => return regs }
        }
    }

    fn frame_disps(code: &[u8]) -> (usize, usize) {
        let (mut d8, mut d32) = (0, 0);
        for w in code.windows(3) {
            if matches!(w[0], 0x89 | 0x8b | 0x8d) {
                match (w[1] & 0xc7, w[2]) { (0x44, 0x24) | (0x45, _) => d8 += 1, (0x84, 0x24) | (0x85, _) => d32 += 1, _ => {} }
            }
        }
        (d8, d32)
    }

    fn frameless_rbp_loop_with_slot(name: &str, slot_size: u32) -> String {
        format!("decl @use(i64, i64, i64, i64, i64, i64) -> i64 import\nfunc @{name}(i64, i64, i64, i64, i64, i64, i64) -> i64 export {{\n  ss0 = slot {slot_size} align 8\nblock0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):\n  p = stack_addr ss0\n  store n, p\n  z = iconst.i64 0\n  jump block1(z, a, b, c, d, e, f)\nblock1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  t = call @use(s0, s1, s2, s3, s4, s5)\n  store t, p\n  one = iconst.i64 1\n  ni = iadd i, one\n  n0 = iadd s0, t\n  n1 = iadd s1, t\n  n2 = iadd s2, t\n  n3 = iadd s3, t\n  n4 = iadd s4, t\n  n5 = iadd s5, t\n  jump block1(ni, n0, n1, n2, n3, n4, n5)\nblock3:\n  ld = load.i64 p\n  r0 = iadd s0, s1\n  r1 = iadd r0, s2\n  r2 = iadd r1, s3\n  r3 = iadd r2, s4\n  r4 = iadd r3, s5\n  r5 = iadd r4, ld\n  return r5\n}}\n")
    }

    #[test]
    fn size_and_cold_fetch_padding_policies() {
        let hot_ir = leaf_loop(4, None);
        let speed = compile_for(LINUX, &hot_ir);
        assert!(speed.align >= 16);
        for policy in ["s", "z"] {
            let sized = compile_for(LINUX, &hot_ir.replace("export {\n", &format!("export {{\n  opt_size {policy}\n")));
            assert!(sized.align == 1 && sized.code.len() <= speed.code.len());
        }
        let compile_pgo = |ir: &str, triple: &str, pgo: Option<u64>| {
            let mut m = parse_verify(ir);
            let id = m.decls.func_by_name("exits").unwrap();
            m.bodies[id.index()].as_mut().unwrap().pgo_entry_count = pgo;
            compile_mod(&m, Some("exits"), triple, &mut CodegenContext::default()).unwrap()
        };
        let cold_ir = hot_ir.replace("export {\n", "export cold {\n");
        let weak_ir = hot_ir.replace("export {\n", "weak cold {\n");
        let noreturn_ir = "func @exits(i64, i64) export noreturn {\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  trap 1\n}\n";
        for triple in [LINUX, DARWIN, WIN64] {
            let isolated = triple != LINUX;
            let (hot, cold) = (compile_pgo(&hot_ir, triple, None), compile_pgo(&cold_ir, triple, None));
            assert!(hot.align >= 16);
            if isolated { assert!(cold.align == 4 && cold.code.len() < hot.code.len(), "{triple}"); }
            else { assert_eq!(cold.align, hot.align); }
            for cf in [compile_pgo(noreturn_ir, triple, None), compile_pgo(&hot_ir, triple, Some(0)), compile_pgo(&cold_ir, triple, Some(1000)), compile_pgo(noreturn_ir, triple, Some(1000))] {
                assert!(cf.align >= 16, "{triple}");
            }
            let cz = compile_pgo(&cold_ir, triple, Some(0));
            assert!(if isolated { cz.align == 4 } else { cz.align >= 16 });
        }
        assert!(compile_for(WIN64, &cold_ir).align == 4 && compile_for(WIN64, &weak_ir).align >= 16 && compile_for(DARWIN, &weak_ir).align == 4);
        let pure_hot = "func @exits(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}\n";
        let (h, c) = (compile_for(LINUX, pure_hot), compile_for(LINUX, &pure_hot.replace("export {", "export cold {")));
        assert_eq!((c.align, c.code.as_slice()), (h.align, h.code.as_slice()));
    }

    #[test]
    fn leaf_darwin_and_frame_pointer_policies() {
        let cf = compile_for(LINUX, &leaf_loop(7, None));
        assert!((cf.code[0] == 0x53 || (cf.code[0] == 0x41 && (0x54..=0x57).contains(&cf.code[1]))) && count(&cf.code, &[0x48, 0x89, 0xe5]) == 0);
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
        let ops = cfi_ops(cfi);
        let offs: Vec<u64> = ops.iter().filter(|(op, _)| *op == 0x0e).map(|(_, a)| a[0]).collect();
        let saves: Vec<u64> = ops.iter().filter(|(op, _)| op & 0xc0 == 0x80).map(|(_, a)| a[0] * 8).collect();
        assert!(ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)) && saves.len() >= 2 && saves == (0..saves.len() as u64).map(|k| 16 + 8 * k).collect::<Vec<_>>() && offs[..saves.len()] == saves[..]);

        let dar = compile_for(DARWIN, &leaf_loop(7, None));
        assert!(dar.code[0] == 0x55 && matches!(dar.unwind, UnwindInfo::CompactUnwind(_) | UnwindInfo::CompactUnwindAt { .. }));

        const FIB: &str = "func @fib(i64) -> i64 export {\nblock0(n: i64):\n  two = iconst.i64 2\n  c = icmp ult n, two\n  brif c, block1, block2\nblock1:\n  return n\nblock2:\n  one = iconst.i64 1\n  a = isub n, one\n  x = call @fib(a)\n  b = isub n, two\n  y = call @fib(b)\n  s = iadd x, y\n  return s\n}\n";
        const ONE_CALL: &str = "decl @g(i64) -> i64 import\nfunc @f(i64) -> i64 export {\nblock0(a: i64):\n  r = call @g(a)\n  s = iadd r, a\n  return s\n}\n";
        const NO_LIVE: &str = "decl @g(i64) -> i64 import\nfunc @f(i64) -> i64 export {\nblock0(a: i64):\n  r = call @g(a)\n  k = iconst.i64 3\n  s = iadd r, k\n  return s\n}\n";
        assert_eq!(compile_for(LINUX, ONE_CALL).code[0], 0x55);
        for (ir, saves, full) in [(FIB, 2, 32), (ONE_CALL, 1, 16), (NO_LIVE, 0, 16)] {
            let cf = compile_fp(ir, FramePointers::MayOmit);
            let (offs, saved) = prologue_cfa(&cf);
            assert!(count(&cf.code, &[0x48, 0x89, 0xe5]) == 0 && cf.code[0] != 0x55 && saved == saves && offs.last() == Some(&full) && count(&cf.code, &[0x48, 0x83, 0xec, 0x08]) == 0);
            if (8 + 8 * saves) % 16 != 0 { assert!(offs.len() == saves + 1 && cf.code.contains(&0x50)); } else { assert_eq!(offs.len(), saves); }
        }
        let slot1 = compile_fp("decl @use(i64) import\nfunc @slot(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(x: i64):\n  p = stack_addr ss0\n  store x, p\n  call @use(p)\n  r = load.i64 p\n  return r\n}\n", FramePointers::MayOmit);
        assert!(prologue_cfa(&slot1) == (vec![16], 0) && slot1.code[0] == 0x50);

        let l7 = leaf_loop(7, None);
        for (ir, fp, rec) in [(FIB, FramePointers::NonLeaf, true), (FIB, FramePointers::Always, true), (FIB, FramePointers::MayOmit, false), (l7.as_str(), FramePointers::NonLeaf, false), (l7.as_str(), FramePointers::MayOmit, false), (l7.as_str(), FramePointers::Always, true)] {
            assert_eq!(count(&compile_fp(ir, fp).code, &[0x48, 0x89, 0xe5]) == 1, rec);
        }
        for n in 8..=14 {
            for slot in [None, Some(256)] {
                let ir = leaf_loop(n, slot);
                let saves_rbp = |fp| {
                    let cf = compile_fp(&ir, fp);
                    let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
                    let cfi_saves = cfi_rows(cfi).iter().any(|r| r.2.iter().any(|&(reg, _)| reg == 6));
                    assert_eq!(cfi_saves, pushes(&cf.code).contains(&5));
                    cfi_saves && count(&cf.code, &[0x48, 0x89, 0xe5]) == 0
                };
                assert!(!saves_rbp(FramePointers::NonLeaf));
                if n >= 12 { assert!(saves_rbp(FramePointers::MayOmit)); }
            }
        }
        // Spilling loop next to cold call saves rbp and aligns the call.
        for n in 12..=17 {
            for slot in [None, Some(8), Some(256)] {
                let ir = leaf_loop(n, slot).replace("block3:\n  t = call @g(r2)\n  return t\n", "block3: cold\n  t = call @g(r2)\n  u = iadd t, r1\n  return u\n");
                let cf = compile_fp(&ir, FramePointers::MayOmit);
                assert_eq!(count(&cf.code, &[0x48, 0x89, 0xe5]), 0);
                let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
                let rows = cfi_rows(cfi);
                assert!(rows.iter().all(|r| r.3 == 7));
                let full = rows.iter().map(|r| r.1).max().unwrap();
                let calls: Vec<u32> = cf.relocs.iter().filter_map(|r| match cf.code[..r.offset as usize] { [.., 0xff, 0x15] => Some(r.offset - 2), [.., 0xe8] => Some(r.offset - 1), _ => None }).collect();
                assert_eq!(calls.len(), 1);
                let at = rows.iter().rev().find(|r| r.0 <= calls[0]).unwrap();
                assert_eq!((at.1, at.1 % 16), (full, 0));
                let push = pushes(&cf.code).iter().position(|&r| r == 5).unwrap();
                assert_eq!(at.2.iter().find(|&&(r, _)| r == 6).unwrap().1, 8 * (push as u64 + 2));
            }
        }
    }

    #[test]
    fn bit_scans_imm8_gating_loop_entry_and_callee_addr_reg() {
        let stop = [0x00, 0x00, 0x01, 0x00];
        let tested = compile_for(LINUX, "func @low(i16) -> i64 export {\nblock0(m: i16):\n  z = iconst.i16 0\n  c = icmp ne m, z\n  brif c, block1, block2\nblock1:\n  t = ctz.i16 m\n  r = uext.i64 t\n  return r\nblock2:\n  k = iconst.i64 99\n  return k\n}\n");
        let any = compile_for(LINUX, "func @low(i16) -> i64 export {\nblock0(m: i16):\n  t = ctz.i16 m\n  r = uext.i64 t\n  return r\n}\n");
        assert!(count(&tested.code, &stop) == 0 && count(&tested.code, &[0x0f, 0xbc]) == 1 && count(&any.code, &stop) == 1);
        for cf in [&tested, &any] { assert_eq!(count(&cf.code, &[0x0f, 0x44]) + count(&cf.code, &[0x0f, 0x45]), 0); }

        for (pred, fixup) in [("uge x, k", 0), ("ult k, x", 0), ("ult x, k", 1), ("ne x, k", 1)] {
            let code = compile_for(LINUX, &format!("func @width(i64) -> i64 export {{\nblock0(x: i64):\n  k = iconst.i64 128\n  c = icmp {pred}\n  brif c, block1, block2\nblock1:\n  n = clz.i64 x\n  return n\nblock2:\n  return k\n}}\n")).code;
            assert_eq!(count(&code, &[0x0f, 0x44]), fixup, "{pred}");
            if pred == "uge x, k" { assert!(!code.windows(3).any(|w| w[0] == 0x83 && w[2] == 127)); }
        }
        for (pred, imm, nar) in [("ult", 128i64, 127u8), ("uge", 128, 127), ("slt", 128, 127), ("sge", 128, 127), ("ule", -129, (-128i8) as u8), ("ugt", -129, (-128i8) as u8), ("sle", -129, (-128i8) as u8), ("sgt", -129, (-128i8) as u8)] {
            let ir = format!("func @bound(i64) -> i64 export {{\nblock0(x: i64):\n  k = iconst.i64 {imm}\n  c = icmp {pred} x, k\n  brif c, block1, block2\nblock1:\n  a = iconst.i64 1\n  return a\nblock2:\n  b = iconst.i64 2\n  return b\n}}\n");
            let orig = (imm as i32).to_le_bytes();
            let has32 = |c: &[u8]| c.windows(6).any(|w| w[0] == 0x81 && w[1] & 0xf8 == 0xf8 && w[2..6] == orig);
            let has8 = |c: &[u8]| c.windows(3).any(|w| w[0] == 0x83 && w[1] & 0xf8 == 0xf8 && w[2] == nar);
            for src in [ir.clone(), ir.replace("export {\n", "export cold {\n")] {
                let c = compile_for(LINUX, &src).code;
                assert!(has32(&c) && !has8(&c));
            }
            for policy in ["s", "z"] {
                let c = compile_for(LINUX, &ir.replace("export {\n", &format!("export {{\n  opt_size {policy}\n"))).code;
                assert!(has8(&c) && !has32(&c));
            }
        }
        for (pred, fixup) in [("uge", 0), ("ult", 1)] {
            let c = compile_for(LINUX, &format!("func @length(i64) -> i32 export {{\nblock0(x: i64):\n  k = iconst.i64 128\n  c = icmp {pred} x, k\n  brif c, block1, block2\nblock1:\n  n = clz.i64 x\n  count = trunc.i32 n\n  bias = iconst.i32 70\n  result = isub bias, count\n  return result\nblock2:\n  one = iconst.i32 1\n  return one\n}}\n")).code;
            assert_eq!((count(&c, &[0x0f, 0xbd]), count(&c, &[0x0f, 0x44]), count(&c, &[63])), (1, fixup, fixup));
        }
        // Loop entry copy-of-test + indirect callee addr in callee-saved reg
        let lp = compile_for(LINUX, "func @f(i64, i64) -> i64 export {\nblock0(n: i64, seed: i64):\n  z = iconst.i64 0\n  jump block1(z, seed)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  k = iconst.i64 3\n  t = imul i, k\n  acc1 = bxor acc, t\n  one = iconst.i64 1\n  i1 = iadd i, one\n  jump block1(i1, acc1)\nblock3:\n  return acc\n}\n").code;
        assert_eq!(lp.windows(3).filter(|w| w[0] & 0xf8 == 0x48 && matches!(w[1], 0x39 | 0x3b) && w[2] >= 0xc0).count(), 2);
        let first = lp.iter().position(|&b| matches!(b, 0x70..=0x7f | 0xeb | 0xe9 | 0x0f)).unwrap();
        assert!(matches!(lp[first], 0x70..=0x7f) || (lp[first] == 0x0f && (0x80..=0x8f).contains(&lp[first + 1])));

        let ind = "decl @g(i64) -> i64 import\nfunc @h(i64) -> i64 local noinline {\nblock0(x: i64):\n  return x\n}\nfunc @twice(i64) -> i64 export {\n  sig0 = (i64) -> i64\nblock0(x: i64):\n  p = symbol_addr @h\n  a = call_indirect sig0, p(x)\n  b = call_indirect sig0, p(a)\n  s = iadd b, x\n  return s\n}\nfunc @around(i64) -> i64 export {\n  sig0 = (i64) -> i64\nblock0(x: i64):\n  p = symbol_addr @h\n  a = call_indirect sig0, p(x)\n  b = call @g(a)\n  c = call_indirect sig0, p(b)\n  s = iadd c, x\n  return s\n}\n";
        for nm in ["twice", "around"] {
            let code = compile_named(LINUX, ind, nm).code;
            let regs: Vec<u8> = (0..code.len().saturating_sub(1)).filter(|&k| code[k] == 0xff && code[k + 1] & 0xf8 == 0xd0).map(|k| (code[k + 1] & 7) | if k > 0 && code[k - 1] == 0x41 { 8 } else { 0 }).collect();
            assert!(regs.len() == 2 && matches!(regs[0], 3 | 12..=15));
        }
    }

    #[test]
    fn elf_leaf_and_record_epilogue_cfi() {
        for (n, fp) in [(11, FramePointers::NonLeaf), (13, FramePointers::MayOmit)] {
            let spill_ir = leaf_loop(n, None);
            assert!(count(&compile_fp(&spill_ir, fp).code, &[0x48, 0x83, 0xc4]) >= 1);
            for ir in [spill_ir, leaf_loop(7, Some(256))] {
                let cf = compile_fp(&ir, fp);
                let code = &cf.code;
                assert_ne!(code[0], 0x55);
                let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
                let rows = cfi_rows(cfi);
                assert!(rows.iter().all(|r| r.3 == 7));
                let full = rows.iter().map(|r| r.1).max().unwrap();
                let pro = rows.iter().find(|r| r.1 == full).unwrap().clone();
                assert!(pro.2.len() >= 2);
                let mut exits = 0;
                for w in rows.windows(2) {
                    let ((_, before, ..), (pc, cfa, saved, _)) = (&w[0], &w[1]);
                    let pc = *pc as usize;
                    if cfa >= before { continue; }
                    let step = before - cfa;
                    if code[pc - 1] & 0xf8 == 0x58 && step == 8 {
                        let reg = (code[pc - 1] & 7) | if code[pc - 2] == 0x41 { 8 } else { 0 };
                        let reg = if reg == 5 { 6 } else { reg };
                        assert!(pro.2.iter().any(|&(r, _)| r == reg) && !saved.iter().any(|&(r, _)| r == reg));
                    } else {
                        let i8ok = code[pc - 4..pc - 1] == [0x48, 0x83, 0xc4] && u64::from(code[pc - 1]) == step;
                        let i32ok = pc >= 7 && code[pc - 7..pc - 4] == [0x48, 0x81, 0xc4] && u64::from(u32::from_le_bytes(code[pc - 4..pc].try_into().unwrap())) == step;
                        assert!(i8ok || i32ok);
                    }
                    if *cfa != 8 { continue; }
                    exits += 1;
                    assert!(saved.is_empty());
                    let len = match code[pc..] { [0xc3, ..] => 1, [0xe9, ..] => 5, [0xff, 0x25, ..] => 6, _ => panic!() };
                    if pc + len < code.len() {
                        let body = rows.iter().rev().find(|r| r.0 <= (pc + len) as u32).unwrap();
                        assert_eq!((body.1, &body.2), (full, &pro.2));
                    }
                }
                assert!(exits >= 2);
            }
        }
        const RECORDS: &str = "decl @g(i64) -> i64 import\nfunc @calls(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 export {\nblock0(n: i64, sel: i64, a2: i64, a3: i64, a4: i64, a5: i64, s6: i64, s7: i64):\n  c1 = call @g(a2)\n  t1 = iadd c1, a3\n  t2 = bxor t1, s6\n  c2 = call @g(t2)\n  u = iadd c2, s7\n  w = bxor u, a4\n  k1 = iconst.i64 1\n  e1 = icmp eq sel, k1\n  brif e1, block1, block2\nblock1:\n  t = call @g(w)\n  return t\nblock2:\n  k2 = iconst.i64 2\n  e2 = icmp eq sel, k2\n  brif e2, block3, block4\nblock3:\n  r = iadd w, a5\n  return r\nblock4:\n  r2 = bxor w, n\n  return r2\n}\nfunc @align(i64, i64) -> i64 export {\n  ss0 = slot 64 align 64\n  sig0 = (i64) -> i64\nblock0(f: i64, x: i64):\n  p = stack_addr ss0\n  store x, p\n  a = call_indirect sig0, f(x)\n  v = load.i64 p\n  b = iadd a, v\n  r = call_indirect sig0, f(b)\n  return r\n}\nfunc @win(i64, i64) -> i64 win64cc export {\nblock0(a: i64, b: i64):\n  r = call @g(a)\n  s = iadd r, b\n  return s\n}\nfunc @win_al(i64, i64) -> i64 win64cc export {\n  ss0 = slot 32 align 32\nblock0(a: i64, b: i64):\n  p = stack_addr ss0\n  store a, p\n  r = call @g(b)\n  v = load.i64 p\n  s = iadd r, v\n  return s\n}\n";
        for (name, exits, saves) in [("calls", 2, 4), ("align", 1, 1), ("win", 1, 12), ("win_al", 1, 12)] {
            let cf = compile_named(LINUX, RECORDS, name);
            let code = &cf.code;
            assert_eq!(code[0], 0x55);
            let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
            let rows = cfi_rows(cfi);
            let body = rows.iter().filter(|r| r.3 == 6).max_by_key(|r| r.2.len()).unwrap().clone();
            assert!(body.1 == 16 && body.2.contains(&(6, 16)) && body.2.len() > saves);
            let mut seen = 0;
            for w in rows.windows(2) {
                let (before, row) = (&w[0], &w[1]);
                let pc = row.0 as usize;
                if before.3 == 6 && row.3 == 6 && row.2.len() < before.2.len() {
                    let gone: Vec<u8> = before.2.iter().map(|s| s.0).filter(|&r| !row.2.iter().any(|s| s.0 == r)).collect();
                    assert!(row.1 == 16 && gone.len() <= 1 && row.2.len() + gone.len() == before.2.len());
                    match gone[..] {
                        [r] if r < 16 => {
                            let enc = match r { 3 => 3, 4 => 6, 5 => 7, _ => r };
                            let pop = (code[pc - 1] & 7) | if code[pc - 2] == 0x41 { 8 } else { 0 };
                            assert!(code[pc - 1] & 0xf8 == 0x58 && pop == enc);
                        }
                        [r] => assert!((23..=32).contains(&r)),
                        _ => {}
                    }
                } else if before.3 == 6 && row.3 == 7 {
                    assert!(code[pc - 1] == 0x5d && row.1 == 8 && row.2.is_empty());
                    let len = match code[pc..] { [0xc3, ..] => 1, [0xe9, ..] => 5, [0xff, 0x25, ..] => 6, [0xff, m, ..] if m & 0xf8 == 0xe0 => 2, [0x41, 0xff, m, ..] if m & 0xf8 == 0xe0 => 3, _ => panic!() };
                    seen += 1;
                    if pc + len < code.len() {
                        let nx = rows.iter().rev().find(|r| r.0 as usize <= pc + len).unwrap();
                        assert_eq!((nx.1, &nx.2, nx.3), (16, &body.2, 6));
                    }
                }
            }
            assert!(seen >= exits);
        }
    }

    #[test]
    fn leaf_probes_biased_base_short_spills_and_mem_dec() {
        let slot_leaf = |sz: u32| format!("func @slot(i64) -> i64 export {{\n  ss0 = slot {sz} align 8\nblock0(x: i64):\n  p = stack_addr ss0\n  store x, p\n  y = load.i64 p\n  return y\n}}\n");
        for (sz, probed) in [(1000, false), (1100, true), (4000, true), (4072, true)] {
            let cf = compile_for(LINUX, &slot_leaf(sz));
            assert!(cf.code[0] != 0x55 && count(&cf.code, &[0x85, 0x24, 0x24]) == usize::from(probed));
        }
        assert_eq!(compile_for(LINUX, &slot_leaf(4096)).code[0], 0x55);

        // Spilled loop branches on memory decrement flags
        let dec = compile_for(LINUX, &leaf_loop(24, None).replace("c = icmp ult i1, n", "old = load.i64 n\n  next = isub old, one\n  store next, n\n  c = icmp ne next, z")).code;
        let (d8, d32) = frame_disps(&dec);
        assert!(d8 + d32 > 10 && dec.windows(5).any(|w| w[0] & 0xf8 == 0x48 && w[1] == 0xff && w[2] & 0xf8 == 0x08 && (matches!(w[3], 0x74 | 0x75) || (w[3] == 0x0f && matches!(w[4], 0x84 | 0x85)))));

        // Biased frame base in -Os/-Oz only
        let large = leaf_loop(24, None);
        for src in [large.clone(), large.replace("export {\n", "export cold {\n")] {
            let cf = compile_fp(&src, FramePointers::MayOmit);
            let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
            assert!(cf.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]) && !cfi_ops(cfi).iter().any(|(op, a)| *op == 0x0c && a.first() == Some(&6)));
        }
        let ir18 = leaf_loop(18, None);
        for policy in ["s", "z"] {
            let sized = ir18.replace("export {\n", &format!("export {{\n  opt_size {policy}\n"));
            let (cf, fixed) = (compile_fp(&sized, FramePointers::MayOmit), compile_fp(&sized, FramePointers::Always));
            let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
            let ops = cfi_ops(cfi);
            assert!(cf.code.starts_with(&[0x55, 0x48, 0x8d, 0x6c, 0x24, 0xa0]) && ops.contains(&(0x0c, vec![6, 112])) && ops.contains(&(0x0c, vec![7, 8])) && frame_disps(&cf.code).1 == 0 && fixed.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]) && cf.code.len() < fixed.code.len());
        }
        // Large slot fields biased base across a call
        let fields = "decl @use(i64) import\nfunc @fields(i64) -> i64 export {\n  ss0 = slot 4096 align 8\nblock0(x: i64):\n  p = stack_addr ss0\n  store x, p+3888\n  store x, p+3952\n  call @use(p)\n  a = load.i64 p+3888\n  b = load.i64 p+3952\n  sum = iadd a, b\n  return sum\n}\n";
        let live = fields.replace("return sum", "r = iadd sum, x\n  return r");
        for src in [fields, live.as_str()] {
            let cf = compile_fp(src, FramePointers::MayOmit);
            let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
            assert!(cf.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]) && !cfi_ops(cfi).iter().any(|(op, a)| *op == 0x0c && a.first() == Some(&6)));
        }
        for policy in ["s", "z"] {
            let s1 = fields.replace("export {\n", &format!("export {{\n  opt_size {policy}\n"));
            let (cf, fx) = (compile_fp(&s1, FramePointers::MayOmit), compile_fp(&s1, FramePointers::NonLeaf));
            let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
            assert!(cf.code.len() < fx.code.len() && cfi_ops(cfi).contains(&(0x0c, vec![6, 136])) && fx.code.starts_with(&[0x55, 0x48, 0x89, 0xe5]));
            let s2 = live.replace("export {\n", &format!("export {{\n  opt_size {policy}\n"));
            let cf2 = compile_fp(&s2, FramePointers::MayOmit);
            let UnwindInfo::DwarfCfi(cfi2) = &cf2.unwind else { panic!() };
            assert!(cf2.code.starts_with(&[0x55, 0x48, 0x8d, 0x6c, 0x24, 0x80]) && count(&cf2.code, &[0x48, 0x8d, 0x65, 0x78]) == 1 && cfi_ops(cfi2).contains(&(0x0c, vec![6, 144])));
        }
        // Short displacements for leaf spills
        for slot in [None, Some(256)] {
            for n in 6..=18 {
                let cf = compile_for(LINUX, &leaf_loop(n, slot));
                let ((d8, d32), fp) = (frame_disps(&cf.code), cf.code[0] == 0x55);
                if n == 6 || (n == 7 && slot.is_none()) { assert!(!fp); }
                if n >= 15 { assert!(fp && d8 >= 2 * n); }
                assert!(d32 <= if slot.is_some() { 2 } else { 0 });
            }
            for n in 6..=28 {
                let cf = compile_fp(&leaf_loop(n, slot), FramePointers::MayOmit);
                let ((d8, d32), fp) = (frame_disps(&cf.code), cf.code[0] == 0x55);
                assert_eq!(fp, n >= 21);
                if n >= 15 { assert!(d8 > n); }
                assert!(d32 <= usize::from(!fp && n >= 16) * 2 + usize::from(slot.is_some()) * 2);
            }
        }
    }

    #[test]
    fn frameless_rbp_loops_stack_clash_probes_and_byte_scan() {
        // Frameless loop calls use rbp as 6th callee-saved GPR.
        let cf = compile_fp("decl @use(i64, i64, i64, i64, i64, i64) -> i64 import\nfunc @loop_call(i64, i64, i64, i64, i64, i64, i64) -> i64 export {\nblock0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):\n  z = iconst.i64 0\n  jump block1(z, a, b, c, d, e, f)\nblock1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  t = call @use(s0, s1, s2, s3, s4, s5)\n  one = iconst.i64 1\n  ni = iadd i, one\n  n0 = iadd s0, t\n  n1 = iadd s1, t\n  n2 = iadd s2, t\n  n3 = iadd s3, t\n  n4 = iadd s4, t\n  n5 = iadd s5, t\n  jump block1(ni, n0, n1, n2, n3, n4, n5)\nblock3:\n  r0 = iadd s0, s1\n  r1 = iadd r0, s2\n  r2 = iadd r1, s3\n  r3 = iadd r2, s4\n  r4 = iadd r3, s5\n  return r4\n}\n", FramePointers::MayOmit);
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!() };
        let ops = cfi_ops(cfi);
        assert!(count(&cf.code, &[0x48, 0x89, 0xe5]) == 0 && cf.code.starts_with(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x55]) && ops.iter().any(|(op, a)| *op == 0x86 && a[0] * 8 == 56) && ops.iter().any(|(op, _)| *op == 0xc6) && ops.iter().all(|(op, _)| !matches!(op, 0x0c | 0x0d)));

        // Top-down stack-clash probing for 4 KiB..20 KiB frameless rbp loops
        let mov_neg = [0x49u8, 0xc7, 0xc3, 0x00, 0xf0, 0xff, 0xff];
        for sz in [4096u32, 6144, 8192, 12288, 14336, 20480] {
            let cf = compile_fp(&frameless_rbp_loop_with_slot(&format!("p{sz}"), sz), FramePointers::MayOmit);
            let c = &cf.code;
            assert!(count(c, &[0x48, 0x89, 0xe5]) == 0 && count(c, &[0x49, 0x81, 0xc3, 0x00, 0x10, 0x00, 0x00]) == 0 && count(c, &[0x49, 0x89, 0xe3]) == 0);
            let mut p = c.windows(7).position(|w| w == mov_neg).unwrap() + 7;
            assert_eq!(&c[p..p + 14], &[0x4e, 0x85, 0x1c, 0x1c, 0x49, 0x81, 0xeb, 0x00, 0x10, 0x00, 0x00, 0x49, 0x81, 0xfb]);
            let neg_loc = i32::from_le_bytes(c[p + 14..p + 18].try_into().unwrap());
            p += 18;
            assert_eq!(&c[p..p + 5], &[0x7d, 0xec, 0x48, 0x81, 0xec]);
            let locals = i32::from_le_bytes(c[p + 5..p + 9].try_into().unwrap());
            p += 9;
            assert!(locals >= sz as i32 && neg_loc == -locals);
            let tail = c.get(p..p + 3) == Some(&[0x85, 0x24, 0x24][..]);
            assert_eq!(tail, (locals as u32) % 4096 > 1024);
            if sz == 20480 { assert!(count(c, &[0x48, 0x81, 0xec]) == 1 && prologue_cfa(&cf).0.last().is_some_and(|&o| o > 20480)); }
        }
        // Cases that keep the frame record: >=64 KiB, huge, no-rbp large, over-aligned, -Os/-Oz, outside call, stack-heavy
        let simple_loop = |slot: &str| format!("decl @use(i64) -> i64 import\nfunc @f(i64) export {{\n  ss0 = {slot}\nblock0(n: i64):\n  p = stack_addr ss0\n  store n, p\n  z = iconst.i64 0\n  jump block1(z)\nblock1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  t = call @use(i)\n  store t, p\n  one = iconst.i64 1\n  ni = iadd i, one\n  jump block1(ni)\nblock3:\n  return\n}}\n");
        for ir in [frameless_rbp_loop_with_slot("p64k", 65536), simple_loop("slot 8192 align 8"), simple_loop("slot 32 align 32"), simple_loop("slot 2000000000 align 8")] {
            let c = compile_fp(&ir, FramePointers::MayOmit).code;
            assert!(c[0] == 0x55 && has(&c, &[0x48, 0x89, 0xe5]));
        }
        // Register-heavy small loop still allocates rbp
        let mut heavy = String::from("decl @use(i64, i64, i64, i64, i64, i64) -> i64 import\nfunc @heavy_loop(i64, i64, i64, i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 64 align 8\nblock0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):\n  p = stack_addr ss0\n  store n, p\n  z = iconst.i64 0\n  jump block1(z, a, b, c, d, e, f)\nblock1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  t = call @use(s0, s1, s2, s3, s4, s5)\n  v0 = iadd s0, t\n");
        for k in 1..=120 { heavy += &format!("  v{k} = {} v{}, {}\n", if k % 2 == 1 { "bxor" } else { "iadd" }, k - 1, ["s0", "s1", "s2", "s3", "s4", "s5"][k % 6]); }
        heavy += "  store v120, p\n  one = iconst.i64 1\n  ni = iadd i, one\n  n0 = iadd s0, v120\n  n1 = iadd s1, t\n  n2 = iadd s2, t\n  n3 = iadd s3, t\n  n4 = iadd s4, t\n  n5 = iadd s5, t\n  jump block1(ni, n0, n1, n2, n3, n4, n5)\nblock3:\n  ld = load.i64 p\n  r0 = iadd s0, s1\n  r1 = iadd r0, s2\n  r2 = iadd r1, s3\n  r3 = iadd r2, s4\n  r4 = iadd r3, s5\n  r5 = iadd r4, ld\n  return r5\n}\n";
        let hc = compile_fp(&heavy, FramePointers::MayOmit);
        let UnwindInfo::DwarfCfi(hcfi) = &hc.unwind else { panic!() };
        assert!(count(&hc.code, &[0x48, 0x89, 0xe5]) == 0 && hc.code.starts_with(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x55]) && cfi_ops(hcfi).iter().any(|(op, a)| *op == 0x86 && a[0] * 8 == 56));

        // -Os/-Oz, outside call, and stack-heavy loop keep frame record
        for opt in [forge_ir::OptSize::Size, forge_ir::OptSize::MinSize] {
            let mut m = parse_verify(&frameless_rbp_loop_with_slot("oz", 160));
            m.bodies.iter_mut().find_map(|b| b.as_mut()).unwrap().opt_size = opt;
            let isa = forge_x86_64::X64Isa::new(Triple::parse(LINUX).unwrap()).with_frame_pointers(FramePointers::MayOmit);
            let cf = isa.compile_function(&m.decls, m.defined_funcs().next().unwrap().1, &mut CodegenContext::default()).unwrap();
            assert!(cf.code[0] == 0x55 && (has(&cf.code, &[0x48, 0x89, 0xe5]) || has(&cf.code, &[0x48, 0x8d, 0x6c, 0x24])));
        }
        let outside = compile_fp("decl @setup(i64) -> i64 import\nfunc @outside_call(i64, i64, i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 160 align 8\nblock0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64):\n  p = stack_addr ss0\n  t = call @setup(n)\n  store t, p\n  store a, p+8\n  store b, p+16\n  store c, p+24\n  store d, p+32\n  store e, p+40\n  store t, p+48\n  store a, p+56\n  store b, p+64\n  store c, p+72\n  z = iconst.i64 0\n  jump block1(z, a, b, c, d, e)\nblock1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  one = iconst.i64 1\n  ni = iadd i, one\n  n0 = iadd s0, s1\n  n1 = iadd s1, s2\n  n2 = iadd s2, s3\n  n3 = iadd s3, s4\n  n4 = iadd s4, t\n  jump block1(ni, n0, n1, n2, n3, n4)\nblock3:\n  l0 = load.i64 p\n  l1 = load.i64 p+8\n  l2 = load.i64 p+16\n  r0 = iadd s0, s1\n  r1 = iadd r0, s2\n  r2 = iadd r1, s3\n  r3 = iadd r2, s4\n  r4 = iadd r3, l0\n  r5 = iadd r4, l1\n  r6 = iadd r5, l2\n  return r6\n}\n", FramePointers::MayOmit).code;
        assert!(outside[0] == 0x55 && has(&outside, &[0x48, 0x89, 0xe5]));
        let sheavy = compile_fp("decl @use(i64, i64, i64, i64, i64, i64) -> i64 import\nfunc @stack_heavy(i64, i64, i64, i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 192 align 8\nblock0(n: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64):\n  p = stack_addr ss0\n  store a, p\n  store b, p+8\n  store c, p+16\n  store d, p+24\n  store e, p+32\n  store f, p+40\n  store n, p+48\n  store a, p+56\n  store b, p+64\n  store c, p+72\n  store d, p+80\n  store e, p+88\n  z = iconst.i64 0\n  jump block1(z, a, b, c, d, e, f)\nblock1(i: i64, s0: i64, s1: i64, s2: i64, s3: i64, s4: i64, s5: i64):\n  go = icmp ult i, n\n  brif go, block2, block3\nblock2:\n  t = call @use(s0, s1, s2, s3, s4, s5)\n  one = iconst.i64 1\n  ni = iadd i, one\n  n0 = iadd s0, t\n  n1 = iadd s1, t\n  n2 = iadd s2, t\n  n3 = iadd s3, t\n  n4 = iadd s4, t\n  n5 = iadd s5, t\n  jump block1(ni, n0, n1, n2, n3, n4, n5)\nblock3:\n  l0 = load.i64 p\n  l1 = load.i64 p+8\n  l2 = load.i64 p+16\n  l3 = load.i64 p+24\n  l4 = load.i64 p+32\n  l5 = load.i64 p+40\n  l6 = load.i64 p+48\n  l7 = load.i64 p+56\n  r0 = iadd s0, s1\n  r1 = iadd r0, s2\n  r2 = iadd r1, s3\n  r3 = iadd r2, s4\n  r4 = iadd r3, s5\n  r5 = iadd r4, l0\n  r6 = iadd r5, l1\n  r7 = iadd r6, l2\n  r8 = iadd r7, l3\n  r9 = iadd r8, l4\n  r10 = iadd r9, l5\n  r11 = iadd r10, l6\n  r12 = iadd r11, l7\n  return r12\n}\n", FramePointers::MayOmit).code;
        assert!(sheavy[0] == 0x55 && has(&sheavy, &[0x48, 0x89, 0xe5]));

        // Byte scan with 9 loop-carried values keeps counters in registers (#1485)
        let scan = compile_fp("func @scan(i64, i64, i64, i64, i64, i64, i64) -> i64, i64 export {\nblock0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64, v6: i64):\n  v10 = iconst.i64 0\n  v11 = iconst.i64 -1\n  v12 = iadd v1, v0\n  jump block1(v0, v10, v10, v10, v11, v10, v10, v10, v10, v10)\nblock1(v13: i64, v14: i64, v15: i64, v16: i64, v17: i64, v18: i64, v19: i64, v20: i64, v21: i64, v22: i64):\n  v23 = icmp eq v12, v13\n  brif v23, block10, block2\nblock2:\n  v24 = iconst.i64 1\n  v25 = iadd v13, v24\n  v26 = load.i8 notrap aligned v25-1\n  v27 = uext.i64 v26\n  v28 = icmp eq v20, v27\n  brif v28, block1(v25, v14, v15, v16, v17, v18, v19, v20, v21, v22), block3\nblock3:\n  v29 = imul v4, v20\n  v30 = iadd v29, v27\n  v31 = icmp ugt v3, v30\n  brif v31, block4, block12\nblock4:\n  v32 = iconst.i64 2\n  v33 = ishl v30, v32\n  v34 = iadd v2, v33\n  v35 = load.i32 notrap aligned v34\n  v36 = trunc.i16 v35\n  v37 = iconst.i16 65535\n  v38 = icmp eq v36, v37\n  brif v38, block9, block5\nblock5:\n  v39 = iconst.i32 16\n  v40 = ushr v35, v39\n  v41 = uext.i64 v36\n  brif v40, block6, block8(v10)\nblock6:\n  v42 = uext.i64 v40\n  v43 = iadd v11, v42\n  v44 = icmp ugt v6, v43\n  brif v44, block7, block11\nblock7:\n  v45 = ishl v43, v32\n  v46 = iadd v5, v45\n  v47 = load.i32 notrap aligned v46\n  v48 = uext.i64 v47\n  jump block8(v48)\nblock8(v49: i64):\n  v50 = iadd v41, v49\n  v51 = iadd v14, v50\n  v52 = umin v17, v50\n  v53 = icmp ult v21, v50\n  v54 = isub v50, v21\n  v55 = isub v21, v50\n  v56 = select v53, v54, v55\n  v57 = iadd v19, v56\n  v58 = icmp ne v21, v50\n  v59 = uext.i64 v58\n  v60 = iadd v18, v59\n  v61 = umax v15, v50\n  v62 = iconst.i64 128\n  v63 = icmp ult v50, v62\n  v64 = iadd v22, v24\n  v65 = select v63, v64, v10\n  v66 = umax v16, v65\n  jump block1(v25, v51, v61, v66, v52, v60, v57, v27, v50, v65)\nblock9:\n  return v10, v10\nblock10:\n  v67 = iadd v14, v15\n  v68 = iadd v16, v67\n  v69 = iadd v17, v68\n  v70 = iadd v18, v69\n  v71 = iadd v19, v70\n  return v12, v71\nblock11: cold\n  return v43, v6\nblock12: cold\n  return v30, v3\n}\n", FramePointers::MayOmit).code;
        assert!(scan.starts_with(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x55]));
        let turn = scan.windows(2).position(|w| w == [0x0f, 0xb6]).expect("movzx");
        let moves = |op: u8| scan[turn..].windows(4).filter(|w| w[0] & 0xfb == 0x48 && w[1] == op && matches!(w[2] & 0xc7, 0x04 | 0x44) && w[3] == 0x24).count();
        assert!(moves(0x89) <= 2 && moves(0x8b) <= 6);
    }
}

// ========================================================================= MSVC C++ EH Funclets

mod funclets {
    use super::*;
    use forge_ir::Module;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};

    const DECLS: &str = "unwind\ndecl @thrower(i64) -> i64 import\ndecl @note(i64) import nounwind\ndecl @_Unwind_Resume(ptr) import cold\n";
    const FUNCLET_ENTRY: [u8; 6] = [0x48, 0x89, 0x54, 0x24, 0x10, 0x55];
    const MOV_RBP_RDX: [u8; 3] = [0x48, 0x89, 0xD5];

    const CLEANUP: &str = "func @cleanup(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 100\n  v2 = iadd v0, v1\n  v3 = call @thrower(v0)\n  invoke block1, unwind block2\nblock1:\n  v4 = iadd v3, v2\n  return v4\nblock2: cold\n  v5 = landingpad\n  call @note(v2)\n  call @_Unwind_Resume(v5)\n  trap 1\n}\n";
    const SHARED_PANIC: &str = "func @shared_panic(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = call @thrower(v0)\n  invoke block1, unwind block4\nblock1:\n  brif v1, block2, block3\nblock2: cold\n  v10 = call @thrower(v1)\n  invoke block6, unwind block7\nblock3:\n  return v2\nblock4: cold\n  v3 = landingpad\n  call @note(v0)\n  brif v1, block2, block5(v3)\nblock5(v4: ptr): cold\n  call @_Unwind_Resume(v4)\n  trap 1\nblock6: cold\n  trap 1\nblock7: cold\n  v5 = landingpad\n  jump block5(v5)\n}\n";
    const CATCHER: &str = "func @catcher(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 1000\n  v2 = iadd v0, v1\n  v3 = call @thrower(v0)\n  invoke block1, catch block2\nblock1:\n  return v3\nblock2: cold\n  v5 = landingpad\n  call @note(v2)\n  v7 = iconst.i64 -1\n  return v7\n}\n";
    const SYSV64_TWO_CLEANUPS: &str = "func @sysv_cleanups(i64) -> i64 sysv64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 100\n  v2 = iadd v0, v1\n  v3 = call @thrower(v0)\n  invoke block1, unwind block3\nblock1:\n  v4 = iconst.i64 200\n  v5 = iadd v3, v4\n  v6 = call @thrower(v5)\n  invoke block2, unwind block4\nblock2:\n  v7 = iadd v6, v2\n  return v7\nblock3: cold\n  v8 = landingpad\n  call @note(v2)\n  call @_Unwind_Resume(v8)\n  trap 1\nblock4: cold\n  v9 = landingpad\n  call @note(v5)\n  call @_Unwind_Resume(v9)\n  trap 1\n}\n";
    const TRY_IN_CATCH: &str = "func @nested(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  v2 = call @thrower(v0)\n  invoke block1, catch block2\nblock1:\n  return v2\nblock2: cold\n  v3 = landingpad\n  v4 = call @thrower(v1)\n  invoke block3, catch block4\nblock3: cold\n  v5 = iadd v4, v0\n  return v5\nblock4: cold\n  v6 = landingpad\n  call @note(v1)\n  v7 = iconst.i64 -2\n  return v7\n}\n";
    const SIBLING_CALLS: &str = "  x = call @thrower(a)\n  invoke block1, catch block3\nblock1:\n  y = call @thrower(b)\n  invoke block2, catch block4\nblock3: cold\n  e = landingpad\n  z = call @thrower(b)\n  invoke block9, unwind block5\nblock4: cold\n  f = landingpad\n  w = call @thrower(a)\n  invoke block9, unwind block6\n";
    const SHARED_RESUME: &str = "block5: cold\n  g = landingpad\n  jump block7(g)\nblock6: cold\n  h = landingpad\n  jump block7(h)\nblock7(p: ptr): cold\n  call @note(a)\n  call @_Unwind_Resume(p)\n  invoke block9, catch block8\nblock9: cold\n  trap 1\nblock8: cold\n  i = landingpad\n";
    const STACK_PROTECTED_PARENT: &str = "func @guarded(i64) -> i64 export {\n  stack_protector all\n  ss0 = slot 16 align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  store v0, v1\n  v2 = call @thrower(v0)\n  invoke block1, unwind block2\nblock1:\n  v3 = load.i64 v1\n  v4 = iadd v2, v3\n  return v4\nblock2: cold\n  v5 = landingpad\n  v6 = load.i64 v1\n  call @note(v6)\n  call @_Unwind_Resume(v5)\n  trap 1\n}\n";
    const KEEP_BOTH: &str = "decl @fill(ptr, i64) import\nfunc @keep_both(i64) -> i64 export {\n  ss0 = slot 4096 align 8\n  ss1 = slot 4096 align 8\nblock0(v0: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  p1 = stack_addr ss1\n  call @fill(p1, v0)\n  invoke block1, catch block2\nblock1:\n  v1 = load.i64 p1\n  return v1\nblock2: cold\n  lp = landingpad\n  v2 = load.i64 p0\n  return v2\n}\n";

    fn module(body: &str) -> Module { parse_verify(&format!("{DECLS}{body}")) }
    fn compile_w(m: &Module, name: &str, fast: bool) -> Result<CompiledFunction, CodegenError> {
        compile_mod_fast(m, Some(name), WIN64, fast)
    }
    fn parts(cf: &CompiledFunction) -> (u32, &[Win64Range], &CxxFuncInfo) {
        let UnwindInfo::WindowsX64 { code_len, ranges, cxx: Some(cxx), .. } = &cf.unwind else { panic!("{:?}", cf.unwind) };
        assert!(cf.lsda.is_empty());
        (*code_len, ranges, cxx)
    }
    fn calls_to(m: &Module, cf: &CompiledFunction, name: &str) -> Vec<u32> {
        let id = m.decls.func_by_name(name).unwrap();
        cf.relocs.iter().filter(|r| r.target == RelocTarget::Func(id) && r.kind == RelocKind::X86CallPc32).map(|r| r.offset - 1).collect()
    }
    fn jmp_target(code: &[u8], at: u32) -> u32 {
        assert_eq!(code[at as usize], 0xE9);
        (at as i64 + 5 + i32::from_le_bytes(code[at as usize + 1..at as usize + 5].try_into().unwrap()) as i64) as u32
    }
    fn shared_landing(m: &Module, cf: &CompiledFunction) -> usize {
        let (parent_len, ranges, cxx) = parts(cf);
        let start = cxx.try_blocks.last().unwrap().handlers[0].handler;
        let h = ranges.iter().find(|r| r.start == start).unwrap();
        let id = m.decls.func_by_name("siblings").unwrap();
        let l = cf.relocs.iter().find(|r| r.target == RelocTarget::Func(id) && r.kind == RelocKind::X86PcRel32 && (start..h.end).contains(&r.offset)).unwrap();
        assert!((1..i64::from(parent_len)).contains(&l.addend));
        l.addend as usize
    }
    fn xmm_catch_ir() -> String {
        let mut s = String::from("func @xmm_catch(i64, f64, f64) -> f64 export {\nblock0(v0: i64, v1: f64, v2: f64):\n  v3 = call @thrower(v0)\n  invoke block1, catch block2\nblock1:\n  return v1\nblock2: cold\n  v4 = landingpad\n");
        for k in 0..8 { s += &format!("  fk{k} = fconst.f64 {:#x}\n  x{k} = fmul v1, fk{k}\n  y{k} = fadd x{k}, v2\n", (k as f64 + 1.5).to_bits()); }
        s += "  call @note(v0)\n";
        let mut acc = String::from("y0");
        for k in 1..8 { s += &format!("  acc{k} = fadd {acc}, y{k}\n"); acc = format!("acc{k}"); }
        s + &format!("  return {acc}\n}}\n")
    }
    fn large_catch_ir() -> String {
        let mut s = String::from("func @big_catch(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @thrower(v0)\n  invoke block1, catch block2\nblock1:\n  return v1\nblock2: cold\n  v2 = landingpad\n");
        for k in 0..530 { s += &format!("  c{k} = iconst.i64 {}\n  w{k} = iadd v0, c{k}\n", k + 7); }
        s += "  call @note(v0)\n";
        let mut acc = String::from("w0");
        for k in 1..530 { s += &format!("  s{k} = iadd {acc}, w{k}\n"); acc = format!("s{k}"); }
        s + &format!("  return {acc}\n}}\n")
    }
    fn dispatch_48_ir() -> String {
        let arms = 48usize;
        let mut s = String::from("decl @make_pair(ptr sret, i64) import\ndecl @mutate(ptr, i64) import\ndecl @drop_state(ptr) import\nfunc @dispatch_48(i64) -> i64 export {\n");
        for k in 0..arms { s += &format!("  ss{} = slot 65536 align 8\n  ss{} = slot 32768 align 8\n  ss{} = slot 32768 align 8\n", k * 3, k * 3 + 1, k * 3 + 2); }
        let exit = arms * 3 + 1;
        let cases: Vec<String> = (0..arms).map(|k| format!("{k}: block{}", k * 3 + 1)).collect();
        s += &format!("block0(v0: i64):\n  z = iconst.i64 0\n  switch v0, block{exit}(z) [{}]\n", cases.join(", "));
        for k in 0..arms {
            let ((st, sa, sb), (ba, bc, bcl)) = ((k * 3, k * 3 + 1, k * 3 + 2), (k * 3 + 1, k * 3 + 2, k * 3 + 3));
            s += &format!("block{ba}:\n  lifetime_start ss{st}\n  k{k} = iconst.i64 {k}\n  pt{k} = stack_addr ss{st}\n  call @make_pair(pt{k}, k{k})\n  lifetime_start ss{sa}\n  pa{k} = stack_addr ss{sa}\n  sz{k} = iconst.i64 32768\n  memcpy pa{k}, pt{k}, sz{k}\n  lifetime_start ss{sb}\n  pb{k} = stack_addr ss{sb}\n  ptb{k} = stack_addr ss{st}+32768\n  memcpy pb{k}, ptb{k}, sz{k}\n  lifetime_end ss{st}\n  call @mutate(pa{k}, k{k})\n  invoke block{bc}, unwind block{bcl}\nblock{bc}:\n  la{k} = load.i64 pa{k}\n  lb{k} = load.i64 pb{k}\n  r{k} = iadd la{k}, lb{k}\n  call @drop_state(pb{k})\n  call @drop_state(pa{k})\n  lifetime_end ss{sb}\n  lifetime_end ss{sa}\n  jump block{exit}(r{k})\nblock{bcl}: cold\n  lp{k} = landingpad\n  call @drop_state(pb{k})\n  call @drop_state(pa{k})\n  call @_Unwind_Resume(lp{k})\n  trap 1\n");
        }
        s + &format!("block{exit}(res: i64):\n  return res\n}}\n")
    }

    #[test]
    fn cleanup_shared_panic_catch_rust_panic_and_refused_shapes() {
        // Cleanup funclet + selector stub
        let m = module(CLEANUP);
        let cf = compile_w(&m, "cleanup", false).unwrap();
        let (plen, ranges, cxx) = parts(&cf);
        let [fl, entry] = ranges else { panic!("{ranges:?}") };
        assert!(cf.code.starts_with(&[0x55, 0x48, 0x89, 0xE5]) && cf.code[..plen as usize].windows(8).any(|w| w[..3] == [0x48, 0xC7, 0x45] && w[4..] == [0xFE, 0xFF, 0xFF, 0xFF]));
        assert!(!fl.handler && !entry.handler && fl.start % 16 == 0 && cf.code[fl.start as usize..].starts_with(&FUNCLET_ENTRY) && has(&cf.code[fl.start as usize..fl.end as usize], &MOV_RBP_RDX));
        assert!(cf.code[entry.start as usize..].starts_with(&[0xB9, 0, 0, 0, 0]) && jmp_target(&cf.code, entry.start + 5) == fl.start && entry.record == [1, 0, 0, 0]);
        let [call] = calls_to(&m, &cf, "thrower")[..] else { panic!() };
        let [note] = calls_to(&m, &cf, "note")[..] else { panic!() };
        assert!(cxx.unwind_map.len() == 1 && (cxx.unwind_map[0].to_state, cxx.unwind_map[0].action) == (-1, Some(entry.start)) && cxx.try_blocks.is_empty() && cxx.ip_to_state == [(0, -1), (call + 1, 0), (call + 6, -1)] && (fl.start..fl.end).contains(&note));

        // Shared panic path copied into cleanup funclet
        let ms = module(SHARED_PANIC);
        let cfs = compile_w(&ms, "shared_panic", false).unwrap();
        let (splen, sranges, scxx) = parts(&cfs);
        let [sfl, se0, se1] = sranges else { panic!() };
        assert!(!sfl.handler && !se0.handler && !se1.handler && cfs.code[sfl.start as usize..].starts_with(&FUNCLET_ENTRY) && scxx.unwind_map.len() == 2 && scxx.unwind_map.iter().all(|s| s.to_state == -1 && s.action.is_some()) && scxx.try_blocks.is_empty());
        let (pc, fc): (Vec<u32>, Vec<u32>) = calls_to(&ms, &cfs, "thrower").into_iter().partition(|&c| c < splen);
        assert!(pc.len() == 2 && fc.len() == 1 && (sfl.start..sfl.end).contains(&fc[0]) && pc.iter().all(|&c| scxx.ip_to_state.iter().rev().find(|&&(ip, _)| ip <= c + 1).unwrap().1 >= 0));

        // Catch-all funclet returning landing address in parent
        let mc = module(CATCHER);
        let cfc = compile_w(&mc, "catcher", false).unwrap();
        let (cplen, cranges, ccxx) = parts(&cfc);
        let [cfl] = cranges else { panic!() };
        let [t] = &ccxx.try_blocks[..] else { panic!() };
        let [ccall] = calls_to(&mc, &cfc, "thrower")[..] else { panic!() };
        assert!(cfl.handler && cfc.code[cfl.start as usize..].starts_with(&FUNCLET_ENTRY) && (t.try_low, t.try_high, t.catch_high) == (0, 0, 1));
        assert_eq!(t.handlers, [CxxHandler { adjectives: 0x40, type_descriptor: None, catch_obj: 0, handler: cfl.start, frame: 56 }]);
        assert_eq!(ccxx.ip_to_state, [(0, -1), (ccall + 1, 0), (ccall + 6, -1), (cfl.start, 1)]);
        let cid = mc.decls.func_by_name("catcher").unwrap();
        let [land] = cfc.relocs.iter().filter(|r| r.target == RelocTarget::Func(cid)).collect::<Vec<_>>()[..] else { panic!() };
        assert!(land.kind == RelocKind::X86PcRel32 && (cfl.start..cfl.end).contains(&land.offset) && land.addend > ccall as i64 + 5 && land.addend < cplen as i64);

        // Rust panic catch by reference + catch(...) null stub
        let rsrc = "data @??_7type_info@@6B@ import rodata align 8 = \"\"\ndata @__forge_eh_catch_typeinfo weak rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00rust_panic\\00\" reloc 0 @??_7type_info@@6B@\nfunc @catcher(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @thrower(v0)\n  invoke block1, catch block2\nblock1:\n  return v1\nblock2: cold\n  v2 = landingpad\n  v3 = load.i64 v2\n  return v3\n}\n";
        let mr = module(rsrc);
        let cfr = compile_w(&mr, "catcher", false).unwrap();
        let (_, rranges, rcxx) = parts(&cfr);
        let [body, stub] = rranges else { panic!() };
        let [by_ref, all] = &rcxx.try_blocks[0].handlers[..] else { panic!() };
        assert!(body.handler && stub.handler && (by_ref.adjectives, by_ref.type_descriptor, by_ref.handler) == (8, mr.decls.data_by_name("__forge_eh_catch_typeinfo"), body.start) && by_ref.catch_obj > 0);
        assert!((all.adjectives, all.type_descriptor, all.handler, all.frame) == (0x40, None, stub.start, by_ref.frame) && cfr.code[stub.start as usize..].starts_with(&[0x48, 0xC7, 0x82]) && cfr.code[stub.start as usize + 3..stub.start as usize + 11] == [by_ref.catch_obj.to_le_bytes(), [0; 4]].concat()[..] && jmp_target(&cfr.code, stub.start + 11) == body.start);
        assert!(rcxx.ip_to_state.contains(&(body.start, 1)) && rcxx.ip_to_state.contains(&(stub.start, -1)));
        assert!(compile_w(&module(&rsrc[rsrc.find("func @").unwrap()..]), "catcher", false).unwrap_err().to_string().contains("__forge_eh_catch_typeinfo"));

        // Refused cleanup->catch merge & i128 legalization across outlined pieces
        let bad = module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @thrower(v0)\n  invoke block1, unwind block2\nblock1:\n  v2 = call @thrower(v1)\n  invoke block3, catch block4\nblock3:\n  return v2\nblock2: cold\n  v3 = landingpad\n  call @note(v0)\n  jump block5(v3)\nblock4: cold\n  v4 = landingpad\n  jump block5(v4)\nblock5(v5: ptr): cold\n  v6 = iconst.i64 -1\n  return v6\n}\n");
        let e = compile_w(&bad, "f", false).unwrap_err().to_string();
        assert!(e.contains("f: MSVC C++ EH: ") && e.contains("cleanup code continues in the code of catch handler"));
        let mi = module("decl @wide(i64) -> i128 import\nfunc @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @wide(v0)\n  v2 = call @thrower(v0)\n  invoke block1, unwind block2\nblock1:\n  v3 = trunc.i64 v1\n  v4 = iadd v3, v2\n  return v4\nblock2: cold\n  v5 = landingpad\n  v6 = trunc.i64 v1\n  call @note(v6)\n  call @_Unwind_Resume(v5)\n  trap 1\n}\n");
        let cfi = compile_w(&mi, "f", false).unwrap();
        let (_, iranges, icxx) = parts(&cfi);
        let [ifl, _] = iranges else { panic!() };
        assert!((ifl.start..ifl.end).contains(&calls_to(&mi, &cfi, "note")[0]) && icxx.unwind_map.len() == 1);
    }

    #[test]
    fn sysv_parent_nested_try_shared_landings_xmm_chkstk_and_guard() {
        // SysV64 parent with Win64 funclets
        let m = module(SYSV64_TWO_CLEANUPS);
        let outlined = forge_codegen::wineh::outline(m.defined_funcs().find(|(_, f)| f.name == "sysv_cleanups").unwrap().1, &m.decls).unwrap().unwrap();
        assert!(outlined.funclets[0].func.sig.call_conv == forge_ir::CallConv::SysV64 && outlined.funclets[1..].iter().all(|fl| fl.func.sig.call_conv == forge_ir::CallConv::Default));
        let cf = compile_w(&m, "sysv_cleanups", false).unwrap();
        let (_, ranges, cxx) = parts(&cf);
        let [fl, e0, e1] = ranges else { panic!() };
        let body = &cf.code[fl.start as usize..fl.end as usize];
        assert!(cf.code[e0.start as usize..].starts_with(&[0xB9, 0, 0, 0, 0]) && jmp_target(&cf.code, e0.start + 5) == fl.start && cf.code[e1.start as usize..].starts_with(&[0xB9, 1, 0, 0, 0]) && jmp_target(&cf.code, e1.start + 5) == fl.start);
        assert!(body.starts_with(&FUNCLET_ENTRY) && has(body, &MOV_RBP_RDX) && (has(body, &[0x85, 0xC9]) || has(body, &[0x83, 0xF9])) && !has(body, &[0x85, 0xFF]) && !has(body, &[0x83, 0xFF]));
        assert_eq!((cxx.unwind_map.len(), cxx.unwind_map[0].action, cxx.unwind_map[1].action), (2, Some(e0.start), Some(e1.start)));

        // Try-in-catch inner landing sits in outer funclet
        let mn = module(TRY_IN_CATCH);
        let cfn = compile_w(&mn, "nested", false).unwrap();
        let (nplen, nranges, ncxx) = parts(&cfn);
        assert!(nranges.len() == 2 && nranges.iter().all(|r| r.handler) && ncxx.try_blocks.len() == 2);
        let (ot, it) = (&ncxx.try_blocks[0], &ncxx.try_blocks[1]);
        assert!(ot.try_high < it.try_low && it.catch_high <= ot.catch_high);
        let (outer, inner) = (nranges.iter().find(|r| r.start == ot.handlers[0].handler).unwrap(), nranges.iter().find(|r| r.start == it.handlers[0].handler).unwrap());
        let nid = mn.decls.func_by_name("nested").unwrap();
        let ol: Vec<_> = cfn.relocs.iter().filter(|r| r.target == RelocTarget::Func(nid) && r.kind == RelocKind::X86PcRel32 && (outer.start..outer.end).contains(&r.offset)).collect();
        let il: Vec<_> = cfn.relocs.iter().filter(|r| r.target == RelocTarget::Func(nid) && r.kind == RelocKind::X86PcRel32 && (inner.start..inner.end).contains(&r.offset)).collect();
        assert!(ol.len() == 1 && il.len() == 1 && (1..i64::from(nplen)).contains(&ol[0].addend) && (i64::from(outer.start) + 1..i64::from(outer.end)).contains(&il[0].addend));
        let icall = calls_to(&mn, &cfn, "thrower").into_iter().find(|&c| (outer.start..outer.end).contains(&c)).unwrap();
        assert!(ncxx.ip_to_state.contains(&(icall + 1, it.try_low)));

        // Shared landing, loops after sibling catches & parent cleanups, and sret return
        let ms = module(&format!("func @siblings(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n{SIBLING_CALLS}block2:\n  return y\n{SHARED_RESUME}  return a\n}}"));
        let cfs = compile_w(&ms, "siblings", false).unwrap();
        let [l, r, sh] = &parts(&cfs).2.try_blocks[..] else { panic!() };
        assert!(sh.try_low < l.try_low && l.catch_high < r.try_low && r.catch_high <= sh.try_high);
        shared_landing(&ms, &cfs);

        for calls in [SIBLING_CALLS, "  x = call @thrower(a)\n  invoke block1, unwind block5\nblock1:\n  y = call @thrower(b)\n  invoke block2, unwind block6\n"] {
            let ml = module(&format!("func @siblings(i64, i64) -> i64 export {{\nblock0(a: i64, b: i64):\n{calls}block2:\n  z0 = iconst.i64 0\n  jump block10(z0, y)\n{SHARED_RESUME}  z1 = iconst.i64 0\n  z2 = iconst.i64 7\n  jump block10(z1, z2)\nblock10(j: i64, s: i64):\n  v0 = load.v128 volatile a\n  v1 = load.v128 volatile a+16\n  f0 = vfabs.f32x4 v0\n  f1 = vfabs.f32x4 v1\n  sum = vfadd.f32x4 f0, f1\n  store volatile sum, a+32\n  k = iconst.i64 81985529216486895\n  m = imul s, k\n  q = bxor m, j\n  one = iconst.i64 1\n  j2 = iadd j, one\n  c = icmp ult j2, b\n  brif c, block10(j2, q), block11\nblock11:\n  return q\n}}"));
            let cfl = compile_w(&ml, "siblings", false).unwrap();
            let land = shared_landing(&ml, &cfl);
            let parent = &cfl.code[..parts(&cfl).0 as usize];
            let jmp = land + parent[land..].iter().position(|&b| b == 0xEB).unwrap();
            let hdr = (jmp + 2).checked_add_signed(parent[jmp + 1] as i8 as isize).unwrap();
            let body = &parent[hdr..land];
            let mul = body.windows(2).position(|w| w == [0x0F, 0xAF]).unwrap();
            assert!(has(&body[..mul], &0x0123_4567_89ab_cdef_u64.to_le_bytes()));
            let [mask] = &cfl.constants[..] else { panic!() };
            assert!(mask.refs.len() == 2 && mask.refs.iter().all(|&at| (hdr..land).contains(&(at as usize))));
        }
        let msret = module(&format!("func @siblings(ptr sret, i64, i64) export {{\nblock0(r: ptr, a: i64, b: i64):\n{SIBLING_CALLS}block2:\n  call @note(y)\n  trap 1\n{SHARED_RESUME}  seven = iconst.i64 7\n  store seven, r\n  return\n}}"));
        let cfsr = compile_w(&msret, "siblings", false).unwrap();
        let land = shared_landing(&msret, &cfsr);
        let fc = calls_to(&msret, &cfsr, "thrower")[0] as usize;
        assert!(cfsr.code[land..].starts_with(&[0x48, 0x8B, 0x45]) && has(&cfsr.code[..fc], &[0x48, 0x89, 0x4D, cfsr.code[land + 3]]));

        // XMM-saving catch funclet, large __chkstk funclet, and stack-protected parent
        let cfx = compile_w(&module(&xmm_catch_ir()), "xmm_catch", false).unwrap();
        let (_, xranges, xcxx) = parts(&cfx);
        let (xp, xa, xmms) = summarize_win64_unwind(&xranges[0].record);
        assert!(xmms > 0 && xcxx.try_blocks[0].handlers[0].frame == 8 * xp + xa + 16 && xcxx.try_blocks[0].handlers[0].frame > 56);

        let cfb = compile_w(&module(&large_catch_ir()), "big_catch", false).unwrap();
        let (_, branges, bcxx) = parts(&cfb);
        let (bp, ba, _) = summarize_win64_unwind(&branges[0].record);
        let chk: Vec<u32> = cfb.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(LibCall::WinChkstkMsvc) && r.kind == RelocKind::X86CallPc32 && (branges[0].start..branges[0].end).contains(&r.offset)).map(|r| r.offset - 1).collect();
        assert!(ba >= 4096 && chk.len() == 1 && cfb.code[branges[0].start as usize..].starts_with(&FUNCLET_ENTRY) && has(&cfb.code[chk[0] as usize + 5..branges[0].end as usize], &MOV_RBP_RDX) && bcxx.try_blocks[0].handlers[0].frame == 8 * bp + ba + 16);

        let cfg = compile_w(&module(STACK_PROTECTED_PARENT), "guarded", false).unwrap();
        let (gplen, granges, gcxx) = parts(&cfg);
        assert!(cfg.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::SecurityCookie) && r.offset < gplen) && cfg.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::SecurityCheckCookie) && r.offset < gplen) && !cfg.relocs.iter().any(|r| matches!(r.target, RelocTarget::LibCall(LibCall::SecurityCookie | LibCall::SecurityCheckCookie)) && r.offset >= gplen));
        assert!(cfg.code[..gplen as usize].windows(8).any(|w| w[..3] == [0x48, 0xC7, 0x45] && w[4..] == [0xFE, 0xFF, 0xFF, 0xFF]) && gcxx.unwind_map[0].action == Some(granges[1].start));
    }

    #[test]
    fn coff_round_trip_and_48_arm_slot_coloring_opt_and_fast() {
        let triple = Triple::parse(WIN64).unwrap();
        let opts = forge_object::ObjectOptions { unwind_info: true, ..Default::default() };
        let emit_ok = |src: &str, name: &str| {
            let m = module(src);
            let id = m.decls.func_by_name(name).unwrap();
            let cf = compile_w(&m, name, false).unwrap();
            let bytes = forge_object::write_object(&triple, &m.decls, &[(id, cf.clone())], &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let xdata = obj.section_by_name(".xdata").unwrap();
            assert!(obj.section_by_name(".text").is_some() && obj.section_by_name(".pdata").is_some());
            assert!(xdata.relocations().any(|(_, r)| matches!(r.target(), RelocationTarget::Symbol(s) if obj.symbol_by_index(s).ok().and_then(|s| s.name().ok()) == Some("__CxxFrameHandler3"))));
            cf
        };
        let rust_catch = "data @??_7type_info@@6B@ import rodata align 8 = \"\"\ndata @__forge_eh_catch_typeinfo weak rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00rust_panic\\00\" reloc 0 @??_7type_info@@6B@\nfunc @rust_catcher(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @thrower(v0)\n  invoke block1, catch block2\nblock1:\n  return v1\nblock2: cold\n  v2 = landingpad\n  v3 = load.i64 v2\n  return v3\n}\n";
        let tail_throw = "no_trap_after_noreturn\nunreachable_traps\nfunc @tail_throw(i64) -> i64 export {\nblock0(v0: i64):\n  brif v0, block1, block4\nblock4:\n  return v0\nblock1: cold\n  v1 = call @thrower(v0)\n  invoke block2, catch block3\nblock2: cold\n  trap 1\nblock3: cold\n  v2 = landingpad\n  v3 = iconst.i64 -1\n  return v3\n}\n";
        let loop_catch = "func @loop_and_catch(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 0\n  jump block1(v1, v1)\nblock1(i: i64, acc: i64):\n  nacc = iadd acc, i\n  one = iconst.i64 1\n  ni = iadd i, one\n  more = icmp ult ni, v0\n  brif more, block1(ni, nacc), block2\nblock2:\n  v2 = call @thrower(nacc)\n  invoke block3, catch block4\nblock3:\n  return v2\nblock4: cold\n  v3 = landingpad\n  call @note(nacc)\n  v4 = iconst.i64 -1\n  return v4\n}\n";
        for (src, name) in [(CLEANUP, "cleanup"), (CATCHER, "catcher"), (rust_catch, "rust_catcher"), (SYSV64_TWO_CLEANUPS, "sysv_cleanups"), (TRY_IN_CATCH, "nested"), (STACK_PROTECTED_PARENT, "guarded"), (tail_throw, "tail_throw"), (SHARED_PANIC, "shared_panic")] {
            emit_ok(src, name);
        }
        emit_ok(&xmm_catch_ir(), "xmm_catch");
        emit_ok(&large_catch_ir(), "big_catch");
        assert!(emit_ok(loop_catch, "loop_and_catch").align >= 32);

        // 48-arm slot coloring + overlapping parent/catch soundness under both opt and fast -O0
        let (m48, mkeep) = (module(&dispatch_48_ir()), module(KEEP_BOTH));
        for fast in [false, true] {
            if fast {
                let cf_cl = compile_w(&module(CLEANUP), "cleanup", true).unwrap();
                assert!(parts(&cf_cl).1.len() == 2 && parts(&cf_cl).2.unwind_map.len() == 1);
                let cf_ca = compile_w(&module(CATCHER), "catcher", true).unwrap();
                assert!(parts(&cf_ca).1.len() == 1 && parts(&cf_ca).2.try_blocks.len() == 1);
            }
            let cf48 = compile_w(&m48, "dispatch_48", fast).unwrap();
            let UnwindInfo::WindowsX64 { record, ranges, cxx: Some(_), .. } = &cf48.unwind else { panic!() };
            assert!(!ranges.is_empty() && (131_072..262_144).contains(&summarize_win64_unwind(record).1));
            let cfk = compile_w(&mkeep, "keep_both", fast).unwrap();
            let UnwindInfo::WindowsX64 { record, cxx: Some(_), .. } = &cfk.unwind else { panic!() };
            assert!(summarize_win64_unwind(record).1 >= 8192);
        }
    }
}

// ========================================================================= Win64 Unwind Record Byte-Accurate Validation

mod win64_unwind {
    use super::*;

    struct Step { end: usize, what: String, delta: i64, rbp_minus_rsp: Option<i64> }

    fn prologue(code: &[u8], len: usize) -> Vec<Step> {
        let (mut out, mut i, mut delta, mut rbp) = (Vec::new(), 0, 0i64, None);
        while i < len {
            let (start, b) = (i, code[i]);
            let (what, d) = if (0x53..=0x57).contains(&b) { i += 1; (format!("push {}", b - 0x50), -8) }
                else if b == 0x41 && (0x50..=0x57).contains(&code[i + 1]) { i += 2; (format!("push {}", code[i - 1] - 0x50 + 8), -8) }
                else if code[i..].starts_with(&[0x48, 0x89, 0xe5]) { i += 3; rbp = Some(0); ("mov rbp, rsp".into(), 0) }
                else if code[i..].starts_with(&[0x48, 0x89, 0xd5]) { i += 3; ("mov rbp, rdx".into(), 0) }
                else if code[i..].starts_with(&[0x48, 0x89, 0x54, 0x24]) { i += 5; (format!("mov [rsp+{}], rdx", code[i - 1]), 0) }
                else if code[i..].starts_with(&[0x48, 0x83, 0xec]) { i += 4; (format!("sub rsp, {}", code[i - 1] as i8), -(code[i - 1] as i8 as i64)) }
                else if code[i..].starts_with(&[0x48, 0x81, 0xec]) { let imm = i32::from_le_bytes(code[i + 3..i + 7].try_into().unwrap()) as i64; i += 7; (format!("sub rsp, {imm}"), -imm) }
                else if b == 0xb8 { i += 5; (format!("mov eax, {}", u32::from_le_bytes(code[i - 4..i].try_into().unwrap())), 0) }
                else if b == 0xe8 { i += 5; ("call chkstk".into(), 0) }
                else if code[i..].starts_with(&[0x48, 0xc7, 0x44, 0x24]) { i += 9; (format!("mov qword [rsp+{}], -2", code[i - 5]), 0) }
                else if code[i..].starts_with(&[0x0f, 0x11]) || code[i..].starts_with(&[0x44, 0x0f, 0x11]) {
                    let (rex, m) = if b == 0x44 { (true, i + 3) } else { (false, i + 2) };
                    let modrm = code[m];
                    let reg = ((modrm >> 3) & 7) + if rex { 8 } else { 0 };
                    let (base, disp, n) = match (modrm >> 6, modrm & 7) {
                        (1, 4) => { assert_eq!(code[m + 1], 0x24); (4, code[m + 2] as i8 as i64, m + 3 - i) }
                        (2, 4) => { assert_eq!(code[m + 1], 0x24); (4, i32::from_le_bytes(code[m + 2..m + 6].try_into().unwrap()) as i64, m + 6 - i) }
                        (1, 5) => (5, code[m + 1] as i8 as i64, m + 2 - i),
                        (2, 5) => (5, i32::from_le_bytes(code[m + 1..m + 5].try_into().unwrap()) as i64, m + 5 - i),
                        _ => panic!("unexpected movups"),
                    };
                    i += n;
                    (format!("movups [{}{disp:+}], xmm{reg}", if base == 4 { "rsp" } else { "rbp" }), 0)
                } else if b == 0x90 { i += 1; ("nop".into(), 0) }
                else { panic!("unknown prologue at {start}: {:02x?}", &code[start..(start + 16).min(code.len())]) };
            delta += d;
            if let Some(r) = rbp { rbp = Some(r - d); }
            out.push(Step { end: i, what, delta, rbp_minus_rsp: rbp });
        }
        out
    }

    fn validate(code: &[u8], record: &[u8]) {
        let codes = decode_win64_ops(record);
        let pro = prologue(code, usize::from(record[1]));
        for p in codes.windows(2) { assert!(p[0].0 > p[1].0); }
        let (mut alloc, mut pushes) = (0u32, 0u32);
        for &(off, op) in &codes {
            let step = pro.iter().find(|s| s.end == usize::from(off)).unwrap();
            match op {
                WinUnwindOp::PushNonVol(r) => { assert_eq!(step.what, format!("push {r}")); pushes += 1; }
                WinUnwindOp::AllocLarge(s) | WinUnwindOp::AllocSmall(s) => { assert!(step.what.starts_with("sub rsp")); alloc += s; }
                WinUnwindOp::SaveXmm(r, saved) => {
                    assert_eq!(step.what.split_once(", ").unwrap().1, format!("xmm{r}"));
                    let inner = step.what.split_once('[').unwrap().1.split_once(']').unwrap().0;
                    let (base, disp) = inner.find(['+', '-']).map_or((inner, 0i64), |at| (&inner[..at], inner[at..].parse().unwrap()));
                    let from_rsp = if base == "rsp" { disp } else { disp + step.rbp_minus_rsp.unwrap() };
                    assert_eq!(from_rsp, i64::from(saved));
                }
                WinUnwindOp::SetFpreg => panic!("unexpected SetFpreg"),
            }
        }
        assert!(usize::from(codes[0].0) == usize::from(record[1]) && -pro.last().unwrap().delta == i64::from(alloc) + 8 * i64::from(pushes));
    }

    fn check(ir: &str, triple: &str) -> usize {
        let cf = compile_for(triple, ir);
        let UnwindInfo::WindowsX64 { record, code_len, ranges, .. } = &cf.unwind else { panic!() };
        validate(&cf.code[..*code_len as usize], record);
        for r in ranges { validate(&cf.code[r.start as usize..r.end as usize], &r.record); }
        ranges.len()
    }

    #[test]
    fn win64_unwind_records_match_prologue_bytes() {
        for (sz, al) in [(8, 8), (8192, 16), (600_000, 16)] {
            check(&format!("decl @use(ptr) import\nfunc @f(i64) -> i64 export {{\n  ss0 = slot {sz} align {al}\nblock0(v0: i64):\n  p = stack_addr ss0\n  call @use(p)\n  v = load.i64 p\n  return v\n}}\n"), WIN64_GNU);
        }
        let mut xmm_ir = String::from("decl @use(i64) import\nfunc @f(i64, f64, f64) -> f64 export {\nblock0(v0: i64, v1: f64, v2: f64):\n");
        for k in 0..10 { xmm_ir += &format!("  x{k} = fmul v1, v2\n  y{k} = fadd x{k}, v1\n"); }
        check(&(xmm_ir + "  call @use(v0)\n  s = fadd y9, v1\n  return s\n}\n"), WIN64_GNU);

        let mut longest = String::from("decl @thrower(i64) -> i64 import\nfunc @f(i64, f64) -> i64 export {\nblock0(v0: i64, v1: f64):\n");
        for k in 0..14 { longest += &format!("  k{k} = iconst.i64 {}\n  x{k} = imul v0, k{k}\n", k + 3); }
        for k in 0..10 { longest += &format!("  c{k} = fconst.f64 {:#x}\n  g{k} = fmul v1, c{k}\n", (k as f64 + 1.25).to_bits()); }
        longest += "  r = call @thrower(v0)\n";
        let (mut iv, mut fv) = (String::from("r"), String::from("g0"));
        for k in 0..14 { longest += &format!("  i{k} = iadd {iv}, x{k}\n"); iv = format!("i{k}"); }
        for k in 1..10 { longest += &format!("  h{k} = fadd {fv}, g{k}\n"); fv = format!("h{k}"); }
        check(&(longest + &format!("  fi = ftos_sat.i64 {fv}\n  res = iadd {iv}, fi\n  return res\n}}\n")), WIN64_GNU);

        let mut fl = String::from("decl @thrower(i64) -> i64 import\ndecl @note(i64) import\nfunc @f(i64, f64, f64) -> f64 export {\nblock0(v0: i64, v1: f64, v2: f64):\n  v3 = call @thrower(v0)\n  invoke block1, catch block2\nblock1:\n  return v1\nblock2: cold\n  v4 = landingpad\n");
        for k in 0..8 { fl += &format!("  x{k} = fmul v1, v2\n  y{k} = fadd x{k}, v1\n"); }
        assert!(check(&(fl + "  call @note(v0)\n  return y7\n}\n"), WIN64) > 0);
    }
}

// ========================================================================= Debug Slots, Indirect Tail Calls, Shrink-Wrap, TLS, Variadic & Stack Protector

mod abi_and_features {
    use super::*;

    fn parse_prologue(code: &[u8]) -> (bool, i64, i64) {
        let (mut i, mut has_fp, mut pushed, mut locals) = (0, false, 0i64, 0i64);
        if code.get(i..i + 4) == Some(&[0x55, 0x48, 0x89, 0xe5]) { has_fp = true; i += 4; }
        loop {
            if i < code.len() && matches!(code[i], 0x53 | 0x56 | 0x57) { pushed += 8; i += 1; }
            else if i + 1 < code.len() && code[i] == 0x41 && matches!(code[i + 1], 0x54..=0x57) { pushed += 8; i += 2; }
            else { break; }
        }
        loop {
            if i < code.len() && code[i] == 0x50 { locals += 8; break; }
            else if i + 3 < code.len() && code[i..i + 3] == [0x48, 0x83, 0xec] { locals += i64::from(code[i + 3] as i8); break; }
            else if i + 6 < code.len() && code[i..i + 3] == [0x48, 0x81, 0xec] {
                locals += i64::from(i32::from_le_bytes(code[i + 3..i + 7].try_into().unwrap()));
                i += 7;
                if code.get(i..i + 3) == Some(&[0x85, 0x24, 0x24]) { i += 3; continue; }
                break;
            } else { break; }
        }
        (has_fp, pushed, locals)
    }

    #[test]
    fn debug_slots_across_frames_and_targets() {
        let comp = |m: &forge_ir::Module, name: &str, triple: &str, fast: bool| compile_mod_fast(m, Some(name), triple, fast).unwrap();

        // Leaf without FP
        let leaf = "func @leaf(i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(v0: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  p1 = stack_addr ss1\n  v1 = iconst.i64 42\n  store v1, p1\n  a = load.i64 p0\n  b = load.i64 p1\n  r = iadd a, b\n  return r\n}\n";
        for fast in [false, true] {
            let mut m = parse_verify(leaf);
            attach_debug_vars(&mut m, "leaf", &[0, 1]);
            let cf = comp(&m, "leaf", LINUX, fast);
            let (fp, pushed, locals) = parse_prologue(&cf.code);
            assert!(!fp && cf.debug_frame_base == DebugFrameBase::Cfa && cf.debug_slots.len() == 2);
            let mut offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + 8 + pushed + locals).collect();
            offs.sort();
            assert_eq!(offs, [0, 8]);
        }
        // Leaf with callee-saved pushes in fast -O0
        let mut mcs = parse_verify("func @leaf_cs(i64, i64, i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64):\n  p0 = stack_addr ss0\n  store a0, p0\n  t0 = iadd a0, a1\n  t1 = iadd a1, a2\n  t2 = iadd a2, a3\n  t3 = iadd a3, a4\n  t4 = iadd a4, a5\n  t5 = imul t0, t1\n  t6 = imul t2, t3\n  t7 = imul t4, a5\n  t8 = iadd t5, t6\n  t9 = iadd t8, t7\n  t10 = iadd t9, t0\n  t11 = iadd t10, t1\n  t12 = iadd t11, t2\n  t13 = iadd t12, t3\n  t14 = iadd t13, t4\n  v0 = load.i64 p0\n  r = iadd t14, v0\n  return r\n}\n");
        attach_debug_vars(&mut mcs, "leaf_cs", &[0]);
        let cs = comp(&mcs, "leaf_cs", LINUX, true);
        let (fp, pushed, locals) = parse_prologue(&cs.code);
        let ro = cs.debug_slots[0].1 + (if fp { 16 } else { 8 }) + pushed + locals;
        assert!(cs.debug_frame_base == DebugFrameBase::Cfa && (0..locals).contains(&ro));
        if !fp { assert!((ro == 0 && has(&cs.code, &[0x48, 0x89, 0x3c, 0x24])) || (ro > 0 && ro < 128 && has(&cs.code, &[0x48, 0x89, 0x7c, 0x24, ro as u8]))); }

        // Non-leaf + large frame on Linux & Darwin
        let nl = "decl @ext(i64) -> i64 import\nfunc @non_leaf(i64, i64, i64, i64, i64, i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64):\n  p0 = stack_addr ss0\n  store a0, p0\n  p1 = stack_addr ss1\n  store a6, p1\n  c = call @ext(a1)\n  v0 = load.i64 p0\n  v1 = load.i64 p1\n  s = iadd v0, v1\n  r = iadd s, c\n  return r\n}\nfunc @large_frame(i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8192 align 8\nblock0(v0: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  p1 = stack_addr ss1\n  store v0, p1\n  a = load.i64 p0\n  b = load.i64 p1\n  r = iadd a, b\n  return r\n}\n";
        for triple in [LINUX, DARWIN] {
            for fast in [false, true] {
                let mut m = parse_verify(nl);
                attach_debug_vars(&mut m, "non_leaf", &[0, 1]);
                attach_debug_vars(&mut m, "large_frame", &[0, 1]);
                let cf = comp(&m, "non_leaf", triple, fast);
                let (fp, pushed, locals) = parse_prologue(&cf.code);
                let mut offs: Vec<i64> = cf.debug_slots.iter().map(|&(_, o)| o + 16 + pushed + locals).collect();
                offs.sort();
                assert!(fp && cf.debug_frame_base == DebugFrameBase::Cfa && offs == [0, 8]);
                let lf = comp(&m, "large_frame", triple, fast);
                let (lfp, lp, ll) = parse_prologue(&lf.code);
                assert!(lfp && ll >= 8200 && lf.debug_frame_base == DebugFrameBase::Cfa && lf.debug_slots.iter().all(|&(_, o)| (0..ll).contains(&(o + 16 + lp + ll))));
            }
        }
        // Realigned frame uses StackPointer; Win64 uses FramePointer above 32B shadow space; unrelated fn keeps slot coloring
        let mut ma = parse_verify("func @aligned(i64) -> i64 export {\n  ss0 = slot 32 align 32\nblock0(v0: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  r = load.i64 p0\n  return r\n}\n");
        attach_debug_vars(&mut ma, "aligned", &[0]);
        let ca = comp(&ma, "aligned", LINUX, true);
        assert!(ca.debug_frame_base == DebugFrameBase::StackPointer && ca.debug_slots == [(0, 0)]);

        let mut mw = parse_verify("decl @ext(i64) -> i64 import\nfunc @win_fn(i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(v0: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  p1 = stack_addr ss1\n  v1 = iconst.i64 99\n  store v1, p1\n  c = call @ext(v0)\n  a = load.i64 p0\n  b = load.i64 p1\n  s = iadd a, b\n  r = iadd s, c\n  return r\n}\n");
        attach_debug_vars(&mut mw, "win_fn", &[0, 1]);
        let cw = comp(&mw, "win_fn", WIN64, true);
        let (wfp, wp, wl) = parse_prologue(&cw.code);
        let mut woffs: Vec<i64> = cw.debug_slots.iter().map(|&(_, o)| o + wp + wl).collect();
        woffs.sort();
        assert!(wfp && cw.debug_frame_base == DebugFrameBase::FramePointer && woffs == [32, 40]);

        let mut big = String::from("func @has_dbg(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(v0: i64):\n  p = stack_addr ss0\n  store v0, p\n  r = load.i64 p\n  return r\n}\nfunc @big_frame(i64) -> i64 export {\n");
        for i in 0..8 { big += &format!("  ss{i} = slot 1024 align 8\n"); }
        big += "block0(v0: i64):\n";
        for i in 0..8 { big += &format!("  p{i} = stack_addr ss{i}\n  lifetime_start ss{i}\n  store v0, p{i}\n  l{i} = load.i64 p{i}\n  lifetime_end ss{i}\n"); }
        let mut mb = parse_verify(&(big + "  r = iadd l0, l7\n  return r\n}\n"));
        attach_debug_vars(&mut mb, "has_dbg", &[0]);
        let cb = comp(&mb, "big_frame", LINUX, true);
        assert!(parse_prologue(&cb.code).2 <= 1100 && cb.debug_slots.is_empty());
    }

    #[test]
    fn indirect_tail_calls_sysv_and_win64() {
        let jmp_reg = |c: &[u8]| c.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == 0xe0);
        let jmp_mem = |c: &[u8]| c.windows(2).any(|w| w[0] == 0xff && (w[1] >> 3) & 7 == 4 && w[1] >> 6 != 3);
        let load_r11 = |c: &[u8]| c.windows(3).any(|w| (w[0] & 0xfe) == 0x4c && w[1] == 0x8b && (w[2] >> 3) & 7 == 3 && w[2] >> 6 != 3);
        let call_reg = |c: &[u8]| c.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == 0xd0);
        let ends_r11 = |c: &[u8]| c.len() >= 3 && matches!(c[c.len() - 3], 0x41 | 0x49) && c[c.len() - 2..] == [0xff, 0xe3];
        let win_disp = |c: &[u8]| c.windows(3).any(|w| (w[0] & 0xfe) == 0x48 && w[1] == 0xff && (w[2] >> 3) & 7 == 4 && matches!(w[2] >> 6, 1 | 2));
        let ends_win_mem = |c: &[u8]| (3..=8).any(|len| {
            let Some(at) = c.len().checked_sub(len) else { return false };
            let (rex, op, m) = (c[at], c[at + 1], c[at + 2]);
            let (md, rm) = (m >> 6, m & 7);
            let sib = usize::from(md != 3 && rm == 4);
            let disp = match md { 0 if rm == 5 || (sib == 1 && c.get(at + 3).is_some_and(|b| b & 7 == 5)) => 4, 1 => 1, 2 => 4, _ => 0 };
            (rex & 0xfe) == 0x48 && op == 0xff && (m >> 3) & 7 == 4 && md != 3 && 3 + sib + disp == len
        });

        let disp_ir = "func @dispatch(i64, i64, i64) -> i8 zext export {\n  sig0 = (i64, i64, i64) -> i8 zext\nblock0(ip: i64, sp: i64, acc: i64):\n  k = iconst.i64 8\n  next_ip = iadd ip, k\n  fp = load.i64 next_ip\n  r = call_indirect sig0, fp(next_ip, sp, acc)\n  nn = nonnull.i8 r\n  return nn\n}\n";
        for t in [LINUX, DARWIN] { let c = compile_for(t, disp_ir).code; assert!(jmp_mem(&c) && !jmp_reg(&c) && !call_reg(&c)); }
        let wc = compile_for(WIN64, disp_ir).code;
        assert!(ends_win_mem(&wc) && !call_reg(&wc));

        for body in ["  fp = load.i64 next_ip\n  store acc, sp\n  r = call_indirect sig0, fp(next_ip, sp, acc)", "  fp = load.i64 next_ip\n  r = call_indirect sig0, fp(next_ip, fp, acc)"] {
            let c = compile_for(LINUX, &format!("func @d(i64, i64, i64) -> i64 export {{\n  sig0 = (i64, i64, i64) -> i64\nblock0(ip: i64, sp: i64, acc: i64):\n  k = iconst.i64 8\n  next_ip = iadd ip, k\n{body}\n  return r\n}}\n")).code;
            assert!(jmp_reg(&c) && !jmp_mem(&c));
        }
        let saved_base = "decl @helper(i64) -> i64 import\nfunc @sb(i64, i64) -> i64 export {\n  sig0 = (i64, i64) -> i64\nblock0(p: i64, x: i64):\n  y = call @helper(x)\n  fp = load.i64 p\n  r = call_indirect sig0, fp(y, x)\n  return r\n}\n";
        let saved_tgt = "decl @helper(i64) -> i64 import\nfunc @st(i64, i64) -> i64 export {\n  ss0 = slot 4096 align 16\n  sig0 = (i64, i64) -> i64\nblock0(fp: i64, x: i64):\n  z = iconst.i64 0\n  c = icmp eq x, z\n  brif c, block1, block2\nblock1:\n  p = stack_addr ss0\n  store x, p\n  return z\nblock2:\n  y = call @helper(x)\n  r = call_indirect sig0, fp(y, x)\n  return r\n}\n";
        let esc = "func @esc(i64, i64) -> i64 export {\n  ss0 = slot 16 align 8\n  sig0 = (i64, i64) -> i64\nblock0(fp: i64, x: i64):\n  p = stack_addr ss0\n  store x, p\n  r = call_indirect sig0, fp(p, x)\n  return r\n}\n";
        for t in [LINUX, WIN64] {
            let c1 = compile_for(t, saved_base).code;
            assert!(ends_r11(&c1) && load_r11(&c1) && !jmp_mem(&c1) && !call_reg(&c1));
            let c2 = compile_for(t, saved_tgt).code;
            assert!(jmp_reg(&c2) && !call_reg(&c2) && ends_r11(&c2));
            let c3 = compile_for(t, esc).code;
            assert!(call_reg(&c3) && !jmp_reg(&c3));
        }
        let wv = compile_for(WIN64, "func @v(i64, v128) -> v128 export {\n  sig0 = (v128) -> v128\nblock0(fp: i64, v: v128):\n  r = call_indirect sig0, fp(v)\n  return r\n}\n").code;
        assert!(call_reg(&wv) && !jmp_reg(&wv));

        // Stack-addressed targets read before epilogue
        let bp = "func @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\n  sig0 = (i64, i64) -> i64\nblock0(t: i64, x: i64):\n  p = stack_addr ss0\n  q = stack_addr ss1\n  store t, p\n  store t, q\n  z = iconst.i64 0\n  c = icmp ne x, z\n  brif c, block1, block2\nblock1:\n  jump block3(p)\nblock2:\n  jump block3(q)\nblock3(a: i64):\n  fp = load.i64 a\n  r = call_indirect sig0, fp(x, x)\n  return r\n}\n";
        let sel = "func @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\n  sig0 = (i64, i64) -> i64\nblock0(t: i64, x: i64):\n  p = stack_addr ss0\n  q = stack_addr ss1\n  store t, p\n  store t, q\n  z = iconst.i64 0\n  c = icmp ne x, z\n  a = select c, p, q\n  fp = load.i64 a\n  r = call_indirect sig0, fp(x, x)\n  return r\n}\n";
        let al = "func @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 32\n  sig0 = (i64, i64) -> i64\nblock0(t: i64, x: i64):\n  p = stack_addr ss0\n  store t, p\n  fp = load.i64 p\n  r = call_indirect sig0, fp(x, x)\n  return r\n}\n";
        for (ir, ts) in [(bp, &[LINUX, WIN64][..]), (sel, &[LINUX, WIN64]), (al, &[WIN64])] {
            for &t in ts {
                let c = compile_for(t, ir).code;
                let n = c.len();
                assert!(!call_reg(&c) && !jmp_mem(&c));
                if t == LINUX { assert!(n >= 6 && c[n - 2] == 0xff && (c[n - 1] & 0xf8) == 0xe0 && c[n - 6..n - 2].starts_with(&[0x48, 0x83, 0xc4])); }
                else { assert!((n >= 3 && c[n - 2] == 0xff && (c[n - 1] & 0xf8) == 0xe0 && c[n - 3] == 0x5d) || (n >= 4 && c[n - 2] == 0xff && (c[n - 1] & 0xf8) == 0xe0 && (c[n - 3] & 0xf0) == 0x40 && c[n - 4] == 0x5d)); }
            }
        }
        // Win64 framed epilogue mod=00 only
        let framed = |d: i64| format!("decl @helper(i64) -> i64 import\nfunc @f(i64, i64) -> i64 export {{\n  sig0 = (i64, i64) -> i64\nblock0(p: i64, x: i64):\n  y = call @helper(p)\n  k = iconst.i64 {d}\n  a = iadd y, k\n  fp = load.i64 a\n  r = call_indirect sig0, fp(x, x)\n  return r\n}}\n");
        for d in [8, 0x1000] { let c = compile_for(WIN64, &framed(d)).code; assert!(!call_reg(&c) && !win_disp(&c) && load_r11(&c) && ends_r11(&c)); }
        let c0 = compile_for(WIN64, &framed(0)).code;
        assert!(ends_win_mem(&c0) && !win_disp(&c0));
        let cs = compile_for(LINUX, &framed(8)).code;
        assert!(jmp_mem(&cs) && !load_r11(&cs));
    }

    #[test]
    fn shrink_wrapping_sysv_darwin_and_win64() {
        let pro_off = |triple: &str, cf: &CompiledFunction| match cf.unwind {
            UnwindInfo::CompactUnwindAt { encoding, prologue_offset } => { assert_eq!(encoding & 0x0f00_0000, 0x0100_0000); prologue_offset }
            UnwindInfo::DwarfCfi(ref cfi) if triple != DARWIN => match cfi[..] { [op, ..] if op & 0xc0 == 0x40 => u32::from(op & 0x3f) - 1, [0x02, d, ..] => u32::from(d) - 1, _ => panic!() },
            ref u => panic!("{triple}: {u:?}"),
        };
        let early = "decl @slow(i64, i64) -> i64 import\nfunc @bloom(i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, bloom: i64):\n  brif bloom, block_body, block_ret\nblock_ret:\n  z = iconst.i64 0\n  return z\nblock_body:\n  r1 = call @slow(a, b)\n  r2 = call @slow(r1, a)\n  s = iadd r2, b\n  return s\n}\n";
        for t in [LINUX, DARWIN] {
            let cf = compile_for(t, early);
            let po = pro_off(t, &cf) as usize;
            assert!(po > 0 && cf.code[po] == 0x55 && cf.code[..po].contains(&0xC3));
        }
        let wf = compile_for(WIN64, early);
        assert!(matches!(wf.unwind, UnwindInfo::WindowsX64 { .. }) && wf.code[0] == 0x55);

        let wcc = "decl @slow(i64) -> i64 import\nfunc @check(i64) -> i64 win64cc export {\nblock0(v0: i64):\n  z = iconst.i64 0\n  c = icmp eq v0, z\n  brif c, block_fast, block_slow\nblock_fast:\n  one = iconst.i64 1\n  r = iadd v0, one\n  return r\nblock_slow:\n  s = call @slow(v0)\n  return s\n}\n";
        for t in [LINUX, DARWIN] { let cf = compile_for(t, wcc); assert!(matches!(cf.unwind, UnwindInfo::DwarfCfi(_)) && cf.code[0] == 0x55); }

        let sh = compile_for(LINUX, "decl @slow(i64) -> i64 import\nfunc @shared_ret(i64, i64) export {\nblock0(a: i64, b: i64):\n  brif a, block_body, block_done\nblock_body:\n  r = call @slow(b)\n  store r, a\n  jump block_done\nblock_done:\n  return\n}\n");
        let po = pro_off(LINUX, &sh) as usize;
        assert!(sh.code[po] == 0x55 && sh.code[..po].contains(&0xC3) && sh.code[po..].contains(&0xC3));

        let lg = compile_for(LINUX, "decl @work(i64, i64) -> i64 import\nfunc @len_guard(i64, i64) -> i64 export {\nblock0(ptr: i64, acc: i64):\n  len = load.i64 ptr\n  one = iconst.i64 1\n  many = icmp ugt len, one\n  brif many, block_body, block_ret\nblock_ret:\n  z = iconst.i64 0\n  return z\nblock_body:\n  r = call @work(ptr, acc)\n  s = iadd r, len\n  return s\n}\n");
        let po = pro_off(LINUX, &lg) as usize;
        assert!(po > 0 && lg.code[po] == 0x55 && lg.code[..po].contains(&0xC3));

        let tm = "decl @init() -> i64 import\nfunc @get_or_init_slow(i64) -> i64 export {\nblock0(p: i64):\n  flag = load.i8 p+16\n  z = iconst.i8 0\n  alive = icmp ne flag, z\n  brif alive, block_fast, block_slow\nblock_fast: cold\n  return p\nblock_slow:\n  v = call @init()\n  store v, p\n  one = iconst.i8 1\n  store one, p+16\n  return p\n}\n";
        let dz = "decl @slow(i64) -> i64 import\nfunc @f(i64) -> i64 export {\nblock0(n: i64):\n  two = iconst.i64 2\n  small = icmp ult n, two\n  z = iconst.i64 0\n  brif small, block_ret(n, z), block_pre\nblock_pre:\n  jump block_body(n, z)\nblock_body(x: i64, acc: i64):\n  r = call @slow(x)\n  s = iadd acc, r\n  jump block_ret(x, s)\nblock_ret(v: i64, a: i64):\n  out = iadd v, a\n  return out\n}\n";
        for t in [LINUX, DARWIN] {
            let cf1 = compile_for(t, tm);
            let po1 = pro_off(t, &cf1) as usize;
            assert!(cf1.code[po1] == 0x55 && cf1.code[..po1].contains(&0xC3) && cf1.code[po1..].contains(&0xC3) && cf1.code.last() == Some(&0xC3));
            let cf2 = compile_for(t, dz);
            let po2 = pro_off(t, &cf2) as usize;
            assert!(po2 > 0 && cf2.code[po2] == 0x55 && cf2.code[..po2].contains(&0xC3) && !cf2.code[..po2].contains(&0xEB));
        }
    }

    #[test]
    fn elf_and_darwin_tls_models_and_folding() {
        let m = parse_verify("data @local local tls align 4 zero 4\ndata @shared export tls align 4 zero 4\ndata @ext import tls align 4 zero 4\ndata @wide local tls align 8 zero 8\nfunc @bump(i64, i64) -> i64 export {\nblock0(v0: i64, v1: i64):\n  p = tls_addr @local\n  x = load.i32 p\n  one = iconst.i32 1\n  y = iadd x, one\n  store y, p\n  q = tls_addr @ext\n  store v0, q\n  s = iadd v0, v1\n  return s\n}\nfunc @shared_addr() -> i64 export {\nblock0:\n  p = tls_addr @shared\n  return p\n}\nfunc @read() -> i64 export {\nblock0:\n  p = tls_addr @wide\n  v = load.i64 p\n  return v\n}\nfunc @read_at() -> i64 export {\nblock0:\n  p = tls_addr @wide\n  v = load.i64 p+4\n  return v\n}\nfunc @write(i64) -> i64 export {\nblock0(v0: i64):\n  p = tls_addr @wide\n  store v0, p\n  return v0\n}\nfunc @read_write(i64) -> i64 export {\nblock0(v0: i64):\n  p = tls_addr @wide\n  v = load.i64 p\n  store v0, p\n  return v\n}\n");
        let ctls = |triple: &str, tls: TlsOptions, name: &str| {
            let (_, f) = m.defined_funcs().find(|(_, f)| f.name == name).unwrap();
            forge_x86_64::isa_with_tls(Triple::parse(triple).unwrap(), tls).compile_function(&m.decls, f, &mut CodegenContext::default()).unwrap()
        };
        let kinds = |cf: &CompiledFunction| cf.relocs.iter().map(|r| r.kind).collect::<Vec<_>>();
        let has_tga = |cf: &CompiledFunction| cf.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::TlsGetAddr));
        let tp_loads = |c: &[u8]| c.windows(9).filter(|w| w[0] == 0x64 && w[1] & 0xfb == 0x48 && w[2] == 0x8b && w[3] & 0xc7 == 0x04 && w[4] == 0x25 && w[5..] == [0; 4]).count();

        let ex = ctls(LINUX, TlsOptions::executable(), "bump");
        assert!(kinds(&ex) == [RelocKind::X86TpOff32, RelocKind::X86GotTpOff32] && !has_tga(&ex) && tp_loads(&ex.code) == 2 && ex.unwind == UnwindInfo::CompactUnwind(0x0201_0000));
        let (le, ie) = (ex.relocs[0], ex.relocs[1]);
        assert!((le.addend, ex.code[le.offset as usize - 2], ex.code[le.offset as usize - 1] & 0xC0) == (0, 0x8D, 0x80) && ex.code[ie.offset as usize - 2] == 0x03 && ex.code[ie.offset as usize - 1] & 0xC7 == 0x05);
        assert_eq!(kinds(&ctls(LINUX, TlsOptions::executable(), "shared_addr")), [RelocKind::X86TpOff32]);

        let so = ctls(LINUX, TlsOptions::default(), "bump");
        assert!(kinds(&so) == [RelocKind::X86TlsGd, RelocKind::X86CallPc32, RelocKind::X86TlsGd, RelocKind::X86CallPc32] && has_tga(&so) && so.unwind != UnwindInfo::CompactUnwind(0x0201_0000));
        assert_eq!(kinds(&ctls(LINUX, TlsOptions { model: TlsModel::InitialExec, ..TlsOptions::default() }, "bump")), [RelocKind::X86GotTpOff32; 2]);
        let st = TlsOptions { shared: false, local_definitions: false, model: TlsModel::GeneralDynamic };
        assert!(kinds(&ctls(LINUX, st, "bump")) == [RelocKind::X86TpOff32, RelocKind::X86GotTpOff32] && kinds(&ctls(LINUX, st, "shared_addr")) == [RelocKind::X86GotTpOff32]);
        assert!(has_tga(&ctls(LINUX, TlsOptions { model: TlsModel::LocalDynamic, ..TlsOptions::default() }, "bump")));
        assert_eq!(kinds(&ctls(DARWIN, TlsOptions::executable(), "bump")), [RelocKind::X86TlvPcRel32; 2]);

        // High-register REX bits + single-use LE fold into fs: access
        let mut many = String::from("data @t local tls align 8 zero 64\nfunc @many(i64, i64, i64, i64, i64, i64) -> i64 export {\nblock0(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64):\n");
        for k in 0..12 { many += &format!("  p{k} = tls_addr @t\n  o{k} = iconst.i64 {}\n  q{k} = iadd p{k}, o{k}\n  l{k} = load.i64 q{k}\n", k * 4); }
        many += "  s0 = iadd l0, a0\n";
        for k in 1..12 { many += &format!("  s{k} = iadd s{}, l{k}\n", k - 1); }
        let mm = parse_verify(&(many + "  t0 = iadd s11, a1\n  t1 = iadd t0, a2\n  t2 = iadd t1, a3\n  t3 = iadd t2, a4\n  t4 = iadd t3, a5\n  return t4\n}\n"));
        let mc = forge_x86_64::isa_with_tls(Triple::parse(LINUX).unwrap(), TlsOptions::executable()).compile_function(&mm.decls, mm.defined_funcs().next().unwrap().1, &mut CodegenContext::default()).unwrap();
        assert!(!has_tga(&mc));
        for r in &mc.relocs {
            let at = r.offset as usize;
            let (rex, modrm) = if mc.code[at - 1] == 0x24 { (mc.code[at - 4], mc.code[at - 2]) } else { (mc.code[at - 3], mc.code[at - 1]) };
            assert!(r.kind == RelocKind::X86TpOff32 && rex & 0xF8 == 0x48 && ((rex >> 2) & 1) == (rex & 1) && modrm >> 6 == 2 && ((modrm >> 3) & 7) == (modrm & 7));
        }
        for (nm, op) in [("read", 0x8B), ("write", 0x89)] {
            let cf = ctls(LINUX, TlsOptions::executable(), nm);
            let at = cf.relocs[0].offset as usize;
            assert!(kinds(&cf) == [RelocKind::X86TpOff32] && !cf.code.windows(2).any(|w| w[0] & 0xF8 == 0x48 && w[1] == 0x8D));
            assert!((cf.code[at - 5], cf.code[at - 4] & 0xF8, cf.code[at - 3], cf.code[at - 2] & 0xC7, cf.code[at - 1], cf.relocs[0].addend) == (0x64, 0x48, op, 0x04, 0x25, 0));
        }
        assert_eq!(ctls(LINUX, TlsOptions::executable(), "read_at").relocs[0].addend, 4);
        assert_eq!(tp_loads(&ctls(LINUX, TlsOptions::executable(), "read_write").code), 1);
    }

    #[test]
    fn variadic_calls_definitions_and_i128_rules() {
        let caller = |decl: &str, args: &str| format!("decl @callee{decl} -> i32 import\nfunc @caller(i64, i64) -> i32 export {{\nblock0(a: i64, b: i64):\n  z = iconst.i64 0\n  r = call @callee({args})\n  return r\n}}\n");
        for (short, exact) in [
            (caller("(i64, i64, i64, ... i64, f64, i32, i64)", "z, z, z, a"), caller("(i64, i64, i64, ... i64)", "z, z, z, a")),
            (caller("(i64, ... i64, f64)", "a"), caller("(i64, ...)", "a")),
            (caller("(i64, ... i64, i64, i64, i64, i64, i64, f64, i64)", "a, b, a, b, a, b, a"), caller("(i64, ... i64, i64, i64, i64, i64, i64)", "a, b, a, b, a, b, a")),
            (caller("(i64, ... i128, i64)", "a, b"), caller("(i64, ... i64)", "a, b")),
        ] {
            for t in [LINUX, DARWIN, WIN64] { assert_eq!(compile_for(t, &short).code, compile_for(t, &exact).code, "{t}"); }
        }
        for (ir, msg) in [
            (caller("(i64, i64, ... i64)", "a"), "call arguments"), (caller("(i64, i64)", "a"), "call arguments"), (caller("(i128)", "a"), "call arguments"),
            ("func @v(i128) -> i64 export {\nblock0(a: i64):\n  return a\n}\n".into(), "entry block params"),
            ("func @v(i64, i64) -> i64 export {\nblock0(a: i64):\n  return a\n}\n".into(), "entry block params"),
        ] {
            let m = forge_ir::parse::parse_module(&ir).unwrap();
            assert!(forge_ir::verify::verify_module(&m).is_err());
            for t in [LINUX, DARWIN, WIN64] {
                assert!(matches!(compile_mod(&m, None, t, &mut CodegenContext::default()), Err(CodegenError::Invalid(s)) if s.contains(msg)));
            }
        }
        let xmm_saves = |c: &[u8]| c.windows(3).filter(|w| w[0] == 0x0f && matches!(w[1], 0x11 | 0x29) && w[2] >> 6 != 3).count();
        let def = |p: &str, ns: &str| format!("func @v({p}...) -> i64 export {{\nblock0({ns}):\n  p = variadic_start\n  x = load.i64 p\n  return x\n}}\n");
        let (ints, flts, nine) = (def("i64, ", "a: i64"), def("f64, f64, f64, ", "a: f64, b: f64, c: f64"), def("f64, f64, f64, f64, f64, f64, f64, f64, f64, ", "a: f64, b: f64, c: f64, d: f64, e: f64, f: f64, g: f64, h: f64, i: f64"));
        let unread = "func @v(i64, ...) -> i64 export {\nblock0(a: i64):\n  return a\n}\n";
        for t in [LINUX, DARWIN] {
            assert_eq!((xmm_saves(&compile_for(t, &ints).code), xmm_saves(&compile_for(t, &flts).code), xmm_saves(&compile_for(t, &nine).code), xmm_saves(&compile_for(t, unread).code)), (8, 5, 0, 0));
            assert_eq!(xmm_saves(&compile_for(t, "func @v(i64, ...) -> i64 win64cc export {\nblock0(a: i64):\n  p = variadic_start\n  x = load.i64 p\n  return x\n}\n").code), 0);
        }
        assert_eq!(xmm_saves(&compile_for(WIN64, &ints).code), 0);
        assert_eq!(xmm_saves(&compile_for(WIN64, "func @v(i64, ...) -> i64 sysv64 export {\nblock0(a: i64):\n  p = variadic_start\n  x = load.i64 p\n  return x\n}\n").code), 8);

        // Variadic i128: fixed ok, anonymous direct & indirect rejected
        let fixed128 = "decl @v(i128, ...) -> i64 import\nfunc @caller(i64, i128) -> i64 export {\nblock0(a: i64, x: i128):\n  r = call @v(x, a)\n  return r\n}\n";
        for t in [LINUX, DARWIN, WIN64] { compile_for(t, fixed128); }
        for bad in [
            "decl @v(i64, ...) -> i64 import\nfunc @caller(i64, i128) -> i64 export {\nblock0(a: i64, x: i128):\n  r = call @v(a, x)\n  return r\n}\n",
            "func @caller(i64, i128) -> i64 export {\n  sig0 = (i64, ...) -> i64\nblock0(a: i64, x: i128):\n  p = symbol_addr @caller\n  r = call_indirect sig0, p(a, x)\n  return r\n}\n",
        ] {
            assert!(matches!(try_compile(LINUX, bad), Err(CodegenError::Unsupported(m)) if m.contains("variadic i128")));
        }
    }

    #[test]
    fn stack_protector_guards_and_tail_call_suppression() {
        let relocs_to = |cf: &CompiledFunction, lc: LibCall| cf.relocs.iter().filter(|r| r.target == RelocTarget::LibCall(lc)).map(|r| r.kind).collect::<Vec<_>>();
        let fs_loads = |c: &[u8]| c.windows(9).filter(|w| w[0] == 0x64 && w[1] & 0xfb == 0x48 && w[2] == 0x8b && w[3] & 0xc7 == 0x04 && w[4] == 0x25 && w[5..] == [0x28, 0, 0, 0]).count();
        let br_op = |cf: &CompiledFunction, tgt: RelocTarget| cf.relocs.iter().filter(|r| r.target == tgt).filter_map(|r| match (r.kind, &cf.code[r.offset as usize - 2..r.offset as usize]) {
            (RelocKind::X86CallPc32, &[_, op]) => Some(op), (RelocKind::X86GotPcRel32, &[0xff, 0x15]) => Some(0xe8), (RelocKind::X86GotPcRel32, &[0xff, 0x25]) => Some(0xe9), _ => None,
        }).collect::<Vec<_>>();
        let buf = |mode: &str| format!("decl @fill(i64, i64) import\ndecl @g(i64) -> i64 import\nfunc @buf(i64) -> i64 export {{\n  stack_protector {mode}\n  ss0 = slot 32 align 1\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  call @fill(v1, v0)\n  v2 = call @g(v0)\n  return v2\n}}\n");

        let lin = compile_for(LINUX, &buf("strong"));
        assert!(fs_loads(&lin.code) == 2 && relocs_to(&lin, LibCall::StackChkGuard).is_empty() && br_op(&lin, RelocTarget::LibCall(LibCall::StackChkFail)) == [0xe8]);
        let canary = lin.code.windows(4).find(|w| w[0] & 0xfb == 0x48 && w[1] == 0x89 && w[2] & 0xc7 == 0x45).unwrap()[3] as i8;
        let buffer = lin.code.windows(4).find(|w| w[0] & 0xfb == 0x48 && w[1] == 0x8d && w[2] & 0xc7 == 0x45).unwrap()[3] as i8;
        assert!(canary >= buffer + 32 && canary < 0);

        let dar = compile_for(DARWIN, &buf("all"));
        assert!(fs_loads(&dar.code) == 0 && relocs_to(&dar, LibCall::StackChkGuard) == [RelocKind::X86GotPcRel32; 2] && br_op(&dar, RelocTarget::LibCall(LibCall::StackChkFail)) == [0xe8]);
        let msvc = compile_for(WIN64, &buf("all"));
        assert!(fs_loads(&msvc.code) == 0 && relocs_to(&msvc, LibCall::SecurityCookie) == [RelocKind::X86PcRel32; 2] && br_op(&msvc, RelocTarget::LibCall(LibCall::SecurityCheckCookie)) == [0xe8] && relocs_to(&msvc, LibCall::StackChkFail).is_empty());
        let gnu = compile_for(WIN64_GNU, &buf("all"));
        assert!(relocs_to(&gnu, LibCall::StackChkGuard) == [RelocKind::X86PcRel32; 2] && br_op(&gnu, RelocTarget::LibCall(LibCall::StackChkFail)) == [0xe8]);
        let none = compile_for(LINUX, &buf("none"));
        assert!(fs_loads(&none.code) == 0 && none.relocs.iter().all(|r| !matches!(r.target, RelocTarget::LibCall(_))));

        let tail = |m: &str| format!("decl @g(i64) -> i64 import\nfunc @t(i64) -> i64 export {{\n  stack_protector {m}\nblock0(v0: i64):\n  v1 = call @g(v0)\n  return v1\n}}\n");
        let g = RelocTarget::Func(forge_ir::FuncId(0));
        let tp = compile_for(LINUX, &tail("all"));
        assert!(br_op(&compile_for(LINUX, &tail("none")), g) == [0xe9] && br_op(&tp, g) == [0xe8] && fs_loads(&tp.code) == 2);

        let itail = |m: &str| format!("func @t(i64, i64) -> i64 export {{\n  stack_protector {m}\n  sig0 = (i64) -> i64\nblock0(fp: i64, x: i64):\n  v1 = call_indirect sig0, fp(x)\n  return v1\n}}\n");
        let ff_op = |c: &[u8], op: u8| c.windows(2).any(|w| w[0] == 0xff && (w[1] & 0xf8) == (0xc0 | (op << 3)));
        let (iu, ip) = (compile_for(LINUX, &itail("none")), compile_for(LINUX, &itail("all")));
        assert!(ff_op(&iu.code, 4) && !ff_op(&iu.code, 2) && ff_op(&ip.code, 2) && !ff_op(&ip.code, 4) && fs_loads(&ip.code) == 2);
    }
}
