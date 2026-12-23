//! Fold eight reflected CRC feedback steps over a byte to two nibble lookups.
//! A 16-entry table occupies 64 bytes. The polynomial comes from the IR.
use crate::{OptLevel, PassCtx, dce, util::make1};
use forge_ir::*;

fn byte_step(f: &Function, args: [Value; 2]) -> Option<(Value, u32)> {
    let (state, poly) =
        forge_ir::crc::reflected_byte(f, args, |v| f.iconst_value(v).map(|n| u64::from(n as u32)))?;
    // Only introduce a lookup when a byte feeds the running checksum.
    forge_ir::crc::byte_input(f, state).map(|_| (state, poly))
}

fn table(decls: &mut ModuleDecls, poly: u32) -> DataId {
    // The table address never escapes. Let object writers fold it like other
    // anonymous read-only allocations and omit its local symbol.
    let mut name = format!("__forge_alloc.crc4_{poly:08x}");
    while decls.data_by_name(&name).is_some() || decls.func_by_name(&name).is_some() {
        name.push('_');
    }
    let id = decls.declare_data(&name, Linkage::Local, DataKind::ReadOnly);
    let mut bytes = Vec::with_capacity(64);
    for mut n in 0..16u32 {
        for _ in 0..4 {
            n = (n >> 1) ^ (poly & 0u32.wrapping_sub(n & 1));
        }
        bytes.extend(n.to_le_bytes());
    }
    // Keep every entry in the same 64-byte cache line.
    decls.define_data(id, 64, bytes, Vec::new());
    id
}

fn replace(f: &mut Function, block: Block, end: Inst, mut state: Value, table: DataId, poly: u32) {
    let mut seq = Vec::new();
    let mut emit = |d, ty| {
        let (inst, value) = make1(f, d, ty);
        seq.push(inst);
        value
    };
    let base = emit(
        InstData::SymbolAddr {
            sym: Symbol::Data(table),
            offset: 0,
        },
        Type::PTR,
    );
    let mask = emit(
        InstData::Iconst {
            ty: Type::I32,
            imm: 15,
        },
        Type::I32,
    );
    let four = emit(
        InstData::Iconst {
            ty: Type::I32,
            imm: 4,
        },
        Type::I32,
    );
    let scale = emit(
        InstData::Iconst {
            ty: Type::PTR,
            imm: 2,
        },
        Type::PTR,
    );
    // One step is s' = (s >> 4) ^ table[s & 15]. For IEEE, the
    // low nibble of table[i] is (i << 2) & 15. Compute the second
    // index from the original state so the loads can issue together.
    let second = if poly == 0xedb8_8320 {
        let two = emit(InstData::Iconst { ty: Type::I32, imm: 2 }, Type::I32);
        let low = emit(InstData::Binary { op: BinaryOp::Ishl, args: [state, two] }, Type::I32);
        let high = emit(InstData::Binary { op: BinaryOp::Ushr, args: [state, four] }, Type::I32);
        Some(emit(InstData::Binary { op: BinaryOp::Bxor, args: [low, high] }, Type::I32))
    } else {
        None
    };
    for index in [None, second] {
        let nibble = emit(
            InstData::Binary {
                op: BinaryOp::Band,
                args: [index.unwrap_or(state), mask],
            },
            Type::I32,
        );
        let index = emit(
            InstData::Unary {
                op: UnaryOp::Uext,
                ty: Type::PTR,
                arg: nibble,
            },
            Type::PTR,
        );
        let off = emit(
            InstData::Binary {
                op: BinaryOp::Ishl,
                args: [index, scale],
            },
            Type::PTR,
        );
        let addr = emit(
            InstData::Binary {
                op: BinaryOp::Iadd,
                args: [base, off],
            },
            Type::PTR,
        );
        let entry = emit(
            InstData::Load {
                addr,
                offset: 0,
                ty: Type::I32,
                flags: MemFlags::READONLY.with(MemFlags::NOTRAP),
            },
            Type::I32,
        );
        let shifted = emit(
            InstData::Binary {
                op: BinaryOp::Ushr,
                args: [state, four],
            },
            Type::I32,
        );
        state = emit(
            InstData::Binary {
                op: BinaryOp::Bxor,
                args: [shifted, entry],
            },
            Type::I32,
        );
    }
    let pos = f.block_insts(block).iter().position(|&i| i == end).unwrap();
    f.blocks[block.index()].insts.splice(pos..pos, seq);
    f.replace_uses(f.first_result(end), state);
}

fn find_matches(f: &Function) -> Vec<(Block, Inst, Value, u32)> {
    let mut matches = Vec::new();
    for (b, i) in f.layout_insts() {
        if let InstData::Binary {
            op: BinaryOp::Bxor,
            args,
        } = *f.inst(i)
            && f.value_type(f.first_result(i)) == Type::I32
            && let Some((state, poly)) = byte_step(f, args)
        {
            matches.push((b, i, state, poly));
        }
    }
    matches
}

type CrcFuncMatches = (usize, Vec<(Block, Inst, Value, u32)>);

/// Whether function `idx` on AArch64 will lower reflected byte CRC steps to
/// hardware `crc32b`/`crc32cb` in `forge-aarch64`, so the software nibble-table
/// rewrite must leave the IR pattern intact.
fn has_aarch64_hw_crc(decls: &ModuleDecls, idx: usize, crc_override: Option<bool>) -> bool {
    if !decls.aarch64 {
        return false;
    }
    if let Some(v) = crc_override {
        return v;
    }
    decls.funcs[idx].target_features().iter().any(|t| {
        matches!(
            t.as_str(),
            "crc"
                | "v8.1a"
                | "v8.2a"
                | "v8.3a"
                | "v8.4a"
                | "v8.5a"
                | "v8.6a"
                | "v8.7a"
                | "v8.8a"
                | "v8.9a"
                | "v9a"
                | "v9.1a"
                | "v9.2a"
                | "v9.3a"
                | "v9.4a"
                | "v9.5a"
        )
    })
}

pub fn run(m: &mut Module, level: OptLevel) {
    let crc_override = m
        .decls
        .aarch64
        .then(|| std::env::var("FORGE_AARCH64_CRC").ok().map(|v| v != "0"))
        .flatten();
    run_with_override(m, level, crc_override);
}

fn run_with_override(m: &mut Module, level: OptLevel, crc_override: Option<bool>) {
    if m.decls.aarch64 && crc_override == Some(true) {
        return;
    }
    let nf = m.bodies.len();
    let threads = forge_ir::threads::limit().min(nf / 64 + 1);
    let found: Vec<CrcFuncMatches> = if threads <= 1 {
        (0..nf)
            .filter_map(|idx| {
                if has_aarch64_hw_crc(&m.decls, idx, crc_override) {
                    return None;
                }
                let f = m.bodies[idx].as_ref()?;
                let matches = find_matches(f);
                (!matches.is_empty()).then_some((idx, matches))
            })
            .collect()
    } else {
        let chunk = nf.div_ceil(threads);
        let slots: Vec<std::sync::Mutex<Vec<CrcFuncMatches>>> =
            (0..threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let decls = &m.decls;
        let bodies = &m.bodies;
        forge_ir::threads::run(threads, || {
            loop {
                let cid = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cid >= threads {
                    break;
                }
                let start = (cid * chunk).min(nf);
                let end = (start + chunk).min(nf);
                let mut hit = Vec::new();
                for (off, body) in bodies[start..end].iter().enumerate() {
                    let idx = start + off;
                    if has_aarch64_hw_crc(decls, idx, crc_override) {
                        continue;
                    }
                    if let Some(f) = body.as_ref() {
                        let matches = find_matches(f);
                        if !matches.is_empty() {
                            hit.push((idx, matches));
                        }
                    }
                }
                *slots[cid].lock().unwrap() = hit;
            }
        });
        let mut out = Vec::new();
        for slot in slots {
            out.extend(slot.into_inner().unwrap());
        }
        out
    };
    if found.is_empty() {
        return;
    }
    let mut tables = std::collections::BTreeMap::new();
    for (idx, matches) in found {
        let f = m.bodies[idx].as_mut().unwrap();
        for (b, i, state, poly) in matches {
            let id = *tables
                .entry(poly)
                .or_insert_with(|| table(&mut m.decls, poly));
            replace(f, b, i, state, id, poly);
        }
        f.resolve_all_aliases();
        let cx = PassCtx { decls: &m.decls, level: crate::capped(level, f), attrs: None };
        dce::run(f, &cx);
        // The late rewrite introduces a symbol address after the usual LICM pass.
        crate::licm::run(f, &cx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_crc_matches_single_threaded() {
        use std::fmt::Write;
        const CHILD: &str = "FORGE_TEST_PARALLEL_CRC_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let run_child = |threads: &str| {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "crc::tests::parallel_crc_matches_single_threaded", "--nocapture"])
                    .env_remove("CARGO_MAKEFLAGS")
                    .env_remove("MAKEFLAGS")
                    .env_remove("MFLAGS")
                    .env("FORGE_CODEGEN_THREADS", threads)
                    .env(CHILD, threads)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "threads={threads}: {out:?}");
                String::from_utf8(out.stdout).unwrap()
            };
            let single = run_child("1");
            let multi = run_child("4");
            fn extract(s: &str) -> &str {
                let start = s.find("===BEGIN===").expect("missing BEGIN marker");
                let end = s.find("===END===").expect("missing END marker");
                &s[start..end]
            }
            assert_eq!(extract(&single), extract(&multi));
            return;
        }

        let expected_threads: usize = std::env::var(CHILD).unwrap().parse().unwrap();
        assert_eq!(forge_ir::threads::limit(), expected_threads);

        let mut src = String::new();
        // 130 functions (>= 128) mixing two CRC polynomials and non-CRC bodies.
        for k in 0..130 {
            if k % 16 == 0 {
                let poly = if (k / 16) % 2 == 0 { 0xedb8_8320u32 } else { 0x82f6_3b78u32 };
                writeln!(
                    src,
                    "func @crc_{k}(i32, i8) -> i32 export {{\nblock0(v0: i32, v1: i8):\n  v2 = uext.i32 v1\n  v3 = bxor v0, v2\n  v4 = iconst.i32 1\n  v5 = iconst.i32 {poly}"
                ).unwrap();
                let mut state = 3;
                for i in 0..8 {
                    let shift = 6 + i * 5;
                    writeln!(src, "  v{shift} = ushr v{state}, v4").unwrap();
                    writeln!(src, "  v{} = band v{state}, v4", shift + 1).unwrap();
                    writeln!(src, "  v{} = ineg.i32 v{}", shift + 2, shift + 1).unwrap();
                    writeln!(src, "  v{} = band v5, v{}", shift + 3, shift + 2).unwrap();
                    state = shift + 4;
                    writeln!(src, "  v{state} = bxor v{shift}, v{}", shift + 3).unwrap();
                }
                writeln!(src, "  return v{state}\n}}").unwrap();
            } else {
                writeln!(
                    src,
                    "func @other_{k}(i32) -> i32 export {{\nblock0(x: i32):\n  c = iconst.i32 {k}\n  y = iadd x, c\n  return y\n}}"
                ).unwrap();
            }
        }
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        run(&mut m, OptLevel::O2);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!(m.decls.datas.len(), 2, "expected one table per distinct polynomial");
        println!("===BEGIN===\n{m}\n===END===");
    }

    #[test]
    fn skips_aarch64_functions_with_hw_crc_feature() {
        use std::fmt::Write;
        let crc_fn = |name: &str, attrs: &str| {
            let mut s = format!(
                "func @{name}(i32, i8) -> i32 export{attrs} {{\nblock0(v0: i32, v1: i8):\n  v2 = uext.i32 v1\n  v3 = bxor v0, v2\n  v4 = iconst.i32 1\n  v5 = iconst.i32 3988292384\n"
            );
            let mut state = 3;
            for i in 0..8 {
                let shift = 6 + i * 5;
                writeln!(s, "  v{shift} = ushr v{state}, v4").unwrap();
                writeln!(s, "  v{} = band v{state}, v4", shift + 1).unwrap();
                writeln!(s, "  v{} = ineg.i32 v{}", shift + 2, shift + 1).unwrap();
                writeln!(s, "  v{} = band v5, v{}", shift + 3, shift + 2).unwrap();
                state = shift + 4;
                writeln!(s, "  v{state} = bxor v{shift}, v{}", shift + 3).unwrap();
            }
            writeln!(s, "  return v{state}\n}}").unwrap();
            s
        };
        let src = format!(
            "{}\n{}\n{}",
            crc_fn("crc_sw", ""),
            crc_fn("crc_hw", " target_features \"crc\""),
            crc_fn("crc_v81", " target_features \"v8.1a\""),
        );
        let uses_table = |m: &Module, name: &str| {
            let id = m.decls.func_by_name(name).unwrap();
            m.body(id)
                .unwrap()
                .layout_insts()
                .any(|(_, i)| matches!(m.body(id).unwrap().inst(i), InstData::SymbolAddr { .. }))
        };

        // Default (no env override): software table for `crc_sw`, hardware pattern preserved for `crc_hw` & `crc_v81`.
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        m.decls.aarch64 = true;
        run_with_override(&mut m, OptLevel::O2, None);
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(uses_table(&m, "crc_sw"), "plain function should get nibble table:\n{m}");
        assert!(!uses_table(&m, "crc_hw"), "crc function must stay intact for hardware crc32b:\n{m}");
        assert!(!uses_table(&m, "crc_v81"), "v8.1a function must stay intact for hardware crc32b:\n{m}");

        // Explicit `Some(false)` (FORGE_AARCH64_CRC=0): folds all three.
        let mut m_off = forge_ir::parse::parse_module(&src).unwrap();
        m_off.decls.aarch64 = true;
        run_with_override(&mut m_off, OptLevel::O2, Some(false));
        assert!(uses_table(&m_off, "crc_sw") && uses_table(&m_off, "crc_hw") && uses_table(&m_off, "crc_v81"));

        // Explicit `Some(true)` (FORGE_AARCH64_CRC=1): skips all three.
        let mut m_on = forge_ir::parse::parse_module(&src).unwrap();
        m_on.decls.aarch64 = true;
        run_with_override(&mut m_on, OptLevel::O2, Some(true));
        assert!(!uses_table(&m_on, "crc_sw") && !uses_table(&m_on, "crc_hw") && !uses_table(&m_on, "crc_v81"));
        assert!(m_on.decls.datas.is_empty());
    }
}
