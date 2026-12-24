//! Debug info (DWARF 4 line tables, DIEs, variables, and CodeView `.debug$S`/`.debug$T`)
//! across all native targets.

use forge::ir::{DebugTypeKind, DebugVar, unpack_loc};
use object::{Object, ObjectSection};
use std::process::Command;

const TRIPLES: [&str; 4] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-unknown-linux-gnu"];
const WORK: [(u32, u32, u32); 5] = [(0, 11, 5), (0, 12, 9), (0, 13, 5), (0, 14, 9), (0, 15, 5)];
const LEAF: [(u32, u32, u32); 2] = [(1, 4, 5), (1, 5, 9)];

fn module(debug: bool) -> forge::ir::Module {
    let loc = |(f, l, c): (u32, u32, u32)| if debug { format!("  loc {f} {l} {c}\n") } else { String::new() };
    let hdr = if debug { "debug \"forge\" \"unit\" \"/src\"\ndfile \"lib.rs\"\ndfile \"other.rs\"\ndfunc @work \"m::work\" 0 10\ndfunc @leaf \"m::leaf\" 1 3\n" } else { "" };
    forge::ir::parse::parse_module(&format!(
        "{hdr}decl @ext(i64) -> i64 import\n\
         func @leaf(i64, i64) -> i64 local {{\nblock0(v0: i64, v1: i64):\n{}  v2 = load.i64 v0\n  v3 = imul v2, v1\n{}  store v3, v0+16\n  return v3\n}}\n\
         func @work(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n{}  v2 = load.i64 v0\n{}  v3 = imul v2, v1\n  store v3, v0+8\n{}  v4 = call @ext(v3)\n{}  v5 = call @leaf(v0, v4)\n{}  v6 = iadd v5, v2\n  return v6\n}}\n",
        loc(LEAF[0]), loc(LEAF[1]), loc(WORK[0]), loc(WORK[1]), loc(WORK[2]), loc(WORK[3]), loc(WORK[4])
    ))
    .unwrap()
}

fn compile(m: &forge::ir::Module, triple: &str) -> Vec<(String, forge::CompiledFunction)> {
    let isa = forge::lookup_isa(triple).unwrap();
    forge::compile_functions(&*isa, m, 1).unwrap().0.into_iter().map(|(id, f)| (m.decls.func(id).name.clone(), f)).collect()
}

fn emit(m: &forge::ir::Module, triple: &str, opt_level: forge::OptLevel) -> Vec<u8> {
    let opts = forge::CompileOptions { triple: triple.into(), opt_level, verify: true, threads: 1, ..Default::default() };
    forge::compile_module(m.clone(), &opts).unwrap()
}

fn debug_sec<'a>(obj: &'a object::File<'a>, name: &str) -> Option<&'a [u8]> {
    let (e, m) = (format!(".debug_{name}"), format!("__debug_{name}"));
    obj.sections().find(|s| s.name().is_ok_and(|n| n == e || n == m)).map(|s| s.data().unwrap())
}

fn locations(f: &forge::CompiledFunction) -> Vec<(u32, u32, u32)> {
    assert!(f.lines.is_sorted_by_key(|l| l.0) && f.lines.iter().all(|l| (l.0 as usize) < f.code.len()), "{:?}", f.lines);
    f.lines.iter().map(|l| unpack_loc(l.1)).collect()
}

fn in_order(rows: &[(u32, u32, u32)], want: &[(u32, u32, u32)]) -> bool {
    let mut it = rows.iter();
    want.iter().all(|w| it.any(|r| r == w))
}

fn find_dwarfdump() -> Option<&'static str> {
    ["llvm-dwarfdump", "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/llvm-dwarfdump", "dwarfdump"]
        .into_iter()
        .find(|b| Command::new(b).arg("--version").output().is_ok_and(|o| o.status.success()))
}

fn verify_dwarf(bin: &str, tag: &str, bytes: &[u8]) {
    let p = std::env::temp_dir().join(format!("forge_dbg_{tag}_{}.o", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    let out = Command::new(bin).args(["--verify"]).arg(&p).output().unwrap();
    let _ = std::fs::remove_file(&p);
    assert!(out.status.success(), "{tag}: {bin} --verify failed:\n{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}

#[derive(Debug, Clone, PartialEq)]
struct Row { offset: u64, file: u64, line: i64, column: u64, prologue_end: bool, end_sequence: bool }

struct Cursor<'a>(&'a [u8]);
impl Cursor<'_> {
    fn u8(&mut self) -> u8 { let b = self.0[0]; self.0 = &self.0[1..]; b }
    fn uint(&mut self, n: usize) -> u64 { let mut b = [0; 8]; b[..n].copy_from_slice(&self.0[..n]); self.0 = &self.0[n..]; u64::from_le_bytes(b) }
    fn leb(&mut self, signed: bool) -> i64 {
        let (mut v, mut s) = (0i64, 0);
        loop {
            let b = self.u8();
            v |= i64::from(b & 0x7f) << s;
            s += 7;
            if b & 0x80 == 0 { return if signed && b & 0x40 != 0 { v | (-1 << s) } else { v }; }
        }
    }
    fn string(&mut self) -> String {
        let n = self.0.iter().position(|&b| b == 0).unwrap();
        let s = String::from_utf8(self.0[..n].to_vec()).unwrap();
        self.0 = &self.0[n + 1..];
        s
    }
}

/// Decodes a DWARF 4 `.debug_line` unit into `(file_names, sequences)`.
fn line_program(section: &[u8]) -> (Vec<String>, Vec<Vec<Row>>) {
    let mut c = Cursor(section);
    assert_eq!((c.uint(4) as usize, c.uint(2)), (section.len() - 4, 4));
    let header_len = c.uint(4) as usize;
    let program_at = section.len() - c.0.len() + header_len;
    assert_eq!((c.u8(), c.u8(), c.u8()), (1, 1, 1));
    let (line_base, line_range, opcode_base) = (c.u8() as i8, c.u8(), c.u8());
    let lengths: Vec<u8> = (1..opcode_base).map(|_| c.u8()).collect();
    assert_eq!(c.u8(), 0);
    let mut files = Vec::new();
    loop {
        let name = c.string();
        if name.is_empty() { break; }
        assert_eq!((c.leb(false), c.leb(false), c.leb(false)), (0, 0, 0));
        files.push(name);
    }
    assert_eq!(section.len() - c.0.len(), program_at);
    let new = || Row { offset: 0, file: 1, line: 1, column: 0, prologue_end: false, end_sequence: false };
    let (mut seqs, mut rows, mut r) = (Vec::new(), Vec::new(), new());
    while !c.0.is_empty() {
        let op = c.u8();
        if op >= opcode_base {
            let adj = op - opcode_base;
            r.offset += u64::from(adj / line_range);
            r.line += i64::from(line_base) + i64::from(adj % line_range);
            rows.push(r.clone());
            r.prologue_end = false;
            continue;
        }
        match op {
            0 => {
                let len = c.leb(false) as usize;
                match c.u8() {
                    1 => { r.end_sequence = true; rows.push(r.clone()); seqs.push(std::mem::take(&mut rows)); r = new(); }
                    2 => { assert_eq!(len, 9); c.uint(8); r.offset = 0; }
                    sub => panic!("extended opcode {sub}"),
                }
            }
            1 => { rows.push(r.clone()); r.prologue_end = false; }
            2 => r.offset += c.leb(false) as u64,
            3 => r.line += c.leb(true),
            4 => r.file = c.leb(false) as u64,
            5 => r.column = c.leb(false) as u64,
            8 => r.offset += u64::from((255 - opcode_base) / line_range),
            10 => r.prologue_end = true,
            _ => panic!("opcode {op} (lengths {lengths:?})"),
        }
    }
    assert!(rows.is_empty());
    (files, seqs)
}

#[test]
fn line_tables_code_invariance_and_inlining() {
    let (with, without) = (module(true), module(false));
    let mut inlined = module(true);
    forge::optimize_module(&mut inlined, forge::OptLevel::O2);
    let work_body = inlined.body(inlined.decls.func_by_name("work").unwrap()).unwrap();
    assert!(!work_body.layout_insts().any(|(_, i)| matches!(work_body.inst(i), forge::ir::InstData::Call { callee, .. } if inlined.decls.func(*callee).name == "leaf")));

    for triple in TRIPLES {
        let (a, b) = (compile(&with, triple), compile(&without, triple));
        assert_eq!(a.len(), b.len());
        for ((name, fa), (_, fb)) in a.iter().zip(&b) {
            assert_eq!(fa.code, fb.code, "{triple} {name}");
            assert!(!fa.lines.is_empty() && fb.lines.is_empty(), "{triple} {name}");
            let rows = locations(fa);
            assert!(rows.windows(2).all(|w| w[0] != w[1]), "{triple} {name}: {rows:?}");
            let want = if name == "work" { WORK.as_slice() } else { LEAF.as_slice() };
            assert!(in_order(&rows, want), "{triple} {name}: {rows:?}");
        }
        let inl_rows = locations(&compile(&inlined, triple).into_iter().find(|f| f.0 == "work").unwrap().1);
        assert!(in_order(&inl_rows, &[WORK[0], WORK[2], LEAF[0], LEAF[1], WORK[4]]), "{triple}: {inl_rows:?}");

        let bytes_no = emit(&without, triple, forge::OptLevel::O0);
        let obj_no = object::File::parse(&*bytes_no).unwrap();
        assert!(!obj_no.sections().any(|s| s.name().is_ok_and(|n| n.contains("debug_"))), "{triple}");

        for level in [forge::OptLevel::O0, forge::OptLevel::O2] {
            let bytes = emit(&with, triple, level);
            let obj = object::File::parse(&*bytes).unwrap();
            assert!(debug_sec(&obj, "info").is_some() && debug_sec(&obj, "abbrev").is_some() && debug_sec(&obj, "str").is_some(), "{triple}");
            let (files, seqs) = line_program(debug_sec(&obj, "line").unwrap());
            assert_eq!(files, ["lib.rs", "other.rs"], "{triple}");
            let is_o2 = level == forge::OptLevel::O2;
            let nfuncs = if is_o2 { 1 } else { 2 };
            assert_eq!(seqs.len(), if triple.ends_with("darwin") { 1 } else { nfuncs }, "{triple} {level:?}");
            let mut funcs = Vec::new();
            for seq in &seqs {
                let (end, rows) = seq.split_last().unwrap();
                assert!(end.end_sequence && rows.iter().all(|r| !r.end_sequence) && seq.is_sorted_by_key(|r| r.offset) && end.offset > 0 && rows[0].offset == 0);
                let starts: Vec<usize> = (0..rows.len()).filter(|&i| rows.get(i + 1).is_some_and(|r| r.prologue_end)).collect();
                assert_eq!(starts[0], 0);
                for (k, &i) in starts.iter().enumerate() {
                    funcs.push(rows[i..starts.get(k + 1).copied().unwrap_or(rows.len())].to_vec());
                }
            }
            assert_eq!(funcs.len(), nfuncs, "{triple} {level:?}");
            for rows in &funcs {
                assert!(rows[0].column == 0 && !rows[0].prologue_end && [(1, 10), (2, 3)].contains(&(rows[0].file, rows[0].line)));
                assert!(rows[1].prologue_end && rows.iter().filter(|r| r.prologue_end).count() == 1 && rows[1..].iter().all(|r| r.column != 0));
            }
            let work = funcs.iter().find(|s| s[0].file == 1).unwrap();
            let at: Vec<_> = work.iter().map(|r| (r.file as u32 - 1, r.line as u32, r.column as u32)).collect();
            assert!(in_order(&at, &WORK[..3]) && in_order(&at, &LEAF) == is_o2, "{triple} {level:?}: {at:?}");
        }
    }
}

#[test]
fn shrink_wrapped_function_keeps_valid_debug_line_and_identical_code() {
    let make = |debug: bool| {
        let loc = |line: u32| if debug { format!("  loc 0 {line} 5\n") } else { String::new() };
        let hdr = if debug { "debug \"forge\" \"unit\" \"/src\"\ndfile \"sw.rs\"\ndfunc @guarded \"m::guarded\" 0 10\n" } else { "" };
        forge::ir::parse::parse_module(&format!(
            "{hdr}decl @ext(i64, i64) -> i64 import\n\
             func @guarded(i64, i64, i64) -> i64 export {{\nblock0(a: i64, b: i64, c: i64):\n{}  brif c, block_body, block_ret\n\
             block_ret:\n{}  z = iconst.i64 0\n  return z\n\
             block_body:\n{}  r1 = call @ext(a, b)\n{}  r2 = call @ext(r1, a)\n{}  s = iadd r2, b\n  return s\n}}\n",
            loc(11), loc(12), loc(14), loc(15), loc(16)
        ))
        .unwrap()
    };
    let (with, without) = (make(true), make(false));
    for triple in TRIPLES {
        let (a, b) = (compile(&with, triple), compile(&without, triple));
        assert_eq!(a[0].1.code, b[0].1.code, "{triple}");
        let prologue_offset = match a[0].1.unwind {
            forge_codegen::UnwindInfo::CompactUnwindAt { prologue_offset, .. } => prologue_offset,
            forge_codegen::UnwindInfo::DwarfCfi(ref cfi) if triple.starts_with("x86_64") && cfi[0] & 0xc0 == 0x40 => u32::from(cfi[0] & 0x3f) - 1,
            ref u => panic!("{triple}: expected shrink-wrapping, got {u:?}"),
        };
        assert!(prologue_offset > 0, "{triple}");
        let bytes = emit(&with, triple, forge::OptLevel::O2);
        let obj = object::File::parse(&*bytes).unwrap();
        let (files, seqs) = line_program(debug_sec(&obj, "line").unwrap());
        assert_eq!((files, seqs.len()), (vec!["sw.rs".into()], 1), "{triple}");
        assert!(seqs[0].is_sorted_by_key(|r| r.offset), "{triple}");
        if triple.contains("linux") {
            let eh = obj.section_by_name(".eh_frame").unwrap().data().unwrap();
            let fde = &eh[4 + u32::from_le_bytes(eh[0..4].try_into().unwrap()) as usize..];
            let units = if triple.starts_with("aarch64") { prologue_offset / 4 } else { prologue_offset + 1 };
            assert!(units > 0 && units < 64 && fde[17] == 0x40 | units as u8, "{triple}: units={units} byte={:#x}", fde[17]);
        }
    }
}

fn dbg_var(func: forge::ir::FuncId, name: &str, type_name: &str, type_size: u32, type_kind: DebugTypeKind, line: u32, arg: bool, slot: u32) -> DebugVar {
    DebugVar { func, name: name.into(), type_name: type_name.into(), type_size, type_kind, file: 0, line, arg, slot: Some(slot), offset: 0 }
}

#[test]
fn debug_variables_prologue_end_and_win64_funclet_defrange() {
    // 1. Variables across ELF, Mach-O, and MSVC CodeView.
    let src = r#"
debug "forge" "vars" "/src"
dfile "vars.rs"
dfunc @leaf "vars::leaf" 0 1
dfunc @caller "vars::caller" 0 10
decl @ext(i64) -> i64 import
func @leaf(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(v0: i64):
  loc 0 2 5
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  c = iconst.i64 42
  store c, p1
  a = load.i64 p0
  b = load.i64 p1
  r = iadd a, b
  return r
}
func @caller(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 24 align 8
block0(v0: i64):
  loc 0 11 5
  p0 = stack_addr ss0
  store v0, p0
  p1 = stack_addr ss1
  store v0, p1
  r0 = call @ext(v0)
  a = load.i64 p0
  b = load.i64 p1
  s = iadd a, b
  r = iadd s, r0
  return r
}
"#;
    let mut m = forge::ir::parse::parse_module(src).unwrap();
    let (leaf, caller) = (m.decls.func_by_name("leaf").unwrap(), m.decls.func_by_name("caller").unwrap());
    m.decls.debug.as_mut().unwrap().vars = vec![
        dbg_var(leaf, "arg_x", "i64", 8, DebugTypeKind::Signed, 1, true, 0),
        dbg_var(leaf, "local_k", "i64", 8, DebugTypeKind::Signed, 2, false, 1),
        dbg_var(caller, "arg_y", "u64", 8, DebugTypeKind::Unsigned, 10, true, 0),
        dbg_var(caller, "pair", "vars::Pair", 24, DebugTypeKind::Composite, 11, false, 1),
    ];
    let dwarfdump = find_dwarfdump();
    for triple in TRIPLES {
        let bytes = emit(&m, triple, forge::OptLevel::O0);
        let obj = object::File::parse(&*bytes).unwrap();
        let strtab = debug_sec(&obj, "str").unwrap();
        for want in [b"arg_x\0".as_slice(), b"local_k\0", b"arg_y\0", b"pair\0", b"vars::Pair\0"] {
            assert!(strtab.windows(want.len()).any(|w| w == want), "{triple}: missing {:?}", String::from_utf8_lossy(want));
        }
        if let Some(bin) = dwarfdump {
            verify_dwarf(bin, &format!("vars_{triple}"), &bytes);
        }
    }
    for triple in ["x86_64-pc-windows-msvc", "aarch64-pc-windows-msvc"] {
        let parsed = forge::Triple::parse(triple).unwrap();
        let isa: Box<dyn forge::TargetIsa> = if triple.starts_with("x86_64") { Box::new(forge_x86_64::X64Isa::new(parsed.clone())) } else { Box::new(forge_aarch64::Aarch64Isa::new(parsed.clone())) };
        let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
        let bytes = forge_object::write_object(&parsed, &m.decls, &funcs, &forge_object::ObjectOptions::default()).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let debug_s: Vec<&[u8]> = obj.sections().filter(|s| s.name() == Ok(".debug$S")).map(|s| s.data().unwrap()).collect();
        for want in [b"arg_x\0".as_slice(), b"local_k\0", b"arg_y\0", b"pair\0"] {
            assert!(debug_s.iter().any(|s| s.windows(want.len()).any(|w| w == want)), "{triple}");
        }
        assert!(obj.section_by_name(".debug$T").unwrap().data().unwrap().windows(b"vars::Pair\0".len()).any(|w| w == b"vars::Pair\0"), "{triple}");
        if let Ok(readobj) = std::env::var("FORGE_LLVM_READOBJ") {
            let p = std::env::temp_dir().join(format!("forge_dbg_vars_{triple}_{}.obj", std::process::id()));
            std::fs::write(&p, &bytes).unwrap();
            let out = Command::new(readobj).args(["--codeview"]).arg(&p).output().unwrap();
            let _ = std::fs::remove_file(&p);
            assert!(out.status.success(), "{triple}: {}", String::from_utf8_lossy(&out.stderr));
            let stdout = String::from_utf8_lossy(&out.stdout);
            for needle in ["S_LOCAL", "S_DEFRANGE_REGISTER_REL", "VarName: arg_x", "VarName: local_k", "VarName: arg_y", "VarName: pair", "LF_STRUCTURE", "Name: vars::Pair", "ForwardReference (0x80)"] {
                assert!(stdout.contains(needle), "{triple}: missing `{needle}`");
            }
        }
    }

    // 2. prologue_end lands after argument spills (loc == 0 prelude).
    let entry_src = "debug \"forge\" \"entry_bp\" \"/src\"\ndfile \"entry.rs\"\ndfunc @small_leaf \"small_leaf\" 0 1\nfunc @small_leaf(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(v0: i64, v1: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  p1 = stack_addr ss1\n  store v1, p1\n  loc 0 2 5\n  a = load.i64 p0\n  b = load.i64 p1\n  r = iadd a, b\n  return r\n}\n";
    let mut em = forge::ir::parse::parse_module(entry_src).unwrap();
    let f = em.decls.func_by_name("small_leaf").unwrap();
    em.decls.debug.as_mut().unwrap().vars = vec![
        dbg_var(f, "a", "i64", 8, DebugTypeKind::Signed, 1, true, 0),
        dbg_var(f, "b", "i64", 8, DebugTypeKind::Signed, 1, true, 1),
    ];
    for triple in TRIPLES {
        let bytes = emit(&em, triple, forge::OptLevel::O0);
        let obj = object::File::parse(&*bytes).unwrap();
        let (_, seqs) = line_program(debug_sec(&obj, "line").unwrap());
        let rows = &seqs[0];
        assert!(seqs.len() == 1 && rows.len() >= 3 && (rows[0].offset, rows[0].line, rows[0].prologue_end) == (0, 1, false));
        assert!((rows[1].line, rows[1].prologue_end) == (2, true) && rows[1].offset >= 12, "{triple}: {rows:#?}");
    }

    // 3. Win64 MSVC cleanup funclet clamps S_DEFRANGE_REGISTER_REL to parent body.
    let eh_src = "unwind\ndebug \"forge\" \"drop_fn\" \"D:\\\\src\"\ndfile \"drop.rs\"\ndfunc @with_drop \"drop_fn::with_drop\" 0 1\ndecl @thrower(i64) -> i64 import\ndecl @note(i64) import nounwind\ndecl @_Unwind_Resume(ptr) import cold\nfunc @with_drop(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(v0: i64):\n  p0 = stack_addr ss0\n  store v0, p0\n  loc 0 2 5\n  v1 = load.i64 p0\n  v2 = call @thrower(v1)\n  invoke block1, unwind block2\nblock1:\n  loc 0 3 5\n  v3 = load.i64 p0\n  v4 = iadd v2, v3\n  return v4\nblock2: cold\n  loc 0 4 5\n  v5 = landingpad\n  v6 = load.i64 p0\n  call @note(v6)\n  call @_Unwind_Resume(v5)\n  trap 1\n}\n";
    let mut wm = forge::ir::parse::parse_module(eh_src).unwrap();
    let wf = wm.decls.func_by_name("with_drop").unwrap();
    wm.decls.debug.as_mut().unwrap().vars = vec![dbg_var(wf, "arg", "i64", 8, DebugTypeKind::Signed, 1, true, 0)];
    forge::ir::verify::verify_module(&wm).unwrap();
    let triple = forge::Triple::parse("x86_64-pc-windows-msvc").unwrap();
    let (funcs, _) = forge::compile_functions(&forge_x86_64::X64Isa::new(triple.clone()), &wm, 1).unwrap();
    let cf = &funcs[0].1;
    let forge_codegen::UnwindInfo::WindowsX64 { code_len: parent_len, ref ranges, cxx: Some(_), .. } = cf.unwind else {
        panic!("expected Win64 C++ EH unwind info, got {:?}", cf.unwind);
    };
    assert!(!ranges.is_empty() && parent_len > 0 && parent_len < cf.code.len() as u32);
    let bytes = forge_object::write_object(&triple, &wm.decls, &funcs, &forge_object::ObjectOptions::default()).unwrap();
    let obj = object::File::parse(&*bytes).unwrap();
    let data = obj.sections().filter(|s| s.name() == Ok(".debug$S")).map(|s| s.data().unwrap()).find(|s| s.windows(4).any(|w| w == b"arg\0")).unwrap();
    let (mut off, mut proc_len, mut defrange_len) = (4usize, None, None);
    while off + 8 <= data.len() {
        let kind = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let len = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        if kind == 0xf1 {
            let sub = &data[off + 8..off + 8 + len];
            let mut at = 0usize;
            while at + 4 <= sub.len() {
                let rlen = u16::from_le_bytes([sub[at], sub[at + 1]]) as usize;
                let rkind = u16::from_le_bytes([sub[at + 2], sub[at + 3]]);
                let rbody = &sub[at + 4..at + 2 + rlen];
                if rkind == 0x1147 { proc_len = Some(u32::from_le_bytes(rbody[12..16].try_into().unwrap())); }
                else if rkind == 0x1145 { defrange_len = Some(u16::from_le_bytes(rbody[14..16].try_into().unwrap()) as u32); }
                at += 2 + rlen;
            }
        }
        off += 8 + len.next_multiple_of(4);
    }
    assert_eq!((proc_len, defrange_len), (Some(cf.code.len() as u32), Some(parent_len)));
}

#[test]
fn line_tables_only_emits_compact_dwarf_and_deduplicates_debug_str() {
    let (mut m_full, mut m_lt) = (module(true), module(true));
    m_lt.decls.debug.as_mut().unwrap().level = forge::ir::DebugLevel::LineTablesOnly;
    for m in [&mut m_full, &mut m_lt] {
        for df in &mut m.decls.debug.as_mut().unwrap().funcs {
            df.name = "shared::generic::helper".into();
        }
    }
    let dwarfdump = find_dwarfdump();
    for triple in TRIPLES {
        let (lt_bytes, full_bytes) = (emit(&m_lt, triple, forge::OptLevel::O0), emit(&m_full, triple, forge::OptLevel::O0));
        let (lt, full) = (object::File::parse(&*lt_bytes).unwrap(), object::File::parse(&*full_bytes).unwrap());
        assert!(!debug_sec(&lt, "abbrev").unwrap().windows(2).any(|w| w == [0x6e, 0x0e]), "{triple}");
        assert!(debug_sec(&full, "abbrev").unwrap().windows(2).any(|w| w == [0x6e, 0x0e]), "{triple}");
        let (lt_str, full_str) = (debug_sec(&lt, "str").unwrap(), debug_sec(&full, "str").unwrap());
        assert_eq!(lt_str.windows(b"shared::generic::helper\0".len()).filter(|w| *w == b"shared::generic::helper\0").count(), 1, "{triple}");
        assert!(debug_sec(&lt, "info").unwrap().len() < debug_sec(&full, "info").unwrap().len() && lt_str.len() < full_str.len(), "{triple}");
        if let Some(bin) = dwarfdump {
            verify_dwarf(bin, &format!("lt_{triple}"), &lt_bytes);
            verify_dwarf(bin, &format!("full_{triple}"), &full_bytes);
        }
    }
}
