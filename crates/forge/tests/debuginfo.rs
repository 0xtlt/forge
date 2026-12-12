//! Debug info (DWARF line tables) through code generation and the object
//! writers, for every native target. These tests only compile, so they run
//! on any host; `tests/run_debuginfo.sh` checks the result with
//! `dwarfdump --verify`, panic backtraces and lldb.
//!
//! * a line-table row starts where the source location (file, line,
//!   column) of the code changes, not only at calls and blocks;
//! * debug info does not change the code;
//! * the optimizer keeps the location of what it inlines;
//! * the object's `.debug_line` is a DWARF 4 line program with one sequence
//!   per function: the function's own line, then its code from a
//!   `prologue_end` row on.

use forge::ir::unpack_loc;
use object::{Object, ObjectSection};

const TRIPLES: [&str; 4] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-unknown-linux-gnu"];

/// Lines 11 to 15 of `lib.rs` (file 0) in `work`, lines 4 and 5 of
/// `other.rs` (file 1) in `leaf`.
const WORK: [(u32, u32, u32); 5] = [(0, 11, 5), (0, 12, 9), (0, 13, 5), (0, 14, 9), (0, 15, 5)];
const LEAF: [(u32, u32, u32); 2] = [(1, 4, 5), (1, 5, 9)];

fn module(debug: bool) -> forge::ir::Module {
    let loc = |(file, line, col): (u32, u32, u32)| if debug { format!("  loc {file} {line} {col}\n") } else { String::new() };
    let header = if debug {
        "debug \"forge\" \"unit\" \"/src\"\ndfile \"lib.rs\"\ndfile \"other.rs\"\ndfunc @work \"m::work\" 0 10\ndfunc @leaf \"m::leaf\" 1 3\n"
    } else {
        ""
    };
    let text = format!(
        "{header}decl @ext(i64) -> i64 import\n\n\
         func @leaf(i64, i64) -> i64 local {{\nblock0(v0: i64, v1: i64):\n{}  v2 = load.i64 v0\n  v3 = imul v2, v1\n{}  store v3, v0+16\n  return v3\n}}\n\n\
         func @work(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n\
         {}  v2 = load.i64 v0\n\
         {}  v3 = imul v2, v1\n  store v3, v0+8\n\
         {}  v4 = call @ext(v3)\n\
         {}  v5 = call @leaf(v0, v4)\n\
         {}  v6 = iadd v5, v2\n  return v6\n}}\n",
        loc(LEAF[0]),
        loc(LEAF[1]),
        loc(WORK[0]),
        loc(WORK[1]),
        loc(WORK[2]),
        loc(WORK[3]),
        loc(WORK[4]),
    );
    forge::ir::parse::parse_module(&text).unwrap()
}

fn compile(m: &forge::ir::Module, triple: &str) -> Vec<(String, forge::CompiledFunction)> {
    let isa = forge::lookup_isa(triple).unwrap();
    let (funcs, _) = forge::compile_functions(&*isa, m, 1).unwrap();
    funcs.into_iter().map(|(id, f)| (m.decls.func(id).name.clone(), f)).collect()
}

/// The locations of a function's rows, in address order.
fn locations(f: &forge::CompiledFunction) -> Vec<(u32, u32, u32)> {
    assert!(f.lines.is_sorted_by_key(|l| l.0), "rows in address order: {:?}", f.lines);
    assert!(f.lines.iter().all(|l| (l.0 as usize) < f.code.len()), "rows inside the code: {:?}", f.lines);
    f.lines.iter().map(|l| unpack_loc(l.1)).collect()
}

/// `want` in order (other rows may be between them).
fn in_order(rows: &[(u32, u32, u32)], want: &[(u32, u32, u32)]) -> bool {
    let mut rows = rows.iter();
    want.iter().all(|w| rows.any(|r| r == w))
}

#[test]
fn a_row_starts_where_the_source_location_changes() {
    let m = module(true);
    for triple in TRIPLES {
        let funcs = compile(&m, triple);
        let rows = |name: &str| locations(&funcs.iter().find(|f| f.0 == name).unwrap().1);
        // Straight-line code of three lines, then two calls, then the
        // code after the last call: each has its row.
        assert!(in_order(&rows("work"), &WORK), "{triple}: {:?}", rows("work"));
        assert!(in_order(&rows("leaf"), &LEAF), "{triple}: {:?}", rows("leaf"));
        // No row repeats the one before it.
        for name in ["work", "leaf"] {
            assert!(rows(name).windows(2).all(|w| w[0] != w[1]), "{triple} {name}: {:?}", rows(name));
        }
    }
}

#[test]
fn debug_info_does_not_change_the_code() {
    let (with, without) = (module(true), module(false));
    for triple in TRIPLES {
        let (a, b) = (compile(&with, triple), compile(&without, triple));
        assert_eq!(a.len(), b.len());
        for ((name, fa), (_, fb)) in a.iter().zip(&b) {
            assert_eq!(fa.code, fb.code, "{triple} {name}");
            assert!(!fa.lines.is_empty() && fb.lines.is_empty(), "{triple} {name}");
        }
    }
}

#[test]
fn inlined_code_keeps_its_source_location() {
    let mut m = module(true);
    forge::optimize_module(&mut m, forge::OptLevel::O2);
    let work = m.decls.func_by_name("work").unwrap();
    let body = m.body(work).unwrap();
    assert!(
        !body.layout_insts().any(|(_, i)| matches!(body.inst(i), forge::ir::InstData::Call { callee, .. } if m.decls.func(*callee).name == "leaf")),
        "leaf is inlined"
    );
    for triple in TRIPLES {
        let funcs = compile(&m, triple);
        let rows = locations(&funcs.iter().find(|f| f.0 == "work").unwrap().1);
        // The body of `leaf` between the caller's lines 13 and 15.
        assert!(in_order(&rows, &[WORK[0], WORK[2], LEAF[0], LEAF[1], WORK[4]]), "{triple}: {rows:?}");
    }
}

// ---- the object's line program

#[derive(Debug, Clone, PartialEq)]
struct Row {
    /// From the start of the sequence.
    offset: u64,
    file: u64,
    line: i64,
    column: u64,
    prologue_end: bool,
    end_sequence: bool,
}

struct Cursor<'a>(&'a [u8]);

impl Cursor<'_> {
    fn u8(&mut self) -> u8 {
        let b = self.0[0];
        self.0 = &self.0[1..];
        b
    }
    fn uint(&mut self, n: usize) -> u64 {
        let mut b = [0; 8];
        b[..n].copy_from_slice(&self.0[..n]);
        self.0 = &self.0[n..];
        u64::from_le_bytes(b)
    }
    fn leb(&mut self, signed: bool) -> i64 {
        let (mut v, mut shift) = (0i64, 0);
        loop {
            let b = self.u8();
            v |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return if signed && b & 0x40 != 0 { v | -1 << shift } else { v };
            }
        }
    }
    fn string(&mut self) -> String {
        let n = self.0.iter().position(|&b| b == 0).unwrap();
        let s = String::from_utf8(self.0[..n].to_vec()).unwrap();
        self.0 = &self.0[n + 1..];
        s
    }
}

/// The file names and the sequences of a DWARF 4 `.debug_line` section with
/// one unit (DWARF 4, 6.2).
fn line_program(section: &[u8]) -> (Vec<String>, Vec<Vec<Row>>) {
    let mut c = Cursor(section);
    assert_eq!(c.uint(4) as usize, section.len() - 4, "one unit, its length");
    assert_eq!(c.uint(2), 4, "DWARF version");
    let header_length = c.uint(4) as usize;
    let program_at = section.len() - c.0.len() + header_length;
    let (min_inst, max_ops, default_is_stmt) = (c.u8(), c.u8(), c.u8());
    assert_eq!((min_inst, max_ops, default_is_stmt), (1, 1, 1));
    let (line_base, line_range, opcode_base) = (c.u8() as i8, c.u8(), c.u8());
    let lengths: Vec<u8> = (1..opcode_base).map(|_| c.u8()).collect();
    assert_eq!(c.u8(), 0, "no include directories");
    let mut files = Vec::new();
    loop {
        let name = c.string();
        if name.is_empty() {
            break;
        }
        assert_eq!((c.leb(false), c.leb(false), c.leb(false)), (0, 0, 0));
        files.push(name);
    }
    assert_eq!(section.len() - c.0.len(), program_at, "header_length");
    let mut sequences = Vec::new();
    let mut rows = Vec::new();
    let new = || Row { offset: 0, file: 1, line: 1, column: 0, prologue_end: false, end_sequence: false };
    let mut r = new();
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
                    1 => {
                        r.end_sequence = true;
                        rows.push(r.clone());
                        sequences.push(std::mem::take(&mut rows));
                        r = new();
                    }
                    2 => {
                        // (The address is the function's: a relocation.)
                        assert_eq!(len, 9);
                        c.uint(8);
                        r.offset = 0;
                    }
                    sub => panic!("extended opcode {sub}"),
                }
            }
            1 => {
                rows.push(r.clone());
                r.prologue_end = false;
            }
            2 => r.offset += c.leb(false) as u64,
            3 => r.line += c.leb(true),
            4 => r.file = c.leb(false) as u64,
            5 => r.column = c.leb(false) as u64,
            8 => r.offset += u64::from((255 - opcode_base) / line_range),
            10 => r.prologue_end = true,
            _ => panic!("opcode {op} (lengths {lengths:?})"),
        }
    }
    assert!(rows.is_empty(), "the last sequence ends");
    (files, sequences)
}

#[test]
fn the_object_has_a_line_program_with_the_rows_of_each_function() {
    for triple in TRIPLES {
        for level in [forge::OptLevel::O0, forge::OptLevel::O2] {
            let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: level, verify: true, threads: 1, ..Default::default() };
            let bytes = forge::compile_module(module(true), &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let section = |name: &str| obj.sections().find(|s| s.name().is_ok_and(|n| n == format!(".debug_{name}") || n == format!("__debug_{name}")));
            assert!(section("info").is_some() && section("abbrev").is_some(), "{triple}");
            let (files, sequences) = line_program(section("line").unwrap().data().unwrap());
            assert_eq!(files, ["lib.rs", "other.rs"], "{triple}");
            // `leaf` is a local function: inlined at O2, its code is gone.
            let inlined = level == forge::OptLevel::O2;
            let nfuncs = if inlined { 1 } else { 2 };
            // ELF: a sequence per function (its own section). Mach-O: the
            // functions of the text section share one.
            let macho = triple.ends_with("darwin");
            assert_eq!(sequences.len(), if macho { 1 } else { nfuncs }, "{triple} {level:?}");
            // The rows of each function: from its own row, the one before
            // the row that ends the prologue.
            let mut funcs = Vec::new();
            for seq in &sequences {
                let ctx = format!("{triple} {level:?}: {seq:#?}");
                let (end, rows) = seq.split_last().unwrap();
                assert!(end.end_sequence && rows.iter().all(|r| !r.end_sequence), "{ctx}");
                assert!(seq.is_sorted_by_key(|r| r.offset) && end.offset > 0, "{ctx}");
                assert!(rows[0].offset == 0, "{ctx}");
                let starts: Vec<usize> = (0..rows.len()).filter(|&i| rows.get(i + 1).is_some_and(|r| r.prologue_end)).collect();
                assert_eq!(starts[0], 0, "{ctx}");
                for (k, &i) in starts.iter().enumerate() {
                    funcs.push(rows[i..starts.get(k + 1).copied().unwrap_or(rows.len())].to_vec());
                }
            }
            assert_eq!(funcs.len(), nfuncs, "{triple} {level:?}");
            for rows in &funcs {
                let ctx = format!("{triple} {level:?}: {rows:#?}");
                // The function's own line, without a column, then its
                // code: the first row of it ends the prologue.
                let own = &rows[0];
                assert!(own.column == 0 && !own.prologue_end, "{ctx}");
                assert!([(1, 10), (2, 3)].contains(&(own.file, own.line)), "{ctx}");
                assert!(rows[1].prologue_end && rows.iter().filter(|r| r.prologue_end).count() == 1, "{ctx}");
                assert!(rows[1..].iter().all(|r| r.column != 0), "{ctx}");
            }
            let sequences = funcs;
            let work = sequences.iter().find(|s| s[0].file == 1).unwrap();
            let at: Vec<_> = work.iter().map(|r| (r.file as u32 - 1, r.line as u32, r.column as u32)).collect();
            assert!(in_order(&at, &WORK[..3]), "{triple} {level:?}: {at:?}");
            // The inlined body's lines are in the caller's sequence, with
            // their file.
            assert_eq!(in_order(&at, &LEAF), inlined, "{triple} {level:?}: {at:?}");
        }
    }
}

#[test]
fn nothing_is_written_without_debug_info() {
    for triple in TRIPLES {
        let opts = forge::CompileOptions { triple: triple.to_string(), verify: true, threads: 1, ..Default::default() };
        let bytes = forge::compile_module(module(false), &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        assert!(!obj.sections().any(|s| s.name().is_ok_and(|n| n.contains("debug_"))), "{triple}");
    }
}

#[test]
fn shrink_wrapped_function_keeps_valid_debug_line_and_identical_code() {
    let make = |debug: bool| {
        let loc = |line: u32| if debug { format!("  loc 0 {line} 5\n") } else { String::new() };
        let header = if debug {
            "debug \"forge\" \"unit\" \"/src\"\ndfile \"sw.rs\"\ndfunc @guarded \"m::guarded\" 0 10\n"
        } else {
            ""
        };
        let src = format!(
            "{header}decl @ext(i64, i64) -> i64 import\n\
             func @guarded(i64, i64, i64) -> i64 export {{\n\
             block0(a: i64, b: i64, c: i64):\n{}  brif c, block_body, block_ret\n\
             block_ret:\n{}  z = iconst.i64 0\n  return z\n\
             block_body:\n{}  r1 = call @ext(a, b)\n{}  r2 = call @ext(r1, a)\n{}  s = iadd r2, b\n  return s\n}}\n",
            loc(11),
            loc(12),
            loc(14),
            loc(15),
            loc(16),
        );
        forge::ir::parse::parse_module(&src).unwrap()
    };
    let (with, without) = (make(true), make(false));
    for triple in TRIPLES {
        let (a, b) = (compile(&with, triple), compile(&without, triple));
        assert_eq!(a[0].1.code, b[0].1.code, "{triple}: debug info changed shrink-wrapped code");
        let prologue_offset = match a[0].1.unwind {
            forge_codegen::UnwindInfo::CompactUnwindAt { prologue_offset, .. } => prologue_offset,
            // x86-64 ELF: the first row follows the prologue's `push rbp`.
            forge_codegen::UnwindInfo::DwarfCfi(ref cfi) if triple.starts_with("x86_64") && cfi[0] & 0xc0 == 0x40 => {
                u32::from(cfi[0] & 0x3f) - 1
            }
            ref u => panic!("{triple}: expected shrink-wrapping, got {u:?}"),
        };
        assert!(prologue_offset > 0, "{triple}: expected prologue_offset > 0");
        let opts = forge::CompileOptions { triple: triple.to_string(), opt_level: forge::OptLevel::O2, verify: true, threads: 1, ..Default::default() };
        let bytes = forge::compile_module(with.clone(), &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let line_sec = obj.sections().find(|s| s.name().is_ok_and(|n| n == ".debug_line" || n == "__debug_line")).unwrap();
        let (files, sequences) = line_program(line_sec.data().unwrap());
        assert_eq!(files, ["sw.rs"], "{triple}");
        assert_eq!(sequences.len(), 1, "{triple}");
        assert!(sequences[0].is_sorted_by_key(|r| r.offset), "{triple}");
        if triple.contains("linux") {
            let eh = obj.section_by_name(".eh_frame").expect(".eh_frame").data().unwrap();
            let cie_len = u32::from_le_bytes(eh[0..4].try_into().unwrap()) as usize;
            let fde = &eh[4 + cie_len..];
            // To the prologue (AArch64), or past its `push rbp` (x86-64).
            let units = if triple.starts_with("aarch64") { prologue_offset / 4 } else { prologue_offset + 1 };
            assert!(units > 0 && units < 64, "{triple}: unexpected units {units}");
            assert_eq!(fde[17], 0x40 | units as u8, "{triple}: expected DW_CFA_advance_loc({units}), got {:#x}", fde[17]);
        }
    }
}
