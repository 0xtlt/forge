//! x86-64 instruction encoding (SSE/VEX/EVEX/opmask), inline asm, and encoding-level lowering tests.

mod common;

use std::fmt::Write as _;

use common::{DARWIN, LINUX, WIN64, WIN64_GNU, assemble_fc, compile_for, disasm_objdump, extract_fc_bytes, has, hex, tmp};
use forge_codegen::{LibCall, PReg, Reg, RelocKind, RelocTarget, UnwindInfo};
use forge_x86_64::emit::{encode_inst, encode_inst_avx};
use forge_x86_64::encode::{self as enc, Mem, VexMap, VexPp};
use forge_x86_64::inst::*;

fn g(n: u8) -> Reg { Reg::preg(PReg(n)) }
fn x(n: u8) -> Reg { Reg::preg(PReg(16 + n)) }
fn hwn(r: Reg) -> usize { (r.to_preg().0 & 15) as usize }

const N64: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
const N32: [&str; 16] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"];
const N16: [&str; 16] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"];
const N8: [&str; 16] = ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"];

fn rn(r: Reg, sz: Sz) -> &'static str { [N8, N16, N32, N64][match sz { Sz::B => 0, Sz::W => 1, Sz::L => 2, Sz::Q => 3 }][hwn(r)] }
fn q(r: Reg) -> &'static str { N64[hwn(r)] }
fn d(r: Reg) -> &'static str { N32[hwn(r)] }
fn b(r: Reg) -> &'static str { N8[hwn(r)] }
fn xn(r: Reg) -> String { format!("xmm{}", hwn(r)) }
fn yn(r: Reg) -> String { format!("ymm{}", hwn(r)) }
fn ptr(sz: Sz) -> &'static str { match sz { Sz::B => "byte ptr", Sz::W => "word ptr", Sz::L => "dword ptr", Sz::Q => "qword ptr" } }
fn mb(base: Reg, disp: i32) -> AMode { AMode::Base { base, disp } }
fn mx(base: Reg, index: Reg, shift: u8, disp: i32) -> AMode { AMode::Index { base, index, shift, disp } }

const CC: [(Cc, &str); 16] = [
    (Cc::O, "o"), (Cc::No, "no"), (Cc::B, "b"), (Cc::Ae, "ae"),
    (Cc::E, "e"), (Cc::Ne, "ne"), (Cc::Be, "be"), (Cc::A, "a"),
    (Cc::S, "s"), (Cc::Ns, "ns"), (Cc::P, "p"), (Cc::Np, "np"),
    (Cc::L, "l"), (Cc::Ge, "ge"), (Cc::Le, "le"), (Cc::G, "g"),
];

struct Case { mi: MInst, flags_live: bool, asm: String, alt: Option<Vec<u8>> }

#[derive(Default)]
struct Table(Vec<Case>);

impl Table {
    fn c(&mut self, mi: MInst, asm: impl AsRef<str>) { self.0.push(Case { mi, flags_live: false, asm: asm.as_ref().into(), alt: None }); }
    fn live(&mut self, mi: MInst, asm: impl AsRef<str>) { self.0.push(Case { mi, flags_live: true, asm: asm.as_ref().into(), alt: None }); }
    fn alt(&mut self, mi: MInst, asm: &str, bytes: &[u8]) { self.0.push(Case { mi, flags_live: false, asm: asm.into(), alt: Some(bytes.to_vec()) }); }
}

fn check(tag: &str, cases: &[Case]) {
    let lines = cases.iter().enumerate().map(|(i, c)| match &c.alt {
        Some(bytes) => format!(".byte {}", bytes.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ")),
        None => c.asm.split(';').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.replace('@', &i.to_string())).collect::<Vec<_>>().join("\n"),
    });
    let Some(o) = assemble_fc(tag, lines) else { eprintln!("clang cannot assemble x86-64 here; skipping {tag}"); return };
    let expected = extract_fc_bytes(&o, cases.len());
    let _ = std::fs::remove_file(&o);
    let (mut report, mut dump, mut failed) = (String::new(), String::from(".intel_syntax noprefix\n.text\n"), 0);
    for (i, (c, want)) in cases.iter().zip(&expected).enumerate() {
        match encode_inst(&c.mi, c.flags_live) {
            Ok(got) if got == *want => {}
            Ok(got) => {
                failed += 1;
                writeln!(report, "case {i}: {:?} (flags_live={})\n  asm:   {}\n  forge: {}\n  clang: {}", c.mi, c.flags_live, c.asm, hex(&got), hex(want)).unwrap();
                writeln!(dump, "fc_{i}:\n\t.byte {}", got.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ")).unwrap();
            }
            Err(e) => { failed += 1; writeln!(report, "case {i}: {:?}\n  asm:   {}\n  error: {e:?}", c.mi, c.asm).unwrap(); }
        }
    }
    if failed != 0 {
        let path = tmp(&format!("x64-enc-{tag}-mismatch.s"));
        std::fs::write(&path, dump).unwrap();
        panic!("{failed} of {} encodings differ (forge bytes in {}):\n{report}", cases.len(), path.display());
    }
}

fn check_bytes(tag: &str, cases: &[(Vec<u8>, String)]) {
    let lines = cases.iter().map(|(_, asm)| asm.split(';').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n"));
    let Some(o) = assemble_fc(tag, lines) else { eprintln!("clang cannot assemble x86-64 here; skipping {tag}"); return };
    let expected = extract_fc_bytes(&o, cases.len());
    let _ = std::fs::remove_file(&o);
    let (mut report, mut failed) = (String::new(), 0);
    for (i, ((got, asm), want)) in cases.iter().zip(&expected).enumerate() {
        if got != want { failed += 1; writeln!(report, "case {i}:\n  asm:   {asm}\n  forge: {}\n  clang: {}", hex(got), hex(want)).unwrap(); }
    }
    assert_eq!(failed, 0, "{failed} of {} encodings differ in {tag}:\n{report}", cases.len());
}

fn amodes() -> Vec<(AMode, &'static str)> {
    let [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi] = [0, 1, 2, 3, 4, 5, 6, 7].map(g);
    let [r8, r9, r10, r12, r13, r14, r15] = [8, 9, 10, 12, 13, 14, 15].map(g);
    vec![
        (mb(rcx, 0), "[rcx]"), (mb(rsi, 8), "[rsi + 8]"), (mb(rdi, -8), "[rdi - 8]"), (mb(rax, 0x1000), "[rax + 0x1000]"),
        (mb(rdx, -0x1000), "[rdx - 0x1000]"), (mb(r8, 127), "[r8 + 127]"), (mb(r9, 128), "[r9 + 128]"), (mb(r15, -128), "[r15 - 128]"),
        (mb(r14, -129), "[r14 - 129]"), (mb(rsp, 0), "[rsp]"), (mb(rsp, 24), "[rsp + 24]"), (mb(rsp, 0x400), "[rsp + 0x400]"),
        (mb(r12, 0), "[r12]"), (mb(r12, -200), "[r12 - 200]"), (mb(rbp, 0), "[rbp]"), (mb(rbp, -16), "[rbp - 16]"),
        (mb(r13, 0), "[r13]"), (mb(r13, 0x80), "[r13 + 0x80]"), (mx(rax, rcx, 0, 0), "[rax + rcx]"), (mx(rdx, rsi, 1, 0), "[rdx + rsi*2]"),
        (mx(rdi, r8, 2, 4), "[rdi + r8*4 + 4]"), (mx(r9, r10, 3, -8), "[r9 + r10*8 - 8]"), (mx(rbx, rdx, 3, 0x7fff_fff0), "[rbx + rdx*8 + 0x7ffffff0]"),
        (mx(rbp, rax, 0, 0), "[rbp + rax]"), (mx(r13, r14, 2, 0), "[r13 + r14*4]"), (mx(rsp, rbx, 3, 0x100), "[rsp + rbx*8 + 0x100]"),
        (mx(r12, r15, 1, -0x12345), "[r12 + r15*2 - 0x12345]"), (mx(rax, rbp, 0, 1), "[rax + rbp + 1]"), (mx(rcx, r12, 3, 0), "[rcx + r12*8]"),
        (mx(rbx, r13, 0, 0), "[rbx + r13]"), (mx(r12, r12, 1, 0), "[r12 + r12*2]"), (mx(rsp, rax, 3, 0), "[rsp + rax*8]"),
        (mx(rsp, r12, 3, -128), "[rsp + r12*8 - 128]"), (mx(rsp, r13, 2, 127), "[rsp + r13*4 + 127]"), (mx(rsp, rbx, 1, -129), "[rsp + rbx*2 - 129]"),
        (mx(rbp, rcx, 3, -128), "[rbp + rcx*8 - 128]"), (mx(rbp, r12, 3, 127), "[rbp + r12*8 + 127]"), (mx(rbp, r13, 2, 128), "[rbp + r13*4 + 128]"),
        (mx(rbp, rdx, 1, -129), "[rbp + rdx*2 - 129]"), (mx(r12, rbp, 3, 16), "[r12 + rbp*8 + 16]"), (mx(r12, r13, 3, 127), "[r12 + r13*8 + 127]"),
        (mx(r12, rax, 3, 128), "[r12 + rax*8 + 128]"), (mx(r13, r12, 3, -16), "[r13 + r12*8 - 16]"), (mx(r13, rbx, 3, -128), "[r13 + rbx*8 - 128]"),
        (mx(r13, rcx, 3, -129), "[r13 + rcx*8 - 129]"),
    ]
}

fn cases() -> Vec<Case> {
    use AluOp::*;
    use Sz::*;
    let mut t = Table::default();
    let [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi] = [0, 1, 2, 3, 4, 5, 6, 7].map(g);
    let [r8, r9, r10, r12, r13, r14, r15] = [8, 9, 10, 12, 13, 14, 15].map(g);
    let gprs = [rax, rcx, rdx, rbx, rsi, rdi, r8, r9, r10, r12, r13, r14, r15];
    let gp = |k: usize| gprs[k % gprs.len()];
    let xm = |k: usize| x((k % 15) as u8);
    let ams = amodes();

    // Mov / MovImm
    for (rd, rm, asm) in [(rax, rcx, "mov rax, rcx"), (r8, rdi, "mov r8, rdi"), (rsi, r15, "mov rsi, r15"), (r12, r13, "mov r12, r13"), (rdx, rdx, "")] {
        t.c(MInst::Mov { rd, rm }, asm);
    }
    for (sz, rd, value, live, asm) in [
        (L, rax, 0x1234_5678, false, "mov eax, 0x12345678"), (L, r9, 1, false, "mov r9d, 1"),
        (L, rcx, 0xffff_ffff_8000_0000, false, "mov ecx, 0x80000000"), (L, rdi, 0xffff_ffff, false, "mov edi, 0xffffffff"),
        (Q, rdx, 0x7fff_ffff, false, "mov edx, 0x7fffffff"), (Q, r15, 0xffff_ffff, false, "mov r15d, 0xffffffff"),
        (Q, rbx, u64::MAX, false, "mov rbx, -1"), (Q, r14, -0x8000_0000i64 as u64, false, "mov r14, -0x80000000"),
        (Q, rax, -2i64 as u64, false, "mov rax, -2"), (Q, rsi, 0x1_0000_0000, false, "movabs rsi, 0x100000000"),
        (Q, r10, 0x1234_5678_9abc_def0, false, "movabs r10, 0x123456789abcdef0"),
        (Q, rax, 1 << 63, false, "movabs rax, 0x8000000000000000"), (Q, rcx, 0xffff_ffff_7fff_ffff, false, "movabs rcx, 0xffffffff7fffffff"),
        (L, rax, 0, false, "xor eax, eax"), (Q, r13, 0, false, "xor r13d, r13d"),
        (Q, rsi, 0, false, "xor esi, esi"), (L, rdi, 0x1_0000_0000, false, "xor edi, edi"),
        (L, rax, 0, true, "mov eax, 0"), (Q, r13, 0, true, "mov r13d, 0"), (Q, rdx, 7, true, "mov edx, 7"),
    ] {
        let mi = MInst::MovImm { sz, rd, value };
        if live { t.live(mi, asm); } else { t.c(mi, asm); }
    }

    // Alu / AluImm / AluMem
    let op_name = |op| match op { Add => "add", Sub => "sub", And => "and", Or => "or", Xor => "xor", Imul => "imul", Adc => "adc", Sbb => "sbb" };
    let mv_pre = |sz: Sz, rd: Reg, rn_: Reg| if rd == rn_ { String::new() } else { let ms = if sz == Q { Q } else { L }; format!("mov {}, {}; ", rn(rd, ms), rn(rn_, ms)) };
    for (op, sz, flags, rd, rn_, rm) in [
        (Add, Q, false, rax, rax, rcx), (Add, L, false, r8, r8, rdx), (Add, Q, false, rdx, rcx, rdx), (Add, L, false, r9, rsi, r9),
        (Add, Q, false, rax, rcx, rdx), (Add, L, false, r9, r10, rsi), (Add, Q, false, rdi, r13, rax), (Add, Q, false, rdi, r12, rax),
        (Add, Q, false, rdi, rax, r12), (Add, L, false, r14, rbx, r13), (Add, Q, false, rcx, rcx, rcx), (Add, Q, true, rax, rcx, rdx),
        (Add, L, true, rax, rcx, rdx), (Add, Q, true, r10, r10, r15), (Add, L, true, rdx, rcx, rdx), (Add, W, true, rsi, rdi, r8),
        (Add, W, true, rcx, rcx, rdx), (Add, B, true, rsi, rdi, rdx), (Add, B, true, rsi, rsi, rdi), (Add, B, true, rax, rax, rbx),
        (Add, B, true, rdx, rcx, rdx), (Add, B, true, rcx, rcx, rsi), (Add, B, true, rdi, rdi, r9), (Sub, Q, false, rax, rax, rcx),
        (Sub, L, false, rbx, r14, r15), (Sub, Q, false, rsi, rdi, r8), (Sub, Q, false, rdx, rcx, rdx), (Sub, L, false, r8, r9, r8),
        (Sub, Q, true, rdx, rcx, rdx), (Sub, L, true, rdx, rcx, rdx), (Sub, B, true, rdx, rsi, rdx), (Sub, W, true, r9, rax, r9),
        (Sub, Q, true, rax, rcx, rdx), (Sub, W, true, rax, rax, rcx), (Sub, B, true, r9, r9, rsi), (Sub, B, true, rbx, rdi, rax),
        (And, Q, false, rax, rcx, rdx), (And, L, false, rcx, rcx, r12), (And, Q, false, r13, rax, r13), (Or, Q, false, r10, rdi, r10),
        (Or, L, false, rax, rbx, rcx), (Or, Q, false, rsi, rsi, r14), (Xor, Q, false, rsi, rsi, rsi), (Xor, L, false, rdx, rax, r8),
        (Xor, L, false, r15, r15, rbx), (Imul, Q, false, rax, rax, rcx), (Imul, L, false, r8, r9, r10), (Imul, Q, false, rdx, rcx, rdx),
        (Imul, L, false, rsi, rsi, r12), (Imul, Q, true, rdi, rsi, rdx), (Imul, L, true, rax, rax, r15), (Imul, Q, true, r13, rbx, r13),
        (Sub, Q, false, rax, rax, rax), (Sub, L, true, r9, r9, r9), (Adc, Q, false, rdx, rcx, rdx), (Sbb, Q, false, rdx, rcx, rdx),
    ] {
        let m = op_name(op);
        let comm = matches!(op, Add | And | Or | Xor | Imul | Adc);
        let asm = if op == Add && !flags && rd != rn_ && rd != rm {
            format!("lea {}, [{} + {}]", rn(rd, sz), q(rn_), q(rm))
        } else if rd == rm && rd != rn_ {
            if comm { format!("{m} {}, {}", rn(rd, sz), rn(rn_, sz)) }
            else if op == Sub && !flags { format!("neg {}; add {}, {}", rn(rd, sz), rn(rd, sz), rn(rn_, sz)) }
            else { let ms = if sz == Q { Q } else { L }; format!("mov {}, {}; {m} {}, {}; mov {}, r11", rn(g(11), ms), rn(rn_, ms), rn(g(11), sz), rn(rm, sz), q(rd)) }
        } else {
            format!("{}{m} {}, {}", mv_pre(sz, rd, rn_), rn(rd, sz), rn(rm, sz))
        };
        t.c(MInst::Alu { op, sz, flags, rd, rn: rn_, rm }, asm);
    }
    t.live(MInst::Alu { op: Add, sz: Q, flags: false, rd: rax, rn: rcx, rm: rdx }, "mov rax, rcx; add rax, rdx");
    t.live(MInst::AluImm { op: Add, sz: L, flags: false, rd: rax, rn: rcx, imm: 1 }, "mov eax, ecx; inc eax");

    for (op, sz, flags, rd, rn_, imm) in [
        (Add, Q, false, rcx, rcx, 8), (Add, Q, false, rcx, rcx, 1000), (Add, L, false, r8, r8, -1), (Add, Q, false, r13, r13, 1),
        (Sub, Q, false, rax, rax, -1), (Add, L, false, rdx, rdx, 127), (Add, L, false, rdx, rdx, 128), (Add, Q, false, r12, r12, -129),
        (Add, Q, false, rax, rcx, 16), (Add, L, false, rax, r12, -4), (Add, Q, false, rdx, r13, 0), (Add, Q, false, rsi, rdi, 0x12345),
        (Add, L, false, r9, rbx, -0x1000), (Add, Q, true, rax, rcx, 16), (Add, L, true, rdx, rdx, 200), (Add, L, true, r8, rsi, 1),
        (Add, W, true, rcx, rcx, 1000), (Add, W, true, rcx, rcx, 5), (Add, W, true, r10, rdx, -300), (Add, B, true, rcx, rcx, 5),
        (Add, B, true, rdi, rsi, -1), (Add, B, true, rsi, rsi, 100), (Add, B, true, r14, r14, 1), (Add, B, true, rcx, rcx, 200),
        (Add, L, false, rsi, rsi, 0), (Sub, Q, false, rbx, rbx, 128), (Sub, Q, false, rbx, rbx, -128), (Sub, L, false, r9, rdi, 1),
        (Sub, Q, true, rdx, rsi, 0x10000), (Sub, W, true, rdx, rdx, 300), (Sub, B, true, r8, r8, 1), (Sub, B, true, rdi, rdi, 0x7f),
        (And, L, false, rcx, rcx, 0xff), (And, Q, false, rdx, rsi, -16), (And, Q, false, r15, r15, 0x7fff_ffff), (Or, L, false, rdi, rdi, 1),
        (Or, Q, false, r12, r12, 0x10000), (Or, L, false, rbx, rax, 0x80), (Xor, L, false, rbx, rbx, -1), (Xor, Q, false, r15, rcx, 0x7fff_ffff),
        (Xor, Q, false, rsi, rsi, -0x8000_0000), (Imul, Q, false, rax, rcx, 10), (Imul, L, false, r8, r8, 1000), (Imul, L, false, rdx, r9, -3),
        (Imul, Q, false, rsi, rsi, 0x1234_5678), (Imul, Q, false, r13, rdi, -129), (Add, Q, false, rax, rax, 8), (Xor, L, false, rax, rax, 31),
        (Add, Q, false, rax, rax, 1000), (Sub, L, false, rax, rax, 0x12345), (And, L, false, rax, rax, 0xffff), (Or, Q, false, rax, rax, 0x10000),
        (Xor, L, false, rax, rax, i32::MIN), (Add, W, true, rax, rax, 1000), (Add, B, true, rax, rax, 5), (Sub, B, true, rax, rax, -1),
        (Sub, Q, true, rax, rcx, 0x1000),
    ] {
        let asm = if op == Imul {
            format!("imul {}, {}, {imm}", rn(rd, sz), rn(rn_, sz))
        } else if op == Add && !flags && rd != rn_ {
            if imm == 0 { format!("mov {}, {}", q(rd), q(rn_)) }
            else if imm > 0 { format!("lea {}, [{} + {imm}]", rn(rd, sz), q(rn_)) }
            else { format!("lea {}, [{} - {}]", rn(rd, sz), q(rn_), -i64::from(imm)) }
        } else if !flags && ((op == Add && imm == 1) || (op == Sub && imm == -1)) {
            format!("{}inc {}", mv_pre(sz, rd, rn_), rn(rd, sz))
        } else if !flags && ((op == Add && imm == -1) || (op == Sub && imm == 1)) {
            format!("{}dec {}", mv_pre(sz, rd, rn_), rn(rd, sz))
        } else {
            format!("{}{} {}, {imm}", mv_pre(sz, rd, rn_), op_name(op), rn(rd, sz))
        };
        t.c(MInst::AluImm { op, sz, flags, rd, rn: rn_, imm }, asm);
    }

    for (op, sz, rd, rn_, mem, mtxt) in [
        (Add, Q, rax, rax, mb(rcx, 0), "[rcx]"), (Add, L, rdx, rsi, mb(rdi, 8), "[rdi + 8]"), (Add, Q, rax, rax, mb(rax, 0), "[rax]"),
        (Add, W, rcx, rcx, mb(rdx, 0), "[rdx]"), (Add, B, rsi, rsi, mb(rdx, 0), "[rdx]"), (Add, B, rbx, rbx, mb(r9, 3), "[r9 + 3]"),
        (Sub, Q, r8, r8, mb(rsp, 16), "[rsp + 16]"), (Sub, L, r10, rax, mx(rbx, rcx, 2, 0), "[rbx + rcx*4]"),
        (And, L, rcx, rcx, mb(r12, 0), "[r12]"), (And, Q, r14, r14, mx(r13, rax, 3, 0x200), "[r13 + rax*8 + 0x200]"),
        (Or, Q, rax, rdx, mx(rax, rcx, 3, 0), "[rax + rcx*8]"), (Xor, L, rcx, rdx, mx(rax, rcx, 2, 4), "[rax + rcx*4 + 4]"),
        (Sub, Q, rdi, rsi, mb(rdi, -8), "[rdi - 8]"), (Xor, Q, rbx, rbx, mb(rbp, -24), "[rbp - 24]"),
        (Imul, Q, rsi, rsi, mb(r13, 0), "[r13]"), (Imul, L, rax, rax, mb(rbp, -8), "[rbp - 8]"), (Imul, L, r9, rdx, mx(rdi, r10, 1, 0), "[rdi + r10*2]"),
    ] {
        let clobbers = rd != rn_ && match mem { AMode::Base { base, .. } => base == rd, AMode::Index { base, index, .. } => base == rd || index == rd, _ => false };
        let asm = if clobbers {
            let ms = if sz == Q { Q } else { L };
            format!("mov {}, {}; {} {}, {} {mtxt}; mov {}, r11", rn(g(11), ms), rn(rn_, ms), op_name(op), rn(g(11), sz), ptr(sz), q(rd))
        } else {
            format!("{}{} {}, {} {mtxt}", mv_pre(sz, rd, rn_), op_name(op), rn(rd, sz), ptr(sz))
        };
        t.c(MInst::AluMem { op, sz, rd, rn: rn_, mem }, asm);
    }

    // Cmp / Test families
    for (sz, a, b_) in [(Q, rax, rcx), (Q, r12, r13), (L, r8, rdx), (L, rsi, rdi), (W, rsi, r9), (W, rax, rbx), (B, rsi, rdi), (B, rax, rbx), (B, rcx, r10), (B, rdx, rsi), (B, rdi, rax), (B, rbp, rcx), (B, rdx, rsp)] {
        t.c(MInst::Cmp { sz, rn: a, rm: b_ }, format!("cmp {}, {}", rn(a, sz), rn(b_, sz)));
    }
    for (sz, r, imm) in [
        (Q, rcx, 5), (Q, rdx, 1000), (Q, r13, -0x8000_0000), (L, r9, -1), (L, rbx, 0x12345), (W, rcx, 5), (W, rdx, 1000), (W, r8, -2),
        (B, rcx, 5), (B, rsi, -1), (B, r8, 0x7f), (B, rdi, 1), (Q, rax, 1), (Q, rax, 0), (L, r10, 0), (W, rcx, 0), (B, rdi, 0), (B, rdx, 0),
        (B, r15, 0), (Q, rax, 1000), (L, rax, 0x12345), (W, rax, 1000), (B, rax, 5),
    ] { let rr = rn(r, sz); t.c(MInst::CmpImm { sz, rn: r, imm }, if imm == 0 { format!("test {rr}, {rr}") } else { format!("cmp {rr}, {imm}") }); }
    for (sz, mem, imm, mtxt) in [
        (B, mb(rax, 0), 32, "[rax]"), (B, mb(rbp, 0x7f), -1, "[rbp + 0x7f]"), (W, mb(r13, 0), 7, "[r13]"), (W, mb(rdi, -2), 0x1234, "[rdi - 2]"),
        (L, mx(rcx, rdx, 2, 0), 1000, "[rcx + rdx*4]"), (L, mb(rsi, 4), 0, "[rsi + 4]"), (Q, mb(rsp, 8), 1, "[rsp + 8]"),
        (Q, mx(r12, r14, 3, -0x100), -1, "[r12 + r14*8 - 0x100]"), (Q, mb(r8, 0), 0x1234_5678, "[r8]"),
    ] { t.c(MInst::CmpMemImm { sz, mem, imm }, format!("cmp {} {mtxt}, {imm}", ptr(sz))); }
    for (sz, r, mem, mtxt) in [(Q, rax, mb(rcx, 0), "[rcx]"), (Q, r15, mb(rsp, 0), "[rsp]"), (L, r8, mb(rdx, 4), "[rdx + 4]"), (W, rcx, mx(rsi, rdi, 1, 0), "[rsi + rdi*2]"), (B, rsi, mb(rdi, 0), "[rdi]"), (B, rdx, mb(r9, -1), "[r9 - 1]"), (B, rdi, mx(r13, rax, 0, 0), "[r13 + rax]")] {
        t.c(MInst::CmpMem { sz, rn: r, mem }, format!("cmp {}, {} {mtxt}", rn(r, sz), ptr(sz)));
    }
    for (sz, a, b_) in [(Q, rax, rcx), (Q, r14, r14), (L, rdx, r8), (W, r9, rcx), (B, rsi, rdx), (B, rcx, rdi), (B, rax, rax), (B, rbx, r12)] {
        t.c(MInst::Test { sz, rn: a, rm: b_ }, format!("test {}, {}", rn(a, sz), rn(b_, sz)));
    }
    for (sz, mem, imm, mtxt) in [(B, mb(r13, 0), 0x80, "[r13]"), (W, mx(rax, r9, 2, 16), 0x100, "[rax + r9*4 + 16]"), (L, mb(rsp, 8), 0x10000, "[rsp + 8]"), (Q, mb(r12, -8), -2, "[r12 - 8]")] {
        t.c(MInst::TestMemImm { sz, mem, imm }, format!("test {} {mtxt}, {imm}", ptr(sz)));
    }
    for (sz, r, imm, lit) in [(Q, rcx, 0x100, "0x100"), (Q, r12, -2, "-2"), (L, rdx, 1, "1"), (L, r8, i32::MIN, "0x80000000"), (W, rcx, 0x8000, "0x8000"), (W, r10, 1, "1"), (B, rcx, 1, "1"), (B, rsi, 0x80, "0x80"), (B, r9, 0xf, "0xf"), (B, rdi, 0x40, "0x40"), (Q, rax, 0x100, "0x100"), (L, rax, 0xff, "0xff"), (W, rax, 0x8000, "0x8000"), (B, rax, 1, "1")] {
        t.c(MInst::TestImm { sz, rn: r, imm }, format!("test {}, {lit}", rn(r, sz)));
    }

    // Un / Shift / ShiftImm
    let un_name = |op| match op { UnOp::Neg => "neg", UnOp::Not => "not", UnOp::Bswap => "bswap" };
    for (op, sz, rd, rn_) in [
        (UnOp::Neg, Q, rax, rax), (UnOp::Neg, L, r8, rcx), (UnOp::Neg, L, rsi, rsi), (UnOp::Not, Q, rdx, rsi), (UnOp::Not, L, r12, r12),
        (UnOp::Not, Q, r9, r9), (UnOp::Bswap, L, rcx, rcx), (UnOp::Bswap, Q, r9, rax), (UnOp::Bswap, Q, rdi, rdi), (UnOp::Bswap, L, r15, r15),
        (UnOp::Bswap, L, rax, r10), (UnOp::Neg, B, rax, rax), (UnOp::Neg, B, r9, r9), (UnOp::Neg, B, rsi, rdi), (UnOp::Not, B, rbx, rdi),
        (UnOp::Not, B, r8, r8), (UnOp::Neg, W, rax, rax), (UnOp::Neg, W, r10, rcx), (UnOp::Not, W, rdx, rsi), (UnOp::Not, W, r12, r12),
    ] {
        t.c(MInst::Un { op, sz, rd, rn: rn_ }, format!("{}{} {}", mv_pre(sz, rd, rn_), un_name(op), rn(rd, sz)));
    }
    let sh_name = |op| match op { ShOp::Shl => "shl", ShOp::Shr => "shr", ShOp::Sar => "sar", ShOp::Rol => "rol", ShOp::Ror => "ror" };
    for (op, sz, rd, rn_) in [
        (ShOp::Shl, Q, rax, rax), (ShOp::Shl, L, r9, r9), (ShOp::Shr, L, rdx, rsi), (ShOp::Shr, Q, rbx, rbx), (ShOp::Sar, Q, r8, r8),
        (ShOp::Sar, L, rdi, rdi), (ShOp::Rol, L, rbx, rbx), (ShOp::Rol, Q, r13, rax), (ShOp::Ror, Q, rdi, r9), (ShOp::Ror, L, rsi, rsi),
        (ShOp::Shl, Q, rcx, rdx), (ShOp::Shr, L, rcx, rax), (ShOp::Sar, Q, rcx, rcx), (ShOp::Shl, L, rax, rcx), (ShOp::Rol, B, rsi, rsi),
        (ShOp::Ror, W, rdx, rdx), (ShOp::Shl, B, rax, rax), (ShOp::Shr, B, rdi, rdx), (ShOp::Sar, W, r10, r10), (ShOp::Rol, B, r8, r8),
    ] {
        let m = sh_name(op);
        let asm = if rd == rcx && rn_ != rcx {
            let ms = if sz == Q { Q } else { L };
            format!("mov {}, {}; {m} {}, cl; mov rcx, r11", rn(g(11), ms), rn(rn_, ms), rn(g(11), sz))
        } else {
            format!("{}{m} {}, cl", mv_pre(sz, rd, rn_), rn(rd, sz))
        };
        t.c(MInst::Shift { op, sz, rd, rn: rn_ }, asm);
    }
    for (op, sz, rd, rn_, amt) in [
        (ShOp::Shl, Q, rax, rax, 4), (ShOp::Shl, L, rdx, rdx, 31), (ShOp::Shl, Q, rax, rcx, 4), (ShOp::Shl, L, r8, rdi, 16),
        (ShOp::Shl, Q, rsi, rsi, 3), (ShOp::Shr, Q, r8, r8, 63), (ShOp::Shr, L, rcx, rsi, 3), (ShOp::Sar, Q, rdi, rdi, 2),
        (ShOp::Sar, L, r10, rax, 7), (ShOp::Rol, L, rbx, rbx, 5), (ShOp::Rol, Q, r14, r14, 17), (ShOp::Ror, Q, rsi, rcx, 13),
        (ShOp::Ror, L, r9, r9, 30), (ShOp::Rol, W, rcx, rcx, 8), (ShOp::Ror, W, r9, r9, 3), (ShOp::Rol, W, rdx, rax, 4),
        (ShOp::Rol, B, rsi, rsi, 3), (ShOp::Ror, B, rdx, rdx, 7), (ShOp::Rol, B, r8, r8, 2), (ShOp::Ror, B, rdi, rbx, 5),
        (ShOp::Shl, W, rax, rax, 4), (ShOp::Shr, B, rdi, rdi, 2), (ShOp::Sar, W, r12, r12, 15), (ShOp::Shl, B, rcx, rdx, 2),
        (ShOp::Shl, Q, rax, rcx, 1), (ShOp::Shl, L, rdx, r8, 2), (ShOp::Shl, Q, r9, rdi, 3), (ShOp::Shl, Q, rsi, r13, 3),
        (ShOp::Shl, L, rax, r12, 1), (ShOp::Shl, L, r15, rbx, 2), (ShOp::Shl, Q, rax, rax, 1), (ShOp::Shl, L, r9, r9, 1),
        (ShOp::Shr, L, rcx, rcx, 1), (ShOp::Shr, L, rdx, rsi, 1), (ShOp::Sar, Q, r8, r8, 1), (ShOp::Rol, B, rsi, rsi, 1),
        (ShOp::Ror, W, rdx, rdx, 1), (ShOp::Rol, L, rdi, rdi, 1),
    ] {
        let asm = if op == ShOp::Shl && matches!(sz, L | Q) && rd != rn_ && (1..=3).contains(&amt) {
            if amt == 1 { format!("lea {}, [{1}+{1}]", rn(rd, sz), q(rn_)) } else { format!("lea {}, [{}*{}]", rn(rd, sz), q(rn_), 1 << amt) }
        } else {
            format!("{}{} {}, {amt}", mv_pre(sz, rd, rn_), sh_name(op), rn(rd, sz))
        };
        t.c(MInst::ShiftImm { op, sz, rd, rn: rn_, amt }, asm);
    }

    // Lea / Ext
    let base_only = |mem: AMode| match mem { AMode::Base { base, disp: 0 } if hwn(base) & 7 >= 4 => Some(base), _ => None };
    for (k, &(mem, text)) in ams.iter().enumerate() {
        for (sz, off) in [(Q, 3), (L, 8)] {
            let rd = gp(k + off);
            let asm = match base_only(mem) {
                Some(b_) if b_ != rd => format!("mov {}, {}", rn(rd, sz), rn(b_, sz)),
                _ => format!("lea {}, {text}", rn(rd, sz)),
            };
            t.c(MInst::Lea { sz, rd, mem }, asm);
        }
    }
    for (signed, from, to, rd, rn_) in [
        (false, B, L, rax, rcx), (false, B, L, rdx, rsi), (false, B, Q, r8, rdi), (false, B, L, rcx, r9), (false, B, W, rbx, rbx),
        (false, W, L, rax, rcx), (false, W, Q, r10, rbx), (false, W, L, rsi, r14),
        (true, B, L, rax, rcx), (true, B, Q, rdx, rsi), (true, B, L, r9, rdi), (true, B, W, rbx, rax), (true, B, Q, r15, r8),
        (true, W, L, rax, rdx), (true, W, Q, r12, r13), (true, W, Q, rcx, rcx), (true, L, Q, rax, rcx), (true, L, Q, r14, r8), (true, L, Q, rdi, rdi),
    ] {
        let asm = if !signed { format!("movzx {}, {}", d(rd), rn(rn_, from)) }
            else if from == L { format!("movsxd {}, {}", q(rd), d(rn_)) }
            else { format!("movsx {}, {}", rn(rd, if to == Q { Q } else { L }), rn(rn_, from)) };
        t.c(MInst::Ext { signed, from, to, rd, rn: rn_ }, asm);
    }

    // Load / Store / StoreImm
    let loads: &[(LoadOp, bool, &str, &str)] = &[
        (LoadOp::U8, false, "movzx", "byte"), (LoadOp::U16, false, "movzx", "word"), (LoadOp::U32, false, "mov", "dword"),
        (LoadOp::S8L, false, "movsx", "byte"), (LoadOp::S8Q, false, "movsx", "byte"), (LoadOp::S16L, false, "movsx", "word"),
        (LoadOp::S16Q, false, "movsx", "word"), (LoadOp::S32Q, false, "movsxd", "dword"), (LoadOp::Q64, false, "mov", "qword"),
        (LoadOp::F32, true, "movss", "dword"), (LoadOp::F64, true, "movsd", "qword"), (LoadOp::V128, true, "movups", "xmmword"),
    ];
    for (i, &(op, fp, m, p)) in loads.iter().enumerate() {
        let qdst = matches!(op, LoadOp::S8Q | LoadOp::S16Q | LoadOp::S32Q | LoadOp::Q64);
        for (k, &(mem, text)) in ams.iter().enumerate() {
            let rd = if fp { xm(i + 2 * k) } else { gp(i + k) };
            let r = if fp { xn(rd) } else { (if qdst { q(rd) } else { d(rd) }).into() };
            t.c(MInst::Load { op, rd, mem }, format!("{m} {r}, {p} ptr {text}"));
        }
    }
    let stores: &[(StoreOp, &str, &str, Option<Sz>)] = &[
        (StoreOp::B8, "mov", "byte", Some(B)), (StoreOp::W16, "mov", "word", Some(W)), (StoreOp::L32, "mov", "dword", Some(L)), (StoreOp::Q64, "mov", "qword", Some(Q)),
        (StoreOp::F32, "movss", "dword", None), (StoreOp::F64, "movsd", "qword", None), (StoreOp::V128, "movups", "xmmword", None),
    ];
    for (i, &(op, m, p, sz)) in stores.iter().enumerate() {
        for (k, &(mem, text)) in ams.iter().enumerate() {
            let rs = if sz.is_some() { gp(2 * i + k) } else { xm(i + 3 * k) };
            let r = match sz { Some(s) => rn(rs, s).into(), None => xn(rs) };
            t.c(MInst::Store { op, rs, mem }, format!("{m} {p} ptr {text}, {r}"));
        }
    }
    for (rs, mem, mtxt) in [(rsi, mb(rax, 0), "[rax]"), (rdi, mb(rdx, 1), "[rdx + 1]"), (rbx, mb(rdi, 0), "[rdi]"), (rdx, mx(rsi, rdi, 0, 0), "[rsi + rdi]")] {
        t.c(MInst::Store { op: StoreOp::B8, rs, mem }, format!("mov byte ptr {mtxt}, {}", b(rs)));
    }
    for (sz, imm, mem, mtxt) in [
        (B, 0x7f, mb(rax, 0), "[rax]"), (B, -1, mb(rsp, 3), "[rsp + 3]"), (B, 0, mx(r8, r9, 0, 0), "[r8 + r9]"),
        (W, 0x1234, mb(rcx, 2), "[rcx + 2]"), (W, -1, mb(r13, 0), "[r13]"), (W, 1, mx(rax, rbx, 1, 0x100), "[rax + rbx*2 + 0x100]"),
        (L, 0x1234_5678, mx(rdx, rsi, 2, 0), "[rdx + rsi*4]"), (L, 0, mb(r12, 0), "[r12]"), (L, -1, mb(rbp, -4), "[rbp - 4]"),
        (Q, -1, mb(rdi, -8), "[rdi - 8]"), (Q, 0x7fff_ffff, mx(rbp, rax, 3, 16), "[rbp + rax*8 + 16]"), (Q, 0, mb(r15, 0x200), "[r15 + 0x200]"),
    ] { t.c(MInst::StoreImm { sz, imm, mem }, format!("mov {} {mtxt}, {imm}", ptr(sz))); }

    // Setcc / Cmov / FCmov
    for (k, &(cc, s)) in CC.iter().enumerate() {
        let rd = gp(k);
        t.c(MInst::Setcc { cc, rd }, format!("set{s} {0}; movzx {1}, {0}", b(rd), d(rd)));
        let (sz, inv) = (if k % 2 == 0 { Q } else { L }, CC[k ^ 1].1);
        let (rd, rn_, rm) = (gp(k), gp(k + 4), gp(k + 9));
        t.c(MInst::Cmov { sz, cc, rd, rn: rn_, rm }, format!("mov {}, {}; cmov{s} {}, {}", q(rd), q(rm), rn(rd, sz), rn(rn_, sz)));
        t.c(MInst::Cmov { sz, cc, rd, rn: rd, rm }, format!("cmov{inv} {}, {}", rn(rd, sz), rn(rm, sz)));
        t.c(MInst::Cmov { sz, cc, rd, rn: rn_, rm: rd }, format!("cmov{s} {}, {}", rn(rd, sz), rn(rn_, sz)));
        let (xd, xrn, xrm) = (xm(k), xm(k + 5), xm(k + 9));
        let (dn, nn, mn) = (xn(xd), xn(xrn), xn(xrm));
        t.c(MInst::FCmov { cc, rd: xd, rn: xd, rm: xrm }, format!("j{s} L@d; movaps {dn}, {mn}; L@d:"));
        t.c(MInst::FCmov { cc, rd: xd, rn: xrn, rm: xrm }, format!("movaps {dn}, {mn}; j{inv} L@d; movaps {dn}, {nn}; L@d:"));
        t.c(MInst::FCmov { cc, rd: xd, rn: xrn, rm: xd }, format!("j{inv} L@d; movaps {dn}, {nn}; L@d:"));
    }
    for rd in [rax, rsi, r9, rbx, rdi] {
        let (lo, e) = (b(rd), d(rd));
        t.c(MInst::Setcc { cc: Cc::FEq, rd }, format!("setnp r11b; sete {lo}; and {lo}, r11b; movzx {e}, {lo}"));
        t.c(MInst::Setcc { cc: Cc::FNe, rd }, format!("setp r11b; setne {lo}; or {lo}, r11b; movzx {e}, {lo}"));
    }
    for (sz, cc, rd, rn_, rm, asm) in [
        (Q, Cc::E, rax, rcx, rcx, "mov rax, rcx"), (L, Cc::L, rdx, rdx, rdx, ""), (Q, Cc::FNe, rsi, rsi, rsi, ""),
        (B, Cc::A, rsi, rsi, rdi, "cmovbe esi, edi"), (W, Cc::G, rax, rdx, r8, "mov rax, r8; cmovg eax, edx"),
        (Q, Cc::FNe, rax, rcx, rdx, "mov rax, rdx; cmovne rax, rcx; cmovp rax, rcx"),
        (L, Cc::FNe, r8, rsi, r8, "cmovne r8d, esi; cmovp r8d, esi"),
        (Q, Cc::FNe, rbx, rbx, r12, "mov r11, r12; cmovne r11, rbx; cmovp r11, rbx; mov rbx, r11"),
        (L, Cc::FEq, rax, rcx, rdx, "mov rax, rcx; cmovne eax, edx; cmovp eax, edx"),
        (Q, Cc::FEq, rdi, rdi, r9, "cmovne rdi, r9; cmovp rdi, r9"),
        (Q, Cc::FEq, r10, rsi, r10, "mov r11, rsi; cmovne r11, r10; cmovp r11, r10; mov r10, r11"),
        (Q, Cc::FEq, r14, r15, r15, "mov r14, r15"),
    ] {
        t.c(MInst::Cmov { sz, cc, rd, rn: rn_, rm }, asm);
    }
    for (cc, rd, rn_, rm, asm) in [
        (Cc::FNe, x(0), x(0), x(1), "jne L@d; jp L@d; movaps xmm0, xmm1; L@d:"),
        (Cc::FEq, x(9), x(9), x(2), "jne L@o; jnp L@d; L@o:; movaps xmm9, xmm2; L@d:"),
        (Cc::FNe, x(3), x(4), x(5), "movaps xmm3, xmm5; jne L@o; jnp L@d; L@o:; movaps xmm3, xmm4; L@d:"),
        (Cc::FEq, x(3), x(12), x(5), "movaps xmm3, xmm5; jne L@d; jp L@d; movaps xmm3, xmm12; L@d:"),
        (Cc::FEq, x(6), x(7), x(6), "jne L@d; jp L@d; movaps xmm6, xmm7; L@d:"),
        (Cc::FNe, x(6), x(7), x(6), "jne L@o; jnp L@d; L@o:; movaps xmm6, xmm7; L@d:"),
    ] {
        t.c(MInst::FCmov { cc, rd, rn: rn_, rm }, asm);
    }

    // Cqo / Div / Mul1 / Bit
    t.c(MInst::Cqo { sz: Q }, "cqo");
    t.c(MInst::Cqo { sz: L }, "cdq");
    for (signed, sz, rm) in [(true, Q, rcx), (false, L, r8), (true, L, rsi), (false, Q, r12), (false, Q, rbx), (false, B, rcx), (true, B, rax), (false, B, rsp), (true, B, r9), (false, W, rdx), (true, W, r10)] {
        t.c(MInst::Div { signed, sz, rm }, format!("{} {}", if signed { "idiv" } else { "div" }, rn(rm, sz)));
    }
    for (signed, sz, rm) in [(true, Q, rcx), (false, L, r9), (false, Q, rdi), (true, L, rbx), (false, Q, r15), (false, B, rbx), (true, B, rsi), (false, W, rax), (true, W, r9)] {
        t.c(MInst::Mul1 { signed, sz, rm }, format!("{} {}", if signed { "imul" } else { "mul" }, rn(rm, sz)));
    }
    for (op, sz, rd, rn_, asm) in [
        (BitOp::Popcnt, Q, rax, rcx, "popcnt rax, rcx"), (BitOp::Popcnt, L, r8, rdx, "popcnt r8d, edx"), (BitOp::Popcnt, Q, rsi, r13, "popcnt rsi, r13"),
        (BitOp::Clz, Q, rax, rcx, "bsr rax, rcx; mov r11d, 127; cmove eax, r11d; xor eax, 63"), (BitOp::Clz, L, rdx, r9, "bsr edx, r9d; mov r11d, 63; cmove edx, r11d; xor edx, 31"),
        (BitOp::Clz, Q, r12, r12, "bsr r12, r12; mov r11d, 127; cmove r12d, r11d; xor r12d, 63"), (BitOp::ClzNonZero, Q, r12, r12, "bsr r12, r12; xor r12d, 63"),
        (BitOp::ClzNonZero, L, rdx, r9, "bsr edx, r9d; xor edx, 31"), (BitOp::Bsr, Q, r12, r9, "bsr r12, r9"), (BitOp::Bsr, L, rdx, r9, "bsr edx, r9d"),
        (BitOp::CtzNonZero, Q, rsi, rdi, "bsf rsi, rdi"), (BitOp::CtzNonZero, L, r10, rax, "bsf r10d, eax"), (BitOp::Ctz, Q, rsi, rdi, "bsf rsi, rdi; mov r11d, 64; cmove esi, r11d"),
        (BitOp::Ctz, L, r10, rax, "bsf r10d, eax; mov r11d, 32; cmove r10d, r11d"), (BitOp::Ctz, L, rbx, rbx, "bsf ebx, ebx; mov r11d, 32; cmove ebx, r11d"),
    ] { t.c(MInst::Bit { op, sz, rd, rn: rn_ }, asm); }

    // SSE moves / consts / conversions / prefetch
    for (rd, rn_, asm) in [(x(0), x(1), "movaps xmm0, xmm1"), (x(8), x(3), "movaps xmm8, xmm3"), (x(2), x(14), "movaps xmm2, xmm14"), (x(5), x(5), "")] { t.c(MInst::FMov { rd, rn: rn_ }, asm); }
    for (rd, rn_, asm) in [(x(13), x(9), "movaps xmm13, xmm9"), (x(7), x(6), "movaps xmm7, xmm6"), (x(11), x(11), "")] { t.c(MInst::VMov { rd, rn: rn_ }, asm); }
    t.c(MInst::FConst { sz: FSz::S, rd: x(3), bits: 0 }, "xorps xmm3, xmm3");
    t.c(MInst::FConst { sz: FSz::D, rd: x(10), bits: 0 }, "xorps xmm10, xmm10");
    t.c(MInst::VConst { rd: x(9), bits: [0, 0] }, "xorps xmm9, xmm9");
    t.c(MInst::VConst { rd: x(2), bits: [u64::MAX, u64::MAX] }, "pcmpeqd xmm2, xmm2");
    for (op, m) in [(sse::RCPPS, "rcpps"), (sse::RSQRTPS, "rsqrtps")] { t.c(MInst::VUn { wide: false, op, rd: x(9), rn: x(13) }, format!("{m} xmm9, xmm13")); }
    for (op, m) in [(sse::RCPSS, "rcpss"), (sse::RSQRTSS, "rsqrtss")] { t.c(MInst::VAlu { wide: false, op, comm: false, rd: x(9), rn: x(13), rm: x(13) }, format!("movaps xmm9, xmm13; {m} xmm9, xmm13")); }
    for (op, m) in [(sse::CVTPS2DQ, "cvtps2dq"), (sse::CVTTPS2DQ, "cvttps2dq"), (sse::CVTPD2DQ, "cvtpd2dq"), (sse::CVTTPD2DQ, "cvttpd2dq")] {
        for (rd, rn_) in [(x(0), x(1)), (x(9), x(13)), (x(12), x(12))] { t.c(MInst::VUn { wide: false, op, rd, rn: rn_ }, format!("{m} {}, {}", xn(rd), xn(rn_))); }
    }
    for (truncate, isz, fsz, m) in [(false, L, FSz::S, "cvtss2si"), (true, L, FSz::S, "cvttss2si"), (false, Q, FSz::S, "cvtss2si"), (true, Q, FSz::S, "cvttss2si"), (false, L, FSz::D, "cvtsd2si"), (true, L, FSz::D, "cvttsd2si"), (false, Q, FSz::D, "cvtsd2si"), (true, Q, FSz::D, "cvttsd2si")] {
        for (rd, src) in [(g(0), x(1)), (g(14), x(13))] { t.c(MInst::CvtFToSi { truncate, isz, fsz, rd, rn: src }, format!("{m} {}, {}", rn(rd, isz), xn(src))); }
    }
    for (hint, name) in [(0, "prefetchnta"), (1, "prefetcht0"), (2, "prefetcht1"), (3, "prefetcht2")] {
        t.c(MInst::Prefetch { hint, mem: mb(r13, 17) }, format!("{name} [r13 + 17]"));
        t.c(MInst::Prefetch { hint, mem: mx(r12, r9, 2, -32) }, format!("{name} [r12 + r9*4 - 32]"));
    }

    // VAlu / VAluPool / VAluImm / VUn / VUnImm
    use sse::*;
    let valu: &[(SseOp, &str, bool)] = &[
        (ADDSS, "addss", true), (ADDSD, "addsd", true), (ADDPS, "addps", true), (ADDPD, "addpd", true),
        (MULSS, "mulss", true), (MULSD, "mulsd", true), (MULPS, "mulps", true), (MULPD, "mulpd", true),
        (SUBSS, "subss", false), (SUBSD, "subsd", false), (SUBPS, "subps", false), (SUBPD, "subpd", false),
        (MINSS, "minss", false), (MINSD, "minsd", false), (MINPS, "minps", false), (MINPD, "minpd", false),
        (DIVSS, "divss", false), (DIVSD, "divsd", false), (DIVPS, "divps", false), (DIVPD, "divpd", false),
        (MAXSS, "maxss", false), (MAXSD, "maxsd", false), (MAXPS, "maxps", false), (MAXPD, "maxpd", false),
        (ANDPS, "andps", true), (ANDNPS, "andnps", false), (ORPS, "orps", true), (XORPS, "xorps", true),
        (MOVSS, "movss", false), (MOVSD, "movsd", false), (MOVLHPS, "movlhps", false), (MOVHLPS, "movhlps", false),
        (UNPCKLPS, "unpcklps", false), (UNPCKHPS, "unpckhps", false), (UNPCKLPD, "unpcklpd", false), (UNPCKHPD, "unpckhpd", false),
        (PXOR, "pxor", true), (PAND, "pand", true), (PANDN, "pandn", false), (POR, "por", true),
        (PADDB, "paddb", true), (PADDW, "paddw", true), (PADDD, "paddd", true), (PADDQ, "paddq", true),
        (PSLLW, "psllw", false), (PSLLD, "pslld", false), (PSLLQ, "psllq", false),
        (PSRLW, "psrlw", false), (PSRLD, "psrld", false), (PSRLQ, "psrlq", false), (PSRAW, "psraw", false), (PSRAD, "psrad", false),
        (PSUBB, "psubb", false), (PSUBW, "psubw", false), (PSUBD, "psubd", false), (PSUBQ, "psubq", false),
        (PMULLW, "pmullw", true), (PMULLD, "pmulld", true), (PMULUDQ, "pmuludq", true),
        (PCMPEQB, "pcmpeqb", true), (PCMPEQW, "pcmpeqw", true), (PCMPEQD, "pcmpeqd", true), (PCMPEQQ, "pcmpeqq", true),
        (PCMPGTB, "pcmpgtb", false), (PCMPGTW, "pcmpgtw", false), (PCMPGTD, "pcmpgtd", false), (PCMPGTQ, "pcmpgtq", false),
        (PMINUB, "pminub", true), (PMAXUB, "pmaxub", true), (PMINSW, "pminsw", true), (PMAXSW, "pmaxsw", true),
        (PMINSB, "pminsb", true), (PMINSD, "pminsd", true), (PMINUW, "pminuw", true), (PMINUD, "pminud", true),
        (PMAXSB, "pmaxsb", true), (PMAXSD, "pmaxsd", true), (PMAXUW, "pmaxuw", true), (PMAXUD, "pmaxud", true),
        (PSHUFB, "pshufb", false), (PMADDUBSW, "pmaddubsw", false), (PSIGNB, "psignb", false), (PSIGNW, "psignw", false),
        (PSIGND, "psignd", false), (PMULHRSW, "pmulhrsw", false), (PACKUSDW, "packusdw", false),
        (PUNPCKLBW, "punpcklbw", false), (PUNPCKLWD, "punpcklwd", false), (PUNPCKLDQ, "punpckldq", false), (PUNPCKLQDQ, "punpcklqdq", false),
        (PUNPCKHBW, "punpckhbw", false), (PUNPCKHWD, "punpckhwd", false), (PUNPCKHDQ, "punpckhdq", false), (PUNPCKHQDQ, "punpckhqdq", false),
        (PSADBW, "psadbw", true), (PAVGB, "pavgb", true), (PAVGW, "pavgw", true), (PMADDWD, "pmaddwd", true),
        (PACKSSWB, "packsswb", false), (PACKSSDW, "packssdw", false), (PACKUSWB, "packuswb", false),
        (AESENC, "aesenc", false), (AESENCLAST, "aesenclast", false), (AESDEC, "aesdec", false), (AESDECLAST, "aesdeclast", false),
        (SHA1NEXTE, "sha1nexte", false), (SHA1MSG1, "sha1msg1", false), (SHA1MSG2, "sha1msg2", false),
        (SHA256MSG1, "sha256msg1", false), (SHA256MSG2, "sha256msg2", false),
    ];
    for (k, &(op, m, comm)) in valu.iter().enumerate() {
        let (ra, rb, rc) = (xm(k), xm(k + 5), xm(k + 9));
        let (a, b_, c) = (xn(ra), xn(rb), xn(rc));
        t.c(MInst::VAlu { wide: false, op, comm, rd: ra, rn: ra, rm: rb }, format!("{m} {a}, {b_}"));
        t.c(MInst::VAlu { wide: false, op, comm, rd: ra, rn: rb, rm: rc }, format!("movaps {a}, {b_}; {m} {a}, {c}"));
        let want = if comm { format!("{m} {a}, {b_}") } else { format!("movaps xmm15, {b_}; {m} xmm15, {a}; movaps {a}, xmm15") };
        t.c(MInst::VAlu { wide: false, op, comm, rd: ra, rn: rb, rm: ra }, want);
    }
    t.c(MInst::VAlu { wide: false, op: ADDSD, comm: true, rd: x(4), rn: x(4), rm: x(4) }, "addsd xmm4, xmm4");
    t.c(MInst::VAlu { wide: false, op: SUBPS, comm: false, rd: x(12), rn: x(12), rm: x(12) }, "subps xmm12, xmm12");
    t.c(MInst::VAlu { wide: false, op: PADDD, comm: false, rd: x(1), rn: x(2), rm: x(1) }, "movaps xmm15, xmm2; paddd xmm15, xmm1; movaps xmm1, xmm15");

    for &(op, m, size, pkw) in &[
        (ADDSS, "addss", 4u8, "dword ptr"), (ADDSD, "addsd", 8, "qword ptr"), (SUBSS, "subss", 4, "dword ptr"), (SUBSD, "subsd", 8, "qword ptr"),
        (MULSS, "mulss", 4, "dword ptr"), (MULSD, "mulsd", 8, "qword ptr"), (DIVSS, "divss", 4, "dword ptr"), (DIVSD, "divsd", 8, "qword ptr"),
    ] {
        let bits = if size == 4 { 0x3fc0_0000 } else { 0x3ff8_0000_0000_0000 };
        for (rd, rn_) in [(x(4), x(4)), (x(12), x(12)), (x(3), x(9)), (x(11), x(2))] {
            let want = if rd == rn_ { format!("{m} {}, {pkw} [rip + 0]", xn(rd)) } else { format!("movaps {}, {}; {m} {}, {pkw} [rip + 0]", xn(rd), xn(rn_), xn(rd)) };
            t.c(MInst::VAluPool { op, rd, rn: rn_, bits, size }, want);
        }
    }

    let valui: &[(SseOp, &str, u8)] = &[
        (CMPPS, "cmpps", 1), (CMPPD, "cmppd", 2), (CMPSS, "cmpss", 5), (CMPSD, "cmpsd", 7),
        (SHUFPS, "shufps", 0x4e), (SHUFPD, "shufpd", 3), (PALIGNR, "palignr", 8), (PBLENDW, "pblendw", 0xaa),
        (INSERTPS, "insertps", 0x30), (ROUNDSS, "roundss", 9), (ROUNDSD, "roundsd", 0x0b), (DPPS, "dpps", 0xf1),
        (DPPD, "dppd", 0x33), (MPSADBW, "mpsadbw", 0x05), (PCLMULQDQ, "pclmulqdq", 0x11), (SHA1RNDS4, "sha1rnds4", 3),
    ];
    for (k, &(op, m, imm)) in valui.iter().enumerate() {
        let (ra, rb, rc) = (xm(3 * k), xm(3 * k + 4), xm(3 * k + 11));
        let (a, b_, c) = (xn(ra), xn(rb), xn(rc));
        t.c(MInst::VAluImm { wide: false, op, rd: ra, rn: ra, rm: rb, imm }, format!("{m} {a}, {b_}, {imm}"));
        t.c(MInst::VAluImm { wide: false, op, rd: ra, rn: rb, rm: rc, imm }, format!("movaps {a}, {b_}; {m} {a}, {c}, {imm}"));
        t.c(MInst::VAluImm { wide: false, op, rd: ra, rn: rb, rm: ra, imm }, format!("movaps xmm15, {b_}; {m} xmm15, {a}, {imm}; movaps {a}, xmm15"));
    }
    let vun: &[(SseOp, &str)] = &[
        (SQRTSS, "sqrtss"), (SQRTSD, "sqrtsd"), (SQRTPS, "sqrtps"), (SQRTPD, "sqrtpd"),
        (CVTSS2SD, "cvtss2sd"), (CVTSD2SS, "cvtsd2ss"), (CVTDQ2PS, "cvtdq2ps"), (CVTTPS2DQ, "cvttps2dq"),
        (MOVUPS, "movups"), (MOVDDUP, "movddup"), (PHMINPOSUW, "phminposuw"), (AESIMC, "aesimc"),
    ];
    for (k, &(op, m)) in vun.iter().enumerate() {
        let (ra, rb) = (xm(2 * k), xm(2 * k + 7));
        t.c(MInst::VUn { wide: false, op, rd: ra, rn: rb }, format!("{m} {}, {}", xn(ra), xn(rb)));
        t.c(MInst::VUn { wide: false, op, rd: rb, rn: rb }, format!("{m} {0}, {0}", xn(rb)));
    }
    for (rd, rn_) in [(x(3), x(4)), (x(8), x(3)), (x(4), x(13)), (x(11), x(13))] {
        t.c(MInst::VUn { wide: false, op: MOVDDUP, rd, rn: rn_ }, format!("movddup {}, {}", xn(rd), xn(rn_)));
    }
    for (rd, rn_, asm) in [
        (x(0), x(0), "unpckhpd xmm0, xmm0"), (x(13), x(13), "unpckhpd xmm13, xmm13"),
        (x(4), x(0), "xorps xmm4, xmm4; movhlps xmm4, xmm0"), (x(4), x(13), "xorps xmm4, xmm4; movhlps xmm4, xmm13"),
        (x(12), x(0), "xorps xmm12, xmm12; movhlps xmm12, xmm0"), (x(12), x(13), "xorps xmm12, xmm12; movhlps xmm12, xmm13"),
    ] {
        t.c(MInst::VExtrHiF64 { rd, rn: rn_ }, asm);
    }
    for (k, &(op, m, imm)) in [
        (PSHUFD, "pshufd", 0x1bu8), (PSHUFLW, "pshuflw", 0xe4), (PSHUFHW, "pshufhw", 0x4e), (ROUNDPS, "roundps", 8),
        (ROUNDPD, "roundpd", 9), (ROUNDSS, "roundss", 10), (ROUNDSD, "roundsd", 11), (AESKEYGENASSIST, "aeskeygenassist", 0xff),
    ].iter().enumerate() {
        let (ra, rb) = (xm(4 * k + 1), xm(4 * k + 7));
        t.c(MInst::VUnImm { wide: false, op, rd: ra, rn: rb, imm }, format!("{m} {}, {}, {imm}", xn(ra), xn(rb)));
        t.c(MInst::VUnImm { wide: false, op, rd: rb, rn: rb, imm }, format!("{m} {0}, {0}, {imm}", xn(rb)));
    }

    // Sha256Rnds2 / Crc32 / BMI1+BMI2 / SSSE3+SSE4.1 REX matrix
    for (rd, rn_, rm, asm) in [
        (x(1), x(1), x(2), "sha256rnds2 xmm1, xmm2, xmm0"), (x(9), x(9), x(10), "sha256rnds2 xmm9, xmm10, xmm0"),
        (x(0), x(0), x(3), "sha256rnds2 xmm0, xmm3, xmm0"), (x(3), x(1), x(2), "movaps xmm3, xmm1; sha256rnds2 xmm3, xmm2, xmm0"),
        (x(2), x(1), x(2), "movaps xmm15, xmm1; sha256rnds2 xmm15, xmm2, xmm0; movaps xmm2, xmm15"),
        (x(0), x(1), x(2), "movaps xmm15, xmm1; sha256rnds2 xmm15, xmm2, xmm0; movaps xmm0, xmm15"),
    ] {
        t.c(MInst::Sha256Rnds2 { rd, rn: rn_, rm }, asm);
    }
    for (sz, rd, rn_, rm) in [
        (B, rax, rax, rcx), (B, rsi, rsi, rcx), (B, rdi, rdi, rax), (B, rax, rax, rsp), (B, rax, rax, rbp),
        (B, rax, rax, rsi), (B, rax, rax, rdi), (B, r8, r8, rsi), (B, r8, r8, r9), (B, rdx, rdx, r15),
        (B, rax, rdx, rsi), (B, rsi, rdx, rsi), (W, rax, rax, rcx), (W, r8, r8, r9), (W, r12, rdx, rsi), (W, r9, r8, r9),
        (L, rax, rax, rcx), (L, r8, r8, r9), (L, r10, rdi, rsi), (L, rcx, rax, rcx),
        (Q, rax, rax, rcx), (Q, r8, r8, r9), (Q, r14, rdi, rsi), (Q, rax, rcx, rax),
    ] {
        let dsz = if sz == Q { Q } else { L };
        let asm = if rd == rn_ { format!("crc32 {}, {}", rn(rd, dsz), rn(rm, sz)) }
            else if rd == rm { format!("mov {}, {}; crc32 {}, {}; mov {}, r11", rn(g(11), dsz), rn(rn_, dsz), rn(g(11), dsz), rn(rm, sz), q(rd)) }
            else { format!("mov {}, {}; crc32 {}, {}", rn(rd, dsz), rn(rn_, dsz), rn(rd, dsz), rn(rm, sz)) };
        t.c(MInst::Crc32 { sz, rd, rn: rn_, rm }, asm);
    }
    for (op, m) in [(BmiOp::Bextr, "bextr"), (BmiOp::Bzhi, "bzhi"), (BmiOp::Pdep, "pdep"), (BmiOp::Pext, "pext")] {
        for sz in [L, Q] {
            for (rd, rn_, rm) in [
                (rax, rcx, rdx), (r8, rcx, rdx), (rax, r9, rdx), (rax, rcx, r10), (r12, r13, r14),
                (r15, r8, r9), (rsi, rsi, rdi), (rdi, rsi, rdi), (r10, r10, r10),
            ] {
                t.c(MInst::Bmi { op, sz, rd, rn: rn_, rm }, format!("{m} {}, {}, {}", rn(rd, sz), rn(rn_, sz), rn(rm, sz)));
            }
        }
    }
    let rex_pairs = [(x(0), x(1)), (x(8), x(2)), (x(3), x(11)), (x(12), x(14))];
    for (op, m) in [(PSIGNB, "psignb"), (PSIGNW, "psignw"), (PSIGND, "psignd"), (PMADDUBSW, "pmaddubsw"), (PMULHRSW, "pmulhrsw"), (PACKUSDW, "packusdw")] {
        for (rd, rm) in rex_pairs { t.c(MInst::VAlu { wide: false, op, comm: false, rd, rn: rd, rm }, format!("{m} {}, {}", xn(rd), xn(rm))); }
    }
    for (rd, rn_) in rex_pairs { t.c(MInst::VUn { wide: false, op: PHMINPOSUW, rd, rn: rn_ }, format!("phminposuw {}, {}", xn(rd), xn(rn_))); }
    for (op, m, imm) in [(ROUNDPS, "roundps", 0x0bu8), (ROUNDPD, "roundpd", 0x0c)] {
        for (rd, rn_) in rex_pairs { t.c(MInst::VUnImm { wide: false, op, rd, rn: rn_, imm }, format!("{m} {}, {}, {imm}", xn(rd), xn(rn_))); }
    }
    for (op, m, imm) in [(ROUNDSS, "roundss", 0x09u8), (ROUNDSD, "roundsd", 0x0a), (INSERTPS, "insertps", 0xd5), (DPPS, "dpps", 0xf1), (DPPD, "dppd", 0x33), (MPSADBW, "mpsadbw", 0x07)] {
        for (rd, rm) in rex_pairs { t.c(MInst::VAluImm { wide: false, op, rd, rn: rd, rm, imm }, format!("{m} {}, {}, {imm}", xn(rd), xn(rm))); }
    }

    // VShiftImm / VInsr / VExtr / VMovmsk / GPR<->XMM / FCmp / IntToF / FNegAbs / FCopysign
    for (k, &(op, ext, m, amt)) in [
        (PSHIFTW, 2u8, "psrlw", 3u8), (PSHIFTW, 4, "psraw", 15), (PSHIFTW, 6, "psllw", 1),
        (PSHIFTD, 2, "psrld", 31), (PSHIFTD, 4, "psrad", 7), (PSHIFTD, 6, "pslld", 16),
        (PSHIFTQ, 2, "psrlq", 63), (PSHIFTQ, 3, "psrldq", 8), (PSHIFTQ, 6, "psllq", 32), (PSHIFTQ, 7, "pslldq", 4),
    ].iter().enumerate() {
        let (ra, rb) = (xm(3 * k + 1), xm(3 * k + 8));
        t.c(MInst::VShiftImm { wide: false, op, ext, rd: ra, rn: ra, amt }, format!("{m} {}, {amt}", xn(ra)));
        t.c(MInst::VShiftImm { wide: false, op, ext, rd: rb, rn: ra, amt }, format!("movaps {0}, {1}; {m} {0}, {amt}", xn(rb), xn(ra)));
    }
    for (size, rd, rn_, rm, lane) in [
        (0, x(0), x(0), rcx, 5), (0, x(9), x(9), rsi, 0), (0, x(3), x(4), r10, 15),
        (1, x(1), x(1), rdx, 7), (1, x(12), x(12), r8, 0), (1, x(2), x(13), rax, 3),
        (2, x(8), x(8), r9, 3), (2, x(5), x(5), rbx, 0), (2, x(6), x(7), rdi, 1),
        (3, x(2), x(2), rax, 1), (3, x(14), x(14), r15, 0), (3, x(0), x(10), rsi, 1),
    ] {
        let mv = if rd == rn_ { String::new() } else { format!("movaps {}, {}; ", xn(rd), xn(rn_)) };
        t.c(MInst::VInsr { size, rd, rn: rn_, rm, lane }, format!("{mv}{} {}, {}, {lane}", ["pinsrb", "pinsrw", "pinsrd", "pinsrq"][size as usize], xn(rd), rn(rm, if size == 3 { Q } else { L })));
    }
    for (size, rd, rn_, lane) in [
        (0, rax, x(1), 0), (0, r9, x(10), 15), (0, rsi, x(3), 7),
        (2, rax, x(1), 0), (2, r12, x(8), 0), (2, r8, x(9), 3), (2, rdx, x(0), 1),
        (3, rax, x(0), 0), (3, r13, x(14), 0), (3, rcx, x(2), 1), (3, r10, x(11), 1),
    ] {
        let dr = rn(rd, if size == 3 { Q } else { L });
        let asm = if lane == 0 && size >= 2 { format!("{} {dr}, {}", if size == 3 { "movq" } else { "movd" }, xn(rn_)) }
            else { format!("{} {dr}, {}, {lane}", ["pextrb", "pextrw", "pextrd", "pextrq"][size as usize], xn(rn_)) };
        t.c(MInst::VExtr { size, rd, rn: rn_, lane }, asm);
    }
    for (op, m, rd, rn_) in [(PMOVMSKB, "pmovmskb", rax, x(1)), (PMOVMSKB, "pmovmskb", r10, x(12)), (MOVMSKPS, "movmskps", r8, x(9)), (MOVMSKPS, "movmskps", rcx, x(0)), (MOVMSKPD, "movmskpd", rdx, x(0)), (MOVMSKPD, "movmskpd", rsi, x(13))] {
        t.c(MInst::VMovmsk { wide: false, op, rd, rn: rn_ }, format!("{m} {}, {}", d(rd), xn(rn_)));
    }
    for (sz, xr, gr) in [(L, x(0), rax), (L, x(12), r9), (Q, x(9), r10), (Q, x(1), rcx)] {
        let m = if sz == L { "movd" } else { "movq" };
        t.c(MInst::GprToXmm { sz, rd: xr, rn: gr }, format!("{m} {}, {}", xn(xr), rn(gr, sz)));
    }
    for (sz, gr, xr) in [(L, rax, x(0)), (L, r14, x(10)), (Q, rdx, x(8)), (Q, r15, x(1))] {
        let m = if sz == L { "movd" } else { "movq" };
        t.c(MInst::XmmToGpr { sz, rd: gr, rn: xr }, format!("{m} {}, {}", rn(gr, sz), xn(xr)));
    }
    for (sz, a, b_) in [(FSz::S, x(0), x(1)), (FSz::S, x(13), x(4)), (FSz::D, x(9), x(2)), (FSz::D, x(3), x(3))] {
        t.c(MInst::FCmp { sz, rn: a, rm: b_ }, format!("{} {}, {}", if sz == FSz::S { "ucomiss" } else { "ucomisd" }, xn(a), xn(b_)));
    }
    for (isz, fsz, rd, rn_) in [(L, FSz::S, x(0), rax), (Q, FSz::D, x(9), r8), (Q, FSz::S, x(1), rdi), (L, FSz::D, x(2), rcx), (L, FSz::S, x(14), r13)] {
        let (dn, cvt) = (xn(rd), if fsz == FSz::S { "cvtsi2ss" } else { "cvtsi2sd" });
        t.c(MInst::IntToF { isz, fsz, rd, rn: rn_ }, format!("xorps {dn}, {dn}; {cvt} {dn}, {}", rn(rn_, isz)));
    }
    for (abs, sz, rd, rn_) in [
        (false, FSz::D, x(0), x(0)), (false, FSz::D, x(8), x(2)), (false, FSz::S, x(3), x(3)), (false, FSz::S, x(1), x(9)),
        (true, FSz::D, x(4), x(4)), (true, FSz::D, x(5), x(13)), (true, FSz::S, x(10), x(10)), (true, FSz::S, x(0), x(1)),
    ] {
        let sh = match (abs, sz) { (false, FSz::D) => "psllq xmm15, 63", (false, _) => "pslld xmm15, 31", (true, FSz::D) => "psrlq xmm15, 1", (true, _) => "psrld xmm15, 1" };
        let op = if abs { "andps" } else { "xorps" };
        let mv = if rd == rn_ { String::new() } else { format!("movaps {}, {}; ", xn(rd), xn(rn_)) };
        t.c(MInst::FNegAbs { abs, sz, rd, rn: rn_ }, format!("pcmpeqd xmm15, xmm15; {sh}; {mv}{op} {}, xmm15", xn(rd)));
    }
    for (sz, rd, rn_, rm) in [(FSz::D, x(0), x(1), x(2)), (FSz::S, x(9), x(3), x(12)), (FSz::D, x(4), x(10), x(10))] {
        let sh = if sz == FSz::D { "psllq xmm15, 63" } else { "pslld xmm15, 31" };
        let (dn, nn, mn) = (xn(rd), xn(rn_), xn(rm));
        t.c(MInst::FCopysign { sz, rd, rn: rn_, rm }, format!("pcmpeqd xmm15, xmm15; {sh}; movaps {dn}, xmm15; andps {dn}, {mn}; andnps xmm15, {nn}; orps {dn}, xmm15"));
    }

    // Atomics, fences, indirect call, trap
    for (sz, mem, rnew, mtxt) in [
        (Q, mb(rdi, 0), rcx, "[rdi]"), (Q, mx(r12, rbx, 3, 8), r9, "[r12 + rbx*8 + 8]"),
        (L, mb(rsi, 4), r8, "[rsi + 4]"), (L, mb(rsp, 0), rdx, "[rsp]"),
        (B, mb(rcx, 0), rsi, "[rcx]"), (B, mb(r12, 0), rdx, "[r12]"), (B, mb(r13, 1), rdi, "[r13 + 1]"),
    ] {
        t.c(MInst::LockCmpxchg { sz, mem, rnew }, format!("lock cmpxchg {} {mtxt}, {}", ptr(sz), rn(rnew, sz)));
    }
    for (k, &(sz, sub)) in [(Q, false), (Q, true), (L, false), (L, true), (B, false), (B, true)].iter().enumerate() {
        let ((rd, rs), (mem, text)) = ((gp(k), gp(k + 5)), ams[(7 * k + 1) % ams.len()]);
        let neg = if sub { "neg r11; " } else { "" };
        t.c(MInst::LockXadd { sz, sub, rd, rs, mem }, format!("mov r11, {}; {neg}lock xadd {} {text}, {}; mov {}, r11", q(rs), ptr(sz), rn(g(11), sz), q(rd)));
    }
    for (k, &sz) in [Q, L, W, B, Q, L, W, B].iter().enumerate() {
        let ((rd, rs), (mem, text)) = ((gp(k + 2), gp(2 * k)), ams[(5 * k + 2) % ams.len()]);
        t.c(MInst::Xchg { sz, rd, rs, mem }, format!("mov r11, {}; xchg {} {text}, {}; mov {}, r11", q(rs), ptr(sz), rn(g(11), sz), q(rd)));
    }
    let rmw_ops = [RmwOp::And, RmwOp::Nand, RmwOp::Or, RmwOp::Xor, RmwOp::Smin, RmwOp::Smax, RmwOp::Umin, RmwOp::Umax];
    let rmw_mems = [(mb(rdi, 0), "[rdi]"), (mb(rsi, 8), "[rsi + 8]"), (mb(r12, 0), "[r12]"), (mb(r13, 0), "[r13]"), (mx(rbx, rcx, 2, 0), "[rbx + rcx*4]"), (mb(r9, -4), "[r9 - 4]")];
    for (i, &sz) in [Q, L, B].iter().enumerate() {
        for (k, &op) in rmw_ops.iter().enumerate() {
            let rs = [rcx, rdx, rbx, rsi, rdi, r8, r12, r15][(k + 3 * i) % 8];
            let (mem, text) = rmw_mems[(k + i) % 6];
            let osz = if sz == Q { Q } else { L };
            let (t11, ts, o11, os) = (rn(g(11), sz), rn(rs, sz), rn(g(11), osz), rn(rs, osz));
            let load = match sz { B => format!("movzx eax, byte ptr {text}"), L => format!("mov eax, dword ptr {text}"), _ => format!("mov rax, qword ptr {text}") };
            let body = match op {
                RmwOp::And => format!("and {o11}, {os}"), RmwOp::Nand => format!("and {o11}, {os}; not {o11}"),
                RmwOp::Or => format!("or {o11}, {os}"), RmwOp::Xor => format!("xor {o11}, {os}"),
                RmwOp::Smin => format!("cmp {t11}, {ts}; cmovg {o11}, {os}"), RmwOp::Smax => format!("cmp {t11}, {ts}; cmovl {o11}, {os}"),
                RmwOp::Umin => format!("cmp {t11}, {ts}; cmova {o11}, {os}"), RmwOp::Umax => format!("cmp {t11}, {ts}; cmovb {o11}, {os}"),
            };
            t.c(MInst::AtomicRmwLoop { op, sz, mem, rs }, format!("{load}; L@top:; mov r11, rax; {body}; lock cmpxchg {} {text}, {t11}; jne L@top", ptr(sz)));
        }
    }
    for (fk, asm) in [(FenceKind::SeqCst, "lock or qword ptr [rsp], 0"), (FenceKind::Mfence, "mfence"), (FenceKind::Lfence, "lfence"), (FenceKind::Sfence, "sfence")] {
        t.c(MInst::Fence(fk), asm);
    }
    for r in [rax, r10, rbx, r13] { t.c(MInst::CallInd { rn: r, info: 0 }, format!("call {}", q(r))); }
    for code in [0, 7] { t.c(MInst::Trap { code, after_noreturn: false }, "ud2"); }

    // FMinMax / FToInt / U64ToF
    for (k, &(max, sz)) in [(false, FSz::S), (true, FSz::S), (false, FSz::D), (true, FSz::D)].iter().enumerate() {
        for (rd, ra, rb) in [(x(0), x(1), x(2)), (x(9), x(3), x(12)), (x(4), x(10), x(k as u8))] {
            let (dn, a, b_) = (xn(rd), xn(ra), xn(rb));
            let (cmp, op, sub) = if sz == FSz::S { ("ucomiss", if max { "maxss" } else { "minss" }, "subss") } else { ("ucomisd", if max { "maxsd" } else { "minsd" }, "subsd") };
            let join = if max { "andps" } else { "orps" };
            for any_zero in [false, true] {
                let ord = if any_zero { format!("movaps {dn}, {a}; {op} {dn}, {b_}") } else { format!("movaps xmm15, {b_}; {op} xmm15, {a}; movaps {dn}, {a}; {op} {dn}, {b_}; {join} {dn}, xmm15") };
                t.c(MInst::FMinMax { max, any_zero, sz, rd, rn: ra, rm: rb }, format!("{cmp} {a}, {b_}; jp L@nan; {ord}; jmp L@done; L@nan:; {cmp} {b_}, {b_}; movaps {dn}, {b_}; jnp L@done; xorps xmm15, xmm15; movaps {dn}, {a}; {sub} {dn}, xmm15; L@done:"));
            }
        }
    }
    for (k, &fsz) in [FSz::S, FSz::D, FSz::S, FSz::D].iter().enumerate() {
        let (cvt, ucomi) = if fsz == FSz::S { ("cvttss2si", "ucomiss") } else { ("cvttsd2si", "ucomisd") };
        let (rd, rnx) = ([rax, rdi, r9, rbx][k], [x(0), x(9), x(3), x(14)][k]);
        let (n, d64, d32) = (xn(rnx), q(rd), d(rd));
        for isz in [L, Q] {
            let maxv = if isz == Q { format!("movabs {d64}, 0x7fffffffffffffff") } else { format!("mov {d32}, 0x7fffffff") };
            t.c(MInst::FToInt { signed: true, isz, fsz, rd, rn: rnx }, format!("{cvt} {0}, {n}; cmp {0}, 1; jno L@done; {ucomi} {n}, {n}; jp L@nan; xorps xmm15, xmm15; {ucomi} {n}, xmm15; jbe L@done; {maxv}; jmp L@done; L@nan:; mov {d32}, 0; L@done:", rn(rd, isz)));
        }
        t.c(MInst::FToInt { signed: false, isz: L, fsz, rd, rn: rnx }, format!("{cvt} {d64}, {n}; mov r11d, {d32}; cmp r11, {d64}; je L@done; xorps xmm15, xmm15; {ucomi} {n}, xmm15; mov {d32}, 0; jbe L@done; mov {d32}, 0xffffffff; L@done:"));
        let bias = if fsz == FSz::S { format!("mov r11d, 0xdf000000; movd xmm15, r11d; addss xmm15, {n}; movd r11d, xmm15; test r11d, r11d") } else { format!("movabs r11, 0xc3e0000000000000; movq xmm15, r11; addsd xmm15, {n}; movq r11, xmm15; test r11, r11") };
        t.c(MInst::FToInt { signed: false, isz: Q, fsz, rd, rn: rnx }, format!("{cvt} {d64}, {n}; test {d64}, {d64}; jns L@done; {ucomi} {n}, {n}; jp L@zero; {bias}; js L@zero; {cvt} {d64}, xmm15; test {d64}, {d64}; js L@max; btc {d64}, 63; jmp L@done; L@max:; mov {d64}, -1; jmp L@done; L@zero:; mov {d32}, 0; L@done:"));
    }
    for (fsz, rd, rnr) in [(FSz::S, x(0), rax), (FSz::D, x(1), rdi), (FSz::D, x(9), r8), (FSz::S, x(13), rbx)] {
        let (cvt, add) = if fsz == FSz::S { ("cvtsi2ss", "addss") } else { ("cvtsi2sd", "addsd") };
        let (dn, n) = (xn(rd), q(rnr));
        t.c(MInst::U64ToF { fsz, rd, rn: rnr }, format!("xorps {dn}, {dn}; test {n}, {n}; js L@big; {cvt} {dn}, {n}; jmp L@done; L@big:; mov r11, {n}; shr r11, 1; jae L@even; or r11, 1; L@even:; {cvt} {dn}, r11; {add} {dn}, {dn}; L@done:"));
    }

    // MemInline
    let (cp, mv, set) = (MemKind::Copy, MemKind::Move, MemKind::Set);
    let offs = |len: u32, w: u32| -> Vec<u32> {
        let mut v: Vec<u32> = (0..len - (len % w)).step_by(w as usize).collect();
        if len % w != 0 { v.push(len - w); }
        v
    };
    let ea = |r: Reg, o: u32| if o == 0 { format!("[{}]", q(r)) } else { format!("[{} + {o}]", q(r)) };
    for (dst, src, len) in [
        (rdi, rsi, 1), (rdi, rsi, 2), (rdi, rsi, 3), (rax, rcx, 4), (rdi, rsi, 5), (rdx, r8, 7), (rdi, rsi, 8),
        (r12, r13, 12), (rdi, rsi, 16), (rbp, rsp, 17), (rbx, r9, 20), (rdi, rsi, 32), (r13, r12, 40), (rax, rcx, 151),
    ] {
        let w = if len >= 16 { 16 } else if len >= 8 { 8 } else if len >= 4 { 4 } else if len >= 2 { 2 } else { 1 };
        let asm = offs(len, w).into_iter().map(|o| match w {
            1 => format!("movzx r11d, byte ptr {}; mov byte ptr {}, r11b", ea(src, o), ea(dst, o)),
            2 => format!("movzx r11d, word ptr {}; mov word ptr {}, r11w", ea(src, o), ea(dst, o)),
            4 => format!("mov r11d, dword ptr {}; mov dword ptr {}, r11d", ea(src, o), ea(dst, o)),
            8 => format!("mov r11, qword ptr {}; mov qword ptr {}, r11", ea(src, o), ea(dst, o)),
            _ => format!("movups xmm15, xmmword ptr {}; movups xmmword ptr {}, xmm15", ea(src, o), ea(dst, o)),
        }).collect::<Vec<_>>().join("; ");
        t.c(MInst::MemInline { kind: cp, dst, src, len }, asm);
    }
    for (dst, src, len, asm) in [
        (rdx, rcx, 1, "movzx r11d, byte ptr [rcx]; mov byte ptr [rdx], r11b"),
        (rdx, rcx, 2, "movzx r11d, word ptr [rcx]; mov word ptr [rdx], r11w"),
        (rdx, rcx, 4, "mov r11d, dword ptr [rcx]; movd xmm15, dword ptr [rcx]; mov dword ptr [rdx], r11d; movd dword ptr [rdx], xmm15"),
        (rdi, rsi, 6, "mov r11d, dword ptr [rsi]; movd xmm15, dword ptr [rsi + 2]; mov dword ptr [rdi], r11d; movd dword ptr [rdi + 2], xmm15"),
        (r8, r13, 8, "mov r11, qword ptr [r13]; movq xmm15, qword ptr [r13]; mov qword ptr [r8], r11; movq qword ptr [r8], xmm15"),
        (rdi, rsi, 13, "mov r11, qword ptr [rsi]; movq xmm15, qword ptr [rsi + 5]; mov qword ptr [rdi], r11; movq qword ptr [rdi + 5], xmm15"),
        (r12, rax, 16, "movups xmm15, xmmword ptr [rax]; movups xmmword ptr [r12], xmm15"),
    ] {
        t.c(MInst::MemInline { kind: mv, dst, src, len }, asm);
    }
    for (dst, src, len) in [
        (rdi, rax, 1), (rdx, rsi, 1), (rdi, rax, 2), (rdi, rcx, 3), (r9, rdx, 4), (rdi, rax, 7), (r13, r8, 8),
        (rdi, rax, 15), (rdi, rax, 16), (r13, rcx, 17), (r12, r10, 24), (rbx, rsi, 48), (rdx, r9, 145),
    ] {
        let w = if len >= 16 { 16 } else if len >= 8 { 8 } else if len >= 4 { 4 } else if len >= 2 { 2 } else { 1 };
        let mut s = if w == 16 { format!("movq xmm15, {}; punpcklqdq xmm15, xmm15; ", q(src)) } else { String::new() };
        let sz = match w { 1 => B, 2 => W, 4 => L, _ => Q };
        s.push_str(&offs(len, w).into_iter().map(|o| {
            if w == 16 { format!("movups xmmword ptr {}, xmm15", ea(dst, o)) }
            else { format!("mov {} {}, {}", ptr(sz), ea(dst, o), rn(src, sz)) }
        }).collect::<Vec<_>>().join("; "));
        t.c(MInst::MemInline { kind: set, dst, src, len }, s);
    }

    // ImulMemImm / TestMem / VAluMem / Bt / LoadTable / DoubleShift
    for (sz, rd, mem, imm, mtxt) in [(L, rax, mb(rcx, 0), 100, "[rcx]"), (Q, r9, mx(r9, rcx, 3, 8), -7, "[r9 + rcx*8 + 8]"), (Q, rdx, mb(r12, 0), 1000, "[r12]"), (L, r8, mb(rsp, 16), -70000, "[rsp + 16]")] {
        t.c(MInst::ImulMemImm { sz, rd, mem, imm }, format!("imul {}, {} {mtxt}, {imm}", rn(rd, sz), ptr(sz)));
    }
    for (sz, r, mem, mtxt) in [(B, rsi, mb(rdx, 0), "[rdx]"), (W, rcx, mb(r13, 0), "[r13]"), (L, r10, mx(rbx, rcx, 2, 0), "[rbx + rcx*4]"), (Q, rax, mb(rdi, 0x200), "[rdi + 0x200]")] {
        t.c(MInst::TestMem { sz, rn: r, mem }, format!("test {} {mtxt}, {}", ptr(sz), rn(r, sz)));
    }
    for (op, rd, rn_, mem, asm) in [
        (ADDSD, x(0), x(0), mb(rax, 0), "addsd xmm0, qword ptr [rax]"), (ADDSS, x(1), x(2), mb(rcx, 4), "movaps xmm1, xmm2; addss xmm1, dword ptr [rcx + 4]"),
        (PADDD, x(9), x(9), mx(r12, rdx, 2, 16), "paddd xmm9, xmmword ptr [r12 + rdx*4 + 16]"), (MULPS, x(3), x(13), mb(rsp, 32), "movaps xmm3, xmm13; mulps xmm3, xmmword ptr [rsp + 32]"),
        (UCOMISD, x(5), x(5), mb(r13, 0), "ucomisd xmm5, qword ptr [r13]"), (PSHUFB, x(14), x(14), mb(rbp, -0x90), "pshufb xmm14, xmmword ptr [rbp - 0x90]"),
        (DIVSD, x(8), x(6), mx(r13, r14, 3, 0), "movaps xmm8, xmm6; divsd xmm8, qword ptr [r13 + r14*8]"),
    ] { t.c(MInst::VAluMem { wide: false, op, rd, rn: rn_, mem }, asm); }
    for (r, bit, asm) in [(rcx, 12, "bt ecx, 12"), (r12, 30, "bt r12d, 30"), (r9, 44, "bt r9, 44")] { t.c(MInst::BtImm { rn: r, bit }, asm); }
    t.c(MInst::Bt { sz: L, rn: rcx, rm: r12 }, "bt ecx, r12d");
    t.c(MInst::Bt { sz: Q, rn: r9, rm: rcx }, "bt r9, rcx");
    t.c(MInst::LoadTable { op: LoadOp::U8, rd: rcx, idx: r9, start: 0, len: 0 }, "lea rcx, [rip]; movzx ecx, byte ptr [rcx + r9]");
    t.c(MInst::LoadTable { op: LoadOp::S32Q, rd: r9, idx: r9, start: 0, len: 0 }, "lea r11, [rip]; movsxd r9, dword ptr [r11 + 4*r9]");
    for (left, sz, rd, rn_, rm, amt, asm) in [
        (true, Q, rax, rax, r10, Some(1), "shld rax, r10, 1"), (false, L, r8, rdx, r9, Some(31), "mov r8d, edx; shrd r8d, r9d, 31"),
        (true, Q, r9, r9, rdi, None, "shld r9, rdi, cl"), (false, Q, rcx, rax, rdi, None, "mov r11, rax; shrd r11, rdi, cl; mov rcx, r11"),
        (true, Q, rsi, rdx, rsi, None, "mov r11, rdx; shld r11, rsi, cl; mov rsi, r11"), (true, W, rax, rcx, rdx, Some(5), "mov eax, ecx; shld ax, dx, 5"),
        (false, W, r8, r9, r10, Some(7), "mov r8d, r9d; shrd r8w, r10w, 7"), (true, W, r12, r12, r13, None, "shld r12w, r13w, cl"),
        (false, W, rcx, rax, rdi, None, "mov r11d, eax; shrd r11w, di, cl; mov rcx, r11"),
    ] { t.c(MInst::DoubleShift { left, sz, rd, rn: rn_, rm, amt }, asm); }

    // Alternate valid encodings (verified via llvm-objdump)
    for (rd, rn_, asm, bytes) in [(rax, rcx, "mov eax, ecx", &[0x8b, 0xc1][..]), (r8, r9, "mov r8d, r9d", &[0x45, 0x8b, 0xc1]), (rsi, r12, "mov esi, r12d", &[0x41, 0x8b, 0xf4]), (rdi, rdi, "mov edi, edi", &[0x8b, 0xff])] {
        t.alt(MInst::Ext { signed: false, from: L, to: Q, rd, rn: rn_ }, asm, bytes);
    }
    for (rd, rn_, lane, asm, bytes) in [(rax, x(1), 0, "pextrw eax, xmm1, 0", &[0x66, 0x0f, 0x3a, 0x15, 0xc8, 0x00][..]), (r9, x(10), 7, "pextrw r9d, xmm10, 7", &[0x66, 0x45, 0x0f, 0x3a, 0x15, 0xd1, 0x07]), (rsi, x(3), 3, "pextrw esi, xmm3, 3", &[0x66, 0x0f, 0x3a, 0x15, 0xde, 0x03])] {
        t.alt(MInst::VExtr { size: 1, rd, rn: rn_, lane }, asm, bytes);
    }
    t.alt(MInst::LockCmpxchg { sz: W, mem: mb(rdx, 0), rnew: rcx }, "lock cmpxchg word ptr [rdx], cx", &[0xf0, 0x66, 0x0f, 0xb1, 0x0a]);
    t.alt(MInst::LockCmpxchg { sz: W, mem: mb(r12, 2), rnew: r9 }, "lock cmpxchg word ptr [r12 + 2], r9w", &[0xf0, 0x66, 0x45, 0x0f, 0xb1, 0x4c, 0x24, 0x02]);
    t.c(MInst::LockXadd { sz: W, sub: false, rd: rax, rs: rcx, mem: mb(rdi, 0) }, "mov r11, rcx; .byte 0xf0, 0x66, 0x44, 0x0f, 0xc1, 0x1f; mov rax, r11");
    t.c(MInst::LockXadd { sz: W, sub: true, rd: rdx, rs: rsi, mem: mb(r8, 6) }, "mov r11, rsi; neg r11; .byte 0xf0, 0x66, 0x45, 0x0f, 0xc1, 0x58, 0x06; mov rdx, r11");
    for (op, mem, rs, asm) in [
        (RmwOp::And, mb(rdi, 0), rcx, "movzx eax, word ptr [rdi]; L@top:; mov r11, rax; and r11d, ecx; .byte 0xf0, 0x66, 0x44, 0x0f, 0xb1, 0x1f; jne L@top"),
        (RmwOp::Smax, mb(r12, 4), rsi, "movzx eax, word ptr [r12 + 4]; L@top:; mov r11, rax; cmp r11w, si; cmovl r11d, esi; .byte 0xf0, 0x66, 0x45, 0x0f, 0xb1, 0x5c, 0x24, 0x04; jne L@top"),
        (RmwOp::Nand, mb(rsi, 8), r8, "movzx eax, word ptr [rsi + 8]; L@top:; mov r11, rax; and r11d, r8d; not r11d; .byte 0xf0, 0x66, 0x44, 0x0f, 0xb1, 0x5e, 0x08; jne L@top"),
        (RmwOp::Umin, mb(rdx, 0), r9, "movzx eax, word ptr [rdx]; L@top:; mov r11, rax; cmp r11w, r9w; cmova r11d, r9d; .byte 0xf0, 0x66, 0x44, 0x0f, 0xb1, 0x1a; jne L@top"),
    ] { t.c(MInst::AtomicRmwLoop { op, sz: W, mem, rs }, asm); }
    t.0
}

#[test]
fn encodings_match_the_assembler() {
    check("main", &cases());
}

#[test]
fn memory_and_packed_forms_match_the_assembler() {
    let mut t = Table::default();
    let [rax, rcx, rbx, rbp, rdi, rsp, r8, r12, r13] = [0, 1, 3, 5, 7, 4, 8, 12, 13].map(g);
    let mems = [(mb(r12, 8), "[r12 + 8]"), (mb(rbp, -8), "[rbp - 8]"), (mx(rcx, r8, 2, 4), "[rcx + r8*4 + 4]")];
    for (op, name) in [(AluOp::Add, "add"), (AluOp::Or, "or"), (AluOp::Adc, "adc"), (AluOp::Sbb, "sbb"), (AluOp::And, "and"), (AluOp::Sub, "sub"), (AluOp::Xor, "xor")] {
        for sz in [Sz::B, Sz::W, Sz::L, Sz::Q] {
            let imms: &[i32] = if sz == Sz::B { &[0, 1, -1, 127, -128] } else { &[0, 1, -1, 127, 128, -128, -129, i32::MIN, i32::MAX] };
            let locks: &[bool] = if sz == Sz::W { &[false] } else { &[false, true] };
            for (k, &imm) in imms.iter().enumerate() {
                let (mem, mtext) = mems[k % mems.len()];
                for &locked in locks {
                    let lock = if locked { "lock " } else { "" };
                    let text = if imm == 1 && matches!(op, AluOp::Add | AluOp::Sub) {
                        format!("{lock}{} {} {mtext}", if op == AluOp::Add { "inc" } else { "dec" }, ptr(sz))
                    } else {
                        format!("{lock}{name} {} {mtext}, {imm}", ptr(sz))
                    };
                    t.c(MInst::AluMemImm { sz, op, mem, imm, locked }, &text);
                }
            }
        }
    }
    t.alt(MInst::AluMemImm { sz: Sz::W, op: AluOp::Xor, mem: mb(rbp, 2), imm: -3, locked: true }, "lock xor word ptr [rbp + 2], -3", &[0xf0, 0x66, 0x83, 0x75, 0x02, 0xfd]);
    for (op, name) in [(AluOp::Add, "add"), (AluOp::And, "and"), (AluOp::Sub, "sub"), (AluOp::Or, "or")] {
        for sz in [Sz::B, Sz::W, Sz::L, Sz::Q] {
            for rs in [rax, rsp, rdi, r8, r12] {
                t.c(MInst::AluMemReg { sz, op, mem: mb(r12, 8), rs }, format!("{name} {} [r12 + 8], {}", ptr(sz), rn(rs, sz)));
            }
        }
    }
    for (sz, mem, mtext, name) in [(FSz::D, mb(r12, 8), "[r12 + 8]", "ucomisd"), (FSz::S, mx(rbx, r13, 3, -4), "[rbx + r13*8 - 4]", "ucomiss"), (FSz::D, mb(rbp, 0), "[rbp]", "ucomisd")] {
        for r in [x(1), x(5), x(0)] { t.c(MInst::FCmpMem { sz, rn: r, mem }, format!("{name} {}, {mtext}", xn(r))); }
    }
    for rd in [rax, rdi, r8, r12, r13] {
        for disp in [0, 40, -8, i32::MIN, i32::MAX] {
            t.c(MInst::LoadFs { rd, disp }, format!("mov {}, qword ptr fs:[{disp}]", q(rd)));
        }
    }
    check("memory-and-packed", &t.0);
}

#[test]
fn vex_encoder_primitives_match_clang() {
    let mut cases = Vec::new();
    let mut push = |asm: &str, f: &dyn Fn(&mut Vec<u8>)| { let mut buf = Vec::new(); f(&mut buf); cases.push((buf, asm.to_string())); };
    push("vzeroupper", &|c| enc::vzeroupper(c));
    for (asm, map, pp, w, l, opc, r, v, m) in [
        ("vaddps ymm0, ymm1, ymm2", VexMap::Of, VexPp::None, false, true, 0x58, 0, 1, 2), ("vaddps ymm8, ymm1, ymm2", VexMap::Of, VexPp::None, false, true, 0x58, 8, 1, 2),
        ("vaddps ymm0, ymm9, ymm2", VexMap::Of, VexPp::None, false, true, 0x58, 0, 9, 2), ("vaddps ymm8, ymm9, ymm10", VexMap::Of, VexPp::None, false, true, 0x58, 8, 9, 10),
        ("vaddpd ymm12, ymm13, ymm14", VexMap::Of, VexPp::P66, false, true, 0x58, 12, 13, 14), ("vpaddd ymm11, ymm12, ymm13", VexMap::Of, VexPp::P66, false, true, 0xFE, 11, 12, 13),
        ("vpmulld ymm8, ymm9, ymm10", VexMap::Of38, VexPp::P66, false, true, 0x40, 8, 9, 10), ("vpshufb ymm0, ymm1, ymm2", VexMap::Of38, VexPp::P66, false, true, 0x00, 0, 1, 2),
        ("vmovq rax, xmm0", VexMap::Of, VexPp::P66, true, false, 0x7E, 0, 0, 0), ("vmovq r8, xmm10", VexMap::Of, VexPp::P66, true, false, 0x7E, 10, 0, 8),
        ("vmovq xmm11, r12", VexMap::Of, VexPp::P66, true, false, 0x6E, 11, 0, 12), ("vfmadd213pd ymm8, ymm9, ymm10", VexMap::Of38, VexPp::P66, true, true, 0xA8, 8, 9, 10),
    ] { push(asm, &move |c| enc::vex_rr(c, map, pp, w, l, opc, r, v, m)); }
    push("vpinsrq xmm8, xmm9, r13, 1", &|c| { enc::vex_rr(c, VexMap::Of3a, VexPp::P66, true, false, 0x22, 8, 9, 13); enc::imm8(c, 1); });
    push("vpextrq r14, xmm9, 1", &|c| { enc::vex_rr(c, VexMap::Of3a, VexPp::P66, true, false, 0x16, 9, 0, 14); enc::imm8(c, 1); });
    for (asm, opc, r, v, m, is4) in [("vblendvps ymm0, ymm1, ymm2, ymm3", 0x4Au8, 0, 1, 2, 3), ("vblendvps ymm8, ymm9, ymm10, ymm11", 0x4A, 8, 9, 10, 11), ("vblendvpd ymm12, ymm13, ymm14, ymm15", 0x4B, 12, 13, 14, 15), ("vpblendvb ymm8, ymm9, ymm10, ymm14", 0x4C, 8, 9, 10, 14)] {
        push(asm, &move |c| enc::vex_rr_is4(c, VexMap::Of3a, VexPp::P66, false, true, opc, r, v, m, is4));
    }
    for (reg, pfx) in [(0u8, [0xC5u8, 0xFC]), (8, [0xC5, 0x7C])] {
        push(&format!("vmovups ymm{reg}, ymmword ptr [rip]"), &move |c| { assert_eq!(enc::vex_rm(c, VexMap::Of, VexPp::None, false, true, 0x10, reg, 0, Mem::rip()), 4); assert_eq!(&c[..2], &pfx); });
    }
    for (asm, pp, opc, r, mem) in [
        ("vmovups ymm8, ymmword ptr [r12]", VexPp::None, 0x10, 8, Mem::base(12, 0)), ("vmovups ymmword ptr [r13], ymm9", VexPp::None, 0x11, 9, Mem::base(13, 0)),
        ("vmovdqu ymm8, ymmword ptr [rsp + 32]", VexPp::PF3, 0x6F, 8, Mem::base(4, 32)), ("vmovdqu ymmword ptr [rbp - 64], ymm10", VexPp::PF3, 0x7F, 10, Mem::base(5, -64)),
        ("vmovups ymm11, ymmword ptr [r12 + r13*8 + 0x100]", VexPp::None, 0x10, 11, Mem { base: 12, index: 13, shift: 3, disp: 0x100 }),
        ("vmovups ymm0, ymmword ptr [rax + r8*4 - 16]", VexPp::None, 0x10, 0, Mem { base: 0, index: 8, shift: 2, disp: -16 }),
    ] { push(asm, &move |c| { enc::vex_rm(c, VexMap::Of, pp, false, true, opc, r, 0, mem); }); }
    check_bytes("vex-primitives", &cases);
}

#[test]
fn avx_vex_and_fma3_encodings_match_clang() {
    let [rax, rcx, rdx, r8, r10, r12, r13] = [0, 1, 2, 8, 10, 12, 13].map(g);
    let xm = |k: usize| x((k % 15) as u8);
    let ams = amodes();
    let mut cases = Vec::new();
    let mut push = |mi: MInst, avx2: bool, ymm: bool, asm: String| cases.push((encode_inst_avx(&mi, false, avx2, ymm).unwrap(), asm));

    for (k, &(mem, text)) in ams.iter().enumerate() {
        let (r, s, m) = (xm(k), xm(k + 7), xm(k + 5));
        push(MInst::Load { op: LoadOp::V256, rd: r, mem }, true, true, format!("vmovups {}, ymmword ptr {text}", yn(r)));
        push(MInst::Store { op: StoreOp::V256, rs: s, mem }, true, true, format!("vmovups ymmword ptr {text}, {}", yn(s)));
        push(MInst::VexBroadcastMem { op: sse::BROADCASTSS, wide: false, rd: r, mem }, false, false, format!("vbroadcastss {}, dword ptr {text}", xn(r)));
        push(MInst::VexBroadcastMem { op: sse::BROADCASTSS, wide: true, rd: r, mem }, false, true, format!("vbroadcastss {}, dword ptr {text}", yn(r)));
        push(MInst::VexBroadcastMem { op: sse::BROADCASTSD, wide: true, rd: r, mem }, false, true, format!("vbroadcastsd {}, qword ptr {text}", yn(r)));
        push(MInst::VexBroadcastMem { op: sse::BROADCASTF128, wide: true, rd: r, mem }, false, true, format!("vbroadcastf128 {}, xmmword ptr {text}", yn(r)));
        for (pd, wide, suf, kw) in [(false, false, "ps", "xmmword"), (true, false, "pd", "xmmword"), (false, true, "ps", "ymmword"), (true, true, "pd", "ymmword")] {
            let (rn_, mn) = if wide { (yn(r), yn(m)) } else { (xn(r), xn(m)) };
            push(MInst::VexMaskLoad { pd, wide, rd: r, mask: m, mem }, false, wide, format!("vmaskmov{suf} {rn_}, {mn}, {kw} ptr {text}"));
            push(MInst::VexMaskStore { pd, wide, rs: r, mask: m, mem }, false, wide, format!("vmaskmov{suf} {kw} ptr {text}, {mn}, {rn_}"));
        }
    }
    for (op, name) in [(FmaOp::Fmadd, "vfmadd"), (FmaOp::Fmsub, "vfmsub"), (FmaOp::Fnmadd, "vfnmadd"), (FmaOp::Fnmsub, "vfnmsub"), (FmaOp::Fmaddsub, "vfmaddsub"), (FmaOp::Fmsubadd, "vfmsubadd")] {
        for (kind, suf, wide, scalar) in [(FmaKind::Ss, "ss", false, true), (FmaKind::Sd, "sd", false, true), (FmaKind::Ps128, "ps", false, false), (FmaKind::Pd128, "pd", false, false), (FmaKind::Ps256, "ps", true, false), (FmaKind::Pd256, "pd", true, false)] {
            if scalar && matches!(op, FmaOp::Fmaddsub | FmaOp::Fmsubadd) { continue; }
            let rn_ = |r: Reg| if wide { yn(r) } else { xn(r) };
            for (d_, a, b_, c) in [(x(0), x(1), x(2), x(0)), (x(8), x(9), x(10), x(8)), (x(1), x(2), x(1), x(3)), (x(11), x(12), x(11), x(13)), (x(4), x(4), x(5), x(6)), (x(14), x(14), x(8), x(9)), (x(0), x(1), x(2), x(3)), (x(8), x(9), x(10), x(11))] {
                let asm = if d_ == c { format!("{name}231{suf} {}, {}, {}", rn_(d_), rn_(a), rn_(b_)) }
                    else if d_ == b_ { format!("{name}213{suf} {}, {}, {}", rn_(d_), rn_(a), rn_(c)) }
                    else if d_ == a { format!("{name}132{suf} {}, {}, {}", rn_(d_), rn_(c), rn_(b_)) }
                    else { format!("vmovaps {}, {}; {name}231{suf} {}, {}, {}", rn_(d_), rn_(c), rn_(d_), rn_(a), rn_(b_)) };
                push(MInst::Fma { op, kind, rd: d_, ra: a, rb: b_, rc: c }, false, wide, asm);
            }
        }
    }
    for (mi, avx2, ymm, asm) in [
        (MInst::VMov { rd: x(8), rn: x(9) }, false, true, "vmovaps ymm8, ymm9"), (MInst::VMov { rd: x(0), rn: x(1) }, false, true, "vmovaps ymm0, ymm1"),
        (MInst::VMov { rd: x(8), rn: x(9) }, false, false, "vmovaps xmm8, xmm9"), (MInst::FMov { rd: x(8), rn: x(9) }, false, true, "vmovaps xmm8, xmm9"),
        (MInst::VConst256 { rd: x(8), bits: [0; 4] }, false, true, "vxorps xmm8, xmm8, xmm8"),
        (MInst::VConst256 { rd: x(9), bits: [u64::MAX; 4] }, true, true, "vpcmpeqd ymm9, ymm9, ymm9"),
        (MInst::VConst256 { rd: x(10), bits: [1, 2, 3, 4] }, false, true, "vmovups ymm10, ymmword ptr [rip]"),
        (MInst::VConcat { rd: x(8), lo: x(9), hi: x(10) }, false, true, "vinsertf128 ymm8, ymm9, xmm10, 1"),
        (MInst::VConcat { rd: x(8), lo: x(9), hi: x(10) }, true, true, "vinserti128 ymm8, ymm9, xmm10, 1"),
        (MInst::VHalfHi { rd: x(10), rn: x(8) }, false, true, "vextractf128 xmm10, ymm8, 1"),
        (MInst::VHalfHi { rd: x(10), rn: x(8) }, true, true, "vextracti128 xmm10, ymm8, 1"),
    ] { push(mi, avx2, ymm, asm.into()); }
    for (k, &(op, m, avx2, rm_xmm)) in [
        (sse::ADDPS, "vaddps", false, false), (sse::ADDPD, "vaddpd", false, false), (sse::SUBPS, "vsubps", false, false), (sse::SUBPD, "vsubpd", false, false),
        (sse::MULPS, "vmulps", false, false), (sse::MULPD, "vmulpd", false, false), (sse::DIVPS, "vdivps", false, false), (sse::DIVPD, "vdivpd", false, false),
        (sse::MINPS, "vminps", false, false), (sse::MINPD, "vminpd", false, false), (sse::MAXPS, "vmaxps", false, false), (sse::MAXPD, "vmaxpd", false, false),
        (sse::HADDPS, "vhaddps", false, false), (sse::HADDPD, "vhaddpd", false, false), (sse::HSUBPS, "vhsubps", false, false), (sse::HSUBPD, "vhsubpd", false, false),
        (sse::ADDSUBPS, "vaddsubps", false, false), (sse::ADDSUBPD, "vaddsubpd", false, false), (sse::XORPS, "vxorps", false, false),
        (sse::UNPCKLPS, "vunpcklps", false, false), (sse::UNPCKHPS, "vunpckhps", false, false), (sse::UNPCKLPD, "vunpcklpd", false, false), (sse::UNPCKHPD, "vunpckhpd", false, false),
        (sse::PERMILPS_VAR, "vpermilps", false, false), (sse::PERMILPD_VAR, "vpermilpd", false, false),
        (sse::PADDD, "vpaddd", true, false), (sse::PMULLD, "vpmulld", true, false), (sse::PADDSB, "vpaddsb", true, false), (sse::PADDSW, "vpaddsw", true, false),
        (sse::PADDUSB, "vpaddusb", true, false), (sse::PADDUSW, "vpaddusw", true, false), (sse::PSUBSB, "vpsubsb", true, false), (sse::PSUBSW, "vpsubsw", true, false),
        (sse::PSUBUSB, "vpsubusb", true, false), (sse::PSUBUSW, "vpsubusw", true, false), (sse::PAVGB, "vpavgb", true, false), (sse::PAVGW, "vpavgw", true, false),
        (sse::PSIGNB, "vpsignb", true, false), (sse::PSIGNW, "vpsignw", true, false), (sse::PSIGND, "vpsignd", true, false), (sse::PMULHW, "vpmulhw", true, false),
        (sse::PMULHUW, "vpmulhuw", true, false), (sse::PMULHRSW, "vpmulhrsw", true, false), (sse::PMULUDQ, "vpmuludq", true, false), (sse::PMULDQ, "vpmuldq", true, false),
        (sse::PMADDWD, "vpmaddwd", true, false), (sse::PMADDUBSW, "vpmaddubsw", true, false), (sse::PSADBW, "vpsadbw", true, false),
        (sse::PHADDW, "vphaddw", true, false), (sse::PHADDD, "vphaddd", true, false), (sse::PHADDSW, "vphaddsw", true, false),
        (sse::PHSUBW, "vphsubw", true, false), (sse::PHSUBD, "vphsubd", true, false), (sse::PHSUBSW, "vphsubsw", true, false),
        (sse::VPSLLVD, "vpsllvd", true, false), (sse::VPSLLVQ, "vpsllvq", true, false), (sse::VPSRLVD, "vpsrlvd", true, false), (sse::VPSRLVQ, "vpsrlvq", true, false),
        (sse::VPSRAVD, "vpsravd", true, false), (sse::PSHUFB, "vpshufb", true, false), (sse::PACKSSWB, "vpacksswb", true, false), (sse::PACKSSDW, "vpackssdw", true, false),
        (sse::PACKUSWB, "vpackuswb", true, false), (sse::PACKUSDW, "vpackusdw", true, false), (sse::PUNPCKLBW, "vpunpcklbw", true, false), (sse::PUNPCKLWD, "vpunpcklwd", true, false),
        (sse::PUNPCKLDQ, "vpunpckldq", true, false), (sse::PUNPCKLQDQ, "vpunpcklqdq", true, false), (sse::PUNPCKHBW, "vpunpckhbw", true, false), (sse::PUNPCKHWD, "vpunpckhwd", true, false),
        (sse::PUNPCKHDQ, "vpunpckhdq", true, false), (sse::PUNPCKHQDQ, "vpunpckhqdq", true, false), (sse::VPERMD, "vpermd", true, false), (sse::VPERMPS, "vpermps", true, false),
        (sse::PSLLD, "vpslld", true, true), (sse::PSRLQ, "vpsrlq", true, true), (sse::PSRAW, "vpsraw", true, true),
    ].iter().enumerate() {
        for (a, b_, c) in if !avx2 { &[(0, 1, 2), (8, 9, 10)][..] } else if k % 2 == 0 { &[(8, 9, 10)] } else { &[(1, 2, 3)] } {
            let rc = if rm_xmm { format!("xmm{c}") } else { format!("ymm{c}") };
            push(MInst::VAlu { comm: false, wide: true, op, rd: x(*a), rn: x(*b_), rm: x(*c) }, avx2, true, format!("{m} ymm{a}, ymm{b_}, {rc}"));
        }
    }
    push(MInst::VAlu { comm: false, wide: true, op: sse::VPERMPS, rd: x(0), rn: x(1), rm: x(2) }, true, true, "vpermps ymm0, ymm1, ymm2".into());
    for (op, m, avx2, imm, rm_xmm) in [
        (sse::DPPS, "vdpps", false, 0xF1u8, false), (sse::BLENDPS, "vblendps", false, 0x55, false), (sse::BLENDPD, "vblendpd", false, 0x0A, false),
        (sse::SHUFPS, "vshufps", false, 0xE4, false), (sse::SHUFPD, "vshufpd", false, 0x05, false), (sse::PERM2F128, "vperm2f128", false, 0x21, false),
        (sse::PALIGNR, "vpalignr", true, 5, false), (sse::PBLENDW, "vpblendw", true, 0xAA, false), (sse::VPBLENDD, "vpblendd", true, 0x55, false),
        (sse::VPERM2I128, "vperm2i128", true, 0x31, false), (sse::MPSADBW, "vmpsadbw", true, 0x15, false),
        (sse::VINSERTI128, "vinserti128", true, 0, true), (sse::VINSERTI128, "vinserti128", true, 1, true),
    ] {
        for (a, b_, c) in if !avx2 { &[(0, 1, 2), (8, 9, 10)][..] } else { &[(8, 9, 10)] } {
            push(MInst::VAluImm { wide: true, op, rd: x(*a), rn: x(*b_), rm: x(*c), imm }, avx2, true, format!("{m} ymm{a}, ymm{b_}, {}{c}, {imm}", if rm_xmm { "xmm" } else { "ymm" }));
        }
    }
    for (rd, rn_, rm, imm) in [(1, 2, 3, 0x00u8), (8, 9, 10, 0x01), (0, 14, 7, 0x10), (13, 4, 12, 0x11)] {
        push(MInst::VAluImm { wide: true, op: sse::PCLMULQDQ, rd: x(rd), rn: x(rn_), rm: x(rm), imm }, true, true, format!("vpclmulqdq ymm{rd}, ymm{rn_}, ymm{rm}, {imm}"));
    }
    for imm in 0..32u8 {
        let (rd, rn_, rm) = (x(imm % 15), x(8 + (imm % 7)), x(imm % 8));
        push(MInst::VAluImm { wide: true, op: sse::CMPPS, rd, rn: rn_, rm, imm }, false, true, format!("vcmpps {}, {}, {}, {imm}", yn(rd), yn(rn_), yn(rm)));
        push(MInst::VAluImm { wide: true, op: sse::CMPPD, rd, rn: rn_, rm, imm }, false, true, format!("vcmppd {}, {}, {}, {imm}", yn(rd), yn(rn_), yn(rm)));
    }
    for (wide, op, m, rd, rn_, rm, imm) in [
        (true, sse::CMPPS, "vcmpps", 8, 9, 10, 1u8), (true, sse::CMPPD, "vcmppd", 11, 12, 13, 29),
        (false, sse::CMPPS, "vcmpps", 8, 9, 10, 17), (false, sse::CMPPD, "vcmppd", 8, 9, 10, 29),
        (false, sse::CMPSS, "vcmpss", 8, 9, 10, 24), (false, sse::CMPSD, "vcmpsd", 8, 9, 10, 31),
    ] {
        let p = if wide { "ymm" } else { "xmm" };
        push(MInst::VAluImm { wide, op, rd: x(rd), rn: x(rn_), rm: x(rm), imm }, false, wide, format!("{m} {p}{rd}, {p}{rn_}, {p}{rm}, {imm}"));
    }
    for (k, &(op, m, avx2, dst_y, src_y)) in [
        (sse::SQRTPS, "vsqrtps", false, true, true), (sse::SQRTPD, "vsqrtpd", false, true, true), (sse::RCPPS, "vrcpps", false, true, true), (sse::RSQRTPS, "vrsqrtps", false, true, true),
        (sse::MOVSLDUP, "vmovsldup", false, true, true), (sse::MOVSHDUP, "vmovshdup", false, true, true), (sse::MOVDDUP, "vmovddup", false, true, true),
        (sse::CVTDQ2PS, "vcvtdq2ps", false, true, true), (sse::CVTPS2DQ, "vcvtps2dq", false, true, true), (sse::CVTTPS2DQ, "vcvttps2dq", false, true, true),
        (sse::CVTDQ2PD, "vcvtdq2pd", false, true, false), (sse::CVTPS2PD, "vcvtps2pd", false, true, false),
        (sse::CVTPD2DQ, "vcvtpd2dq", false, false, true), (sse::CVTTPD2DQ, "vcvttpd2dq", false, false, true), (sse::CVTPD2PS, "vcvtpd2ps", false, false, true),
        (sse::BROADCASTSS, "vbroadcastss", true, true, false), (sse::BROADCASTSD, "vbroadcastsd", true, true, false),
        (sse::PABSB, "vpabsb", true, true, true), (sse::PABSW, "vpabsw", true, true, true), (sse::PABSD, "vpabsd", true, true, true),
        (sse::VPBROADCASTB, "vpbroadcastb", true, true, false), (sse::VPBROADCASTW, "vpbroadcastw", true, true, false), (sse::VPBROADCASTD, "vpbroadcastd", true, true, false), (sse::VPBROADCASTQ, "vpbroadcastq", true, true, false),
        (sse::PMOVSXBW, "vpmovsxbw", true, true, false), (sse::PMOVSXBD, "vpmovsxbd", true, true, false), (sse::PMOVSXBQ, "vpmovsxbq", true, true, false),
        (sse::PMOVSXWD, "vpmovsxwd", true, true, false), (sse::PMOVSXWQ, "vpmovsxwq", true, true, false), (sse::PMOVSXDQ, "vpmovsxdq", true, true, false),
        (sse::PMOVZXBW, "vpmovzxbw", true, true, false), (sse::PMOVZXBD, "vpmovzxbd", true, true, false), (sse::PMOVZXBQ, "vpmovzxbq", true, true, false),
        (sse::PMOVZXWD, "vpmovzxwd", true, true, false), (sse::PMOVZXWQ, "vpmovzxwq", true, true, false), (sse::PMOVZXDQ, "vpmovzxdq", true, true, false),
    ].iter().enumerate() {
        let (dp, sp) = (if dst_y { "ymm" } else { "xmm" }, if src_y { "ymm" } else { "xmm" });
        for (a, b_) in if !avx2 { &[(0, 1), (12, 13)][..] } else if k % 2 == 0 { &[(8, 9)] } else { &[(1, 2)] } {
            push(MInst::VUn { wide: true, op, rd: x(*a), rn: x(*b_) }, avx2, true, format!("{m} {dp}{a}, {sp}{b_}"));
        }
    }
    for (op, m, avx2, imm) in [
        (sse::ROUNDPS, "vroundps", false, 9u8), (sse::ROUNDPD, "vroundpd", false, 10), (sse::PERMILPS_IMM, "vpermilps", false, 0x1B), (sse::PERMILPD_IMM, "vpermilpd", false, 0x05),
        (sse::PSHUFD, "vpshufd", true, 0xB1), (sse::PSHUFHW, "vpshufhw", true, 0x4E), (sse::PSHUFLW, "vpshuflw", true, 0x1B), (sse::VPERMQ, "vpermq", true, 0xD8),
    ] {
        for (a, b_) in if !avx2 { &[(0, 1), (10, 11)][..] } else { &[(8, 9)] } {
            push(MInst::VUnImm { wide: true, op, rd: x(*a), rn: x(*b_), imm }, avx2, true, format!("{m} ymm{a}, ymm{b_}, {imm}"));
        }
    }
    for (op, ext, m, amt) in [(sse::PSHIFTW, 6u8, "vpsllw", 3u8), (sse::PSHIFTD, 2, "vpsrld", 7), (sse::PSHIFTD, 4, "vpsrad", 5), (sse::PSHIFTQ, 6, "vpsllq", 11), (sse::PSHIFTQ, 7, "vpslldq", 4), (sse::PSHIFTQ, 3, "vpsrldq", 6)] {
        push(MInst::VShiftImm { wide: true, op, ext, rd: x(8), rn: x(9), amt }, true, true, format!("{m} ymm8, ymm9, {amt}"));
    }
    for (op, m, avx2, wide, a, b_, c, k) in [
        (sse::VPBLENDVB, "vpblendvb", true, true, 8, 9, 10, 11),
        (sse::BLENDVPS, "vblendvps", false, false, 0, 1, 2, 3), (sse::BLENDVPS, "vblendvps", false, false, 8, 9, 10, 11), (sse::BLENDVPD, "vblendvpd", false, false, 8, 9, 10, 14),
        (sse::BLENDVPS, "vblendvps", false, true, 0, 1, 2, 3), (sse::BLENDVPS, "vblendvps", false, true, 8, 9, 10, 11), (sse::BLENDVPD, "vblendvpd", false, true, 12, 13, 14, 8),
    ] {
        let p = if wide { "ymm" } else { "xmm" };
        push(MInst::VexBlendv { op, wide, rd: x(a), rn: x(b_), rm: x(c), mask: x(k) }, avx2, wide, format!("{m} {p}{a}, {p}{b_}, {p}{c}, {p}{k}"));
    }
    for (op, m, wide, a, b_) in [
        (sse::VTESTPS, "vtestps", false, 0, 1), (sse::VTESTPS, "vtestps", false, 8, 9), (sse::VTESTPD, "vtestpd", false, 10, 11),
        (sse::VTESTPS, "vtestps", true, 0, 1), (sse::VTESTPS, "vtestps", true, 8, 9), (sse::VTESTPD, "vtestpd", true, 12, 13),
    ] {
        let p = if wide { "ymm" } else { "xmm" };
        push(MInst::VTest { op, wide, rn: x(a), rm: x(b_) }, false, wide, format!("{m} {p}{a}, {p}{b_}"));
    }
    for (op, avx2, m, rd, rn_) in [
        (sse::PMOVMSKB, true, "vpmovmskb", r10, x(8)), (sse::MOVMSKPS, false, "vmovmskps", rax, x(0)), (sse::MOVMSKPS, false, "vmovmskps", r8, x(11)),
        (sse::MOVMSKPD, false, "vmovmskpd", rcx, x(2)), (sse::MOVMSKPD, false, "vmovmskpd", r12, x(14)),
    ] { push(MInst::VMovmsk { wide: true, op, rd, rn: rn_ }, avx2, true, format!("{m} {}, {}", d(rd), yn(rn_))); }
    for (cc, s, rd, a, b_) in [(Cc::E, "e", rax, x(8), x(9)), (Cc::B, "b", r8, x(1), x(2)), (Cc::A, "a", r10, x(8), x(9))] {
        push(MInst::VexPtest256 { cc, rd, rn: a, rm: b_ }, false, true, format!("vptest {}, {}; set{s} {2}; movzx {3}, {2}", yn(a), yn(b_), b(rd), d(rd)));
    }
    // 128-bit VEX re-encoding + legacy SHA-NI preservation
    for (op, avx2, m) in [
        (sse::VPSLLVD, true, "vpsllvd"), (sse::VPSLLVQ, true, "vpsllvq"), (sse::VPSRLVD, true, "vpsrlvd"), (sse::VPSRLVQ, true, "vpsrlvq"), (sse::VPSRAVD, true, "vpsravd"),
        (sse::PSADBW, false, "vpsadbw"), (sse::PAVGB, false, "vpavgb"), (sse::PAVGW, false, "vpavgw"), (sse::PMADDWD, false, "vpmaddwd"),
        (sse::PACKSSWB, false, "vpacksswb"), (sse::PACKSSDW, false, "vpackssdw"), (sse::PACKUSWB, false, "vpackuswb"), (sse::ADDSS, false, "vaddss"),
        (sse::ADDSD, false, "vaddsd"), (sse::PADDD, false, "vpaddd"), (sse::PMULLD, false, "vpmulld"), (sse::MOVSD, false, "vmovsd"),
        (sse::PERMILPS_VAR, false, "vpermilps"), (sse::PERMILPD_VAR, false, "vpermilpd"),
    ] { push(MInst::VAlu { wide: false, op, comm: false, rd: x(8), rn: x(9), rm: x(10) }, avx2, false, format!("{m} xmm8, xmm9, xmm10")); }
    for (op, m, imm) in [(sse::CMPPS, "vcmpps", 1u8), (sse::PALIGNR, "vpalignr", 4), (sse::PBLENDW, "vpblendw", 0xAA), (sse::ROUNDSS, "vroundss", 9)] {
        push(MInst::VAluImm { wide: false, op, rd: x(8), rn: x(9), rm: x(10), imm }, false, false, format!("{m} xmm8, xmm9, xmm10, {imm}"));
    }
    for (op, m, dup) in [
        (sse::PMOVZXBW, "vpmovzxbw", false), (sse::PMOVZXBD, "vpmovzxbd", false), (sse::PMOVZXBQ, "vpmovzxbq", false), (sse::PMOVZXWD, "vpmovzxwd", false),
        (sse::PMOVZXWQ, "vpmovzxwq", false), (sse::SQRTPS, "vsqrtps", false), (sse::MOVDDUP, "vmovddup", false), (sse::SQRTSS, "vsqrtss", true), (sse::CVTSS2SD, "vcvtss2sd", true),
    ] { push(MInst::VUn { wide: false, op, rd: x(8), rn: x(9) }, false, false, if dup { format!("{m} xmm8, xmm9, xmm9") } else { format!("{m} xmm8, xmm9") }); }
    for (op, m, imm, dup) in [
        (sse::PSHUFD, "vpshufd", 0x44u8, false), (sse::PSHUFLW, "vpshuflw", 0x1B, false), (sse::PSHUFHW, "vpshufhw", 0x4E, false),
        (sse::ROUNDPS, "vroundps", 10, false), (sse::ROUNDSD, "vroundsd", 11, true), (sse::PERMILPS_IMM, "vpermilps", 0x39, false), (sse::PERMILPD_IMM, "vpermilpd", 1, false),
    ] { push(MInst::VUnImm { wide: false, op, rd: x(8), rn: x(9), imm }, false, false, if dup { format!("{m} xmm8, xmm9, xmm9, {imm}") } else { format!("{m} xmm8, xmm9, {imm}") }); }
    for (op, ext, m, amt) in [(sse::PSHIFTD, 6u8, "vpslld", 5u8), (sse::PSHIFTQ, 2, "vpsrlq", 7), (sse::PSHIFTQ, 7, "vpslldq", 4), (sse::PSHIFTQ, 3, "vpsrldq", 6)] {
        push(MInst::VShiftImm { wide: false, op, ext, rd: x(8), rn: x(9), amt }, false, false, format!("{m} xmm8, xmm9, {amt}"));
    }
    for (mi, asm) in [
        (MInst::VAluMem { wide: false, op: sse::ADDSD, rd: x(8), rn: x(9), mem: mb(r12, 16) }, "vaddsd xmm8, xmm9, qword ptr [r12 + 16]"),
        (MInst::VInsr { size: 0, rd: x(8), rn: x(9), rm: r10, lane: 3 }, "vpinsrb xmm8, xmm9, r10d, 3"), (MInst::VInsr { size: 1, rd: x(8), rn: x(9), rm: r10, lane: 2 }, "vpinsrw xmm8, xmm9, r10d, 2"),
        (MInst::VInsr { size: 2, rd: x(8), rn: x(9), rm: r10, lane: 1 }, "vpinsrd xmm8, xmm9, r10d, 1"), (MInst::VInsr { size: 3, rd: x(8), rn: x(9), rm: r10, lane: 1 }, "vpinsrq xmm8, xmm9, r10, 1"),
        (MInst::VExtr { size: 0, rd: r10, rn: x(8), lane: 3 }, "vpextrb r10d, xmm8, 3"), (MInst::VExtr { size: 1, rd: r10, rn: x(8), lane: 3 }, "vpextrw r10d, xmm8, 3"),
        (MInst::VExtr { size: 2, rd: r10, rn: x(8), lane: 3 }, "vpextrd r10d, xmm8, 3"), (MInst::VExtr { size: 3, rd: r10, rn: x(8), lane: 1 }, "vpextrq r10, xmm8, 1"),
        (MInst::VExtr { size: 2, rd: rax, rn: x(8), lane: 0 }, "vmovd eax, xmm8"), (MInst::VExtr { size: 3, rd: r8, rn: x(9), lane: 0 }, "vmovq r8, xmm9"),
        (MInst::VExtrHiF64 { rd: x(8), rn: x(9) }, "vmovhlps xmm8, xmm9, xmm9"), (MInst::VExtrHiF64 { rd: x(8), rn: x(8) }, "vunpckhpd xmm8, xmm8, xmm8"),
        (MInst::VMovmsk { wide: false, op: sse::PMOVMSKB, rd: r10, rn: x(8) }, "vpmovmskb r10d, xmm8"), (MInst::VMovmsk { wide: false, op: sse::MOVMSKPS, rd: rax, rn: x(1) }, "vmovmskps eax, xmm1"),
        (MInst::VMovmsk { wide: false, op: sse::MOVMSKPD, rd: r8, rn: x(9) }, "vmovmskpd r8d, xmm9"), (MInst::FCmp { sz: FSz::S, rn: x(8), rm: x(9) }, "vucomiss xmm8, xmm9"),
        (MInst::FCmp { sz: FSz::D, rn: x(0), rm: x(1) }, "vucomisd xmm0, xmm1"), (MInst::FCmpMem { sz: FSz::D, rn: x(8), mem: mb(r13, 8) }, "vucomisd xmm8, qword ptr [r13 + 8]"),
        (MInst::IntToF { isz: Sz::Q, fsz: FSz::D, rd: x(8), rn: r10 }, "vxorps xmm8, xmm8, xmm8; vcvtsi2sd xmm8, xmm8, r10"),
        (MInst::CvtFToSi { truncate: true, isz: Sz::Q, fsz: FSz::S, rd: r10, rn: x(8) }, "vcvttss2si r10, xmm8"), (MInst::CvtFToSi { truncate: false, isz: Sz::L, fsz: FSz::D, rd: rcx, rn: x(9) }, "vcvtsd2si ecx, xmm9"),
        (MInst::GprToXmm { sz: Sz::L, rd: x(8), rn: rdx }, "vmovd xmm8, edx"), (MInst::GprToXmm { sz: Sz::Q, rd: x(8), rn: r12 }, "vmovq xmm8, r12"),
        (MInst::XmmToGpr { sz: Sz::L, rd: rdx, rn: x(8) }, "vmovd edx, xmm8"), (MInst::XmmToGpr { sz: Sz::Q, rd: r12, rn: x(8) }, "vmovq r12, xmm8"),
        (MInst::Load { op: LoadOp::F32, rd: x(8), mem: mb(r12, 0) }, "vmovss xmm8, dword ptr [r12]"), (MInst::Load { op: LoadOp::F64, rd: x(8), mem: mb(r13, 8) }, "vmovsd xmm8, qword ptr [r13 + 8]"),
        (MInst::Load { op: LoadOp::V128, rd: x(8), mem: mb(r12, 16) }, "vmovups xmm8, xmmword ptr [r12 + 16]"), (MInst::Load { op: LoadOp::Z32x2, rd: x(8), mem: mb(rax, 0) }, "vpmovzxdq xmm8, qword ptr [rax]"),
        (MInst::Store { op: StoreOp::F32, rs: x(8), mem: mb(r12, 0) }, "vmovss dword ptr [r12], xmm8"), (MInst::Store { op: StoreOp::F64, rs: x(8), mem: mb(r13, 8) }, "vmovsd qword ptr [r13 + 8], xmm8"),
        (MInst::Store { op: StoreOp::V128, rs: x(8), mem: mb(r12, 16) }, "vmovups xmmword ptr [r12 + 16], xmm8"), (MInst::FConst { sz: FSz::D, rd: x(8), bits: 0 }, "vxorps xmm8, xmm8, xmm8"),
        (MInst::VConst { rd: x(8), bits: [0, 0] }, "vxorps xmm8, xmm8, xmm8"), (MInst::VConst { rd: x(8), bits: [u64::MAX, u64::MAX] }, "vpcmpeqd xmm8, xmm8, xmm8"),
        (MInst::VAlu { wide: false, op: sse::SHA1NEXTE, comm: false, rd: x(8), rn: x(8), rm: x(9) }, "sha1nexte xmm8, xmm9"),
        (MInst::VAlu { wide: false, op: sse::SHA256MSG1, comm: false, rd: x(8), rn: x(8), rm: x(9) }, "sha256msg1 xmm8, xmm9"),
        (MInst::VAluImm { wide: false, op: sse::SHA1RNDS4, rd: x(8), rn: x(8), rm: x(9), imm: 1 }, "sha1rnds4 xmm8, xmm9, 1"),
        (MInst::Sha256Rnds2 { rd: x(8), rn: x(8), rm: x(9) }, "sha256rnds2 xmm8, xmm9, xmm0"),
    ] { push(mi, false, false, asm.into()); }
    check_bytes("avx-vex-fma3", &cases);
}

#[test]
fn f16c_encodings_match_clang() {
    let exact = |mi: MInst, ymm: bool| encode_inst_avx(&mi, false, false, ymm).unwrap();
    let mut cases = Vec::new();
    for rd in 0..15u8 {
        for rn_ in 0..15u8 {
            let imm = (rd * 17) ^ rn_;
            cases.push((exact(MInst::VUn { wide: false, op: sse::VCVTPH2PS, rd: x(rd), rn: x(rn_) }, false), format!("vcvtph2ps xmm{rd}, xmm{rn_}")));
            cases.push((exact(MInst::VUn { wide: true, op: sse::VCVTPH2PS, rd: x(rd), rn: x(rn_) }, true), format!("vcvtph2ps ymm{rd}, xmm{rn_}")));
            cases.push((exact(MInst::Vcvtps2ph { wide: false, rd: x(rd), rn: x(rn_), imm }, false), format!("vcvtps2ph xmm{rd}, xmm{rn_}, {imm}")));
            cases.push((exact(MInst::Vcvtps2ph { wide: true, rd: x(rd), rn: x(rn_), imm }, true), format!("vcvtps2ph xmm{rd}, ymm{rn_}, {imm}")));
        }
    }
    for imm in 0..=255u8 {
        cases.push((exact(MInst::Vcvtps2ph { wide: false, rd: x(3), rn: x(12), imm }, false), format!("vcvtps2ph xmm3, xmm12, {imm}")));
        cases.push((exact(MInst::Vcvtps2ph { wide: true, rd: x(12), rn: x(3), imm }, true), format!("vcvtps2ph xmm12, ymm3, {imm}")));
    }
    for (k, (mem, text)) in amodes().into_iter().enumerate() {
        let r = (k % 15) as u8;
        cases.push((exact(MInst::VUnMem { wide: false, op: sse::VCVTPH2PS, rd: x(r), mem }, false), format!("vcvtph2ps xmm{r}, qword ptr {text}")));
        cases.push((exact(MInst::VUnMem { wide: true, op: sse::VCVTPH2PS, rd: x(r), mem }, true), format!("vcvtph2ps ymm{r}, xmmword ptr {text}")));
    }
    check_bytes("f16c", &cases);
}

#[test]
fn win64_return_pc_and_cold_epilogue_and_msvc_abi() {
    // Win64 return PC stays outside epilogue (stack_addr prevents tail call).
    let cf = compile_for(WIN64_GNU, "decl @use(ptr) import\ndecl @step() import\nfunc @calls() export {\n  ss0 = slot 8 align 8\nblock0:\n  p = stack_addr ss0\n  call @use(p)\n  call @step()\n  return\n}\n");
    let pcs: Vec<_> = cf.relocs.iter().filter(|r| r.kind == RelocKind::X86CallPc32).map(|r| cf.code[r.offset as usize + 4]).collect();
    assert_eq!(pcs, [0xe8, 0x90]);

    // Cold Win64 return jumps to the start of the complete epilogue.
    let f = compile_for(WIN64_GNU, "decl @use(ptr) import\nfunc @f(i64) -> i32 export {\n  ss0 = slot 8 align 8\nblock0(n: i64):\n  p = stack_addr ss0\n  brif n, block1, block2\nblock1:\n  call @use(p)\n  x = iconst.i32 1\n  return x\nblock2: cold\n  call @use(p)\n  y = iconst.i32 2\n  return y\n}\n");
    let UnwindInfo::WindowsX64 { record, code_len, .. } = f.unwind else { panic!("missing SEH") };
    assert_eq!((code_len as usize, record[0]), (f.code.len(), 1));
    let pe = usize::from(record[1]);
    assert_eq!(&f.code[pe - 4..pe - 1], [0x48, 0x83, 0xec]);
    let locals = f.code[pe - 1];
    assert_eq!(&record[4..8], [record[1], ((locals / 8 - 1) << 4) | 2, 1, 0x50]);
    let call_pcs: Vec<_> = f.relocs.iter().filter(|r| r.kind == RelocKind::X86CallPc32).map(|r| f.code[r.offset as usize + 4]).collect();
    assert_eq!(call_pcs, [0x90, 0x90]);
    let restore = [0x48, 0x83, 0xc4, locals, 0x5d, 0xc3];
    let exits: Vec<_> = f.code.windows(restore.len()).enumerate().filter(|(_, w)| *w == restore).map(|(i, _)| i).collect();
    assert_eq!(exits.len(), 1, "{:02x?}", f.code);
    assert_eq!(f.code[f.code.len() - 2], 0xeb);
    assert_eq!(f.code.len() as isize + isize::from(*f.code.last().unwrap() as i8), exits[0] as isize);

    // MSVC large frame chkstk & SEH unwind.
    let big_ir = "decl @touch(ptr) import\nfunc @big() -> i32 export {\n  ss0 = slot 8192 align 16\nblock0:\n  p = stack_addr ss0\n  call @touch(p)\n  v = load.i32 p\n  return v\n}\n";
    let (msvc, gnu) = (compile_for(WIN64, big_ir), compile_for(WIN64_GNU, big_ir));
    assert!(msvc.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::WinChkstkMsvc)));
    assert!(!msvc.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::WinChkstk)));
    assert!(gnu.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::WinChkstk)));
    assert!(!gnu.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::WinChkstkMsvc)));
    let UnwindInfo::WindowsX64 { record, code_len, .. } = &msvc.unwind else { panic!("expected SEH") };
    assert_eq!((*code_len as usize, record[0], record[5] & 0x0f), (msvc.code.len(), 1, 1));
    assert!(u32::from(u16::from_le_bytes([record[6], record[7]])) * 8 >= 8192 + 32);

    // MSVC TLS and i128 libcall.
    let tls = compile_for(WIN64, "data @tl local tls align 8 = \"\\07\\00\\00\\00\\00\\00\\00\\00\"\nfunc @read_tls() -> i64 export {\nblock0:\n  p = tls_addr @tl\n  v = load.i64 p\n  return v\n}\n");
    assert!(tls.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::WinTlsIndex) && r.kind == RelocKind::X86PcRel32));
    assert!(tls.relocs.iter().any(|r| r.kind == RelocKind::X86SecRel32));
    assert!(has(&tls.code, &[0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0, 0, 0]));
    let div = compile_for(WIN64, "func @div128(i128, i128) -> i128 export {\nblock0(a: i128, b: i128):\n  q = sdiv a, b\n  return q\n}\n");
    assert!(div.relocs.iter().any(|r| r.target == RelocTarget::LibCall(LibCall::Divti3) && r.kind == RelocKind::X86CallPc32));
}

#[test]
fn compact_lowering_encodings() {
    // Shift count masks.
    for bits in [8, 16, 32, 64] {
        let ty = format!("i{bits}");
        for op in ["ishl", "ushr", "sshr", "rotl", "rotr"] {
            let mk = |mask: Option<i32>| {
                let (s, c) = mask.map_or((String::new(), "n"), |m| (format!(" k = iconst.{ty} {m}\n c = band k, n\n"), "c"));
                compile_for(LINUX, &format!("func @f({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, n: {ty}):\n{s} r = {op} x, {c}\n return r\n}}")).code
            };
            let direct = mk(None);
            for k in [bits - 1, bits * 2 - 1] { assert_eq!(mk(Some(k)), direct, "{ty} {op} mask {k}"); }
            assert_ne!(mk(Some(bits / 2 - 1)), direct, "{ty} {op} restricted count");
        }
    }
    // Scaled LEA and bit tests.
    for body in [" k = iconst.i64 4\n t = imul k, x", " k = iconst.i64 2\n t = ishl x, k"] {
        assert_eq!(compile_for(LINUX, &format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{body}\n r = iadd y, t\n return r\n}}")).code, [0x48, 0x8d, 0x04, 0xbe, 0xc3]);
    }
    for (cc, setcc) in [("eq", 0x93), ("ne", 0x92)] {
        let ir = format!("func @f(i64) -> i8 export {{\nblock0(x: i64):\n k = iconst.i64 {}\n m = band x, k\n z = iconst.i64 0\n r = icmp {cc} m, z\n return r\n}}", 1i64 << 53);
        assert_eq!(compile_for(LINUX, &ir).code, [0x48, 0x0f, 0xba, 0xe7, 53, 0x0f, setcc, 0xc0, 0x0f, 0xb6, 0xc0, 0xc3]);
    }
    // Whole-dword shuffles.
    let shuf = |idx| compile_for(LINUX, &format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n r = shuffle a, b, [{idx}]\n return r\n}}")).code;
    assert_eq!(shuf("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"), [0xc3]);
    assert_eq!(shuf("28,29,30,31,24,25,26,27,20,21,22,23,16,17,18,19"), [0x66, 0x0f, 0x70, 0xc1, 0x1b, 0xc3]);
    // Conditional branch fallthrough after threading.
    let mut thr = String::from("func @f(i64) -> i64 export {\nblock0(x: i64):\n brif x, block1, block92\n");
    for i in 1..91 { writeln!(thr, "block{i}:\n jump block{}", i + 1).unwrap(); }
    thr.push_str("block91:\n one = iconst.i64 1\n return one\nblock92:\n two = iconst.i64 2\n return two\n}");
    assert_eq!(compile_for(LINUX, &thr).code, [0x48, 0x85, 0xff, 0x74, 6, 0xb8, 1, 0, 0, 0, 0xc3, 0xb8, 2, 0, 0, 0, 0xc3]);
    // i128 carry and double-shift instructions.
    let word = |op| compile_for(LINUX, &format!("func @f(i128, i128) -> i128 export {{\nblock0(a: i128, b: i128):\n r = {op} a, b\n return r\n}}")).code;
    for (op, lo, hi) in [("iadd", 0x01, 0x11), ("isub", 0x29, 0x19)] {
        assert_eq!(word(op), [0x48, 0x89, 0xf8, 0x48, lo, 0xd0, 0x48, 0x89, 0xf2, 0x48, hi, 0xca, 0xc3]);
    }
    for (op, opc, cnt) in [("ushr", 0xad, 1), ("sshr", 0xad, 1), ("ishl", 0xa5, 1), ("rotl", 0xa5, 2), ("rotr", 0xad, 2)] {
        let code = word(op);
        assert_eq!(common::count(&code, &[0x0f, opc]), cnt, "{op}: {code:02x?}");
        assert_eq!(common::count(&code, &[0x48, 0x89, 0xd1]), 1, "{op}: reload of RCX");
    }
    let no_shld = compile_for(LINUX, "func @f(i64, i64, i64) -> i64 export {\nblock0(x: i64, y: i64, n: i64):\n m = ineg.i64 n\n l = ishl x, n\n r = ushr y, m\n a = bor l, r\n return a\n}\n").code;
    assert!(!has(&no_shld, &[0x0f, 0xa5]) && !has(&no_shld, &[0x0f, 0xad]), "{no_shld:02x?}");
}

#[test]
fn products_and_tests_read_single_use_loads() {
    let prod = |ty: &str, body: &str| compile_for(LINUX, &format!("func @f(ptr, {ty}) -> {ty} export {{\nblock0(p: ptr, y: {ty}):\n{body}\n return r\n}}")).code;
    for args in ["m, y", "y, m"] {
        assert_eq!(prod("i64", &format!(" m = load.i64 p + 8\n r = imul {args}")), [0x48, 0x89, 0xf0, 0x48, 0x0f, 0xaf, 0x47, 8, 0xc3]);
        assert_eq!(prod("i32", &format!(" m = load.i32 p\n r = imul {args}")), [0x89, 0xf0, 0x0f, 0xaf, 0x07, 0xc3]);
    }
    assert_eq!(prod("i64", " m = load.i64 p\n k = iconst.i64 100\n r = imul m, k"), [0x48, 0x6b, 0x07, 100, 0xc3]);
    assert_eq!(prod("i32", " m = load.i32 p\n k = iconst.i32 1000\n r = imul k, m"), [0x69, 0x07, 0xe8, 3, 0, 0, 0xc3]);
    let folded = |c: &[u8]| c.windows(3).any(|w| w[0] == 0x0f && w[1] == 0xaf && w[2] < 0xc0);
    for (ty, body) in [
        ("i64", " m = load.i64 volatile p\n r = imul m, y"), ("i64", " m = load.i64 p\n s = imul m, y\n r = bxor s, m"),
        ("i64", " m = load.i64 p\n store.i64 y, p\n r = imul m, y"), ("i64", " m = load.i64 p\n r = imul m, m"), ("i16", " m = load.i16 p\n r = imul m, y"),
    ] {
        assert!(!folded(&prod(ty, body)), "{body}");
    }
    let test = |ty: &str, load: &str, body: &str| compile_for(LINUX, &format!("func @f(ptr, {ty}) -> i8 export {{\nblock0(p: ptr, y: {ty}):\n m = {load} p\n{body} z = iconst.{ty} 0\n r = icmp ne t, z\n return r\n}}")).code;
    for (ty, bytes) in [("i8", &[0x40, 0x84, 0x37][..]), ("i16", &[0x66, 0x85, 0x37]), ("i32", &[0x85, 0x37]), ("i64", &[0x48, 0x85, 0x37])] {
        for args in ["m, y", "y, m"] {
            assert_eq!(test(ty, &format!("load.{ty}"), &format!(" t = band {args}\n")), [&[0x31, 0xc0][..], bytes, &[0x0f, 0x95, 0xc0, 0xc3]].concat(), "{ty}");
        }
        for (load, body) in [
            (format!("load.{ty} volatile"), " t = band m, y\n".into()),
            (format!("load.{ty}"), format!(" t = band m, y\n store.{ty} y, p\n")),
            (format!("load.{ty}"), format!(" store.{ty} y, p\n t = band m, y\n")),
        ] {
            assert!(!has(&test(ty, &load, &body), bytes), "{ty} {body}");
        }
    }
}

#[test]
fn scalar_f16_and_intrinsic_pipelines_and_vector_fusions() {
    // Scalar f16 exact encodings (not in clang `cases()`) + baseline SSE2 pipeline.
    for (mi, want) in [
        (MInst::Load { op: LoadOp::F16, rd: x(0), mem: mb(g(7), 0) }, &[0x44, 0x0f, 0xb7, 0x1f, 0x66, 0x41, 0x0f, 0x6e, 0xc3][..]),
        (MInst::Store { op: StoreOp::F16, rs: x(0), mem: mb(g(7), 0) }, &[0x66, 0x41, 0x0f, 0x7e, 0xc3, 0x66, 0x44, 0x89, 0x1f]),
        (MInst::GprToXmm { sz: Sz::W, rd: x(0), rn: g(7) }, &[0x44, 0x0f, 0xb7, 0xdf, 0x66, 0x41, 0x0f, 0x6e, 0xc3]),
        (MInst::XmmToGpr { sz: Sz::W, rd: g(0), rn: x(0) }, &[0x66, 0x0f, 0x7e, 0xc0, 0x0f, 0xb7, 0xc0]),
        (MInst::FNegAbs { abs: false, sz: FSz::H, rd: x(0), rn: x(0) }, &[0x66, 0x45, 0x0f, 0x76, 0xff, 0x66, 0x41, 0x0f, 0x71, 0xf7, 0x0f, 0x41, 0x0f, 0x57, 0xc7]),
    ] {
        assert_eq!(encode_inst(&mi, false).unwrap(), want);
    }
    let f16_ir = "func @f16_ops(f16, f16, f64, i32, ptr) -> f16 export {\nblock0(a: f16, b: f16, d: f64, n: i32, p: ptr):\n k = fconst.f16 0x3c00\n s = fadd a, b\n m = fmul s, k\n c = fcmp lt a, b\n sel = select c, m, b\n dh = fdemote.f16 d\n ih = stof.f16 n\n r0 = fsub sel, dh\n r1 = fdiv r0, ih\n store.f16 r1, p\n v = load.f16 p\n return v\n}\n";
    let crypto_ir = "decl @__forge_x86_aesimc(v128) -> v128 import\ndecl @__forge_x86_aesenc(v128, v128) -> v128 import\ndecl @__forge_x86_aesenclast(v128, v128) -> v128 import\ndecl @__forge_x86_aesdec(v128, v128) -> v128 import\ndecl @__forge_x86_aesdeclast(v128, v128) -> v128 import\ndecl @__forge_x86_aeskeygenassist_1(v128) -> v128 import\ndecl @__forge_x86_sha1nexte(v128, v128) -> v128 import\ndecl @__forge_x86_sha1msg1(v128, v128) -> v128 import\ndecl @__forge_x86_sha1msg2(v128, v128) -> v128 import\ndecl @__forge_x86_sha1rnds4_2(v128, v128) -> v128 import\ndecl @__forge_x86_sha256msg1(v128, v128) -> v128 import\ndecl @__forge_x86_sha256msg2(v128, v128) -> v128 import\ndecl @__forge_x86_sha256rnds2(v128, v128, v128) -> v128 import\nfunc @crypto(v128, v128, v128) -> v128 export {\nblock0(a: v128, b: v128, k: v128):\n r0 = call @__forge_x86_aesimc(a)\n r1 = call @__forge_x86_aesenc(r0, b)\n r2 = call @__forge_x86_aesenclast(r1, k)\n r3 = call @__forge_x86_aesdec(r2, b)\n r4 = call @__forge_x86_aesdeclast(r3, k)\n r5 = call @__forge_x86_aeskeygenassist_1(r4)\n r6 = call @__forge_x86_sha1nexte(r5, a)\n r7 = call @__forge_x86_sha1msg1(r6, b)\n r8 = call @__forge_x86_sha1msg2(r7, k)\n r9 = call @__forge_x86_sha1rnds4_2(r8, a)\n r10 = call @__forge_x86_sha256msg1(r9, b)\n r11 = call @__forge_x86_sha256msg2(r10, k)\n r12 = call @__forge_x86_sha256rnds2(r11, a, b)\n r13 = call @__forge_x86_sha256rnds2(r12, r12, r12)\n return r13\n}\n";
    let crc_ir = "decl @__forge_x86_crc32_8(i32, i8) -> i32 import\ndecl @__forge_x86_crc32_16(i32, i16) -> i32 import\ndecl @__forge_x86_crc32_32(i32, i32) -> i32 import\ndecl @__forge_x86_crc32_64(i64, i64) -> i64 import\nfunc @crc(i32, i8, i16, i32, i64) -> i64 export {\nblock0(c0: i32, b: i8, w: i16, d: i32, q: i64):\n c1 = call @__forge_x86_crc32_8(c0, b)\n c2 = call @__forge_x86_crc32_16(c1, w)\n c3 = call @__forge_x86_crc32_32(c2, d)\n c4 = uext.i64 c3\n c5 = call @__forge_x86_crc32_64(c4, q)\n return c5\n}\n";
    let bmi_ir = "decl @__forge_x86_bextr_32(i32, i32) -> i32 import\ndecl @__forge_x86_bextr_64(i64, i64) -> i64 import\ndecl @__forge_x86_bzhi_32(i32, i32) -> i32 import\ndecl @__forge_x86_bzhi_64(i64, i64) -> i64 import\ndecl @__forge_x86_pdep_32(i32, i32) -> i32 import\ndecl @__forge_x86_pdep_64(i64, i64) -> i64 import\ndecl @__forge_x86_pext_32(i32, i32) -> i32 import\ndecl @__forge_x86_pext_64(i64, i64) -> i64 import\nfunc @bmi(i32, i32, i64, i64) -> i64 export {\nblock0(a32: i32, b32: i32, a64: i64, b64: i64):\n x0 = call @__forge_x86_bextr_32(a32, b32)\n x1 = call @__forge_x86_bzhi_32(x0, b32)\n x2 = call @__forge_x86_pdep_32(x1, b32)\n x3 = call @__forge_x86_pext_32(x2, a32)\n x4 = uext.i64 x3\n y0 = call @__forge_x86_bextr_64(a64, b64)\n y1 = call @__forge_x86_bzhi_64(y0, b64)\n y2 = call @__forge_x86_pdep_64(y1, b64)\n y3 = call @__forge_x86_pext_64(y2, x4)\n return y3\n}\n";
    let simd_ir = "decl @__forge_x86_psignb(v128, v128) -> v128 import\ndecl @__forge_x86_psignw(v128, v128) -> v128 import\ndecl @__forge_x86_psignd(v128, v128) -> v128 import\ndecl @__forge_x86_pmaddubsw(v128, v128) -> v128 import\ndecl @__forge_x86_pmulhrsw(v128, v128) -> v128 import\ndecl @__forge_x86_packusdw(v128, v128) -> v128 import\ndecl @__forge_x86_phminposuw(v128) -> v128 import\ndecl @__forge_x86_roundps_9(v128) -> v128 import\ndecl @__forge_x86_roundpd_10(v128) -> v128 import\ndecl @__forge_x86_roundss_11(v128, v128) -> v128 import\ndecl @__forge_x86_roundsd_12(v128, v128) -> v128 import\ndecl @__forge_x86_insertps_213(v128, v128) -> v128 import\ndecl @__forge_x86_dpps_241(v128, v128) -> v128 import\ndecl @__forge_x86_dppd_51(v128, v128) -> v128 import\ndecl @__forge_x86_mpsadbw_5(v128, v128) -> v128 import\nfunc @simd(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n r0 = call @__forge_x86_psignb(a, b)\n r1 = call @__forge_x86_psignw(r0, b)\n r2 = call @__forge_x86_psignd(r1, a)\n r3 = call @__forge_x86_pmaddubsw(r2, b)\n r4 = call @__forge_x86_pmulhrsw(r3, a)\n r5 = call @__forge_x86_packusdw(r4, b)\n r6 = call @__forge_x86_phminposuw(r5)\n r7 = call @__forge_x86_roundps_9(r6)\n r8 = call @__forge_x86_roundpd_10(r7)\n r9 = call @__forge_x86_roundss_11(r8, a)\n r10 = call @__forge_x86_roundsd_12(r9, b)\n r11 = call @__forge_x86_insertps_213(r10, a)\n r12 = call @__forge_x86_dpps_241(r11, b)\n r13 = call @__forge_x86_dppd_51(r12, a)\n r14 = call @__forge_x86_mpsadbw_5(r13, b)\n return r14\n}\n";
    for triple in [LINUX, DARWIN, WIN64_GNU, WIN64] {
        let f16 = compile_for(triple, f16_ir);
        assert!(f16.relocs.is_empty() && !f16.code.is_empty(), "{triple}");
        let cr = compile_for(triple, crypto_ir);
        assert!(cr.relocs.is_empty(), "{triple}");
        for op in [&[0x0f, 0x38, 0xdb][..], &[0x0f, 0x38, 0xdc], &[0x0f, 0x38, 0xdd], &[0x0f, 0x38, 0xde], &[0x0f, 0x38, 0xdf], &[0x0f, 0x3a, 0xdf], &[0x0f, 0x38, 0xc8], &[0x0f, 0x38, 0xc9], &[0x0f, 0x38, 0xca], &[0x0f, 0x3a, 0xcc], &[0x0f, 0x38, 0xcc], &[0x0f, 0x38, 0xcd], &[0x0f, 0x38, 0xcb]] {
            assert!(has(&cr.code, op), "{triple}: missing {op:02x?}");
        }
        let crc = compile_for(triple, crc_ir);
        assert!(crc.relocs.is_empty() && has(&crc.code, &[0x0f, 0x38, 0xf0]) && has(&crc.code, &[0x66, 0xf2]) && has(&crc.code, &[0x0f, 0x38, 0xf1]), "{triple}");
        let bmi = compile_for(triple, bmi_ir);
        assert!(bmi.relocs.is_empty() && bmi.code.iter().filter(|&&b| b == 0xc4).count() >= 8, "{triple}");
        let simd = compile_for(triple, simd_ir);
        assert!(simd.relocs.is_empty(), "{triple}");
        for op in [&[0x0f, 0x38, 0x08][..], &[0x0f, 0x38, 0x09], &[0x0f, 0x38, 0x0a], &[0x0f, 0x38, 0x04], &[0x0f, 0x38, 0x0b], &[0x0f, 0x38, 0x2b], &[0x0f, 0x38, 0x41], &[0x0f, 0x3a, 0x08], &[0x0f, 0x3a, 0x09], &[0x0f, 0x3a, 0x0a], &[0x0f, 0x3a, 0x0b], &[0x0f, 0x3a, 0x21], &[0x0f, 0x3a, 0x40], &[0x0f, 0x3a, 0x41], &[0x0f, 0x3a, 0x42]] {
            assert!(has(&simd.code, op), "{triple}: missing {op:02x?}");
        }
    }

    // Vector saturating-sub fusion (umax-sub & sub-umin -> psubusb/psubusw) & palignr shuffles.
    for (shape, op, min_op) in [("i8x16", [0x66u8, 0x0f, 0xd8], [0x66u8, 0x0f, 0xda]), ("i16x8", [0x66, 0x0f, 0xd9], [0x66, 0x0f, 0x38])] {
        let cf = compile_for(LINUX, &format!("func @sat(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n m = vumax.{shape} a, b\n r = visub.{shape} m, b\n return r\n}}\n"));
        assert!(has(&cf.code, &op), "{shape} umax-sub");
        for (l, r) in [("a", "b"), ("b", "a")] {
            let cf = compile_for(LINUX, &format!("func @sat(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n m = vumin.{shape} {l}, {r}\n r = visub.{shape} a, m\n return r\n}}\n"));
            assert!(has(&cf.code, &op) && !has(&cf.code, &min_op), "{shape} sub-umin ({l},{r})");
        }
    }
    let check_palignr = |ir: &str, tag: &str| {
        let cf = compile_for(LINUX, ir);
        assert!(has(&cf.code, &[0x0f, 0x3a, 0x0f]) && !has(&cf.code, &[0x0f, 0x38, 0x00]), "{tag}: {:02x?}", cf.code);
    };
    for k in [1u8, 7, 13, 14, 15] {
        let idx = (0..16u8).map(|i| (k + i).to_string()).collect::<Vec<_>>().join(", ");
        check_palignr(&format!("func @al(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n r = shuffle a, b, [{idx}]\n return r\n}}\n"), "c1");
    }
    for k in [1u8, 4, 13, 14, 15] {
        let idx = (0..16u8).map(|i| ((16 + k + i) & 31).to_string()).collect::<Vec<_>>().join(", ");
        check_palignr(&format!("func @al(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n r = shuffle a, b, [{idx}]\n return r\n}}\n"), "c2");
    }
    for k in [1u8, 5, 15] {
        let idx = (0..16u8).map(|i| ((k + i) & 15).to_string()).collect::<Vec<_>>().join(", ");
        check_palignr(&format!("func @rot(v128) -> v128 export {{\nblock0(a: v128):\n r = shuffle a, a, [{idx}]\n return r\n}}\n"), "c3");
    }
}

#[test]
fn const_shuffle_and_vpshufb_disassembly_matches_expected_mnemonics() {
    let mut avx2_ir = String::from("decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import nounwind\nfunc @j2k_avx2(v256, v256) -> v256 export target_features \"avx2\" {\nblock0(a: v256, b: v256):\n");
    let mut step = 0usize;
    let mut shuf1 = |ir: &mut String, dst: &str, src: &str, lo: &str, hi: &str| {
        step += 1;
        writeln!(ir, "  ml{step} = vconst {lo}, {hi}\n  m{step} = vconcat ml{step}, ml{step}\n  {dst} = call @__forge_x86_vpshufb_256({src}, m{step})").unwrap();
    };
    shuf1(&mut avx2_ir, "s1", "a", "0x8080808080808080", "0x0706050403020100");
    for (out, sa, sb, la, ha, lb, hb) in [
        ("s3", "s1", "b", "0x0b0a090807060504", "0x808080800f0e0d0c", "0x8080808080808080", "0x0302010080808080"),
        ("s4", "s3", "a", "0x0b0a090803020100", "0x8080808080808080", "0x8080808080808080", "0x0b0a090803020100"),
        ("s6", "s4", "b", "0x0f0e0b0a07060302", "0x8080808080808080", "0x8080808080808080", "0x0f0e0b0a07060302"),
    ] {
        shuf1(&mut avx2_ir, &format!("{out}a"), sa, la, ha);
        shuf1(&mut avx2_ir, &format!("{out}b"), sb, lb, hb);
        writeln!(avx2_ir, "  {out} = vbor.i8x32 {out}a, {out}b").unwrap();
    }
    shuf1(&mut avx2_ir, "s7", "s6", "0x0b0a09080f0e0d0c", "0x0302010007060504");
    shuf1(&mut avx2_ir, "s8", "s7", "0x0002010703050406", "0x800f0e0d0c0b0a09");
    avx2_ir.push_str("  return s8\n}\n");
    let cf_avx2 = compile_for(LINUX, &avx2_ir);
    if let Some(dis) = disasm_objdump("const-shuf-avx2", &cf_avx2.code, false) {
        let body = dis.split("\tret").next().unwrap_or(&dis);
        for m in ["vpslldq", "vpalignr", "vshufps", "vpsrad", "vpackssdw", "vpshufd", "vpshufb"] { assert!(body.contains(m), "missing `{m}`:\n{body}"); }
        assert!(body.matches("vpshufb").count() == 1 && !body.contains("vmovdqa"), "{body}");
    }
    let cf_sse = compile_for(LINUX, "func @shuf_sse(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  z = vconst 0, 0\n  s1 = shuffle a, z, [16,16,16,0,1,2,3,4,5,6,7,8,9,10,11,12]\n  s2 = shuffle s1, z, [5,6,7,8,9,10,11,12,13,14,15,16,16,16,16,16]\n  s3 = shuffle s2, b, [0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23]\n  s4 = shuffle s3, s3, [6,7,4,5,2,3,0,1,8,9,10,11,12,13,14,15]\n  s5 = shuffle s4, s4, [0,1,2,3,4,5,6,7,14,15,12,13,10,11,8,9]\n  s6 = shuffle s5, b, [0,1,18,19,4,5,22,23,8,9,26,27,12,13,30,31]\n  s7 = shuffle s6, a, [0,1,2,3,16,17,18,19,4,5,6,7,20,21,22,23]\n  return s7\n}\n");
    if let Some(dis) = disasm_objdump("const-shuf-sse", &cf_sse.code, false) {
        let body = dis.split("\tret").next().unwrap_or(&dis);
        for m in ["pslldq", "psrldq", "punpcklbw", "pshuflw", "pshufhw", "pblendw", "punpckldq"] { assert!(body.contains(m), "missing `{m}`:\n{body}"); }
        assert!(!body.contains("pshufb"), "{body}");
    }
}

// ========================================================================= EVEX & opmask

mod evex_tests {
    use std::collections::HashMap;
    use std::fmt::Write as _;
    use std::path::Path;
    use std::process::Command;

    use super::common::{assemble_fc, extract_fc_bytes, hex, llvm_objdump};
    use super::{N32, N64};
    use forge_x86_64::encode::{self as enc, KWidth, Mask, Mem, NONE, VecLen};
    use forge_x86_64::evex::{self, Dst, EvexArgs, EvexOp, Masking, Opd, RegMem, RegSlot, RmKind, Tuple};

    const EDGES: [u8; 8] = [0, 7, 8, 15, 16, 23, 24, 31];
    const FP_PRED: [&str; 32] = [
        "eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord", "eq_uq", "nge", "ngt", "false", "neq_oq", "ge", "gt", "true",
        "eq_os", "lt_oq", "le_oq", "unord_s", "neq_us", "nlt_uq", "nle_uq", "ord_s", "eq_us", "nge_uq", "ngt_uq", "false_os",
        "neq_os", "ge_oq", "gt_oq", "true_us",
    ];
    struct Case { bytes: Vec<u8>, asm: String, dis: String, evex: bool }
    fn rname(c: Opd, ll: VecLen, n: u8) -> String {
        match c {
            Opd::Vl => format!("{}{n}", ["xmm", "ymm", "zmm"][ll as usize]),
            Opd::Half => format!("{}{n}", if ll == VecLen::L512 { "ymm" } else { "xmm" }),
            Opd::Xmm => format!("xmm{n}"), Opd::Ymm => format!("ymm{n}"), Opd::K => format!("k{n}"),
            Opd::Gpr32 => N32[n as usize].into(), Opd::Gpr64 => N64[n as usize].into(),
        }
    }
    fn ptr(b: u32) -> &'static str { match b { 1 => "byte ptr", 2 => "word ptr", 4 => "dword ptr", 8 => "qword ptr", 16 => "xmmword ptr", 32 => "ymmword ptr", 64 => "zmmword ptr", _ => panic!("{b}") } }
    fn mtxt(m: Mem) -> String {
        let mut s = format!("[{}", if m.base == NONE { "rip" } else { N64[m.base as usize] });
        if m.index != NONE { if m.shift == 0 { write!(s, " + {}", N64[m.index as usize]).unwrap(); } else { write!(s, " + {}*{}", 1 << m.shift, N64[m.index as usize]).unwrap(); } }
        if m.disp < 0 { write!(s, " - {:#x}", -i64::from(m.disp)).unwrap(); } else if m.disp > 0 { write!(s, " + {:#x}", m.disp).unwrap(); }
        s + "]"
    }
    fn mem(base: u8, index: u8, shift: u8, disp: i32) -> RegMem { RegMem::Mem(Mem { base, index, shift, disp }) }
    fn disps(n: u32) -> Vec<i32> { let n = n as i32; let mut v = vec![0, 1, n - 1, n, 127 * n, 128 * n, -n, -128 * n, -129 * n, 0x1234_5678]; v.sort_unstable(); v.dedup(); v }
    fn base_args(op: &EvexOp, ll: VecLen) -> EvexArgs {
        EvexArgs { ll, reg: 1, vvvv: u8::from(op.form.vvvv.is_some()) * 2, rm: if op.form.rm_kind == RmKind::Mem { mem(0, NONE, 0, 0) } else { RegMem::Reg(3) }, mask: Mask::NONE, bcst: false, imm: 0x96 }
    }
    fn masks(op: &EvexOp, mem_dst: bool) -> Vec<Mask> {
        match op.masking { Masking::None => vec![], Masking::Zero if !mem_dst => vec![Mask::merge(1), Mask::merge(7), Mask::zero(1), Mask::zero(5)], _ => vec![Mask::merge(1), Mask::merge(7)] }
    }
    fn case(op: &EvexOp, a: EvexArgs) -> Case {
        assert!(op.accepts(&a), "{}: invalid {a:?}", op.name);
        let mut bytes = Vec::new();
        op.encode(&mut bytes, a);
        let f = &op.form;
        let mask = match (a.mask.k, a.mask.zeroing) { (0, _) => String::new(), (k, false) => format!(" {{k{k}}}"), (k, true) => format!(" {{k{k}}} {{z}}") };
        let reg = match f.reg { RegSlot::Opd(c) => rname(c, a.ll, a.reg), RegSlot::Digit(_) => String::new() };
        let vvvv = f.vvvv.map(|c| rname(c, a.ll, a.vvvv));
        let (rm, mem_dst) = match a.rm {
            RegMem::Reg(r) => (rname(f.rm, a.ll, r), false),
            RegMem::Mem(m) => {
                let mb = if matches!(op.tuple, Tuple::Scalar(_)) && f.rm == Opd::Vl { a.ll.bytes() } else { op.disp8_scale(a.ll, a.bcst) };
                let mut s = format!("{} {}", ptr(mb), mtxt(m));
                if a.bcst { write!(s, "{{1to{}}}", (if op.tuple == Tuple::Half { a.ll.bytes() / 2 } else { a.ll.bytes() }) / if op.w { 8 } else { 4 }).unwrap(); }
                (s, f.dst == Dst::Rm)
            }
        };
        assert!(!(mem_dst && a.mask.zeroing));
        let mut ops: Vec<String> = match f.dst { Dst::Reg => std::iter::once(reg + &mask).chain(vvvv).chain([rm]).collect(), Dst::Rm => vec![rm + &mask, reg], Dst::Vvvv => vec![vvvv.unwrap() + &mask, rm] };
        if f.imm8 { ops.push(format!("{:#x}", a.imm)); }
        let asm = format!("{} {}", op.name, ops.join(", "));
        let fold = |stem: &str, pred: &str| format!("{stem}{pred}{} {}", &op.name[stem.len()..], ops[..ops.len() - 1].join(", "));
        let is_cmp = f.reg == RegSlot::Opd(Opd::K) && f.imm8;
        let dis = match a.imm {
            i @ (0 | 1 | 2 | 4 | 5 | 6) if is_cmp && op.name.starts_with("vpcmp") => fold("vpcmp", ["eq", "lt", "le", "", "neq", "nlt", "nle"][i as usize]),
            i @ 0..32 if is_cmp && op.name.starts_with("vcmp") => fold("vcmp", FP_PRED[i as usize]),
            _ => asm.clone(),
        };
        Case { bytes, asm, dis, evex: true }
    }
    fn row_cases(op: &EvexOp, ll: VecLen, out: &mut Vec<Case>) {
        let (f, base) = (&op.form, base_args(op, ll));
        let (has_reg, has_mem, mem_dst) = (f.rm_kind != RmKind::Mem, f.rm_kind != RmKind::Reg, f.dst == Dst::Rm);
        let high = EvexArgs { reg: match f.reg { RegSlot::Opd(c) => c.count() - 1, RegSlot::Digit(_) => base.reg }, vvvv: f.vvvv.map_or(0, |c| c.count() - 2), ..base };
        if let RegSlot::Opd(c) = f.reg { out.extend((0..c.count()).map(|reg| case(op, EvexArgs { reg, ..base }))); }
        if let Some(c) = f.vvvv { out.extend((0..c.count()).map(|vvvv| case(op, EvexArgs { vvvv, ..base }))); }
        if has_reg {
            out.extend((0..f.rm.count()).map(|rm| case(op, EvexArgs { rm: RegMem::Reg(rm), ..base })));
            out.push(case(op, EvexArgs { rm: RegMem::Reg(f.rm.count() - 1), ..high }));
            out.extend(masks(op, false).into_iter().map(|mask| case(op, EvexArgs { mask, ..base })));
        }
        if has_mem {
            let n = op.disp8_scale(ll, false);
            for (i, disp) in disps(n).into_iter().enumerate() {
                let regs = if i % 2 == 0 { base } else { high };
                for b in [0, 4, 5, 12, 13] { out.push(case(op, EvexArgs { rm: mem(b, NONE, 0, disp), ..regs })); }
                for (b, x, sh) in [(0, 1, 0), (0, 9, 3), (13, 1, 0), (13, 9, 3), (4, 9, 3)] { out.push(case(op, EvexArgs { rm: mem(b, x, sh, disp), ..regs })); }
            }
            for disp in [0, n as i32, -(n as i32), 0x1234_5678] { out.push(case(op, EvexArgs { rm: mem(NONE, NONE, 0, disp), ..high })); }
            out.extend(masks(op, mem_dst).into_iter().map(|mask| case(op, EvexArgs { rm: mem(12, NONE, 0, n as i32), mask, ..high })));
        }
        if op.bcst {
            let n = op.disp8_scale(ll, true);
            for (i, disp) in disps(n).into_iter().enumerate() {
                let regs = if i % 2 == 0 { high } else { base };
                for (b, x, sh) in [(0, NONE, 0), (13, NONE, 0), (4, NONE, 0), (0, 9, 3)] { out.push(case(op, EvexArgs { rm: mem(b, x, sh, disp), bcst: true, ..regs })); }
            }
            out.push(case(op, EvexArgs { rm: mem(NONE, NONE, 0, n as i32), bcst: true, ..base }));
            out.extend(masks(op, false).into_iter().map(|mask| case(op, EvexArgs { rm: mem(5, NONE, 0, -(n as i32)), mask, bcst: true, ..base })));
        }
        if f.imm8 {
            for imm in [0x00, 0x11, 0x96, 0xFF, 0x01, 0x05] {
                if has_reg { out.push(case(op, EvexArgs { imm, ..base })); }
                if has_mem { out.push(case(op, EvexArgs { rm: mem(13, 9, 2, 0x40), imm, ..high })); }
            }
        }
    }
    fn disassemble(od: &Path, obj: &Path) -> HashMap<usize, Vec<String>> {
        let out = Command::new(od).args(["-d", "--no-show-raw-insn", "--x86-asm-syntax=intel", "--mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512ifma,+vpclmulqdq"]).arg(obj).output().expect("llvm-objdump");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let (mut by_case, mut cur): (HashMap<usize, Vec<String>>, Option<usize>) = (HashMap::new(), None);
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if let Some(l) = line.strip_suffix(">:").and_then(|l| l.rsplit_once('<')).map(|(_, n)| n) {
                cur = l.trim_start_matches('_').strip_prefix("fc_").and_then(|n| n.parse().ok());
            } else if let (Some(i), Some((_, inst))) = (cur, line.split_once(":\t").or_else(|| line.split_once(": "))) {
                let inst = inst.split("##").next().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
                if !inst.is_empty() { by_case.entry(i).or_default().push(inst); }
            }
        }
        by_case
    }
    fn check(tag: &str, cases: &[Case]) {
        assert!(!cases.is_empty());
        let Some(obj) = assemble_fc(&format!("evex-{tag}"), cases.iter().map(|c| if c.evex { format!("{{evex}} {}", c.asm) } else { c.asm.clone() })) else { return };
        let want = extract_fc_bytes(&obj, cases.len());
        let _ = std::fs::remove_file(&obj);
        let (mut report, mut failed) = (String::new(), 0);
        for (i, (c, w)) in cases.iter().zip(want).enumerate() {
            if c.bytes != w { failed += 1; if failed <= 60 { writeln!(report, "case {i}: {}\n  forge: {}\n  clang: {}", c.asm, hex(&c.bytes), hex(&w)).unwrap(); } }
        }
        assert_eq!(failed, 0, "{failed} of {} encodings differ ({tag}):\n{report}", cases.len());
        let Some(od) = llvm_objdump() else { return };
        let robj = assemble_fc(&format!("evex-{tag}-rb"), cases.iter().map(|c| format!(".byte {}", c.bytes.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ")))).unwrap();
        let decoded = disassemble(&od, &robj);
        let _ = std::fs::remove_file(&robj);
        for (i, c) in cases.iter().enumerate() {
            let got = decoded.get(&i).map(Vec::as_slice).unwrap_or_default();
            if got != [c.dis.as_str()] { failed += 1; if failed <= 60 { writeln!(report, "case {i}: {}\n  bytes: {}\n  objdump: {}", c.dis, hex(&c.bytes), got.join(" ; ")).unwrap(); } }
        }
        assert_eq!(failed, 0, "{failed} of {} read back differently ({tag}):\n{report}", cases.len());
    }
    #[test]
    fn every_table_row_matches_the_assembler() {
        let mut out = Vec::new();
        for op in evex::ALL {
            let before = out.len();
            for ll in VecLen::ALL { if op.has_len(ll) { row_cases(op, ll, &mut out); } }
            assert!(out.len() > before, "{} has no vector length", op.name);
        }
        let q = out.len().div_ceil(4);
        std::thread::scope(|s| { for (i, chunk) in out.chunks(q).enumerate() { s.spawn(move || check(&format!("table-{i}"), chunk)); } });
    }
    #[test]
    fn register_cross_products_match_the_assembler() {
        let edges = |c: Opd| EDGES.into_iter().filter(move |&n| n < c.count()).collect::<Vec<_>>();
        let mut out = Vec::new();
        for op in &[evex::VPADDD, evex::VPXORQ, evex::VPTERNLOGQ, evex::VPMADD52LUQ, evex::VPMADD52HUQ, evex::VPCLMULQDQ, evex::VMOVDQU64, evex::VMOVDQU32, evex::VMOVDQA64, evex::VPSLLQ, evex::VPSLLD_I, evex::VPCMPUQ, evex::VPBLENDMD, evex::VPCOMPRESSD, evex::VPMOVQB, evex::VEXTRACTI32X4, evex::VINSERTI64X4, evex::VPBROADCASTD, evex::VPBROADCASTQ_R, evex::VPMOVM2B, evex::VPMOVB2M] {
            let f = &op.form;
            for ll in VecLen::ALL.into_iter().filter(|&ll| op.has_len(ll)) {
                let base = base_args(op, ll);
                let (regs, vs, rms) = (match f.reg { RegSlot::Opd(c) => edges(c), RegSlot::Digit(_) => vec![base.reg] }, f.vvvv.map_or(vec![0], edges), if f.rm_kind == RmKind::Mem { vec![] } else { edges(f.rm) });
                let mut ml = vec![Mask::NONE];
                ml.extend(masks(op, false).into_iter().take(1));
                ml.extend(masks(op, false).into_iter().rev().take(1));
                ml.dedup();
                for &reg in &regs {
                    for &vvvv in &vs {
                        for &rm in &rms { for &mask in &ml { out.push(case(op, EvexArgs { reg, vvvv, rm: RegMem::Reg(rm), mask, ..base })); } }
                        if f.rm_kind != RmKind::Reg {
                            let n = op.disp8_scale(ll, false) as i32;
                            for rm in [mem(13, 9, 3, n), mem(0, NONE, 0, -n), mem(NONE, NONE, 0, 0x100)] { out.push(case(op, EvexArgs { reg, vvvv, rm, ..base })); }
                        }
                    }
                }
            }
        }
        check("cross", &out);
    }
    #[test]
    fn addressing_modes_masks_and_predicates_match_the_assembler() {
        let mut out = Vec::new();
        for (op, bcst) in [(evex::VMOVDQU64, false), (evex::VPADDD, true), (evex::VMOVDQU8_ST, false), (evex::VPSLLD_I, true)] {
            for ll in VecLen::ALL {
                let base = EvexArgs { bcst, ..base_args(&op, ll) };
                let n = op.disp8_scale(ll, bcst) as i32;
                for b in 0..16 {
                    for disp in [0, n, 0x1000] { out.push(case(&op, EvexArgs { rm: mem(b, NONE, 0, disp), ..base })); }
                    for x in (0..16).filter(|&x| x != 4) {
                        for sh in 0..4 { out.push(case(&op, EvexArgs { rm: mem(b, x, sh, [0, n, -n, 0x1000][((b + x + sh) % 4) as usize]), ..base })); }
                    }
                }
            }
        }
        for ll in VecLen::ALL {
            for k in 1..8 {
                for op in [evex::VPADDD, evex::VMOVDQU64, evex::VPTERNLOGQ, evex::VPMADD52LUQ] {
                    let base = base_args(&op, ll);
                    out.push(case(&op, EvexArgs { mask: Mask::merge(k), ..base }));
                    out.push(case(&op, EvexArgs { mask: Mask::zero(k), ..base }));
                    out.push(case(&op, EvexArgs { mask: Mask::zero(k), rm: mem(0, NONE, 0, 0), ..base }));
                }
                out.push(case(&evex::VMOVDQU64_ST, EvexArgs { mask: Mask::merge(k), ..base_args(&evex::VMOVDQU64_ST, ll) }));
                for dst in 0..8 { out.push(case(&evex::VPCMPD, EvexArgs { reg: dst, mask: Mask::merge(k), imm: dst, ..base_args(&evex::VPCMPD, ll) })); }
            }
        }
        for op in [evex::VPCMPB, evex::VPCMPUW, evex::VPCMPD, evex::VPCMPUQ, evex::VCMPPS, evex::VCMPPD] {
            for imm in 0..40 { out.push(case(&op, EvexArgs { imm, ..base_args(&op, VecLen::L512) })); }
        }
        check("addressing", &out);
    }
    #[test]
    fn opmask_instructions_and_reference_vectors() {
        let mut out = Vec::new();
        let mut kc = |asm: String, f: &dyn Fn(&mut Vec<u8>)| { let mut bytes = Vec::new(); f(&mut bytes); out.push(Case { bytes, dis: asm.clone(), asm, evex: false }); };
        let mems = [Mem::base(0, 0), Mem::base(4, 8), Mem::base(5, 0), Mem::base(12, -128), Mem::base(13, 0x100), Mem { base: 0, index: 9, shift: 3, disp: 64 }, Mem { base: 13, index: 1, shift: 0, disp: -129 }, Mem { base: NONE, index: NONE, shift: 0, disp: 0x1234_5678 }];
        for (idx, &w) in KWidth::ALL.iter().enumerate() {
            let (sfx, gpr) = (["b", "w", "d", "q"][idx], if w == KWidth::Q { N64 } else { N32 });
            for k in 0..8u8 {
                for g in 0..16u8 {
                    kc(format!("kmov{sfx} k{k}, {}", gpr[g as usize]), &|c| enc::kmov_kg(c, w, k, g));
                    kc(format!("kmov{sfx} {}, k{k}", gpr[g as usize]), &|c| enc::kmov_gk(c, w, g, k));
                }
                for m in mems { kc(format!("kmov{sfx} k{k}, {} {}", ptr(w.bits() / 8), mtxt(m)), &|c| { enc::kmov_km(c, w, k, m); }); }
            }
        }
        check("opmask", &out);
        let rr = |ll, reg, vvvv, rm| EvexArgs { ll, reg, vvvv, rm: RegMem::Reg(rm), mask: Mask::NONE, bcst: false, imm: 0 };
        for (op, a, want) in [
            (evex::VPXORQ, rr(VecLen::L512, 0, 1, 2), &[0x62, 0xF1, 0xF5, 0x48, 0xEF, 0xC2][..]),
            (evex::VMOVDQU64, EvexArgs { rm: mem(0, NONE, 0, 64), ..rr(VecLen::L512, 0, 0, 0) }, &[0x62, 0xF1, 0xFE, 0x48, 0x6F, 0x40, 0x01]),
            (evex::VPADDD, rr(VecLen::L512, 16, 17, 18), &[0x62, 0xA1, 0x75, 0x40, 0xFE, 0xC2]),
            (evex::VRNDSCALEPS, EvexArgs { mask: Mask::zero(1), imm: 4, ..rr(VecLen::L128, 3, 0, 17) }, &[0x62, 0xB3, 0x7D, 0x89, 0x08, 0xD9, 0x04]),
        ] { assert_eq!(case(&op, a).bytes, want, "{}", op.name); }
        let k = |f: &dyn Fn(&mut Vec<u8>)| { let mut c = Vec::new(); f(&mut c); c };
        assert_eq!(k(&|c| enc::kmov_kg(c, KWidth::Q, 1, 0)), [0xC4, 0xE1, 0xFB, 0x92, 0xC8]);
        assert_eq!(k(&|c| enc::kmov_gk(c, KWidth::Q, 0, 1)), [0xC4, 0xE1, 0xFB, 0x93, 0xC1]);
        assert_eq!(k(&|c| enc::kmov_kg(c, KWidth::W, 1, 0)), [0xC5, 0xF8, 0x92, 0xC8]);
    }
}

// ========================================================================= Inline asm

mod inline_asm {
    use super::common::{DARWIN, LINUX, WIN64, compile, compile_for, find, has, run_c_asm, try_compile, unhex};
    use forge_codegen::{CompiledFunction, RelocKind, RelocTarget, UnwindInfo};

    const LEA_AFTER_P2ALIGN_5: &str = "90662e0f1f840000000000662e0f1f840000000000662e0f1f84000000000090488d0500000000";

    fn no_args(desc: &str) -> CompiledFunction {
        let f = compile(&format!("decl @__forge_x86_asm_{desc}() -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n v0 = call @__forge_x86_asm_{desc}()\n return v0\n}}\n"));
        assert!(f.relocs.is_empty() && has(&f.code, &unhex(desc.split('_').next().unwrap())));
        f
    }

    #[test]
    fn symbol_operands_and_malformed_descriptors() {
        let desc = "488d0500000000833d0000000005_s_oq0_r3p0a0_r9p0am1";
        let f = compile(&format!("data @k local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\ndecl @__forge_x86_asm_{desc}(i64) -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n v0 = symbol_addr @k\n v1 = call @__forge_x86_asm_{desc}(v0)\n return v1\n}}\n"));
        let at = find(&f.code, &[0x48, 0x8D, 0x05]) as u32;
        assert_eq!(f.relocs.len(), 2);
        for (r, (off, addend)) in f.relocs.iter().zip([(3, 0), (9, -1)]) {
            assert_eq!((r.offset, r.kind, r.addend), (at + off, RelocKind::X86PcRel32, addend));
            assert!(matches!(r.target, RelocTarget::Data(_)));
        }
        assert!(try_compile(LINUX, "decl @__forge_x86_asm_90_iq4(i64) import\nfunc @f(i64) export {\nblock0(v0: i64):\n call @__forge_x86_asm_90_iq4(v0)\n return\n}\n").is_err());
    }

    #[test]
    fn win64_and_explicit_win64cc_xmm5_scratch_and_xmm15_saves() {
        let (x5, x15) = ([0x0F, 0x57, 0xED], [0x45, 0x0F, 0x57, 0xFF]);
        let has_save_x15 = |c: &[u8]| has(c, &[0x44, 0x0F, 0x11, 0x7D]) || has(c, &[0x44, 0x0F, 0x11, 0x7C]);
        let has_rest_x15 = |c: &[u8]| has(c, &[0x44, 0x0F, 0x10, 0x7D]) || has(c, &[0x44, 0x0F, 0x10, 0x7C]);

        for (triple, cc) in [(WIN64, ""), (LINUX, " win64cc"), (DARWIN, " win64cc")] {
            let with_x5 = compile_for(triple, &format!("decl @__forge_x86_asm_f20f58e8_id5_id0_od5(f64, f64) -> f64 import\nfunc @f(f64, f64) -> f64{cc} export {{\nblock0(a: f64, b: f64):\n m = fmin a, b\n r = call @__forge_x86_asm_f20f58e8_id5_id0_od5(m, b)\n return r\n}}\n"));
            assert!(has(&with_x5.code, &x15) && !has(&with_x5.code, &x5) && has_save_x15(&with_x5.code) && has_rest_x15(&with_x5.code), "{triple}");
            let no_x5 = compile_for(triple, &format!("decl @__forge_x86_asm_90() import\nfunc @f(f64, f64) -> f64{cc} export {{\nblock0(a: f64, b: f64):\n call @__forge_x86_asm_90()\n m = fmin a, b\n return m\n}}\n"));
            assert!(has(&no_x5.code, &x5) && !has(&no_x5.code, &[0x44, 0x0F, 0x11, 0x7D]), "{triple}");
        }
        // Explicit xmm15 input/output on Win64 saves/restores xmm15.
        let with_x15 = compile_for(WIN64, "decl @__forge_x86_asm_f2440f58f8_id15_id0_od15(f64, f64) -> f64 import\nfunc @f(f64, f64) -> f64 export {\nblock0(a: f64, b: f64):\n r = call @__forge_x86_asm_f2440f58f8_id15_id0_od15(a, b)\n return r\n}\n");
        assert!(with_x15.relocs.is_empty() && has(&with_x15.code, &[0xF2, 0x44, 0x0F, 0x58, 0xF8]) && has_save_x15(&with_x15.code) && has_rest_x15(&with_x15.code));

        // Explicit win64cc off Windows calling SysV saves rsi/rdi/xmm6..15 with DWARF CFI.
        for triple in [LINUX, DARWIN] {
            let br = compile_for(triple, "decl @sysv_fn() import\ndecl @__forge_x86_asm_90_kg3_kg12_kg13_kg14_kg15_kg6_kg7() import\nfunc @bridge() win64cc export {\nblock0:\n call @__forge_x86_asm_90_kg3_kg12_kg13_kg14_kg15_kg6_kg7()\n call @sysv_fn()\n return\n}\n");
            assert!(has_save_x15(&br.code) && has_rest_x15(&br.code), "{triple}");
            let UnwindInfo::DwarfCfi(ref cfi) = br.unwind else { panic!("{triple}: {:?}", br.unwind) };
            assert!(has(cfi, &[0x41, 0x84]) && has(cfi, &[0x41, 0x85]), "{triple}");
            assert_eq!(cfi.contains(&(0x80 | 23)), triple == LINUX, "{triple}");
            if triple == LINUX { assert!(cfi.contains(&(0x80 | 32))); }
        }
    }

    #[test]
    fn r11_and_xmm15_operands_emit_in_place() {
        for (ir, bytes) in [
            ("decl @__forge_x86_asm_4989e3_oq11_t() -> i64 import\nfunc @f() -> i64 export {\nblock0:\n v0 = call @__forge_x86_asm_4989e3_oq11_t()\n return v0\n}\n", &[0x49u8, 0x89, 0xE3][..]),
            ("decl @__forge_x86_asm_4901fbf2440f58f8_iq11_iq7_id15_id0_oq11_od15(i64, i64, f64, f64) -> i64, f64 import\nfunc @f(i64, i64, f64, f64) -> i64 export {\nblock0(a: i64, b: i64, x: f64, y: f64):\n v0, v1 = call @__forge_x86_asm_4901fbf2440f58f8_iq11_iq7_id15_id0_oq11_od15(a, b, x, y)\n v2 = bitcast.i64 v1\n v3 = iadd v0, v2\n return v3\n}\n", &[0x49, 0x01, 0xFB, 0xF2, 0x44, 0x0F, 0x58, 0xF8]),
            ("decl @__forge_x86_asm_66450f70ff00_is15_ov15(f32) -> v128 import\nfunc @f(f32) -> v128 export {\nblock0(x: f32):\n v0 = call @__forge_x86_asm_66450f70ff00_is15_ov15(x)\n return v0\n}\n", &[0x66, 0x45, 0x0F, 0x70, 0xFF, 0x00]),
        ] {
            let f = compile(ir);
            assert!(f.relocs.is_empty() && has(&f.code, bytes), "{:02x?}", f.code);
        }
    }

    #[test]
    fn frame_registers_and_rip_are_the_functions_own() {
        let (sp, fp, pc) = (no_args("4889e0_oq0_t"), no_args("4889e8_oq0_t"), no_args("488d0500000000_oq0"));
        assert!(sp.code.starts_with(&[0x55, 0x48, 0x89, 0xE5]) && fp.code.starts_with(&[0x55, 0x48, 0x89, 0xE5]));
        let desc = "4c89d049c7c4ffffffff48c7c1ffffffff48c7c7ffffffff48c7c6ffffffff_iq10_oq0_kg12_kg1_kg7_kg6";
        let f = compile(&format!("decl @__forge_x86_asm_{desc}(i64) -> i64 import\nfunc @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v1: i64):\n v2 = call @__forge_x86_asm_{desc}(v0)\n v3 = iadd v2, v0\n v4 = iadd v3, v1\n return v4\n}}\n"));
        assert!(f.relocs.is_empty() && has(&f.code, &[0x41, 0x54]) && has(&f.code, &[0x41, 0x5C]));
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) { return; }
        run_c_asm("inline-asm-frame", &[&sp, &fp, &pc, &f], r#"#include <stdint.h>
#include <stdio.h>
uint64_t f0(void), f1(void), f2(void), f3(uint64_t, uint64_t);
extern char f2_end[];
__attribute__((noinline)) int frames(void) {
    volatile char local = 0;
    uint64_t sp = f0(), fp = f1(), pc = f2();
    int bad = !(sp < (uint64_t)&local && (uint64_t)&local - sp < 4096)
           || *(uint64_t *)fp != (uint64_t)__builtin_frame_address(0)
           || !(pc >= (uint64_t)f2 && pc < (uint64_t)f2_end);
    return bad;
}
int main(void) {
    uint64_t r12, out;
    __asm__ volatile("mov $0x1234567, %%r12\n\tmov $5, %%edi\n\tmov $100, %%esi\n\tcall f3\n\tmov %%r12, %0"
        : "=r"(r12), "=a"(out) : : "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "memory");
    int bad = frames() || out != 110 || r12 != 0x1234567;
    if (!bad) puts("ok");
    return bad;
}"#, &["-O0", "-fno-omit-frame-pointer"]);
    }

    #[test]
    fn aligned_blocks_padding_relocations_branches_and_execution() {
        // Alignment across every residue.
        for align in [2u32, 4, 8, 16, 32, 64] {
            for k in 0..align as usize + 3 {
                let (before, desc) = ("90".repeat(k.max(1)), format!("cc{LEA_AFTER_P2ALIGN_5}_oq0_a{align}"));
                let f = compile(&format!("decl @__forge_x86_asm_{before}() import\ndecl @__forge_x86_asm_{desc}() -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n call @__forge_x86_asm_{before}()\n v0 = call @__forge_x86_asm_{desc}()\n return v0\n}}\n"));
                let at = find(&f.code, &unhex(&format!("cc{LEA_AFTER_P2ALIGN_5}")));
                assert!(at.is_multiple_of(align as usize) && f.align >= align && *f.code.last().unwrap() == 0xc3);
                assert!(f.code.len() - 1 - (at + desc.split('_').next().unwrap().len() / 2) < align as usize);
            }
        }
        // Unaligned block gets no extra room.
        let unal = no_args("488d0500000000_oq0");
        assert!(unal.code.len() == 8 && unal.align <= 16);
        // Relocations move with aligned blocks.
        let rcode = "90662e0f1f8400000000000f1f440000488d0500000000488d0d00000000";
        for k in 1..20 {
            let (before, desc) = ("90".repeat(k), format!("{rcode}_s_oq0_kg1_r19p0a0_r26p0a8_a16"));
            let f = compile(&format!("data @k local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\"\ndecl @__forge_x86_asm_{before}() import\ndecl @__forge_x86_asm_{desc}(i64) -> i64 import\nfunc @f() -> i64 export {{\nblock0:\n call @__forge_x86_asm_{before}()\n v0 = symbol_addr @k\n v1 = call @__forge_x86_asm_{desc}(v0)\n return v1\n}}\n"));
            let at = find(&f.code, &unhex(rcode));
            assert_eq!(at % 16, 0);
            let got: Vec<_> = f.relocs.iter().map(|r| (r.offset as usize, r.kind, r.addend)).collect();
            assert_eq!(got, [(at + 19, RelocKind::X86PcRel32, 0), (at + 26, RelocKind::X86PcRel32, 8)]);
        }
        // Branches across aligned block + runtime verification of 6 aligned blocks.
        let lea32 = format!("{LEA_AFTER_P2ALIGN_5}_oq0_a32");
        let loop_fn = |desc: &str, call_expr: &str, mask: &str| compile(&format!("decl @__forge_x86_asm_{desc}\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n z = iconst.i64 0\n jump block1(n, z)\nblock1(i: i64, acc: i64):\n c = icmp eq i, z\n brif c, block3(acc), block2\nblock2:\n {call_expr}\n {mask}\n s = iadd acc, b\n one = iconst.i64 1\n i2 = isub i, one\n jump block1(i2, s)\nblock3(r: i64):\n return r\n}}\n"));
        let br = loop_fn(&format!("{LEA_AFTER_P2ALIGN_5}_iq7_oq0_a32(i64) -> i64 import"), &format!("b = call @__forge_x86_asm_{LEA_AFTER_P2ALIGN_5}_iq7_oq0_a32(i)"), "");
        assert!(find(&br.code, &unhex(LEA_AFTER_P2ALIGN_5)) % 32 == 0 && br.align >= 32);

        let f0 = loop_fn(&format!("{lea32}() -> i64 import"), &format!("a = call @__forge_x86_asm_{lea32}()"), "m = iconst.i64 31\n b = band a, m");
        let looped = "4889f931c0662e0f1f840000000000904883c00348ffc975f7eb05cccccccccc488d15000000004883ea074883e20f4801d0_iq7_oq0_kg1_kg2_a16";
        let f1 = compile(&format!("decl @__forge_x86_asm_{looped}(i64) -> i64 import\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n one = iconst.i64 1\n m = iadd n, one\n k = isub m, one\n v = call @__forge_x86_asm_{looped}(k)\n return v\n}}\n"));
        let pad63 = "90662e0f1f840000000000662e0f1f840000000000662e0f1f840000000000662e0f1f840000000000662e0f1f840000000000662e0f1f8400000000000f1f00488d0500000000_oq0_a64";
        let add_n = |d: &str| compile(&format!("decl @__forge_x86_asm_{d}() -> i64 import\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n v = call @__forge_x86_asm_{d}()\n r = iadd v, n\n return r\n}}\n"));
        let (f2, f3) = (add_n(pad63), add_n("90488d0500000000_oq0_a64"));
        let frame = "4889e00f1f4400004c8d1d000000004829e0_oq0_oq11_a8";
        let f4 = compile(&format!("decl @__forge_x86_asm_{frame}() -> i64, i64 import\nfunc @f(i64) -> i64 export {{\nblock0(n: i64):\n a, b = call @__forge_x86_asm_{frame}()\n m = iconst.i64 7\n c = band b, m\n s = iadd a, c\n r = iadd s, n\n return r\n}}\n"));
        let x15 = "664c0f6eff662e0f1f8400000000009066450fd4ff664c0f7ef8488d15000000004883ea074883e20f4801d0_iq7_oq0_kg2_kx15_a16";
        let f5 = loop_fn(&format!("{x15}(i64) -> i64 import"), &format!("b = call @__forge_x86_asm_{x15}(i)"), "");
        for (f, al) in [(&f0, 32), (&f1, 16), (&f2, 64), (&f3, 64), (&f4, 8), (&f5, 16)] { assert!(f.align >= al); }
        run_c_asm("inline-asm-aligned", &[&f0, &f1, &f2, &f3, &f4, &f5], r#"#include <stdint.h>
#include <stdio.h>
uint64_t f0(uint64_t), f1(uint64_t), f2(uint64_t), f3(uint64_t), f4(uint64_t), f5(uint64_t);
int main(void) {
    int bad = f0(5) != 35 || f1(14) != 42 || f2(0) % 64 != 7 || f3(0) % 64 != 8 || f4(100) != 107 || f5(4) != 60;
    if (!bad) puts("ok");
    return bad;
}"#, &["-O1"]);
    }
}
