//! x86-64 inline assembly, assembled by the system assembler and emitted in the function ([`inline`]); an assembled wrapper call is the fallback.
use super::*;
use rustc_ast::InlineAsmOptions;
use rustc_target::asm::X86InlineAsmRegClass;
use std::fmt::Write;

const GPRS: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
const GPR32: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
const GPR16: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
const GPR8: [&str; 8] = ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil"];
// Caller saved first; RSP and RBP are the frame's, R11 and XMM15 the x86-64 backend's scratch.
const POOL: [u32; 13] = [10, 8, 9, 1, 6, 7, 0, 2, 3, 12, 13, 14, 15];

#[derive(Clone, Copy, Debug, PartialEq)]
struct Reg {
    vector: bool,
    n: u32,
    byte: bool,
}
impl Reg {
    fn class(self) -> Class {
        if self.vector { Class::Vreg } else { Class::Gpr }
    }
    fn name(self, modifier: Option<char>) -> Option<String> {
        if self.vector {
            return matches!(modifier, None | Some('x')).then(|| format!("xmm{}", self.n));
        }
        let n = self.n as usize;
        Some(
            match modifier.unwrap_or(if self.byte { 'l' } else { 'r' }) {
                'r' => GPRS[n].into(),
                'e' if n < 8 => GPR32[n].into(),
                'e' => format!("r{n}d"),
                'x' if n < 8 => GPR16[n].into(),
                'x' => format!("r{n}w"),
                'l' if n < 8 => GPR8[n].into(),
                'l' => format!("r{n}b"),
                'h' if n < 4 => ["ah", "ch", "dh", "bh"][n].into(),
                _ => return None,
            },
        )
    }
}
fn explicit(name: &str) -> Option<Reg> {
    if let Some(n) = name
        .strip_prefix("xmm")
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|n| *n < 16)
    {
        return Some(Reg {
            vector: true,
            n,
            byte: false,
        });
    }
    for n in 0..16 {
        let r = Reg {
            vector: false,
            n,
            byte: false,
        };
        if ['r', 'e', 'x', 'l']
            .iter()
            .any(|&m| r.name(Some(m)).as_deref() == Some(name))
        {
            return (n != 4 && n != 5).then_some(r);
        }
    }
    None
}
fn parse_reg_index(s: &str, limit: u32) -> Option<u32> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse::<u32>().ok())
        .flatten()
        .filter(|&n| n < limit)
}
/// Resolve an explicit register name for a clobber (`Out { place: None }`).
/// Returns `Some(Some(reg))` when it aliases a tracked GPR or XMM register,
/// `Some(None)` for volatile registers outside the tracked set on both SysV
/// and Win64, and `None` for unsupported registers.
fn explicit_clobber(name: &str) -> Option<Option<Reg>> {
    if let Some(r) = explicit(name) {
        return Some(Some(r));
    }
    if let Some(n) = name
        .strip_prefix("ymm")
        .or_else(|| name.strip_prefix("zmm"))
        .and_then(|s| parse_reg_index(s, 32))
    {
        return Some((n < 16).then_some(Reg {
            vector: true,
            n,
            byte: false,
        }));
    }
    if name
        .strip_prefix("xmm")
        .and_then(|s| parse_reg_index(s, 32))
        .is_some_and(|n| n >= 16)
    {
        return Some(None);
    }
    if let Some(n) = ["ah", "ch", "dh", "bh"].iter().position(|&r| r == name) {
        return Some(Some(Reg {
            vector: false,
            n: n as u32,
            byte: false,
        }));
    }
    if name
        .strip_prefix("st(")
        .and_then(|s| s.strip_suffix(')'))
        .and_then(|s| parse_reg_index(s, 8))
        .is_some()
    {
        return Some(None);
    }
    if ["mm", "k", "tmm"]
        .iter()
        .any(|p| name.strip_prefix(p).and_then(|s| parse_reg_index(s, 8)).is_some())
    {
        return Some(None);
    }
    None
}
#[derive(Clone, Debug, PartialEq)]
enum Op {
    Reg(Reg),
    Text(String),
    Ignored,
}
#[derive(Clone, Copy)]
struct Pending {
    idx: usize,
    vector: bool,
    byte: bool,
    abcd: bool,
    early: bool,
    late: bool,
}
fn mark_used(reg: Reg, early: bool, late: bool, early_used: &mut [u32; 2], late_used: &mut [u32; 2]) {
    let bit = 1 << reg.n;
    if early {
        early_used[reg.vector as usize] |= bit;
    }
    if late {
        late_used[reg.vector as usize] |= bit;
    }
}
fn allocate_pending(
    ops: &mut [Op],
    mut pending: Vec<Pending>,
    mut early_used: [u32; 2],
    mut late_used: [u32; 2],
) -> bool {
    // Allocate operands live across both phases (and narrower classes) first so
    // single-phase inputs/lateouts can reuse non-overlapping registers.
    pending.sort_by_key(|p| (!(p.early && p.late), !p.abcd));
    for p in pending {
        let pool: Vec<_> = if p.vector {
            (0..15).collect()
        } else {
            POOL.into_iter().filter(|n| !p.abcd || *n < 4).collect()
        };
        let v = p.vector as usize;
        let conflict = (if p.early { early_used[v] } else { 0 })
            | (if p.late { late_used[v] } else { 0 });
        let both = early_used[v] | late_used[v];
        let Some(n) = pool
            .iter()
            .copied()
            .find(|n| both & (1 << n) == 0)
            .or_else(|| pool.into_iter().find(|n| conflict & (1 << n) == 0))
        else {
            return false;
        };
        let reg = Reg {
            vector: p.vector,
            n,
            byte: p.byte,
        };
        mark_used(reg, p.early, p.late, &mut early_used, &mut late_used);
        ops[p.idx] = Op::Reg(reg);
    }
    true
}

/// Render the wrapper independently of rustc so register preservation and
/// input/output staging can be tested directly.
fn wrapper(body: &str, ops: &[Op], inputs: &[bool], outputs: &[bool], att: bool, win64: bool) -> String {
    let buffer = if win64 { "rcx" } else { "rdi" };
    let preserved: &[u32] = if win64 { &[3, 6, 7, 12, 13, 14, 15] } else { &[3, 12, 13, 14, 15] };
    let saved: Vec<u32> = preserved.iter().copied()
        .filter(|n| {
            ops.iter()
                .any(|o| matches!(o, Op::Reg(r) if !r.vector && r.n == *n))
        })
        .collect();
    // Buffer pointer at -8, callee saves from -16, then output staging.
    let vectors: Vec<_> = (6..16).filter(|n| win64 && ops.iter().any(|op| matches!(op, Op::Reg(r) if r.vector && r.n == *n))).collect();
    let gp_end = 16 + 8 * saved.len();
    let vec_base = gp_end.next_multiple_of(16);
    let staging = if vectors.is_empty() { gp_end } else { vec_base + 16 * vectors.len() };
    let shadow = if win64 { 32 } else { 0 };
    let frame = (staging + 16 * ops.len().max(1) + shadow).next_multiple_of(16);
    let mut w = if win64 {
        format!("\t.intel_syntax noprefix\n\tpush rbp\n\t.seh_pushreg rbp\n\tmov rbp, rsp\n\tsub rsp, {frame}\n\t.seh_stackalloc {frame}\n")
    } else {
        format!("\t.intel_syntax noprefix\n\t.cfi_startproc\n\tpush rbp\n\t.cfi_def_cfa_offset 16\n\t.cfi_offset rbp, -16\n\tmov rbp, rsp\n\t.cfi_def_cfa_register rbp\n\tsub rsp, {frame}\n")
    };
    for (k, n) in saved.iter().enumerate() {
        let off = 16 + 8 * k;
        let reg = GPRS[*n as usize];
        let _ = writeln!(w, "\tmov qword ptr [rbp - {off}], {reg}");
        if win64 {
            let _ = writeln!(w, "\t.seh_savereg {reg}, {}", frame - off);
        } else {
            let _ = writeln!(w, "\t.cfi_offset {reg}, -{}", off + 16);
        }
    }
    for (k, n) in vectors.iter().enumerate() {
        let off = vec_base + 16 * (k + 1);
        let _ = writeln!(w, "\tmovdqu xmmword ptr [rbp - {off}], xmm{n}\n\t.seh_savexmm xmm{n}, {}", frame - off);
    }
    if win64 { w.push_str("\t.seh_endprologue\n"); }
    let _ = writeln!(w, "\tmov qword ptr [rbp - 8], {buffer}");
    // Load the input that overwrites the buffer register last.
    for last in [false, true] {
        for (i, op) in ops.iter().enumerate() {
            let Op::Reg(r) = op else { continue };
            if !inputs[i] || (!r.vector && GPRS[r.n as usize] == buffer) != last {
                continue;
            }
            if r.vector {
                let _ = writeln!(w, "\tmovdqu xmm{}, xmmword ptr [{buffer} + {}]", r.n, 16 * i);
            } else {
                let _ = writeln!(
                    w,
                    "\tmov {}, qword ptr [{buffer} + {}]",
                    GPRS[r.n as usize],
                    16 * i
                );
            }
        }
    }
    if att {
        w.push_str("\t.att_syntax prefix\n");
    }
    w.push_str(body);
    w.push_str("\n\t.intel_syntax noprefix\n");
    // Save ALL outputs before borrowing a register to reload the buffer.
    for (i, op) in ops.iter().enumerate() {
        let Op::Reg(r) = op else { continue };
        if !outputs[i] {
            continue;
        }
        let off = staging + 16 * (i + 1);
        if r.vector {
            let _ = writeln!(w, "\tmovdqu xmmword ptr [rbp - {off}], xmm{}", r.n);
        } else {
            let _ = writeln!(w, "\tmov qword ptr [rbp - {off}], {}", GPRS[r.n as usize]);
        }
    }
    if outputs.iter().any(|o| *o) {
        w.push_str("\tmov rax, qword ptr [rbp - 8]\n");
        for (i, op) in ops.iter().enumerate() {
            let Op::Reg(r) = op else { continue };
            if !outputs[i] {
                continue;
            }
            let off = staging + 16 * (i + 1);
            for part in 0..if r.vector { 2 } else { 1 } {
                let _ = writeln!(
                    w,
                    "\tmov rdx, qword ptr [rbp - {}]\n\tmov qword ptr [rax + {}], rdx",
                    off - 8 * part,
                    16 * i + 8 * part
                );
            }
        }
    }
    for (k, n) in vectors.iter().enumerate() {
        let off = vec_base + 16 * (k + 1);
        let _ = writeln!(w, "\tmovdqu xmm{n}, xmmword ptr [rbp - {off}]");
    }
    for (k, n) in saved.iter().enumerate().rev() {
        let reg = GPRS[*n as usize];
        let _ = writeln!(w, "\tmov {reg}, qword ptr [rbp - {}]", 16 + 8 * k);
        if !win64 { let _ = writeln!(w, "\t.cfi_restore {reg}"); }
    }
    if win64 {
        let _ = writeln!(w, "\tadd rsp, {frame}\n\tpop rbp\n\tret\n\t.att_syntax prefix");
    } else {
        w.push_str("\tmov rsp, rbp\n\tpop rbp\n\t.cfi_def_cfa rsp, 8\n\t.cfi_restore rbp\n\tret\n\t.cfi_endproc\n\t.att_syntax prefix\n");
    }
    w
}

/// A Win64 helper in its own `discard` COMDAT, with its unwind records.
/// For MSVC (assembled by clang) the COMDAT is named after the helper: clang
/// then makes `.pdata` / `.xdata` associative to it, so they go when the
/// linker keeps another object's copy. With `.linkonce` they are plain
/// sections, which lld-link refuses ("relocation against symbol in discarded
/// section"). GNU as only takes `.linkonce`.
fn coff_wrapper(sym: &str, body: &str, msvc: bool) -> String {
    let section = if msvc {
        format!("\t.section .text${sym},\"xr\",discard,{sym}\n")
    } else {
        format!("\t.section .text${sym},\"xr\"\n\t.linkonce discard\n")
    };
    format!("{section}\t.globl {sym}\n\t.p2align 4\n\t.seh_proc {sym}\n{sym}:\n{body}\n\t.seh_endproc\n")
}

pub(crate) fn codegen<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    template: &[InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
    options: InlineAsmOptions,
    span: rustc_span::Span,
    allow_wrapper: bool,
) -> bool {
    if fx.tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 {
        return false;
    }
    let darwin = fx.tcx.sess.target.is_like_darwin;
    let win64 = crate::is_win64(&fx.tcx.sess.target);
    if !darwin && !win64 && fx.tcx.sess.target.binary_format != rustc_target::spec::BinaryFormat::Elf {
        return false;
    }
    let mut early_used = [0u32; 2];
    let mut late_used = [0u32; 2];
    let mut ops = Vec::new();
    let mut pending = Vec::new();
    let mut syms = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let (early, late) = match op {
            InlineAsmOperand::In { .. } => (true, false),
            InlineAsmOperand::Out { late: true, .. } => (false, true),
            InlineAsmOperand::Out { late: false, .. } | InlineAsmOperand::InOut { .. } => {
                (true, true)
            }
            _ => (false, false),
        };
        let parsed = match op {
            InlineAsmOperand::In { reg, .. }
            | InlineAsmOperand::Out { reg, .. }
            | InlineAsmOperand::InOut { reg, .. } => match reg {
                InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::X86(c)) => {
                    let (vector, byte, abcd) = match c {
                        X86InlineAsmRegClass::reg => (false, false, false),
                        X86InlineAsmRegClass::reg_abcd => (false, false, true),
                        X86InlineAsmRegClass::reg_byte => (false, true, false),
                        X86InlineAsmRegClass::xmm_reg => (true, false, false),
                        _ => return false,
                    };
                    pending.push(Pending {
                        idx: i,
                        vector,
                        byte,
                        abcd,
                        early,
                        late,
                    });
                    Op::Ignored
                }
                InlineAsmRegOrRegClass::Reg(r) => {
                    let resolved = if matches!(op, InlineAsmOperand::Out { place: None, .. }) {
                        explicit_clobber(&r.name())
                    } else {
                        explicit(&r.name()).map(Some)
                    };
                    match resolved {
                        Some(Some(r)) => {
                            mark_used(r, early, late, &mut early_used, &mut late_used);
                            Op::Reg(r)
                        }
                        Some(None) => Op::Ignored,
                        None => return false,
                    }
                }
                _ => return false,
            },
            InlineAsmOperand::Const { value } => {
                let v = crate::constant::codegen_constant_operand(fx, value);
                if !v.layout().backend_repr.is_scalar() {
                    return false;
                }
                let v = v.load_scalar(fx);
                let Some(&InstData::Iconst { imm, .. }) = fx.bcx.func.value_inst_data(v) else {
                    return false;
                };
                Op::Text(imm.to_string())
            }
            InlineAsmOperand::SymFn { value } => {
                let ty = fx.monomorphize(value.const_.ty());
                let &rustc_middle::ty::FnDef(def_id, args) = ty.kind() else {
                    return false;
                };
                let Some(args) = args.no_bound_vars() else {
                    return false;
                };
                let f = rustc_middle::ty::Instance::expect_resolve(
                    fx.tcx,
                    rustc_middle::ty::TypingEnv::fully_monomorphized(),
                    def_id,
                    args,
                    value.span,
                );
                let name = crate::instance_symbol_name(fx.tcx, f);
                let text = crate::asm_symbol_name(name, darwin);
                syms.push(inline::Sym { text: text.clone(), name: name.to_string(), target: inline::SymTarget::Fn(f) });
                Op::Text(text)
            }
            InlineAsmOperand::SymStatic { def_id } => {
                if fx.tcx.is_thread_local_static(*def_id) {
                    return false;
                }
                let name = crate::instance_symbol_name(fx.tcx, rustc_middle::ty::Instance::mono(fx.tcx, *def_id));
                let text = crate::asm_symbol_name(name, darwin);
                syms.push(inline::Sym { text: text.clone(), name: name.to_string(), target: inline::SymTarget::Static(*def_id) });
                Op::Text(text)
            }
            InlineAsmOperand::Label { .. } => return false,
        };
        ops.push(parsed);
    }
    if !allocate_pending(&mut ops, pending, early_used, late_used) {
        return false;
    }
    let att = options.contains(InlineAsmOptions::ATT_SYNTAX);
    let mut body = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => body.push_str(s),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx,
                modifier,
                ..
            } => match &ops[*operand_idx] {
                Op::Reg(r) => {
                    let Some(name) = r.name(*modifier) else {
                        return false;
                    };
                    if att {
                        body.push('%');
                    }
                    body.push_str(&name);
                }
                Op::Text(t) => body.push_str(t),
                Op::Ignored => return false,
            },
        }
    }
    let inputs: Vec<_> = operands
        .iter()
        .map(|o| {
            matches!(
                o,
                InlineAsmOperand::In { .. } | InlineAsmOperand::InOut { .. }
            )
        })
        .collect();
    let outputs: Vec<_> = operands
        .iter()
        .map(|o| {
            matches!(
                o,
                InlineAsmOperand::Out { place: Some(_), .. }
                    | InlineAsmOperand::InOut {
                        out_place: Some(_),
                        ..
                    }
            )
        })
        .collect();
    // std's Windows fast-fail template spells the immediate with LLVM's
    // dollar escaping. GAS Intel syntax takes the unprefixed immediate.
    if win64 && !att && body.trim() == "int $$0x29" {
        body = "int 0x29".into();
    }
    let reason = match inline::codegen(fx, &body, att, &ops, operands, options, &syms) {
        inline::Outcome::Inlined => return true,
        inline::Outcome::Failed => return false,
        inline::Outcome::OutOfLine(_) if !allow_wrapper => return false,
        inline::Outcome::OutOfLine(reason) => reason,
    };
    // Out of line, `rsp`, `rbp` and the current address would be the wrapper's.
    if inline::reads_frame(&body) {
        fx.tcx.dcx().span_fatal(
            span,
            format!("rustc_codegen_forge cannot emit this `asm!` in place ({reason}), and it reads rsp, rbp or a rip-relative address that a wrapper function would change"),
        );
    }
    for s in &syms {
        fx.mcx.asm_syms.push(s.name.clone());
    }
    let w = wrapper(&body, &ops, &inputs, &outputs, att, win64);
    let hash = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        w.hash(&mut h);
        h.finish()
    };
    let name = format!("__forge_asm_x86_{hash:016x}");
    let sym = if darwin {
        format!("_{name}")
    } else {
        name.clone()
    };
    let text = if win64 {
        coff_wrapper(&sym, &w, fx.tcx.sess.target.is_like_msvc)
    } else if darwin {
        format!(
            "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{w}"
        )
    } else {
        format!(
            "\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
        )
    };
    let buf = fx.create_stack_slot(16 * ops.len().max(1) as u32, 16);
    let mut outs = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let Op::Reg(r) = ops[i] else { continue };
        let (input, output) = match op {
            InlineAsmOperand::In { value, .. } => (Some(value), None),
            InlineAsmOperand::InOut {
                in_value,
                out_place,
                ..
            } => (Some(in_value), *out_place),
            InlineAsmOperand::Out { place, .. } => (None, *place),
            _ => (None, None),
        };
        if let Some(value) = input {
            let v = codegen_operand(fx, value);
            let Some((carrier, mut v)) = to_carrier(fx, v, r.class()) else {
                return false;
            };
            if !r.vector && carrier != Type::I64 {
                v = fx.bcx.int_cast(v, Type::I64, false);
            }
            if r.vector && carrier != Type::V128 {
                let z = zero(fx, Type::V128);
                buf.offset_i64(fx, 16 * i as i64)
                    .store(fx, z, forge_ir::MemFlags::default());
            }
            buf.offset_i64(fx, 16 * i as i64)
                .store(fx, v, forge_ir::MemFlags::default());
        }
        if let Some(place) = output {
            let place = codegen_place(fx, place);
            let Some(carrier) = carrier_of(fx, place.layout(), r.class()) else {
                return false;
            };
            outs.push((i, carrier, place));
        }
    }
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        fx.mcx.asm.push((name.clone(), text));
    }
    let addr = buf.get_addr(fx);
    fx.lib_call(&name, &[Type::I64], &[], &[addr]);
    for (i, carrier, place) in outs {
        let v = buf
            .offset_i64(fx, 16 * i as i64)
            .load(fx, carrier, forge_ir::MemFlags::default());
        let v = from_carrier(fx, v, place.layout());
        place.write_cvalue(fx, CValue::by_val(v, place.layout()));
    }
    true
}

#[path = "asm_x86_inline.rs"]
mod inline;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn win64_helpers_live_in_a_discard_comdat() {
        let msvc = coff_wrapper("__forge_asm_x86_1", "\tret", true);
        assert!(msvc.starts_with("\t.section .text$__forge_asm_x86_1,\"xr\",discard,__forge_asm_x86_1\n"), "{msvc}");
        assert!(!msvc.contains(".linkonce"), "{msvc}");
        let gnu = coff_wrapper("__forge_asm_x86_1", "\tret", false);
        assert!(gnu.starts_with("\t.section .text$__forge_asm_x86_1,\"xr\"\n\t.linkonce discard\n"), "{gnu}");
        for text in [msvc, gnu] {
            assert!(text.contains("\t.seh_proc __forge_asm_x86_1\n__forge_asm_x86_1:\n\tret\n\t.seh_endproc\n"), "{text}");
        }
    }
    #[test]
    fn register_aliases_and_modifiers() {
        assert_eq!(explicit("ax"), explicit("eax"));
        assert_eq!(explicit("dx"), explicit("rdx"));
        assert_eq!(
            explicit("r11").unwrap().name(Some('e')).as_deref(),
            Some("r11d")
        );
        assert_eq!(
            explicit("cx").unwrap().name(Some('h')).as_deref(),
            Some("ch")
        );
        assert!(explicit("r12").unwrap().name(Some('h')).is_none());
        assert!(explicit("rsp").is_none() && explicit("rbp").is_none());
        assert!(explicit("ah").is_none());
    }
    #[test]
    fn division_wrapper_stages_outputs_and_preserves_callee_saves() {
        let regs = ["r10", "rdx", "rax", "rdi", "r12"].map(|n| Op::Reg(explicit(n).unwrap()));
        let w = wrapper(
            "div r10",
            &regs,
            &[true, true, true, true, false],
            &[false, true, true, true, true],
            false, false,
        );
        assert!(
            w.find("mov rdx, qword ptr [rdi + 16]").unwrap()
                < w.find("mov rdi, qword ptr [rdi + 48]").unwrap()
        );
        let reload = w.find("mov rax, qword ptr [rbp - 8]").unwrap();
        for r in ["rdx", "rax", "rdi", "r12"] {
            assert!(w[..reload].contains(&format!("], {r}")));
        }
        assert!(w.contains("mov qword ptr [rbp - 16], r12"));
        assert!(w.contains("mov r12, qword ptr [rbp - 16]"));
        assert!(w.contains(".cfi_startproc") && w.contains(".cfi_endproc"));
    }
    #[test]
    fn explicit_clobbers_alias_and_ignore_soundly() {
        // High-byte GPR clobbers map to exact GPRS table indices: [rax, rcx, rdx, rbx].
        for (high, full, idx) in [("ah", "rax", 0), ("ch", "rcx", 1), ("dh", "rdx", 2), ("bh", "rbx", 3)] {
            assert_eq!(GPRS[idx], full);
            assert!(explicit(high).is_none());
            assert_eq!(
                explicit_clobber(high),
                Some(Some(Reg { vector: false, n: idx as u32, byte: false }))
            );
        }
        // ymm0..15 and zmm0..15 alias xmm0..15 as clobbers, never as value operands.
        for n in 0..16u32 {
            let xmm = Reg { vector: true, n, byte: false };
            for prefix in ["ymm", "zmm"] {
                let name = format!("{prefix}{n}");
                assert!(explicit(&name).is_none(), "{name} must not be a value operand");
                assert_eq!(explicit_clobber(&name), Some(Some(xmm)));
            }
        }
        // Upper AVX-512, x87, MMX, mask and tile clobbers are non-aliasing caller-saved.
        for n in 16..32u32 {
            for prefix in ["xmm", "ymm", "zmm"] {
                let name = format!("{prefix}{n}");
                assert!(explicit(&name).is_none());
                assert_eq!(explicit_clobber(&name), Some(None));
            }
        }
        for n in 0..8u32 {
            for name in [format!("st({n})"), format!("mm{n}"), format!("k{n}"), format!("tmm{n}")] {
                assert!(explicit(&name).is_none());
                assert_eq!(explicit_clobber(&name), Some(None));
            }
        }
        // Frame registers and out-of-range / invalid names are rejected.
        for bad in [
            "rsp", "rbp", "rip", "xmm32", "ymm32", "zmm32", "st(8)", "st", "mm8", "k8", "tmm8",
            "ymm+0", "xmm-1", "foo", "",
        ] {
            assert_eq!(explicit_clobber(bad), None, "{bad} must be rejected");
        }
    }
    #[test]
    fn win64_wrapper_saves_xmm6_for_wide_vector_clobber_without_loads_or_stores() {
        for clobber in ["ymm6", "zmm6"] {
            let reg = explicit_clobber(clobber).unwrap().unwrap();
            let ops = [Op::Reg(reg)];
            let w = wrapper("vpxor ymm6, ymm6, ymm6", &ops, &[false], &[false], false, true);
            assert!(w.contains("movdqu xmmword ptr [rbp - "), "{w}");
            assert!(w.contains(", xmm6\n\t.seh_savexmm xmm6, "), "{w}");
            assert!(w.contains("movdqu xmm6, xmmword ptr [rbp - "), "{w}");
            assert!(!w.contains("[rcx + "), "clobber must not emit input load: {w}");
            assert!(!w.contains("mov rax, qword ptr [rbp - 8]"), "clobber must not emit output writeback: {w}");
        }
    }
    #[test]
    fn phase_aware_allocation_respects_early_clobbers_and_allows_clobber_abi_inputs() {
        // Early ymm0 clobber blocks xmm0 for in(xmm_reg).
        let mut early = [0u32; 2];
        let mut late = [0u32; 2];
        let ymm0 = explicit_clobber("ymm0").unwrap().unwrap();
        mark_used(ymm0, true, true, &mut early, &mut late);
        let mut ops = vec![Op::Ignored, Op::Reg(ymm0)];
        assert!(allocate_pending(
            &mut ops,
            vec![Pending { idx: 0, vector: true, byte: false, abcd: false, early: true, late: false }],
            early,
            late,
        ));
        assert_eq!(ops[0], Op::Reg(Reg { vector: true, n: 1, byte: false }));

        // Late clobbers on all xmm0..15 (as from clobber_abi("C")) still allow in(xmm_reg)
        // operands without colliding with explicit in("xmm0").
        let mut early = [0u32; 2];
        let mut late = [0u32; 2];
        let xmm0 = explicit("xmm0").unwrap();
        mark_used(xmm0, true, false, &mut early, &mut late);
        for n in 0..16u32 {
            mark_used(Reg { vector: true, n, byte: false }, false, true, &mut early, &mut late);
        }
        let mut ops = vec![Op::Reg(xmm0), Op::Ignored, Op::Ignored];
        assert!(allocate_pending(
            &mut ops,
            vec![
                Pending { idx: 1, vector: true, byte: false, abcd: false, early: true, late: false },
                Pending { idx: 2, vector: true, byte: false, abcd: false, early: true, late: false },
            ],
            early,
            late,
        ));
        assert_eq!(ops[1], Op::Reg(Reg { vector: true, n: 1, byte: false }));
        assert_eq!(ops[2], Op::Reg(Reg { vector: true, n: 2, byte: false }));
    }
}

/// The MinGW x64 Rust target guarantees cmpxchg16b. Write the observed
/// pair back to expected on both paths, just like the outlined AArch64 CAS.
pub(crate) fn win64_compare_exchange_128(fx: &mut FunctionCx<'_, '_, '_>, ptr: Value, expected: Value, desired: Value) {
    const NAME: &str = "__forge_win64_cmpxchg16b";
    if !fx.mcx.asm.iter().any(|(name, _)| name == NAME) {
        let body = r#"
    .intel_syntax noprefix
    push rbx
    .seh_pushreg rbx
    .seh_endprologue
    mov r10, rcx
    mov r11, rdx
    mov rax, [r11]
    mov rdx, [r11 + 8]
    mov rbx, [r8]
    mov rcx, [r8 + 8]
    lock cmpxchg16b [r10]
    mov [r11], rax
    mov [r11 + 8], rdx
    pop rbx
    ret
    .att_syntax prefix
"#;
        fx.mcx.asm.push((NAME.into(), coff_wrapper(NAME, body, fx.tcx.sess.target.is_like_msvc)));
    }
    fx.lib_call(NAME, &[Type::PTR; 3], &[], &[ptr, expected, desired]);
}

/// Conversion of contiguous half/float lanes. Extension needs baseline x86
/// only; explicit F16C truncation uses packed chunks and a bounded scalar tail.
fn f16_body(from_half: bool, lanes: u64, rounding: u8, win64: bool) -> String {
    let mut s = String::from("\t.intel_syntax noprefix\n");
    let (src, dst, end) = if win64 {
        s.push_str("\t.seh_endprologue\n\tmov r10, rcx\n\tmov r11, rdx\n");
        ("r10", "r11", "")
    } else {
        s.push_str("\t.cfi_startproc\n");
        ("rdi", "rsi", "\t.cfi_endproc\n")
    };
    if from_half {
        // Baseline x86-64: simd_cast does not itself promise F16C. Every
        // binary16 value is exactly representable in f32; normalize the
        // ten-bit subnormal significand with BSR and preserve NaN payloads.
        let _ = writeln!(
            s,
            "\txor r9d, r9d\n2:\n\tmovzx eax, word ptr [{src} + r9*2]\n\tmov edx, eax\n\tand edx, 32768\n\tshl edx, 16\n\tand eax, 32767\n\tcmp eax, 31744\n\tjae 4f\n\tcmp eax, 1024\n\tjb 3f\n\tshl eax, 13\n\tadd eax, 939524096\n\tjmp 6f\n3:\n\ttest eax, eax\n\tjz 6f\n\tbsr ecx, eax\n\tlea r8d, [rcx + 103]\n\tshl r8d, 23\n\tneg ecx\n\tadd ecx, 23\n\tshl eax, cl\n\tand eax, 8388607\n\tor eax, r8d\n\tjmp 6f\n4:\n\tand eax, 1023\n\tshl eax, 13\n\tor eax, 2139095040\n6:\n\tor eax, edx\n\tmov dword ptr [{dst} + r9*4], eax\n\tinc r9\n\tcmp r9, {lanes}\n\tjb 2b\n\tret\n{end}\t.att_syntax prefix"
        );
        return s;
    }
    let mut i = 0;
    while i + 4 <= lanes {
        let _ = writeln!(s, "\tvmovups xmm0, xmmword ptr [{src} + {}]\n\tvcvtps2ph xmm0, xmm0, {rounding}\n\tvmovq qword ptr [{dst} + {}], xmm0", i * 4, i * 2);
        i += 4;
    }
    while i < lanes {
        let _ = writeln!(s, "\tvmovss xmm0, dword ptr [{src} + {}]\n\tvcvtps2ph xmm0, xmm0, {rounding}\n\tvmovd eax, xmm0\n\tmov word ptr [{dst} + {}], ax", i * 4, i * 2);
        i += 1;
    }
    let _ = writeln!(s, "\tvzeroupper\n\tret\n{end}\t.att_syntax prefix\n");
    s
}

pub(crate) fn f16_convert(
    fx: &mut FunctionCx<'_, '_, '_>,
    from_half: bool,
    lanes: u64,
    rounding: u8,
    src: Value,
    dst: Value,
) {
    let name = format!(
        "__forge_f16_{}_{}_{rounding}",
        if from_half { "extend" } else { "truncate" },
        lanes
    );
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        let win64 = crate::is_win64(&fx.tcx.sess.target);
        let w = f16_body(from_half, lanes, rounding, win64);
        let darwin = fx.tcx.sess.target.is_like_darwin;
        let sym = if darwin {
            format!("_{name}")
        } else {
            name.clone()
        };
        let text = if win64 {
            coff_wrapper(&sym, &w, fx.tcx.sess.target.is_like_msvc)
        } else if darwin {
            format!(
                "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{w}"
            )
        } else {
            format!(
                "\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
            )
        };
        fx.mcx.asm.push((name.clone(), text));
    }
    fx.lib_call(&name, &[Type::PTR, Type::PTR], &[], &[src, dst]);
}

#[cfg(test)]
mod half_tests {
    use super::*;
    #[test]
    fn half_conversion_chunks_tails_and_rounding() {
        for lanes in 1..=9 {
            let s = f16_body(true, lanes, 0, false);
            assert!(!s.contains("vcvtph2ps"));
            assert!(s.contains("word ptr [rdi + r9*2]"));
            assert!(s.contains(&format!("cmp r9, {lanes}")));
            let s = f16_body(false, lanes, 3, false);
            assert_eq!(
                s.matches("vcvtps2ph xmm0, xmm0, 3").count() as u64,
                lanes / 4 + lanes % 4
            );
            if lanes % 4 != 0 {
                assert!(s.contains(&format!("mov word ptr [rsi + {}], ax", (lanes - 1) * 2)));
            }
        }
    }
}
