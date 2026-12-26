//! Post-link WebAssembly bytecode peephole, stackification, control-flow
//! cleanup, suffix-factoring, and local-recoloring pass for [`crate::shrink`].
//!
//! Every transformation preserves exact WebAssembly semantics (including
//! 32-bit unsigned memory offset wraparound, trap order, evaluation order,
//! NaN behavior, and the `check_no_branch_to_if` invariant) and only commits a
//! rewritten body when it strictly improves encoded size (or matches size with
//! fewer instructions).

use smallvec::SmallVec;

use crate::encode::{ValType, op, sleb32, sleb64, uleb32};
use crate::locals::{Ctl, CtlOp, LocalOp, LocalOpKind};

/// Signature arity `(num_params, num_results)` of a Wasm function type.
#[derive(Copy, Clone, Debug)]
pub(crate) struct FuncArity {
    pub params: usize,
    pub results: usize,
}

/// Decoded block type (only single-byte void or valtype forms are optimized).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum BlockTy {
    Void,
    Val(ValType),
}

impl BlockTy {
    #[inline]
    fn byte(self) -> u8 {
        match self {
            Self::Void => op::BLOCK_VOID,
            Self::Val(vt) => vt as u8,
        }
    }
    #[inline]
    fn arity(self) -> usize {
        match self {
            Self::Void => 0,
            Self::Val(_) => 1,
        }
    }
}

/// Compact decoded representation of one WebAssembly instruction.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum WInst {
    Unreachable,
    Nop,
    Block(BlockTy),
    Loop(BlockTy),
    If(BlockTy),
    Else,
    End,
    Br(u32),
    BrIf(u32),
    BrTable(SmallVec<[u32; 4]>, u32),
    Return,
    Call(u32),
    ReturnCall(u32),
    Drop,
    Select,
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    GlobalGet(u32),
    GlobalSet(u32),
    Load {
        opc: u8,
        align: u32,
        mem: Option<u32>,
        offset: u64,
    },
    Store {
        opc: u8,
        align: u32,
        mem: Option<u32>,
        offset: u64,
    },
    I32Const(i32),
    I64Const(i64),
    F32Const([u8; 4]),
    F64Const([u8; 8]),
    /// Single-byte numeric/comparison/conversion opcode (`0x45..=0xC4`).
    Plain(u8),
    /// Any other decoded non-control instruction with known stack effect
    /// `(pops, pushes)` (e.g. `call_indirect`, `memory.size`, `0xFC`, `0xFD`, `0xFE`).
    Opaque {
        bytes: SmallVec<[u8; 8]>,
        pops: u8,
        pushes: u8,
        is_exit: bool,
    },
}

fn valtype_from_byte(b: u8) -> Option<ValType> {
    match b {
        0x7F => Some(ValType::I32),
        0x7E => Some(ValType::I64),
        0x7D => Some(ValType::F32),
        0x7C => Some(ValType::F64),
        0x7B => Some(ValType::V128),
        _ => None,
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    #[inline]
    fn done(&self) -> bool {
        self.p >= self.b.len()
    }
    #[inline]
    fn byte(&mut self) -> Option<u8> {
        let v = *self.b.get(self.p)?;
        self.p += 1;
        Some(v)
    }
    #[inline]
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len())?;
        let s = &self.b[self.p..end];
        self.p = end;
        Some(s)
    }
    fn u64(&mut self) -> Option<u64> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.byte()?;
            if i == 9 && (b & 0x7F) > 1 {
                return None;
            }
            v |= ((b & 0x7F) as u64).checked_shl(7 * i).unwrap_or(0);
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn u32(&mut self) -> Option<u32> {
        u32::try_from(self.u64()?).ok()
    }
    fn sleb(&mut self) -> Option<i128> {
        let mut v: i128 = 0;
        let mut shift = 0;
        loop {
            let b = self.byte()?;
            v |= ((b & 0x7F) as i128) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if b & 0x40 != 0 {
                    v |= -1i128 << shift;
                }
                return Some(v);
            }
            if shift >= 70 {
                return None;
            }
        }
    }
}

/// Decode a function body into `(non_param_locals, instrs)` (excluding the
/// final function-closing `end`). Returns `None` if the body uses features this
/// optimizer intentionally leaves untouched (e.g. `try_table`, multi-value
/// block type indices, reference types).
fn decode_body(
    body: &[u8],
    type_arities: &[FuncArity],
) -> Option<(Vec<ValType>, Vec<WInst>)> {
    let mut r = Reader { b: body, p: 0 };
    let groups = r.u32()?;
    let mut locals = Vec::new();
    for _ in 0..groups {
        let n = r.u32()? as usize;
        let vt = valtype_from_byte(r.byte()?)?;
        if locals.len().saturating_add(n) > 8192 {
            return None;
        }
        locals.resize(locals.len() + n, vt);
    }

    let mut instrs = Vec::with_capacity(body.len() / 2);
    let mut depth = 0usize;
    while !r.done() {
        let start = r.p;
        let opc = r.byte()?;
        let inst = match opc {
            0x00 => WInst::Unreachable,
            0x01 => WInst::Nop,
            0x02..=0x04 => {
                let bt_byte = r.byte()?;
                let bt = if bt_byte == op::BLOCK_VOID {
                    BlockTy::Void
                } else {
                    BlockTy::Val(valtype_from_byte(bt_byte)?)
                };
                depth += 1;
                match opc {
                    0x02 => WInst::Block(bt),
                    0x03 => WInst::Loop(bt),
                    _ => WInst::If(bt),
                }
            }
            0x05 => WInst::Else,
            0x0B => {
                if depth == 0 {
                    if !r.done() {
                        return None;
                    }
                    break;
                }
                depth -= 1;
                WInst::End
            }
            0x0C => WInst::Br(r.u32()?),
            0x0D => WInst::BrIf(r.u32()?),
            0x0E => {
                let n = r.u32()? as usize;
                let mut targets = SmallVec::with_capacity(n);
                for _ in 0..n {
                    targets.push(r.u32()?);
                }
                let def = r.u32()?;
                WInst::BrTable(targets, def)
            }
            0x0F => WInst::Return,
            0x10 => WInst::Call(r.u32()?),
            0x12 => WInst::ReturnCall(r.u32()?),
            0x11 | 0x13 => {
                let tidx = r.u32()? as usize;
                let _tbl = r.u32()?;
                let arity = *type_arities.get(tidx)?;
                let pops = u8::try_from(arity.params.checked_add(1)?).ok()?;
                let pushes = u8::try_from(arity.results).ok()?;
                WInst::Opaque {
                    bytes: SmallVec::from_slice(&body[start..r.p]),
                    pops,
                    pushes,
                    is_exit: opc == 0x13,
                }
            }
            0x1A => WInst::Drop,
            0x1B => WInst::Select,
            0x20 => WInst::LocalGet(r.u32()?),
            0x21 => WInst::LocalSet(r.u32()?),
            0x22 => WInst::LocalTee(r.u32()?),
            0x23 => WInst::GlobalGet(r.u32()?),
            0x24 => WInst::GlobalSet(r.u32()?),
            0x28..=0x35 => {
                let align = r.u32()?;
                let mem = if align & 0x40 != 0 { Some(r.u32()?) } else { None };
                let offset = r.u64()?;
                WInst::Load { opc, align, mem, offset }
            }
            0x36..=0x3E => {
                let align = r.u32()?;
                let mem = if align & 0x40 != 0 { Some(r.u32()?) } else { None };
                let offset = r.u64()?;
                WInst::Store { opc, align, mem, offset }
            }
            0x3F => {
                let _m = r.u32()?;
                WInst::Opaque { bytes: SmallVec::from_slice(&body[start..r.p]), pops: 0, pushes: 1, is_exit: false }
            }
            0x40 => {
                let _m = r.u32()?;
                WInst::Opaque { bytes: SmallVec::from_slice(&body[start..r.p]), pops: 1, pushes: 1, is_exit: false }
            }
            0x41 => {
                let v = i32::try_from(r.sleb()?).ok()?;
                WInst::I32Const(v)
            }
            0x42 => {
                let v = i64::try_from(r.sleb()?).ok()?;
                WInst::I64Const(v)
            }
            0x43 => {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(r.take(4)?);
                WInst::F32Const(arr)
            }
            0x44 => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(r.take(8)?);
                WInst::F64Const(arr)
            }
            0x45..=0xC4 => WInst::Plain(opc),
            0xFC => {
                let sub = r.u32()?;
                let (pops, pushes) = match sub {
                    0..=7 => (1, 1),
                    8 => {
                        r.u32()?;
                        r.u32()?;
                        (3, 0)
                    }
                    9 => {
                        r.u32()?;
                        (0, 0)
                    }
                    10 => {
                        r.u32()?;
                        r.u32()?;
                        (3, 0)
                    }
                    11 => {
                        r.u32()?;
                        (3, 0)
                    }
                    _ => return None,
                };
                WInst::Opaque { bytes: SmallVec::from_slice(&body[start..r.p]), pops, pushes, is_exit: false }
            }
            _ => return None,
        };
        instrs.push(inst);
    }
    if depth != 0 {
        return None;
    }
    Some((locals, instrs))
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum StackFrameKind {
    Func,
    Block,
    Loop,
    If,
}

#[derive(Copy, Clone, Debug)]
struct StackFrame {
    kind: StackFrameKind,
    start_arity: usize,
    end_arity: usize,
    height: usize,
    unreachable: bool,
    has_else: bool,
}

impl StackFrame {
    #[inline]
    fn label_arity(self) -> usize {
        match self.kind {
            StackFrameKind::Loop => self.start_arity,
            StackFrameKind::Func | StackFrameKind::Block | StackFrameKind::If => self.end_arity,
        }
    }
}

#[inline]
fn is_any_valtype_byte(b: u8) -> bool {
    matches!(b, 0x7F | 0x7E | 0x7D | 0x7C | 0x7B | 0x70 | 0x6F | 0x69)
}

#[inline]
fn stack_pop_n(height: &mut usize, frame: &StackFrame, n: usize) -> bool {
    let Some(need) = frame.height.checked_add(n) else {
        return false;
    };
    if *height >= need {
        *height -= n;
        true
    } else if frame.unreachable {
        *height = frame.height;
        true
    } else {
        false
    }
}

#[inline]
fn stack_push_n(height: &mut usize, n: usize) -> bool {
    let Some(next) = height.checked_add(n) else {
        return false;
    };
    *height = next;
    true
}

/// Conservative raw-byte WebAssembly operand-stack-height checker.
///
/// Tracks exact operand stack heights and control frames (including polymorphic
/// stacks after `unreachable`/`br`/`br_table`/`return`/`return_call*`, and
/// empty, single-valtype, and type-indexed block types). Bails out (`false`) on
/// any unknown/unrecognized opcode or stack imbalance.
///
/// When `require_no_excess_branches` is `true`, also returns `false` if ANY
/// branch (`br`, `br_if`, `br_table`, `return`, `return_call`,
/// `return_call_indirect`) has operand stack height above the target frame's
/// entry height strictly greater than the target label's arity (meaning the
/// branch would silently discard extra operands on the stack).
pub(crate) fn check_body_stack_heights(
    body: &[u8],
    result_count: usize,
    type_arities: &[FuncArity],
    func_arities: &[FuncArity],
    require_no_excess_branches: bool,
) -> bool {
    let mut r = Reader { b: body, p: 0 };
    let Some(groups) = r.u32() else { return false };
    for _ in 0..groups {
        if r.u32().is_none() {
            return false;
        }
        let Some(vt) = r.byte() else { return false };
        if !is_any_valtype_byte(vt) {
            return false;
        }
    }

    let mut frames: Vec<StackFrame> = vec![StackFrame {
        kind: StackFrameKind::Func,
        start_arity: 0,
        end_arity: result_count,
        height: 0,
        unreachable: false,
        has_else: false,
    }];
    let mut height: usize = 0;

    macro_rules! skip_memarg {
        () => {{
            let Some(align) = r.u32() else { return false };
            if align & 0x40 != 0 && r.u32().is_none() {
                return false;
            }
            if r.u64().is_none() {
                return false;
            }
        }};
    }

    macro_rules! pop {
        ($n:expr) => {{
            let Some(cur) = frames.last() else { return false };
            if !stack_pop_n(&mut height, cur, $n) {
                return false;
            }
        }};
    }

    macro_rules! push {
        ($n:expr) => {{
            if !stack_push_n(&mut height, $n) {
                return false;
            }
        }};
    }

    while !r.done() {
        let Some(opc) = r.byte() else { return false };
        match opc {
            0x00 => {
                // unreachable
                let Some(cur) = frames.last_mut() else { return false };
                cur.unreachable = true;
                height = cur.height;
            }
            0x01 => {} // nop
            0x02..=0x04 => {
                // block / loop / if
                let Some(&b) = body.get(r.p) else { return false };
                let (start_arity, end_arity) = if b == op::BLOCK_VOID {
                    r.p += 1;
                    (0, 0)
                } else if is_any_valtype_byte(b) {
                    r.p += 1;
                    (0, 1)
                } else {
                    let Some(s) = r.sleb() else { return false };
                    if s < 0 {
                        return false;
                    }
                    let Ok(tidx) = usize::try_from(s) else { return false };
                    let Some(a) = type_arities.get(tidx) else { return false };
                    (a.params, a.results)
                };
                if opc == 0x04 {
                    pop!(1);
                }
                pop!(start_arity);
                let kind = match opc {
                    0x02 => StackFrameKind::Block,
                    0x03 => StackFrameKind::Loop,
                    _ => StackFrameKind::If,
                };
                frames.push(StackFrame {
                    kind,
                    start_arity,
                    end_arity,
                    height,
                    unreachable: false,
                    has_else: false,
                });
                push!(start_arity);
            }
            0x05 => {
                // else
                let Some(cur) = frames.last_mut() else { return false };
                if cur.kind != StackFrameKind::If || cur.has_else {
                    return false;
                }
                let end_arity = cur.end_arity;
                let start_arity = cur.start_arity;
                let base = cur.height;
                if !stack_pop_n(&mut height, cur, end_arity) {
                    return false;
                }
                if height != base {
                    return false;
                }
                cur.has_else = true;
                cur.unreachable = false;
                push!(start_arity);
            }
            0x0B => {
                // end
                let Some(frame) = frames.pop() else { return false };
                if frame.kind == StackFrameKind::If && !frame.has_else && frame.start_arity != frame.end_arity {
                    return false;
                }
                if !stack_pop_n(&mut height, &frame, frame.end_arity) {
                    return false;
                }
                if height != frame.height {
                    return false;
                }
                push!(frame.end_arity);
                if frames.is_empty() {
                    return r.done();
                }
            }
            0x0C => {
                // br
                let Some(d) = r.u32() else { return false };
                let Some(t_idx) = frames.len().checked_sub(1 + d as usize) else { return false };
                let target_height = frames[t_idx].height;
                let label_arity = frames[t_idx].label_arity();
                pop!(label_arity);
                let Some(cur) = frames.last_mut() else { return false };
                if require_no_excess_branches {
                    if !cur.unreachable && height > target_height {
                        return false;
                    }
                    if cur.unreachable && height > cur.height {
                        return false;
                    }
                }
                cur.unreachable = true;
                height = cur.height;
            }
            0x0D => {
                // br_if
                let Some(d) = r.u32() else { return false };
                let Some(t_idx) = frames.len().checked_sub(1 + d as usize) else { return false };
                let target_height = frames[t_idx].height;
                let label_arity = frames[t_idx].label_arity();
                pop!(1);
                pop!(label_arity);
                let Some(cur) = frames.last() else { return false };
                if require_no_excess_branches {
                    if !cur.unreachable && height > target_height {
                        return false;
                    }
                    if cur.unreachable && height > cur.height {
                        return false;
                    }
                }
                push!(label_arity);
            }
            0x0E => {
                // br_table
                let Some(n) = r.u32() else { return false };
                let n = n as usize;
                let mut targets: SmallVec<[u32; 8]> = SmallVec::with_capacity(n.min(64));
                for _ in 0..n {
                    let Some(d) = r.u32() else { return false };
                    targets.push(d);
                }
                let Some(def) = r.u32() else { return false };
                pop!(1);
                let Some(def_idx) = frames.len().checked_sub(1 + def as usize) else { return false };
                let arity = frames[def_idx].label_arity();
                for &d in &targets {
                    let Some(t_idx) = frames.len().checked_sub(1 + d as usize) else { return false };
                    if frames[t_idx].label_arity() != arity {
                        return false;
                    }
                }
                pop!(arity);
                let Some(cur_unr) = frames.last().map(|f| f.unreachable) else { return false };
                let Some(cur_base) = frames.last().map(|f| f.height) else { return false };
                if require_no_excess_branches {
                    if !cur_unr {
                        for &d in targets.iter().chain(std::iter::once(&def)) {
                            let t_idx = frames.len() - 1 - d as usize;
                            if height > frames[t_idx].height {
                                return false;
                            }
                        }
                    } else if height > cur_base {
                        return false;
                    }
                }
                let Some(cur) = frames.last_mut() else { return false };
                cur.unreachable = true;
                height = cur.height;
            }
            0x0F => {
                // return
                let label_arity = frames[0].end_arity;
                pop!(label_arity);
                let Some(cur) = frames.last_mut() else { return false };
                if require_no_excess_branches {
                    if !cur.unreachable && height > 0 {
                        return false;
                    }
                    if cur.unreachable && height > cur.height {
                        return false;
                    }
                }
                cur.unreachable = true;
                height = cur.height;
            }
            0x10 => {
                // call
                let Some(f) = r.u32() else { return false };
                let Some(a) = func_arities.get(f as usize) else { return false };
                pop!(a.params);
                push!(a.results);
            }
            0x11 => {
                // call_indirect
                let Some(tidx) = r.u32() else { return false };
                if r.u32().is_none() {
                    return false;
                }
                let Some(a) = type_arities.get(tidx as usize) else { return false };
                let Some(pops) = a.params.checked_add(1) else { return false };
                pop!(pops);
                push!(a.results);
            }
            0x12 => {
                // return_call
                let Some(f) = r.u32() else { return false };
                let Some(a) = func_arities.get(f as usize) else { return false };
                if a.results != result_count {
                    return false;
                }
                pop!(a.params);
                let Some(cur) = frames.last_mut() else { return false };
                if require_no_excess_branches {
                    if !cur.unreachable && height > 0 {
                        return false;
                    }
                    if cur.unreachable && height > cur.height {
                        return false;
                    }
                }
                cur.unreachable = true;
                height = cur.height;
            }
            0x13 => {
                // return_call_indirect
                let Some(tidx) = r.u32() else { return false };
                if r.u32().is_none() {
                    return false;
                }
                let Some(a) = type_arities.get(tidx as usize) else { return false };
                if a.results != result_count {
                    return false;
                }
                let Some(pops) = a.params.checked_add(1) else { return false };
                pop!(pops);
                let Some(cur) = frames.last_mut() else { return false };
                if require_no_excess_branches {
                    if !cur.unreachable && height > 0 {
                        return false;
                    }
                    if cur.unreachable && height > cur.height {
                        return false;
                    }
                }
                cur.unreachable = true;
                height = cur.height;
            }
            0x1A => pop!(1), // drop
            0x1B => {
                // select
                pop!(3);
                push!(1);
            }
            0x1C => {
                // typed select
                let Some(n) = r.u32() else { return false };
                if n != 1 {
                    return false;
                }
                let Some(vt) = r.byte() else { return false };
                if !is_any_valtype_byte(vt) {
                    return false;
                }
                pop!(3);
                push!(1);
            }
            0x20 | 0x23 => {
                // local.get / global.get
                if r.u32().is_none() {
                    return false;
                }
                push!(1);
            }
            0x21 | 0x24 => {
                // local.set / global.set
                if r.u32().is_none() {
                    return false;
                }
                pop!(1);
            }
            0x22 | 0x25 => {
                // local.tee / table.get
                if r.u32().is_none() {
                    return false;
                }
                pop!(1);
                push!(1);
            }
            0x26 => {
                // table.set
                if r.u32().is_none() {
                    return false;
                }
                pop!(2);
            }
            0x28..=0x35 => {
                skip_memarg!();
                pop!(1);
                push!(1);
            }
            0x36..=0x3E => {
                skip_memarg!();
                pop!(2);
            }
            0x3F => {
                // memory.size
                if r.u32().is_none() {
                    return false;
                }
                push!(1);
            }
            0x40 => {
                // memory.grow
                if r.u32().is_none() {
                    return false;
                }
                pop!(1);
                push!(1);
            }
            0x41 | 0x42 => {
                if r.sleb().is_none() {
                    return false;
                }
                push!(1);
            }
            0x43 => {
                if r.take(4).is_none() {
                    return false;
                }
                push!(1);
            }
            0x44 => {
                if r.take(8).is_none() {
                    return false;
                }
                push!(1);
            }
            // Unary numeric/conversion/sign-ext ops (1 -> 1)
            0x45 | 0x50 | 0x67..=0x69 | 0x79..=0x7B | 0x8B..=0x91 | 0x99..=0x9F | 0xA7..=0xC4 => {
                pop!(1);
                push!(1);
            }
            // Binary numeric/comparison ops (2 -> 1)
            0x46..=0x4F | 0x51..=0x66 | 0x6A..=0x78 | 0x7C..=0x8A | 0x92..=0x98 | 0xA0..=0xA6 => {
                pop!(2);
                push!(1);
            }
            0xD0 => {
                // ref.null
                let Some(ht) = r.byte() else { return false };
                if !matches!(ht, 0x70 | 0x6F | 0x69) {
                    return false;
                }
                push!(1);
            }
            0xD1 => {
                // ref.is_null
                pop!(1);
                push!(1);
            }
            0xD2 => {
                // ref.func
                if r.u32().is_none() {
                    return false;
                }
                push!(1);
            }
            0xFC => {
                let Some(sub) = r.u32() else { return false };
                let (pops, pushes) = match sub {
                    0..=7 => (1, 1),
                    8 | 10 | 12 | 14 => {
                        if r.u32().is_none() || r.u32().is_none() {
                            return false;
                        }
                        (3, 0)
                    }
                    9 | 13 => {
                        if r.u32().is_none() {
                            return false;
                        }
                        (0, 0)
                    }
                    11 | 17 => {
                        if r.u32().is_none() {
                            return false;
                        }
                        (3, 0)
                    }
                    15 => {
                        if r.u32().is_none() {
                            return false;
                        }
                        (2, 1)
                    }
                    16 => {
                        if r.u32().is_none() {
                            return false;
                        }
                        (0, 1)
                    }
                    _ => return false,
                };
                pop!(pops);
                push!(pushes);
            }
            0xFD => {
                let Some(sub) = r.u32() else { return false };
                let (pops, pushes) = match sub {
                    0..=10 | 92 | 93 => {
                        skip_memarg!();
                        (1, 1)
                    }
                    11 => {
                        skip_memarg!();
                        (2, 0)
                    }
                    12 => {
                        if r.take(16).is_none() {
                            return false;
                        }
                        (0, 1)
                    }
                    13 => {
                        if r.take(16).is_none() {
                            return false;
                        }
                        (2, 1)
                    }
                    14 | 35..=76 | 78..=81 => (2, 1),
                    15..=20 | 77 | 83 => (1, 1),
                    21 | 22 | 24 | 25 | 27 | 29 | 31 | 33 => {
                        if r.byte().is_none() {
                            return false;
                        }
                        (1, 1)
                    }
                    23 | 26 | 28 | 30 | 32 | 34 => {
                        if r.byte().is_none() {
                            return false;
                        }
                        (2, 1)
                    }
                    82 | 0x105..=0x10C | 0x113 => (3, 1),
                    84..=87 => {
                        skip_memarg!();
                        if r.byte().is_none() {
                            return false;
                        }
                        (2, 1)
                    }
                    88..=91 => {
                        skip_memarg!();
                        if r.byte().is_none() {
                            return false;
                        }
                        (2, 0)
                    }
                    // Conservatively bail out on any other SIMD subopcode.
                    _ => return false,
                };
                pop!(pops);
                push!(pushes);
            }
            0xFE => {
                let Some(sub) = r.u32() else { return false };
                let (pops, pushes) = match sub {
                    0x00 | 0x1E..=0x47 => {
                        skip_memarg!();
                        (2, 1)
                    }
                    0x01 | 0x02 | 0x48..=0x4E => {
                        skip_memarg!();
                        (3, 1)
                    }
                    0x03 => {
                        if r.byte().is_none() {
                            return false;
                        }
                        (0, 0)
                    }
                    0x10..=0x16 => {
                        skip_memarg!();
                        (1, 1)
                    }
                    0x17..=0x1D => {
                        skip_memarg!();
                        (2, 0)
                    }
                    _ => return false,
                };
                pop!(pops);
                push!(pushes);
            }
            _ => return false,
        }
    }
    false
}

/// `(height_before, frame_base_before, unreachable_before)` of an instruction.
type InstHeight = (usize, usize, bool);

/// Compute the [`InstHeight`] of each instruction in a decoded `WInst` stream.
/// Returns `None` if invalid.
fn compute_inst_heights(
    instrs: &[WInst],
    func_arities: &[FuncArity],
    result_count: usize,
) -> Option<Vec<InstHeight>> {
    let mut frames: Vec<StackFrame> = vec![StackFrame {
        kind: StackFrameKind::Func,
        start_arity: 0,
        end_arity: result_count,
        height: 0,
        unreachable: false,
        has_else: false,
    }];
    let mut height: usize = 0;
    let mut out = Vec::with_capacity(instrs.len());

    for inst in instrs {
        let cur = *frames.last()?;
        out.push((height, cur.height, cur.unreachable));
        match inst {
            WInst::Unreachable => {
                let top = frames.last_mut()?;
                top.unreachable = true;
                height = top.height;
            }
            WInst::Block(bt) => {
                frames.push(StackFrame {
                    kind: StackFrameKind::Block,
                    start_arity: 0,
                    end_arity: bt.arity(),
                    height,
                    unreachable: false,
                    has_else: false,
                });
            }
            WInst::Loop(bt) => {
                frames.push(StackFrame {
                    kind: StackFrameKind::Loop,
                    start_arity: 0,
                    end_arity: bt.arity(),
                    height,
                    unreachable: false,
                    has_else: false,
                });
            }
            WInst::If(bt) => {
                if !stack_pop_n(&mut height, frames.last()?, 1) {
                    return None;
                }
                frames.push(StackFrame {
                    kind: StackFrameKind::If,
                    start_arity: 0,
                    end_arity: bt.arity(),
                    height,
                    unreachable: false,
                    has_else: false,
                });
            }
            WInst::Else => {
                let top = frames.last_mut()?;
                if top.kind != StackFrameKind::If || top.has_else {
                    return None;
                }
                let end_arity = top.end_arity;
                let base = top.height;
                if !stack_pop_n(&mut height, top, end_arity) || height != base {
                    return None;
                }
                top.has_else = true;
                top.unreachable = false;
            }
            WInst::End => {
                if frames.len() <= 1 {
                    return None;
                }
                let frame = frames.pop()?;
                if frame.kind == StackFrameKind::If && !frame.has_else && frame.end_arity != 0 {
                    return None;
                }
                if !stack_pop_n(&mut height, &frame, frame.end_arity) || height != frame.height {
                    return None;
                }
                if !stack_push_n(&mut height, frame.end_arity) {
                    return None;
                }
            }
            WInst::Br(d) => {
                let t_idx = frames.len().checked_sub(1 + *d as usize)?;
                let arity = frames[t_idx].label_arity();
                if !stack_pop_n(&mut height, frames.last()?, arity) {
                    return None;
                }
                let top = frames.last_mut()?;
                top.unreachable = true;
                height = top.height;
            }
            WInst::BrIf(d) => {
                let t_idx = frames.len().checked_sub(1 + *d as usize)?;
                let arity = frames[t_idx].label_arity();
                if !stack_pop_n(&mut height, frames.last()?, 1) {
                    return None;
                }
                if !stack_pop_n(&mut height, frames.last()?, arity) {
                    return None;
                }
                if !stack_push_n(&mut height, arity) {
                    return None;
                }
            }
            WInst::BrTable(ts, def) => {
                if !stack_pop_n(&mut height, frames.last()?, 1) {
                    return None;
                }
                let def_idx = frames.len().checked_sub(1 + *def as usize)?;
                let arity = frames[def_idx].label_arity();
                for &d in ts {
                    let t_idx = frames.len().checked_sub(1 + d as usize)?;
                    if frames[t_idx].label_arity() != arity {
                        return None;
                    }
                }
                if !stack_pop_n(&mut height, frames.last()?, arity) {
                    return None;
                }
                let top = frames.last_mut()?;
                top.unreachable = true;
                height = top.height;
            }
            WInst::Return => {
                if !stack_pop_n(&mut height, frames.last()?, result_count) {
                    return None;
                }
                let top = frames.last_mut()?;
                top.unreachable = true;
                height = top.height;
            }
            WInst::ReturnCall(f) => {
                let a = *func_arities.get(*f as usize)?;
                if a.results != result_count {
                    return None;
                }
                if !stack_pop_n(&mut height, frames.last()?, a.params) {
                    return None;
                }
                let top = frames.last_mut()?;
                top.unreachable = true;
                height = top.height;
            }
            WInst::Opaque { pops, pushes, is_exit: true, .. } => {
                if *pushes as usize != result_count {
                    return None;
                }
                if !stack_pop_n(&mut height, frames.last()?, *pops as usize) {
                    return None;
                }
                let top = frames.last_mut()?;
                top.unreachable = true;
                height = top.height;
            }
            other => {
                let (pops, pushes) = straight_line_effect(other, func_arities)?;
                if !stack_pop_n(&mut height, frames.last()?, pops) {
                    return None;
                }
                if !stack_push_n(&mut height, pushes) {
                    return None;
                }
            }
        }
    }
    if frames.len() != 1 {
        return None;
    }
    let func_frame = frames[0];
    if !stack_pop_n(&mut height, &func_frame, result_count) || height != 0 {
        return None;
    }
    Some(out)
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum VTy {
    Known(ValType),
    Any,
}

fn plain_op_types(opc: u8) -> Option<(ValType, Option<ValType>, ValType)> {
    use ValType::{F32, F64, I32, I64};
    Some(match opc {
        0x45 => (I32, None, I32),
        0x46..=0x4F => (I32, Some(I32), I32),
        0x50 => (I64, None, I32),
        0x51..=0x5A => (I64, Some(I64), I32),
        0x5B..=0x60 => (F32, Some(F32), I32),
        0x61..=0x66 => (F64, Some(F64), I32),
        0x67..=0x69 => (I32, None, I32),
        0x6A..=0x78 => (I32, Some(I32), I32),
        0x79..=0x7B => (I64, None, I64),
        0x7C..=0x8A => (I64, Some(I64), I64),
        0x8B..=0x91 => (F32, None, F32),
        0x92..=0x98 => (F32, Some(F32), F32),
        0x99..=0x9F => (F64, None, F64),
        0xA0..=0xA6 => (F64, Some(F64), F64),
        0xA7 => (I64, None, I32),
        0xA8..=0xA9 => (F32, None, I32),
        0xAA..=0xAB => (F64, None, I32),
        0xAC..=0xAD => (I32, None, I64),
        0xAE..=0xAF => (F32, None, I64),
        0xB0..=0xB1 => (F64, None, I64),
        0xB2..=0xB3 => (I32, None, F32),
        0xB4..=0xB5 => (I64, None, F32),
        0xB6 => (F64, None, F32),
        0xB7..=0xB8 => (I32, None, F64),
        0xB9..=0xBA => (I64, None, F64),
        0xBB => (F32, None, F64),
        0xBC => (F32, None, I32),
        0xBD => (F64, None, I64),
        0xBE => (I32, None, F32),
        0xBF => (I64, None, F64),
        0xC0..=0xC1 => (I32, None, I32),
        0xC2..=0xC4 => (I64, None, I64),
        _ => return None,
    })
}

/// Post-rewrite stack-balance and operand-type validation safety net.
///
/// Verifies exact WebAssembly stack balance, block-type matching, local bounds,
/// and operand types across every instruction, `else`, `end`, `br`, `br_if`,
/// `br_table`, and `return`. If this ever returns `false`, the caller discards
/// the rewrite and keeps the original body verbatim.
fn validate_rewritten_body(
    body: &[u8],
    param_types: &[ValType],
    result_types: &[ValType],
    type_arities: &[FuncArity],
    func_arities: &[FuncArity],
) -> bool {
    let result_count = result_types.len();
    let Some((locals, instrs)) = decode_body(body, type_arities) else {
        return false;
    };
    let mut all_locals = Vec::with_capacity(param_types.len() + locals.len());
    all_locals.extend_from_slice(param_types);
    all_locals.extend_from_slice(&locals);

    #[derive(Copy, Clone)]
    struct VFrame {
        kind: StackFrameKind,
        bt: BlockTy,
        height: usize,
        unreachable: bool,
        has_else: bool,
    }

    let mut frames: Vec<VFrame> = vec![VFrame {
        kind: StackFrameKind::Func,
        bt: BlockTy::Void,
        height: 0,
        unreachable: false,
        has_else: false,
    }];
    let mut stack: Vec<VTy> = Vec::new();

    let pop_ty = |stack: &mut Vec<VTy>, frame: &VFrame, expected: VTy| -> Option<VTy> {
        if stack.len() == frame.height {
            return frame.unreachable.then_some(expected);
        }
        let actual = stack.pop()?;
        match (actual, expected) {
            (VTy::Known(a), VTy::Known(b)) if a != b => None,
            (VTy::Known(a), _) | (_, VTy::Known(a)) => Some(VTy::Known(a)),
            (VTy::Any, VTy::Any) => Some(VTy::Any),
        }
    };

    let label_arity = |f: &VFrame| -> usize {
        match f.kind {
            StackFrameKind::Func => result_count,
            StackFrameKind::Loop => 0,
            StackFrameKind::Block | StackFrameKind::If => f.bt.arity(),
        }
    };

    let label_single_ty = |f: &VFrame| -> VTy {
        match f.kind {
            StackFrameKind::Block | StackFrameKind::If => match f.bt {
                BlockTy::Val(vt) => VTy::Known(vt),
                BlockTy::Void => VTy::Any,
            },
            StackFrameKind::Func => result_types.first().copied().map_or(VTy::Any, VTy::Known),
            StackFrameKind::Loop => VTy::Any,
        }
    };

    for inst in &instrs {
        match inst {
            WInst::Unreachable => {
                let Some(cur) = frames.last_mut() else { return false };
                cur.unreachable = true;
                stack.truncate(cur.height);
            }
            WInst::Nop => {}
            WInst::Block(bt) => {
                frames.push(VFrame {
                    kind: StackFrameKind::Block,
                    bt: *bt,
                    height: stack.len(),
                    unreachable: false,
                    has_else: false,
                });
            }
            WInst::Loop(bt) => {
                frames.push(VFrame {
                    kind: StackFrameKind::Loop,
                    bt: *bt,
                    height: stack.len(),
                    unreachable: false,
                    has_else: false,
                });
            }
            WInst::If(bt) => {
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Known(ValType::I32)).is_none() {
                    return false;
                }
                frames.push(VFrame {
                    kind: StackFrameKind::If,
                    bt: *bt,
                    height: stack.len(),
                    unreachable: false,
                    has_else: false,
                });
            }
            WInst::Else => {
                let Some(cur) = frames.last_mut() else { return false };
                if cur.kind != StackFrameKind::If || cur.has_else {
                    return false;
                }
                if let BlockTy::Val(vt) = cur.bt
                    && pop_ty(&mut stack, cur, VTy::Known(vt)).is_none()
                {
                    return false;
                }
                if stack.len() != cur.height {
                    return false;
                }
                cur.has_else = true;
                cur.unreachable = false;
            }
            WInst::End => {
                if frames.len() <= 1 {
                    return false;
                }
                let Some(frame) = frames.pop() else { return false };
                if frame.kind == StackFrameKind::If && !frame.has_else && frame.bt != BlockTy::Void {
                    return false;
                }
                if let BlockTy::Val(vt) = frame.bt
                    && pop_ty(&mut stack, &frame, VTy::Known(vt)).is_none()
                {
                    return false;
                }
                if stack.len() != frame.height {
                    return false;
                }
                if let BlockTy::Val(vt) = frame.bt {
                    stack.push(VTy::Known(vt));
                }
            }
            WInst::Br(d) => {
                let Some(t_idx) = frames.len().checked_sub(1 + *d as usize) else { return false };
                let target = frames[t_idx];
                let arity = label_arity(&target);
                let Some(cur) = frames.last() else { return false };
                if arity == 1 {
                    if pop_ty(&mut stack, cur, label_single_ty(&target)).is_none() {
                        return false;
                    }
                } else if arity > 1 {
                    for &rt in result_types.iter().rev() {
                        if pop_ty(&mut stack, cur, VTy::Known(rt)).is_none() {
                            return false;
                        }
                    }
                }
                let Some(cur) = frames.last_mut() else { return false };
                cur.unreachable = true;
                stack.truncate(cur.height);
            }
            WInst::BrIf(d) => {
                let Some(t_idx) = frames.len().checked_sub(1 + *d as usize) else { return false };
                let target = frames[t_idx];
                let arity = label_arity(&target);
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Known(ValType::I32)).is_none() {
                    return false;
                }
                if arity == 1 {
                    let Some(ty) = pop_ty(&mut stack, cur, label_single_ty(&target)) else {
                        return false;
                    };
                    stack.push(ty);
                } else if arity > 1 {
                    let mut popped: SmallVec<[VTy; 4]> = SmallVec::with_capacity(arity);
                    for &rt in result_types.iter().rev() {
                        let Some(ty) = pop_ty(&mut stack, cur, VTy::Known(rt)) else {
                            return false;
                        };
                        popped.push(ty);
                    }
                    for ty in popped.into_iter().rev() {
                        stack.push(ty);
                    }
                }
            }
            WInst::BrTable(ts, def) => {
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Known(ValType::I32)).is_none() {
                    return false;
                }
                let Some(def_idx) = frames.len().checked_sub(1 + *def as usize) else { return false };
                let arity = label_arity(&frames[def_idx]);
                let mut unified_single = label_single_ty(&frames[def_idx]);
                for &d in ts {
                    let Some(t_idx) = frames.len().checked_sub(1 + d as usize) else { return false };
                    let tf = &frames[t_idx];
                    if label_arity(tf) != arity {
                        return false;
                    }
                    if arity == 1 {
                        match (unified_single, label_single_ty(tf)) {
                            (VTy::Known(a), VTy::Known(b)) if a != b => return false,
                            (VTy::Any, VTy::Known(b)) => unified_single = VTy::Known(b),
                            _ => {}
                        }
                    }
                }
                if arity == 1 {
                    if pop_ty(&mut stack, cur, unified_single).is_none() {
                        return false;
                    }
                } else if arity > 1 {
                    for &rt in result_types.iter().rev() {
                        if pop_ty(&mut stack, cur, VTy::Known(rt)).is_none() {
                            return false;
                        }
                    }
                }
                let Some(cur) = frames.last_mut() else { return false };
                cur.unreachable = true;
                stack.truncate(cur.height);
            }
            WInst::Return => {
                let Some(cur) = frames.last() else { return false };
                for &rt in result_types.iter().rev() {
                    if pop_ty(&mut stack, cur, VTy::Known(rt)).is_none() {
                        return false;
                    }
                }
                let Some(cur) = frames.last_mut() else { return false };
                cur.unreachable = true;
                stack.truncate(cur.height);
            }
            WInst::Call(f) => {
                let Some(a) = func_arities.get(*f as usize) else { return false };
                let Some(cur) = frames.last() else { return false };
                for _ in 0..a.params {
                    if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                        return false;
                    }
                }
                for _ in 0..a.results {
                    stack.push(VTy::Any);
                }
            }
            WInst::ReturnCall(f) => {
                let Some(a) = func_arities.get(*f as usize) else { return false };
                if a.results != result_count {
                    return false;
                }
                let Some(cur) = frames.last() else { return false };
                for _ in 0..a.params {
                    if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                        return false;
                    }
                }
                let Some(cur) = frames.last_mut() else { return false };
                cur.unreachable = true;
                stack.truncate(cur.height);
            }
            WInst::Drop => {
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                    return false;
                }
            }
            WInst::Select => {
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Known(ValType::I32)).is_none() {
                    return false;
                }
                let Some(t2) = pop_ty(&mut stack, cur, VTy::Any) else { return false };
                let Some(t1) = pop_ty(&mut stack, cur, t2) else { return false };
                stack.push(t1);
            }
            WInst::LocalGet(x) => {
                let Some(&vt) = all_locals.get(*x as usize) else { return false };
                stack.push(VTy::Known(vt));
            }
            WInst::LocalSet(x) => {
                let Some(&vt) = all_locals.get(*x as usize) else { return false };
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Known(vt)).is_none() {
                    return false;
                }
            }
            WInst::LocalTee(x) => {
                let Some(&vt) = all_locals.get(*x as usize) else { return false };
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Known(vt)).is_none() {
                    return false;
                }
                stack.push(VTy::Known(vt));
            }
            WInst::GlobalGet(_) => stack.push(VTy::Any),
            WInst::GlobalSet(_) => {
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                    return false;
                }
            }
            WInst::Load { opc, .. } => {
                let Some(cur) = frames.last() else { return false };
                if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                    return false;
                }
                let res = match *opc {
                    0x28 | 0x2C..=0x2F => ValType::I32,
                    0x29 | 0x30..=0x35 => ValType::I64,
                    0x2A => ValType::F32,
                    0x2B => ValType::F64,
                    _ => return false,
                };
                stack.push(VTy::Known(res));
            }
            WInst::Store { opc, .. } => {
                let Some(cur) = frames.last() else { return false };
                let val_ty = match *opc {
                    0x36 | 0x3A | 0x3B => ValType::I32,
                    0x37 | 0x3C..=0x3E => ValType::I64,
                    0x38 => ValType::F32,
                    0x39 => ValType::F64,
                    _ => return false,
                };
                if pop_ty(&mut stack, cur, VTy::Known(val_ty)).is_none() {
                    return false;
                }
                if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                    return false;
                }
            }
            WInst::I32Const(_) => stack.push(VTy::Known(ValType::I32)),
            WInst::I64Const(_) => stack.push(VTy::Known(ValType::I64)),
            WInst::F32Const(_) => stack.push(VTy::Known(ValType::F32)),
            WInst::F64Const(_) => stack.push(VTy::Known(ValType::F64)),
            WInst::Plain(opc) => {
                let Some((in1, in2, out)) = plain_op_types(*opc) else { return false };
                let Some(cur) = frames.last() else { return false };
                if let Some(t2) = in2
                    && pop_ty(&mut stack, cur, VTy::Known(t2)).is_none()
                {
                    return false;
                }
                if pop_ty(&mut stack, cur, VTy::Known(in1)).is_none() {
                    return false;
                }
                stack.push(VTy::Known(out));
            }
            WInst::Opaque { pops, pushes, is_exit, .. } => {
                let Some(cur) = frames.last() else { return false };
                if *is_exit {
                    if *pushes as usize != result_count {
                        return false;
                    }
                    for _ in 0..*pops {
                        if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                            return false;
                        }
                    }
                    let Some(cur) = frames.last_mut() else { return false };
                    cur.unreachable = true;
                    stack.truncate(cur.height);
                } else {
                    for _ in 0..*pops {
                        if pop_ty(&mut stack, cur, VTy::Any).is_none() {
                            return false;
                        }
                    }
                    for _ in 0..*pushes {
                        stack.push(VTy::Any);
                    }
                }
            }
        }
    }

    if frames.len() != 1 {
        return false;
    }
    let func_frame = frames[0];
    for &rt in result_types.iter().rev() {
        if pop_ty(&mut stack, &func_frame, VTy::Known(rt)).is_none() {
            return false;
        }
    }
    stack.is_empty()
}

/// Exact `(pops, pushes)` for any straight-line (non-control) instruction.
/// Returns `None` for control-flow instructions.
fn straight_line_effect(inst: &WInst, func_arities: &[FuncArity]) -> Option<(usize, usize)> {
    Some(match *inst {
        WInst::Nop => (0, 0),
        WInst::Drop => (1, 0),
        WInst::Select => (3, 1),
        WInst::LocalGet(_) | WInst::GlobalGet(_) | WInst::I32Const(_) | WInst::I64Const(_) | WInst::F32Const(_) | WInst::F64Const(_) => {
            (0, 1)
        }
        WInst::LocalSet(_) | WInst::GlobalSet(_) => (1, 0),
        WInst::LocalTee(_) => (1, 1),
        WInst::Load { .. } => (1, 1),
        WInst::Store { .. } => (2, 0),
        WInst::Call(f) => {
            let a = *func_arities.get(f as usize)?;
            (a.params, a.results)
        }
        WInst::Plain(opc) => match opc {
            // Unary ops (1 -> 1): eqz, clz/ctz/popcnt, float unary, conversions, sign-ext
            0x45 | 0x50 | 0x67..=0x69 | 0x79..=0x7B | 0x8B..=0x91 | 0x99..=0x9F | 0xA7..=0xC4 => (1, 1),
            // Binary ops & comparisons (2 -> 1)
            0x46..=0x4F | 0x51..=0x66 | 0x6A..=0x78 | 0x7C..=0x8A | 0x92..=0x98 | 0xA0..=0xA6 => (2, 1),
            _ => return None,
        },
        WInst::Opaque { pops, pushes, is_exit: false, .. } => (pops as usize, pushes as usize),
        _ => return None,
    })
}

/// Returns `true` if `inst` is a pure 0 -> +1 push (`local.get` or constant).
fn is_pure_push(inst: &WInst) -> bool {
    matches!(inst, WInst::LocalGet(_) | WInst::I32Const(_) | WInst::I64Const(_) | WInst::F32Const(_) | WInst::F64Const(_))
}

fn is_control(inst: &WInst) -> bool {
    matches!(
        inst,
        WInst::Unreachable
            | WInst::Block(_)
            | WInst::Loop(_)
            | WInst::If(_)
            | WInst::Else
            | WInst::End
            | WInst::Br(_)
            | WInst::BrIf(_)
            | WInst::BrTable(_, _)
            | WInst::Return
            | WInst::ReturnCall(_)
            | WInst::Opaque { is_exit: true, .. }
    )
}

fn is_unconditional_exit(inst: &WInst) -> bool {
    matches!(
        inst,
        WInst::Unreachable
            | WInst::Br(_)
            | WInst::BrTable(_, _)
            | WInst::Return
            | WInst::ReturnCall(_)
            | WInst::Opaque { is_exit: true, .. }
    )
}

fn inverse_cmp_inst(inst: &WInst) -> Option<SmallVec<[WInst; 2]>> {
    const INV: [u8; 10] = [1, 0, 8, 9, 6, 7, 4, 5, 2, 3];
    match *inst {
        WInst::Plain(opc @ op::I32_EQ..=op::I32_GE_U) => {
            Some(SmallVec::from_elem(WInst::Plain(op::I32_EQ + INV[(opc - op::I32_EQ) as usize]), 1))
        }
        WInst::Plain(opc @ op::I64_EQ..=op::I64_GE_U) => {
            Some(SmallVec::from_elem(WInst::Plain(op::I64_EQ + INV[(opc - op::I64_EQ) as usize]), 1))
        }
        WInst::Plain(op::I32_EQZ) => Some(SmallVec::new()),
        WInst::Plain(op::I64_EQZ) => {
            let mut v = SmallVec::new();
            v.push(WInst::Plain(op::I64_EQZ));
            v.push(WInst::Plain(op::I32_EQZ));
            Some(v)
        }
        _ => None,
    }
}

fn swapped_comm_op(opc: u8) -> Option<u8> {
    Some(match opc {
        op::I32_ADD
        | op::I32_MUL
        | op::I32_AND
        | op::I32_OR
        | op::I32_XOR
        | op::I32_EQ
        | op::I32_NE
        | op::I64_ADD
        | op::I64_MUL
        | op::I64_AND
        | op::I64_OR
        | op::I64_XOR
        | op::I64_EQ
        | op::I64_NE => opc,
        op::I32_LT_S => op::I32_GT_S,
        op::I32_GT_S => op::I32_LT_S,
        op::I32_LT_U => op::I32_GT_U,
        op::I32_GT_U => op::I32_LT_U,
        op::I32_LE_S => op::I32_GE_S,
        op::I32_GE_S => op::I32_LE_S,
        op::I32_LE_U => op::I32_GE_U,
        op::I32_GE_U => op::I32_LE_U,
        op::I64_LT_S => op::I64_GT_S,
        op::I64_GT_S => op::I64_LT_S,
        op::I64_LT_U => op::I64_GT_U,
        op::I64_GT_U => op::I64_LT_U,
        op::I64_LE_S => op::I64_GE_S,
        op::I64_GE_S => op::I64_LE_S,
        op::I64_LE_U => op::I64_GE_U,
        op::I64_GE_U => op::I64_LE_U,
        _ => return None,
    })
}

/// Precomputed matching indices for `block`/`loop`/`if`/`else`/`end`.
struct CtlMap {
    end_of: Vec<usize>,
    open_of: Vec<usize>,
    else_of: Vec<usize>,
}

fn build_ctl_map(instrs: &[WInst]) -> Option<CtlMap> {
    let n = instrs.len();
    let mut end_of = vec![usize::MAX; n];
    let mut open_of = vec![usize::MAX; n];
    let mut else_of = vec![usize::MAX; n];
    let mut stack: Vec<usize> = Vec::new();
    for (i, inst) in instrs.iter().enumerate() {
        match inst {
            WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => stack.push(i),
            WInst::Else => {
                let o = *stack.last()?;
                else_of[o] = i;
            }
            WInst::End => {
                let o = stack.pop()?;
                end_of[o] = i;
                open_of[i] = o;
            }
            _ => {}
        }
    }
    if !stack.is_empty() {
        return None;
    }
    Some(CtlMap { end_of, open_of, else_of })
}

/// Adjust branch depths inside `instrs[start..end]` for branches that escape past
/// the nesting level at `start` (depth >= current inner nesting depth).
fn adjust_escaping_branches(instrs: &mut [WInst], start: usize, end: usize, delta: i32) {
    let mut inner = 0u32;
    for inst in &mut instrs[start..end] {
        match inst {
            WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => inner += 1,
            WInst::End => inner -= 1,
            WInst::Br(d) | WInst::BrIf(d) => {
                if *d >= inner {
                    *d = (*d as i32 + delta) as u32;
                }
            }
            WInst::BrTable(targets, def) => {
                for d in targets.iter_mut() {
                    if *d >= inner {
                        *d = (*d as i32 + delta) as u32;
                    }
                }
                if *def >= inner {
                    *def = (*def as i32 + delta) as u32;
                }
            }
            _ => {}
        }
    }
}

/// Half-open replacement `instrs[start..end] -> replacement` applied in a
/// single O(N) rebuild by [`apply_edits`].
///
/// - `start == end` inserts `replacement` immediately before `instrs[start]`
///   (or at the end when `start == instrs.len()`).
/// - `replacement.is_empty()` deletes `instrs[start..end]`.
struct Edit {
    start: usize,
    end: usize,
    replacement: SmallVec<[WInst; 2]>,
}

/// Apply a set of non-overlapping range edits to `instrs` in a single O(N) pass.
///
/// Sorting by `(start, end)` orders edits ending at `k` (`[a, k)`) before pure
/// insertions at `k` (`[k, k)`), and pure insertions at `k` before edits
/// starting at `k` (`[k, b)` with `b > k`).
fn apply_edits(instrs: &mut Vec<WInst>, edits: &mut [Edit]) {
    if edits.is_empty() {
        return;
    }
    edits.sort_by_key(|e| (e.start, e.end));
    let n = instrs.len();
    let mut removed = 0usize;
    let mut added = 0usize;
    for edit in edits.iter() {
        removed += edit.end - edit.start;
        added += edit.replacement.len();
    }
    let mut out = Vec::with_capacity(n.saturating_sub(removed) + added);
    let mut cursor = 0usize;
    for edit in edits.iter_mut() {
        debug_assert!(edit.start <= edit.end && edit.end <= n);
        debug_assert!(edit.start >= cursor, "overlapping edits in apply_edits");
        for slot in &mut instrs[cursor..edit.start] {
            out.push(std::mem::replace(slot, WInst::Nop));
        }
        out.extend(edit.replacement.drain(..));
        cursor = edit.end;
    }
    for slot in &mut instrs[cursor..n] {
        out.push(std::mem::replace(slot, WInst::Nop));
    }
    *instrs = out;
}

/// Remove every instruction with `removed[i] == true` (and optionally any
/// `WInst::Nop`) in a single O(N) pass, remapping every surviving branch depth
/// to account for removed enclosing `block`/`loop`/`if` frames.
fn rebuild_removing_marked(instrs: &mut Vec<WInst>, removed: &[bool], drop_nops: bool) {
    let n = instrs.len();
    debug_assert_eq!(removed.len(), n);
    let mut stack_kept_prefix: Vec<u32> = Vec::with_capacity(32);
    stack_kept_prefix.push(0);
    let mut out = Vec::with_capacity(n);

    let remap_depth = |kept: &[u32], d: u32| -> u32 {
        let depth = kept.len() - 1;
        let du = d as usize;
        if du < depth {
            let target_k = depth - 1 - du;
            kept[depth] - kept[target_k + 1]
        } else {
            (du - depth) as u32 + kept[depth]
        }
    };

    for (i, slot) in instrs.iter_mut().enumerate() {
        let inst = std::mem::replace(slot, WInst::Nop);
        let is_removed = removed[i];
        match inst {
            WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => {
                let prev = *stack_kept_prefix.last().unwrap();
                stack_kept_prefix.push(prev + u32::from(!is_removed));
                if !is_removed {
                    out.push(inst);
                }
            }
            WInst::End => {
                stack_kept_prefix.pop();
                if !is_removed {
                    out.push(inst);
                }
            }
            _ if is_removed || (drop_nops && matches!(inst, WInst::Nop)) => {}
            WInst::Br(d) => out.push(WInst::Br(remap_depth(&stack_kept_prefix, d))),
            WInst::BrIf(d) => out.push(WInst::BrIf(remap_depth(&stack_kept_prefix, d))),
            WInst::BrTable(mut targets, def) => {
                for d in &mut targets {
                    *d = remap_depth(&stack_kept_prefix, *d);
                }
                let new_def = remap_depth(&stack_kept_prefix, def);
                out.push(WInst::BrTable(targets, new_def));
            }
            other => out.push(other),
        }
    }
    *instrs = out;
}

/// Check if straight-line slice `slice` is stack-self-contained with net delta
/// `want_delta` (never dips below 0 when executed starting from stack height 0).
fn is_stack_balanced(slice: &[WInst], func_arities: &[FuncArity], want_delta: usize) -> bool {
    let mut h: isize = 0;
    for inst in slice {
        let Some((pops, pushes)) = straight_line_effect(inst, func_arities) else {
            return false;
        };
        if h < pops as isize {
            return false;
        }
        h = h - pops as isize + pushes as isize;
    }
    h == want_delta as isize
}

fn encoded_inst_len(inst: &WInst) -> usize {
    let uleb_len = |v: u64| -> usize {
        if v < 0x80 {
            1
        } else if v < 0x4000 {
            2
        } else if v < 0x20_0000 {
            3
        } else if v < 0x1000_0000 {
            4
        } else {
            5
        }
    };
    let sleb_len = |v: i64| -> usize {
        let mut buf = Vec::with_capacity(10);
        sleb64(&mut buf, v);
        buf.len()
    };
    match inst {
        WInst::Unreachable | WInst::Nop | WInst::Else | WInst::End | WInst::Return | WInst::Drop | WInst::Select | WInst::Plain(_) => 1,
        WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => 2,
        WInst::Br(d) | WInst::BrIf(d) | WInst::Call(d) | WInst::ReturnCall(d) | WInst::LocalGet(d) | WInst::LocalSet(d) | WInst::LocalTee(d) | WInst::GlobalGet(d) | WInst::GlobalSet(d) => {
            1 + uleb_len(u64::from(*d))
        }
        WInst::BrTable(ts, def) => {
            1 + uleb_len(ts.len() as u64) + ts.iter().map(|&d| uleb_len(u64::from(d))).sum::<usize>() + uleb_len(u64::from(*def))
        }
        WInst::Load { align, mem, offset, .. } | WInst::Store { align, mem, offset, .. } => {
            1 + uleb_len(u64::from(*align)) + mem.map_or(0, |m| uleb_len(u64::from(m))) + uleb_len(*offset)
        }
        WInst::I32Const(v) => 1 + sleb_len(i64::from(*v)),
        WInst::I64Const(v) => 1 + sleb_len(*v),
        WInst::F32Const(_) => 5,
        WInst::F64Const(_) => 9,
        WInst::Opaque { bytes, .. } => bytes.len(),
    }
}

/// Pass 1: Local straight-line algebraic, bitwidth, and local-access peepholes.
fn pass_local_peepholes(instrs: &mut Vec<WInst>) -> bool {
    let n = instrs.len();
    let mut changed = false;
    let mut out: Vec<WInst> = Vec::new();

    macro_rules! ensure_out {
        ($pos:expr) => {
            if !changed {
                out = Vec::with_capacity(n);
                for slot in &mut instrs[..$pos] {
                    out.push(std::mem::replace(slot, WInst::Nop));
                }
                changed = true;
            }
        };
    }

    let mut i = 0;
    while i < n {
        match instrs[i] {
            // Drop `nop`.
            WInst::Nop => {
                ensure_out!(i);
                i += 1;
                continue;
            }
            WInst::I32Const(v) => {
                // Constant folding for non-trapping integer conversions & unary/binary ops.
                if i + 1 < n {
                    match instrs[i + 1] {
                        WInst::Plain(op::I64_EXTEND_I32_U) => {
                            ensure_out!(i);
                            out.push(WInst::I64Const(i64::from(v as u32)));
                            i += 2;
                            continue;
                        }
                        WInst::Plain(op::I64_EXTEND_I32_S) => {
                            ensure_out!(i);
                            out.push(WInst::I64Const(i64::from(v)));
                            i += 2;
                            continue;
                        }
                        WInst::Plain(op::I32_EQZ) => {
                            ensure_out!(i);
                            out.push(WInst::I32Const(i32::from(v == 0)));
                            i += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                if i + 2 < n
                    && let (WInst::I32Const(b), WInst::Plain(opc)) = (&instrs[i + 1], &instrs[i + 2])
                {
                    let a = v;
                    let folded = match *opc {
                        op::I32_ADD => Some(a.wrapping_add(*b)),
                        op::I32_SUB => Some(a.wrapping_sub(*b)),
                        op::I32_MUL => Some(a.wrapping_mul(*b)),
                        op::I32_AND => Some(a & b),
                        op::I32_OR => Some(a | b),
                        op::I32_XOR => Some(a ^ b),
                        op::I32_SHL => Some(a.wrapping_shl(*b as u32)),
                        op::I32_SHR_U => Some((a as u32).wrapping_shr(*b as u32) as i32),
                        op::I32_SHR_S => Some(a.wrapping_shr(*b as u32)),
                        op::I32_EQ => Some(i32::from(a == *b)),
                        op::I32_NE => Some(i32::from(a != *b)),
                        op::I32_LT_S => Some(i32::from(a < *b)),
                        op::I32_LT_U => Some(i32::from((a as u32) < (*b as u32))),
                        op::I32_GT_S => Some(i32::from(a > *b)),
                        op::I32_GT_U => Some(i32::from((a as u32) > (*b as u32))),
                        op::I32_LE_S => Some(i32::from(a <= *b)),
                        op::I32_LE_U => Some(i32::from((a as u32) <= (*b as u32))),
                        op::I32_GE_S => Some(i32::from(a >= *b)),
                        op::I32_GE_U => Some(i32::from((a as u32) >= (*b as u32))),
                        _ => None,
                    };
                    if let Some(res) = folded {
                        ensure_out!(i);
                        out.push(WInst::I32Const(res));
                        i += 3;
                        continue;
                    }
                }
                // `i32.const k1; i32.add; i32.const k2; i32.add` -> `i32.const (k1 + k2); i32.add`.
                if i + 3 < n
                    && matches!(instrs[i + 1], WInst::Plain(op::I32_ADD))
                    && let WInst::I32Const(k2) = instrs[i + 2]
                    && matches!(instrs[i + 3], WInst::Plain(op::I32_ADD))
                {
                    ensure_out!(i);
                    let sum = v.wrapping_add(k2);
                    if sum != 0 {
                        out.push(WInst::I32Const(sum));
                        out.push(WInst::Plain(op::I32_ADD));
                    }
                    i += 4;
                    continue;
                }
                // `i32.const 0; i32.eq` -> `i32.eqz`.
                if v == 0 && i + 1 < n && matches!(instrs[i + 1], WInst::Plain(op::I32_EQ)) {
                    ensure_out!(i);
                    out.push(WInst::Plain(op::I32_EQZ));
                    i += 2;
                    continue;
                }
                // Commutative zero-on-left: `const 0; local.get x; eq/add/or/xor`.
                if v == 0
                    && i + 2 < n
                    && let WInst::LocalGet(x) = instrs[i + 1]
                {
                    match instrs[i + 2] {
                        WInst::Plain(op::I32_EQ) => {
                            ensure_out!(i);
                            out.push(WInst::LocalGet(x));
                            out.push(WInst::Plain(op::I32_EQZ));
                            i += 3;
                            continue;
                        }
                        WInst::Plain(op::I32_ADD | op::I32_OR | op::I32_XOR) => {
                            ensure_out!(i);
                            out.push(WInst::LocalGet(x));
                            i += 3;
                            continue;
                        }
                        _ => {}
                    }
                }
                // Pattern C (commutative const-on-left with store + local.tee):
                // `i32.const k; local.get p; load8_u; i32.add; local.tee x; store; local.get x; i32.const 255; i32.and; eqz/if/br_if`
                if i + 9 < n
                    && matches!(instrs[i + 1], WInst::LocalGet(_))
                    && let WInst::Load { opc: lop @ (op::I32_LOAD8_U | op::I32_LOAD16_U), .. } = instrs[i + 2]
                    && matches!(instrs[i + 3], WInst::Plain(op::I32_ADD))
                    && let WInst::LocalTee(x) = instrs[i + 4]
                    && matches!(instrs[i + 5], WInst::Store { .. })
                    && matches!(instrs[i + 6], WInst::LocalGet(y) if y == x)
                    && let WInst::I32Const(mask) = instrs[i + 7]
                    && matches!(instrs[i + 8], WInst::Plain(op::I32_AND))
                    && matches!(instrs[i + 9], WInst::Plain(op::I32_EQZ) | WInst::If(_) | WInst::BrIf(_))
                    && ((lop == op::I32_LOAD8_U && (-255..=0).contains(&v) && mask == 255)
                        || (lop == op::I32_LOAD16_U && (-65535..=0).contains(&v) && mask == 65535))
                {
                    ensure_out!(i);
                    for slot in &mut instrs[i..i + 7] {
                        out.push(std::mem::replace(slot, WInst::Nop));
                    }
                    i += 9;
                    continue;
                }
                // `i32.const 0; i32.ne; br_if/if` -> `br_if/if`.
                if v == 0
                    && i + 2 < n
                    && matches!(instrs[i + 1], WInst::Plain(op::I32_NE))
                    && matches!(instrs[i + 2], WInst::BrIf(_) | WInst::If(_))
                {
                    ensure_out!(i);
                    i += 2;
                    continue;
                }
                // `<pure V1>; <pure V2>; <pure C>; i32.eqz; select` -> `<pure V2>; <pure V1>; <pure C>; select`.
                if i + 4 < n
                    && is_pure_push(&instrs[i + 1])
                    && is_pure_push(&instrs[i + 2])
                    && matches!(instrs[i + 3], WInst::Plain(op::I32_EQZ))
                    && matches!(instrs[i + 4], WInst::Select)
                {
                    ensure_out!(i);
                    out.push(std::mem::replace(&mut instrs[i + 1], WInst::Nop));
                    out.push(WInst::I32Const(v));
                    out.push(std::mem::replace(&mut instrs[i + 2], WInst::Nop));
                    out.push(WInst::Select);
                    i += 5;
                    continue;
                }
                // `i32.const 0; br_if d` -> drop both; `i32.const nonzero; br_if d` -> `br d`.
                if i + 1 < n
                    && let WInst::BrIf(d) = instrs[i + 1]
                {
                    ensure_out!(i);
                    if v != 0 {
                        out.push(WInst::Br(d));
                    }
                    i += 2;
                    continue;
                }
                // Identity ops with 0: `i32.const 0; i32.add/sub/or/xor`.
                if v == 0
                    && i + 1 < n
                    && matches!(instrs[i + 1], WInst::Plain(op::I32_ADD | op::I32_SUB | op::I32_OR | op::I32_XOR))
                {
                    ensure_out!(i);
                    i += 2;
                    continue;
                }
                // Pure push followed by `drop`.
                if i + 1 < n && matches!(instrs[i + 1], WInst::Drop) {
                    ensure_out!(i);
                    i += 2;
                    continue;
                }
            }
            WInst::I64Const(v) => {
                if i + 1 < n {
                    match instrs[i + 1] {
                        WInst::Plain(op::I32_WRAP_I64) => {
                            ensure_out!(i);
                            out.push(WInst::I32Const(v as i32));
                            i += 2;
                            continue;
                        }
                        WInst::Plain(op::I64_EQZ) => {
                            ensure_out!(i);
                            out.push(WInst::I32Const(i32::from(v == 0)));
                            i += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                if i + 2 < n
                    && let (WInst::I64Const(b), WInst::Plain(opc)) = (&instrs[i + 1], &instrs[i + 2])
                {
                    let a = v;
                    let folded_i64 = match *opc {
                        op::I64_ADD => Some(a.wrapping_add(*b)),
                        op::I64_SUB => Some(a.wrapping_sub(*b)),
                        op::I64_MUL => Some(a.wrapping_mul(*b)),
                        op::I64_AND => Some(a & b),
                        op::I64_OR => Some(a | b),
                        op::I64_XOR => Some(a ^ b),
                        op::I64_SHL => Some(a.wrapping_shl(*b as u32)),
                        op::I64_SHR_U => Some((a as u64).wrapping_shr(*b as u32) as i64),
                        op::I64_SHR_S => Some(a.wrapping_shr(*b as u32)),
                        _ => None,
                    };
                    if let Some(res) = folded_i64 {
                        ensure_out!(i);
                        out.push(WInst::I64Const(res));
                        i += 3;
                        continue;
                    }
                    let folded_cmp = match *opc {
                        op::I64_EQ => Some(i32::from(a == *b)),
                        op::I64_NE => Some(i32::from(a != *b)),
                        op::I64_LT_S => Some(i32::from(a < *b)),
                        op::I64_LT_U => Some(i32::from((a as u64) < (*b as u64))),
                        op::I64_GT_S => Some(i32::from(a > *b)),
                        op::I64_GT_U => Some(i32::from((a as u64) > (*b as u64))),
                        op::I64_LE_S => Some(i32::from(a <= *b)),
                        op::I64_LE_U => Some(i32::from((a as u64) <= (*b as u64))),
                        op::I64_GE_S => Some(i32::from(a >= *b)),
                        op::I64_GE_U => Some(i32::from((a as u64) >= (*b as u64))),
                        _ => None,
                    };
                    if let Some(res) = folded_cmp {
                        ensure_out!(i);
                        out.push(WInst::I32Const(res));
                        i += 3;
                        continue;
                    }
                }
                // `i64.const 32; i64.shr_u; i32.wrap_i64; i64.extend_i32_u` -> `i64.const 32; i64.shr_u`
                // Valid for any unsigned right shift by `32 <= (k & 63) < 64`: upper 32 bits are already zero.
                if i + 3 < n
                    && (v as u64 & 63) >= 32
                    && matches!(instrs[i + 1], WInst::Plain(op::I64_SHR_U))
                    && matches!(instrs[i + 2], WInst::Plain(op::I32_WRAP_I64))
                    && matches!(instrs[i + 3], WInst::Plain(op::I64_EXTEND_I32_U))
                {
                    ensure_out!(i);
                    out.push(WInst::I64Const(v));
                    out.push(WInst::Plain(op::I64_SHR_U));
                    i += 4;
                    continue;
                }
                // `i64.const 32; i64.shr_u; i64.const 32; i64.shl; i64.const 0xFFFF_FFFF; i64.or`
                // -> `i64.const 0xFFFF_FFFF; i64.or` (clearing low 32 bits before ORing all 1s is a no-op).
                if v == 32
                    && i + 5 < n
                    && matches!(instrs[i + 1], WInst::Plain(op::I64_SHR_U))
                    && matches!(instrs[i + 2], WInst::I64Const(32))
                    && matches!(instrs[i + 3], WInst::Plain(op::I64_SHL))
                    && matches!(instrs[i + 4], WInst::I64Const(0xFFFF_FFFF))
                    && matches!(instrs[i + 5], WInst::Plain(op::I64_OR))
                {
                    ensure_out!(i);
                    out.push(WInst::I64Const(0xFFFF_FFFF));
                    out.push(WInst::Plain(op::I64_OR));
                    i += 6;
                    continue;
                }
                // `i64.const 0; i64.eq` -> `i64.eqz`.
                if v == 0 && i + 1 < n && matches!(instrs[i + 1], WInst::Plain(op::I64_EQ)) {
                    ensure_out!(i);
                    out.push(WInst::Plain(op::I64_EQZ));
                    i += 2;
                    continue;
                }
                // `i64.const 0; i64.ne` (3 bytes) -> `i64.eqz; i32.eqz` (2 bytes, also enables further `eqz` folding).
                if v == 0 && i + 1 < n && matches!(instrs[i + 1], WInst::Plain(op::I64_NE)) {
                    ensure_out!(i);
                    out.push(WInst::Plain(op::I64_EQZ));
                    out.push(WInst::Plain(op::I32_EQZ));
                    i += 2;
                    continue;
                }
                // Commutative zero-on-left: `const 0; local.get x; eq/add/or/xor`.
                if v == 0
                    && i + 2 < n
                    && let WInst::LocalGet(x) = instrs[i + 1]
                {
                    match instrs[i + 2] {
                        WInst::Plain(op::I64_EQ) => {
                            ensure_out!(i);
                            out.push(WInst::LocalGet(x));
                            out.push(WInst::Plain(op::I64_EQZ));
                            i += 3;
                            continue;
                        }
                        WInst::Plain(op::I64_ADD | op::I64_OR | op::I64_XOR) => {
                            ensure_out!(i);
                            out.push(WInst::LocalGet(x));
                            i += 3;
                            continue;
                        }
                        _ => {}
                    }
                }
                // `<pure V1>; <pure V2>; <pure C>; i32.eqz; select` -> `<pure V2>; <pure V1>; <pure C>; select`.
                if i + 4 < n
                    && is_pure_push(&instrs[i + 1])
                    && is_pure_push(&instrs[i + 2])
                    && matches!(instrs[i + 3], WInst::Plain(op::I32_EQZ))
                    && matches!(instrs[i + 4], WInst::Select)
                {
                    ensure_out!(i);
                    out.push(std::mem::replace(&mut instrs[i + 1], WInst::Nop));
                    out.push(WInst::I64Const(v));
                    out.push(std::mem::replace(&mut instrs[i + 2], WInst::Nop));
                    out.push(WInst::Select);
                    i += 5;
                    continue;
                }
                // Identity ops with 0: `i64.const 0; i64.add/sub/or/xor`.
                if v == 0
                    && i + 1 < n
                    && matches!(instrs[i + 1], WInst::Plain(op::I64_ADD | op::I64_SUB | op::I64_OR | op::I64_XOR))
                {
                    ensure_out!(i);
                    i += 2;
                    continue;
                }
                // Pure push followed by `drop`.
                if i + 1 < n && matches!(instrs[i + 1], WInst::Drop) {
                    ensure_out!(i);
                    i += 2;
                    continue;
                }
            }
            WInst::Load { opc: lop @ (op::I32_LOAD8_U | op::I32_LOAD16_U), .. } => {
                // Pattern A (direct): `load8_u; i32.const k; i32.add; i32.const 255; i32.and; eqz/if/br_if`
                if i + 5 < n
                    && let WInst::I32Const(k) = instrs[i + 1]
                    && matches!(instrs[i + 2], WInst::Plain(op::I32_ADD))
                    && let WInst::I32Const(mask) = instrs[i + 3]
                    && matches!(instrs[i + 4], WInst::Plain(op::I32_AND))
                    && matches!(instrs[i + 5], WInst::Plain(op::I32_EQZ) | WInst::If(_) | WInst::BrIf(_))
                    && ((lop == op::I32_LOAD8_U && (-255..=0).contains(&k) && mask == 255)
                        || (lop == op::I32_LOAD16_U && (-65535..=0).contains(&k) && mask == 65535))
                {
                    ensure_out!(i);
                    out.push(std::mem::replace(&mut instrs[i], WInst::Nop));
                    out.push(WInst::I32Const(k));
                    out.push(WInst::Plain(op::I32_ADD));
                    i += 5;
                    continue;
                }
                // Pattern B (with store8/store16 + local.tee):
                // `load8_u; i32.const k; i32.add; local.tee x; store8; local.get x; i32.const 255; i32.and; eqz/if/br_if`
                if i + 8 < n
                    && let WInst::I32Const(k) = instrs[i + 1]
                    && matches!(instrs[i + 2], WInst::Plain(op::I32_ADD))
                    && let WInst::LocalTee(x) = instrs[i + 3]
                    && matches!(instrs[i + 4], WInst::Store { .. })
                    && matches!(instrs[i + 5], WInst::LocalGet(y) if y == x)
                    && let WInst::I32Const(mask) = instrs[i + 6]
                    && matches!(instrs[i + 7], WInst::Plain(op::I32_AND))
                    && matches!(instrs[i + 8], WInst::Plain(op::I32_EQZ) | WInst::If(_) | WInst::BrIf(_))
                    && ((lop == op::I32_LOAD8_U && (-255..=0).contains(&k) && mask == 255)
                        || (lop == op::I32_LOAD16_U && (-65535..=0).contains(&k) && mask == 65535))
                {
                    ensure_out!(i);
                    for slot in &mut instrs[i..i + 6] {
                        out.push(std::mem::replace(slot, WInst::Nop));
                    }
                    i += 8;
                    continue;
                }
                // Redundant narrow masks on already-zero-extended loads.
                if i + 2 < n
                    && matches!(instrs[i + 2], WInst::Plain(op::I32_AND))
                    && ((lop == op::I32_LOAD8_U && matches!(instrs[i + 1], WInst::I32Const(0xFF)))
                        || (lop == op::I32_LOAD16_U && matches!(instrs[i + 1], WInst::I32Const(0xFFFF))))
                {
                    ensure_out!(i);
                    out.push(std::mem::replace(&mut instrs[i], WInst::Nop));
                    i += 3;
                    continue;
                }
            }
            WInst::Plain(opc) => {
                // Integer comparison followed by `i32.eqz` -> inverted integer comparison!
                // (Sound for all integer comparisons; never applied to floats due to NaN.)
                if matches!(opc, op::I32_EQ..=op::I32_GE_U | op::I64_EQ..=op::I64_GE_U) {
                    if i + 1 < n
                        && matches!(instrs[i + 1], WInst::Plain(op::I32_EQZ))
                        && let Some(inv) = inverse_cmp_inst(&WInst::Plain(opc))
                    {
                        ensure_out!(i);
                        out.extend(inv);
                        i += 2;
                        continue;
                    }
                    // Integer comparison / `eqz` (known 0/1) followed by `i32.const 1; i32.xor` or `i32.const 1; i32.and`.
                    if i + 2 < n && matches!(instrs[i + 1], WInst::I32Const(1)) {
                        match instrs[i + 2] {
                            WInst::Plain(op::I32_XOR | op::I32_NE) => {
                                if let Some(inv) = inverse_cmp_inst(&WInst::Plain(opc)) {
                                    ensure_out!(i);
                                    out.extend(inv);
                                    i += 3;
                                    continue;
                                }
                            }
                            WInst::Plain(op::I32_AND | op::I32_EQ) => {
                                ensure_out!(i);
                                out.push(WInst::Plain(opc));
                                i += 3;
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                // `i32.eqz; i32.eqz; br_if/if` -> `br_if/if`.
                if opc == op::I32_EQZ
                    && i + 2 < n
                    && matches!(instrs[i + 1], WInst::Plain(op::I32_EQZ))
                    && matches!(instrs[i + 2], WInst::BrIf(_) | WInst::If(_))
                {
                    ensure_out!(i);
                    i += 2;
                    continue;
                }
            }
            WInst::LocalGet(_) | WInst::F32Const(_) | WInst::F64Const(_) => {
                // `<pure V1>; <pure V2>; <pure C>; i32.eqz; select` -> `<pure V2>; <pure V1>; <pure C>; select`.
                if i + 4 < n
                    && is_pure_push(&instrs[i + 1])
                    && is_pure_push(&instrs[i + 2])
                    && matches!(instrs[i + 3], WInst::Plain(op::I32_EQZ))
                    && matches!(instrs[i + 4], WInst::Select)
                {
                    ensure_out!(i);
                    out.push(std::mem::replace(&mut instrs[i + 1], WInst::Nop));
                    out.push(std::mem::replace(&mut instrs[i], WInst::Nop));
                    out.push(std::mem::replace(&mut instrs[i + 2], WInst::Nop));
                    out.push(WInst::Select);
                    i += 5;
                    continue;
                }
                // Pure push followed by `drop`.
                if i + 1 < n && matches!(instrs[i + 1], WInst::Drop) {
                    ensure_out!(i);
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }

        // Local-access peepholes against the last emitted instruction.
        if matches!(
            instrs[i],
            WInst::LocalGet(_) | WInst::LocalSet(_) | WInst::LocalTee(_) | WInst::Plain(op::I32_EQZ)
        ) {
            let prev_opt = if changed {
                out.last()
            } else if i > 0 {
                Some(&instrs[i - 1])
            } else {
                None
            };
            if let Some(prev) = prev_opt {
                match (prev, &instrs[i]) {
                    (&WInst::LocalSet(a), &WInst::LocalGet(b)) if a == b => {
                        ensure_out!(i);
                        *out.last_mut().unwrap() = WInst::LocalTee(a);
                        i += 1;
                        continue;
                    }
                    (&WInst::LocalTee(a), &WInst::LocalSet(b)) if a == b => {
                        ensure_out!(i);
                        *out.last_mut().unwrap() = WInst::LocalSet(a);
                        i += 1;
                        continue;
                    }
                    (&WInst::LocalGet(a), &WInst::LocalSet(b)) if a == b => {
                        ensure_out!(i);
                        out.pop();
                        i += 1;
                        continue;
                    }
                    (&WInst::LocalGet(a), &WInst::LocalTee(b)) if a == b => {
                        ensure_out!(i);
                        i += 1;
                        continue;
                    }
                    (&WInst::Plain(op::I32_EQZ), &WInst::Plain(op::I32_EQZ))
                        if matches!(instrs.get(i + 1), Some(WInst::BrIf(_) | WInst::If(_))) =>
                    {
                        ensure_out!(i);
                        out.pop();
                        i += 1;
                        continue;
                    }
                    _ => {}
                }
            }
        }
        if changed {
            out.push(std::mem::replace(&mut instrs[i], WInst::Nop));
        }
        i += 1;
    }
    if changed {
        *instrs = out;
    }
    changed
}

/// Pass 2: Stackification hoisting and commutative swap across `local.set`.
///
/// 1. `local.set X; <pure push P>; local.get X; <comm_op>` -> swap `P` and
///    `local.get X` (flipping comparison if needed) so `local.set X; local.get X`
///    collapses to `local.tee X` (or disappears if `X` has no other reads).
/// 2. `<self-contained 0->+1 expr E not writing local(P)>; local.set X; <pure push P>; local.get X`
///    -> `<P>; <E>; [local.tee X | nothing]`. Because WebAssembly locals are
///    unaddressable, hoisting a pure `local.get Z` or constant past any `E`
///    that does not write `Z` preserves exact trap, memory, and value semantics.
fn pass_stackify(instrs: &mut Vec<WInst>, func_arities: &[FuncArity]) -> bool {
    let Some(ctl) = build_ctl_map(instrs) else { return false };
    let mut gets = rustc_hash::FxHashMap::<u32, u32>::default();
    for inst in instrs.iter() {
        if let WInst::LocalGet(x) = *inst {
            *gets.entry(x).or_insert(0) += 1;
        }
    }

    // 2a. Commutative swap: `local.set X; <pure push P>; local.get X; <comm_op>`.
    let mut changed = false;
    let mut i = 0;
    while i + 3 < instrs.len() {
        if let WInst::LocalSet(x) = instrs[i]
            && is_pure_push(&instrs[i + 1])
            && instrs[i + 1] != WInst::LocalGet(x)
            && instrs[i + 2] == WInst::LocalGet(x)
            && let WInst::Plain(opc) = instrs[i + 3]
            && let Some(swapped) = swapped_comm_op(opc)
        {
            let p = instrs[i + 1].clone();
            let only_get = gets.get(&x).copied().unwrap_or(0) == 1;
            instrs[i + 3] = WInst::Plain(swapped);
            if only_get {
                // Remove `local.set X` and `local.get X`, keeping `P`.
                instrs[i] = WInst::Nop;
                instrs[i + 1] = WInst::Nop;
                instrs[i + 2] = p;
                *gets.entry(x).or_insert(0) = 0;
            } else {
                instrs[i] = WInst::LocalTee(x);
                instrs[i + 1] = p;
                instrs[i + 2] = WInst::Nop;
                *gets.entry(x).or_insert(0) -= 1;
            }
            changed = true;
            i += 4;
            continue;
        }
        i += 1;
    }
    if changed {
        instrs.retain(|x| *x != WInst::Nop);
        return true;
    }

    // 2b. Hoist pure non-trapping prefix expression(s) before a self-contained
    // 0 -> +1 producer `E`:
    // `<E>; local.set X; <P>; local.get X` -> `<P>; <E>; [local.tee X]`
    // where `<P>` is 1..=3 pure pushes OR a pure non-trapping 0 -> +1 expression
    // (such as `local.get 0; i32.const 16; i32.add`) of length <= 4.
    let is_pure_nontrap_op = |inst: &WInst| -> bool {
        match *inst {
            WInst::LocalGet(_) | WInst::I32Const(_) | WInst::I64Const(_) | WInst::F32Const(_) | WInst::F64Const(_) => true,
            WInst::Plain(opc) => matches!(
                opc,
                op::I32_ADD
                    | op::I32_SUB
                    | op::I32_MUL
                    | op::I32_AND
                    | op::I32_OR
                    | op::I32_XOR
                    | op::I32_SHL
                    | op::I32_SHR_U
                    | op::I32_SHR_S
                    | op::I32_EQZ
                    | op::I64_ADD
                    | op::I64_SUB
                    | op::I64_AND
                    | op::I64_OR
                    | op::I64_XOR
                    | op::I64_SHL
                    | op::I64_SHR_U
                    | op::I64_SHR_S
                    | op::I64_EQZ
                    | op::I32_WRAP_I64
                    | op::I64_EXTEND_I32_U
                    | op::I64_EXTEND_I32_S
                    | op::I32_EXTEND8_S
                    | op::I32_EXTEND16_S
            ),
            _ => false,
        }
    };
    let n = instrs.len();
    let mut edits: Vec<Edit> = Vec::new();
    let mut last_edit_end = 0usize;
    for i in 1..n {
        if i <= last_edit_end {
            continue;
        }
        let WInst::LocalSet(x) = instrs[i] else { continue };
        // Find the shortest pure non-trapping gap `instrs[i+1..i+1+gap_len]`
        // (gap_len in 1..=4) immediately followed by `local.get x`.
        let mut gap_len = 0usize;
        for cand_len in 1..=4 {
            if i + 1 + cand_len >= n {
                break;
            }
            if instrs[i + 1 + cand_len] == WInst::LocalGet(x) {
                let gap = &instrs[i + 1..i + 1 + cand_len];
                if gap.iter().all(|ins| is_pure_nontrap_op(ins) && *ins != WInst::LocalGet(x)) {
                    // Gap must either be all pure pushes (1..=3) OR a stack-balanced
                    // 0 -> +1 pure non-trapping expression (e.g. `local.get 0; i32.const 16; i32.add`).
                    let all_pushes = cand_len <= 3 && gap.iter().all(is_pure_push);
                    let expr_push = is_stack_balanced(gap, func_arities, 1);
                    if all_pushes || expr_push {
                        gap_len = cand_len;
                        break;
                    }
                }
            }
        }
        if gap_len == 0 {
            continue;
        }
        let mut forbidden: SmallVec<[u32; 4]> = SmallVec::new();
        for ins in &instrs[i + 1..i + 1 + gap_len] {
            if let WInst::LocalGet(z) = *ins
                && !forbidden.contains(&z)
            {
                forbidden.push(z);
            }
        }

        // Walk backwards from `i - 1` to find a self-contained 0 -> +1 expression `E`
        // that does not overlap any earlier batched rewrite (`cur >= last_edit_end`).
        let mut cur = i;
        let mut need: isize = 1;
        let mut ok = true;
        let mut steps = 0usize;
        while need > 0 {
            if cur <= last_edit_end || steps > 64 {
                ok = false;
                break;
            }
            steps += 1;
            cur -= 1;
            match &instrs[cur] {
                WInst::End => {
                    let open = ctl.open_of[cur];
                    if open == usize::MAX || open < last_edit_end {
                        ok = false;
                        break;
                    }
                    // Only treat a single-result `block (result T) ... end` as an
                    // atomic (0 -> +1) expression (never `loop` or `if`).
                    let WInst::Block(BlockTy::Val(_)) = instrs[open] else {
                        ok = false;
                        break;
                    };
                    // Ensure nothing inside the block writes a local read by the hoisted pushes.
                    if instrs[open..=cur]
                        .iter()
                        .any(|ins| matches!(*ins, WInst::LocalSet(l) | WInst::LocalTee(l) if forbidden.contains(&l)))
                    {
                        ok = false;
                        break;
                    }
                    need -= 1;
                    cur = open;
                }
                inst => {
                    if let WInst::LocalSet(l) | WInst::LocalTee(l) = *inst
                        && forbidden.contains(&l)
                    {
                        ok = false;
                        break;
                    }
                    let Some((pops, pushes)) = straight_line_effect(inst, func_arities) else {
                        ok = false;
                        break;
                    };
                    // Never allow `need` to go negative (which would mean `inst`
                    // produces extra values consumed after `i`).
                    if (pushes as isize) > need {
                        ok = false;
                        break;
                    }
                    need = need - pushes as isize + pops as isize;
                }
            }
        }
        if !ok || need != 0 {
            continue;
        }
        let start = cur;
        let end = i + gap_len + 2;
        let only_get = match gets.get_mut(&x) {
            Some(g) => {
                let is_only = *g == 1;
                *g = g.saturating_sub(1);
                is_only
            }
            None => true,
        };
        let mut rep: SmallVec<[WInst; 2]> =
            SmallVec::with_capacity(gap_len + (i - start) + usize::from(!only_get));
        rep.extend(instrs[i + 1..i + 1 + gap_len].iter().cloned());
        rep.extend(instrs[start..i].iter().cloned());
        if !only_get {
            rep.push(WInst::LocalTee(x));
        }
        edits.push(Edit { start, end, replacement: rep });
        last_edit_end = end;
    }
    if edits.is_empty() {
        return false;
    }
    apply_edits(instrs, &mut edits);
    true
}

/// Pass 3: Control-flow cleanups:
/// - Unused void `block ... end` removal
/// - Fallthrough `br` removal and branch threading (`br -> end -> br/return/unreachable`)
/// - `if` tail-merging (no-`else` and with-`else`)
/// - Generalized `if` -> `br_if` folding (respecting `check_no_branch_to_if`)
fn pass_control_flow(instrs: &mut Vec<WInst>, func_arities: &[FuncArity], func_results: usize) -> bool {
    let Some(ctl) = build_ctl_map(instrs) else { return false };
    let n = instrs.len();

    // Mark every control frame targeted by at least one branch (`used[open]`).
    // Because 3a, 3a2, 3a3, and 3b each return immediately upon modifying
    // `instrs`, `used` remains exact for 3a3 and 3c whenever they are reached.
    let mut used = vec![false; n];
    {
        let mut stack: Vec<usize> = Vec::new();
        for (i, inst) in instrs.iter().enumerate() {
            match inst {
                WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => stack.push(i),
                WInst::End => {
                    stack.pop();
                }
                WInst::Br(d) | WInst::BrIf(d) => {
                    if let Some(&o) = stack.len().checked_sub(1 + *d as usize).and_then(|k| stack.get(k)) {
                        used[o] = true;
                    }
                }
                WInst::BrTable(ts, def) => {
                    for &d in ts.iter().chain(std::iter::once(def)) {
                        if let Some(&o) = stack.len().checked_sub(1 + d as usize).and_then(|k| stack.get(k)) {
                            used[o] = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 3a. Unused void `block ... end` elimination (O(N) even for deeply nested blocks).
    {
        let mut removed = vec![false; n];
        let mut any_removed = false;
        for i in (0..n).rev() {
            if let WInst::Block(bt) = instrs[i]
                && !used[i]
            {
                let end_i = ctl.end_of[i];
                let prev_removed = end_i > i + 1 && removed[end_i - 1];
                let safe_typed = bt == BlockTy::Void
                    || end_i == i + 1
                    || (!prev_removed
                        && !matches!(instrs[end_i - 1], WInst::Nop)
                        && !is_unconditional_exit(&instrs[end_i - 1]))
                    || end_i + 1 == n
                    || matches!(instrs[end_i + 1], WInst::End | WInst::Else);
                if safe_typed {
                    removed[i] = true;
                    removed[end_i] = true;
                    any_removed = true;
                }
            }
        }
        if any_removed {
            rebuild_removing_marked(instrs, &removed, true);
            return true;
        }
    }

    // 3a2. Strip dead instructions immediately after an unconditional exit up to
    // the enclosing `else` or `end`.
    {
        let mut any_dead = false;
        let mut i = 0;
        while i + 1 < n {
            if is_unconditional_exit(&instrs[i])
                && !matches!(instrs[i + 1], WInst::End | WInst::Else)
            {
                let mut k = i + 1;
                let mut depth = 0usize;
                while k < n {
                    match instrs[k] {
                        WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => depth += 1,
                        WInst::Else if depth == 0 => break,
                        WInst::End => {
                            if depth == 0 {
                                break;
                            }
                            depth -= 1;
                        }
                        _ => {}
                    }
                    k += 1;
                }
                if k > i + 1 {
                    for slot in &mut instrs[i + 1..k] {
                        *slot = WInst::Nop;
                    }
                    any_dead = true;
                    i = k;
                    continue;
                }
            }
            i += 1;
        }
        if any_dead {
            instrs.retain(|w| !matches!(w, WInst::Nop));
            return true;
        }
    }

    // 3a3. Batched constant-condition `if` folding: `i32.const k; if ... [else ...] end`.
    {
        let mut removed = vec![false; n];
        let mut any_folded = false;
        let mut i = 1;
        while i < n {
            if removed[i] {
                i += 1;
                continue;
            }
            if let (WInst::I32Const(c), WInst::If(bt)) = (&instrs[i - 1], &instrs[i]) {
                let end_i = ctl.end_of[i];
                let else_i = ctl.else_of[i];
                if else_i == usize::MAX {
                    if *c == 0 && *bt == BlockTy::Void {
                        removed[i - 1..=end_i].fill(true);
                        any_folded = true;
                        i = end_i + 1;
                        continue;
                    } else if *c != 0 && !used[i] {
                        removed[i - 1] = true;
                        removed[i] = true;
                        removed[end_i] = true;
                        any_folded = true;
                        i += 1;
                        continue;
                    }
                } else if !used[i] {
                    if *c != 0 {
                        removed[i - 1] = true;
                        removed[i] = true;
                        removed[else_i..=end_i].fill(true);
                        any_folded = true;
                        i += 1;
                        continue;
                    } else {
                        removed[i - 1..=else_i].fill(true);
                        removed[end_i] = true;
                        any_folded = true;
                        i = else_i + 1;
                        continue;
                    }
                }
            }
            i += 1;
        }
        if any_folded {
            rebuild_removing_marked(instrs, &removed, false);
            return true;
        }
    }

    // 3b. Fallthrough `br d` removal & branch threading (`br d` targeting void block
    // whose `end` is followed by `br`/`return`/`unreachable`, never targeting an `if`).
    {
        let mut stack: Vec<usize> = Vec::new();
        let mut changed_3b = false;
        let mut inserted_nop = false;
        for i in 0..n {
            match &instrs[i] {
                WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => stack.push(i),
                WInst::End => {
                    stack.pop();
                }
                WInst::Br(d) => {
                    let d = *d as usize;
                    if d < stack.len() {
                        let target_open = stack[stack.len() - 1 - d];
                        let is_loop = matches!(instrs[target_open], WInst::Loop(_));
                        let target_void = matches!(instrs[target_open], WInst::Block(BlockTy::Void) | WInst::If(BlockTy::Void));
                        // Fallthrough: `d+1` consecutive `end`s immediately after `br d`.
                        let falls_through = !is_loop
                            && (d == 0 || target_void)
                            && i + d + 1 < n
                            && (1..=d + 1).all(|k| matches!(instrs[i + k], WInst::End));
                        if falls_through {
                            instrs[i] = WInst::Nop;
                            changed_3b = true;
                            inserted_nop = true;
                            continue;
                        }
                        // Branch threading: `br d` -> void `block` -> `end` -> `br d2` / `return` / `unreachable`.
                        if matches!(instrs[target_open], WInst::Block(BlockTy::Void)) {
                            let end_i = ctl.end_of[target_open];
                            if end_i + 1 < n {
                                match instrs[end_i + 1] {
                                    WInst::Return if func_results == 0 => {
                                        instrs[i] = WInst::Return;
                                        changed_3b = true;
                                    }
                                    WInst::Unreachable => {
                                        instrs[i] = WInst::Unreachable;
                                        changed_3b = true;
                                    }
                                    WInst::Br(d2) => {
                                        let new_d = d + 1 + d2 as usize;
                                        if new_d < stack.len() {
                                            let outer_open = stack[stack.len() - 1 - new_d];
                                            if !matches!(instrs[outer_open], WInst::If(_))
                                                && matches!(instrs[outer_open], WInst::Block(BlockTy::Void) | WInst::Loop(BlockTy::Void))
                                            {
                                                instrs[i] = WInst::Br(new_d as u32);
                                                changed_3b = true;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                WInst::BrIf(d) => {
                    let d = *d as usize;
                    if d < stack.len() {
                        let target_open = stack[stack.len() - 1 - d];
                        if matches!(instrs[target_open], WInst::Block(BlockTy::Void)) {
                            let end_i = ctl.end_of[target_open];
                            if end_i + 1 < n
                                && let WInst::Br(d2) = instrs[end_i + 1]
                            {
                                let new_d = d + 1 + d2 as usize;
                                if new_d < stack.len() {
                                    let outer_open = stack[stack.len() - 1 - new_d];
                                    if matches!(instrs[outer_open], WInst::Block(BlockTy::Void) | WInst::Loop(BlockTy::Void)) {
                                        instrs[i] = WInst::BrIf(new_d as u32);
                                        changed_3b = true;
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if changed_3b {
            if inserted_nop {
                instrs.retain(|w| !matches!(w, WInst::Nop));
            }
            return true;
        }
    }

    // 3c. Batched `if` simplifications & tail-merging.
    // Walk backwards so nested `if`s are visited inside-out while maintaining the
    // live enclosing control stack `st` in O(1) space per open frame. Because `i`
    // strictly decreases and every accepted rewrite starts strictly after all
    // future candidates' `i`, a candidate `[c, d]` conflicts with a previously
    // accepted rewrite iff `d >= min_claimed_start`.
    let mut st: Vec<usize> = Vec::with_capacity(32);
    let mut heights_cache: Option<Option<Vec<InstHeight>>> = None;
    let mut edits: Vec<Edit> = Vec::new();
    let mut adjust_ranges: Vec<(usize, usize)> = Vec::new();
    let mut min_claimed_start = usize::MAX;

    for i in (0..n).rev() {
        match instrs[i] {
            WInst::End => {
                st.push(ctl.open_of[i]);
                continue;
            }
            WInst::Block(_) | WInst::Loop(_) => {
                st.pop();
                continue;
            }
            WInst::If(bt) => {
                st.pop();
                if bt != BlockTy::Void {
                    continue;
                }
            }
            _ => continue,
        }

        let end_i = ctl.end_of[i];
        let else_i = ctl.else_of[i];
        if end_i >= min_claimed_start {
            continue;
        }

        // Empty `if; end` -> `drop`.
        if else_i == usize::MAX && end_i == i + 1 {
            edits.push(Edit {
                start: i,
                end: end_i + 1,
                replacement: SmallVec::from_elem(WInst::Drop, 1),
            });
            min_claimed_start = i;
            continue;
        }

        // Empty `else` (`if; <A>; else; end`) -> `if; <A>; end`.
        if else_i != usize::MAX && else_i + 1 == end_i {
            edits.push(Edit {
                start: else_i,
                end: else_i + 1,
                replacement: SmallVec::new(),
            });
            min_claimed_start = i;
            continue;
        }

        // `if; br d; end` -> `br_if (d - 1)` (only when target is NOT an `if`).
        if else_i == usize::MAX
            && end_i == i + 2
            && let WInst::Br(d) = instrs[i + 1]
            && d >= 1
        {
            let target_d = (d - 1) as usize;
            if target_d < st.len() && !matches!(instrs[st[st.len() - 1 - target_d]], WInst::If(_)) {
                edits.push(Edit {
                    start: i,
                    end: end_i + 1,
                    replacement: SmallVec::from_elem(WInst::BrIf(d - 1), 1),
                });
                min_claimed_start = i;
                continue;
            }
        }

        // `if; return; end` in a void function -> `br_if func_depth` (targets function label, never an `if`).
        if else_i == usize::MAX
            && end_i == i + 2
            && func_results == 0
            && matches!(instrs[i + 1], WInst::Return)
        {
            let func_depth = st.len() as u32;
            edits.push(Edit {
                start: i,
                end: end_i + 1,
                replacement: SmallVec::from_elem(WInst::BrIf(func_depth), 1),
            });
            min_claimed_start = i;
            continue;
        }

        // No-`else` `if` tail-merging:
        // `if; <A>; <T>; br (d+1); end; <T>; br d` -> `if; <A>; end; <T>; br d`
        // (and same for `return` / `unreachable`).
        if else_i == usize::MAX && end_i > i + 1 {
            let exit_in = &instrs[end_i - 1];
            let expected_out = match *exit_in {
                WInst::Br(d) if d >= 1 => {
                    let td = (d - 1) as usize;
                    let arity = if td < st.len() {
                        match instrs[st[st.len() - 1 - td]] {
                            WInst::Block(bt) => bt.arity(),
                            WInst::Loop(_) => 0,
                            _ => usize::MAX,
                        }
                    } else {
                        usize::MAX
                    };
                    (arity != usize::MAX).then_some((WInst::Br(d - 1), arity))
                }
                WInst::Return => Some((WInst::Return, func_results)),
                WInst::Unreachable => Some((WInst::Unreachable, 0)),
                _ => None,
            };
            if let Some((want_out, arity)) = expected_out {
                // Find the next control/exit instruction after `end_i`.
                let mut k = end_i + 1;
                while k < n && !is_control(&instrs[k]) {
                    k += 1;
                }
                if k < n && k < min_claimed_start && instrs[k] == want_out {
                    let tail_after = &instrs[end_i + 1..k];
                    let len_t = tail_after.len();
                    let body_len = (end_i - 1) - (i + 1);
                    if len_t <= body_len
                        && instrs[end_i - 1 - len_t..end_i - 1] == *tail_after
                        && is_stack_balanced(tail_after, func_arities, arity)
                        && heights_cache
                            .get_or_insert_with(|| compute_inst_heights(instrs, func_arities, func_results))
                            .as_ref()
                            .is_some_and(|hs| {
                                let (h, base, unr) = hs[end_i - 1 - len_t];
                                unr || h == base
                            })
                    {
                        // Remove `<T>; <exit_in>` from the end of the `if` body.
                        edits.push(Edit {
                            start: end_i - 1 - len_t,
                            end: end_i,
                            replacement: SmallVec::new(),
                        });
                        min_claimed_start = i;
                        continue;
                    }
                }
            }
        }

        // With-`else` `if` tail-merging:
        // `if; <A>; <T>; <exit>; else; <B>; <T>; <exit>; end`
        // -> `if; <A>; else; <B>; end; <T>; <exit_outer>`
        // Never hoist when any branch in either arm targets this `if`'s label,
        // because such a branch jumps to `end` and must skip `<T>; <exit_outer>`.
        if else_i != usize::MAX
            && else_i > i + 1
            && end_i > else_i + 1
            && !used[i]
            && end_i + 1 < min_claimed_start
        {
            let exit_a = &instrs[else_i - 1];
            let exit_b = &instrs[end_i - 1];
            if exit_a == exit_b {
                let outer_exit = match *exit_a {
                    WInst::Br(d) if d >= 1 => {
                        let td = (d - 1) as usize;
                        let arity = if td < st.len() {
                            match instrs[st[st.len() - 1 - td]] {
                                WInst::Block(bt) => bt.arity(),
                                WInst::Loop(_) => 0,
                                _ => usize::MAX,
                            }
                        } else {
                            usize::MAX
                        };
                        (arity != usize::MAX).then_some((WInst::Br(d - 1), arity))
                    }
                    WInst::Return => Some((WInst::Return, func_results)),
                    WInst::Unreachable => Some((WInst::Unreachable, 0)),
                    _ => None,
                };
                if let Some((out_exit, arity)) = outer_exit {
                    // Find longest matching straight-line suffix `<T>` before both exits.
                    let mut max_match = 0usize;
                    while i + 1 + max_match < else_i - 1
                        && else_i + 1 + max_match < end_i - 1
                        && !is_control(&instrs[else_i - 2 - max_match])
                        && instrs[else_i - 2 - max_match] == instrs[end_i - 2 - max_match]
                    {
                        max_match += 1;
                    }
                    // Pick the longest suffix length `len_t <= max_match` that is stack-balanced
                    // and leaves both `if`/`else` arms stack-balanced at their frame base in O(max_match).
                    let mut best_t = None;
                    let mut delta: isize = 0;
                    let mut min_margin: isize = 0;
                    let check_arm_heights = |len_t: usize,
                                             cache: &mut Option<Option<Vec<InstHeight>>>|
                     -> bool {
                        cache
                            .get_or_insert_with(|| compute_inst_heights(instrs, func_arities, func_results))
                            .as_ref()
                            .is_some_and(|hs| {
                                let (ha, ba, ua) = hs[else_i - 1 - len_t];
                                let (hb, bb, ub) = hs[end_i - 1 - len_t];
                                (ua || ha == ba) && (ub || hb == bb)
                            })
                    };
                    if arity == 0 && check_arm_heights(0, &mut heights_cache) {
                        best_t = Some(0);
                    }
                    for len_t in 1..=max_match {
                        let Some((pops, pushes)) =
                            straight_line_effect(&instrs[end_i - 1 - len_t], func_arities)
                        else {
                            break;
                        };
                        let step = pushes as isize - pops as isize;
                        min_margin = (-(pops as isize)).min(step + min_margin);
                        delta += step;
                        if delta == arity as isize
                            && min_margin >= 0
                            && check_arm_heights(len_t, &mut heights_cache)
                        {
                            best_t = Some(len_t);
                        }
                    }
                    if let Some(len_t) = best_t {
                        let mut hoisted: SmallVec<[WInst; 2]> = SmallVec::with_capacity(len_t + 1);
                        hoisted.extend(instrs[end_i - 1 - len_t..end_i - 1].iter().cloned());
                        hoisted.push(out_exit);
                        // Remove `<T>; <exit>` from both arms and insert `<T>; <out_exit>` after `end`.
                        edits.push(Edit {
                            start: else_i - 1 - len_t,
                            end: else_i,
                            replacement: SmallVec::new(),
                        });
                        edits.push(Edit {
                            start: end_i - 1 - len_t,
                            end: end_i,
                            replacement: SmallVec::new(),
                        });
                        edits.push(Edit {
                            start: end_i + 1,
                            end: end_i + 1,
                            replacement: hoisted,
                        });
                        min_claimed_start = i;
                        continue;
                    }
                }
            }
        }

        // Generalized `if; <exiting BODY>; end; br d` -> `!cond; br_if d; <BODY'>`
        // (works even when `<BODY>` contains nested control flow!).
        if else_i == usize::MAX
            && end_i > i + 1
            && is_unconditional_exit(&instrs[end_i - 1])
            && !used[i]
            && end_i + 1 < min_claimed_start
        {
            // Target 1: `br d` right after `end_i` targeting a void non-`if` block/loop.
            if end_i + 1 < n
                && let WInst::Br(d) = instrs[end_i + 1]
                && (d as usize) < st.len()
                && matches!(instrs[st[st.len() - 1 - d as usize]], WInst::Block(BlockTy::Void) | WInst::Loop(BlockTy::Void))
            {
                let inv = i.checked_sub(1).and_then(|p| inverse_cmp_inst(&instrs[p]));
                let body_ends_fallthrough = if let WInst::Br(k) = instrs[end_i - 1]
                    && k >= 1
                {
                    let kd = (k - 1) as usize;
                    kd < st.len()
                        && matches!(instrs[st[st.len() - 1 - kd]], WInst::Block(BlockTy::Void))
                        && end_i + 2 + kd < n
                        && (0..=kd).all(|t| instrs[end_i + 2 + t] == WInst::End)
                } else {
                    false
                };
                if inv.as_ref().is_some_and(|v| v.len() <= 1) || body_ends_fallthrough {
                    adjust_ranges.push((i + 1, end_i));
                    edits.push(Edit {
                        start: end_i,
                        end: end_i + 2,
                        replacement: SmallVec::new(),
                    });
                    if let Some(mut rep) = inv {
                        rep.push(WInst::BrIf(d));
                        edits.push(Edit {
                            start: i - 1,
                            end: i + 1,
                            replacement: rep,
                        });
                        min_claimed_start = i - 1;
                    } else {
                        edits.push(Edit {
                            start: i,
                            end: i + 1,
                            replacement: SmallVec::from_buf([WInst::Plain(op::I32_EQZ), WInst::BrIf(d)]),
                        });
                        min_claimed_start = i;
                    }
                    continue;
                }
            }
            // Target 2: `end_i + 1` is the `end` of an enclosing void `block` (NOT `if`).
            if end_i + 1 < n
                && instrs[end_i + 1] == WInst::End
                && let Some(&parent) = st.last()
                && instrs[parent] == WInst::Block(BlockTy::Void)
                && let Some(mut rep) = i.checked_sub(1).and_then(|p| inverse_cmp_inst(&instrs[p]))
                && rep.len() <= 1
            {
                adjust_ranges.push((i + 1, end_i));
                edits.push(Edit {
                    start: end_i,
                    end: end_i + 1,
                    replacement: SmallVec::new(),
                });
                rep.push(WInst::BrIf(0));
                edits.push(Edit {
                    start: i - 1,
                    end: i + 1,
                    replacement: rep,
                });
                min_claimed_start = i - 1;
                continue;
            }
        }
    }

    if edits.is_empty() {
        return false;
    }
    for (start, end) in adjust_ranges {
        adjust_escaping_branches(instrs, start, end, -1);
    }
    apply_edits(instrs, &mut edits);
    true
}

/// `(start, end, orig_depths)`: escaping branches in `start..end` gain one
/// level, except the `br` sites in `orig_depths`, restored to `(pos, depth)`.
type BranchAdjust = (usize, usize, Vec<(usize, u32)>);

/// Pass 4: Block-level stack-closed suffix factoring (tail merging).
///
/// For any void `block B`, finds the most profitable stack-closed (`0 -> 0`)
/// straight-line suffix `S` shared by >= 2 edges leaving `B` (incoming `br B`
/// instructions plus `B`'s fallthrough end when reachable), wraps `B`'s body
/// in an inner void `block S_block`, redirects matching `br B`s to `br S_block`
/// (removing `S` from each), and emits `S` once right before `B`'s `end`.
///
/// To guarantee zero executed-instruction regressions, only factors when:
/// - `B`'s body ends in an unconditional exit (no `br 1` needed, 0 extra fuel), OR
/// - `B`'s fallthrough end itself matches `S` (no `br 1` needed, 0 extra fuel), OR
/// - `B` is outside any `loop` and savings exceed the 5-byte `block; br 1; end` overhead.
fn pass_factor_block_suffixes(instrs: &mut Vec<WInst>, func_arities: &[FuncArity]) -> bool {
    let Some(ctl) = build_ctl_map(instrs) else { return false };

    // Map each void `block` open index to the list of `br` indices targeting it,
    // and track whether each block sits inside an enclosing `loop`.
    let mut brs_to: rustc_hash::FxHashMap<usize, Vec<usize>> = rustc_hash::FxHashMap::default();
    let mut in_loop = vec![false; instrs.len()];
    let mut loop_depth = 0u32;
    let mut stack: Vec<usize> = Vec::new();
    for (i, inst) in instrs.iter().enumerate() {
        in_loop[i] = loop_depth > 0;
        match inst {
            WInst::Block(_) | WInst::If(_) => stack.push(i),
            WInst::Loop(_) => {
                stack.push(i);
                loop_depth += 1;
            }
            WInst::End => {
                if let Some(o) = stack.pop()
                    && matches!(instrs[o], WInst::Loop(_))
                {
                    loop_depth -= 1;
                }
            }
            WInst::Br(d) => {
                if let Some(&o) = stack.len().checked_sub(1 + *d as usize).and_then(|k| stack.get(k))
                    && instrs[o] == WInst::Block(BlockTy::Void)
                {
                    brs_to.entry(o).or_default().push(i);
                }
            }
            _ => {}
        }
    }

    // Check void blocks from innermost to outermost, batching all non-overlapping
    // factorable blocks into a single O(N) rebuild.
    let mut block_opens: Vec<usize> = brs_to.keys().copied().collect();
    block_opens.sort_unstable_by(|a, b| b.cmp(a));

    let mut edits: Vec<Edit> = Vec::new();
    let mut branch_adjusts: Vec<BranchAdjust> = Vec::new();
    let mut min_claimed_start = usize::MAX;

    for b_open in block_opens {
        let b_end = ctl.end_of[b_open];
        if b_end <= b_open + 2 || b_end >= min_claimed_start {
            continue;
        }
        let end_is_exit = is_unconditional_exit(&instrs[b_end - 1]);
        let sites = &brs_to[&b_open];

        // Collect straight-line suffix ranges `(start, pos, is_fallthrough)` for
        // each `br B` and (when reachable) `B`'s fallthrough end `b_end`.
        let mut site_ranges: Vec<(usize, usize, bool)> = Vec::with_capacity(sites.len() + 1);
        for &pos in sites {
            let mut s = pos;
            while s > b_open + 1 && !is_control(&instrs[s - 1]) {
                s -= 1;
            }
            if pos - s >= 2 {
                site_ranges.push((s, pos, false));
            }
        }
        if !end_is_exit {
            let mut s = b_end;
            while s > b_open + 1 && !is_control(&instrs[s - 1]) {
                s -= 1;
            }
            if b_end - s >= 2 {
                site_ranges.push((s, b_end, true));
            }
        }
        if site_ranges.len() < 2 {
            continue;
        }

        // Count candidate suffixes of length 2..=32 that are stack-closed (0 -> 0).
        // Track `(count, bytes, matches_fallthrough)`.
        let mut counts: rustc_hash::FxHashMap<&[WInst], (usize, usize, bool)> = rustc_hash::FxHashMap::default();
        for &(s, pos, is_ft) in &site_ranges {
            let max_l = (pos - s).min(32);
            let mut delta: isize = 0;
            let mut min_margin: isize = 0;
            for l in 1..=max_l {
                let Some((pops, pushes)) = straight_line_effect(&instrs[pos - l], func_arities) else {
                    break;
                };
                let step = pushes as isize - pops as isize;
                min_margin = (-(pops as isize)).min(step + min_margin);
                delta += step;
                if l >= 2 && delta == 0 && min_margin >= 0 {
                    let cand = &instrs[pos - l..pos];
                    let e = counts.entry(cand).or_insert((0, 0, false));
                    e.0 += 1;
                    if e.1 == 0 {
                        e.1 = cand.iter().map(encoded_inst_len).sum();
                    }
                    e.2 |= is_ft;
                }
            }
        }

        // Pick the suffix with the largest net byte savings.
        let mut best: Option<(usize, Vec<WInst>, bool)> = None; // (net_gain, suffix, needs_br1)
        for (cand, &(cnt, bytes, matches_ft)) in &counts {
            if cnt < 2 {
                continue;
            }
            let needs_br1 = !end_is_exit && !matches_ft;
            if needs_br1 && in_loop[b_open] {
                continue;
            }
            let overhead = if needs_br1 { 6 } else { 4 };
            let gross = (cnt - 1) * bytes;
            if gross > overhead {
                let net = gross - overhead;
                if best.as_ref().is_none_or(|b| net > b.0) {
                    best = Some((net, cand.to_vec(), needs_br1));
                }
            }
        }
        let Some((_, suffix, needs_br1)) = best else { continue };
        let slen = suffix.len();

        let mut matched_sites: Vec<(usize, bool)> = site_ranges
            .iter()
            .filter_map(|&(s, pos, is_ft)| {
                (pos - s >= slen && instrs[pos - slen..pos] == suffix[..]).then_some((pos, is_ft))
            })
            .collect();
        if matched_sites.len() < 2 {
            continue;
        }
        matched_sites.sort_unstable_by_key(|&(pos, _)| pos);

        // 1. Record branch-depth adjustment for `b_open+1..b_end` (+1 for the new
        //    inner `block S_block`), restoring matched `br` sites so they target `S_block`.
        let mut orig_depths: Vec<(usize, u32)> = Vec::new();
        for &(pos, is_ft) in &matched_sites {
            if !is_ft {
                let WInst::Br(d) = instrs[pos] else { unreachable!() };
                orig_depths.push((pos, d));
            }
        }
        branch_adjusts.push((b_open + 1, b_end, orig_depths));

        // 2. Queue O(N) edits: insert `block (void)` at `b_open + 1`, delete `<suffix>`
        //    from each matched site, and insert `[br 1;] end; <suffix>` before `b_end`.
        edits.push(Edit {
            start: b_open + 1,
            end: b_open + 1,
            replacement: SmallVec::from_elem(WInst::Block(BlockTy::Void), 1),
        });
        for &(pos, _) in &matched_sites {
            edits.push(Edit {
                start: pos - slen,
                end: pos,
                replacement: SmallVec::new(),
            });
        }
        let mut tail: SmallVec<[WInst; 2]> = SmallVec::with_capacity(2 + slen);
        if needs_br1 {
            tail.push(WInst::Br(1));
        }
        tail.push(WInst::End);
        tail.extend(suffix);
        edits.push(Edit {
            start: b_end,
            end: b_end,
            replacement: tail,
        });
        min_claimed_start = b_open;
    }

    if edits.is_empty() {
        return false;
    }
    for (start, end, orig_depths) in branch_adjusts {
        adjust_escaping_branches(instrs, start, end, 1);
        for (pos, orig_d) in orig_depths {
            instrs[pos] = WInst::Br(orig_d);
        }
    }
    apply_edits(instrs, &mut edits);
    true
}

/// Pass 4b: Function-level cold panic-tail (`...; unreachable`) factoring.
///
/// When >= 2 `unreachable` sites share an identical stack-closed (`0 -> 0`)
/// straight-line suffix ending in `unreachable` (e.g. duplicated panic calls),
/// wraps the function body in one outer void `block`, replaces each matching
/// `<suffix>; unreachable` with `br $outer`, and emits `<suffix>; unreachable`
/// once after the block's `end`. Zero executed-instruction overhead on normal paths.
fn pass_factor_panic_tails(instrs: &mut Vec<WInst>, func_arities: &[FuncArity], result_count: usize) -> bool {
    let n = instrs.len();
    if n < 6 {
        return false;
    }
    let Some(heights) = compute_inst_heights(instrs, func_arities, result_count) else {
        return false;
    };
    // Collect `(start, unr_pos, nesting_depth)` for every reachable `unreachable`
    // at stack height 0 (so turning it into `br $outer` never discards extra operands).
    let mut sites: Vec<(usize, usize, u32)> = Vec::new();
    let mut depth = 0u32;
    for (i, inst) in instrs.iter().enumerate() {
        match inst {
            WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => depth += 1,
            WInst::End => depth -= 1,
            WInst::Unreachable => {
                let (h, _base, unr) = heights[i];
                if unr || h != 0 {
                    continue;
                }
                let mut s = i;
                while s > 0 && !is_control(&instrs[s - 1]) {
                    s -= 1;
                }
                if i - s >= 2 {
                    sites.push((s, i, depth));
                }
            }
            _ => {}
        }
    }
    if sites.len() < 2 {
        return false;
    }

    let mut counts: rustc_hash::FxHashMap<&[WInst], (usize, usize)> = rustc_hash::FxHashMap::default();
    for &(s, pos, _) in &sites {
        let max_l = (pos - s).min(24);
        let mut delta: isize = 0;
        let mut min_margin: isize = 0;
        for l in 1..=max_l {
            let Some((pops, pushes)) = straight_line_effect(&instrs[pos - l], func_arities) else {
                break;
            };
            let step = pushes as isize - pops as isize;
            min_margin = (-(pops as isize)).min(step + min_margin);
            delta += step;
            if l >= 2 && delta == 0 && min_margin >= 0 {
                let cand = &instrs[pos - l..pos];
                let e = counts.entry(cand).or_insert((0, 0));
                e.0 += 1;
                if e.1 == 0 {
                    e.1 = cand.iter().map(encoded_inst_len).sum::<usize>() + 1; // +1 for `unreachable`
                }
            }
        }
    }

    let needs_ret = !is_unconditional_exit(&instrs[n - 1]);
    let overhead = if needs_ret { 5 } else { 4 }; // `block 0x40` (2) + `[return (1)]` + `end` (1) + margin
    let mut best: Option<(usize, Vec<WInst>)> = None;
    for (cand, &(cnt, bytes)) in &counts {
        if cnt < 2 {
            continue;
        }
        // Each replaced site emits `br d` (2B) instead of `<cand>; unreachable` (`bytes` B).
        let net = cnt * bytes;
        let cost = bytes + cnt * 2 + overhead;
        if net > cost && best.as_ref().is_none_or(|b| (net - cost) > b.0) {
            best = Some((net - cost, cand.to_vec()));
        }
    }
    let Some((_, suffix)) = best else { return false };
    let slen = suffix.len();

    let matched: Vec<(usize, u32)> = sites
        .iter()
        .filter_map(|&(s, pos, d)| (pos - s >= slen && instrs[pos - slen..pos] == suffix[..]).then_some((pos, d)))
        .collect();
    if matched.len() < 2 {
        return false;
    }

    // Shift any existing branches that target the function label by +1.
    adjust_escaping_branches(instrs, 0, n, 1);

    // Rebuild once in O(N): wrap in `block (void)`, replace every matched
    // `<suffix>; unreachable` with `br d`, and append `[return] end; <suffix>; unreachable`.
    let mut edits: Vec<Edit> = Vec::with_capacity(matched.len() + 2);
    edits.push(Edit {
        start: 0,
        end: 0,
        replacement: SmallVec::from_elem(WInst::Block(BlockTy::Void), 1),
    });
    for &(pos, d) in &matched {
        edits.push(Edit {
            start: pos - slen,
            end: pos + 1,
            replacement: SmallVec::from_elem(WInst::Br(d), 1),
        });
    }
    let mut tail: SmallVec<[WInst; 2]> = SmallVec::with_capacity(slen + 3);
    if needs_ret {
        tail.push(WInst::Return);
    }
    tail.push(WInst::End);
    tail.extend(suffix);
    tail.push(WInst::Unreachable);
    edits.push(Edit {
        start: n,
        end: n,
        replacement: tail,
    });
    apply_edits(instrs, &mut edits);
    true
}

type CompactEncoded = (Vec<u8>, Vec<LocalOp>, Vec<CtlOp>, Vec<u32>, Vec<u32>, Vec<u32>);

/// Encode `instrs` (without local declarations, with trailing function `end`)
/// while collecting metadata for [`crate::locals::compact`].
fn encode_for_compact(instrs: &[WInst]) -> CompactEncoded {
    let mut code = Vec::with_capacity(instrs.len() * 2 + 1);
    let mut ops = Vec::new();
    let mut ctl = Vec::new();
    let mut targets = Vec::new();
    let mut cmps = Vec::new();
    let mut zeros = Vec::new();

    for inst in instrs {
        let off = code.len() as u32;
        match inst {
            WInst::Unreachable => {
                ctl.push(CtlOp { off, kind: Ctl::Exit });
                code.push(op::UNREACHABLE);
            }
            WInst::Nop => code.push(op::NOP),
            WInst::Block(bt) => {
                ctl.push(CtlOp { off, kind: Ctl::Block });
                code.push(op::BLOCK);
                code.push(bt.byte());
            }
            WInst::Loop(bt) => {
                ctl.push(CtlOp { off, kind: Ctl::Loop });
                code.push(op::LOOP);
                code.push(bt.byte());
            }
            WInst::If(bt) => {
                ctl.push(CtlOp { off, kind: Ctl::If });
                code.push(op::IF);
                code.push(bt.byte());
            }
            WInst::Else => {
                ctl.push(CtlOp { off, kind: Ctl::Else });
                code.push(op::ELSE);
            }
            WInst::End => {
                ctl.push(CtlOp { off, kind: Ctl::End });
                code.push(op::END);
            }
            WInst::Br(d) => {
                ctl.push(CtlOp { off, kind: Ctl::Br(*d) });
                code.push(op::BR);
                uleb32(&mut code, *d);
            }
            WInst::BrIf(d) => {
                ctl.push(CtlOp { off, kind: Ctl::BrIf(*d) });
                code.push(op::BR_IF);
                uleb32(&mut code, *d);
            }
            WInst::BrTable(ts, def) => {
                let start = targets.len() as u32;
                targets.extend_from_slice(ts);
                targets.push(*def);
                ctl.push(CtlOp { off, kind: Ctl::BrTable { start, len: ts.len() as u32 + 1 } });
                code.push(op::BR_TABLE);
                uleb32(&mut code, ts.len() as u32);
                for &d in ts {
                    uleb32(&mut code, d);
                }
                uleb32(&mut code, *def);
            }
            WInst::Return => {
                ctl.push(CtlOp { off, kind: Ctl::Exit });
                code.push(op::RETURN);
            }
            WInst::Call(f) => {
                code.push(op::CALL);
                uleb32(&mut code, *f);
            }
            WInst::ReturnCall(f) => {
                ctl.push(CtlOp { off, kind: Ctl::Exit });
                code.push(op::RETURN_CALL);
                uleb32(&mut code, *f);
            }
            WInst::Drop => code.push(op::DROP),
            WInst::Select => code.push(op::SELECT),
            WInst::LocalGet(idx) => {
                ops.push(LocalOp { off, idx: *idx, kind: LocalOpKind::Get });
                code.push(op::LOCAL_GET);
                uleb32(&mut code, *idx);
            }
            WInst::LocalSet(idx) => {
                ops.push(LocalOp { off, idx: *idx, kind: LocalOpKind::Set });
                code.push(op::LOCAL_SET);
                uleb32(&mut code, *idx);
            }
            WInst::LocalTee(idx) => {
                ops.push(LocalOp { off, idx: *idx, kind: LocalOpKind::Tee });
                code.push(op::LOCAL_TEE);
                uleb32(&mut code, *idx);
            }
            WInst::GlobalGet(idx) => {
                code.push(op::GLOBAL_GET);
                uleb32(&mut code, *idx);
            }
            WInst::GlobalSet(idx) => {
                code.push(op::GLOBAL_SET);
                uleb32(&mut code, *idx);
            }
            WInst::Load { opc, align, mem, offset } | WInst::Store { opc, align, mem, offset } => {
                code.push(*opc);
                uleb32(&mut code, *align);
                if let Some(m) = *mem {
                    uleb32(&mut code, m);
                }
                uleb64(&mut code, *offset);
            }
            WInst::I32Const(v) => {
                if *v == 0 {
                    zeros.push(off);
                }
                code.push(op::I32_CONST);
                sleb32(&mut code, *v);
            }
            WInst::I64Const(v) => {
                if *v == 0 {
                    zeros.push(off);
                }
                code.push(op::I64_CONST);
                sleb64(&mut code, *v);
            }
            WInst::F32Const(b) => {
                if *b == [0; 4] {
                    zeros.push(off);
                }
                code.push(op::F32_CONST);
                code.extend_from_slice(b);
            }
            WInst::F64Const(b) => {
                if *b == [0; 8] {
                    zeros.push(off);
                }
                code.push(op::F64_CONST);
                code.extend_from_slice(b);
            }
            WInst::Plain(opc) => {
                if matches!(*opc, op::I32_EQZ..=op::I64_GE_U) {
                    cmps.push(off);
                }
                code.push(*opc);
            }
            WInst::Opaque { bytes, is_exit, .. } => {
                if *is_exit {
                    ctl.push(CtlOp { off, kind: Ctl::Exit });
                }
                code.extend_from_slice(bytes);
            }
        }
    }
    // Function-closing `end`.
    ctl.push(CtlOp { off: code.len() as u32, kind: Ctl::End });
    code.push(op::END);
    (code, ops, ctl, targets, cmps, zeros)
}

fn uleb64(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn encode_locals_and_code(locals: &[ValType], code: &[u8]) -> Vec<u8> {
    let mut runs: Vec<(u32, ValType)> = Vec::new();
    for &vt in locals {
        if let Some(last) = runs.last_mut()
            && last.1 == vt
        {
            last.0 += 1;
        } else {
            runs.push((1, vt));
        }
    }
    let mut out = Vec::with_capacity(runs.len() * 2 + 2 + code.len());
    uleb32(&mut out, runs.len() as u32);
    for (count, vt) in runs {
        uleb32(&mut out, count);
        out.push(vt as u8);
    }
    out.extend_from_slice(code);
    out
}

/// Pass 1a: Flatten stack-ordered parallel `local.set` sequences preceded by
/// pure pushes (`P_0; P_1; ...; local.set d_{m-1}; ...; local.set d_0`) into
/// sequential `P_0; local.set d_0; P_1; local.set d_1; ...` whenever no
/// destination local `d_a` is read by a later push `P_b` (`b > a`) and all
/// `d_*` are distinct. This exposes adjacent copies (`local.get x; local.set y`)
/// for `locals::compact` coalescing and constant propagation after inlining.
fn pass_flatten_parallel_sets(instrs: &mut [WInst]) -> bool {
    let is_pure_val_push = |w: &WInst| {
        matches!(
            w,
            WInst::I32Const(_)
                | WInst::I64Const(_)
                | WInst::F32Const(_)
                | WInst::F64Const(_)
                | WInst::LocalGet(_)
        )
    };
    let reads_local = |w: &WInst, x: u32| matches!(*w, WInst::LocalGet(y) if y == x);

    let n = instrs.len();
    let mut changed = false;
    let mut i = 0;
    while i < n {
        if !matches!(instrs[i], WInst::LocalSet(_)) {
            i += 1;
            continue;
        }
        let mut k = 0;
        while i + k < n && matches!(instrs[i + k], WInst::LocalSet(_)) {
            k += 1;
        }
        if k < 2 {
            i += 1;
            continue;
        }
        // Count immediately preceding single-instruction pure pushes (at most `k`).
        let mut m = 0;
        while m < k && i > m && is_pure_val_push(&instrs[i - 1 - m]) {
            m += 1;
        }
        if m == 0 {
            i += k;
            continue;
        }
        // Try the largest `total_sets` in `(m + 1).min(k)` down to `2` that is
        // dependency-free.
        let max_sets = (m + 1).min(k);
        let mut applied_sets = 0usize;
        for total_sets in (2..=max_sets).rev() {
            let used_pushes = total_sets.min(m);
            let push_start = i - used_pushes;
            let pushes = &instrs[push_start..i];
            // `dsts` in evaluation order (bottom of stack first).
            let mut dsts: SmallVec<[u32; 8]> = SmallVec::with_capacity(total_sets);
            for t in (0..total_sets).rev() {
                if let WInst::LocalSet(d) = instrs[i + t] {
                    dsts.push(d);
                }
            }
            // All destinations must be distinct.
            let mut ok = true;
            for a in 0..dsts.len() {
                if dsts[a + 1..].contains(&dsts[a]) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let has_leading_unknown = total_sets == used_pushes + 1;
            for (a, &d) in dsts.iter().enumerate() {
                let first_after = if has_leading_unknown { a } else { a + 1 };
                if pushes[first_after..].iter().any(|p| reads_local(p, d)) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let mut rep: SmallVec<[WInst; 16]> = SmallVec::with_capacity(used_pushes + total_sets);
            if has_leading_unknown {
                rep.push(WInst::LocalSet(dsts[0]));
                for idx in 0..used_pushes {
                    rep.push(std::mem::replace(&mut instrs[push_start + idx], WInst::Nop));
                    rep.push(WInst::LocalSet(dsts[idx + 1]));
                }
            } else {
                for idx in 0..used_pushes {
                    rep.push(std::mem::replace(&mut instrs[push_start + idx], WInst::Nop));
                    rep.push(WInst::LocalSet(dsts[idx]));
                }
            }
            for (dst, src) in instrs[push_start..i + total_sets].iter_mut().zip(rep) {
                *dst = src;
            }
            applied_sets = total_sets;
            changed = true;
            break;
        }
        if applied_sets > 0 {
            i += applied_sets;
        } else {
            i += k;
        }
    }
    changed
}

/// Pass 1b: Group & chain consecutive constant `local.set`s (and duplicate
/// `local.get` copies) so repeated constants share one push via `local.tee`:
/// `const C; local.set A; ...; const C; local.set B` -> `const C; local.tee A; local.set B`.
fn pass_const_set_chains(instrs: &mut Vec<WInst>) -> bool {
    let n = instrs.len();
    let mut out: Vec<WInst> = Vec::new();
    let mut changed = false;
    let mut i = 0;

    macro_rules! ensure_out {
        ($pos:expr) => {
            if !changed {
                out = Vec::with_capacity(n);
                for slot in &mut instrs[..$pos] {
                    out.push(std::mem::replace(slot, WInst::Nop));
                }
                changed = true;
            }
        };
    }

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum ConstKey {
        I32(i32),
        I64(i64),
    }

    while i < n {
        // Check for a run of `(I32Const | I64Const); LocalSet(dst)` pairs.
        if i + 1 < n
            && matches!(instrs[i], WInst::I32Const(_) | WInst::I64Const(_))
            && matches!(instrs[i + 1], WInst::LocalSet(_))
        {
            let run_start = i;
            let mut pairs: SmallVec<[(ConstKey, u32); 8]> = SmallVec::new();
            while i + 1 < n {
                let key = match instrs[i] {
                    WInst::I32Const(v) => Some(ConstKey::I32(v)),
                    WInst::I64Const(v) => Some(ConstKey::I64(v)),
                    _ => None,
                };
                if let (Some(k), WInst::LocalSet(dst)) = (key, &instrs[i + 1]) {
                    // Stop before a repeated target local so we never reorder two writes to the same local.
                    if pairs.iter().any(|&(_, d)| d == *dst) {
                        break;
                    }
                    pairs.push((k, *dst));
                    i += 2;
                } else {
                    break;
                }
            }
            if pairs.len() >= 2 {
                let mut has_dup = false;
                for a in 0..pairs.len() {
                    if pairs[a + 1..].iter().any(|&(k, _)| k == pairs[a].0) {
                        has_dup = true;
                        break;
                    }
                }
                if has_dup {
                    ensure_out!(run_start);
                    let mut emitted = [false; 64];
                    let mut emitted_dyn: Vec<bool> = Vec::new();
                    let is_emitted = |idx: usize, e: &[bool; 64], ed: &[bool]| {
                        if idx < 64 { e[idx] } else { ed[idx - 64] }
                    };
                    if pairs.len() > 64 {
                        emitted_dyn.resize(pairs.len() - 64, false);
                    }
                    for a in 0..pairs.len() {
                        if is_emitted(a, &emitted, &emitted_dyn) {
                            continue;
                        }
                        let key = pairs[a].0;
                        let mut dsts: SmallVec<[u32; 8]> = SmallVec::new();
                        for b in a..pairs.len() {
                            if !is_emitted(b, &emitted, &emitted_dyn) && pairs[b].0 == key {
                                if b < 64 {
                                    emitted[b] = true;
                                } else {
                                    emitted_dyn[b - 64] = true;
                                }
                                dsts.push(pairs[b].1);
                            }
                        }
                        match key {
                            ConstKey::I32(v) => out.push(WInst::I32Const(v)),
                            ConstKey::I64(v) => out.push(WInst::I64Const(v)),
                        }
                        for &d in &dsts[..dsts.len() - 1] {
                            out.push(WInst::LocalTee(d));
                        }
                        out.push(WInst::LocalSet(*dsts.last().unwrap()));
                    }
                    continue;
                }
            }
            if changed {
                for slot in &mut instrs[run_start..i] {
                    out.push(std::mem::replace(slot, WInst::Nop));
                }
            }
            continue;
        }
        // Adjacent identical `local.get A; local.set B; local.get A; local.set C`
        // (with distinct A, B, C) -> `local.get A; local.tee B; local.set C`.
        if i + 3 < n
            && let (WInst::LocalGet(a1), WInst::LocalSet(b), WInst::LocalGet(a2), WInst::LocalSet(c)) =
                (&instrs[i], &instrs[i + 1], &instrs[i + 2], &instrs[i + 3])
            && a1 == a2
            && a1 != b
            && a1 != c
            && b != c
        {
            let (a1, b, c) = (*a1, *b, *c);
            ensure_out!(i);
            out.push(WInst::LocalGet(a1));
            out.push(WInst::LocalTee(b));
            out.push(WInst::LocalSet(c));
            i += 4;
            continue;
        }
        if changed {
            out.push(std::mem::replace(&mut instrs[i], WInst::Nop));
        }
        i += 1;
    }
    if changed {
        *instrs = out;
    }
    changed
}

/// Pass 1c: CFG-aware forward constant/zero & copy propagation.
///
/// Tracks per-local known values across structured Wasm control flow (non-param
/// locals start at 0; loop-written locals are conservatively invalidated at
/// loop headers; merge points intersect all reachable incoming edges).
/// - Deletes redundant `const k; local.set x` (including `const 0; local.set x`
///   after disjoint exiting `if` branches) and `local.get a; local.set b` when
///   `x`/`b` already holds that exact value.
/// - Deletes redundant `local.tee x` when `x` already holds the value being set.
/// - Propagates small constants (`-64..=63`, 2-byte LEB) and low-index copies
///   (`a < 128`) into `local.get x`, unlocking constant folding, dead-branch
///   elimination, and dead-store elimination.
fn pass_forward_dataflow(
    instrs: &mut [WInst],
    param_types: &[ValType],
    local_types: &[ValType],
) -> bool {
    let total = param_types.len() + local_types.len();
    if total == 0 || total > 512 {
        return false;
    }
    let Some(ctl) = build_ctl_map(instrs) else { return false };

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum LVal {
        Unknown,
        I32(i32),
        I64(i64),
        Copy(u32),
    }

    #[derive(Clone)]
    struct DState {
        vals: Vec<LVal>,
        /// Conservative bitset of locals `src` that may appear in `LVal::Copy(src)`.
        copy_srcs: [u64; 8],
    }

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum FrameKind {
        Block,
        Loop,
        If,
    }

    struct Frame {
        kind: FrameKind,
        saved_at_if: Option<DState>,
        exit_state: Option<DState>,
        has_else: bool,
    }

    let invalidate = |st: &mut DState, x: u32| {
        let xu = x as usize;
        st.vals[xu] = LVal::Unknown;
        let bit = 1u64 << (xu & 63);
        if st.copy_srcs[xu >> 6] & bit != 0 {
            st.copy_srcs[xu >> 6] &= !bit;
            for v in st.vals.iter_mut() {
                if *v == LVal::Copy(x) {
                    *v = LVal::Unknown;
                }
            }
        }
    };

    let set_local = |st: &mut DState, dst: u32, raw: LVal| {
        let resolved = match raw {
            LVal::Copy(src) if src == dst => return,
            LVal::Copy(src) => match st.vals[src as usize] {
                LVal::I32(k) => LVal::I32(k),
                LVal::I64(k) => LVal::I64(k),
                LVal::Copy(root) if root != dst => LVal::Copy(root),
                _ => LVal::Copy(src),
            },
            other => other,
        };
        let du = dst as usize;
        let bit = 1u64 << (du & 63);
        if st.copy_srcs[du >> 6] & bit != 0 {
            st.copy_srcs[du >> 6] &= !bit;
            for v in st.vals.iter_mut() {
                if *v == LVal::Copy(dst) {
                    *v = LVal::Unknown;
                }
            }
        }
        if let LVal::Copy(src) = resolved {
            let su = src as usize;
            st.copy_srcs[su >> 6] |= 1u64 << (su & 63);
        }
        st.vals[du] = resolved;
    };

    let join = |acc: &mut Option<DState>, incoming: &Option<DState>| {
        let Some(inc) = incoming else { return };
        match acc {
            None => *acc = Some(inc.clone()),
            Some(a) => {
                let mut new_srcs = [0u64; 8];
                for (x, &y) in a.vals.iter_mut().zip(inc.vals.iter()) {
                    if *x != y {
                        *x = LVal::Unknown;
                    } else if let LVal::Copy(src) = *x {
                        let su = src as usize;
                        new_srcs[su >> 6] |= 1u64 << (su & 63);
                    }
                }
                a.copy_srcs = new_srcs;
            }
        }
    };

    let mut init = vec![LVal::Unknown; total];
    for (idx, &vt) in local_types.iter().enumerate() {
        let li = param_types.len() + idx;
        init[li] = match vt {
            ValType::I32 => LVal::I32(0),
            ValType::I64 => LVal::I64(0),
            _ => LVal::Unknown,
        };
    }

    let mut state: Option<DState> = Some(DState { vals: init, copy_srcs: [0; 8] });
    let mut frames: Vec<Frame> = Vec::new();
    // Immediately preceding known value on top of the stack:
    // `(Some(idx), val)` when pushed by a single removable const/get at `idx`,
    // `(None, val)` when left on stack by `local.tee`.
    let mut prev_push: Option<(Option<usize>, LVal)> = None;
    let mut changed = false;

    for i in 0..instrs.len() {
        match &instrs[i] {
            WInst::Block(_) => {
                prev_push = None;
                frames.push(Frame {
                    kind: FrameKind::Block,
                    saved_at_if: None,
                    exit_state: None,
                    has_else: false,
                });
            }
            WInst::Loop(_) => {
                prev_push = None;
                if let Some(ref mut st) = state {
                    let end_i = ctl.end_of[i];
                    let mut written = [0u64; 8];
                    let mut any_written = false;
                    for inst in &instrs[i + 1..end_i] {
                        if let WInst::LocalSet(x) | WInst::LocalTee(x) = *inst {
                            let xu = x as usize;
                            if xu < total {
                                written[xu >> 6] |= 1u64 << (xu & 63);
                                any_written = true;
                            }
                        }
                    }
                    if any_written {
                        let mut new_srcs = [0u64; 8];
                        for (idx, v) in st.vals.iter_mut().enumerate() {
                            if (written[idx >> 6] >> (idx & 63)) & 1 != 0 {
                                *v = LVal::Unknown;
                            } else if let LVal::Copy(src) = *v {
                                let su = src as usize;
                                if (written[su >> 6] >> (su & 63)) & 1 != 0 {
                                    *v = LVal::Unknown;
                                } else {
                                    new_srcs[su >> 6] |= 1u64 << (su & 63);
                                }
                            }
                        }
                        st.copy_srcs = new_srcs;
                    }
                }
                frames.push(Frame {
                    kind: FrameKind::Loop,
                    saved_at_if: None,
                    exit_state: None,
                    has_else: false,
                });
            }
            WInst::If(_) => {
                prev_push = None;
                frames.push(Frame {
                    kind: FrameKind::If,
                    saved_at_if: state.clone(),
                    exit_state: None,
                    has_else: false,
                });
            }
            WInst::Else => {
                prev_push = None;
                if let Some(f) = frames.last_mut() {
                    join(&mut f.exit_state, &state);
                    state = f.saved_at_if.take();
                    f.has_else = true;
                }
            }
            WInst::End => {
                prev_push = None;
                if let Some(mut f) = frames.pop() {
                    match f.kind {
                        FrameKind::Block => {
                            join(&mut f.exit_state, &state);
                            state = f.exit_state;
                        }
                        FrameKind::If => {
                            if !f.has_else {
                                join(&mut f.exit_state, &f.saved_at_if);
                            }
                            join(&mut f.exit_state, &state);
                            state = f.exit_state;
                        }
                        FrameKind::Loop => {}
                    }
                }
            }
            WInst::Br(d) => {
                prev_push = None;
                let d = *d as usize;
                let flen = frames.len();
                if state.is_some() && d < flen {
                    let f = &mut frames[flen - 1 - d];
                    if f.kind != FrameKind::Loop {
                        join(&mut f.exit_state, &state);
                    }
                }
                state = None;
            }
            WInst::BrIf(d) => {
                prev_push = None;
                let d = *d as usize;
                let flen = frames.len();
                if state.is_some() && d < flen {
                    let f = &mut frames[flen - 1 - d];
                    if f.kind != FrameKind::Loop {
                        join(&mut f.exit_state, &state);
                    }
                }
            }
            WInst::BrTable(ts, def) => {
                prev_push = None;
                let flen = frames.len();
                if state.is_some() {
                    for &d in ts.iter().chain(std::iter::once(def)) {
                        let d = d as usize;
                        if d < flen {
                            let f = &mut frames[flen - 1 - d];
                            if f.kind != FrameKind::Loop {
                                join(&mut f.exit_state, &state);
                            }
                        }
                    }
                }
                state = None;
            }
            WInst::Return | WInst::Unreachable | WInst::ReturnCall(_) => {
                prev_push = None;
                state = None;
            }
            WInst::Opaque { is_exit: true, .. } => {
                prev_push = None;
                state = None;
            }
            WInst::I32Const(v) => {
                prev_push = Some((Some(i), LVal::I32(*v)));
            }
            WInst::I64Const(v) => {
                prev_push = Some((Some(i), LVal::I64(*v)));
            }
            WInst::LocalGet(x) => {
                let x = *x;
                if let Some(ref st) = state
                    && (x as usize) < total
                {
                    match st.vals[x as usize] {
                        LVal::I32(k) if (-64..=63).contains(&k) => {
                            instrs[i] = WInst::I32Const(k);
                            prev_push = Some((Some(i), LVal::I32(k)));
                            changed = true;
                            continue;
                        }
                        LVal::I64(k) if (-64..=63).contains(&k) => {
                            instrs[i] = WInst::I64Const(k);
                            prev_push = Some((Some(i), LVal::I64(k)));
                            changed = true;
                            continue;
                        }
                        LVal::Copy(a) if a < 128 => {
                            instrs[i] = WInst::LocalGet(a);
                            prev_push = Some((Some(i), LVal::Copy(a)));
                            changed = true;
                            continue;
                        }
                        known => {
                            let val = match known {
                                LVal::Unknown => LVal::Copy(x),
                                other => other,
                            };
                            prev_push = Some((Some(i), val));
                            continue;
                        }
                    }
                }
                prev_push = Some((Some(i), LVal::Copy(x)));
            }
            WInst::LocalSet(x) => {
                let x = *x;
                let pushed = prev_push.take();
                if let Some(ref mut st) = state
                    && (x as usize) < total
                {
                    if let Some((p_idx, p_val)) = pushed {
                        let already_same = match (st.vals[x as usize], p_val) {
                            (LVal::I32(a), LVal::I32(b)) => a == b,
                            (LVal::I64(a), LVal::I64(b)) => a == b,
                            (LVal::Copy(a), LVal::Copy(b)) => a == b,
                            (_, LVal::Copy(b)) => b == x || st.vals[b as usize] == LVal::Copy(x),
                            _ => false,
                        };
                        if already_same && let Some(idx) = p_idx {
                            instrs[idx] = WInst::Nop;
                            instrs[i] = WInst::Nop;
                            changed = true;
                            continue;
                        }
                        set_local(st, x, p_val);
                    } else {
                        invalidate(st, x);
                    }
                }
            }
            WInst::LocalTee(x) => {
                let x = *x;
                let pushed = prev_push.take();
                if let Some(ref mut st) = state
                    && (x as usize) < total
                {
                    if let Some((_, p_val)) = pushed {
                        let already_same = match (st.vals[x as usize], p_val) {
                            (LVal::I32(a), LVal::I32(b)) => a == b,
                            (LVal::I64(a), LVal::I64(b)) => a == b,
                            (LVal::Copy(a), LVal::Copy(b)) => a == b,
                            (_, LVal::Copy(b)) => b == x || st.vals[b as usize] == LVal::Copy(x),
                            _ => false,
                        };
                        if already_same {
                            instrs[i] = WInst::Nop;
                            prev_push = Some((None, p_val));
                            changed = true;
                            continue;
                        }
                        set_local(st, x, p_val);
                        prev_push = Some((None, st.vals[x as usize]));
                    } else {
                        invalidate(st, x);
                    }
                }
            }
            WInst::Nop => {}
            _ => {
                prev_push = None;
            }
        }
    }
    changed
}

/// Pass 1d: Dominating CSE for invariant `local.get base; i32.const k; i32.add`
/// (and commutative `i32.const k; local.get base; i32.add`).
///
/// Only caches when `base` is an `i32` local never modified after its single
/// entry-point definition (either an unmodified parameter or the shadow-stack
/// pointer initialized once at depth 0), and an occurrence `first` strictly
/// dominates at least 2 later occurrences (in structured Wasm, `first < j` and
/// `scope_path(first)` is a prefix of `scope_path(j)`). Caches via `local.tee`
/// at `first`, so zero instructions execute on paths that do not reach `first`.
fn pass_cse_base_offsets(
    instrs: &mut Vec<WInst>,
    param_types: &[ValType],
    locals: &mut Vec<ValType>,
) -> bool {
    let total = param_types.len() + locals.len();
    if total == 0 || total >= 115 || instrs.len() < 9 {
        return false;
    }

    // Count writes to every local and record depth-0 single-write positions.
    let mut writes = vec![0u32; total];
    let mut write_pos = vec![usize::MAX; total];
    let mut write_at_top = vec![false; total];
    {
        let mut depth = 0usize;
        for (i, inst) in instrs.iter().enumerate() {
            match *inst {
                WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => depth += 1,
                WInst::End => depth = depth.saturating_sub(1),
                WInst::LocalSet(x) | WInst::LocalTee(x) if (x as usize) < total => {
                    writes[x as usize] += 1;
                    write_pos[x as usize] = i;
                    write_at_top[x as usize] = depth == 0;
                }
                _ => {}
            }
        }
    }

    let is_i32 = |x: usize| -> bool {
        if x < param_types.len() {
            param_types[x] == ValType::I32
        } else {
            locals.get(x - param_types.len()) == Some(&ValType::I32)
        }
    };

    // Single pass: track structured control scope path `(open_idx, in_else)`
    // and only snapshot it at matching invariant `(base, k)` `i32.add` triples.
    let n = instrs.len();
    type ScopePath = SmallVec<[(usize, bool); 8]>;
    let mut occs: rustc_hash::FxHashMap<(u32, i32), Vec<(usize, ScopePath)>> = rustc_hash::FxHashMap::default();
    let mut cur_scope: ScopePath = SmallVec::new();
    let mut i = 0;
    while i < n {
        match instrs[i] {
            WInst::Else => {
                if let Some(top) = cur_scope.last_mut() {
                    top.1 = true;
                }
                i += 1;
                continue;
            }
            WInst::End => {
                cur_scope.pop();
                i += 1;
                continue;
            }
            WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => {
                cur_scope.push((i, false));
                i += 1;
                continue;
            }
            _ => {}
        }
        if i + 2 < n {
            let matched = match (&instrs[i], &instrs[i + 1], &instrs[i + 2]) {
                (WInst::LocalGet(b), WInst::I32Const(k), WInst::Plain(op::I32_ADD))
                | (WInst::I32Const(k), WInst::LocalGet(b), WInst::Plain(op::I32_ADD))
                    if *k != 0 =>
                {
                    Some((*b, *k))
                }
                _ => None,
            };
            if let Some((b, k)) = matched {
                let bu = b as usize;
                let invariant = bu < total
                    && is_i32(bu)
                    && ((bu < param_types.len() && writes[bu] == 0)
                        || (writes[bu] == 1 && write_pos[bu] < i && write_at_top[bu]));
                if invariant {
                    occs.entry((b, k)).or_default().push((i, cur_scope.clone()));
                    i += 3;
                    continue;
                }
            }
        }
        i += 1;
    }

    // Find the best `(base, k)` where some occurrence `anchor` strictly dominates
    // `>= 2` later occurrences (saving >= 3 instrs, >= 4 bytes, and >= 3 fuel).
    let mut best: Option<(usize, Vec<usize>)> = None;
    let mut keys: Vec<(u32, i32)> = occs.keys().copied().collect();
    keys.sort_unstable();
    for key in keys {
        let positions = &occs[&key];
        if positions.len() < 3 {
            continue;
        }
        let mut dominated_any = vec![false; positions.len()];
        for (a_idx, (anchor, anc_scope)) in positions.iter().enumerate() {
            if dominated_any[a_idx] {
                continue;
            }
            let mut dom: Vec<usize> = Vec::new();
            for (rel_j, (pos, pos_scope)) in positions[a_idx + 1..].iter().enumerate() {
                if pos_scope.starts_with(anc_scope.as_slice()) {
                    dominated_any[a_idx + 1 + rel_j] = true;
                    dom.push(*pos);
                }
            }
            if dom.len() >= 2
                && best.as_ref().is_none_or(|(_, bdom)| dom.len() > bdom.len())
            {
                best = Some((*anchor, dom));
            }
        }
    }

    let Some((anchor, dominated)) = best else {
        return false;
    };

    let new_loc = (param_types.len() + locals.len()) as u32;
    locals.push(ValType::I32);

    // Rebuild `instrs`: insert `LocalTee(new_loc)` after `anchor + 2`, and
    // replace every dominated triple `pos..pos+3` with `LocalGet(new_loc)`.
    let mut out = Vec::with_capacity(n);
    let mut dom_k = 0usize;
    let mut p = 0usize;
    while p < n {
        if p == anchor {
            out.push(instrs[p].clone());
            out.push(instrs[p + 1].clone());
            out.push(instrs[p + 2].clone());
            out.push(WInst::LocalTee(new_loc));
            p += 3;
            continue;
        }
        if dom_k < dominated.len() && p == dominated[dom_k] {
            out.push(WInst::LocalGet(new_loc));
            dom_k += 1;
            p += 3;
            continue;
        }
        out.push(instrs[p].clone());
        p += 1;
    }
    *instrs = out;
    true
}

/// Optimize a single linked function body to a fixed point. Returns
/// `Some(new_body)` when the optimized body strictly improves
/// `(byte_len, num_locals, num_instrs)`.
pub(crate) fn optimize_body(
    body: &[u8],
    param_types: &[ValType],
    result_types: &[ValType],
    type_arities: &[FuncArity],
    func_arities: &[FuncArity],
) -> Option<Vec<u8>> {
    let result_count = result_types.len();
    // Bail out conservatively if any reachable branch discards extra operands
    // on the operand stack or if stack heights cannot be proven exact.
    if !check_body_stack_heights(body, result_count, type_arities, func_arities, true) {
        return None;
    }
    // Only optimize bodies whose parameters are standard scalar/vector types
    // understood by `locals::compact`.
    let (orig_locals_vec, orig_instrs_vec) = decode_body(body, type_arities)?;
    optimize_decoded_body(body, orig_locals_vec, orig_instrs_vec, param_types, result_types, type_arities, func_arities)
}

fn optimize_decoded_body(
    body: &[u8],
    orig_locals_vec: Vec<ValType>,
    orig_instrs_vec: Vec<WInst>,
    param_types: &[ValType],
    result_types: &[ValType],
    type_arities: &[FuncArity],
    func_arities: &[FuncArity],
) -> Option<Vec<u8>> {
    let result_count = result_types.len();
    if orig_instrs_vec.is_empty() {
        return None;
    }

    let score = |bytes: &[u8], nlocs: usize, ninstrs: usize| (bytes.len(), nlocs, ninstrs);
    let orig_score = score(body, orig_locals_vec.len(), orig_instrs_vec.len());

    let mut best_body: Vec<u8> = body.to_vec();
    let mut best_score = orig_score;
    let mut locals = orig_locals_vec;
    let mut instrs = orig_instrs_vec;

    // Iterate (peephole + dataflow + stackify + control-flow + suffix factoring ->
    // `locals::compact`) until a round produces no strict improvement in
    // `(bytes, locals, instrs)`, guaranteeing idempotency of `optimize_body`.
    for _outer in 0..8 {
        for _ in 0..16 {
            let mut round = false;
            while pass_local_peepholes(&mut instrs) {
                round = true;
            }
            if pass_flatten_parallel_sets(&mut instrs) {
                round = true;
                while pass_local_peepholes(&mut instrs) {}
            }
            if pass_forward_dataflow(&mut instrs, param_types, &locals) {
                round = true;
                while pass_local_peepholes(&mut instrs) {}
            }
            if pass_const_set_chains(&mut instrs) {
                round = true;
                while pass_local_peepholes(&mut instrs) {}
            }
            if pass_cse_base_offsets(&mut instrs, param_types, &mut locals) {
                round = true;
            }
            let mut stack_steps = 0;
            while stack_steps < 64 && pass_stackify(&mut instrs, func_arities) {
                round = true;
                stack_steps += 1;
                pass_local_peepholes(&mut instrs);
            }
            let mut ctl_steps = 0;
            while ctl_steps < 64 && pass_control_flow(&mut instrs, func_arities, result_count) {
                round = true;
                ctl_steps += 1;
                pass_local_peepholes(&mut instrs);
            }
            let mut suf_steps = 0;
            while suf_steps < 16 && pass_factor_block_suffixes(&mut instrs, func_arities) {
                round = true;
                suf_steps += 1;
            }
            if pass_factor_panic_tails(&mut instrs, func_arities, result_count) {
                round = true;
            }
            if !round {
                break;
            }
        }

        let (code, ops, ctl, targets, cmps, zeros) = encode_for_compact(&instrs);
        let mut all_types = Vec::with_capacity(param_types.len() + locals.len());
        all_types.extend_from_slice(param_types);
        all_types.extend_from_slice(&locals);
        let compacted = crate::locals::compact(
            &code,
            &mut [],
            &ops,
            &ctl,
            &targets,
            &cmps,
            &zeros,
            param_types.len() as u32,
            &all_types,
        );
        let cand_body = encode_locals_and_code(&compacted.locals, &compacted.code);
        if !validate_rewritten_body(&cand_body, param_types, result_types, type_arities, func_arities)
            || !check_body_stack_heights(&cand_body, result_count, type_arities, func_arities, true)
        {
            break;
        }
        let Some((cand_locals, cand_instrs)) = decode_body(&cand_body, type_arities) else {
            break;
        };
        let cand_score = score(&cand_body, cand_locals.len(), cand_instrs.len());
        if cand_score < best_score {
            best_body = cand_body;
            best_score = cand_score;
            locals = cand_locals;
            instrs = cand_instrs;
        } else {
            break;
        }
    }

    #[cfg(any(debug_assertions, test))]
    if best_score < orig_score
        && crate::shrink::check_no_branch_to_if(body).is_ok()
        && let Err(e) = crate::shrink::check_no_branch_to_if(&best_body)
    {
        panic!("peephole violated check_no_branch_to_if: {e}");
    }

    (best_score < orig_score).then_some(best_body)
}

/// Detect whether `body` is an exact forwarding trampoline of `num_params >= 1`
/// parameters (`0 locals; local.get 0; ...; local.get (k-1); call target; end`).
pub(crate) fn exact_forwarding_target(body: &[u8], num_params: usize) -> Option<u32> {
    if num_params == 0 {
        return None;
    }
    let mut r = Reader { b: body, p: 0 };
    if r.u32()? != 0 {
        return None;
    }
    for p in 0..num_params as u32 {
        if r.byte()? != op::LOCAL_GET || r.u32()? != p {
            return None;
        }
    }
    let opc = r.byte()?;
    if opc != op::CALL && opc != op::RETURN_CALL {
        return None;
    }
    let target = r.u32()?;
    if r.byte()? != op::END || !r.done() {
        return None;
    }
    Some(target)
}

/// Count how many trailing parameters (`num_params - k .. num_params`) of
/// `body` are never referenced by any `local.get`/`local.set`/`local.tee`.
pub(crate) fn trailing_unused_params(body: &[u8], num_params: usize, type_arities: &[FuncArity]) -> Option<usize> {
    if num_params == 0 {
        return Some(0);
    }
    let (_locals, instrs) = decode_body(body, type_arities)?;
    let mut used = vec![false; num_params];
    for inst in &instrs {
        if let WInst::LocalGet(x) | WInst::LocalSet(x) | WInst::LocalTee(x) = *inst
            && (x as usize) < num_params
        {
            used[x as usize] = true;
        }
    }
    let mut k = 0usize;
    while k < num_params && !used[num_params - 1 - k] {
        k += 1;
    }
    Some(k)
}

/// Rewrite `body` to drop its last `drop_k` unused parameters, shifting every
/// non-parameter local index down by `drop_k`.
pub(crate) fn drop_trailing_params(
    body: &[u8],
    num_params: usize,
    drop_k: usize,
    type_arities: &[FuncArity],
) -> Option<Vec<u8>> {
    if drop_k == 0 || drop_k > num_params {
        return None;
    }
    let (locals, mut instrs) = decode_body(body, type_arities)?;
    let np = num_params as u32;
    let dk = drop_k as u32;
    for inst in &mut instrs {
        match inst {
            WInst::LocalGet(x) | WInst::LocalSet(x) | WInst::LocalTee(x) => {
                if *x >= np {
                    *x -= dk;
                } else if *x >= np - dk {
                    return None;
                }
            }
            _ => {}
        }
    }
    let (code, _, _, _, _, _) = encode_for_compact(&instrs);
    Some(encode_locals_and_code(&locals, &code))
}

/// Insert `drop_k` `drop` instructions immediately before every `call target` /
/// `return_call target` in `body`, then re-optimize `body` with the updated
/// `func_arities` (so pure dropped arguments like `i32.const` / `local.get`
/// vanish cleanly).
pub(crate) fn insert_drops_before_calls(
    body: &[u8],
    target_func: u32,
    drop_k: usize,
    param_types: &[ValType],
    result_types: &[ValType],
    type_arities: &[FuncArity],
    func_arities: &[FuncArity],
) -> Option<Vec<u8>> {
    let (locals, instrs) = decode_body(body, type_arities)?;
    let mut out = Vec::with_capacity(instrs.len() + 8);
    let mut hit = false;
    for inst in instrs {
        match inst {
            WInst::Call(f) | WInst::ReturnCall(f) if f == target_func => {
                for _ in 0..drop_k {
                    out.push(WInst::Drop);
                }
                out.push(inst);
                hit = true;
            }
            other => out.push(other),
        }
    }
    if !hit {
        return None;
    }
    // Clean up pure dropped arguments (`const; drop`, `local.get; drop`) in-place
    // and run `locals::compact` only when peepholes removed instructions, avoiding
    // a full `optimize_body` pass over already-optimized callers.
    let mut peep_changed = false;
    while pass_local_peepholes(&mut out) {
        peep_changed = true;
    }
    let (code, ops, ctl, targets, cmps, zeros) = encode_for_compact(&out);
    let raw = encode_locals_and_code(&locals, &code);
    if !validate_rewritten_body(&raw, param_types, result_types, type_arities, func_arities) {
        return None;
    }
    if peep_changed && check_body_stack_heights(&raw, result_types.len(), type_arities, func_arities, true) {
        let mut all_types = Vec::with_capacity(param_types.len() + locals.len());
        all_types.extend_from_slice(param_types);
        all_types.extend_from_slice(&locals);
        let compacted = crate::locals::compact(
            &code,
            &mut [],
            &ops,
            &ctl,
            &targets,
            &cmps,
            &zeros,
            param_types.len() as u32,
            &all_types,
        );
        let cand = encode_locals_and_code(&compacted.locals, &compacted.code);
        if cand.len() < raw.len()
            && validate_rewritten_body(&cand, param_types, result_types, type_arities, func_arities)
            && check_body_stack_heights(&cand, result_types.len(), type_arities, func_arities, true)
        {
            return Some(cand);
        }
    }
    Some(raw)
}

/// Return the number of non-parameter locals declared by `body`.
pub(crate) fn body_local_count(body: &[u8]) -> Option<usize> {
    let mut r = Reader { b: body, p: 0 };
    let groups = r.u32()?;
    let mut total = 0usize;
    for _ in 0..groups {
        let n = r.u32()? as usize;
        let _vt = valtype_from_byte(r.byte()?)?;
        total = total.checked_add(n)?;
    }
    Some(total)
}

/// Check whether `body` is eligible for single-caller inlining. Returns
/// `Some((num_locals, num_instrs))` if the body decodes cleanly, contains no
/// tail-call opcodes (`return_call` / `return_call_indirect`), uses only scalar
/// zero-initializable locals, and either returns `<= 1` value or (for
/// multi-value returns) has no `return` and no branch targeting the function
/// label (so no typed block wrapper is needed).
pub(crate) fn is_inlineable_callee(
    body: &[u8],
    num_results: usize,
    type_arities: &[FuncArity],
    func_arities: &[FuncArity],
) -> Option<(usize, usize)> {
    if !check_body_stack_heights(body, num_results, type_arities, func_arities, true) {
        return None;
    }
    let (locals, instrs) = decode_body(body, type_arities)?;
    if !locals
        .iter()
        .all(|vt| matches!(vt, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64))
    {
        return None;
    }
    let mut cur_depth = 0u32;
    let mut needs_wrapper = false;
    for inst in &instrs {
        match inst {
            WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => cur_depth += 1,
            WInst::End => cur_depth = cur_depth.checked_sub(1)?,
            WInst::Return => needs_wrapper = true,
            WInst::Br(d) | WInst::BrIf(d) if *d >= cur_depth => needs_wrapper = true,
            WInst::BrTable(ts, def) if ts.iter().chain(std::iter::once(def)).any(|&d| d >= cur_depth) => {
                needs_wrapper = true;
            }
            WInst::ReturnCall(_) | WInst::Opaque { is_exit: true, .. } => return None,
            _ => {}
        }
    }
    if cur_depth != 0 || (num_results > 1 && needs_wrapper) {
        return None;
    }
    Some((locals.len(), instrs.len()))
}

/// Borrowed `(body, param_types, result_types)` of a callee eligible for inlining.
pub(crate) type InlineCallee<'a> = (&'a [u8], &'a [ValType], &'a [ValType]);

/// Inline every `call f` in `caller_body` where `f` is present in `callees`,
/// then run the full peephole + `locals::compact` pipeline on the resulting
/// body. Returns `Some((body, new_num_locals, optimized))`, where `optimized`
/// is true iff `optimize_decoded_body` ran on the returned body.
pub(crate) fn inline_callees_into(
    caller_body: &[u8],
    caller_params: &[ValType],
    caller_results: &[ValType],
    callees: &rustc_hash::FxHashMap<u32, InlineCallee<'_>>,
    type_arities: &[FuncArity],
    func_arities: &[FuncArity],
) -> Option<(Vec<u8>, usize, bool)> {
    if !check_body_stack_heights(caller_body, caller_results.len(), type_arities, func_arities, true) {
        return None;
    }
    let (mut caller_locals, caller_instrs) = decode_body(caller_body, type_arities)?;
    let mut out = Vec::with_capacity(caller_instrs.len() * 2);
    let mut any_inlined = false;

    for inst in caller_instrs {
        if let WInst::Call(f) = inst
            && let Some(&(c_body, c_params, c_results)) = callees.get(&f)
        {
            if !check_body_stack_heights(c_body, c_results.len(), type_arities, func_arities, true) {
                return None;
            }
            let (c_locals, c_instrs) = decode_body(c_body, type_arities)?;
            let base_loc = (caller_params.len() + caller_locals.len()) as u32;
            caller_locals.extend_from_slice(c_params);
            caller_locals.extend_from_slice(&c_locals);

            // 1. Pop arguments from stack in reverse into the callee's parameter slots.
            for p in (0..c_params.len() as u32).rev() {
                out.push(WInst::LocalSet(base_loc + p));
            }
            // 2. Zero-initialize callee's non-param locals (sound even inside loops;
            //    dead-def elimination & forward dataflow strip every redundant init).
            for (idx, &vt) in c_locals.iter().enumerate() {
                let z = match vt {
                    ValType::I32 => WInst::I32Const(0),
                    ValType::I64 => WInst::I64Const(0),
                    ValType::F32 => WInst::F32Const([0; 4]),
                    ValType::F64 => WInst::F64Const([0; 8]),
                    _ => return None,
                };
                out.push(z);
                out.push(WInst::LocalSet(base_loc + c_params.len() as u32 + idx as u32));
            }
            // 3. Emit callee body, wrapping in `block (result R) ... end` when
            //    `results.len() <= 1` (multi-result callees are only inlined when
            //    they have no `return` and no branch to function depth).
            let wrap = c_results.len() <= 1;
            if wrap {
                let bt = if c_results.is_empty() {
                    BlockTy::Void
                } else {
                    BlockTy::Val(c_results[0])
                };
                out.push(WInst::Block(bt));
            }
            let mut cur_depth = 0u32;
            for mut ci in c_instrs {
                match &mut ci {
                    WInst::Block(_) | WInst::Loop(_) | WInst::If(_) => cur_depth += 1,
                    WInst::End => cur_depth = cur_depth.checked_sub(1)?,
                    WInst::Return => {
                        if !wrap {
                            return None;
                        }
                        out.push(WInst::Br(cur_depth));
                        continue;
                    }
                    WInst::Br(d) | WInst::BrIf(d) if !wrap && *d >= cur_depth => return None,
                    WInst::BrTable(ts, def)
                        if !wrap && ts.iter().chain(std::iter::once(&*def)).any(|&d| d >= cur_depth) =>
                    {
                        return None;
                    }
                    WInst::ReturnCall(_) | WInst::Opaque { is_exit: true, .. } => return None,
                    WInst::LocalGet(x) | WInst::LocalSet(x) | WInst::LocalTee(x) => {
                        *x = x.checked_add(base_loc)?;
                    }
                    _ => {}
                }
                out.push(ci);
            }
            if cur_depth != 0 {
                return None;
            }
            if wrap {
                out.push(WInst::End);
            }
            any_inlined = true;
            continue;
        }
        out.push(inst);
    }

    if !any_inlined {
        return None;
    }

    let (code, _, _, _, _, _) = encode_for_compact(&out);
    let raw = encode_locals_and_code(&caller_locals, &code);
    if !validate_rewritten_body(&raw, caller_params, caller_results, type_arities, func_arities) {
        return None;
    }
    // `raw` was built from exact-height caller and callee bodies, and
    // `optimize_decoded_body` validates any improved candidate before returning it.
    let (best, optimized) = if check_body_stack_heights(&raw, caller_results.len(), type_arities, func_arities, true) {
        (
            optimize_decoded_body(
                &raw,
                caller_locals,
                out,
                caller_params,
                caller_results,
                type_arities,
                func_arities,
            )
            .unwrap_or(raw),
            true,
        )
    } else {
        (raw, false)
    };
    let new_locs = body_local_count(&best)?;
    Some((best, new_locs, optimized))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_body(locals: &[ValType], instrs: &[WInst]) -> Vec<u8> {
        let (code, _, _, _, _, _) = encode_for_compact(instrs);
        encode_locals_and_code(locals, &code)
    }

    fn run_opt(
        params: &[ValType],
        results: &[ValType],
        locals: &[ValType],
        instrs: &[WInst],
    ) -> (Vec<ValType>, Vec<WInst>) {
        let body = encode_body(locals, instrs);
        let opt = optimize_body(&body, params, results, &[], &[]).unwrap_or(body);
        crate::shrink::check_no_branch_to_if(&opt).expect("check_no_branch_to_if");
        decode_body(&opt, &[]).expect("decode optimized body")
    }

    #[test]
    fn peephole_i64_shift_wrap_extend_and_cmp_eqz_soundness() {
        // Sound: `shr_u 32; wrap; extend_u` folds away `wrap; extend_u`.
        let (_, out) = run_opt(
            &[ValType::I64],
            &[ValType::I64],
            &[],
            &[
                WInst::LocalGet(0),
                WInst::I64Const(32),
                WInst::Plain(op::I64_SHR_U),
                WInst::Plain(op::I32_WRAP_I64),
                WInst::Plain(op::I64_EXTEND_I32_U),
            ],
        );
        assert_eq!(
            out,
            vec![WInst::LocalGet(0), WInst::I64Const(32), WInst::Plain(op::I64_SHR_U)]
        );

        // Negative soundness: `shr_u 16; wrap; extend_u` MUST NOT fold (upper 16 bits may be non-zero).
        let (_, out_neg) = run_opt(
            &[ValType::I64],
            &[ValType::I64],
            &[],
            &[
                WInst::LocalGet(0),
                WInst::I64Const(16),
                WInst::Plain(op::I64_SHR_U),
                WInst::Plain(op::I32_WRAP_I64),
                WInst::Plain(op::I64_EXTEND_I32_U),
            ],
        );
        assert!(out_neg.contains(&WInst::Plain(op::I32_WRAP_I64)));
        assert!(out_neg.contains(&WInst::Plain(op::I64_EXTEND_I32_U)));

        // Sound: integer `i32.lt_u; i32.eqz` -> `i32.ge_u`.
        let (_, out_cmp) = run_opt(
            &[ValType::I32, ValType::I32],
            &[ValType::I32],
            &[],
            &[
                WInst::LocalGet(0),
                WInst::LocalGet(1),
                WInst::Plain(op::I32_LT_U),
                WInst::Plain(op::I32_EQZ),
            ],
        );
        assert_eq!(
            out_cmp,
            vec![WInst::LocalGet(0), WInst::LocalGet(1), WInst::Plain(op::I32_GE_U)]
        );

        // Negative soundness (NaN): `f32.lt; i32.eqz` MUST NOT fold to `f32.ge`.
        let (_, out_flt) = run_opt(
            &[ValType::F32, ValType::F32],
            &[ValType::I32],
            &[],
            &[
                WInst::LocalGet(0),
                WInst::LocalGet(1),
                WInst::Plain(op::F32_LT),
                WInst::Plain(op::I32_EQZ),
            ],
        );
        assert_eq!(
            out_flt,
            vec![
                WInst::LocalGet(0),
                WInst::LocalGet(1),
                WInst::Plain(op::F32_LT),
                WInst::Plain(op::I32_EQZ),
            ]
        );
    }

    #[test]
    fn peephole_load8_u_mask_soundness() {
        let load8_u = WInst::Load { opc: op::I32_LOAD8_U, align: 0, mem: None, offset: 0 };
        let load8_s = WInst::Load { opc: op::I32_LOAD8_S, align: 0, mem: None, offset: 0 };

        // Sound: `load8_u + (-1)` in `[-1, 254]`, so `& 255 == 0` iff `== 0`.
        let (_, out) = run_opt(
            &[ValType::I32],
            &[ValType::I32],
            &[],
            &[
                WInst::LocalGet(0),
                load8_u.clone(),
                WInst::I32Const(-1),
                WInst::Plain(op::I32_ADD),
                WInst::I32Const(255),
                WInst::Plain(op::I32_AND),
                WInst::Plain(op::I32_EQZ),
            ],
        );
        assert!(!out.contains(&WInst::Plain(op::I32_AND)));

        // Negative soundness: `load8_u + 255` in `[255, 510]`, where `1 + 255 = 256` has `& 255 == 0`
        // while `!= 0`, so `& 255` MUST stay!
        let (_, out_pos) = run_opt(
            &[ValType::I32],
            &[ValType::I32],
            &[],
            &[
                WInst::LocalGet(0),
                load8_u,
                WInst::I32Const(255),
                WInst::Plain(op::I32_ADD),
                WInst::I32Const(255),
                WInst::Plain(op::I32_AND),
                WInst::Plain(op::I32_EQZ),
            ],
        );
        assert!(out_pos.contains(&WInst::Plain(op::I32_AND)));

        // Negative soundness: `load8_s + (-1)` can be `-129`, MUST NOT drop `& 255`.
        let (_, out_signed) = run_opt(
            &[ValType::I32],
            &[ValType::I32],
            &[],
            &[
                WInst::LocalGet(0),
                load8_s,
                WInst::I32Const(-1),
                WInst::Plain(op::I32_ADD),
                WInst::I32Const(255),
                WInst::Plain(op::I32_AND),
                WInst::Plain(op::I32_EQZ),
            ],
        );
        assert!(out_signed.contains(&WInst::Plain(op::I32_AND)));
    }

    #[test]
    fn peephole_parallel_set_flatten_preserves_swap() {
        // Sound non-interfering parallel copy flattens cleanly.
        let mut ok_seq = vec![
            WInst::LocalGet(0),
            WInst::LocalGet(1),
            WInst::LocalSet(3),
            WInst::LocalSet(2),
        ];
        assert!(pass_flatten_parallel_sets(&mut ok_seq));
        assert_eq!(
            ok_seq,
            vec![
                WInst::LocalGet(0),
                WInst::LocalSet(2),
                WInst::LocalGet(1),
                WInst::LocalSet(3),
            ]
        );

        // Negative soundness: parallel swap `(0, 1) <- (1, 0)` MUST NOT flatten!
        let mut swap_seq = vec![
            WInst::LocalGet(0),
            WInst::LocalGet(1),
            WInst::LocalSet(0),
            WInst::LocalSet(1),
        ];
        let orig = swap_seq.clone();
        assert!(!pass_flatten_parallel_sets(&mut swap_seq));
        assert_eq!(swap_seq, orig);
    }

    #[test]
    fn peephole_const_set_chains_and_forward_dataflow_soundness() {
        // Disjoint exiting `if` sets local 1 to 99 and returns; after `end`,
        // local 1 is still guaranteed 0, so `i32.const 0; local.set 1` is dead
        // and `local.get 1` propagates to `0`.
        let (_, out) = run_opt(
            &[ValType::I32],
            &[ValType::I32],
            &[ValType::I32],
            &[
                WInst::LocalGet(0),
                WInst::If(BlockTy::Void),
                WInst::I32Const(99),
                WInst::LocalSet(1),
                WInst::LocalGet(1),
                WInst::Return,
                WInst::End,
                WInst::I32Const(0),
                WInst::LocalSet(1),
                WInst::LocalGet(1),
            ],
        );
        // After propagation & folding, local 1 is completely eliminated!
        assert!(!out.iter().any(|w| matches!(w, WInst::LocalSet(1) | WInst::LocalGet(1))));

        // Negative soundness (loop): a write inside a loop prevents treating
        // `local 1` as 0 on subsequent iterations.
        let mut loop_ins = vec![
            WInst::Loop(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::I32Const(0),
            WInst::LocalSet(1),
            WInst::End,
            WInst::LocalGet(1),
            WInst::I32Const(1),
            WInst::Plain(op::I32_ADD),
            WInst::LocalTee(1),
            WInst::LocalGet(0),
            WInst::Plain(op::I32_LT_U),
            WInst::BrIf(0),
            WInst::End,
            WInst::LocalGet(1),
        ];
        let changed = pass_forward_dataflow(&mut loop_ins, &[ValType::I32], &[ValType::I32]);
        assert!(!changed, "loop-carried local must not be folded to constant 0");
    }

    #[test]
    fn peephole_cse_base_offsets_dominance_soundness() {
        // Sound: 3 dominated occurrences of `local.get 0 + 16` cache into a new local.
        let mut ins = vec![
            WInst::LocalGet(0),
            WInst::I32Const(16),
            WInst::Plain(op::I32_ADD),
            WInst::Drop,
            WInst::LocalGet(0),
            WInst::I32Const(16),
            WInst::Plain(op::I32_ADD),
            WInst::Drop,
            WInst::LocalGet(0),
            WInst::I32Const(16),
            WInst::Plain(op::I32_ADD),
            WInst::Drop,
        ];
        let mut locs = Vec::new();
        assert!(pass_cse_base_offsets(&mut ins, &[ValType::I32], &mut locs));
        assert_eq!(locs, vec![ValType::I32]);
        assert_eq!(ins.iter().filter(|w| **w == WInst::LocalTee(1)).count(), 1);
        assert_eq!(ins.iter().filter(|w| **w == WInst::LocalGet(1)).count(), 2);

        // Negative soundness: 3 occurrences in mutually exclusive `if`/`else` arms
        // where none dominates another MUST NOT be cached.
        let mut sibling = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::I32Const(16),
            WInst::Plain(op::I32_ADD),
            WInst::Drop,
            WInst::Else,
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::I32Const(16),
            WInst::Plain(op::I32_ADD),
            WInst::Drop,
            WInst::Else,
            WInst::LocalGet(0),
            WInst::I32Const(16),
            WInst::Plain(op::I32_ADD),
            WInst::Drop,
            WInst::End,
            WInst::End,
        ];
        let mut locs2 = Vec::new();
        assert!(!pass_cse_base_offsets(&mut sibling, &[ValType::I32], &mut locs2));
        assert!(locs2.is_empty());
    }

    #[test]
    fn stack_height_prepass_accepts_normal_polymorphic_and_rejects_excess_branches() {
        let panic_arities = [
            FuncArity { params: 1, results: 1 }, // f0: caller
            FuncArity { params: 2, results: 0 }, // f1: panic(ptr, len)
        ];

        // Normal Rust/Forge function with duplicated panic tails + polymorphic dead code
        // after `unreachable` + nested `block (result i32)` with `br 1` inside an `if`:
        // MUST be accepted by the pre-pass AND optimized (panic tails factored, dead code stripped).
        let normal_rust_body = encode_body(
            &[],
            &[
                WInst::I32Const(10),
                WInst::Block(BlockTy::Val(ValType::I32)),
                WInst::LocalGet(0),
                WInst::If(BlockTy::Void),
                WInst::I32Const(42),
                WInst::Br(1),
                WInst::I32Const(99), // dead code after `br`
                WInst::Drop,
                WInst::End,
                WInst::LocalGet(0),
                WInst::I32Const(5),
                WInst::Plain(op::I32_EQ),
                WInst::If(BlockTy::Void),
                WInst::I32Const(100),
                WInst::I32Const(12),
                WInst::Call(1),
                WInst::Unreachable,
                WInst::End,
                WInst::I32Const(100),
                WInst::I32Const(12),
                WInst::Call(1),
                WInst::Unreachable,
                WInst::End,
                WInst::Plain(op::I32_ADD),
            ],
        );
        assert!(
            check_body_stack_heights(&normal_rust_body, 1, &[], &panic_arities, true),
            "normal Rust/Forge polymorphic panic-tail function must pass stack-height pre-pass"
        );
        let opt = optimize_body(
            &normal_rust_body,
            &[ValType::I32],
            &[ValType::I32],
            &[],
            &panic_arities,
        )
        .expect("normal Rust/Forge function must still be optimized");
        assert!(opt.len() < normal_rust_body.len());

        // Normal function with duplicated top-level panic tails at stack height 0:
        // panic-tail factoring must still fire and reduce size.
        let factorable_panics = encode_body(
            &[],
            &[
                WInst::LocalGet(0),
                WInst::If(BlockTy::Void),
                WInst::I32Const(10000),
                WInst::I32Const(120),
                WInst::Call(1),
                WInst::Unreachable,
                WInst::End,
                WInst::LocalGet(0),
                WInst::I32Const(1),
                WInst::Plain(op::I32_EQ),
                WInst::If(BlockTy::Void),
                WInst::I32Const(10000),
                WInst::I32Const(120),
                WInst::Call(1),
                WInst::Unreachable,
                WInst::End,
                WInst::LocalGet(0),
                WInst::I32Const(2),
                WInst::Plain(op::I32_EQ),
                WInst::If(BlockTy::Void),
                WInst::I32Const(10000),
                WInst::I32Const(120),
                WInst::Call(1),
                WInst::Unreachable,
                WInst::End,
                WInst::LocalGet(0),
            ],
        );
        assert!(check_body_stack_heights(&factorable_panics, 1, &[], &panic_arities, true));
        let opt_panics = optimize_body(
            &factorable_panics,
            &[ValType::I32],
            &[ValType::I32],
            &[],
            &panic_arities,
        )
        .expect("duplicated height-0 panic tails must still factor");
        assert!(opt_panics.len() < factorable_panics.len());
        let (_, opt_panic_instrs) = decode_body(&opt_panics, &[]).unwrap();
        assert_eq!(
            opt_panic_instrs.iter().filter(|w| **w == WInst::Call(1)).count(),
            1,
            "all 3 duplicated panic tails should factor into a single call"
        );

        // Excess-operand `br_if` must be rejected by `require_no_excess_branches = true`
        // while accepted by `require_no_excess_branches = false`.
        let excess_br_if = encode_body(
            &[],
            &[
                WInst::Block(BlockTy::Val(ValType::I32)),
                WInst::I32Const(99),
                WInst::I32Const(42),
                WInst::LocalGet(0),
                WInst::BrIf(0),
                WInst::Drop,
                WInst::Drop,
                WInst::I32Const(7),
                WInst::End,
            ],
        );
        assert!(!check_body_stack_heights(&excess_br_if, 1, &[], &[], true));
        assert!(check_body_stack_heights(&excess_br_if, 1, &[], &[], false));
        assert!(optimize_body(&excess_br_if, &[ValType::I32], &[ValType::I32], &[], &[]).is_none());

        // Excess-operand `br_table` must be rejected.
        let excess_br_table = encode_body(
            &[],
            &[
                WInst::Block(BlockTy::Void),
                WInst::I32Const(11),
                WInst::Block(BlockTy::Void),
                WInst::LocalGet(0),
                WInst::BrTable(SmallVec::from_slice(&[0]), 1),
                WInst::End,
                WInst::Drop,
                WInst::End,
                WInst::I32Const(0),
            ],
        );
        assert!(!check_body_stack_heights(&excess_br_table, 1, &[], &[], true));
        assert!(check_body_stack_heights(&excess_br_table, 1, &[], &[], false));

        // Excess-operand `return` inside a nested block must be rejected.
        let excess_ret = encode_body(
            &[],
            &[
                WInst::I64Const(1),
                WInst::Block(BlockTy::Void),
                WInst::I32Const(42),
                WInst::Return,
                WInst::End,
                WInst::Drop,
                WInst::I32Const(0),
            ],
        );
        assert!(!check_body_stack_heights(&excess_ret, 1, &[], &[], true));
        assert!(check_body_stack_heights(&excess_ret, 1, &[], &[], false));

        // Type-indexed multi-value block (`block (type 0)` where type 0 is `(i32) -> (i32, i32)`)
        // and typed select (`0x1C 0x01 0x7F`) are accurately tracked; unknown opcodes bail out.
        let mv_types = [FuncArity { params: 1, results: 2 }];
        // local.get 0; block (type 0): local.get 0; end; i32.add; end
        let mv_body = vec![0, 0x20, 0, 0x02, 0x00, 0x20, 0, 0x0B, 0x6A, 0x0B];
        assert!(check_body_stack_heights(&mv_body, 1, &mv_types, &[], true));
        // typed select: i32.const 1; i32.const 2; local.get 0; select (result i32); end
        let typed_sel = vec![0, 0x41, 1, 0x41, 2, 0x20, 0, 0x1C, 0x01, 0x7F, 0x0B];
        assert!(check_body_stack_heights(&typed_sel, 1, &[], &[], true));
        // unknown opcode 0x06 must bail out conservatively.
        let unknown_op = vec![0, 0x06, 0x40, 0x0B, 0x0B];
        assert!(!check_body_stack_heights(&unknown_op, 0, &[], &[], true));

        // Post-rewrite validator rejects invalid stack balance and type mismatches.
        let invalid_extra_val = encode_body(&[], &[WInst::I32Const(1), WInst::I32Const(2)]);
        assert!(!validate_rewritten_body(&invalid_extra_val, &[], &[ValType::I32], &[], &[]));
        let invalid_type_mismatch = encode_body(&[], &[WInst::I64Const(1)]);
        assert!(!validate_rewritten_body(&invalid_type_mismatch, &[], &[ValType::I32], &[], &[]));
    }

    #[test]
    fn peephole_flattens_multiple_parallel_sets_in_one_pass_and_invalidates_loop_copies() {
        // 32 independent parallel-set sites must all flatten in a single pass.
        let mut instrs = Vec::new();
        for k in 0..32u32 {
            instrs.push(WInst::I32Const(k as i32));
            instrs.push(WInst::I32Const((k + 100) as i32));
            instrs.push(WInst::LocalSet(1));
            instrs.push(WInst::LocalSet(0));
            instrs.push(WInst::LocalGet(0));
            instrs.push(WInst::LocalGet(1));
            instrs.push(WInst::Plain(op::I32_ADD));
            instrs.push(WInst::Drop);
        }
        assert!(pass_flatten_parallel_sets(&mut instrs));
        assert!(
            !pass_flatten_parallel_sets(&mut instrs),
            "second pass must be a no-op once all sites flattened in one pass"
        );

        // `pass_forward_dataflow` bitmask loop invalidation must clear both
        // directly written locals and transitive copies of written locals,
        // while keeping loop-invariant constants intact.
        let mut loop_instrs = vec![
            // local 1 = local 0 (Copy(0)); local 2 = local 1 (Copy(0)); local 3 = 7 (invariant)
            WInst::LocalGet(0),
            WInst::LocalSet(1),
            WInst::LocalGet(1),
            WInst::LocalSet(2),
            WInst::I32Const(7),
            WInst::LocalSet(3),
            WInst::Loop(BlockTy::Void),
            // Reading local 2 inside the loop must NOT be folded to local 0 because local 0 is written in the loop.
            WInst::LocalGet(2),
            // Reading local 3 inside the loop CAN be folded to i32.const 7 (never written in the loop).
            WInst::LocalGet(3),
            WInst::Plain(op::I32_ADD),
            WInst::LocalSet(0),
            WInst::LocalGet(0),
            WInst::I32Const(10),
            WInst::Plain(op::I32_LT_S),
            WInst::BrIf(0),
            WInst::End,
            WInst::LocalGet(0),
        ];
        assert!(pass_forward_dataflow(
            &mut loop_instrs,
            &[ValType::I32],
            &[ValType::I32, ValType::I32, ValType::I32],
        ));
        // Inside the loop, `local.get 2` must stay `local.get 2`, while `local.get 3` folds to `i32.const 7`.
        let loop_pos = loop_instrs.iter().position(|w| matches!(w, WInst::Loop(_))).unwrap();
        assert_eq!(loop_instrs[loop_pos + 1], WInst::LocalGet(2));
        assert_eq!(loop_instrs[loop_pos + 2], WInst::I32Const(7));
    }

    #[test]
    fn peephole_if_else_tail_merge_respects_branch_to_if() {
        // Exact body from the 24-byte PoC: `br_if 0` targets the `if`'s own label,
        // so hoisting `i32.const 7; return` past `end` would miscompile `main(1, 1, 0)`
        // from 3 to 7.
        let mut then_br_if = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(1),
            WInst::BrIf(0),
            WInst::I32Const(7),
            WInst::Return,
            WInst::Else,
            WInst::I32Const(7),
            WInst::Return,
            WInst::End,
            WInst::I32Const(3),
        ];
        assert!(
            !pass_control_flow(&mut then_br_if, &[], 1),
            "must not hoist tail out of if/else when then-arm branches to if"
        );
        let raw_body = encode_body(&[], &then_br_if);
        assert!(
            optimize_body(&raw_body, &[ValType::I32, ValType::I32, ValType::I32], &[ValType::I32], &[], &[]).is_none(),
            "optimize_body must not hoist i32.const 7; return past end"
        );

        // `br_if 0` inside the `else` arm targeting the `if`.
        let mut else_br_if = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::I32Const(7),
            WInst::Return,
            WInst::Else,
            WInst::LocalGet(1),
            WInst::BrIf(0),
            WInst::I32Const(7),
            WInst::Return,
            WInst::End,
            WInst::I32Const(3),
        ];
        assert!(
            !pass_control_flow(&mut else_br_if, &[], 1),
            "must not hoist tail out of if/else when else-arm branches to if"
        );

        // `br_table` inside a nested block targeting the enclosing `if` (depth 1).
        let mut nested_br_table = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(1),
            WInst::BrTable(SmallVec::from_slice(&[0]), 1),
            WInst::End,
            WInst::I32Const(7),
            WInst::Return,
            WInst::Else,
            WInst::I32Const(7),
            WInst::Return,
            WInst::End,
            WInst::I32Const(3),
        ];
        assert!(
            !pass_control_flow(&mut nested_br_table, &[], 1),
            "must not hoist tail out of if/else when nested br_table targets if"
        );

        // Positive case: when neither arm branches to the `if`, with-else tail-merging still fires.
        let mut no_br_to_if = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(1),
            WInst::Drop,
            WInst::I32Const(7),
            WInst::Return,
            WInst::Else,
            WInst::LocalGet(2),
            WInst::Drop,
            WInst::I32Const(7),
            WInst::Return,
            WInst::End,
            WInst::I32Const(3),
        ];
        assert!(
            pass_control_flow(&mut no_br_to_if, &[], 1),
            "with-else tail-merging must still fire when no branch targets the if"
        );
        let end_pos = no_br_to_if.iter().position(|w| matches!(w, WInst::End)).unwrap();
        assert_eq!(&no_br_to_if[end_pos + 1..end_pos + 3], &[WInst::I32Const(7), WInst::Return]);
    }

    #[test]
    fn peephole_stackify_batched_and_overlapping_edge_cases() {
        let params = [ValType::I32, ValType::I32];
        let results = [ValType::I32];
        // Locals: 2 = shared temp (3 sites, no other reads), 3 = live temp (2 sites + trailing read),
        // 4..36 = 32 single-use temps.
        let locals = vec![ValType::I32; 34];
        let mut instrs = Vec::new();
        for k in 0..32u32 {
            let t = 4 + k;
            instrs.extend([
                WInst::LocalGet(0),
                WInst::I32Const(k as i32),
                WInst::Plain(op::I32_ADD),
                WInst::LocalSet(t),
                WInst::LocalGet(1),
                WInst::LocalGet(t),
                WInst::Plain(op::I32_SUB),
                WInst::Drop,
            ]);
        }
        for j in 0..3i32 {
            instrs.extend([
                WInst::LocalGet(0),
                WInst::I32Const(100 + j),
                WInst::Plain(op::I32_MUL),
                WInst::LocalSet(2),
                WInst::LocalGet(1),
                WInst::LocalGet(2),
                WInst::Plain(op::I32_SUB),
                WInst::Drop,
            ]);
        }
        for j in 0..2i32 {
            instrs.extend([
                WInst::LocalGet(0),
                WInst::I32Const(200 + j),
                WInst::Plain(op::I32_XOR),
                WInst::LocalSet(3),
                WInst::LocalGet(1),
                WInst::LocalGet(3),
                WInst::Plain(op::I32_SUB),
                WInst::Drop,
            ]);
        }
        instrs.push(WInst::LocalGet(3));

        assert!(pass_stackify(&mut instrs, &[]));
        assert!(
            !pass_stackify(&mut instrs, &[]),
            "all 37 independent stackify sites must rewrite in a single pass"
        );
        assert!(!instrs.iter().any(|w| matches!(w, WInst::LocalSet(_))));
        assert_eq!(instrs.iter().filter(|w| **w == WInst::LocalTee(2)).count(), 2);
        assert_eq!(instrs.iter().filter(|w| **w == WInst::LocalGet(2)).count(), 0);
        assert_eq!(instrs.iter().filter(|w| **w == WInst::LocalTee(3)).count(), 2);
        assert_eq!(instrs.iter().filter(|w| **w == WInst::LocalGet(3)).count(), 1);
        assert!(!instrs.iter().any(|w| matches!(*w, WInst::LocalGet(x) | WInst::LocalTee(x) if x >= 4)));
        let encoded = encode_body(&locals, &instrs);
        assert!(validate_rewritten_body(&encoded, &params, &results, &[], &[]));
        assert!(check_body_stack_heights(&encoded, 1, &[], &[], true));

        // Overlapping dependent chain: second site's E2 overlaps first site, so pass 1
        // rewrites only site 1 and pass 2 rewrites site 2 cleanly.
        let mut chain = vec![
            WInst::LocalGet(0),
            WInst::I32Const(1),
            WInst::Plain(op::I32_ADD),
            WInst::LocalSet(2),
            WInst::LocalGet(1),
            WInst::LocalGet(2),
            WInst::Plain(op::I32_SUB),
            WInst::LocalSet(3),
            WInst::I32Const(9),
            WInst::LocalGet(3),
            WInst::Plain(op::I32_SUB),
        ];
        assert!(pass_stackify(&mut chain, &[]));
        assert!(pass_stackify(&mut chain, &[]));
        assert!(!pass_stackify(&mut chain, &[]));
        assert_eq!(
            chain,
            vec![
                WInst::I32Const(9),
                WInst::LocalGet(1),
                WInst::LocalGet(0),
                WInst::I32Const(1),
                WInst::Plain(op::I32_ADD),
                WInst::Plain(op::I32_SUB),
                WInst::Plain(op::I32_SUB),
            ]
        );

        // Adjacent back-to-back independent sites (`end1 == start2`): both rewrite in 1 pass.
        let mut adjacent = vec![
            WInst::LocalGet(0),
            WInst::I32Const(1),
            WInst::Plain(op::I32_ADD),
            WInst::LocalSet(2),
            WInst::LocalGet(1),
            WInst::LocalGet(2),
            WInst::LocalGet(0),
            WInst::I32Const(2),
            WInst::Plain(op::I32_ADD),
            WInst::LocalSet(3),
            WInst::LocalGet(1),
            WInst::LocalGet(3),
            WInst::Plain(op::I32_SUB),
            WInst::Drop,
            WInst::Plain(op::I32_SUB),
        ];
        assert!(pass_stackify(&mut adjacent, &[]));
        assert!(
            !pass_stackify(&mut adjacent, &[]),
            "adjacent disjoint sites with end1 == start2 must both fire in one pass"
        );
        let adj_body = encode_body(&[ValType::I32, ValType::I32], &adjacent);
        assert!(validate_rewritten_body(&adj_body, &params, &results, &[], &[]));

        // Soundness: do not hoist `local.get 1` past a `block (result i32)` that writes local 1.
        let mut forbidden_blk = vec![
            WInst::Block(BlockTy::Val(ValType::I32)),
            WInst::I32Const(5),
            WInst::LocalTee(1),
            WInst::End,
            WInst::LocalSet(2),
            WInst::LocalGet(1),
            WInst::LocalGet(2),
            WInst::Plain(op::I32_SUB),
        ];
        assert!(!pass_stackify(&mut forbidden_blk, &[]));
    }

    #[test]
    fn peephole_control_flow_batched_rewrites_and_edge_cases() {
        // 1. Deeply nested unused void blocks (3a): all 20 removed in 1 pass with exact branch remapping.
        let mut nested_unused = Vec::new();
        nested_unused.push(WInst::Block(BlockTy::Void)); // kept (used)
        for _ in 0..20 {
            nested_unused.push(WInst::Block(BlockTy::Void));
        }
        nested_unused.extend([
            WInst::LocalGet(0),
            WInst::BrIf(20),
            WInst::LocalGet(1),
            WInst::BrTable(SmallVec::from_slice(&[20, 21]), 20),
        ]);
        for _ in 0..21 {
            nested_unused.push(WInst::End);
        }
        assert!(pass_control_flow(&mut nested_unused, &[], 0));
        assert!(
            !pass_control_flow(&mut nested_unused, &[], 0),
            "all 20 nested unused blocks must collapse in one pass"
        );
        assert_eq!(
            nested_unused,
            vec![
                WInst::Block(BlockTy::Void),
                WInst::LocalGet(0),
                WInst::BrIf(0),
                WInst::LocalGet(1),
                WInst::BrTable(SmallVec::from_slice(&[0, 1]), 0),
                WInst::End,
            ]
        );
        let b1 = encode_body(&[], &nested_unused);
        assert!(validate_rewritten_body(&b1, &[ValType::I32, ValType::I32], &[], &[], &[]));
        assert!(check_body_stack_heights(&b1, 0, &[], &[], true));

        // 2. Batched constant-condition `if` folding (3a3), including nested constant `if`
        //    and preserving an `if` that has a branch to itself.
        let mut const_ifs = vec![
            WInst::Block(BlockTy::Void),
            // Fold 1: const 0; if (void) -> deleted
            WInst::I32Const(0),
            WInst::If(BlockTy::Void),
            WInst::I32Const(99),
            WInst::Drop,
            WInst::End,
            // Fold 2: const 1; if (void) with escaping br_if -> unwrapped & remapped
            WInst::I32Const(1),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(1),
            WInst::End,
            // Fold 3: const 1; if (result i32) ... else ... -> then kept
            WInst::I32Const(1),
            WInst::If(BlockTy::Val(ValType::I32)),
            WInst::I32Const(10),
            WInst::Else,
            WInst::I32Const(20),
            WInst::End,
            WInst::Drop,
            // Fold 4: const 0; if (result i32) ... else <nested const 1; if> ... -> both folded in 1 pass
            WInst::I32Const(0),
            WInst::If(BlockTy::Val(ValType::I32)),
            WInst::I32Const(30),
            WInst::Else,
            WInst::I32Const(1),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(2),
            WInst::End,
            WInst::I32Const(40),
            WInst::End,
            WInst::Drop,
            // Preserved: const 1; if (void) with `br_if 0` targeting the `if` itself
            WInst::I32Const(1),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(0),
            WInst::End,
            WInst::LocalGet(0),
            WInst::BrIf(0),
            WInst::End,
            WInst::I32Const(7),
        ];
        assert!(pass_control_flow(&mut const_ifs, &[], 1));
        assert_eq!(const_ifs.iter().filter(|w| matches!(w, WInst::If(_))).count(), 1);
        assert!(!const_ifs.contains(&WInst::I32Const(99)));
        assert!(!const_ifs.contains(&WInst::I32Const(20)));
        assert!(!const_ifs.contains(&WInst::I32Const(30)));
        assert!(const_ifs.contains(&WInst::I32Const(10)));
        assert!(const_ifs.contains(&WInst::I32Const(40)));
        let b2 = encode_body(&[], &const_ifs);
        assert!(validate_rewritten_body(&b2, &[ValType::I32], &[ValType::I32], &[], &[]));
        assert!(check_body_stack_heights(&b2, 1, &[], &[], true));

        // 3. Batched 3c `if` simplifications, tail-merges, and generalized `if -> br_if`
        //    (including Target 1/2 deferred `adjust_ranges` visited BEFORE with-else `heights_cache`).
        let arities = [FuncArity { params: 0, results: 0 }];
        let mut cf_mix = vec![
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(0),
            // 3c-1: empty if; end -> drop
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::End,
            // 3c-2: empty else -> delete else
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::Call(0),
            WInst::Else,
            WInst::End,
            // 3c-3: if; br 1; end -> br_if 0
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::Br(1),
            WInst::End,
            // 3c-4: if; return; end (void func) -> br_if func_depth (1)
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::Return,
            WInst::End,
            // 3c-6: with-else tail-merge (uses lazy `heights_cache`; Br(2) targets outer block
            // so 3b fallthrough does not trigger before 3c)
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(0),
            WInst::LocalGet(1),
            WInst::If(BlockTy::Void),
            WInst::Call(0),
            WInst::I32Const(5),
            WInst::Drop,
            WInst::Br(2),
            WInst::Else,
            WInst::I32Const(5),
            WInst::Drop,
            WInst::Br(2),
            WInst::End,
            WInst::End,
            // 3c-5: no-else tail-merge (`Br(1)` targets outer block, not fallthrough)
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(0),
            WInst::LocalGet(1),
            WInst::If(BlockTy::Void),
            WInst::Call(0),
            WInst::I32Const(6),
            WInst::Drop,
            WInst::Br(2),
            WInst::End,
            WInst::I32Const(6),
            WInst::Drop,
            WInst::Br(1),
            WInst::End,
            // 3c-7 Target 1: `cmp; if; <exiting>; end; br 1` (visited BEFORE 3c-6 in reverse scan!)
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(0),
            WInst::LocalGet(0),
            WInst::LocalGet(1),
            WInst::Plain(op::I32_EQ),
            WInst::If(BlockTy::Void),
            WInst::Call(0),
            WInst::Br(1),
            WInst::End,
            WInst::Br(1),
            WInst::End,
            // 3c-7 Target 2: `cmp; if; <exiting>; end; end`
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::BrIf(0),
            WInst::LocalGet(0),
            WInst::LocalGet(1),
            WInst::Plain(op::I32_LT_S),
            WInst::If(BlockTy::Void),
            WInst::Call(0),
            WInst::Return,
            WInst::End,
            WInst::End,
            WInst::End,
        ];
        assert!(pass_control_flow(&mut cf_mix, &arities, 0));
        // All 8 disjoint 3c sites fired in 1 pass:
        // - 3c-1, 3c-3, 3c-4, 3c-7 T1, 3c-7 T2 removed their `if`s (5 fewer `if`s; 3 remain: 3c-2, 3c-5, 3c-6)
        assert_eq!(cf_mix.iter().filter(|w| matches!(w, WInst::If(_))).count(), 3);
        // - 3c-2 removed its empty `else`; only 3c-6's `else` remains
        assert_eq!(cf_mix.iter().filter(|w| matches!(w, WInst::Else)).count(), 1);
        // - 3c-7 inverted I32_EQ -> I32_NE and I32_LT_S -> I32_GE_S
        assert!(cf_mix.contains(&WInst::Plain(op::I32_NE)));
        assert!(cf_mix.contains(&WInst::Plain(op::I32_GE_S)));
        // - 3c-5 and 3c-6 eliminated the duplicated `I32Const(5)` and `I32Const(6)` tails
        assert_eq!(cf_mix.iter().filter(|w| **w == WInst::I32Const(5)).count(), 1);
        assert_eq!(cf_mix.iter().filter(|w| **w == WInst::I32Const(6)).count(), 1);
        let b3 = encode_body(&[], &cf_mix);
        assert!(validate_rewritten_body(&b3, &[ValType::I32, ValType::I32], &[], &[], &arities));
        assert!(check_body_stack_heights(&b3, 0, &[], &arities, true));
        crate::shrink::check_no_branch_to_if(&b3).expect("check_no_branch_to_if");

        // 4. Nested overlapping 3c `if`s defer cleanly across passes.
        let mut nested_if = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::LocalGet(1),
            WInst::If(BlockTy::Void),
            WInst::End,
            WInst::Else,
            WInst::End,
        ];
        assert!(pass_control_flow(&mut nested_if, &[], 0)); // inner `if; end` -> `drop`
        assert!(pass_control_flow(&mut nested_if, &[], 0)); // outer empty `else` removed
        assert!(!pass_control_flow(&mut nested_if, &[], 0));
        let b4 = encode_body(&[], &nested_if);
        assert!(validate_rewritten_body(&b4, &[ValType::I32, ValType::I32], &[], &[], &[]));
    }

    #[test]
    fn peephole_factor_block_suffixes_and_panic_tails_batched_edge_cases() {
        let arities = [
            FuncArity { params: 1, results: 1 }, // f0: caller
            FuncArity { params: 2, results: 0 }, // f1: helper/panic(a, b)
            FuncArity { params: 0, results: 0 }, // f2: side_effect()
        ];

        // 1. Two disjoint void blocks factored in a single `pass_factor_block_suffixes` call:
        //    - Block A: fallthrough matches suffix (`needs_br1 == false`) + escaping `br` to outer block (+1 shifted).
        //    - Block B: non-matching fallthrough (`needs_br1 == true`) with 2 matching `br` sites.
        let mut blk_instrs = vec![
            WInst::Block(BlockTy::Void), // outer block
            // Block A
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::I32Const(10000),
            WInst::I32Const(20000),
            WInst::Call(1),
            WInst::Br(1),
            WInst::End,
            WInst::LocalGet(0),
            WInst::I32Const(1),
            WInst::Plain(op::I32_EQ),
            WInst::If(BlockTy::Void),
            WInst::Br(2), // targets outer block -> must become Br(3)
            WInst::End,
            // Fallthrough matching suffix right before Block A's `End`
            WInst::I32Const(10000),
            WInst::I32Const(20000),
            WInst::Call(1),
            WInst::End,
            // Block B (adjacent right after Block A's `End`)
            WInst::Block(BlockTy::Void),
            WInst::LocalGet(0),
            WInst::I32Const(2),
            WInst::Plain(op::I32_EQ),
            WInst::If(BlockTy::Void),
            WInst::I32Const(30000),
            WInst::I32Const(40000),
            WInst::Call(1),
            WInst::Br(1),
            WInst::End,
            WInst::LocalGet(0),
            WInst::I32Const(3),
            WInst::Plain(op::I32_EQ),
            WInst::If(BlockTy::Void),
            WInst::I32Const(30000),
            WInst::I32Const(40000),
            WInst::Call(1),
            WInst::Br(1),
            WInst::End,
            WInst::Call(2),
            WInst::End,
            WInst::End,
            WInst::LocalGet(0),
        ];
        assert!(pass_factor_block_suffixes(&mut blk_instrs, &arities));
        // Both suffixes factored in ONE call: 4 `Call(1)` -> 2 `Call(1)`.
        assert_eq!(blk_instrs.iter().filter(|w| **w == WInst::Call(1)).count(), 2);
        // Escaping `Br(2)` to outer block shifted to `Br(3)`.
        assert!(blk_instrs.contains(&WInst::Br(3)));
        let blk_body = encode_body(&[], &blk_instrs);
        assert!(validate_rewritten_body(&blk_body, &[ValType::I32], &[ValType::I32], &[], &arities));
        assert!(check_body_stack_heights(&blk_body, 1, &[], &arities, true));
        crate::shrink::check_no_branch_to_if(&blk_body).expect("check_no_branch_to_if");

        // 2. `pass_factor_panic_tails` with `needs_ret == true`, escaping `br` to function label,
        //    and 8 duplicated panic tails across multiple nesting depths.
        let mut panic_ret = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::I32Const(42),
            WInst::Br(1), // targets function label -> must shift to Br(2)
            WInst::End,
        ];
        for k in 0..8i32 {
            panic_ret.extend([
                WInst::LocalGet(0),
                WInst::I32Const(k),
                WInst::Plain(op::I32_EQ),
                WInst::If(BlockTy::Void),
                WInst::I32Const(10000),
                WInst::I32Const(200),
                WInst::Call(1),
                WInst::Unreachable,
                WInst::End,
            ]);
        }
        panic_ret.push(WInst::LocalGet(0));
        assert!(pass_factor_panic_tails(&mut panic_ret, &arities, 1));
        assert_eq!(panic_ret.iter().filter(|w| **w == WInst::Call(1)).count(), 1);
        assert!(panic_ret.contains(&WInst::Br(2)));
        assert!(panic_ret.contains(&WInst::Return));
        let pr_body = encode_body(&[], &panic_ret);
        assert!(validate_rewritten_body(&pr_body, &[ValType::I32], &[ValType::I32], &[], &arities));
        assert!(check_body_stack_heights(&pr_body, 1, &[], &arities, true));
        crate::shrink::check_no_branch_to_if(&pr_body).expect("check_no_branch_to_if");

        // 3. `pass_factor_panic_tails` with `needs_ret == false` and a matched site ending at `n - 1`.
        let mut panic_end = vec![
            WInst::LocalGet(0),
            WInst::If(BlockTy::Void),
            WInst::I32Const(10000),
            WInst::I32Const(200),
            WInst::Call(1),
            WInst::Unreachable,
            WInst::End,
            WInst::LocalGet(0),
            WInst::I32Const(1),
            WInst::Plain(op::I32_EQ),
            WInst::If(BlockTy::Void),
            WInst::I32Const(10000),
            WInst::I32Const(200),
            WInst::Call(1),
            WInst::Unreachable,
            WInst::End,
            WInst::I32Const(10000),
            WInst::I32Const(200),
            WInst::Call(1),
            WInst::Unreachable,
        ];
        assert!(pass_factor_panic_tails(&mut panic_end, &arities, 1));
        assert_eq!(panic_end.iter().filter(|w| **w == WInst::Call(1)).count(), 1);
        assert!(!panic_end.contains(&WInst::Return));
        let pe_body = encode_body(&[], &panic_end);
        assert!(validate_rewritten_body(&pe_body, &[ValType::I32], &[ValType::I32], &[], &arities));
        assert!(check_body_stack_heights(&pe_body, 1, &[], &arities, true));
        crate::shrink::check_no_branch_to_if(&pe_body).expect("check_no_branch_to_if");
    }

    #[test]
    fn peephole_large_function_linear_scaling() {
        let params = [ValType::I32, ValType::I32];
        let results = [ValType::I32];
        let locals = vec![ValType::I32; 4];
        let arities = [
            FuncArity { params: 2, results: 1 }, // f0: self
            FuncArity { params: 2, results: 0 }, // f1: sink/panic(a, b)
        ];

        let mut instrs = Vec::with_capacity(16_000);

        // 1. 400 independent stackifiable temp sequences (~3,200 instrs).
        for k in 0..400i32 {
            instrs.extend([
                WInst::LocalGet(0),
                WInst::I32Const(k),
                WInst::Plain(op::I32_ADD),
                WInst::LocalSet(2),
                WInst::LocalGet(1),
                WInst::LocalGet(2),
                WInst::Plain(op::I32_SUB),
                WInst::Drop,
            ]);
        }

        // 2. 100-deep nested unused void block tower with an escaping branch to an outer used block
        //    plus 200 sibling unused blocks (~600 instrs).
        instrs.push(WInst::Block(BlockTy::Void));
        for _ in 0..100 {
            instrs.push(WInst::Block(BlockTy::Void));
        }
        instrs.extend([WInst::LocalGet(0), WInst::BrIf(100)]);
        for _ in 0..101 {
            instrs.push(WInst::End);
        }
        for k in 0..200i32 {
            instrs.extend([
                WInst::Block(BlockTy::Void),
                WInst::LocalGet(0),
                WInst::I32Const(k),
                WInst::Call(1),
                WInst::End,
            ]);
        }

        // 3. 300 constant-condition `if`s + 200 empty `if; end` + 200 `if; br; end` (~3,400 instrs).
        for k in 0..150i32 {
            instrs.extend([
                WInst::I32Const(0),
                WInst::If(BlockTy::Void),
                WInst::I32Const(k),
                WInst::I32Const(k + 1),
                WInst::Call(1),
                WInst::End,
                WInst::I32Const(1),
                WInst::If(BlockTy::Void),
                WInst::LocalGet(0),
                WInst::I32Const(k),
                WInst::Call(1),
                WInst::Else,
                WInst::I32Const(999),
                WInst::Drop,
                WInst::End,
            ]);
        }
        for _ in 0..200 {
            instrs.extend([WInst::LocalGet(0), WInst::If(BlockTy::Void), WInst::End]);
        }
        instrs.push(WInst::Block(BlockTy::Void));
        for _ in 0..200 {
            instrs.extend([WInst::LocalGet(1), WInst::If(BlockTy::Void), WInst::Br(1), WInst::End]);
        }
        instrs.push(WInst::End);

        // 4. 3 disjoint void blocks each with 80 `br` sites sharing a factorable suffix (~2,400 instrs).
        for b in 0..3i32 {
            instrs.push(WInst::Block(BlockTy::Void));
            for k in 0..80i32 {
                instrs.extend([
                    WInst::LocalGet(0),
                    WInst::I32Const(1000 * b + k),
                    WInst::Plain(op::I32_EQ),
                    WInst::If(BlockTy::Void),
                    WInst::I32Const(10_000 + b),
                    WInst::I32Const(20_000 + b),
                    WInst::Call(1),
                    WInst::Br(1),
                    WInst::End,
                ]);
            }
            instrs.extend([
                WInst::I32Const(10_000 + b),
                WInst::I32Const(20_000 + b),
                WInst::Call(1),
                WInst::End,
            ]);
        }

        // 5. 200 duplicated panic-tail sites (~1,800 instrs).
        for k in 0..200i32 {
            instrs.extend([
                WInst::LocalGet(1),
                WInst::I32Const(k),
                WInst::Plain(op::I32_EQ),
                WInst::If(BlockTy::Void),
                WInst::I32Const(99_999),
                WInst::I32Const(42),
                WInst::Call(1),
                WInst::Unreachable,
                WInst::End,
            ]);
        }

        instrs.push(WInst::LocalGet(0));
        assert!(instrs.len() > 11_000, "expected >11k instructions, got {}", instrs.len());

        let raw_body = encode_body(&locals, &instrs);
        assert!(check_body_stack_heights(&raw_body, 1, &[], &arities, true));

        let started = std::time::Instant::now();
        let opt_body = optimize_body(&raw_body, &params, &results, &[], &arities)
            .expect("large function should optimize");
        let elapsed = started.elapsed();

        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "optimize_body took {elapsed:?} on {}-instruction body (expected linear time)",
            instrs.len()
        );
        assert!(
            opt_body.len() * 2 < raw_body.len(),
            "expected >50% size reduction: raw={}B opt={}B",
            raw_body.len(),
            opt_body.len()
        );
        assert!(validate_rewritten_body(&opt_body, &params, &results, &[], &arities));
        assert!(check_body_stack_heights(&opt_body, 1, &[], &arities, true));
        crate::shrink::check_no_branch_to_if(&opt_body).expect("check_no_branch_to_if");
        assert!(
            optimize_body(&opt_body, &params, &results, &[], &arities).is_none(),
            "optimize_body must be idempotent on the large function"
        );

        let (_, opt_instrs) = decode_body(&opt_body, &[]).unwrap();
        // All 400 stackifiable temps eliminated (no local.set 2 left).
        assert!(!opt_instrs.iter().any(|w| matches!(w, WInst::LocalSet(2))));
        // All 200 duplicated panic tails factored down to a single `unreachable`.
        assert_eq!(opt_instrs.iter().filter(|w| **w == WInst::Unreachable).count(), 1);
        // 200 + 150 unique calls + 3 factored block-suffix calls + 1 factored panic call = 354
        // (down from 943 calls originally).
        assert_eq!(opt_instrs.iter().filter(|w| **w == WInst::Call(1)).count(), 354);
        // All 1,140 `if` instructions (constant, empty, br-only, factored suffix, factored panic) collapsed.
        assert_eq!(opt_instrs.iter().filter(|w| matches!(w, WInst::If(_))).count(), 0);
        // All 200 `if; br 1; end` (plus factored suffix/panic branches) folded into `br_if 0`.
        assert!(opt_instrs.iter().filter(|w| **w == WInst::BrIf(0)).count() >= 200);
    }
}
