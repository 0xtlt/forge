//! Local-variable cleanup of a lowered function body.
//!
//! The lowering gives every SSA value a local and writes `local.set` after
//! each instruction. This pass runs once over the finished body and:
//!
//! * removes `local.set $x; local.get $x` when that `get` is the only read
//!   of `$x` (the value simply stays on the operand stack), and turns it
//!   into `local.tee $x` when `$x` is read again later;
//! * turns a `local.set` of a local nobody reads into `drop`, and removes a
//!   `local.tee` of one;
//! * lets locals that are never live together share one index
//!   (`mergeable`, see [`compact`]);
//! * drops the locals left without any access from the declarations and
//!   renumbers the others so the most used ones get a one-byte index.
//!
//! It never decodes instructions: the lowering records where each local
//! access sits ([`LocalOp`]), and everything else is copied through.
//! `set`/`get` are only paired when their bytes are adjacent, so no label
//! (a `block`/`loop`/`end`, all instructions of their own) separates them.

use forge_codegen::Reloc;

use crate::encode::{ValType, op, uleb32};

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum LocalOpKind {
    Get,
    Set,
    Tee,
}

/// One `local.get` / `local.set` / `local.tee` of the body.
#[derive(Copy, Clone, Debug)]
pub(crate) struct LocalOp {
    /// Offset of the opcode byte in the body.
    pub off: u32,
    pub idx: u32,
    pub kind: LocalOpKind,
}

impl LocalOp {
    fn len(self) -> u32 {
        1 + uleb_len(self.idx)
    }
}

fn uleb_len(v: u32) -> u32 {
    match v {
        0..=0x7F => 1,
        0x80..=0x3FFF => 2,
        0x4000..=0x1F_FFFF => 3,
        0x20_0000..=0xFFF_FFFF => 4,
        _ => 5,
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Action {
    Keep,
    Remove,
    Tee,
    Drop,
}

pub(crate) struct Compacted {
    pub code: Vec<u8>,
    /// Types of the locals after the parameters, in index order.
    pub locals: Vec<ValType>,
    /// Instructions the pass removed.
    pub removed: u32,
}

/// Rewrites `code` (a body without its local declarations, `ops` in offset
/// order) and moves the offsets of `relocs` along.
///
/// `mergeable[x]` says every access of local `x` is emitted with one IR
/// block, whose code is entered at its start only and, up to its last read
/// of `x`, only moves forward, and that the block writes `x` before reading
/// it. `x` is then dead whenever control is outside the bytes from its
/// first to its last access, so two such locals whose byte ranges do not
/// overlap can be one.
pub(crate) fn compact(code: &[u8], relocs: &mut [Reloc], ops: &[LocalOp], num_params: u32, locals: &[ValType], mergeable: &[bool]) -> Compacted {
    let total = num_params as usize + locals.len();
    let mut gets = vec![0u32; total];
    for o in ops {
        if o.kind == LocalOpKind::Get {
            gets[o.idx as usize] += 1;
        }
    }

    let mut actions = vec![Action::Keep; ops.len()];
    let mut removed = 0u32;
    for i in 1..ops.len() {
        let (set, get) = (ops[i - 1], ops[i]);
        if set.kind == LocalOpKind::Set && get.kind == LocalOpKind::Get && set.idx == get.idx && set.off + set.len() == get.off {
            actions[i] = Action::Remove;
            gets[get.idx as usize] -= 1;
            // The last read gone, the write goes with it.
            actions[i - 1] = if gets[get.idx as usize] == 0 { Action::Remove } else { Action::Tee };
            removed += 1 + u32::from(actions[i - 1] == Action::Remove);
        }
    }
    for (o, a) in ops.iter().zip(&mut actions) {
        if *a == Action::Keep && gets[o.idx as usize] == 0 {
            match o.kind {
                LocalOpKind::Set => *a = Action::Drop,
                LocalOpKind::Tee => {
                    *a = Action::Remove;
                    removed += 1;
                }
                LocalOpKind::Get => {}
            }
        }
    }

    const TYPES: [ValType; 5] = [ValType::I32, ValType::I64, ValType::F32, ValType::F64, ValType::V128];
    let rank = |t: ValType| TYPES.iter().position(|&x| x == t).unwrap();
    let np = num_params as usize;

    // Accesses left on each local, and the range of them (as indices in `ops`).
    let mut uses = vec![0u32; total];
    let mut range = vec![(u32::MAX, 0u32); total];
    for (k, (o, a)) in ops.iter().zip(&actions).enumerate() {
        if matches!(a, Action::Keep | Action::Tee) {
            let x = o.idx as usize;
            uses[x] += 1;
            range[x] = (range[x].0.min(k as u32), k as u32);
        }
    }

    // Interval colouring of the mergeable locals, by increasing start: each
    // takes the local of its type that was released first, if it has been.
    let mut merged: Vec<u32> = (0..total as u32).collect();
    let mut by_start: Vec<u32> = (num_params..total as u32).filter(|&x| uses[x as usize] != 0 && mergeable.get(x as usize) == Some(&true)).collect();
    by_start.sort_unstable_by_key(|&x| range[x as usize].0);
    let mut released: [std::collections::BinaryHeap<std::cmp::Reverse<(u32, u32)>>; 5] = Default::default();
    for x in by_start {
        let (start, end) = range[x as usize];
        let free = &mut released[rank(locals[x as usize - np])];
        if let Some(&std::cmp::Reverse((last, to))) = free.peek()
            && last < start
        {
            free.pop();
            merged[x as usize] = to;
            uses[to as usize] += uses[x as usize];
            uses[x as usize] = 0;
            free.push(std::cmp::Reverse((end, to)));
        } else {
            free.push(std::cmp::Reverse((end, x)));
        }
    }

    // The new numbering: unused locals go. An index below 128 takes one
    // byte, so the most used locals take those, whatever their type; inside
    // each of the two ranges the locals are grouped by type (one
    // declaration run each).
    let mut order: Vec<u32> = (0..locals.len() as u32).filter(|&i| uses[np + i as usize] != 0).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(uses[np + i as usize]), i));
    let short = order.len().min(128usize.saturating_sub(np));
    let (one_byte, longer) = order.split_at_mut(short);
    for part in [one_byte, longer] {
        part.sort_by_key(|&i| (rank(locals[i as usize]), std::cmp::Reverse(uses[np + i as usize]), i));
    }
    let mut renumber: Vec<u32> = (0..total as u32).collect();
    let mut new_locals = Vec::with_capacity(order.len());
    for (new, &old) in order.iter().enumerate() {
        renumber[np + old as usize] = num_params + new as u32;
        new_locals.push(locals[old as usize]);
    }
    let renumber = |x: u32| renumber[merged[x as usize] as usize];

    let mut out = Vec::with_capacity(code.len());
    let mut cursor = 0usize;
    let mut next_reloc = 0usize;
    debug_assert!(relocs.windows(2).all(|w| w[0].offset <= w[1].offset), "relocations out of order");
    // Copies `code[cursor..upto]` and moves the relocations inside it.
    let mut copy = |out: &mut Vec<u8>, cursor: &mut usize, upto: usize, relocs: &mut [Reloc]| {
        while next_reloc < relocs.len() && (relocs[next_reloc].offset as usize) < upto {
            let old = relocs[next_reloc].offset as usize;
            debug_assert!(old >= *cursor, "relocation inside a local access");
            relocs[next_reloc].offset = (out.len() + old - *cursor) as u32;
            next_reloc += 1;
        }
        out.extend_from_slice(&code[*cursor..upto]);
        *cursor = upto;
    };
    for (o, &a) in ops.iter().zip(&actions) {
        copy(&mut out, &mut cursor, o.off as usize, relocs);
        cursor += o.len() as usize;
        let opcode = match (a, o.kind) {
            (Action::Remove, _) => continue,
            (Action::Drop, _) => {
                out.push(op::DROP);
                continue;
            }
            (Action::Tee, _) | (Action::Keep, LocalOpKind::Tee) => op::LOCAL_TEE,
            (Action::Keep, LocalOpKind::Get) => op::LOCAL_GET,
            (Action::Keep, LocalOpKind::Set) => op::LOCAL_SET,
        };
        out.push(opcode);
        uleb32(&mut out, renumber(o.idx));
    }
    copy(&mut out, &mut cursor, code.len(), relocs);
    Compacted { code: out, locals: new_locals, removed }
}
