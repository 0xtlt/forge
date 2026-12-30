//! Go's range loop over a slice of large elements carries a uintptr
//! between iterations. It may point just past the array on the last
//! back edge. A scheduler call there cannot keep that word as a pointer,
//! or leave it as an integer while the stack moves.
//!
//! Carry a byte offset instead. Add it to the typed base only where
//! Go converted the word back to a pointer, after the loop test. This
//! puts the base under the usual stack map and spill checks.

use super::{Aux, General, Nest, Request, Ty, Value, calls::HIDDEN_CALL, hot, lower, nests};

const WORD: Ty = Ty::Int { signed: false, bits: 64 };

struct Cursor {
    base: u32,
    initial: u32,
    phi: u32,
    pointer: u32,
    back: u32,
    next: u32,
}

/// Recognize only the private cycle of three conversions and an add.
/// Even one other use of a numeric address, including on a cold path,
/// would observe the change of representation.
fn cursor(rq: &Request, nest: &Nest, phi: &Value) -> Option<Cursor> {
    let header = rq.block(nest.header);
    if header.kind != "If" || header.preds.len() != 2 || phi.op != "Phi" || phi.ty != WORD || phi.args.len() != 2 {
        return None;
    }
    let entry = header.preds.iter().position(|p| !nest.blocks.contains(p))?;
    let (before, latch) = (header.preds[entry], header.preds[1 - entry]);
    if !nest.blocks.contains(&latch) || rq.block(before).succs != [header.id] || rq.block(latch).succs != [header.id] {
        return None;
    }
    let initial = rq.value(phi.args[entry]);
    let next = rq.value(phi.args[1 - entry]);
    let from = |v: &Value, ty| {
        if v.op != "Convert" || v.ty != ty || v.aux != Aux::None || v.aux_int != 0 {
            return None;
        }
        let &[value, mem] = v.args.as_slice() else { return None };
        (rq.value(mem).ty == Ty::Mem).then_some(rq.value(value))
    };
    let base = from(initial, WORD)?;
    if rq.home(initial.id) != before || base.ty != Ty::Ptr || nest.blocks.contains(&rq.home(base.id)) {
        return None;
    }
    let &[word, step] = next.args.as_slice() else { return None };
    let step = rq.value(step);
    if rq.home(next.id) != latch || next.op != "Add64" || next.ty != WORD || step.op != "Const64" || step.ty != WORD || step.aux_int <= 0 {
        return None;
    }
    let back = rq.value(word);
    let pointer = from(back, WORD)?;
    let body = rq.home(pointer.id);
    if rq.home(word) != latch
        || from(pointer, Ty::Ptr)?.id != phi.id
        || !nest.blocks.contains(&body)
        || header.succs.first() != Some(&body)
        || rq.block(body).preds != [header.id]
    {
        return None;
    }
    if [initial.id, phi.id, word, next.id].iter().any(|&v| rq.uses(v) != 1) {
        return None;
    }
    Some(Cursor { base: base.id, initial: initial.id, phi: phi.id, pointer: pointer.id, back: word, next: next.id })
}

pub(super) fn retry(rq: &mut Request, always: bool) -> Result<General, String> {
    let (loops, _, _) = nests(rq, &hot(rq)?)?;
    let mut cursors = Vec::new();
    for nest in &loops {
        for &id in &rq.block(nest.header).values {
            if let Some(c) = cursor(rq, nest, rq.value(id)) {
                cursors.push(c);
            }
        }
    }
    if cursors.is_empty() {
        return Err(HIDDEN_CALL.into());
    }
    for c in &cursors {
        rq.replace_conversion(c.initial, "Const64", &[]);
        rq.replace_conversion(c.pointer, "AddPtr", &[c.base, c.phi]);
        rq.replace_conversion(c.back, "Copy", &[c.phi]);
    }
    // Redo all the checks. No offset may cross the boundary to Go,
    // where the original values would still be addresses.
    let g = lower(rq, always)?;
    let changed = |v: &u32| cursors.iter().any(|c| [c.initial, c.phi, c.back, c.next].contains(v));
    if !g.yields.is_empty() || g.inputs.iter().chain(g.start.iter().flatten()).any(changed) || g.exits.iter().any(|e| e.live.iter().any(|(id, _)| changed(id)))
    {
        return Err(HIDDEN_CALL.into());
    }
    Ok(g)
}
