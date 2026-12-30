//! Combine strictly ordered branches of a binary search into an equality
//! exit and one indexed child load. Only the chosen field is read. An
//! insertion also carries the address of that field to the null exit.

use crate::PassCtx;
use crate::util::{iconst_sext, make1, remove_unreachable_blocks};
use forge_ir::analysis::Cfg;
use forge_ir::*;
use smallvec::SmallVec;

struct Child {
    load: Inst,
    flags: MemFlags,
    present: BlockCall,
    absent: Option<BlockCall>,
    node: Value,
}

fn child(f: &Function, b: Block, off: i32) -> Option<Child> {
    let &[load, term] = f.block_insts(b) else {
        return None;
    };
    let InstData::Load {
        ty: Type::I64,
        flags,
        addr,
        offset,
    } = *f.inst(load)
    else {
        return None;
    };
    if flags.contains(MemFlags::VOLATILE) || offset != off || f.value_type(addr) != Type::I64 {
        return None;
    }
    let (present, absent) = match *f.inst(term) {
        InstData::Brif {
            cond,
            then_dest,
            else_dest,
        } if f.resolve(cond) == f.first_result(load) => (then_dest, Some(else_dest)),
        InstData::Jump { dest } => (dest, None),
        _ => return None,
    };
    Some(Child {
        load,
        flags,
        present,
        absent,
        node: f.resolve(addr),
    })
}

struct Edge {
    call: BlockCall,
    link: Option<Value>,
    bridge: Option<Block>,
}

// The link may be computed only after testing the right child for null.
fn right_edge(f: &Function, node: Value, edge: BlockCall, target: Block) -> Option<Edge> {
    if edge.block == target {
        return Some(Edge {
            call: edge,
            link: None,
            bridge: None,
        });
    }
    if !edge.args.is_empty() {
        return None;
    }
    let &[add, jump] = f.block_insts(edge.block) else {
        return None;
    };
    let InstData::Binary {
        op: BinaryOp::Iadd,
        args: [a, b],
    } = *f.inst(add)
    else {
        return None;
    };
    let InstData::Jump { dest } = *f.inst(jump) else {
        return None;
    };
    let k = if f.resolve(a) == node {
        b
    } else if f.resolve(b) == node {
        a
    } else {
        return None;
    };
    if dest.block != target || iconst_sext(f, f.resolve(k)) != Some(8) {
        return None;
    }
    Some(Edge {
        call: dest,
        link: Some(f.first_result(add)),
        bridge: Some(edge.block),
    })
}

// An insertion can return (parent, link) from different blocks. Both
// exits may also serve other paths. Leave their bodies and all other
// callers intact and route this pair through the plain return.
fn returns_link(f: &Function, node: Value, l: BlockCall, r: BlockCall) -> bool {
    let (&[parent, slot], &[p]) = (f.block_params(l.block), f.block_params(r.block)) else {
        return false;
    };
    if f.list(l.args) != [node, node] || f.list(r.args) != [node] {
        return false;
    }
    let (&[ret], &[add, other]) = (f.block_insts(l.block), f.block_insts(r.block)) else {
        return false;
    };
    let InstData::Binary {
        op: BinaryOp::Iadd,
        args: [a, b],
    } = *f.inst(add)
    else {
        return false;
    };
    let stride = if a == p {
        b
    } else if b == p {
        a
    } else {
        return false;
    };
    let returns = |inst: Inst, first, second| matches!(*f.inst(inst), InstData::Return { args } if f.list(args) == [first, second]);
    iconst_sext(f, f.resolve(stride)) == Some(8)
        && returns(ret, parent, slot)
        && returns(other, p, f.first_result(add))
}

struct Walk {
    cmp: [Value; 2],
    left: Block,
    equal: BlockCall,
    load: Inst,
    flags: MemFlags,
    node: Value,
    links: [SmallVec<[usize; 2]>; 2],
    private: SmallVec<[(Block, Block); 5]>,
}

fn match_tree(f: &Function, h: Block) -> Option<Walk> {
    let term = f.terminator(h)?;
    let InstData::Brif {
        cond,
        then_dest: left,
        else_dest: mid,
    } = *f.inst(term)
    else {
        return None;
    };
    if !left.args.is_empty() || !mid.args.is_empty() {
        return None;
    }
    let &InstData::Icmp { cc, args } = f.value_inst_data(f.resolve(cond))? else {
        return None;
    };
    if !matches!(cc, IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt) {
        return None;
    }
    let &[other, br] = f.block_insts(mid.block) else {
        return None;
    };
    let InstData::Icmp {
        cc: cc2,
        args: args2,
    } = *f.inst(other)
    else {
        return None;
    };
    let InstData::Brif {
        cond: test,
        then_dest: right,
        else_dest: equal,
    } = *f.inst(br)
    else {
        return None;
    };
    let cmp = args.map(|v| f.resolve(v));
    let cmp2 = args2.map(|v| f.resolve(v));
    if f.resolve(test) != f.first_result(other)
        || !right.args.is_empty()
        // This edge moves from the second comparison to the first.
        // Its only unavailable definition is the second test itself.
        || f.list(equal.args).iter().any(|&v| f.resolve(v) == f.first_result(other))
        || !((cc2 == cc.swap() && cmp == cmp2) || (cc2 == cc && cmp == [cmp2[1], cmp2[0]]))
    {
        return None;
    }
    let l = child(f, left.block, 0)?;
    let r = child(f, right.block, 8)?;
    let node = l.node;
    let ValueDef::Param(head, 0) = f.value_def(node) else {
        return None;
    };
    if r.node != node
        || l.present.block != head
        || l.absent.is_some() != r.absent.is_some()
        || f.resolve(*f.list(l.present.args).first()?) != f.first_result(l.load)
    {
        return None;
    }
    if let Some(out) = l.absent {
        // The key comparison may have its own control flow. Only the
        // selected child paths change, leaving that comparison intact.
        if out.block == head || out.block == h {
            return None;
        }
    } else {
        // The child load can also jump directly back to a null check.
        let &[check] = f.block_insts(head) else {
            return None;
        };
        let InstData::Brif {
            cond, then_dest, ..
        } = *f.inst(check)
        else {
            return None;
        };
        if f.resolve(cond) != node || then_dest.block != h {
            return None;
        }
    }
    let mut private =
        smallvec::smallvec![(left.block, h), (mid.block, h), (right.block, mid.block)];
    let mut links = [SmallVec::new(), SmallVec::new()];
    for (i, (a, b)) in std::iter::once((l.present, r.present))
        .chain(l.absent.zip(r.absent))
        .enumerate()
    {
        if i == 1 && returns_link(f, node, a, b) {
            links[i].push(1);
            continue;
        }
        let r_edge = right_edge(f, node, b, a.block)?;
        if let Some(b) = r_edge.bridge {
            private.push((b, right.block));
        }
        for (index, (&x, &y)) in f
            .list(a.args)
            .iter()
            .zip(f.list(r_edge.call.args))
            .enumerate()
        {
            let (x, y) = (f.resolve(x), f.resolve(y));
            if x == node && Some(y) == r_edge.link {
                links[i].push(index);
            } else if x != y && !(x == f.first_result(l.load) && y == f.first_result(r.load)) {
                return None;
            }
        }
    }
    if private.iter().enumerate().any(|(i, &(b, _))| {
        b == h
            || b == equal.block
            || b == head
            || l.absent.is_some_and(|out| b == out.block)
            || private[..i].iter().any(|&(p, _)| p == b)
    }) {
        return None;
    }
    Some(Walk {
        cmp,
        left: left.block,
        equal,
        load: l.load,
        flags: l.flags.common(r.flags),
        node,
        links,
        private,
    })
}

fn is_private(f: &Function, p: &Walk) -> bool {
    let cfg = Cfg::compute(f);
    if p.private.iter().any(|&(b, from)| cfg.preds(b) != [from]) {
        return false;
    }
    // A comparison or address in a removed arm must not have a
    // separate user on a later path, even if the arm has no parameters.
    for &b in &f.layout {
        if p.private.iter().any(|&(arm, _)| arm == b) {
            continue;
        }
        for &i in f.block_insts(b) {
            let mut used = false;
            f.for_each_arg(i, |v| {
                if let Some(def) = f.value_inst(f.resolve(v)) {
                    used |= p
                        .private
                        .iter()
                        .any(|&(arm, _)| f.block_insts(arm).contains(&def));
                }
            });
            if used {
                return false;
            }
        }
    }
    true
}

fn combine(f: &mut Function, h: Block, p: Walk) {
    let term = f.terminator(h).unwrap();
    let InstData::Brif {
        cond,
        then_dest: left,
        ..
    } = *f.inst(term)
    else {
        unreachable!()
    };
    let ty = Type::I64;
    let (constant, stride) = make1(f, InstData::Iconst { ty, imm: 8 }, ty);
    let (add, right) = make1(
        f,
        InstData::Binary {
            op: BinaryOp::Iadd,
            args: [p.node, stride],
        },
        ty,
    );
    let (sel, addr) = make1(
        f,
        InstData::Select {
            cond,
            args: [p.node, right],
        },
        ty,
    );
    let (test, equal) = make1(
        f,
        InstData::Icmp {
            cc: IntCC::Eq,
            args: p.cmp,
        },
        Type::I8,
    );
    let insts = &mut f.blocks[h.index()].insts;
    insts.pop();
    insts.extend([constant, add, sel, test, term]);
    f.insts[term.index()] = InstData::Brif {
        cond: equal,
        then_dest: p.equal,
        else_dest: left,
    };
    f.insts[p.load.index()] = InstData::Load {
        ty,
        flags: p.flags,
        addr,
        offset: 0,
    };
    let next = f.terminator(p.left).unwrap();
    for (idx, links) in p.links.iter().enumerate() {
        if links.is_empty() {
            continue;
        }
        let edge = crate::util::edge(f, next, idx);
        let mut args = SmallVec::<[Value; 4]>::from_slice(f.list(edge.args));
        for &i in links {
            args[i] = addr;
        }
        let updated = f.block_call(edge.block, &args);
        *crate::util::edge_mut(f, next, idx) = updated;
    }
}

pub(super) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32
        || f.opt_size != OptSize::None
        || cx.level < crate::OptLevel::O2
        || !(cx.decls.aarch64 || cx.decls.x86_64)
        || !f.pgo_block_counts.is_empty()
    {
        return false;
    }
    let mut n = 0;
    for k in 0..f.layout.len() {
        let h = f.layout[k];
        if let Some(p) = match_tree(f, h)
            && is_private(f, &p)
        {
            combine(f, h, p);
            n += 1;
            if n == 8 {
                break;
            }
        }
    }
    if n == 0 {
        return false;
    }
    remove_unreachable_blocks(f);
    true
}
