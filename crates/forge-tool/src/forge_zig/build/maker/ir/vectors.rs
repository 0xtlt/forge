//! Scalarize short nonstandard vectors. For checked multiplies with
//! constant unsigned lanes, compare with the exact per-lane limit.
use super::{Emit, local};
use forge_llvm_ir::lex::{Lexer, TokenKind};
use std::collections::HashMap;

fn constants(s: &str, count: usize, bits: u32) -> Option<Vec<u64>> {
    let v = s.strip_prefix('<')?.strip_suffix('>')?;
    let ty = format!("i{bits} ");
    let lanes = v.split(", ").map(|item| item.strip_prefix(&ty)?.parse().ok()).collect::<Option<Vec<u64>>>()?;
    (lanes.len() == count && lanes.iter().all(|n| *n < (1u64 << bits))).then_some(lanes)
}

pub(super) fn short(e: &mut Emit<'_>, expr: &str) -> Option<()> {
    // All 96 bits are contiguous. No padding or extra byte is read.
    if expr.starts_with("load <12 x i8>, ptr ") || expr.starts_with("xor <12 x i8> ") {
        e.result(expr.replacen("<12 x i8>", "i96", 1));
    } else if let Some(args) = expr.strip_prefix("extractelement <12 x i8> ") {
        let (source, pos) = args.split_once(", i64 ")?;
        local(source)?;
        let index = pos.parse::<u32>().ok()?;
        if index >= 12 {
            return None;
        }
        let v = e.temp(format_args!("lshr i96 {source}, {}", index * 8));
        e.result(format_args!("trunc i96 {v} to i8"));
    } else if let Some(load) = expr.strip_prefix("load <3 x i8>, ptr ") {
        e.result(format_args!("load [3 x i8], ptr {load}"));
    } else if let Some(v) = expr.strip_prefix("call i10 @llvm.vector.reduce.add.v3i10(<3 x i10> ").and_then(|s| s.strip_suffix(')')) {
        local(v)?;
        let [a, b, c] = [0, 1, 2].map(|i| e.temp(format_args!("extractvalue [3 x i10] {v}, {i}")));
        let ab = e.temp(format_args!("add i10 {a}, {b}"));
        e.result(format_args!("add i10 {ab}, {c}"));
    } else {
        let (op, from, to, v, lanes) = if let Some(args) = expr.strip_prefix("sub <3 x i8> ") {
            let (v, k) = args.split_once(", ")?;
            ("sub", 8, 8, v, Some(constants(k, 3, 8)?))
        } else if let Some(args) = expr.strip_prefix("mul <3 x i10> ") {
            let (v, k) = args.split_once(", ")?;
            ("mul", 10, 10, v, Some(constants(k, 3, 10)?))
        } else {
            let v = expr.strip_prefix("zext <3 x i8> ")?.strip_suffix(" to <3 x i10>")?;
            ("zext", 8, 10, v, None)
        };
        local(v)?;
        let mut acc = String::from("zeroinitializer");
        for i in 0..3 {
            let lane = e.temp(format_args!("extractvalue [3 x i{from}] {v}, {i}"));
            let value = match &lanes {
                Some(ks) => e.temp(format_args!("{op} i{from} {lane}, {}", ks[i])),
                None => e.temp(format_args!("zext i{from} {lane} to i{to}")),
            };
            let insert = format!("insertvalue [3 x i{to}] {acc}, i{to} {value}, {i}");
            if i == 2 {
                e.result(insert);
            } else {
                acc = e.temp(insert);
            }
        }
    }
    Some(())
}

#[derive(Default)]
pub(super) struct Products(HashMap<u32, Product>);

struct Product {
    vec: String,
    mask: String,
    seen: [bool; 2],
}

impl Products {
    /// Keep the product and overflow mask in separate SSA values. Only
    /// decompose a pair whose only uses are the two projections.
    pub(super) fn multiply(&mut self, e: &mut Emit<'_>, expr: &str, block: &str) -> Option<()> {
        let mut lexer = Lexer::new(block);
        let mut refs = 0;
        loop {
            match lexer.next_token().kind {
                TokenKind::Eof => break,
                TokenKind::LocalId(id) if id == e.id => refs += 1,
                _ => {}
            }
        }
        if refs != 3 {
            return None;
        }
        for bits in [16, 32] {
            let vec = format!("<16 x i{bits}>");
            let prefix = format!("call {{ {vec}, <16 x i1> }} @llvm.umul.with.overflow.v16i{bits}({vec} ");
            let Some(args) = expr.strip_prefix(&prefix).and_then(|s| s.strip_suffix(')')) else { continue };
            let (v, k) = args.split_once(&format!(", {vec} "))?;
            local(v)?;
            let max = (1u64 << bits) - 1;
            // A zero or one multiplier never overflows.
            let limits = constants(k, 16, bits)?.iter().map(|&x| format!("i{bits} {}", max / x.max(1))).collect::<Vec<_>>().join(", ");
            e.result(format_args!("mul {vec} {v}, {k}"));
            let mask = format!("icmp ugt {vec} {v}, <{limits}>");
            self.0.insert(e.id, Product { vec, mask, seen: [false; 2] });
            return Some(());
        }
        None
    }

    pub(super) fn extract(&mut self, e: &mut Emit<'_>, expr: &str) -> Option<bool> {
        let Some((ty, args)) = expr.split_once(", <16 x i1> } ") else { return Some(false) };
        let (v, index) = args.split_once(", ")?;
        let Some(p) = local(v).and_then(|id| self.0.get_mut(&id)) else { return Some(false) };
        if ty != format!("extractvalue {{ {}", p.vec) {
            return None;
        }
        match index {
            "0" => {
                e.result(format_args!("or {} {v}, zeroinitializer", p.vec));
                p.seen[0] = true;
            }
            "1" => {
                e.result(&p.mask);
                p.seen[1] = true;
            }
            _ => return None,
        }
        Some(true)
    }

    pub(super) fn done(&self) -> bool {
        self.0.values().all(|p| p.seen == [true, true])
    }
}
