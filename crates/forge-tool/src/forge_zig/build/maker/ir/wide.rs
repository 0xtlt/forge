//! Represent wide unsigned values in the SDK's private functions as
//! little-endian arrays of words. No public ABI has a wide parameter
//! or return value. Keep the original load/store alignment throughout.
use super::{Emit, local};
use std::fmt::Write as _;

const WIDTHS: [(&str, usize); 2] = [("i256", 4), ("i384", 6)];

/// Parse without truncating through u128. Reject overflows and signs.
fn words(n: usize, decimal: &str) -> Option<Vec<u64>> {
    if decimal.is_empty() || !decimal.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut parts = vec![0u64; n];
    for c in decimal.bytes() {
        let mut carry = u128::from(c - b'0');
        for word in &mut parts {
            let v = u128::from(*word) * 10 + carry;
            *word = v as u64;
            carry = v >> 64;
        }
        if carry != 0 {
            return None;
        }
    }
    Some(parts)
}

pub(super) fn other(out: &mut String, line: &str) -> Option<()> {
    for (old, n) in WIDTHS {
        let ty = format!("[{n} x i64]");
        if let Some(head) = line.strip_prefix(&format!("define private fastcc {old} @")) {
            return writeln!(out, "define private fastcc {ty} @{head}").ok();
        }
        if let Some(value) = line.strip_prefix(&format!("  ret {old} ")) {
            local(value)?;
            return writeln!(out, "  ret {ty} {value}").ok();
        }
        if let Some(store) = line.strip_prefix(&format!("  store {old} ")) {
            let (value, rest) = store.split_once(", ptr ")?;
            let v = if value == "0" {
                "zeroinitializer"
            } else {
                local(value)?;
                value
            };
            return writeln!(out, "  store {ty} {v}, ptr {rest}").ok();
        }
        if line.starts_with('@')
            && let Some((name, value)) = line.split_once(&format!(" = private unnamed_addr constant {old} "))
        {
            let (decimal, align) = value.split_once(", align ")?;
            let lanes = words(n, decimal)?.into_iter().map(|x| format!("i64 {x}")).collect::<Vec<_>>().join(", ");
            return writeln!(out, "{name} = private unnamed_addr constant {ty} [{lanes}], align {align}").ok();
        }
    }
    writeln!(out, "{line}").ok()
}

pub(super) fn instruction(e: &mut Emit<'_>, expr: &str, previous: &str) -> Option<()> {
    for (old, n) in WIDTHS {
        let ty = format!("[{n} x i64]");
        for op in ["alloca", "phi", "load", "call fastcc"] {
            if let Some(rest) = expr.strip_prefix(&format!("{op} {old}"))
                && rest.starts_with([',', ' '])
            {
                e.result(format_args!("{op} {ty}{rest}"));
                return Some(());
            }
        }
        if let Some(from) = expr.strip_prefix("zext ").and_then(|x| x.strip_suffix(&format!(" to {old}"))) {
            let (int, _) = from.split_once(' ')?;
            if !matches!(int, "i8" | "i9") {
                return None;
            }
            let low = e.temp(format_args!("zext {from} to i64"));
            e.result(format_args!("insertvalue {ty} zeroinitializer, i64 {low}, 0"));
            return Some(());
        }
        let Some((op, operands)) = expr.split_once(&format!(" {old} ")) else { continue };
        let (x, y) = operands.split_once(", ")?;
        local(x)?;
        let extract = |e: &mut Emit<'_>, v: &str, i: usize| e.temp(format_args!("extractvalue {ty} {v}, {i}"));
        if op == "icmp ult" {
            // At each position, more significant unequal words override
            // the comparison of the less significant ones.
            let parts = words(n, y)?;
            let mut result = String::new();
            for (i, k) in parts.iter().enumerate() {
                let v = extract(e, x, i);
                let lt = e.temp(format_args!("icmp ult i64 {v}, {k}"));
                if i == 0 {
                    result = lt;
                } else {
                    let eq = e.temp(format_args!("icmp eq i64 {v}, {k}"));
                    let select = format!("select i1 {eq}, i1 {result}, i1 {lt}");
                    if i == n - 1 {
                        e.result(select);
                    } else {
                        result = e.temp(select);
                    }
                }
            }
            return Some(());
        }
        local(y)?;
        let amount = match op {
            "or" => None,
            "shl nuw" => {
                let def = previous.strip_prefix(&format!("  {y} = zext "))?;
                let (int, v) = def.strip_suffix(&format!(" to {old}"))?.split_once(' ')?;
                let k = v.parse::<u32>().ok()?;
                if !matches!(int, "i8" | "i9") || !(1..64).contains(&k) {
                    return None;
                }
                Some(k)
            }
            _ => return None,
        };
        let mut carry = None;
        let mut acc = String::from("zeroinitializer");
        for i in 0..n {
            let v = extract(e, x, i);
            let word = if let Some(k) = amount {
                let lo = e.temp(format_args!("shl i64 {v}, {k}"));
                let both = match &carry {
                    Some(high) => e.temp(format_args!("or i64 {lo}, {high}")),
                    None => lo,
                };
                if i != n - 1 {
                    carry = Some(e.temp(format_args!("lshr i64 {v}, {}", 64 - k)));
                }
                both
            } else {
                let rhs = extract(e, y, i);
                e.temp(format_args!("or i64 {v}, {rhs}"))
            };
            let insert = format!("insertvalue {ty} {acc}, i64 {word}, {i}");
            if i == n - 1 {
                e.result(insert);
            } else {
                acc = e.temp(insert);
            }
        }
        return Some(());
    }
    e.result(expr);
    Some(())
}
