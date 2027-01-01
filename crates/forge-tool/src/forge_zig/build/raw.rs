//! Prepare Zig's pre-optimization executable IR on Apple Silicon. Keep
//! declarations, aliases, metadata and named sections in their original
//! positions. The ordinary front end still parses and checks the result.
mod simplify;

use memchr::{memchr, memchr_iter, memmem};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// Forge emits line tables for these executables. The lowerer discards
/// variable descriptions. Avoid allocating instructions and metadata
/// operands for their canonical, single-line Zig spelling in the first
/// place. Leave every instruction's source location and scope untouched.
pub(super) fn line_tables(text: String) -> String {
    const CALL: &str = "\n  call void @llvm.dbg.";
    let mut out = String::new();
    let mut pos = 0;
    for at in memmem::find_iter(text.as_bytes(), CALL.as_bytes()) {
        let start = at + CALL.len();
        let Some((line, _)) = text[start..].split_once('\n') else { break };
        if !(line.starts_with("value(metadata ") || line.starts_with("declare(metadata ")) {
            continue;
        }
        let Some((_, id)) = line.rsplit_once("), !dbg !") else { continue };
        if id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if pos == 0 {
            out.reserve(text.len());
        }
        out.push_str(&text[pos..at]);
        pos = start + line.len();
    }
    if pos == 0 {
        return text;
    }
    out.push_str(&text[pos..]);
    out
}

pub(super) fn prepare(text: String) -> String {
    if !text.lines().take(6).any(|l| l.starts_with("target triple = \"aarch64-apple-"))
        || text.contains("\nmodule asm ")
    {
        return text;
    }
    let Some(ranges) = functions(&text) else { return text };
    if ranges.is_empty() {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    let (placement, uses) = order(&text, &ranges);
    let flexible = flexible_groups(&text);
    for (slot, i) in ranges.iter().zip(placement) {
        out.push_str(&text[pos..slot.start]);
        let body = &text[ranges[i].clone()];
        let body = if uses[i] > 1 || buffer(body) { share(body, &flexible) } else { Cow::Borrowed(body) };
        simplify::emit(&body, &mut out);
        pos = slot.end;
    }
    out.push_str(&text[pos..]);
    out
}

/// Zig writes each definition on its own lines. Only reorder modules
/// consisting entirely of ordinary internal functions. In particular,
/// section order and function prefixes can be significant to user code.
fn functions(text: &str) -> Option<Vec<Range<usize>>> {
    let mut ranges = Vec::new();
    let mut pos = 0;
    for at in memmem::find_iter(text.as_bytes(), b"\ndefine ") {
        let start = at + 1;
        if start < pos {
            return None;
        }
        let (header, _) = text[start..].split_once('\n')?;
        if !header.starts_with("define internal ") || !header.ends_with(" {")
            || [" section ", " prefix ", " prologue ", " comdat"].iter().any(|key| header.contains(key))
        {
            return None;
        }
        pos = start + memmem::find(&text.as_bytes()[start..], b"\n}\n")? + 3;
        ranges.push(start..pos);
    }
    Some(ranges)
}

/// A symbol followed by '('. Quoted Zig names can contain parentheses.
/// A missed or extra edge affects placement only.
fn symbol(s: &str) -> Option<&str> {
    let end = if let Some(quoted) = s.strip_prefix('"') {
        memchr(b'"', quoted.as_bytes())? + 2
    } else {
        s.bytes().take_while(|b| b.is_ascii_alphanumeric() || b"._$-".contains(b)).count()
    };
    (end > 0 && s.as_bytes().get(end) == Some(&b'(')).then_some(&s[..end])
}

/// Lay out direct callees next to the first caller that reaches them.
/// Traverse iteratively so a deep call graph costs no extra stack.
fn order(text: &str, ranges: &[Range<usize>]) -> (Vec<usize>, Vec<usize>) {
    let mut index = HashMap::with_capacity(ranges.len());
    for (i, range) in ranges.iter().enumerate() {
        let f = &text[range.clone()];
        if let Some(name) = f.split_once('@').and_then(|(_, s)| symbol(s)) {
            index.insert(name, i);
        }
    }
    let mut seen = vec![false; ranges.len()];
    let mut uses = vec![0; ranges.len()];
    let mut placed = Vec::with_capacity(ranges.len());
    let mut pending = Vec::new();
    for root in 0..ranges.len() {
        pending.push(root);
        while let Some(i) = pending.pop() {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            placed.push(i);
            let f = &text[ranges[i].clone()];
            for at in memchr_iter(b'@', f.as_bytes()).rev() {
                let rest = &f[at + 1..];
                if !rest.starts_with("llvm.") && let Some(&j) = symbol(rest).and_then(|name| index.get(name)) && i != j {
                    uses[j] += 1;
                    if !seen[j] {
                        pending.push(j);
                    }
                }
            }
        }
    }
    (placed, uses)
}

fn flexible_groups(text: &str) -> HashSet<&str> {
    let marker = "\nattributes #";
    memmem::find_iter(text.as_bytes(), marker.as_bytes()).filter_map(|pos| {
        let line = text[pos + marker.len()..].lines().next()?;
        let (id, attrs) = line.split_once(" = { ")?;
        let fixed = attrs.split_whitespace().any(|a| matches!(a, "inlinehint" | "alwaysinline" | "noinline" | "optnone" | "naked"));
        (!fixed).then_some(id)
    }).collect()
}

/// A function with a byte buffer of a page or so on its stack, as every
/// `std.log` call has. Zig's IR has no lifetimes, so an inlined buffer
/// stays in the frame of a caller that never logs anything.
fn buffer(f: &str) -> bool {
    const LIMIT: usize = 1024;
    memmem::find_iter(f.as_bytes(), b" = alloca [").any(|at| {
        let (size, ty) = f[at + 11..].split_once(' ').unwrap_or_default();
        ty.starts_with("x i8]") && size.parse::<usize>().is_ok_and(|n| n >= LIMIT)
    })
}

/// Keep large straight-line helpers shared across call sites. Count
/// executable instructions before lowering, excluding debug scaffolding.
/// Leave Zig's loop bodies and explicit inlining choices alone.
fn share<'a>(f: &'a str, groups: &HashSet<&str>) -> Cow<'a, str> {
    const LIMIT: usize = 50;
    let keep = Cow::Borrowed(f);
    let header = f.lines().next().unwrap_or_default();
    // A quoted identifier may itself look like an attribute list. Only
    // inspect the suffix immediately following the parameter list.
    let Some((_, suffix)) = header.rsplit_once(')') else { return keep };
    let Some(rest) = suffix.strip_prefix(" unnamed_addr #") else { return keep };
    let Some((group, _)) = rest.split_once(' ') else { return keep };
    let large = || {
        !f.contains("\nLoop") && f.lines().filter(|l| {
            l.starts_with("  ") && !l.contains(" = alloca ") && !l.contains("@llvm.dbg.") && !l.contains("@llvm.lifetime.") && !l.contains("@llvm.assume(")
        }).nth(LIMIT).is_some()
    };
    if !groups.contains(group) || !(buffer(f) || large()) {
        return keep;
    }
    let mut shared = f.to_owned();
    shared.insert_str(header.len() - rest.len() - 1, "noinline ");
    Cow::Owned(shared)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_tables_retain_instruction_locations_and_unfamiliar_calls() {
        let head = "define internal void @a(i32 %0) !dbg !1 {\n";
        let value = "  call void @llvm.dbg.value(metadata i32 %0, metadata !2, metadata !DIExpression()), !dbg !3\n";
        let declare = "  call void @llvm.dbg.declare(metadata ptr @global, metadata !2, metadata !DIExpression()), !dbg !3\n";
        let tail = "  ret void, !dbg !4\n}\n!4 = !DILocation(line: 9, column: 8, scope: !1)\n";
        assert_eq!(line_tables([head, value, declare, tail].concat()), [head, tail].concat());
        for other in [
            value.replace("value(", "other("),
            value.replace("value(", "value.extra("),
            value.replace("!dbg !3", "!dbg !3, !other !4"),
            value.replace(", metadata !2", ",\n    metadata !2"),
            value.replace("!dbg !3", "!dbg !"),
        ] {
            let input = [head, &other, tail].concat();
            assert_eq!(line_tables(input.clone()), input);
        }
    }

    #[test]
    fn share_only_large_repeated_helpers_without_an_inline_directive() {
        let target = "target triple = \"aarch64-apple-macosx27.0.0\"\n";
        let root = "define internal void @a() {\n  call void @b()\n  call void @b()\n  ret void\n}\n";
        let calls = "  call void @external()\n".repeat(50);
        let body = format!("define internal void @b() unnamed_addr #7 {{\nEntry:\n{calls}  ret void\n}}\n");
        let input = [target, root, &body, "attributes #7 = { nounwind }\n"].concat();
        let result = prepare(input.clone());
        assert!(result.contains("@b() unnamed_addr noinline #7"));
        forge_llvm_ir::parse_module(&result).unwrap();
        let quoted = input.replace("@b(", "@\"b() unnamed_addr #7 \"(");
        assert_eq!(prepare(quoted.clone()), quoted.replace("() unnamed_addr #7 {", "() unnamed_addr noinline #7 {"));
        for unchanged in [
            quoted.replace("() unnamed_addr #7 {", "() {"),
            quoted.replace("() unnamed_addr #7 {", "() unnamed_addr #8 {"),
            input.replacen("  call void @b()\n", "", 1),
            input.replace("Entry:", "Loop:"),
            input.replace("nounwind", "nounwind alwaysinline"),
            input.replace("nounwind", "noinline"),
            input.replace("nounwind", "inlinehint"),
            input.replace("@external", "@llvm.dbg.label"),
        ] {
            assert_eq!(prepare(unchanged.clone()), unchanged);
        }
    }

    #[test]
    fn keep_page_sized_buffers_out_of_the_frames_of_callers() {
        let target = "target triple = \"aarch64-apple-macosx27.0.0\"\n";
        let root = "define internal void @a() {\n  call void @log()\n  ret void\n}\n";
        let body = "define internal void @log() unnamed_addr #7 {\nEntry:\n  %0 = alloca [4096 x i8], align 1\n  br label %Loop\nLoop:\n  call void @write(ptr %0)\n  br label %Loop\n}\n";
        let input = [target, root, body, "attributes #7 = { nounwind }\n"].concat();
        let result = prepare(input.clone());
        assert_eq!(result, input.replace("unnamed_addr #7", "unnamed_addr noinline #7"));
        forge_llvm_ir::parse_module(&result).unwrap();
        for unchanged in [
            input.replace("4096", "1023"),
            input.replace("x i8]", "x i64]"),
            input.replace("= alloca [4096", "= load [4096"),
            input.replace("nounwind", "alwaysinline"),
        ] {
            assert_eq!(prepare(unchanged.clone()), unchanged);
        }
    }

    #[test]
    fn use_call_order_across_cycles_without_moving_declarations_or_named_sections() {
        let target = "target triple = \"aarch64-apple-macosx27.0.0\"\n";
        let root = "define internal void @a() {\n  call void @\"b()\"()\n  ret void\n}\n";
        let uncalled = "define internal void @c() {\n  ret void\n}\n";
        let decl = "declare void @external()\n";
        let callee = "define internal void @\"b()\"() {\n  call void @a()\n  ret void\n}\n";
        let input = [target, root, uncalled, decl, callee].concat();
        let result = prepare(input.clone());
        assert_eq!(result, [target, root, callee, decl, uncalled].concat());
        forge_llvm_ir::parse_module(&result).unwrap();
        for unchanged in [
            input.replace("apple", "linux"),
            input.replace("@c() {", "@c() section \"foo\" {"),
            input.replace("internal void @c", "void @c"),
            input.replace(target, &format!("{target}module asm \"nop\"\n")),
        ] {
            assert_eq!(prepare(unchanged.clone()), unchanged);
        }
    }
}
