//! Legalize the subset of Zig 0.17.1's stripped, portable SDK IR that
//! cannot be expressed directly by the lowerer. This path is only for
//! the SDK compiler's own tool, never a project, build script or test.
//! Unrecognized instructions still have to pass the normal lowerer.
#[cfg(test)]
mod tests;
mod vectors;
mod wide;

use std::fmt::Write as _;

/// The SDK uses numbered local values. Keep each destination, generating
/// only named intermediate values, which do not renumber the rest of the IR.
struct Emit<'a> {
    out: &'a mut String,
    id: u32,
    next: u32,
}

impl Emit<'_> {
    fn temp(&mut self, expr: impl std::fmt::Display) -> String {
        let local = format!("%forge.sdk.{}.{}", self.id, self.next);
        self.next += 1;
        writeln!(self.out, "  {local} = {expr}").unwrap();
        local
    }

    fn result(&mut self, expr: impl std::fmt::Display) {
        writeln!(self.out, "  %{} = {expr}", self.id).unwrap();
    }
}

fn local(s: &str) -> Option<u32> {
    s.strip_prefix('%')?.parse().ok()
}

pub(in crate::forge_zig::build) fn prepare(text: &str) -> Option<String> {
    if !text.lines().take(6).any(|l| l.starts_with("target triple = \"aarch64-apple-")) || text.contains("forge.sdk.") {
        return None;
    }
    let mut out = String::with_capacity(text.len() + 16384);
    let mut fill = false;
    let mut copy = false;
    for block in text.split_inclusive("\n}\n") {
        // Only a few of the SDK's functions need any rewriting. Skip the
        // rest without allocating tokens for the complete module.
        if !["i256", "i384", "<12 x i8>", "<3 x i8>", ".with.overflow.v", "notail ", "i1 true)"].iter().any(|key| block.contains(key)) {
            out.push_str(block);
            continue;
        }
        let mut products = vectors::Products::default();
        let mut previous = "";
        for line in block.lines() {
            if let Some((id, expr)) = line.strip_prefix("  ").and_then(|l| l.split_once(" = ")).and_then(|(v, e)| Some((local(v)?, e))) {
                let mut emit = Emit { out: &mut out, id, next: 0 };
                if let Some(call) = expr.strip_prefix("notail call ptr ") {
                    // A private volatile store after the call pins its return
                    // address in this function without touching the result.
                    let slot = emit.temp("alloca i8, align 1");
                    emit.result(format_args!("call ptr {call}"));
                    writeln!(out, "  store volatile i8 0, ptr {slot}, align 1").ok()?;
                } else if expr.contains("i256") || expr.contains("i384") {
                    wide::instruction(&mut emit, expr, previous)?;
                } else if expr.contains("<12 x i8>") || expr.contains("<3 x i8>") || expr.contains("<3 x i10>") {
                    vectors::short(&mut emit, expr)?;
                } else if expr.contains("@llvm.umul.with.overflow.v") {
                    products.multiply(&mut emit, expr, block)?;
                } else if !expr.starts_with("extractvalue { <16 x i") || !products.extract(&mut emit, expr)? {
                    writeln!(out, "{line}").ok()?;
                }
            } else if line.starts_with("  call void @llvm.mem") && line.ends_with(", i1 true)") {
                if line.contains("@llvm.memset.p0.i64(") {
                    fill = true;
                    memory(&mut out, line, "memset.p0", "fill")?;
                } else if line.contains("@llvm.memcpy.p0.p0.i64(") {
                    copy = true;
                    memory(&mut out, line, "memcpy.p0.p0", "copy")?;
                } else {
                    return None;
                }
            } else if line.contains("i256 ") || line.contains("i384 ") {
                wide::other(&mut out, line)?;
            } else {
                writeln!(out, "{line}").ok()?;
            }
            previous = line;
        }
        if !products.done() {
            return None;
        }
    }
    if fill {
        helper(&mut out, "fill", "i8 %byte", "");
    }
    if copy {
        helper(&mut out, "copy", "ptr %src", "  %from = getelementptr i8, ptr %src, i64 %i\n  %byte = load volatile i8, ptr %from, align 1\n");
    }
    Some(out)
}

/// These are volatile operations even for large or dynamic sizes. Keep
/// their pointer and alignment attributes and access each byte exactly once.
fn memory(out: &mut String, line: &str, intrinsic: &str, helper: &str) -> Option<()> {
    let args = line.strip_prefix(&format!("  call void @llvm.{intrinsic}.i64("))?.strip_suffix(", i1 true)")?;
    writeln!(out, "  call fastcc void @forge.sdk.{helper}({args})").ok()
}

fn helper(out: &mut String, name: &str, source: &str, load: &str) {
    writeln!(
        out,
        "
define private fastcc void @forge.sdk.{name}(ptr %dst, {source}, i64 %len) {{
start:
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %done, label %body
body:
  %i = phi i64 [ 0, %start ], [ %next, %body ]
{load}  %to = getelementptr i8, ptr %dst, i64 %i
  store volatile i8 %byte, ptr %to, align 1
  %next = add nuw i64 %i, 1
  %end = icmp eq i64 %next, %len
  br i1 %end, label %done, label %body
done:
  ret void
}}"
    )
    .unwrap();
}
