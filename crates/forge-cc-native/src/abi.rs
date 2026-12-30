//! Map C arguments onto Forge's platform calling conventions. Keep this
//! separate from expression lowering so callers and definitions agree.
use crate::{Res, sema::*};
use forge_ir::{AbiParam, ArgExt, ArgPurpose, Signature, Type};
use smallvec::{SmallVec, smallvec};

pub type Parts = SmallVec<[(Type, u32); 4]>;
pub struct Argument {
    pub parts: Parts,
    pub padding: Option<Ty>,
}
pub struct Plan {
    pub sig: Signature,
    pub ret: Parts,
    pub args: Vec<Argument>,
    pub sret: bool,
    pub named_gp: usize,
}

// An empty record leaves the surrounding HFA unchanged. Cache this
// separately from a member that forces the integer calling convention.
#[derive(Clone, Copy)]
pub enum Hfa {
    Empty,
    // The last field distinguishes short vectors from floating scalars
    // using the same machine type. Mixing them is not homogeneous.
    Members(Type, u32, bool),
}

fn homogeneous(ts: &Types, t: Ty) -> Option<Hfa> {
    if t.float() || t.lanes().is_some() {
        return Some(Hfa::Members(t.ir(), 1, t.lanes().is_some()));
    }
    if let Kind::Array(a, n) = ts.kind(t) {
        let n = n?;
        if n == 0 {
            return None;
        }
        let Hfa::Members(k, c, vector) = homogeneous(ts, a)? else {
            return Some(Hfa::Empty);
        };
        return Some(Hfa::Members(k, c.checked_mul(n)?, vector));
    }
    let r = ts.record(t)?;
    // Cache failures too. A union can repeat the same child arbitrarily
    // often without increasing the enclosing object's size.
    *r.homogeneous.get_or_init(|| homogeneous_record(ts, r))
}

fn homogeneous_record(ts: &Types, r: &Record) -> Option<Hfa> {
    // Nonempty unnamed bit-fields occupy integer storage even though
    // they are absent from the list of initializable fields.
    if r.has_unnamed_bits {
        return None;
    }
    let mut kind = None;
    let mut n = 0u32;
    for f in &r.fields {
        // Apple Clang ignores [0] inside a zero-sized record. Still
        // descend into its children: a flexible [] at any depth rules
        // out an HFA. Linux follows GCC for the disputed [0] case.
        if ts.apple && r.size == 0 && matches!(ts.kind(f.ty), Kind::Array(_, Some(0))) {
            continue;
        }
        let Hfa::Members(k, c, vector) = homogeneous(ts, f.ty)? else {
            continue;
        };
        if kind.is_some_and(|p| p != (k, vector)) {
            return None;
        }
        kind = Some((k, vector));
        n = if r.union { n.max(c) } else { n.checked_add(c)? };
    }
    // Padding imposed by an over-aligned member is part of the object.
    // It disqualifies an otherwise homogeneous floating aggregate.
    let Some((ty, vector)) = kind else {
        return (r.size == 0).then_some(Hfa::Empty);
    };
    (n.checked_mul(ty.bytes())? == r.size).then_some(Hfa::Members(ty, n, vector))
}

// Classify the two SysV eightbytes. Padding consumes no register, INTEGER
// wins over SSE, and a misaligned scalar forces the whole record to MEMORY.
// Bit-fields may be unaligned and can straddle the eightbyte boundary.
fn merge(classes: &mut SysvClasses, child: SysvClasses) {
    for (dst, src) in classes.iter_mut().zip(child) {
        *dst = match (*dst, src) {
            (Some(Type::I64), _) | (_, Some(Type::I64)) => Some(Type::I64),
            // The two halves of a vector stay together.
            (Some(Type::V128), Some(Type::V128)) => Some(Type::V128),
            (Some(Type::V128), Some(_)) | (Some(_), Some(Type::V128)) => Some(Type::F64),
            (Some(Type::F64), _) | (_, Some(Type::F64)) => Some(Type::F64),
            (a, b) => a.or(b),
        };
    }
}

fn sysv(ts: &Types, t: Ty, off: u32) -> Option<SysvClasses> {
    let mut classes = [None; 2];
    match ts.kind(t) {
        Kind::Record(i) => {
            let r = &ts.records[i as usize];
            if r.size == 0 {
                return Some(classes);
            }
            // SysV AMD64 §3.2.3 assigns unaligned fields to MEMORY. Like
            // Clang, check the nested record itself, even if it contains
            // only bit-fields. GCC 14 passes a packed { short h; struct
            // { int x:17; } b; } in INTEGER instead (b at byte 2).
            if !off.is_multiple_of(ts.align(t)) {
                return None;
            }
            // Cache the child's contribution in isolation, including MEMORY.
            // A packed parent or preceding float changes the classification.
            return *r.sysv[off as usize].get_or_init(|| {
                for f in &r.fields {
                    let pos = off + f.offset;
                    if let Some(bits) = f.bits {
                        for i in pos / 8..=(pos + bits.bytes() - 1) / 8 {
                            classes[i as usize] = Some(Type::I64);
                        }
                    } else {
                        merge(&mut classes, sysv(ts, f.ty, pos)?);
                    }
                }
                Some(classes)
            });
        }
        Kind::Array(a, n) => {
            for i in 0..n.unwrap_or(0) {
                merge(&mut classes, sysv(ts, a, off + i * ts.size(a))?);
            }
        }
        _ => {
            if !off.is_multiple_of(t.ir().bytes()) || t.layout_only() {
                return None;
            }
            if t.wide() {
                return Some([Some(Type::I64); 2]);
            }
            if t.ir() == Type::V128 {
                return Some([Some(Type::V128); 2]);
            }
            classes[(off / 8) as usize] = Some(if !t.float() {
                Type::I64
            } else if t.ir() == Type::F32 && off.is_multiple_of(8) {
                Type::F32
            } else {
                Type::F64
            });
        }
    }
    Some(classes)
}
// A transparent union goes where its first member would. If that is one
// word, the rules of the union say the same.
fn unnamed(ts: &Types, t: Ty) -> Ty {
    let first = ts.passed(t);
    if ts.record(first).is_some() { first } else { t }
}
// Whether a transparent union goes in the registers of an ordinary one. A
// small integer does not: its caller extends it.
pub fn passed_alike(ts: &Types, t: Ty) -> bool {
    let first = ts.passed(t);
    let (Ok(a), Ok(b)) = (pieces(ts, t), pieces(ts, first)) else {
        return false;
    };
    ts.size(first) >= 4
        && a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|(x, y)| x.0.uses_fp_regs() == y.0.uses_fp_regs())
}
// An oversized non-HFA travels in a caller-owned copy on AAPCS64 and
// as a by-value stack argument on SysV.
pub fn variadic_indirect(ts: &Types, t: Ty) -> bool {
    let t = unnamed(ts, t);
    ts.record(t).is_some()
        && !ts.layout_only(t)
        && ts.size(t) > 16
        && ts.align(t) <= 8
        && pieces(ts, t).is_ok_and(|p| p.is_empty())
}
// These records follow exactly the unsigned-long va_list cursor rules
// on all supported targets. Exclude SSE/HFA, MEMORY and over-aligned cases.
pub fn variadic_words(ts: &Types, t: Ty) -> bool {
    let t = unnamed(ts, t);
    ts.record(t).is_some()
        && !ts.layout_only(t)
        && matches!(ts.size(t), 8 | 16)
        && ts.align(t) <= 8
        && pieces(ts, t).is_ok_and(|parts| {
            parts.len() * 8 == ts.size(t) as usize && parts.iter().all(|p| p.0 == Type::I64)
        })
}
// SysV has such a record in a vector register, not in memory.
fn one_wide_vector(ts: &Types, t: Ty) -> bool {
    match ts.kind(t) {
        Kind::Array(elem, _) => one_wide_vector(ts, elem),
        Kind::Record(i) => {
            let fields = &ts.records[i as usize].fields;
            fields.iter().any(|f| one_wide_vector(ts, f.ty))
        }
        _ => t.ir() == Type::V256,
    }
}
fn pieces(ts: &Types, t: Ty) -> Res<Parts> {
    if t.plain() == VOID {
        return Ok(Parts::new());
    }
    if !ts.aggregate(t) {
        return Ok(smallvec![(t.ir(), 0)]);
    }
    let n = ts.size(t);
    if n == 0 {
        if ts.complete_object(t) {
            fail!("passing or returning an empty record by value is unsupported");
        }
        fail!("incomplete record in function signature");
    }
    if !ts.x86
        && let Some(Hfa::Members(ty, count @ 1..=4, _)) = homogeneous(ts, t)
    {
        return Ok((0..count).map(|i| (ty, i * ty.bytes())).collect());
    }
    if n > 16 {
        if n == 32 && one_wide_vector(ts, t) {
            fail!("passing or returning a record of one 32-byte vector is unsupported");
        }
        return Ok(Parts::new());
    }
    if !ts.x86 {
        // Even a three-byte record occupies a complete stack eightbyte
        // on Darwin. A 16-byte aligned composite uses the platform's
        // integer-pair alignment rules (even registers on Linux only).
        let align = if ts.apple {
            ts.align(t)
        } else {
            ts.record(t).map_or_else(|| ts.align(t), |r| r.member_align)
        };
        if n == 16 && align == 16 {
            return Ok(smallvec![(Type::I128, 0)]);
        }
        return Ok((0..n.div_ceil(8)).map(|i| (Type::I64, i * 8)).collect());
    }
    let Some(classes) = sysv(ts, t, 0) else {
        return Ok(Parts::new());
    };
    // The upper half of a vector (SSEUP) stays in the register of the lower
    // one, also where a union has floating members over that lower half.
    if let [Some(Type::V128 | Type::F64 | Type::F32), Some(Type::V128)] = classes {
        return Ok(smallvec![(Type::V128, 0)]);
    }
    let mut result = Parts::new();
    for (i, class) in classes.into_iter().enumerate() {
        if let Some(mut ty) = class {
            // Half of a vector, next to an integer.
            if ty == Type::V128 {
                ty = Type::F64;
            }
            let off = i as u32 * 8;
            if ty == Type::I64 && n - off <= 4 {
                ty = Type::I32;
            }
            result.push((ty, off));
        }
    }
    Ok(result)
}
fn param(t: Ty) -> AbiParam {
    let ext = if t.ir().bytes() >= 4 {
        ArgExt::None
    } else if t.signed() {
        ArgExt::Sext
    } else {
        ArgExt::Zext
    };
    AbiParam::ext(t.ir(), ext)
}
// The IR aggregate stride describes the spacing *between* members. It
// cannot express a stricter alignment for the first member of a spilled
// HFA. Track AAPCS64's two register banks and next stack address so we
// can represent the gap with a stack slot from an already exhausted bank.
#[derive(Default)]
struct Aapcs64 {
    gp: usize,
    fp: usize,
    stack: u32,
}
impl Aapcs64 {
    fn allocate(&mut self, ts: &Types, t: Ty, parts: &Parts) -> Option<Ty> {
        // An indirect aggregate is one pointer. The hidden return pointer
        // lives in x8 and does not consume any of x0..x7.
        let first = parts.first().map_or(Type::I64, |p| p.0);
        let fp = first.uses_fp_regs();
        let pair = first == Type::I128;
        let bank = if fp { &mut self.fp } else { &mut self.gp };
        if pair {
            *bank = bank.next_multiple_of(2);
        }
        let count = if pair { 2 } else { parts.len().max(1) };
        if *bank + count <= 8 {
            *bank += count;
            return None;
        }
        let exhausted = *bank == 8;
        *bank = 8;
        let align = if pair || first == Type::V128 {
            16
        } else if fp {
            ts.record(t).map_or(8, |r| r.member_align.clamp(8, 16))
        } else {
            8
        };
        let start = self.stack.next_multiple_of(align);
        let padding = if fp && start != self.stack {
            // If some FP registers were free, only a previous GP spill
            // could have put the stack at an odd multiple of eight.
            Some(if exhausted { DOUBLE } else { LONG })
        } else {
            None
        };
        let size = if parts.is_empty() { 8 } else { ts.size(t) };
        self.stack = start + size.next_multiple_of(8);
        padding
    }
}

// An unprototyped SysV call supplies the XMM count in %al, even if
// zero. Apply this to imports and call sites only. An empty parameter
// list on a definition describes a fixed, zero-argument function.
pub fn call_plan(ts: &Types, proto: u32) -> Res<Plan> {
    let mut plan = plan(ts, proto)?;
    if ts.x86 && ts.protos[proto as usize].unspecified {
        plan.sig.variadic_from = Some(u16::from(plan.sret));
    }
    Ok(plan)
}

pub fn plan(ts: &Types, proto: u32) -> Res<Plan> {
    let f = &ts.protos[proto as usize];
    let mut sig = Signature::default();
    let ret = pieces(ts, f.ret)?;
    let sret = ts.aggregate(f.ret) && ret.is_empty();
    if sret {
        sig.params.push(AbiParam::sret());
    } else if ts.aggregate(f.ret) {
        sig.returns.extend(ret.iter().map(|x| AbiParam::new(x.0)));
    } else if f.ret != VOID {
        sig.returns.push(param(f.ret));
    }
    let mut args = Vec::with_capacity(f.params.len());
    let (mut gp, mut fp) = (usize::from(sret), 0);
    let mut aapcs = Aapcs64::default();
    for &(_, t) in &f.params {
        let t = ts.passed(t);
        let mut parts = pieces(ts, t)?;
        let padding = if ts.x86 {
            let nf = parts.iter().filter(|x| x.0.uses_fp_regs()).count();
            let ng = parts.len() - nf + usize::from(t.wide());
            if ts.aggregate(t) && (gp + ng > 6 || fp + nf > 8) {
                parts.clear();
            } else {
                // Spilled scalars cannot exhaust the other register bank.
                if !t.wide() || gp + ng <= 6 {
                    gp = (gp + ng).min(6);
                }
                fp = (fp + nf).min(8);
            }
            None
        } else if ts.apple {
            None
        } else {
            aapcs.allocate(ts, t, &parts)
        };
        if let Some(ty) = padding {
            sig.params.push(AbiParam::new(ty.ir()));
        }
        if parts.is_empty() {
            let role = if ts.x86 {
                ArgPurpose::ByVal {
                    size: ts.size(t),
                    align: ts.align(t).max(8),
                }
            } else {
                ArgPurpose::ByRef
            };
            sig.params.push(AbiParam::with_purpose(Type::I64, role));
        } else {
            for (i, &(ty, _)) in parts.iter().enumerate() {
                sig.params.push(if !ts.aggregate(t) {
                    param(t)
                } else if !ts.x86 && i == 0 && parts.len() > 1 {
                    AbiParam::with_purpose(
                        ty,
                        ArgPurpose::Aggregate {
                            members: parts.len() as u8,
                            stride: parts[1].1 as u8,
                            align: parts[1].1 as u8,
                        },
                    )
                } else {
                    AbiParam::new(ty)
                });
            }
        }
        args.push(Argument { parts, padding });
    }
    if f.var {
        sig.variadic_from = Some(sig.params.len() as u16);
    }
    Ok(Plan {
        named_gp: if ts.x86 { gp } else { aapcs.gp },
        sig,
        ret,
        args,
        sret,
    })
}
