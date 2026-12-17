//! Every vector instruction (op x shape) on edge-value inputs, compiled to
//! NEON and compared against the reference interpreter (`forge_interp`), at
//! O0 and O2. Float lanes compare NaN-insensitively (payloads may differ).
//!
//! Each case is a function `(v128 a, v128 b, v128 c) -> v128 | i64` whose
//! body computes `r` from the three inputs; scalar results are widened to
//! an i64 bit pattern. One C driver calls every case on every input triple.

mod common;

use forge::ir::*;
use forge_interp::{Val, run_outcome};

#[derive(Clone)]
struct Case {
    body: String,
    /// `None`: v128 result; `Some(ty)`: scalar of type `ty`.
    scalar: Option<Type>,
    /// Result lanes compared NaN-insensitively.
    fshape: Option<VecShape>,
}

fn vcase(body: impl Into<String>, fshape: Option<VecShape>) -> Case {
    Case { body: body.into(), scalar: None, fshape }
}

fn scase(body: impl Into<String>, ty: Type) -> Case {
    Case { body: body.into(), scalar: Some(ty), fshape: None }
}

fn float_shape(s: VecShape) -> Option<VecShape> {
    s.is_float().then_some(s)
}

// ------------------------------------------------------------ inputs

fn lane_edges(ty: Type) -> Vec<u64> {
    match ty {
        Type::I8 => vec![0, 1, 0xff, 0x80, 0x7f, 7, 8, 9, 15, 0x55, 0xaa, 0xfe, 3, 0x40, 0x81, 16, 0xf9],
        Type::I16 => vec![0, 1, 0xffff, 0x8000, 0x7fff, 15, 16, 17, 31, 0x5555, 0xaaaa, 0xfffe, 0x100, 0xff, 0x8001, 32, 0xfff0],
        Type::I32 => vec![
            0, 1, 0xffff_ffff, 0x8000_0000, 0x7fff_ffff, 31, 32, 33, 63, 0x5555_5555, 0x1234_5678, 0xffff_fffe, 0x100, 0x8000_0001,
            0xffff_ffe0, 0xdead_beef,
        ],
        Type::I64 => vec![
            0,
            1,
            u64::MAX,
            1 << 63,
            i64::MAX as u64,
            63,
            64,
            65,
            127,
            0x5555_5555_5555_5555,
            0x1234_5678_9abc_def0,
            u64::MAX - 1,
            0x8000_0000,
            (1 << 63) + 1,
            (-64i64) as u64,
            0xffff_ffff,
        ],
        Type::F32 => [
            f32::NAN,
            -0.0,
            0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.5,
            -2.5,
            0.5,
            2.5,
            -0.5,
            3.5,
            1e-40,
            -1e-40,
            3e9,
            -3e9,
            2147483648.0,
            -2147483904.0,
            4294967296.0,
            16777217.0,
            1e20,
            -1e20,
            0.49999997,
            1.0,
            -1.0,
            65535.5,
            -7.25,
        ]
        .iter()
        .map(|x| x.to_bits() as u64)
        .chain([0x7f80_0001, 0xffc0_0000, 0x7fc0_1234])
        .collect(),
        Type::F64 => [
            f64::NAN,
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.5,
            -2.5,
            0.5,
            2.5,
            -0.5,
            3.5,
            1e-310,
            -1e-310,
            3e9,
            -3e9,
            9.3e18,
            -9.3e18,
            1.8e19,
            9007199254740993.0,
            1e300,
            -1e300,
            0.49999999999999994,
            1.0,
            -1.0,
            4503599627370495.5,
            -7.25,
        ]
        .iter()
        .map(|x| x.to_bits())
        .chain([0x7ff0_0000_0000_0001, 0xfff8_0000_0000_0000, 0x7ff8_0000_0000_1234])
        .collect(),
        _ => unreachable!(),
    }
}

/// Input triples: per lane type, four vectors cycling through the edge
/// values (in their own lane view), rotated into (a, b, c); plus equal
/// operands and cross-type mixes.
fn inputs() -> Vec<[u128; 3]> {
    let mut groups: Vec<Vec<u128>> = Vec::new();
    for ty in [Type::I8, Type::I16, Type::I32, Type::I64, Type::F32, Type::F64] {
        let e = lane_edges(ty);
        let lb = ty.bits();
        let n = 128 / lb;
        let mut g = Vec::new();
        for j in 0..4usize {
            let mut v = 0u128;
            for l in 0..n as usize {
                let k = if j < 2 { j * n as usize + l } else { j * 3 + l * 5 + 1 };
                let x = e[k % e.len()] as u128 & (u128::MAX >> (128 - lb));
                v |= x << (l as u32 * lb);
            }
            g.push(v);
        }
        groups.push(g);
    }
    let mut out = Vec::new();
    for g in &groups {
        for r in 0..4 {
            out.push([g[r], g[(r + 1) % 4], g[(r + 2) % 4]]);
        }
        out.push([g[0], g[0], g[3]]);
    }
    let all: Vec<u128> = groups.iter().flatten().copied().collect();
    for i in 0..6 {
        out.push([all[i * 4 % all.len()], all[(i * 7 + 5) % all.len()], all[(i * 11 + 3) % all.len()]]);
    }
    out
}

// ------------------------------------------------------------ cases

const INT_SHAPES: [VecShape; 4] = [VecShape::I8x16, VecShape::I16x8, VecShape::I32x4, VecShape::I64x2];
const FLOAT_SHAPES: [VecShape; 2] = [VecShape::F32x4, VecShape::F64x2];

fn lane_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for &s in VecShape::ALL {
        let t = s.lane_ty();
        let n = s.lanes() as u8;
        let fs = float_shape(s);
        for lane in [0, 1, n - 1] {
            v.push(scase(format!("r = extractlane.{s} a, {lane}"), t));
        }
        for (i, j) in [(0u8, 0u8), (1, 0), (n - 1, 1), (0, n - 1)] {
            // ins element from element
            v.push(vcase(format!("x = extractlane.{s} b, {j}\n  r = insertlane.{s} a, x, {i}"), fs));
            // computed scalar (GPR / FP register)
            let op = if s.is_float() { "fadd" } else { "iadd" };
            v.push(vcase(format!("x0 = extractlane.{s} b, {j}\n  x = {op} x0, x0\n  r = insertlane.{s} a, x, {i}"), fs));
            // lane source is the destination vector itself
            v.push(vcase(format!("x = extractlane.{s} a, {j}\n  r = insertlane.{s} a, x, {i}"), fs));
            // the inserted value also lives on (forces a copy)
            v.push(vcase(
                format!("x = extractlane.{s} b, {j}\n  y = insertlane.{s} a, x, {i}\n  z = insertlane.{s} b, x, {j}\n  r = vbxor.i8x16 y, z"),
                None,
            ));
        }
        if !s.is_float() {
            v.push(vcase(format!("z = iconst.{t} 0\n  r = insertlane.{s} a, z, {}", n - 1), None));
        }
        // splats: from a register, a constant, a load
        v.push(vcase(format!("x = extractlane.{s} a, 1\n  r = splat.{s} x"), fs));
        let consts: Vec<String> = if s.is_float() {
            let bits: Vec<u64> = if t == Type::F32 {
                [1.0f32, -0.0, 0.1, f32::INFINITY].iter().map(|x| x.to_bits() as u64).collect()
            } else {
                [1.0f64, -0.0, 0.1, f64::NEG_INFINITY].iter().map(|x| x.to_bits()).collect()
            };
            bits.iter().map(|b| format!("fconst.{t} {b:#x}")).collect()
        } else {
            ["0", "1", "-1", "0x12", "0x1200", "0x12345678", "-0x7f", "0x5a5a5a5a5a5a5a5a"]
                .iter()
                .map(|c| format!("iconst.{t} {c}"))
                .collect()
        };
        for k in consts {
            v.push(vcase(format!("k = {k}\n  r = splat.{s} k"), fs));
        }
        let bytes = t.bytes();
        for off in [0u32, bytes, 16 - bytes] {
            v.push(vcase(
                format!("p = stack_addr ss0\n  store a, p\n  x = load.{t} p+{off}\n  r = splat.{s} x"),
                fs,
            ));
        }
    }
    v
}

fn unary_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for s in INT_SHAPES {
        for op in ["ineg", "bnot"] {
            v.push(vcase(format!("r = v{op}.{s} a"), None));
        }
    }
    v.push(vcase("r = vpopcnt.i8x16 a", None));
    for s in FLOAT_SHAPES {
        for op in ["fneg", "fabs", "sqrt", "floor", "ceil", "ftrunc", "nearest", "round"] {
            v.push(vcase(format!("r = v{op}.{s} a"), Some(s)));
        }
        v.push(vcase(format!("r = vstof.{s} a"), Some(s)));
        v.push(vcase(format!("r = vutof.{s} a"), Some(s)));
    }
    for s in [VecShape::I32x4, VecShape::I64x2] {
        v.push(vcase(format!("r = vftos_sat.{s} a"), None));
        v.push(vcase(format!("r = vftou_sat.{s} a"), None));
    }
    v
}

fn binary_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for s in INT_SHAPES {
        for op in ["iadd", "isub", "imul", "band", "bor", "bxor", "ishl", "ushr", "sshr", "smin", "smax", "umin", "umax"] {
            v.push(vcase(format!("r = v{op}.{s} a, b"), None));
        }
        // same operand twice
        v.push(vcase(format!("r = vimul.{s} a, a"), None));
        // multiply-accumulate (mla / mls), with operands that live on
        v.push(vcase(format!("m = vimul.{s} b, c\n  r = viadd.{s} a, m"), None));
        v.push(vcase(format!("m = vimul.{s} b, c\n  r = viadd.{s} m, a"), None));
        v.push(vcase(format!("m = vimul.{s} b, c\n  r = visub.{s} a, m"), None));
        v.push(vcase(format!("m = vimul.{s} b, b\n  r = viadd.{s} a, m"), None));
        v.push(vcase(format!("m = vimul.{s} a, b\n  x = viadd.{s} a, m\n  r = vbxor.{s} x, a"), None));
        v.push(vcase(format!("m = vimul.{s} b, a\n  x = visub.{s} a, m\n  y = vbxor.{s} x, b\n  r = vbxor.{s} y, a"), None));
        v.push(vcase(format!("r = vsmax.{s} a, a"), None));
        // bic / orn folds
        v.push(vcase(format!("n = vbnot.{s} b\n  r = vband.{s} a, n"), None));
        v.push(vcase(format!("n = vbnot.{s} a\n  r = vband.{s} n, b"), None));
        v.push(vcase(format!("n = vbnot.{s} b\n  r = vbor.{s} a, n"), None));
        // shifts by constants: uniform and per lane
        let t = s.lane_ty();
        let lb = s.lane_bits() as u64;
        for op in ["ishl", "ushr", "sshr"] {
            for amt in [0, 1, lb - 1, lb, lb + 3, 2 * lb + 1] {
                v.push(vcase(format!("k = iconst.{t} {amt}\n  m = splat.{s} k\n  r = v{op}.{s} a, m"), None));
            }
            v.push(vcase(format!("m = vconst 0x0f0e0d0c0b0a0908, 0x0706050403020100\n  r = v{op}.{s} a, m"), None));
            v.push(vcase(format!("m = vconst 0x4100000000000003, 0xffffffffffffffff\n  r = v{op}.{s} a, m"), None));
        }
    }
    // saturating doubling multiplies (high half), table lookup: AArch64
    // NEON operations, generated only from `core::arch::aarch64` (the x86-64
    // backend rejects them).
    if common::aarch64() {
        for s in [VecShape::I16x8, VecShape::I32x4] {
            for op in ["sqdmulh", "sqrdmulh"] {
                v.push(vcase(format!("r = v{op}.{s} a, b"), None));
                v.push(vcase(format!("r = v{op}.{s} a, a"), None));
                v.push(vcase(format!("m = vconst 0x8000800080008000, 0x8000000080000000\n  r = v{op}.{s} a, m"), None));
            }
        }
        v.push(vcase("r = vswizzle.i8x16 a, b", None));
        v.push(vcase("r = vswizzle.i8x16 a, a", None));
        v.push(vcase("m = vconst 0x0f0e0d0c0b0a0908, 0x1011800001020304\n  r = vswizzle.i8x16 a, m", None));
        v.push(vcase("k = iconst.i8 15\n  m = splat.i8x16 k\n  i = vband.i8x16 b, m\n  r = vswizzle.i8x16 a, i", None));
    }
    for s in FLOAT_SHAPES {
        for op in ["fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fcopysign"] {
            v.push(vcase(format!("r = v{op}.{s} a, b"), Some(s)));
        }
        v.push(vcase(format!("r = vfmin.{s} a, a"), Some(s)));
        v.push(vcase(format!("r = vfcopysign.{s} a, a"), Some(s)));
    }
    v
}

fn compare_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for s in INT_SHAPES {
        for cc in IntCC::ALL {
            let cc = cc.name();
            v.push(vcase(format!("r = vicmp.{s} {cc} a, b"), None));
            v.push(vcase(format!("r = vicmp.{s} {cc} a, a"), None));
            v.push(vcase(format!("z = vconst 0, 0\n  r = vicmp.{s} {cc} a, z"), None));
            v.push(vcase(format!("z = vconst 0, 0\n  r = vicmp.{s} {cc} z, a"), None));
        }
    }
    for s in FLOAT_SHAPES {
        for cc in FloatCC::ALL {
            let cc = cc.name();
            v.push(vcase(format!("r = vfcmp.{s} {cc} a, b"), None));
            v.push(vcase(format!("r = vfcmp.{s} {cc} a, a"), None));
            v.push(vcase(format!("z = vconst 0, 0\n  r = vfcmp.{s} {cc} a, z"), None));
            v.push(vcase(format!("z = vconst 0, 0\n  r = vfcmp.{s} {cc} z, a"), None));
        }
    }
    v
}

fn select_cases() -> Vec<Case> {
    let mut v = vec![
        vcase("r = vselect c, a, b", None),
        vcase("r = vselect a, a, b", None),
        vcase("r = vselect c, a, a", None),
        vcase("n = vbnot.i8x16 c\n  r = vselect n, a, b", None),
        vcase("z = vconst 0, 0\n  r = vselect c, a, z", None),
        vcase("z = vconst 0, 0\n  r = vselect c, z, b", None),
        vcase("o = vconst -1, -1\n  r = vselect c, o, b", None),
        vcase("o = vconst -1, -1\n  r = vselect c, a, o", None),
        // the mask lives on (no reuse of its register)
        vcase("x = vselect c, a, b\n  r = vbxor.i8x16 x, c", None),
        // an arm lives on
        vcase("x = vselect c, a, b\n  r = vbxor.i8x16 x, a", None),
        vcase("x = vselect c, a, b\n  y = vbxor.i8x16 x, a\n  r = vbxor.i8x16 y, b", None),
    ];
    for s in INT_SHAPES {
        for cc in ["eq", "ne", "slt", "ugt"] {
            v.push(vcase(format!("m = vicmp.{s} {cc} a, b\n  r = vselect m, a, b"), None));
        }
    }
    for s in INT_SHAPES {
        // compare + select of the same operands: min/max
        for cc in IntCC::ALL {
            let cc = cc.name();
            v.push(vcase(format!("m = vicmp.{s} {cc} a, b\n  r = vselect m, a, b"), None));
            v.push(vcase(format!("m = vicmp.{s} {cc} a, b\n  r = vselect m, b, a"), None));
            v.push(vcase(format!("m = vicmp.{s} {cc} a, a\n  r = vselect m, a, a"), None));
        }
    }
    for s in INT_SHAPES {
        // The compare's operands swapped, an inverted mask, and a blend
        // written with ANDs (`_mm_or_si128(_mm_and_si128(m, a),
        // _mm_andnot_si128(m, b))`): min/max too.
        for cc in IntCC::ALL {
            let cc = cc.name();
            v.push(vcase(format!("m = vicmp.{s} {cc} b, a\n  r = vselect m, a, b"), None));
            v.push(vcase(format!("m = vicmp.{s} {cc} a, b\n  n = vbnot.{s} m\n  r = vselect n, a, b"), None));
            v.push(vcase(
                format!("m = vicmp.{s} {cc} a, b\n  n = vbnot.{s} m\n  t1 = vband.{s} m, a\n  t2 = vband.{s} n, b\n  r = vbor.{s} t1, t2"),
                None,
            ));
        }
    }
    // `(m & x) | (!m & y)` (`vbslq_*`), the mask any bit pattern: `bsl`.
    for (t1, t2, or) in [
        ("vband.i8x16 c, a", "vband.i8x16 b, n", "vbor.i8x16 t1, t2"),
        ("vband.i32x4 a, c", "vband.i32x4 n, b", "vbor.i32x4 t2, t1"),
        ("vband.i64x2 c, a", "vband.i16x8 n, b", "vbor.i8x16 t2, t1"),
    ] {
        v.push(vcase(format!("n = vbnot.i8x16 c\n  t1 = {t1}\n  t2 = {t2}\n  r = {or}"), None));
    }
    // ... with an AND, the mask or its inverse living on.
    for live in ["t1", "c", "n"] {
        v.push(vcase(
            format!("n = vbnot.i8x16 c\n  t1 = vband.i8x16 c, a\n  t2 = vband.i8x16 n, b\n  o = vbor.i8x16 t1, t2\n  r = vbxor.i8x16 o, {live}"),
            None,
        ));
    }
    for s in FLOAT_SHAPES {
        for cc in ["ne", "uno", "lt", "ord"] {
            v.push(vcase(format!("m = vfcmp.{s} {cc} a, b\n  r = vselect m, a, b"), Some(s)));
        }
    }
    v
}

fn reduce_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for s in INT_SHAPES {
        for op in ["iadd", "smin", "smax", "umin", "umax"] {
            v.push(scase(format!("r = vreduce_{op}.{s} a"), s.lane_ty()));
        }
    }
    for s in FLOAT_SHAPES {
        for op in ["fadd", "fmin", "fmax"] {
            v.push(scase(format!("r = vreduce_{op}.{s} a"), s.lane_ty()));
        }
    }
    // Sign bits of the lanes, also of a compare and of `x < 0`.
    for &s in VecShape::ALL {
        v.push(scase(format!("r = vbitmask.{s} a"), Type::I32));
    }
    for s in INT_SHAPES {
        v.push(scase(format!("m = vicmp.{s} eq a, b\n  r = vbitmask.{s} m"), Type::I32));
        v.push(scase(format!("z = vconst 0x0, 0x0\n  m = vicmp.{s} slt a, z\n  r = vbitmask.{s} m"), Type::I32));
    }
    v
}

fn idx_text(idx: &[u8; 16]) -> String {
    idx.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")
}

/// Shuffle index patterns of every class the lowering recognizes, plus
/// random ones.
fn shuffle_patterns() -> Vec<[u8; 16]> {
    let mut pats: Vec<[u8; 16]> = Vec::new();
    let from_lanes = |l: &[u8], es: usize| -> [u8; 16] {
        let mut idx = [0u8; 16];
        for (j, &k) in l.iter().enumerate() {
            for t in 0..es {
                idx[j * es + t] = k * es as u8 + t as u8;
            }
        }
        idx
    };
    for es in [1usize, 2, 4, 8] {
        let n = (16 / es) as u8;
        let h = n / 2;
        for (p, q) in [(0u8, n), (n, 0), (0, 0)] {
            let zip1: Vec<u8> = (0..n).map(|i| if i % 2 == 0 { p + i / 2 } else { q + i / 2 }).collect();
            let zip2: Vec<u8> = (0..n).map(|i| if i % 2 == 0 { p + h + i / 2 } else { q + h + i / 2 }).collect();
            let uzp1: Vec<u8> = (0..n).map(|i| if i < h { p + 2 * i } else { q + 2 * (i - h) }).collect();
            let uzp2: Vec<u8> = (0..n).map(|i| if i < h { p + 2 * i + 1 } else { q + 2 * (i - h) + 1 }).collect();
            let trn1: Vec<u8> = (0..n).map(|i| if i % 2 == 0 { p + i } else { q + i - 1 }).collect();
            let trn2: Vec<u8> = (0..n).map(|i| if i % 2 == 0 { p + i + 1 } else { q + i }).collect();
            for l in [zip1, zip2, uzp1, uzp2, trn1, trn2] {
                pats.push(from_lanes(&l, es));
            }
        }
        // dup lanes (from a and b)
        for k in [0, n - 1, n, 2 * n - 1] {
            pats.push(from_lanes(&vec![k; n as usize], es));
        }
        // rev within 16/32/64-bit containers
        for c in [2usize, 4, 8] {
            if c > es {
                let l: Vec<u8> = (0..n as usize).map(|i| (i ^ (c / es - 1)) as u8).collect();
                pats.push(from_lanes(&l, es));
            }
        }
        // one lane replaced (ins), from b and from a itself
        for (j, k) in [(0u8, n), (n - 1, n + 1), (1, 0), (h, 2 * n - 1)] {
            let mut l: Vec<u8> = (0..n).collect();
            l[j as usize] = k;
            pats.push(from_lanes(&l, es));
            let mut l2: Vec<u8> = (n..2 * n).collect();
            l2[j as usize] = k % n;
            pats.push(from_lanes(&l2, es));
        }
    }
    // identity / move
    pats.push(std::array::from_fn(|i| i as u8));
    pats.push(std::array::from_fn(|i| 16 + i as u8));
    // ext
    for s in [1u8, 3, 8, 15] {
        pats.push(std::array::from_fn(|i| s + i as u8));
        pats.push(std::array::from_fn(|i| (16 + s + i as u8) % 32));
        pats.push(std::array::from_fn(|i| (s + i as u8) % 16));
    }
    // random single- and two-source (tbl / tbl+tbx)
    let mut x = 0x1234_5678_9abc_def1u64;
    for k in 0..12 {
        let m = if k % 2 == 0 { 32 } else { 16 };
        pats.push(std::array::from_fn(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % m) as u8
        }));
    }
    pats
}

fn shuffle_cases() -> Vec<Case> {
    let mut v = Vec::new();
    for idx in shuffle_patterns() {
        let t = idx_text(&idx);
        v.push(vcase(format!("r = shuffle a, b, [{t}]"), None));
        v.push(vcase(format!("r = shuffle a, a, [{t}]"), None));
        v.push(vcase(format!("z = vconst 0, 0\n  r = shuffle a, z, [{t}]"), None));
        v.push(vcase(format!("z = vconst 0, 0\n  r = shuffle z, b, [{t}]"), None));
    }
    v
}

fn composite_cases() -> Vec<Case> {
    vec![
        // a small dot product / horner chain mixing shapes
        scase("m = vimul.i32x4 a, b\n  s = viadd.i32x4 m, c\n  r = vreduce_iadd.i32x4 s", Type::I32),
        scase("m = vfmul.f64x2 a, b\n  s = vfadd.f64x2 m, c\n  r = vreduce_fadd.f64x2 s", Type::F64),
        scase("m = vfmul.f32x4 a, a\n  r = vreduce_fadd.f32x4 m", Type::F32),
        // A byte comparison may observe only one half of a duplicated word.
        scase("word = extractlane.f64x2 a, 0\n  dup = splat.f64x2 word\n  mask = vicmp.i8x16 eq dup, b\n  r = extractlane.f64x2 mask, 0", Type::F64),
        scase("word = extractlane.f64x2 a, 0\n  dup = splat.f64x2 word\n  mask = vicmp.i8x16 eq dup, b\n  r = extractlane.f64x2 mask, 1", Type::F64),
        scase("word = extractlane.f64x2 a, 0\n  dup = splat.f64x2 word\n  first = vicmp.i8x16 eq dup, b\n  second = vicmp.i8x16 slt dup, c\n  lo = extractlane.i64x2 first, 0\n  hi = extractlane.i64x2 second, 1\n  r = bxor lo, hi", Type::I64),
        // compare -> select -> reduce
        scase("m = vicmp.i16x8 sgt a, b\n  x = vselect m, a, b\n  r = vreduce_smax.i16x8 x", Type::I16),
        // conversions round trip
        vcase("f = vstof.f32x4 a\n  g = vfadd.f32x4 f, f\n  r = vftos_sat.i32x4 g", None),
        vcase("f = vutof.f64x2 a\n  g = vfloor.f64x2 f\n  r = vftou_sat.i64x2 g", None),
        // f64x2 multiply by a splat: by element for a splat of an f64, but
        // not for a splat of another shape whose bits are reinterpreted
        // (progen seed 8659: `fmul.2d` read the vector register numbered
        // like the general register holding the i32).
        vcase("e = extractlane.f64x2 a, 1\n  s = splat.f64x2 e\n  r = vfmul.f64x2 b, s", Some(VecShape::F64x2)),
        vcase("e = extractlane.i32x4 a, 1\n  s = splat.i32x4 e\n  r = vfmul.f64x2 s, b", Some(VecShape::F64x2)),
        vcase("e = extractlane.i64x2 a, 0\n  s = splat.i64x2 e\n  r = vfmul.f64x2 b, s", Some(VecShape::F64x2)),
        vcase("e = vreduce_iadd.i32x4 a\n  s = splat.i32x4 e\n  m = vfmul.f64x2 s, b\n  r = vfadd.f64x2 m, c", Some(VecShape::F64x2)),
        // pairwise add of two vectors: zip1 + zip2 (one `faddp.2d`); with
        // one source the lanes are just swapped around
        vcase("x = shuffle a, b, [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]\n  y = shuffle a, b, [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]\n  r = vfadd.f64x2 x, y", Some(VecShape::F64x2)),
        vcase("m = vfmul.f64x2 a, a\n  n = vfmul.f64x2 b, c\n  x = shuffle m, n, [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]\n  y = shuffle m, n, [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]\n  r = vfadd.f64x2 y, x", Some(VecShape::F64x2)),
        vcase("x = shuffle a, a, [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]\n  y = shuffle a, a, [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]\n  r = vfadd.f64x2 x, y", Some(VecShape::F64x2)),
        // scalar multiply by lane 1 of a vector (by element), the lane
        // having other users or not
        scase("e = extractlane.f64x2 a, 1\n  p = extractlane.f64x2 b, 0\n  q = extractlane.f64x2 c, 0\n  m = fmul p, e\n  n = fmul e, q\n  r = fadd m, n", Type::F64),
        scase("e = extractlane.f64x2 a, 1\n  p = extractlane.f64x2 b, 0\n  q = extractlane.f64x2 c, 1\n  m = fmul p, e\n  n = fmul e, q\n  s = fadd m, n\n  r = fsub s, e", Type::F64),
        scase("e = extractlane.f64x2 a, 1\n  m = fmul e, e\n  f = extractlane.f64x2 b, 1\n  r = fmul m, f", Type::F64),
        // both lanes from scalars: the splat of lane 0 folds into the insert
        vcase("p0 = extractlane.f64x2 a, 0\n  p = fmul p0, p0\n  s = splat.f64x2 p\n  q0 = extractlane.f64x2 b, 1\n  q = fadd q0, q0\n  r = insertlane.f64x2 s, q, 1", Some(VecShape::F64x2)),
        vcase("p0 = extractlane.f64x2 a, 0\n  p = fmul p0, p0\n  s = splat.f64x2 p\n  q0 = extractlane.f64x2 b, 1\n  q = fadd q0, p\n  i = insertlane.f64x2 s, q, 1\n  t = splat.f64x2 q\n  u = vfmul.f64x2 i, t\n  w = splat.f64x2 p\n  r = vfsub.f64x2 u, w", Some(VecShape::F64x2)),
        // shuffles of computed values
        vcase("x = viadd.i8x16 a, b\n  y = vbxor.i8x16 a, c\n  r = shuffle x, y, [0, 17, 2, 19, 4, 21, 6, 23, 8, 25, 10, 27, 12, 29, 14, 31]", None),
        // variable shifts feeding compares
        vcase("x = vushr.i32x4 a, b\n  y = vishl.i32x4 b, a\n  r = vicmp.i32x4 ult x, y", None),
        // many live values (register pressure inside one block)
        vcase(
            "x1 = viadd.i32x4 a, b\n  x2 = visub.i32x4 a, c\n  x3 = vimul.i32x4 b, c\n  x4 = vbxor.i32x4 a, c\n  x5 = vsmax.i32x4 b, a\n  x6 = vumin.i32x4 c, b\n  x7 = vishl.i32x4 a, b\n  x8 = vsshr.i32x4 c, a\n  y1 = viadd.i32x4 x1, x5\n  y2 = viadd.i32x4 x2, x6\n  y3 = viadd.i32x4 x3, x7\n  y4 = viadd.i32x4 x4, x8\n  z1 = vimul.i32x4 y1, y2\n  z2 = vimul.i32x4 y3, y4\n  w = vbor.i32x4 z1, z2\n  r = vbxor.i32x4 w, x1",
            None,
        ),
    ]
}

// ------------------------------------------------------------ harness

fn case_ir(k: usize, c: &Case) -> String {
    let ret = if c.scalar.is_some() { "i64" } else { "v128" };
    let mut s = format!("func @k{k}(v128, v128, v128) -> {ret} export {{\n  ss0 = slot 16 align 16\n  ss1 = slot 600 align 8\nblock0(a: v128, b: v128, c: v128):\n  {}\n", c.body);
    match c.scalar {
        None => s += "  return r\n",
        Some(Type::I64) => s += "  return r\n",
        Some(Type::F64) => s += "  rr = bitcast.i64 r\n  return rr\n",
        Some(Type::F32) => s += "  rb = bitcast.i32 r\n  rr = uext.i64 rb\n  return rr\n",
        Some(_) => s += "  rr = uext.i64 r\n  return rr\n",
    }
    s += "}\n";
    s
}

fn same_lanes(exp: u128, got: u128, fshape: Option<VecShape>) -> bool {
    if exp == got {
        return true;
    }
    let Some(s) = fshape else { return false };
    let lb = s.lane_bits();
    (0..s.lanes()).all(|i| {
        let (e, g) = ((exp >> (i * lb)) as u64, (got >> (i * lb)) as u64);
        if lb == 32 {
            let (e, g) = (e as u32, g as u32);
            e == g || (f32::from_bits(e).is_nan() && f32::from_bits(g).is_nan())
        } else {
            e == g || (f64::from_bits(e).is_nan() && f64::from_bits(g).is_nan())
        }
    })
}

fn run_cases(name: &str, cases: &[Case]) {
    run_cases_with(name, cases, &inputs());
}

fn run_cases_with(name: &str, cases: &[Case], ins: &[[u128; 3]]) {
    run_cases_with_prelude(name, cases, ins, "");
}

/// `prelude`: extra IR (helper functions) prepended to the module.
fn run_cases_with_prelude(name: &str, cases: &[Case], ins: &[[u128; 3]], prelude: &str) {
    let mut ir = String::from(prelude);
    for (k, c) in cases.iter().enumerate() {
        ir += &case_ir(k, c);
    }
    let module = forge::ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("parse: {e}\n{ir}"));
    forge::ir::verify::verify_module(&module).unwrap_or_else(|e| panic!("verify: {e}\n{ir}"));
    // Expected results from the interpreter.
    let mut expected = Vec::new();
    for (k, c) in cases.iter().enumerate() {
        let fid = module.decls.func_by_name(&format!("k{k}")).unwrap();
        for (i, t) in ins.iter().enumerate() {
            let args: Vec<Val> = t.iter().map(|&x| Val::new(Type::V128, x)).collect();
            let o = run_outcome(&module, fid, &args, 100_000);
            let r = o.result.unwrap_or_else(|e| panic!("interpreter trap {e:?} in case {k}: {}", c.body));
            expected.push((k, i, r[0].bits));
        }
    }
    // C driver.
    let mut cs = String::from(
        "#include <arm_neon.h>\n#include <stdio.h>\n#include <stdint.h>\ntypedef uint8x16_t V;\n",
    );
    for (k, c) in cases.iter().enumerate() {
        let ret = if c.scalar.is_some() { "uint64_t" } else { "V" };
        cs += &format!("{ret} k{k}(V, V, V);\n");
    }
    cs += &format!("static const uint8_t IN[{}][48] = {{\n", ins.len());
    for t in ins {
        let bytes: Vec<String> = t.iter().flat_map(|x| x.to_le_bytes()).map(|b| format!("{b}")).collect();
        cs += &format!("  {{{}}},\n", bytes.join(","));
    }
    cs += "};\nstatic void pv(int k, int i, V r) { uint8_t b[16]; vst1q_u8(b, r); printf(\"%d %d \", k, i); for (int j = 15; j >= 0; j--) printf(\"%02x\", b[j]); printf(\"\\n\"); }\n";
    cs += "static void ps(int k, int i, uint64_t r) { printf(\"%d %d %016llx\\n\", k, i, (unsigned long long)r); }\n";
    cs += "int main(void) {\n";
    cs += &format!("  for (int i = 0; i < {}; i++) {{\n    V a = vld1q_u8(IN[i]), b = vld1q_u8(IN[i] + 16), c = vld1q_u8(IN[i] + 32);\n", ins.len());
    for (k, c) in cases.iter().enumerate() {
        if c.scalar.is_some() {
            cs += &format!("    ps({k}, i, k{k}(a, b, c));\n");
        } else {
            cs += &format!("    pv({k}, i, k{k}(a, b, c));\n");
        }
    }
    cs += "  }\n  return 0;\n}\n";
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O2, "o2")] {
        let out = common::run_opt(&format!("{name}_{tag}"), &ir, &cs, opt);
        let mut got = std::collections::HashMap::new();
        for line in out.lines() {
            let p: Vec<&str> = line.split(' ').collect();
            let (k, i) = (p[0].parse::<usize>().unwrap(), p[1].parse::<usize>().unwrap());
            got.insert((k, i), u128::from_str_radix(p[2], 16).unwrap());
        }
        let mut bad = Vec::new();
        for &(k, i, e) in &expected {
            let c = &cases[k];
            let g = got.get(&(k, i)).copied();
            let fs = match c.scalar {
                Some(Type::F32) => Some(VecShape::F32x4),
                Some(Type::F64) => Some(VecShape::F64x2),
                _ => c.fshape,
            };
            if g.is_none_or(|g| !same_lanes(e, g, fs)) {
                if bad.len() < 30 {
                    let [a, b, cc] = ins[i];
                    bad.push(format!(
                        "case {k} [{}] input {i}: a={a:032x} b={b:032x} c={cc:032x}\n   expected {e:032x}\n   got      {}",
                        c.body.replace('\n', ";"),
                        g.map_or("-".into(), |g| format!("{g:032x}"))
                    ));
                } else {
                    bad.push(String::new());
                }
            }
        }
        assert!(bad.is_empty(), "{name} ({tag}): {} mismatches\n{}", bad.len(), bad.join("\n"));
        eprintln!("{name} ({tag}): {} results matched", expected.len());
    }
}

#[test]
fn vec_lanes_splat_insert_extract() {
    require_cc!();
    run_cases("vec_lanes", &lane_cases());
}

#[test]
fn vec_unary_and_conversions() {
    require_cc!();
    run_cases("vec_unary", &unary_cases());
}

#[test]
fn vec_binary_and_shifts() {
    require_cc!();
    run_cases("vec_binary", &binary_cases());
}

#[test]
fn vec_compares() {
    require_cc!();
    run_cases("vec_compares", &compare_cases());
}

#[test]
fn vec_select() {
    require_cc!();
    run_cases("vec_select", &select_cases());
}

#[test]
fn vec_reductions() {
    require_cc!();
    run_cases("vec_reduce", &reduce_cases());
}

/// Tests of all 128 bits against zero (`ptest` on x86-64):
/// `_mm_testz_si128(a, b)`, `_mm_testc_si128(a, b)` and the zero test of a
/// vector as instcombine leaves them, as a value and as a branch, and
/// `simd_reduce_any`; on every pair of vectors that are zero, one bit at
/// either end of either lane, all ones or alternating bits.
#[test]
fn vec_zero_tests() {
    require_cc!();
    let lanes = "l0 = extractlane.i64x2 v, 0\n  l1 = extractlane.i64x2 v, 1\n  x = bor l0, l1";
    let mut cases = Vec::new();
    for pre in ["v = vband.i64x2 a, b", "n = vbnot.i64x2 a\n  v = vband.i64x2 n, b", "n = vbnot.i8x16 b\n  v = vband.i32x4 a, n", "v = vbxor.i8x16 a, b"] {
        for cc in ["eq", "ne"] {
            cases.push(scase(format!("{pre}\n  {lanes}\n  z = iconst.i64 0\n  r = icmp {cc} x, z"), Type::I8));
        }
        cases.push(scase(
            format!("{pre}\n  {lanes}\n  brif x, block1, block2\nblock1:\n  one = iconst.i64 1\n  return one\nblock2:\n  r = iconst.i64 2"),
            Type::I64,
        ));
    }
    for s in INT_SHAPES {
        let t = s.lane_ty();
        for cc in ["eq", "ne"] {
            cases.push(scase(format!("m = vreduce_umax.{s} a\n  z = iconst.{t} 0\n  r = icmp {cc} m, z"), Type::I8));
        }
    }
    let alt = 0x5555_5555_5555_5555_5555_5555_5555_5555u128;
    let vs = [0, 1, 1 << 63, 1 << 64, 1 << 127, u128::MAX, alt, !alt, !1, !(1 << 127), 0x80 << 56];
    let ins: Vec<[u128; 3]> = vs.iter().flat_map(|&a| vs.iter().map(move |&b| [a, b, !a])).collect();
    run_cases_with("vec_zero_tests", &cases, &ins);
}

#[test]
fn vec_shuffles() {
    require_cc!();
    run_cases("vec_shuffles", &shuffle_cases());
}

#[test]
fn vec_composite() {
    require_cc!();
    run_cases("vec_composite", &composite_cases());
}

/// Signaling NaNs in every lane position of min/max reductions (the
/// pairwise reduction order is observable only through them).
#[test]
fn vec_reduce_minmax_snan() {
    require_cc!();
    let snan32 = 0x7f80_0001u128;
    let one = 1.0f32.to_bits() as u128;
    let mut ins = Vec::new();
    for l in 0..4 {
        let mut v = 0u128;
        for k in 0..4 {
            let x = if k == l { snan32 } else { one + ((k as u128) << 20) };
            v |= x << (32 * k);
        }
        ins.push([v, v, v]);
    }
    let snan64 = 0x7ff0_0000_0000_0001u128;
    ins.push([snan64 | (2.0f64.to_bits() as u128) << 64; 3]);
    ins.push([(snan64 << 64) | 2.0f64.to_bits() as u128; 3]);
    let mut cases = Vec::new();
    for s in FLOAT_SHAPES {
        for op in ["fmin", "fmax"] {
            cases.push(scase(format!("r = vreduce_{op}.{s} a"), s.lane_ty()));
        }
    }
    run_cases_with("vec_reduce_snan", &cases, &ins);
}

/// Loops with vector accumulators (v128 block parameters, constants hoisted
/// to the preheader), vector values live across calls (v8-v15 keep only
/// their low halves), and enough simultaneously live vectors and vector
/// constants to force 16-byte spills and constant rematerialization.
#[test]
fn vec_loops_calls_pressure() {
    require_cc!();
    let mut cases = Vec::new();
    // dot-product style loop: acc += a * splat(i) ; shuffles and masks inside
    cases.push(vcase(
        "z = vconst 0, 0\n  zi = iconst.i64 0\n  jump block1(zi, z, a)\nblock1(i: i64, acc: v128, x: v128):\n  n = iconst.i64 7\n  cc = icmp ult i, n\n  brif cc, block2, block3\nblock2:\n  t = trunc.i32 i\n  s = splat.i32x4 t\n  m = vimul.i32x4 x, s\n  acc2 = viadd.i32x4 acc, m\n  k = vconst 0x0000000300000001, 0x0000000700000005\n  x1 = vbxor.i32x4 x, k\n  x2 = shuffle x1, b, [4, 5, 6, 7, 16, 17, 18, 19, 12, 13, 14, 15, 24, 25, 26, 27]\n  sh = iconst.i32 3\n  shs = splat.i32x4 sh\n  x3 = vushr.i32x4 x2, shs\n  x4 = viadd.i32x4 x3, c\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, acc2, x4)\nblock3:\n  r = vbxor.i32x4 acc, x",
        None,
    ));
    // float loop with a strictly ordered reduction per iteration
    cases.push(scase(
        "z = fconst.f32 0\n  zi = iconst.i64 0\n  jump block1(zi, z, a)\nblock1(i: i64, s: f32, x: v128):\n  n = iconst.i64 5\n  cc = icmp ult i, n\n  brif cc, block2, block3\nblock2:\n  h = fconst.f32 0x3f000000\n  hv = splat.f32x4 h\n  y = vfmul.f32x4 x, hv\n  y2 = vfadd.f32x4 y, b\n  y3 = vfmin.f32x4 y2, c\n  q = vreduce_fadd.f32x4 y3\n  s2 = fadd s, q\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, s2, y3)\nblock3:\n  r = fadd s, s",
        Type::F32,
    ));
    // vectors live across calls to a non-inlined vector function
    cases.push(vcase(
        "x = call @vhelp(a, b)\n  y = call @vhelp(x, c)\n  k = vconst 0x123456789abcdef0, 0x0fedcba987654321\n  z = call @vhelp(k, a)\n  p = viadd.i64x2 x, y\n  q = vbxor.i64x2 p, z\n  r = vbxor.i64x2 q, c",
        None,
    ));
    // many live vectors and many distinct vector constants
    let mut body = String::new();
    for k in 0..24 {
        body += &format!("  k{k} = vconst {:#x}, {:#x}\n", 0x0101_0101_0101_0101u64.wrapping_mul(k + 3) ^ (k << 40), 0x1234_5678u64.wrapping_mul(k + 1) << 8);
        body += &format!("  x{k} = viadd.i16x8 a, k{k}\n");
    }
    body += "  y0 = call @vhelp(a, b)\n";
    for k in 0..24 {
        body += &format!("  y{} = vbxor.i16x8 y{k}, x{k}\n  w{k} = vimul.i16x8 y{}, k{k}\n", k + 1, k + 1);
    }
    body += "  r0 = vbxor.i16x8 w0, w1\n";
    for k in 2..24 {
        body += &format!("  r{} = viadd.i16x8 r{}, w{k}\n", k - 1, k - 2);
    }
    body += "  r = vbxor.i16x8 r22, c";
    cases.push(vcase(body.trim_start().to_string(), None));
    // loop over a stack buffer: ld1r of a varying address, insert/extract
    cases.push(vcase(
        "p = stack_addr ss0\n  store b, p\n  zi = iconst.i64 0\n  jump block1(zi, a)\nblock1(i: i64, acc: v128):\n  n = iconst.i64 4\n  cc = icmp ult i, n\n  brif cc, block2, block3\nblock2:\n  two = iconst.i64 2\n  o = ishl i, two\n  q = iadd p, o\n  e = load.i32 q\n  s = splat.i32x4 e\n  acc2 = viadd.i32x4 acc, s\n  l = extractlane.i32x4 acc2, 3\n  acc3 = insertlane.i32x4 acc2, l, 0\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, acc3)\nblock3:\n  r = vbxor.i32x4 acc, c",
        None,
    ));
    // v128 accesses at unaligned stack offsets beyond the ldur range (the
    // address goes through x17 while the data register may be v17)
    cases.push(vcase(
        "p = stack_addr ss1\n  store a, p+264\n  store b, p+296\n  store c, p+520\n  x = load.v128 p+264\n  y = load.v128 p+296\n  z = load.v128 p+520\n  u = viadd.i64x2 x, y\n  r = vbxor.i64x2 u, z",
        None,
    ));
    run_cases_with_prelude(
        "vec_loops",
        &cases,
        &inputs(),
        "func @vhelp(v128, v128) -> v128 local noinline {\nblock0(a: v128, b: v128):\n  x = viadd.i8x16 a, b\n  y = shuffle x, a, [15, 14, 13, 12, 11, 10, 9, 8, 23, 22, 21, 20, 19, 18, 17, 16]\n  r = vbxor.i8x16 y, b\n  return r\n}\n",
    );
}

/// The IR semantics agree with the hardware (clang's `<arm_neon.h>`
/// intrinsics) on edge inputs: fminnm/fmaxnm signed zeros, saturating
/// NaN -> 0 conversions, rounding ties, table lookups and permutes. (Rust's
/// min/max also ignore signaling NaNs: the C side quiets operands first.)
#[test]
fn vec_vs_clang_neon() {
    if !common::aarch64() {
        return; // compares with NEON intrinsics
    }
    require_cc!();
    // (IR body computing r from a, b; C expression over a, b; float lanes)
    let cases: &[(&str, &str, u8)] = &[
        ("r = vfmin.f32x4 a, b", "vreinterpretq_u8_f32(vminnmq_f32(vminnmq_f32(fa, fa), vminnmq_f32(fb, fb)))", 4),
        ("r = vfmax.f64x2 a, b", "vreinterpretq_u8_f64(vmaxnmq_f64(vmaxnmq_f64(da, da), vmaxnmq_f64(db, db)))", 8),
        ("r = vftos_sat.i32x4 a", "vreinterpretq_u8_s32(vcvtq_s32_f32(fa))", 0),
        ("r = vftou_sat.i64x2 a", "vreinterpretq_u8_u64(vcvtq_u64_f64(da))", 0),
        ("r = vround.f32x4 a", "vreinterpretq_u8_f32(vrndaq_f32(fa))", 4),
        ("r = vnearest.f64x2 a", "vreinterpretq_u8_f64(vrndnq_f64(da))", 8),
        ("r = vfloor.f32x4 a", "vreinterpretq_u8_f32(vrndmq_f32(fa))", 4),
        ("r = vutof.f32x4 a", "vreinterpretq_u8_f32(vcvtq_f32_u32(vreinterpretq_u32_u8(a)))", 4),
        ("r = vsqrt.f64x2 a", "vreinterpretq_u8_f64(vsqrtq_f64(da))", 8),
        ("r = vfcopysign.f32x4 a, b", "vbslq_u8(vreinterpretq_u8_u32(vdupq_n_u32(0x7fffffff)), a, b)", 4),
        ("r = vfcmp.f64x2 ne a, b", "vmvnq_u8(vreinterpretq_u8_u64(vceqq_f64(da, db)))", 0),
        ("r = vicmp.i16x8 sle a, b", "vreinterpretq_u8_u16(vcleq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b)))", 0),
        ("r = vsmin.i64x2 a, b", "vreinterpretq_u8_s64(vbslq_s64(vcgtq_s64(vreinterpretq_s64_u8(b), vreinterpretq_s64_u8(a)), vreinterpretq_s64_u8(a), vreinterpretq_s64_u8(b)))", 0),
        ("r = vimul.i16x8 a, b", "vreinterpretq_u8_u16(vmulq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)))", 0),
        ("r = vpopcnt.i8x16 a", "vcntq_u8(a)", 0),
        ("r = shuffle a, b, [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23]", "vzip1q_u8(a, b)", 0),
        ("r = shuffle a, b, [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31]", "vreinterpretq_u8_u16(vuzp2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)))", 0),
        ("r = shuffle a, b, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]", "vextq_u8(a, b, 5)", 0),
        ("r = shuffle a, a, [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]", "vrev32q_u8(a)", 0),
        ("r = shuffle a, a, [9, 0, 15, 15, 3, 4, 12, 1, 0, 0, 8, 7, 6, 5, 2, 11]", "vqtbl1q_u8(a, (uint8x16_t){9, 0, 15, 15, 3, 4, 12, 1, 0, 0, 8, 7, 6, 5, 2, 11})", 0),
    ];
    let ins = inputs();
    let mut ir = String::new();
    let mut c = String::from("#include <arm_neon.h>\n#include <stdio.h>\n#include <string.h>\n#include <stdint.h>\n#include <math.h>\ntypedef uint8x16_t V;\n");
    for (k, (body, _, _)) in cases.iter().enumerate() {
        ir += &format!("func @n{k}(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  {body}\n  return r\n}}\n");
        c += &format!("V n{k}(V, V);\n");
    }
    c += &format!("static const uint8_t IN[{}][48] = {{\n", ins.len());
    for t in &ins {
        let bytes: Vec<String> = t.iter().flat_map(|x| x.to_le_bytes()).map(|b| b.to_string()).collect();
        c += &format!("  {{{}}},\n", bytes.join(","));
    }
    c += r#"};
static int same(V x, V y, int fl) {
  uint8_t p[16], q[16];
  vst1q_u8(p, x); vst1q_u8(q, y);
  if (!memcmp(p, q, 16)) return 1;
  if (fl == 4) { for (int i = 0; i < 16; i += 4) { float u, v; memcpy(&u, p + i, 4); memcpy(&v, q + i, 4); if (memcmp(p + i, q + i, 4) && !(isnan(u) && isnan(v))) return 0; } return 1; }
  if (fl == 8) { for (int i = 0; i < 16; i += 8) { double u, v; memcpy(&u, p + i, 8); memcpy(&v, q + i, 8); if (memcmp(p + i, q + i, 8) && !(isnan(u) && isnan(v))) return 0; } return 1; }
  return 0;
}
int main(void) {
  int bad = 0, n = 0;
  for (int i = 0; i < (int)(sizeof IN / sizeof IN[0]); i++) {
    V a = vld1q_u8(IN[i]), b = vld1q_u8(IN[i] + 16);
    float32x4_t fa = vreinterpretq_f32_u8(a), fb = vreinterpretq_f32_u8(b);
    float64x2_t da = vreinterpretq_f64_u8(a), db = vreinterpretq_f64_u8(b);
    (void)fa; (void)fb; (void)da; (void)db;
"#;
    for (k, (_, expr, fl)) in cases.iter().enumerate() {
        c += &format!("    n++; if (!same(n{k}(a, b), {expr}, {fl})) {{ bad++; printf(\"case {k} input %d differs\\n\", i); }}\n");
    }
    c += "  }\n  printf(\"checked %d bad %d\\n\", n, bad);\n  return 0;\n}\n";
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O2, "o2")] {
        let out = common::run_opt(&format!("vec_clang_{tag}"), &ir, &c, opt);
        assert!(out.trim_end().ends_with("bad 0"), "{tag}:\n{out}");
    }
}

/// A shift whose amounts are a constant `splat` of another shape shifts
/// every lane by its own amount: `splat.i32x4 0x80003` read as i16 lanes
/// is 3, 8, 3, 8, ..., not one constant (progen seed 9900604 on x86_64 at
/// O0: the shift-by-constant form took the scalar of the splat for the
/// amount of every lane). A splat that repeats at the lane width of the
/// shift (`splat.i32x4 0x50005`) is still one amount.
#[test]
fn shift_by_a_splat_of_another_shape() {
    require_cc!();
    let mut ir = String::new();
    let mut names = Vec::new();
    for (op, shape, sshape, sty, k) in [
        ("vishl", "i16x8", "i32x4", "i32", 0x0008_0003u64),
        ("vushr", "i16x8", "i32x4", "i32", 0x0008_0003),
        ("vsshr", "i16x8", "i32x4", "i32", 0x0008_0003),
        ("vishl", "i16x8", "i32x4", "i32", 0x0005_0005),
        ("vushr", "i16x8", "i64x2", "i64", 0x0001_0002_0003_0004),
        ("vishl", "i32x4", "i64x2", "i64", 0x0000_0009_0000_0001),
        ("vsshr", "i32x4", "i64x2", "i64", 0x0000_0009_0000_0001),
        ("vushr", "i32x4", "i16x8", "i16", 0x0003),
        ("vishl", "i64x2", "i32x4", "i32", 0x0000_0007),
        ("vushr", "i64x2", "i8x16", "i8", 0x01),
        ("vishl", "i8x16", "i16x8", "i16", 0x0301),
    ] {
        let n = format!("sh{}", names.len());
        ir += &format!(
            "func @{n}(i64) -> i64 export {{
block0(v0: i64):
  v1 = splat.i64x2 v0
  v2 = iconst.{sty} {k}
  v3 = splat.{sshape} v2
  v4 = {op}.{shape} v1, v3
  v5 = extractlane.i64x2 v4, 1
  return v5
}}
"
        );
        names.push(n);
    }
    let args = [0x0001_0001_0001_0001u64, 0x8000_8000_8000_8000, 0xf1d8_61d3_f1d8_61d3, 0x0123_4567_89ab_cdef];
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    for n in &names {
        c += &format!("uint64_t {n}(uint64_t);\n");
    }
    c += &format!("static volatile uint64_t tab[] = {{{}}};\n", args.map(|x| format!("{x}ull")).join(", "));
    c += "int main(void) {\n";
    for n in &names {
        c += &format!("  for (int i = 0; i < 4; i++) printf(\"{n} %d %llx\\n\", i, (unsigned long long){n}(tab[i]));\n");
    }
    c += "  return 0;\n}\n";
    let m = parse::parse_module(&ir).unwrap();
    for (lvl, opt) in [("0", forge::OptLevel::O0), ("2", forge::OptLevel::O2)] {
        let out = common::run_opt(&format!("splatshift{lvl}"), &ir, &c, opt);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), names.len() * args.len());
        // i16 lanes shifted left, right and right (signed) by 3, 8, 3, 8.
        assert_eq!(lines[0], "sh0 0 100000801000008");
        assert_eq!(lines[5], "sh1 1 80100000801000");
        assert_eq!(lines[9], "sh2 1 ff80f000ff80f000");
        assert_eq!(lines[2], "sh0 2 d8000e98d8000e98");
        for line in lines {
            let p: Vec<&str> = line.split(' ').collect();
            let a = args[p[1].parse::<usize>().unwrap()];
            let fid = m.decls.func_by_name(p[0]).unwrap();
            let want = run_outcome(&m, fid, &[Val::u64(a)], 100_000).result.unwrap()[0].as_u64();
            assert_eq!(u64::from_str_radix(p[2], 16).unwrap(), want, "O{lvl} {} of {a:x}", p[0]);
        }
    }
}

/// Raw AArch64 NEON `sli` / `sri` (vector and 64-bit scalar) emitted via
/// `__forge_a64_raw_*_Dnt_*`: verifies encoding, tied-operand register
/// allocation (including live inputs after the op and `dst == src`), and exact
/// bit-preservation/truncation semantics against a scalar C oracle.
#[test]
fn neon_shift_insert_raw() {
    if !common::aarch64() {
        return;
    }
    require_cc!();
    let enc = |left: bool, lane: u32, bytes: u64, amount: u32| -> u32 {
        let opcode = if left { 0b01010 } else { 0b01000 };
        let imm = if left { lane + amount } else { 2 * lane - amount };
        let scalar = lane == 64 && bytes == 8;
        let q = u32::from(bytes == 16 || scalar);
        0x2F00_0400 | (q << 30) | (u32::from(scalar) << 28) | (imm << 16) | (opcode << 11)
    };
    let mut ir = String::new();
    let mut c = String::from(
        "#include <arm_neon.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\ntypedef uint8x16_t V;\n",
    );
    // (left, lane_bits, bytes, amount)
    let cases: &[(bool, u32, u64, u32)] = &[
        (true, 8, 8, 0),
        (true, 8, 8, 1),
        (true, 8, 8, 4),
        (true, 8, 8, 7),
        (true, 8, 16, 0),
        (true, 8, 16, 1),
        (true, 8, 16, 3),
        (true, 8, 16, 7),
        (true, 16, 8, 0),
        (true, 16, 8, 1),
        (true, 16, 8, 9),
        (true, 16, 8, 15),
        (true, 16, 16, 0),
        (true, 16, 16, 1),
        (true, 16, 16, 5),
        (true, 16, 16, 15),
        (true, 32, 8, 0),
        (true, 32, 8, 1),
        (true, 32, 8, 17),
        (true, 32, 8, 31),
        (true, 32, 16, 0),
        (true, 32, 16, 1),
        (true, 32, 16, 13),
        (true, 32, 16, 31),
        (true, 64, 16, 0),
        (true, 64, 16, 1),
        (true, 64, 16, 37),
        (true, 64, 16, 63),
        (false, 8, 8, 1),
        (false, 8, 8, 4),
        (false, 8, 8, 8),
        (false, 8, 16, 1),
        (false, 8, 16, 5),
        (false, 8, 16, 8),
        (false, 16, 8, 1),
        (false, 16, 8, 16),
        (false, 16, 16, 1),
        (false, 16, 16, 9),
        (false, 16, 16, 16),
        (false, 32, 8, 1),
        (false, 32, 8, 32),
        (false, 32, 16, 1),
        (false, 32, 16, 19),
        (false, 32, 16, 32),
        (false, 64, 16, 1),
        (false, 64, 16, 41),
        (false, 64, 16, 64),
    ];
    let scalar_cases: &[(bool, u32)] = &[
        (true, 0),
        (true, 1),
        (true, 31),
        (true, 63),
        (false, 1),
        (false, 33),
        (false, 64),
    ];
    let mut decls = std::collections::BTreeSet::new();
    for &(left, lane, bytes, amount) in cases {
        let w = enc(left, lane, bytes, amount);
        let sym = format!("__forge_a64_raw_{w:08x}_Dnt_v128v128v128");
        if decls.insert(sym.clone()) {
            ir += &format!("decl @{sym}(v128, v128) -> v128 import\n");
        }
    }
    for &(left, amount) in scalar_cases {
        let w = enc(left, 64, 8, amount);
        let sym = format!("__forge_a64_raw_{w:08x}_Dnt_f64f64f64");
        if decls.insert(sym.clone()) {
            ir += &format!("decl @{sym}(f64, f64) -> f64 import\n");
        }
    }
    for (k, &(left, lane, bytes, amount)) in cases.iter().enumerate() {
        let w = enc(left, lane, bytes, amount);
        let sym = format!("__forge_a64_raw_{w:08x}_Dnt_v128v128v128");
        // Verify tied destination does not clobber live dst or src by xoring
        // with dst and src in a second helper function for case 0/5/10.
        ir += &format!(
            "func @v{k}(v128, v128) -> v128 export {{\nblock0(dst: v128, src: v128):\n  r = call @{sym}(src, dst)\n  return r\n}}\n"
        );
        c += &format!("V v{k}(V, V);\n");
    }
    // Live-operands + aliased-operands regalloc checks.
    let w_live = enc(true, 8, 16, 3);
    let sym_live = format!("__forge_a64_raw_{w_live:08x}_Dnt_v128v128v128");
    ir += &format!(
        "func @v_live(v128, v128) -> v128 export {{\nblock0(dst: v128, src: v128):\n  r = call @{sym_live}(src, dst)\n  t = vbxor.i8x16 r, dst\n  u = vbxor.i8x16 t, src\n  return u\n}}\n"
    );
    ir += &format!(
        "func @v_alias(v128) -> v128 export {{\nblock0(a: v128):\n  r = call @{sym_live}(a, a)\n  return r\n}}\n"
    );
    c += "V v_live(V, V);\nV v_alias(V);\n";
    for (k, &(left, amount)) in scalar_cases.iter().enumerate() {
        let w = enc(left, 64, 8, amount);
        let sym = format!("__forge_a64_raw_{w:08x}_Dnt_f64f64f64");
        ir += &format!(
            "func @s{k}(i64, i64) -> i64 export {{\nblock0(dst: i64, src: i64):\n  d = bitcast.f64 dst\n  s = bitcast.f64 src\n  r = call @{sym}(s, d)\n  o = bitcast.i64 r\n  return o\n}}\n"
        );
        c += &format!("uint64_t s{k}(uint64_t, uint64_t);\n");
    }
    c += r#"
static uint64_t ref_sli(uint64_t dst, uint64_t src, int w, int n) {
  uint64_t mask = (w == 64) ? ~0ull : ((1ull << w) - 1ull);
  uint64_t keep = (n == 0) ? 0ull : ((1ull << n) - 1ull);
  return ((dst & keep) | ((src << n) & mask)) & mask;
}
static uint64_t ref_sri(uint64_t dst, uint64_t src, int w, int n) {
  uint64_t mask = (w == 64) ? ~0ull : ((1ull << w) - 1ull);
  if (n == w) return dst & mask;
  uint64_t low = (1ull << (w - n)) - 1ull;
  uint64_t keep = (~low) & mask;
  return ((dst & keep) | ((src & mask) >> n)) & mask;
}
static void ref_vec(uint8_t out[16], const uint8_t dst[16], const uint8_t src[16], int left, int w, int bytes, int n) {
  memset(out, 0, 16);
  int step = w / 8;
  for (int off = 0; off < bytes; off += step) {
    uint64_t d = 0, s = 0;
    memcpy(&d, dst + off, step);
    memcpy(&s, src + off, step);
    uint64_t r = left ? ref_sli(d, s, w, n) : ref_sri(d, s, w, n);
    memcpy(out + off, &r, step);
  }
}
int main(void) {
  static const uint8_t A[3][16] = {
    {0xa5,0x5a,0xff,0x00,0x81,0x7e,0x13,0xec,0xde,0xad,0xbe,0xef,0x01,0x80,0xfe,0x7f},
    {0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xaa,0x55,0xcc,0x33,0xf0,0x0f,0x99,0x66},
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x12,0x34,0x56,0x78,0x9a,0xbc,0xde,0xf0},
  };
  static const uint8_t B[3][16] = {
    {0x3c,0xc3,0x96,0x69,0xff,0x00,0x80,0x01,0xfe,0x7f,0x55,0xaa,0xca,0xfe,0xba,0xbe},
    {0x12,0x34,0x56,0x78,0x9a,0xbc,0xde,0xf0,0x0f,0xf0,0x33,0xcc,0x55,0xaa,0x01,0x80},
    {0xff,0xfe,0xfd,0xfc,0xfb,0xfa,0xf9,0xf8,0x07,0x06,0x05,0x04,0x03,0x02,0x01,0x00},
  };
  int bad = 0, checked = 0;
  for (int i = 0; i < 3; i++) {
    V va = vld1q_u8(A[i]), vb = vld1q_u8(B[i]);
    uint8_t got[16], want[16];
"#;
    for (k, &(left, lane, bytes, amount)) in cases.iter().enumerate() {
        let l = i32::from(left);
        c += &format!(
            "    checked++; vst1q_u8(got, v{k}(va, vb)); ref_vec(want, A[i], B[i], {l}, {lane}, {bytes}, {amount}); if (memcmp(got, want, {bytes})) {{ bad++; printf(\"v{k} input %d differs\\n\", i); }}\n"
        );
    }
    c += r#"
    checked++;
    vst1q_u8(got, v_live(va, vb));
    ref_vec(want, A[i], B[i], 1, 8, 16, 3);
    for (int j = 0; j < 16; j++) want[j] ^= A[i][j] ^ B[i][j];
    if (memcmp(got, want, 16)) { bad++; printf("v_live input %d differs\n", i); }

    checked++;
    vst1q_u8(got, v_alias(va));
    ref_vec(want, A[i], A[i], 1, 8, 16, 3);
    if (memcmp(got, want, 16)) { bad++; printf("v_alias input %d differs\n", i); }

    uint64_t da, sb;
    memcpy(&da, A[i], 8);
    memcpy(&sb, B[i], 8);
"#;
    for (k, &(left, amount)) in scalar_cases.iter().enumerate() {
        let f = if left { "ref_sli" } else { "ref_sri" };
        c += &format!(
            "    checked++; if (s{k}(da, sb) != {f}(da, sb, 64, {amount})) {{ bad++; printf(\"s{k} input %d differs\\n\", i); }}\n"
        );
    }
    c += "  }\n  printf(\"checked %d bad %d\\n\", checked, bad);\n  return 0;\n}\n";
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O2, "o2")] {
        let out = common::run_opt(&format!("neon_shift_insert_{tag}"), &ir, &c, opt);
        assert!(out.trim_end().ends_with("bad 0"), "{tag}:\n{out}");
    }
}

/// AArch64 SHA-3 `xar` (`__forge_a64_xar_<imm6>`): verifies edge immediates,
/// both 64-bit lanes, live operands, and aliased operands at O0 and O2.
#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_crypto_xar() {
    if !std::arch::is_aarch64_feature_detected!("sha3") {
        return;
    }
    let imms: &[u8] = &[0, 1, 7, 32, 63];
    let mut ir = String::new();
    let mut c = String::from(
        "#include <arm_neon.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n\
         typedef uint64x2_t V;\n",
    );
    for &imm in imms {
        ir += &format!("decl @__forge_a64_xar_{imm}(v128, v128) -> v128 import\n");
        ir += &format!(
            "func @xar_{imm}(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  r = call @__forge_a64_xar_{imm}(a, b)\n  return r\n}}\n"
        );
        c += &format!("V xar_{imm}(V, V);\n");
    }
    ir += "func @xar_live(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  r = call @__forge_a64_xar_63(a, b)\n  t = vbxor.i64x2 r, a\n  u = vbxor.i64x2 t, b\n  return u\n}\n";
    ir += "func @xar_alias(v128) -> v128 export {\nblock0(a: v128):\n  r = call @__forge_a64_xar_7(a, a)\n  return r\n}\n";
    c += "V xar_live(V, V);\nV xar_alias(V);\n";
    c += r#"
static uint64_t ror64(uint64_t x, unsigned n) {
  return (n == 0) ? x : ((x >> n) | (x << (64 - n)));
}
int main(void) {
  static const uint64_t A[3][2] = {
    {0x0123456789abcdefULL, 0xfedcba9876543210ULL},
    {0x8000000000000001ULL, 0x0000000000000000ULL},
    {0xffffffffffffffffULL, 0xdeadbeefcafebabeULL},
  };
  static const uint64_t B[3][2] = {
    {0x5555555555555555ULL, 0xaaaaaaaaaaaaaaaaULL},
    {0x0000000000000001ULL, 0x8000000000000000ULL},
    {0x13579bdf2468ace0ULL, 0x9e3779b97f4a7c15ULL},
  };
  int bad = 0, checked = 0;
  for (int i = 0; i < 3; i++) {
    V va = vld1q_u64(A[i]), vb = vld1q_u64(B[i]);
    uint64_t got[2];
"#;
    for &imm in imms {
        c += &format!(
            "    checked++; vst1q_u64(got, xar_{imm}(va, vb));\n\
             if (got[0] != ror64(A[i][0] ^ B[i][0], {imm}) || got[1] != ror64(A[i][1] ^ B[i][1], {imm})) {{ bad++; printf(\"xar_{imm} %d\\n\", i); }}\n"
        );
    }
    c += r#"
    checked++;
    vst1q_u64(got, xar_live(va, vb));
    if (got[0] != (ror64(A[i][0] ^ B[i][0], 63) ^ A[i][0] ^ B[i][0]) ||
        got[1] != (ror64(A[i][1] ^ B[i][1], 63) ^ A[i][1] ^ B[i][1])) { bad++; printf("xar_live %d\n", i); }
    checked++;
    vst1q_u64(got, xar_alias(va));
    if (got[0] != 0 || got[1] != 0) { bad++; printf("xar_alias %d\n", i); }
  }
  printf("checked %d bad %d\n", checked, bad);
  return 0;
}
"#;
    for (opt, tag) in [(forge::OptLevel::O0, "o0"), (forge::OptLevel::O2, "o2")] {
        let out = common::run_opt(&format!("a64_crypto_xar_{tag}"), &ir, &c, opt);
        assert!(out.trim_end().ends_with("bad 0"), "{tag}:\n{out}");
    }
}

/// Exact bit patterns for float min/max reductions, including distinct
/// signaling/quiet NaN payloads, signed zeros and infinities. Unlike the
/// lane-wise tests above, these return raw scalar bits so payload quieting
/// and operand-order NaNs are compared exactly.
#[test]
fn vec_reduce_minmax_exact_bits() {
    require_cc!();
    let mut cases = Vec::new();
    for s in FLOAT_SHAPES {
        for op in ["fmin", "fmax"] {
            let body = if s.lane_ty() == Type::F32 {
                format!("q = vreduce_{op}.{s} a\n  bits = bitcast.i32 q\n  r = uext.i64 bits")
            } else {
                format!("q = vreduce_{op}.{s} a\n  r = bitcast.i64 q")
            };
            cases.push(Case { body, scalar: Some(Type::I64), fshape: None });
        }
    }
    let mut ins = inputs();
    // Pack four f32 lanes / two f64 lanes; every vector holds NaN/zero/inf
    // payloads that distinguish operand order and double-NaN quieting.
    let mut vectors: Vec<u128> = Vec::new();
    let f32v = |l: [u32; 4]| (l[0] as u128) | ((l[1] as u128) << 32) | ((l[2] as u128) << 64) | ((l[3] as u128) << 96);
    let f64v = |l: [u64; 2]| (l[0] as u128) | ((l[1] as u128) << 64);
    vectors.push(f32v([0x7fc0_1234, 0x7fc0_dead, 0x7f80_0001, 0xffc0_0001]));
    vectors.push(f32v([0x7f80_0001, 0x7fbf_abcd, 0xffbf_1234, 0x7fc0_5678]));
    vectors.push(f32v([0x7f80_0000, 0x0000_0000, 0x8000_0000, 0x3f80_0000]));
    vectors.push(f32v([0x8000_0000, 0x0000_0000, 0xffc0_1234, 0x7fc0_1234]));
    vectors.push(f32v([0x0000_0000, 0x8000_0000, 0x8000_0000, 0x0000_0000]));
    vectors.push(f64v([0x7ff8_0000_1234_5678, 0x7ff8_0000_dead_beef]));
    vectors.push(f64v([0x7ff0_0000_0000_0001, 0x7ff7_abcd_1234_5678]));
    vectors.push(f64v([0x7ff0_0000_0000_0000, 0x0000_0000_0000_0000]));
    vectors.push(f64v([0x8000_0000_0000_0000, 0x0000_0000_0000_0000]));
    vectors.push(f64v([0x7ff8_0000_0000_0000, 0x3ff0_0000_0000_0000]));
    let n = vectors.len();
    for k in 0..n {
        ins.push([vectors[k], vectors[(k + 1) % n], vectors[(k + 3) % n]]);
        ins.push([vectors[k], vectors[k], vectors[(k + 6) % n]]);
    }
    run_cases_with("vec_reduce_minmax_exact", &cases, &ins);
}
