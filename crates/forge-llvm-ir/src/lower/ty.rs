//! LLVM types as the lowerer sees them: scalars (legalized integers, pointers, floats,
//! 64- to 512-bit vectors, compare masks) and aggregates flattened to leaves.

use forge_ir::{Type as FType, VecShape};

use super::error::{LResult, ReasonKind, malformed, unsupported};
use crate::ast::{StructDef, Type};
use crate::layout::TypeLayouts;

/// Element of a vector. Pointers are `I64` lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Elem {
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
}

impl Elem {
    pub fn bits(self) -> u32 {
        match self {
            Elem::I8 => 8,
            Elem::I16 | Elem::F16 => 16,
            Elem::I32 | Elem::F32 => 32,
            Elem::I64 | Elem::F64 => 64,
        }
    }

    pub fn bytes(self) -> u32 {
        self.bits() / 8
    }

    pub fn is_float(self) -> bool {
        matches!(self, Elem::F16 | Elem::F32 | Elem::F64)
    }

    /// Forge type of one lane as `ExtractLane` gives it (`F16` lanes travel as `I16`).
    pub fn lane_ty(self) -> FType {
        match self {
            Elem::I8 => FType::I8,
            Elem::I16 | Elem::F16 => FType::I16,
            Elem::I32 => FType::I32,
            Elem::I64 => FType::I64,
            Elem::F32 => FType::F32,
            Elem::F64 => FType::F64,
        }
    }

    /// Forge type of the scalar the lane holds (`F16` for half lanes).
    pub fn scalar_ty(self) -> FType {
        match self {
            Elem::F16 => FType::F16,
            e => e.lane_ty(),
        }
    }

    /// Shape of a register of type `reg` with such lanes (half lanes use the
    /// 16-bit integer shape).
    pub fn shape(self, reg: FType) -> VecShape {
        VecShape::with_lane(self.lane_ty(), reg.bits()).expect("vector registers have a shape for every lane")
    }

    /// The integer element of `bits` bits.
    pub fn int(bits: u32) -> Elem {
        match bits {
            8 => Elem::I8,
            16 => Elem::I16,
            32 => Elem::I32,
            _ => Elem::I64,
        }
    }

    /// The scalar kind of one element.
    pub fn sc(self) -> Sc {
        match self {
            Elem::I8 => Sc::Int(8),
            Elem::I16 => Sc::Int(16),
            Elem::I32 => Sc::Int(32),
            Elem::I64 => Sc::Int(64),
            Elem::F16 => Sc::Half,
            Elem::F32 => Sc::Float,
            Elem::F64 => Sc::Double,
        }
    }
}

/// A first-class non-aggregate LLVM value type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sc {
    /// `iN`, held zero-extended in the next legal Forge integer (`i1` in `i8` as 0/1).
    Int(u32),
    Ptr,
    Half,
    Float,
    Double,
    Quad,
    /// A vector of 8 to 512 bits, a power of two, or of three lanes of 32
    /// bits. Those narrower than a `v128` live in its low bits, the rest
    /// holding anything.
    Vec { elem: Elem, lanes: u32 },
    /// `<N x i1>`, the result of a compare.
    Mask { lanes: u32 },
}

/// The register that holds a vector of `bits` bits.
pub fn vec_reg(bits: u32) -> FType {
    match bits {
        0..=128 => FType::V128,
        129..=256 => FType::V256,
        _ => FType::V512,
    }
}

/// The legal Forge integer holding an `iN`.
pub fn int_container(bits: u32) -> FType {
    match bits {
        0..=8 => FType::I8,
        9..=16 => FType::I16,
        17..=32 => FType::I32,
        33..=64 => FType::I64,
        _ => FType::I128,
    }
}

impl Sc {
    /// Forge type of a value of this kind.
    pub fn ty(self) -> FType {
        match self {
            Sc::Int(bits) => int_container(bits),
            Sc::Ptr => FType::I64,
            Sc::Half => FType::F16,
            Sc::Float => FType::F32,
            Sc::Double => FType::F64,
            Sc::Quad => FType::F128,
            Sc::Vec { elem, lanes } => vec_reg(elem.bits() * lanes),
            // The integer with one bit per lane.
            Sc::Mask { lanes } => int_container(lanes),
        }
    }

    /// Bytes a load or store of this type touches (LLVM store size).
    pub fn store_bytes(self) -> u32 {
        match self {
            Sc::Int(bits) => bits.div_ceil(8),
            Sc::Ptr => 8,
            Sc::Half => 2,
            Sc::Float => 4,
            Sc::Double => 8,
            Sc::Quad => 16,
            Sc::Vec { elem, lanes } => elem.bytes() * lanes,
            Sc::Mask { lanes } => lanes.div_ceil(8),
        }
    }

    /// An integer whose width is not a Forge type (`i1`, `i24`, `i48`, ...).
    pub fn is_odd_int(self) -> bool {
        matches!(self, Sc::Int(bits) if int_container(bits).bits() != bits)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Sc::Half | Sc::Float | Sc::Double | Sc::Quad)
    }

    /// Total bits of a vector.
    pub fn vec_bits(self) -> Option<u32> {
        match self {
            Sc::Vec { elem, lanes } => Some(elem.bits() * lanes),
            _ => None,
        }
    }
}

/// Bits of the pieces a vector of more than that many bits is held in.
pub(super) const BIG_PIECE_BITS: u32 = 512;

/// The lanes of a vector of 1024 to 4096 bits, a power of two: see [`super::big`].
pub(super) fn big_vec(ty: &Type<'_>) -> Option<(Elem, u32)> {
    let Type::Vector { count, scalable: false, elem } = ty else { return None };
    let e = match elem.as_ref() {
        Type::Int(8) => Elem::I8,
        Type::Int(16) => Elem::I16,
        Type::Int(32) => Elem::I32,
        Type::Int(64) | Type::Ptr(0) => Elem::I64,
        Type::Float => Elem::F32,
        Type::Double => Elem::F64,
        _ => return None,
    };
    let bits = u64::from(*count) * u64::from(e.bits());
    matches!(bits, 1024 | 2048 | 4096).then_some((e, *count))
}

/// A fixed vector of full i128 lanes. Ordinary SIMD instructions have
/// no such shape. Keep each lane as a scalar until a narrowing operation.
pub(super) fn i128_lanes(ty: &Type<'_>) -> Option<u32> {
    match ty {
        Type::Vector { count: n @ (1 | 2 | 4 | 8 | 16 | 32), elem, scalable: false } if **elem == Type::Int(128) => Some(*n),
        _ => None,
    }
}

/// Classifies a scalar LLVM type. `Ok(None)` for aggregates: structs, arrays
/// and the vectors held in pieces like one ([`big_vec`]).
pub fn sc_of(ty: &Type<'_>) -> LResult<Option<Sc>> {
    Ok(Some(match ty {
        Type::Int(bits) => {
            if *bits == 0 || *bits > 128 {
                return unsupported(ReasonKind::Type, format!("i{bits}"));
            }
            Sc::Int(*bits)
        }
        Type::Ptr(0) => Sc::Ptr,
        Type::Ptr(n) => return unsupported(ReasonKind::Type, format!("ptr addrspace({n})")),
        Type::Half => Sc::Half,
        Type::Float => Sc::Float,
        Type::Double => Sc::Double,
        Type::BFloat => return unsupported(ReasonKind::FloatFormat, "bfloat"),
        Type::X86Fp80 => return unsupported(ReasonKind::FloatFormat, "x86_fp80"),
        Type::Fp128 => Sc::Quad,
        Type::PpcFp128 => return unsupported(ReasonKind::FloatFormat, "ppc_fp128"),
        Type::Vector { .. } if i128_lanes(ty).is_some() => return Ok(None),
        Type::Vector { scalable: true, .. } => return unsupported(ReasonKind::Type, "scalable vector"),
        Type::Vector { count, elem, .. } => {
            let e = match elem.as_ref() {
                Type::Int(1) => {
                    if *count == 0 || *count > 64 {
                        return unsupported(ReasonKind::VectorMask, format!("<{count} x i1>"));
                    }
                    return Ok(Some(Sc::Mask { lanes: *count }));
                }
                Type::Int(8) => Elem::I8,
                Type::Int(16) => Elem::I16,
                Type::Int(32) => Elem::I32,
                Type::Int(64) => Elem::I64,
                Type::Ptr(0) => Elem::I64,
                Type::Half => Elem::F16,
                Type::Float => Elem::F32,
                Type::Double => Elem::F64,
                other => return unsupported(ReasonKind::WideVector, format!("vector of {other:?}")),
            };
            let bits = u64::from(*count) * u64::from(e.bits());
            match bits {
                // `<1 x i8>`: how Zig writes the value of a byte to `@splat`.
                8 | 16 | 32 | 64 | 128 | 256 | 512 => Sc::Vec { elem: e, lanes: *count },
                // Three lanes in a register of four.
                96 if *count == 3 => Sc::Vec { elem: e, lanes: 3 },
                _ if big_vec(ty).is_some() => return Ok(None),
                b => return unsupported(ReasonKind::WideVector, format!("<{count} x {e:?}> ({b} bits)")),
            }
        }
        Type::Array(..) | Type::Struct { .. } | Type::NamedStruct(_) => return Ok(None),
        Type::Void => return malformed("value of type void"),
        Type::Label | Type::Token | Type::Metadata | Type::Func { .. } => {
            return unsupported(ReasonKind::Type, format!("value of type {ty:?}"));
        }
    }))
}

/// Classifies a type that must be scalar.
pub fn scalar_of(ty: &Type<'_>) -> LResult<Sc> {
    match sc_of(ty)? {
        Some(sc) => Ok(sc),
        None if big_vec(ty).is_some() => unsupported(ReasonKind::WideVector, "operation on a vector of more than 512 bits"),
        None => malformed(format!("expected a scalar type, found {ty:?}")),
    }
}

/// The fields of a struct type (literal or named) and whether it is packed.
pub fn struct_fields<'t, 'a>(
    ty: &'t Type<'a>,
    named: &'t rustc_hash::FxHashMap<&'a str, StructDef<'a>>,
) -> LResult<Option<(bool, &'t [Type<'a>])>> {
    match ty {
        Type::Struct { packed, fields } => Ok(Some((*packed, fields))),
        Type::NamedStruct(name) => match named.get(name) {
            Some(StructDef::Body { packed, fields }) => Ok(Some((*packed, fields))),
            Some(StructDef::Opaque) => unsupported(ReasonKind::Type, format!("value of opaque type %{name}")),
            None => malformed(format!("unknown type %{name}")),
        },
        _ => Ok(None),
    }
}

/// Element types of an aggregate in order: the fields of a struct or `len` copies of an
/// array element.
pub fn aggregate_children<'t, 'a>(
    ty: &'t Type<'a>,
    named: &'t rustc_hash::FxHashMap<&'a str, StructDef<'a>>,
) -> LResult<Vec<&'t Type<'a>>> {
    if let Some((_, fields)) = struct_fields(ty, named)? {
        return Ok(fields.iter().collect());
    }
    match ty {
        Type::Array(len, elem) => {
            if *len > MAX_LEAVES as u64 {
                return unsupported(ReasonKind::Type, format!("SSA array of {len} elements"));
            }
            Ok((0..*len).map(|_| elem.as_ref()).collect())
        }
        _ => malformed(format!("{ty:?} is not an aggregate")),
    }
}

/// Upper bound on the scalars of one SSA aggregate value.
pub const MAX_LEAVES: usize = 256;

/// Byte offsets of the children of an aggregate (struct fields or array elements).
pub fn child_offsets(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'_>, n: usize) -> LResult<Vec<u64>> {
    let named = layouts_named(layouts);
    if let Some((packed, fields)) = struct_fields(ty, named)? {
        let layout = match ty {
            Type::NamedStruct(name) => layouts.named_struct_layout(name).map_err(lerr)?.clone(),
            _ => layouts.struct_layout(packed, fields).map_err(lerr)?,
        };
        return Ok(layout.field_offsets);
    }
    match ty {
        Type::Array(_, elem) => {
            let stride = layouts.size_of(elem).map_err(lerr)?;
            Ok((0..n as u64).map(|i| i * stride).collect())
        }
        _ => malformed(format!("{ty:?} is not an aggregate")),
    }
}

fn layouts_named<'m, 'a>(layouts: &TypeLayouts<'m, 'a>) -> &'m rustc_hash::FxHashMap<&'a str, StructDef<'a>> {
    layouts.named_types()
}

/// Flattens a type into `(scalar, byte offset)` leaves in memory order.
pub fn leaves(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'_>) -> LResult<Vec<(Sc, u64)>> {
    let mut out = Vec::new();
    leaves_into(layouts, ty, 0, &mut out, 0)?;
    Ok(out)
}

fn leaves_into(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'_>, base: u64, out: &mut Vec<(Sc, u64)>, depth: usize) -> LResult<()> {
    if depth > 64 {
        return unsupported(ReasonKind::Type, "aggregate nesting too deep");
    }
    if let Some(sc) = sc_of(ty)? {
        out.push((sc, base));
        if out.len() > MAX_LEAVES {
            return unsupported(ReasonKind::Type, "aggregate value with too many scalars");
        }
        return Ok(());
    }
    if let Some(n) = i128_lanes(ty) {
        if out.len() + n as usize > MAX_LEAVES {
            return unsupported(ReasonKind::Type, "aggregate value with too many scalars");
        }
        out.extend((0..u64::from(n)).map(|i| (Sc::Int(128), base + i * 16)));
        return Ok(());
    }
    if let Some((elem, lanes)) = big_vec(ty) {
        let piece = Sc::Vec { elem, lanes: BIG_PIECE_BITS / elem.bits() };
        out.extend((0..u64::from(lanes * elem.bits() / BIG_PIECE_BITS)).map(|i| (piece, base + i * u64::from(BIG_PIECE_BITS / 8))));
        return Ok(());
    }
    let named = layouts_named(layouts);
    let children = aggregate_children(ty, named)?;
    let offsets = child_offsets(layouts, ty, children.len())?;
    for (child, off) in children.into_iter().zip(offsets) {
        leaves_into(layouts, child, base + off, out, depth + 1)?;
    }
    Ok(())
}

/// Number of scalar leaves of a type (1 for a scalar).
pub fn leaf_count(layouts: &mut TypeLayouts<'_, '_>, ty: &Type<'_>) -> LResult<usize> {
    Ok(leaves(layouts, ty)?.len())
}

/// Converts a layout error into a lowering error.
pub fn lerr(e: crate::layout::LayoutError) -> super::error::LowerError {
    super::error::LowerError::unsupported(ReasonKind::Type, e.to_string())
}
