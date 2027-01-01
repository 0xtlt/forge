//! LLVM `target datalayout` parser and type layout / constant GEP offset engine.

use std::fmt;

use rustc_hash::FxHashMap;

use crate::ast::{GlobalRef, LocalRef, StructDef, Type};

const MAX_LAYOUT_DEPTH: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endianness {
    Little,
    Big,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mangling {
    Elf,
    Mips,
    MachO,
    WindowsCoffX86,
    WindowsCoff,
    Xcoff,
    Goff,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointerSpec {
    pub addrspace: u32,
    pub size_bits: u32,
    pub abi_align_bits: u32,
    pub pref_align_bits: u32,
    pub index_bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignSpec {
    pub size_bits: u32,
    pub abi_align_bits: u32,
    pub pref_align_bits: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    InvalidDataLayout(String),
    UnsizedType(String),
    OpaqueType(String),
    UnknownNamedType(String),
    FieldOutOfBounds { index: usize, count: usize },
    InvalidGepIndex(String),
    RecursiveType,
    Overflow,
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDataLayout(s) => write!(f, "invalid target datalayout: {s}"),
            Self::UnsizedType(t) => write!(f, "type has no static size: {t}"),
            Self::OpaqueType(n) => write!(f, "cannot compute layout of opaque struct `%{n}`"),
            Self::UnknownNamedType(n) => write!(f, "unknown named struct type `%{n}`"),
            Self::FieldOutOfBounds { index, count } => {
                write!(f, "struct field index {index} out of bounds (len {count})")
            }
            Self::InvalidGepIndex(msg) => write!(f, "invalid GEP index: {msg}"),
            Self::RecursiveType => write!(f, "recursive struct type exceeds layout depth"),
            Self::Overflow => write!(f, "layout size or offset overflow"),
        }
    }
}

impl std::error::Error for LayoutError {}

/// Parsed LLVM `target datalayout` specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataLayout {
    pub endianness: Endianness,
    pub mangling: Option<Mangling>,
    pub stack_align_bits: Option<u32>,
    pub native_int_widths: Vec<u32>,
    pub pointers: Vec<PointerSpec>,
    pub int_aligns: Vec<AlignSpec>,
    pub float_aligns: Vec<AlignSpec>,
    pub vector_aligns: Vec<AlignSpec>,
    pub aggregate_abi_align_bits: u32,
    pub aggregate_pref_align_bits: u32,
}

impl Default for DataLayout {
    /// LLVM LangRef default data layout specification, except endianness: LangRef defaults to
    /// big-endian (`E`), but every Forge target is little-endian and Clang always spells out
    /// `e` or `E`, so a missing or partial datalayout string is read as little-endian.
    fn default() -> Self {
        Self {
            endianness: Endianness::Little,
            mangling: None,
            stack_align_bits: None,
            native_int_widths: Vec::new(),
            pointers: vec![PointerSpec {
                addrspace: 0,
                size_bits: 64,
                abi_align_bits: 64,
                pref_align_bits: 64,
                index_bits: 64,
            }],
            int_aligns: vec![
                AlignSpec {
                    size_bits: 1,
                    abi_align_bits: 8,
                    pref_align_bits: 8,
                },
                AlignSpec {
                    size_bits: 8,
                    abi_align_bits: 8,
                    pref_align_bits: 8,
                },
                AlignSpec {
                    size_bits: 16,
                    abi_align_bits: 16,
                    pref_align_bits: 16,
                },
                AlignSpec {
                    size_bits: 32,
                    abi_align_bits: 32,
                    pref_align_bits: 32,
                },
                AlignSpec {
                    size_bits: 64,
                    abi_align_bits: 32,
                    pref_align_bits: 64,
                },
            ],
            float_aligns: vec![
                AlignSpec {
                    size_bits: 16,
                    abi_align_bits: 16,
                    pref_align_bits: 16,
                },
                AlignSpec {
                    size_bits: 32,
                    abi_align_bits: 32,
                    pref_align_bits: 32,
                },
                AlignSpec {
                    size_bits: 64,
                    abi_align_bits: 64,
                    pref_align_bits: 64,
                },
                AlignSpec {
                    size_bits: 80,
                    abi_align_bits: 128,
                    pref_align_bits: 128,
                },
                AlignSpec {
                    size_bits: 128,
                    abi_align_bits: 128,
                    pref_align_bits: 128,
                },
            ],
            vector_aligns: vec![
                AlignSpec {
                    size_bits: 64,
                    abi_align_bits: 64,
                    pref_align_bits: 64,
                },
                AlignSpec {
                    size_bits: 128,
                    abi_align_bits: 128,
                    pref_align_bits: 128,
                },
            ],
            aggregate_abi_align_bits: 0,
            aggregate_pref_align_bits: 64,
        }
    }
}

impl DataLayout {
    /// Parse an LLVM `target datalayout` string (e.g.
    /// `"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"`).
    pub fn parse(spec: &str) -> Result<Self, LayoutError> {
        let mut dl = Self::default();
        if spec.is_empty() {
            return Ok(dl);
        }

        for part in spec.split('-') {
            if part.is_empty() {
                continue;
            }
            let bytes = part.as_bytes();
            match bytes[0] {
                b'e' if part.len() == 1 => dl.endianness = Endianness::Little,
                b'E' if part.len() == 1 => dl.endianness = Endianness::Big,
                b'm' => {
                    let rest = part
                        .strip_prefix("m:")
                        .ok_or_else(|| LayoutError::InvalidDataLayout(part.to_string()))?;
                    dl.mangling = Some(match rest {
                        "e" => Mangling::Elf,
                        "m" => Mangling::Mips,
                        "o" => Mangling::MachO,
                        "w" => Mangling::WindowsCoffX86,
                        "x" => Mangling::WindowsCoff,
                        "a" => Mangling::Xcoff,
                        "l" => Mangling::Goff,
                        _ => return Err(LayoutError::InvalidDataLayout(part.to_string())),
                    });
                }
                b'p' => {
                    let fields: Vec<&str> = part[1..].split(':').collect();
                    if fields.len() < 3 {
                        return Err(LayoutError::InvalidDataLayout(part.to_string()));
                    }
                    let addrspace = if fields[0].is_empty() {
                        0
                    } else {
                        parse_u32(fields[0], part)?
                    };
                    let size_bits = parse_u32(fields[1], part)?;
                    let abi_align_bits = parse_u32(fields[2], part)?;
                    let pref_align_bits = if fields.len() >= 4 && !fields[3].is_empty() {
                        parse_u32(fields[3], part)?
                    } else {
                        abi_align_bits
                    };
                    let index_bits = if fields.len() >= 5 && !fields[4].is_empty() {
                        parse_u32(fields[4], part)?
                    } else {
                        size_bits
                    };
                    let entry = PointerSpec {
                        addrspace,
                        size_bits,
                        abi_align_bits,
                        pref_align_bits,
                        index_bits,
                    };
                    if let Some(existing) = dl.pointers.iter_mut().find(|p| p.addrspace == addrspace) {
                        *existing = entry;
                    } else {
                        dl.pointers.push(entry);
                    }
                }
                b'i' => {
                    let entry = parse_align_spec(&part[1..], part)?;
                    upsert_align(&mut dl.int_aligns, entry);
                }
                b'f' => {
                    let entry = parse_align_spec(&part[1..], part)?;
                    upsert_align(&mut dl.float_aligns, entry);
                }
                b'v' => {
                    let entry = parse_align_spec(&part[1..], part)?;
                    upsert_align(&mut dl.vector_aligns, entry);
                }
                b'a' => {
                    let rest = part
                        .strip_prefix("a:")
                        .ok_or_else(|| LayoutError::InvalidDataLayout(part.to_string()))?;
                    let fields: Vec<&str> = rest.split(':').collect();
                    if fields.is_empty() {
                        return Err(LayoutError::InvalidDataLayout(part.to_string()));
                    }
                    dl.aggregate_abi_align_bits = parse_u32(fields[0], part)?;
                    dl.aggregate_pref_align_bits = if fields.len() >= 2 {
                        parse_u32(fields[1], part)?
                    } else {
                        dl.aggregate_abi_align_bits
                    };
                }
                b'S' => {
                    dl.stack_align_bits = Some(parse_u32(&part[1..], part)?);
                }
                b'n' => {
                    if !part.starts_with("ni:") {
                        dl.native_int_widths.clear();
                        for w in part[1..].split(':') {
                            if !w.is_empty() {
                                dl.native_int_widths.push(parse_u32(w, part)?);
                            }
                        }
                    }
                }
                // Function pointer alignment (`Fi32`, `Fn32`), program/alloca/globals addrspace (`P`, `A`, `G`),
                // non-integral pointers (`ni:...`), and unknown future specifiers are tolerated.
                b'F' | b'P' | b'A' | b'G' => {}
                _ => {}
            }
        }

        dl.int_aligns.sort_by_key(|s| s.size_bits);
        dl.float_aligns.sort_by_key(|s| s.size_bits);
        dl.vector_aligns.sort_by_key(|s| s.size_bits);
        Ok(dl)
    }

    /// Pointer specification for an address space (falling back to address space 0).
    pub fn pointer_spec(&self, addrspace: u32) -> PointerSpec {
        self.pointers
            .iter()
            .copied()
            .find(|p| p.addrspace == addrspace)
            .or_else(|| self.pointers.iter().copied().find(|p| p.addrspace == 0))
            .unwrap_or(PointerSpec {
                addrspace,
                size_bits: 64,
                abi_align_bits: 64,
                pref_align_bits: 64,
                index_bits: 64,
            })
    }

    pub fn pointer_size_bytes(&self, addrspace: u32) -> u64 {
        u64::from(self.pointer_spec(addrspace).size_bits).div_ceil(8)
    }

    pub fn pointer_abi_align_bytes(&self, addrspace: u32) -> u64 {
        bits_to_align_bytes(self.pointer_spec(addrspace).abi_align_bits)
    }

    fn int_abi_align_bytes(&self, bits: u32) -> u64 {
        // LLVM DataLayout: smallest specified entry with size >= bits, else largest entry.
        for spec in &self.int_aligns {
            if spec.size_bits >= bits {
                return bits_to_align_bytes(spec.abi_align_bits);
            }
        }
        self.int_aligns
            .last()
            .map_or(1, |s| bits_to_align_bytes(s.abi_align_bits))
    }

    fn float_abi_align_bytes(&self, bits: u32) -> u64 {
        for spec in &self.float_aligns {
            if spec.size_bits >= bits {
                return bits_to_align_bytes(spec.abi_align_bits);
            }
        }
        self.float_aligns
            .last()
            .map_or(1, |s| bits_to_align_bytes(s.abi_align_bits))
    }

    fn vector_abi_align_bytes(&self, total_bits: u64) -> u64 {
        if let Ok(bits_u32) = u32::try_from(total_bits)
            && let Some(spec) = self.vector_aligns.iter().find(|s| s.size_bits == bits_u32)
        {
            return bits_to_align_bytes(spec.abi_align_bits);
        }
        let store_bytes = total_bits.div_ceil(8).max(1);
        store_bytes.checked_next_power_of_two().unwrap_or(store_bytes)
    }

    /// ABI alignment of `ty` in bytes.
    ///
    /// One-shot query: it lays out every named struct it meets once, then discards that work.
    /// For many queries over one module, keep a [`TypeLayouts`] instead.
    pub fn abi_align_of<'a>(
        &self,
        ty: &Type<'_>,
        named_types: &FxHashMap<&'a str, StructDef<'a>>,
    ) -> Result<u64, LayoutError> {
        TypeLayouts::new(self, named_types).abi_align_of(ty)
    }

    /// Store size of `ty` in bytes (without trailing padding for scalars such as `i24` or `x86_fp80`).
    pub fn store_size_of<'a>(
        &self,
        ty: &Type<'_>,
        named_types: &FxHashMap<&'a str, StructDef<'a>>,
    ) -> Result<u64, LayoutError> {
        TypeLayouts::new(self, named_types).store_size_of(ty)
    }

    /// Allocation size (`type_alloc_size` / C `sizeof`) of `ty` in bytes, including trailing padding.
    pub fn size_of<'a>(
        &self,
        ty: &Type<'_>,
        named_types: &FxHashMap<&'a str, StructDef<'a>>,
    ) -> Result<u64, LayoutError> {
        TypeLayouts::new(self, named_types).size_of(ty)
    }

    /// Byte offset of `field_index` inside a struct (`packed` vs normal alignment).
    pub fn struct_field_offset<'a>(
        &self,
        packed: bool,
        fields: &[Type<'_>],
        field_index: usize,
        named_types: &FxHashMap<&'a str, StructDef<'a>>,
    ) -> Result<u64, LayoutError> {
        TypeLayouts::new(self, named_types).struct_field_offset(packed, fields, field_index)
    }

    /// Exact signed byte offset of a `getelementptr` with constant indices.
    /// See [`TypeLayouts::gep_const_offset`] for index and overflow semantics.
    pub fn gep_const_offset<'a>(
        &self,
        base_ty: &Type<'_>,
        indices: &[i64],
        named_types: &FxHashMap<&'a str, StructDef<'a>>,
    ) -> Result<i64, LayoutError> {
        TypeLayouts::new(self, named_types).gep_const_offset(base_ty, indices)
    }

    fn scalar_bits(&self, ty: &Type<'_>) -> Result<u64, LayoutError> {
        match ty {
            Type::Int(bits) => Ok(u64::from(*bits)),
            Type::Half | Type::BFloat => Ok(16),
            Type::Float => Ok(32),
            Type::Double => Ok(64),
            Type::X86Fp80 => Ok(80),
            Type::Fp128 | Type::PpcFp128 => Ok(128),
            Type::Ptr(aspace) => Ok(u64::from(self.pointer_spec(*aspace).size_bits)),
            other => Err(LayoutError::UnsizedType(format!("{other:?}"))),
        }
    }
}

/// Computed layout of a struct body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructLayout {
    /// Allocation size in bytes, including tail padding.
    pub size: u64,
    /// ABI alignment in bytes.
    pub align: u64,
    /// Byte offset of each field.
    pub field_offsets: Vec<u64>,
}

/// Layout queries over one module's named types that lay out each named struct only once.
///
/// Named structs form a DAG (`%A = { %B, %B }`, `%B = { %C, %C }`, ...). Without a cache a query
/// re-walks every path through it, which is exponential in nesting depth, and every GEP over
/// the same struct recomputes its field offsets. Keep one `TypeLayouts` alive for a whole
/// module (globals, allocas, every constant GEP) to pay for each named struct once.
#[derive(Debug)]
pub struct TypeLayouts<'m, 'a> {
    dl: &'m DataLayout,
    named_types: &'m FxHashMap<&'a str, StructDef<'a>>,
    /// Named struct layouts; `None` while one is being computed, to catch recursive types.
    named: FxHashMap<&'a str, Option<StructLayout>>,
    /// What stands for the address of each block an `indirectbr` may go to:
    /// see [`crate::lower::LowerOptions::indirect_branches`]. Constant
    /// folding reads it next to the layouts.
    pub(crate) block_numbers: FxHashMap<(GlobalRef<'a>, LocalRef<'a>), u64>,
}

impl<'m, 'a> TypeLayouts<'m, 'a> {
    pub fn new(dl: &'m DataLayout, named_types: &'m FxHashMap<&'a str, StructDef<'a>>) -> Self {
        Self {
            dl,
            named_types,
            named: FxHashMap::default(),
            block_numbers: FxHashMap::default(),
        }
    }

    pub fn data_layout(&self) -> &'m DataLayout {
        self.dl
    }

    /// The module's named struct definitions these layouts read.
    pub fn named_types(&self) -> &'m FxHashMap<&'a str, StructDef<'a>> {
        self.named_types
    }

    /// ABI alignment of `ty` in bytes.
    pub fn abi_align_of(&mut self, ty: &Type<'_>) -> Result<u64, LayoutError> {
        Ok(self.store_and_align(ty, 0)?.1)
    }

    /// Store size of `ty` in bytes (without trailing padding for scalars such as `i24` or `x86_fp80`).
    pub fn store_size_of(&mut self, ty: &Type<'_>) -> Result<u64, LayoutError> {
        Ok(self.store_and_align(ty, 0)?.0)
    }

    /// Allocation size (`type_alloc_size` / C `sizeof`) of `ty` in bytes, including trailing padding.
    pub fn size_of(&mut self, ty: &Type<'_>) -> Result<u64, LayoutError> {
        let (store, align) = self.store_and_align(ty, 0)?;
        align_up(store, align)
    }

    /// Layout of the named struct `%name` (cached).
    pub fn named_struct_layout(&mut self, name: &str) -> Result<&StructLayout, LayoutError> {
        self.named_layout(name, 0)
    }

    /// Layout of a literal struct body (not cached: literal structs are not shared).
    pub fn struct_layout(&mut self, packed: bool, fields: &[Type<'_>]) -> Result<StructLayout, LayoutError> {
        self.struct_layout_inner(packed, fields, 0)
    }

    /// Byte offset of `field_index` inside a struct (`packed` vs normal alignment).
    pub fn struct_field_offset(
        &mut self,
        packed: bool,
        fields: &[Type<'_>],
        field_index: usize,
    ) -> Result<u64, LayoutError> {
        if field_index >= fields.len() {
            return Err(LayoutError::FieldOutOfBounds {
                index: field_index,
                count: fields.len(),
            });
        }
        let layout = self.struct_layout_inner(packed, &fields[..=field_index], 0)?;
        Ok(layout.field_offsets[field_index])
    }

    /// Exact signed byte offset of a `getelementptr` with constant indices.
    ///
    /// Index semantics:
    /// - Callers pass every index already sign-extended to `i64` from its own integer type, as
    ///   LLVM does (`i32 -1` is `-1`, never `4294967295`). An index wider than 64 bits that does
    ///   not fit in `i64` must be rejected by the caller.
    /// - The first index steps over whole `base_ty` objects (stride = alloc size, may be negative);
    ///   array and vector indices step over elements and may be negative or past the end (no
    ///   bounds check, matching GEP without `inrange`); struct indices must be in range and
    ///   non-negative, else `FieldOutOfBounds` / `InvalidGepIndex`.
    ///
    /// Overflow: the sum is computed exactly in `i64`; any multiply or add that overflows `i64`
    /// returns `LayoutError::Overflow` instead of wrapping. The result is not truncated to the
    /// target's pointer index width: a caller lowering for a 32-bit index width (`p:32:32`) must
    /// wrap it to that width itself, as LLVM's GEP arithmetic does.
    pub fn gep_const_offset(&mut self, base_ty: &Type<'_>, indices: &[i64]) -> Result<i64, LayoutError> {
        let Some((&first, rest)) = indices.split_first() else {
            return Ok(0);
        };
        let base_stride = to_i64(self.size_of(base_ty)?)?;
        let mut total = first.checked_mul(base_stride).ok_or(LayoutError::Overflow)?;

        let named_types = self.named_types;
        let mut cur_ty: &Type<'_> = base_ty;
        for &idx in rest {
            match cur_ty {
                Type::Array(_, elem)
                | Type::Vector {
                    elem,
                    scalable: false,
                    ..
                } => {
                    let stride = to_i64(self.size_of(elem)?)?;
                    let step = idx.checked_mul(stride).ok_or(LayoutError::Overflow)?;
                    total = total.checked_add(step).ok_or(LayoutError::Overflow)?;
                    cur_ty = elem;
                }
                Type::Vector { scalable: true, .. } => {
                    return Err(LayoutError::UnsizedType("scalable vector".to_string()));
                }
                Type::Struct { packed, fields } => {
                    let field_idx = struct_field_index(idx, fields.len())?;
                    let off = self.struct_field_offset(*packed, fields, field_idx)?;
                    total = total.checked_add(to_i64(off)?).ok_or(LayoutError::Overflow)?;
                    cur_ty = &fields[field_idx];
                }
                Type::NamedStruct(name) => {
                    let fields = match named_types.get(name) {
                        Some(StructDef::Body { fields, .. }) => fields,
                        Some(StructDef::Opaque) => return Err(LayoutError::OpaqueType(name.to_string())),
                        None => return Err(LayoutError::UnknownNamedType(name.to_string())),
                    };
                    let field_idx = struct_field_index(idx, fields.len())?;
                    let off = self.named_layout(name, 0)?.field_offsets[field_idx];
                    total = total.checked_add(to_i64(off)?).ok_or(LayoutError::Overflow)?;
                    cur_ty = &fields[field_idx];
                }
                other => {
                    return Err(LayoutError::InvalidGepIndex(format!(
                        "cannot index into non-aggregate type {other:?}"
                    )));
                }
            }
        }
        Ok(total)
    }

    /// `(store size, ABI alignment)` of `ty` in bytes, in one walk.
    fn store_and_align(&mut self, ty: &Type<'_>, depth: usize) -> Result<(u64, u64), LayoutError> {
        if depth > MAX_LAYOUT_DEPTH {
            return Err(LayoutError::RecursiveType);
        }
        let dl = self.dl;
        Ok(match ty {
            Type::Int(bits) => (u64::from(*bits).div_ceil(8), dl.int_abi_align_bytes(*bits)),
            Type::Half | Type::BFloat => (2, dl.float_abi_align_bytes(16)),
            Type::Float => (4, dl.float_abi_align_bytes(32)),
            Type::Double => (8, dl.float_abi_align_bytes(64)),
            Type::X86Fp80 => (10, dl.float_abi_align_bytes(80)),
            Type::Fp128 | Type::PpcFp128 => (16, dl.float_abi_align_bytes(128)),
            Type::Ptr(aspace) => (dl.pointer_size_bytes(*aspace), dl.pointer_abi_align_bytes(*aspace)),
            Type::Array(len, elem) => {
                let (store, align) = self.store_and_align(elem, depth + 1)?;
                let stride = align_up(store, align)?;
                (len.checked_mul(stride).ok_or(LayoutError::Overflow)?, align)
            }
            Type::Vector {
                count,
                scalable,
                elem,
            } => {
                if *scalable {
                    return Err(LayoutError::UnsizedType("scalable vector".to_string()));
                }
                let total_bits = dl
                    .scalar_bits(elem)?
                    .checked_mul(u64::from(*count))
                    .ok_or(LayoutError::Overflow)?;
                (total_bits.div_ceil(8), dl.vector_abi_align_bytes(total_bits))
            }
            Type::Struct { packed, fields } => {
                self.walk_struct(*packed, fields, depth + 1, |_| {})?
            }
            Type::NamedStruct(name) => {
                let layout = self.named_layout(name, depth)?;
                (layout.size, layout.align)
            }
            Type::Void | Type::Func { .. } | Type::Label | Type::Token | Type::Metadata => {
                return Err(LayoutError::UnsizedType(format!("{ty:?}")));
            }
        })
    }

    fn struct_layout_inner(
        &mut self,
        packed: bool,
        fields: &[Type<'_>],
        depth: usize,
    ) -> Result<StructLayout, LayoutError> {
        let mut field_offsets = Vec::with_capacity(fields.len());
        let (size, align) = self.walk_struct(packed, fields, depth, |offset| field_offsets.push(offset))?;
        Ok(StructLayout { size, align, field_offsets })
    }

    /// `(allocation size, ABI alignment)` of a struct in bytes. Calls `field` with the offset
    /// of each field.
    fn walk_struct(
        &mut self,
        packed: bool,
        fields: &[Type<'_>],
        depth: usize,
        mut field: impl FnMut(u64),
    ) -> Result<(u64, u64), LayoutError> {
        let mut offset = 0u64;
        let mut struct_align = if packed {
            1
        } else {
            bits_to_align_bytes(self.dl.aggregate_abi_align_bits)
        };
        for f in fields {
            let (store, align) = self.store_and_align(f, depth)?;
            let size = align_up(store, align)?;
            if !packed {
                struct_align = struct_align.max(align);
                offset = align_up(offset, align)?;
            }
            field(offset);
            offset = offset.checked_add(size).ok_or(LayoutError::Overflow)?;
        }
        Ok((align_up(offset, struct_align)?, struct_align))
    }

    fn named_layout(&mut self, name: &str, depth: usize) -> Result<&StructLayout, LayoutError> {
        let named_types = self.named_types;
        let Some((&key, def)) = named_types.get_key_value(name) else {
            return Err(LayoutError::UnknownNamedType(name.to_string()));
        };
        let StructDef::Body { packed, fields } = def else {
            return Err(LayoutError::OpaqueType(name.to_string()));
        };
        match self.named.get(key).map(Option::is_some) {
            Some(true) => {}
            Some(false) => return Err(LayoutError::RecursiveType),
            None => {
                self.named.insert(key, None);
                match self.struct_layout_inner(*packed, fields, depth + 1) {
                    Ok(layout) => {
                        self.named.insert(key, Some(layout));
                    }
                    Err(e) => {
                        self.named.remove(key);
                        return Err(e);
                    }
                }
            }
        }
        match self.named.get(key) {
            Some(Some(layout)) => Ok(layout),
            _ => Err(LayoutError::RecursiveType),
        }
    }
}

fn struct_field_index(idx: i64, count: usize) -> Result<usize, LayoutError> {
    let field_idx = usize::try_from(idx)
        .map_err(|_| LayoutError::InvalidGepIndex(format!("negative struct field index {idx}")))?;
    if field_idx >= count {
        return Err(LayoutError::FieldOutOfBounds {
            index: field_idx,
            count,
        });
    }
    Ok(field_idx)
}

#[inline]
fn to_i64(v: u64) -> Result<i64, LayoutError> {
    i64::try_from(v).map_err(|_| LayoutError::Overflow)
}

fn parse_u32(s: &str, full: &str) -> Result<u32, LayoutError> {
    s.parse::<u32>()
        .map_err(|_| LayoutError::InvalidDataLayout(full.to_string()))
}

fn parse_align_spec(rest: &str, full: &str) -> Result<AlignSpec, LayoutError> {
    let fields: Vec<&str> = rest.split(':').collect();
    if fields.len() < 2 {
        return Err(LayoutError::InvalidDataLayout(full.to_string()));
    }
    let size_bits = parse_u32(fields[0], full)?;
    let abi_align_bits = parse_u32(fields[1], full)?;
    let pref_align_bits = if fields.len() >= 3 {
        parse_u32(fields[2], full)?
    } else {
        abi_align_bits
    };
    Ok(AlignSpec {
        size_bits,
        abi_align_bits,
        pref_align_bits,
    })
}

fn upsert_align(list: &mut Vec<AlignSpec>, entry: AlignSpec) {
    if let Some(existing) = list.iter_mut().find(|s| s.size_bits == entry.size_bits) {
        *existing = entry;
    } else {
        list.push(entry);
    }
}

#[inline]
fn bits_to_align_bytes(bits: u32) -> u64 {
    u64::from(bits / 8).max(1)
}

#[inline]
fn align_up(value: u64, align: u64) -> Result<u64, LayoutError> {
    if align <= 1 {
        return Ok(value);
    }
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value.checked_add(align - rem).ok_or(LayoutError::Overflow)
    }
}
