//! LP64 types and function-local arenas. Qualifiers are kept on the
//! particular level of indirection where they were spelled.
use crate::{
    Res,
    lex::{Id, Pool},
};
use forge_ir::{Symbol, Type, VecShape};
use rustc_hash::FxHashMap as Map;
use smallvec::SmallVec;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, PartialOrd, Ord)]
// An enum is compatible with its representation but two distinct enum
// declarations are never compatible with one another (C11 6.7.2.2).
pub struct Ty(pub u32, u32);
pub const VOID: Ty = Ty(0, 0);
pub const BOOL: Ty = Ty(1, 0);
pub const I8: Ty = Ty(2, 0);
pub const U8: Ty = Ty(3, 0);
// Distinct C types can have identical widths and register classes.
pub const SCHAR_PLAIN: Ty = Ty(4, 0);
pub const UCHAR_PLAIN: Ty = Ty(5, 0);
pub const I16: Ty = Ty(6, 0);
pub const U16: Ty = Ty(7, 0);
pub const INT: Ty = Ty(8, 0);
pub const UINT: Ty = Ty(9, 0);
pub const LONG: Ty = Ty(10, 0);
pub const ULONG: Ty = Ty(11, 0);
pub const LLONG: Ty = Ty(12, 0);
pub const ULLONG: Ty = Ty(13, 0);
pub const I128: Ty = Ty(14, 0);
pub const U128: Ty = Ty(15, 0);
pub const FLOAT: Ty = Ty(16, 0);
pub const DOUBLE: Ty = Ty(17, 0);
pub const LDOUBLE64: Ty = Ty(18, 0);
// Linux extended precision is available for layout and declarations only.
pub const EXTENDED: Ty = Ty(19, 0);
pub const HALF: Ty = Ty(20, 0);
pub const FLOAT128: Ty = Ty(21, 0);
// _Complex float, double, long double of 8 and of 16 bytes and __float128.
pub const COMPLEX: Ty = Ty(22, 0);
const COMPLEX_SIZES: [u32; 5] = [8, 16, 16, 32, 32];
// GNU vectors of 16 and 32 bytes: a pair for each type of lane from I8 to
// DOUBLE. No other size has a register on every x86-64 processor or with AVX.
const VECTOR: u32 = COMPLEX.0 + COMPLEX_SIZES.len() as u32;
const VECTORS: u32 = 3 * (DOUBLE.0 - I8.0 + 1);
// A distinct scalar even though its object representation is pointer-sized.
pub const NULLPTR: Ty = Ty(VECTOR + VECTORS, 0);
pub const CONST: u32 = 1 << 31;
pub const VOL: u32 = 1 << 30;
pub const ATOMIC: u32 = 1 << 23;
pub const RESTRICT: u32 = 1 << 24;
// A typedef can raise or lower the alignment without changing the
// underlying C type. Zero means natural, otherwise encode log2(n) + 1.
const ALIGN_SHIFT: u32 = 25;
const ALIGN_MASK: u32 = 31 << ALIGN_SHIFT;
impl Ty {
    pub fn plain(self) -> Self {
        Self(
            self.0 & !(CONST | VOL | ATOMIC | RESTRICT | ALIGN_MASK),
            self.1,
        )
    }
    pub fn aligned(self, n: u32) -> Self {
        if n == 0 {
            self
        } else {
            Self(
                (self.0 & !ALIGN_MASK) | ((n.ilog2() + 1) << ALIGN_SHIFT),
                self.1,
            )
        }
    }
    pub fn qual(self, q: u32) -> Self {
        Self(self.0 | q, self.1)
    }
    fn repr(self) -> Self {
        Self(self.plain().0, 0)
    }
    pub fn signed(self) -> bool {
        matches!(
            self.repr(),
            I8 | SCHAR_PLAIN | I16 | INT | LONG | LLONG | I128
        )
    }
    pub fn vector(lane: Self, bytes: u32) -> Option<Self> {
        let lane = lane.repr();
        ((I8..=DOUBLE).contains(&lane) && !lane.wide() && matches!(bytes, 8 | 16 | 32))
            .then(|| Self(VECTOR + 3 * (lane.0 - I8.0) + (bytes.ilog2() - 3), 0))
    }
    // The type and the number of the lanes of a vector.
    pub fn lanes(self) -> Option<(Self, u32)> {
        let i = self.repr().0.checked_sub(VECTOR).filter(|&i| i < VECTORS)?;
        let lane = Self(I8.0 + i / 3, 0);
        Some((lane, (8 << (i % 3)) / lane.ir().bytes()))
    }
    pub fn shape(self) -> Option<VecShape> {
        let (lane, n) = self.lanes()?;
        VecShape::with_lane(lane.ir(), (n * lane.ir().bits()).max(128))
    }
    pub fn layout_only(self) -> bool {
        (EXTENDED.0..VECTOR).contains(&self.repr().0)
    }
    /// The complex type of this real one.
    pub fn complex(self) -> Option<Self> {
        let parts = [FLOAT, DOUBLE, LDOUBLE64, EXTENDED, FLOAT128];
        let i = parts.iter().position(|&t| t == self.plain())?;
        Some(Self(COMPLEX.0 + i as u32, 0))
    }
    fn complex_size(self) -> Option<u32> {
        let i = self.repr().0.checked_sub(COMPLEX.0)?;
        COMPLEX_SIZES.get(i as usize).copied()
    }
    pub fn float(self) -> bool {
        matches!(self.repr(), FLOAT | DOUBLE | LDOUBLE64)
    }
    pub fn integer(self) -> bool {
        (BOOL..=U128).contains(&self.repr())
    }
    pub fn wide(self) -> bool {
        matches!(self.repr(), I128 | U128)
    }
    // Normalize after each operation, including the zero extension of an
    // unsigned long long before it participates in wider arithmetic.
    fn normalize(self, n: i128) -> i128 {
        match self.repr() {
            I128 | U128 => n,
            BOOL => i128::from(n != 0),
            ULONG | ULLONG => i128::from(n as u64),
            _ => i128::from(self.truncate(n as i64)),
        }
    }
    pub fn promote(self) -> Self {
        if (BOOL..INT).contains(&self.repr()) {
            INT
        } else {
            self.repr()
        }
    }
    pub fn default_argument(self) -> Self {
        if self.plain() == FLOAT {
            DOUBLE
        } else {
            self.promote()
        }
    }
    pub fn ir(self) -> Type {
        match self.repr() {
            BOOL | I8 | U8 | SCHAR_PLAIN | UCHAR_PLAIN => Type::I8,
            I16 | U16 => Type::I16,
            INT | UINT => Type::I32,
            I128 | U128 => Type::I128,
            FLOAT => Type::F32,
            DOUBLE | LDOUBLE64 => Type::F64,
            // The low 64 bits of a SIMD register use the same ABI and
            // memory access width as a double. They hold raw bits here.
            t if t
                .lanes()
                .is_some_and(|(lane, n)| n * lane.ir().bytes() == 8) =>
            {
                Type::F64
            }
            t => t.shape().map_or(Type::I64, |s| s.vec_type()),
        }
    }
    pub fn truncate(self, n: i64) -> i64 {
        match self.repr() {
            BOOL => (n != 0) as i64,
            I8 | SCHAR_PLAIN => n as i8 as i64,
            U8 | UCHAR_PLAIN => n as u8 as i64,
            I16 => n as i16 as i64,
            U16 => n as u16 as i64,
            INT => n as i32 as i64,
            UINT => n as u32 as i64,
            _ => n,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Scalar,
    Ptr(Ty),
    // An omitted bound stays incomplete until an initializer supplies it.
    // In particular a flexible member [] is distinct from GNU [0].
    Array(Ty, Option<u32>),
    Record(u32),
    Func(u32),
}
#[derive(Clone, Copy, Debug)]
pub struct Bits {
    pub shift: u8,
    pub width: u8,
    pub signed: bool,
}
impl Bits {
    pub fn bytes(self) -> u32 {
        (u32::from(self.width) + u32::from(self.shift)).div_ceil(8)
    }
    // A packed field may touch up to nine bytes. Split its byte range
    // into disjoint legal loads and stores, never a rounded-up access.
    pub fn chunks(self) -> impl Iterator<Item = BitChunk> {
        let mut offset = 0;
        let mut consumed = 0;
        std::iter::from_fn(move || {
            let ty = match self.bytes() - offset {
                0 => return None,
                1 => Type::I8,
                2..=3 => Type::I16,
                4..=7 => Type::I32,
                _ => Type::I64,
            };
            let shift = if offset == 0 { self.shift } else { 0 };
            let width = (self.width - consumed).min(ty.bytes() as u8 * 8 - shift);
            let mask = (u64::MAX >> (64 - width)) << shift;
            let chunk = BitChunk {
                ty,
                offset: offset as i32,
                shift,
                consumed,
                mask,
            };
            consumed += width;
            offset += ty.bytes();
            Some(chunk)
        })
    }
}
pub struct BitChunk {
    pub ty: Type,
    pub offset: i32,
    pub shift: u8,
    pub consumed: u8,
    pub mask: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub align: u32,
    pub bits: Option<Bits>,
    pub ty: Ty,
    pub offset: u32,
}
// Types to compare, and whether they are those of parameters.
type Pairs = SmallVec<[(Ty, Ty, bool); 8]>;
pub type SysvClasses = [Option<Type>; 2];
pub struct Record {
    pub depth: usize,
    // A subobject can start at any byte of the two SysV eightbytes.
    pub sysv: [std::cell::OnceCell<Option<SysvClasses>>; 16],
    pub homogeneous: std::cell::OnceCell<Option<crate::abi::Hfa>>,
    pub has_unnamed_bits: bool,
    // See Types::layout_only.
    pub layout_only: bool,
    pub anonymous: Vec<u32>,
    pub fields: Vec<Field>,
    pub names: Map<Id, u32>,
    pub union: bool,
    // AAPCS64 copies use the alignment of the members before any
    // alignment adjustment applied to the record as a whole.
    pub member_align: u32,
    pub size: u32,
    pub align: u32,
}
pub struct Prototype {
    pub ret: Ty,
    pub params: Vec<(Id, Ty)>,
    pub var: bool,
    // Empty () in a declaration supplies no parameter type information.
    pub unspecified: bool,
}
pub struct Types {
    pub widen: bool,
    pub aggressive: bool,
    pub optimize: bool,
    pub thread_local: rustc_hash::FxHashSet<forge_ir::DataId>,
    pub transparent: rustc_hash::FxHashSet<Ty>,
    pub private_arrays: rustc_hash::FxHashSet<Symbol>,
    pub returns_twice: Map<forge_ir::FuncId, String>,
    // By their name in C: another one of the same symbol can return.
    pub noreturn: rustc_hash::FxHashSet<Id>,
    kinds: Vec<Kind>,
    enums: u32,
    ptrs: Map<Ty, Ty>,
    pub records: Vec<Record>,
    pub protos: Vec<Prototype>,
    pub char_ty: Ty,
    pub x86: bool,
    pub apple: bool,
    pub ld64: bool,
    // Those of the current function.
    pub features: crate::x86::Features,
}

impl crate::Config {
    pub fn char_ty(&self) -> Ty {
        if self.apple() || self.x86() {
            SCHAR_PLAIN
        } else {
            UCHAR_PLAIN
        }
    }
}

impl Types {
    // Ordinary function pointers cannot carry the second-return contract.
    pub fn check_symbol(&self, symbol: Symbol) -> Res<()> {
        if let Symbol::Func(id) = symbol
            && let Some(name) = self.returns_twice.get(&id)
        {
            fail!("unsupported address of returns_twice function '{name}'");
        }
        Ok(())
    }
    pub fn incomplete_signature(&self, proto: u32) -> bool {
        let f = &self.protos[proto as usize];
        let incomplete = |t| self.record(t).is_some_and(|r| r.depth == 0);
        incomplete(f.ret) || f.params.iter().any(|&(_, t)| incomplete(t))
    }
    pub fn check_callable(&self, proto: u32) -> Res<()> {
        if self.incomplete_signature(proto) {
            fail!("incomplete record in function signature");
        }
        self.check_layout(proto)
    }
    /// A function whose type is only good for a declaration can be called in
    /// code that nothing reaches, as in the macros of <math.h>.
    pub fn check_layout(&self, proto: u32) -> Res<()> {
        let f = &self.protos[proto as usize];
        let mut types = std::iter::once(f.ret).chain(f.params.iter().map(|p| p.1));
        match types.find(|&t| self.layout_only(t)) {
            None => Ok(()),
            Some(t) if self.aggregate(t) => {
                fail!("passing or returning a layout-only scalar in a record is unsupported")
            }
            _ => fail!("calling convention for a layout-only scalar is unsupported"),
        }
    }
    /// Whether a value of this type is or contains, at any depth, a scalar
    /// that is only there for its size: nothing here knows its registers.
    pub fn layout_only(&self, t: Ty) -> bool {
        match self.kind(t) {
            Kind::Array(elem, _) => self.layout_only(elem),
            Kind::Record(i) => self.records[i as usize].layout_only,
            _ => t.layout_only(),
        }
    }
    pub fn new(opt: &crate::Config) -> Self {
        Self {
            aggressive: opt.level == forge::OptLevel::O3,
            optimize: opt.level != forge::OptLevel::O0,
            widen: !opt.x86() && opt.level >= forge::OptLevel::O2,
            private_arrays: Default::default(),
            returns_twice: Map::default(),
            noreturn: Default::default(),
            thread_local: Default::default(),
            transparent: Default::default(),
            enums: 0,
            kinds: vec![Kind::Scalar; NULLPTR.0 as usize + 1],
            ptrs: Map::default(),
            records: vec![],
            protos: vec![],
            char_ty: opt.char_ty(),
            x86: opt.x86(),
            apple: opt.apple(),
            ld64: opt.apple() || opt.ld64,
            features: opt.features,
        }
    }
    pub fn add(&mut self, k: Kind) -> Ty {
        let t = Ty(self.kinds.len() as u32, 0);
        self.kinds.push(k);
        t
    }
    pub fn enumeration(&mut self, repr: Ty) -> Ty {
        self.enums += 1;
        Ty(repr.0, self.enums)
    }
    pub fn ptr(&mut self, t: Ty) -> Ty {
        if let Some(&v) = self.ptrs.get(&t) {
            return v;
        }
        let v = self.add(Kind::Ptr(t));
        self.ptrs.insert(t, v);
        v
    }
    pub fn array(&mut self, t: Ty, n: impl Into<Option<u32>>) -> Res<Ty> {
        let n = n.into();
        if self.size(t) == 0
            || self
                .size(t)
                .checked_mul(n.unwrap_or(0))
                .is_none_or(|s| s > i32::MAX as u32)
        {
            fail!("invalid or oversized array");
        }
        self.ptr(t);
        Ok(self.add(Kind::Array(t, n)))
    }
    // C11 6.7.3p9 places an array's qualifiers on its elements. Intern
    // the resulting pointers here so subscripting and decay agree.
    pub fn qualified(&mut self, t: Ty, q: u32) -> Res<Ty> {
        if q & ATOMIC != 0 && t.wide() {
            fail!("unsupported 128-bit atomic access");
        }
        if q & ATOMIC != 0 && !t.integer() && !matches!(self.kind(t), Kind::Ptr(_)) {
            fail!("unsupported atomic type");
        }
        if q != 0
            && let Kind::Array(elem, n) = self.kind(t)
        {
            let elem = self.qualified(elem, q)?;
            let array = self.array(elem, n)?;
            return Ok(array.qual(t.0 & ALIGN_MASK));
        }
        Ok(t.qual(q))
    }
    pub fn kind(&self, t: Ty) -> Kind {
        self.kinds[t.plain().0 as usize]
    }
    pub fn record(&self, t: Ty) -> Option<&Record> {
        if let Kind::Record(i) = self.kind(t) {
            Some(&self.records[i as usize])
        } else {
            None
        }
    }
    pub fn function(&self, t: Ty) -> Option<u32> {
        match self.kind(self.decay(t)) {
            Kind::Ptr(a) => match self.kind(a) {
                Kind::Func(i) => Some(i),
                _ => None,
            },
            _ => None,
        }
    }
    pub fn decay(&self, t: Ty) -> Ty {
        match self.kind(t) {
            Kind::Array(a, _) => self.ptrs[&a],
            Kind::Func(_) => self.ptrs[&t.plain()],
            _ => t.plain(),
        }
    }
    pub fn base(&self, t: Ty) -> Option<Ty> {
        match self.kind(t) {
            Kind::Array(a, _) | Kind::Ptr(a) => Some(a),
            _ => None,
        }
    }
    pub fn size(&self, t: Ty) -> u32 {
        match self.kind(t) {
            Kind::Scalar if t.plain() == VOID => 0,
            Kind::Scalar if matches!(t.plain(), EXTENDED | FLOAT128) => 16,
            Kind::Scalar if t.plain() == HALF => 2,
            Kind::Scalar => t.complex_size().unwrap_or(t.ir().bytes()),
            Kind::Ptr(_) => 8,
            Kind::Array(a, n) => self.size(a) * n.unwrap_or(0),
            Kind::Record(i) => self.records[i as usize].size,
            Kind::Func(_) => 0,
        }
    }
    pub fn align(&self, t: Ty) -> u32 {
        let align = (t.0 & ALIGN_MASK) >> ALIGN_SHIFT;
        if align != 0 {
            return 1 << (align - 1);
        }
        match self.kind(t) {
            Kind::Array(a, _) => self.align(a),
            Kind::Record(i) => self.records[i as usize].align,
            _ => t.complex_size().map_or(self.size(t), |n| n / 2),
        }
    }
    // A GNU record definition can have no storage. Its by-value depth
    // distinguishes it from a tag that still awaits its definition.
    pub fn complete_object(&self, t: Ty) -> bool {
        match self.kind(t) {
            Kind::Record(i) => self.records[i as usize].depth != 0,
            Kind::Array(_, n) => n.is_some(),
            _ => self.size(t) != 0,
        }
    }
    pub fn aggregate(&self, t: Ty) -> bool {
        matches!(self.kind(t), Kind::Array(..) | Kind::Record(_))
    }
    pub fn scalar(&self, t: Ty) -> bool {
        let v = self.decay(t);
        v == NULLPTR || v.integer() || v.float() || self.base(v).is_some()
    }
    // Compare array bounds without decaying either side. The caller
    // decides which qualifiers to accept on the innermost element.
    fn array_elements(&self, mut a: Ty, mut b: Ty) -> Option<(Ty, Ty)> {
        while let (Kind::Array(x, n), Kind::Array(y, m)) = (self.kind(a), self.kind(b)) {
            if n.is_some() && m.is_some() && n != m {
                return None;
            }
            (a, b) = (x, y);
        }
        Some((a, b))
    }
    // Array qualification lives on the elements. Accept addition of
    // qualifiers through array dimensions, never through a second pointer.
    pub fn can_assign_pointee(&self, dst: Ty, src: Ty) -> bool {
        let Some((dst, src)) = self.array_elements(dst, src) else {
            return false;
        };
        src.0 & !dst.0 & (CONST | VOL) == 0
            && (dst.plain() == VOID
                || src.plain() == VOID
                || ((dst.0 ^ src.0) & ATOMIC == 0 && self.compatible(dst, src)))
    }
    // A necessary, not sufficient, condition for compatibility. Enum tags
    // can match their representation, unknown bounds can match any bound,
    // and () can match several prototypes. Leave these to same_type.
    pub fn association_key(&self, mut t: Ty) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut key = rustc_hash::FxHasher::default();
        loop {
            (t.0 & (CONST | VOL | ATOMIC | RESTRICT)).hash(&mut key);
            let kind = self.kind(t);
            std::mem::discriminant(&kind).hash(&mut key);
            match kind {
                Kind::Ptr(elem) | Kind::Array(elem, _) => t = elem,
                Kind::Func(_) => break,
                Kind::Record(_) | Kind::Scalar => {
                    t.repr().hash(&mut key);
                    break;
                }
            }
        }
        key.finish()
    }
    // The builtin compares unqualified types without array decay. Strip
    // qualifiers through the outer array dimensions only (C11 6.7.3p9).
    pub fn builtin_compatible(&self, a: Ty, b: Ty) -> bool {
        self.array_elements(a, b)
            .is_some_and(|(x, y)| (x.0 ^ y.0) & ATOMIC == 0 && self.compatible(x, y))
    }
    pub fn compatible(&self, a: Ty, b: Ty) -> bool {
        self.same_type(a.plain(), b.plain())
    }
    // The type that decides how an argument of type t is passed: that of the
    // first member of a transparent union.
    pub fn passed(&self, mut t: Ty) -> Ty {
        while self.transparent.contains(&t.plain()) {
            t = self.records[self.record_index(t)].fields[0].ty;
        }
        t
    }
    fn record_index(&self, t: Ty) -> usize {
        match self.kind(t) {
            Kind::Record(i) => i as usize,
            _ => unreachable!(),
        }
    }
    // Why GNU C ignores the attribute on a union, if it does. Both compilers
    // need a first member that has the size of the union and is no floating
    // value. Clang compares the other members too. GCC also leaves out a
    // record that is one floating value.
    pub fn opaque_union(&self, t: Ty) -> Option<&'static str> {
        let Some(r) = self.record(t).filter(|r| r.union) else {
            return Some("not a union");
        };
        if r.depth == 0 {
            return Some("incomplete union");
        }
        let Some(first) = r.fields.first().filter(|f| f.bits.is_none() && r.size != 0) else {
            return Some("no first member to pass it as");
        };
        if self.fp(first.ty) || first.ty.layout_only() || !self.apple && self.one_float(first.ty) {
            return Some("floating first member");
        }
        let size = self.size(first.ty);
        let differs = |f: &Field| {
            self.size(f.ty) != size || self.align(f.ty) > self.align(first.ty) || f.bits.is_some()
        };
        if size != r.size || self.apple && r.fields.iter().any(differs) {
            return Some("members of different sizes");
        }
        None
    }
    fn fp(&self, t: Ty) -> bool {
        t.float() || t.lanes().is_some()
    }
    fn one_float(&self, t: Ty) -> bool {
        match self.kind(t) {
            Kind::Array(elem, n) => n == Some(1) && self.one_float(elem),
            Kind::Record(i) => match &self.records[i as usize].fields[..] {
                [f] => self.size(f.ty) == self.size(t) && self.one_float(f.ty),
                _ => false,
            },
            _ => self.fp(t),
        }
    }
    // The members that another prototype can name instead of the transparent
    // union: the argument travels in the same way.
    fn stand_ins(&self, union: Ty) -> impl Iterator<Item = Ty> {
        let fields = if self.transparent.contains(&union) {
            &self.records[self.record_index(union)].fields[..]
        } else {
            &[]
        };
        let word = |t| self.scalar(t) && !t.float() && !t.layout_only();
        let alike = move |&(i, f): &(usize, &Field)| {
            i == 0
                || word(fields[0].ty)
                    && word(f.ty)
                    && self.size(fields[0].ty) == self.size(f.ty)
                    && f.bits.is_none()
        };
        let members = fields.iter().enumerate().filter(alike);
        members.map(|(_, f)| f.ty.plain())
    }
    // A comparison is a conjunction of obligations. Reuse an in-progress
    // pair only within this proof: one mismatch rejects the entire root.
    // The explicit stack also bounds native stack use for typedef chains.
    pub fn same_type(&self, a: Ty, b: Ty) -> bool {
        if a == b {
            return true;
        }
        // Most types name no other one, so that the first step settles it.
        let mut pending = Pairs::new();
        if !self.requirements(a, b, &mut pending) {
            return false;
        }
        if pending.is_empty() {
            return true;
        }
        let mut choices = Pairs::new();
        let mut seen = rustc_hash::FxHashSet::default();
        seen.insert((a, b, false));
        while let Some(pair) = pending.pop() {
            let (a, b, parameters) = pair;
            if a == b || !seen.insert(pair) {
                continue;
            }
            if parameters && [a, b].iter().any(|t| self.transparent.contains(t)) {
                choices.push(pair);
            } else if !self.requirements(a, b, &mut pending) {
                return false;
            }
        }
        choices.is_empty() || self.same_choices(choices)
    }
    // Adds the pairs that must be the same type for a and b to be the same.
    // False if they are not, whatever these pairs are.
    fn requirements(&self, a: Ty, b: Ty, pairs: &mut Pairs) -> bool {
        if (a.0 ^ b.0) & (CONST | VOL | ATOMIC | RESTRICT) != 0 {
            return false;
        }
        let (a, b) = (a.plain(), b.plain());
        if a == b || (a.1 == 0 || b.1 == 0) && a.0 == b.0 {
            return true;
        }
        match (self.kind(a), self.kind(b)) {
            (Kind::Ptr(x), Kind::Ptr(y)) => pairs.push((x, y, false)),
            (Kind::Array(x, n), Kind::Array(y, m)) if n.is_none() || m.is_none() || n == m => {
                pairs.push((x, y, false));
            }
            (Kind::Func(x), Kind::Func(y)) => {
                let (x, y) = (&self.protos[x as usize], &self.protos[y as usize]);
                pairs.push((x.ret, y.ret, false));
                if x.unspecified || y.unspecified {
                    let prototype = if x.unspecified { y } else { x };
                    let promoted = |t: Ty| t.plain() == FLOAT || t.promote() != t.repr();
                    return !prototype.var && !prototype.params.iter().any(|p| promoted(p.1));
                }
                if x.var != y.var || x.params.len() != y.params.len() {
                    return false;
                }
                let parameters = x.params.iter().zip(&y.params);
                pairs.extend(parameters.map(|(x, y)| (x.1.plain(), y.1.plain(), true)));
            }
            _ => return false,
        }
        true
    }
    // Whether all of these pairs of parameters are the same type, or one is a
    // transparent union with a member that is the other. The members can name
    // the unions again. So list all the pairs that count before any answer,
    // then drop those that cannot hold, and those that rely on them.
    fn same_choices(&self, roots: Pairs) -> bool {
        let count = roots.len();
        let mut pairs = roots.into_vec();
        let mut index: Map<_, _> = pairs.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        // The pairs that rely on each one, and how many it can still lose.
        let mut users: Vec<Vec<usize>> = vec![vec![]; count];
        let mut spare = vec![];
        let mut wrong = vec![];
        while let Some(&(a, b, parameters)) = pairs.get(spare.len()) {
            let i = spare.len();
            let mut needs = Pairs::new();
            let choice = parameters && a != b;
            if choice {
                needs.push((a, b, false));
                needs.extend(self.stand_ins(a).map(|t| (t, b, false)));
                needs.extend(self.stand_ins(b).map(|t| (a, t, false)));
            } else if !self.requirements(a, b, &mut needs) {
                wrong.push(i);
            }
            spare.push(if choice { needs.len() - 1 } else { 0 });
            for pair in needs {
                let next = pairs.len();
                let at = *index.entry(pair).or_insert(next);
                if at == next {
                    pairs.push(pair);
                    users.push(vec![]);
                }
                users[at].push(i);
            }
        }
        let mut dropped = vec![false; pairs.len()];
        while let Some(i) = wrong.pop() {
            if i < count {
                return false;
            }
            if std::mem::replace(&mut dropped[i], true) {
                continue;
            }
            for &user in &users[i] {
                match spare[user].checked_sub(1) {
                    Some(left) => spare[user] = left,
                    None => wrong.push(user),
                }
            }
        }
        true
    }
    // C11 6.5.15: combine qualifiers at the pointed-to level only.
    // Array typedefs carry those qualifiers on the innermost element.
    pub fn conditional_pointee(&mut self, mut x: Ty, mut y: Ty) -> Res<Ty> {
        let mut bounds = SmallVec::<[Option<u32>; 4]>::new();
        while let (Kind::Array(a, n), Kind::Array(b, m)) = (self.kind(x), self.kind(y)) {
            if n.is_some() && m.is_some() && n != m {
                fail!("incompatible array bounds in conditional expression");
            }
            bounds.push(n.or(m));
            (x, y) = (a, b);
        }
        let quals = (x.0 | y.0) & (CONST | VOL | ATOMIC | RESTRICT);
        // GNU C also combines a function pointer with a void pointer.
        let mut base = if bounds.is_empty() && (x.plain() == VOID || y.plain() == VOID) {
            VOID
        } else if !self.compatible(x, y) {
            fail!("incompatible pointer types in conditional expression");
        } else if let Kind::Func(i) = self.kind(x)
            && self.protos[i as usize].unspecified
        {
            y.plain()
        } else {
            x.plain()
        };
        base = base.qual(quals);
        for n in bounds.into_iter().rev() {
            base = self.array(base, n)?;
        }
        Ok(base)
    }
    pub fn common(&self, a: Ty, b: Ty) -> Res<Ty> {
        let (a, b) = (self.decay(a), self.decay(b));
        if self.compatible(a, b) {
            return Ok(a.promote());
        }
        if self.base(a).is_some() && (b == NULLPTR || b.integer() || self.base(b).is_some()) {
            return Ok(a);
        }
        if self.base(b).is_some() && (a == NULLPTR || a.integer()) {
            return Ok(b);
        }
        if !(a.integer() || a.float()) || !(b.integer() || b.float()) {
            fail!("incompatible operands");
        }
        // LP64 long long cannot represent every unsigned long.
        if matches!((a.repr(), b.repr()), (LLONG, ULONG) | (ULONG, LLONG)) {
            return Ok(ULLONG);
        }
        Ok(a.promote().max(b.promote()))
    }
    pub fn binary(&self, op: &str, a: Ty, b: Ty) -> Res<Ty> {
        let (a, b) = (self.decay(a), self.decay(b));
        if op == "," {
            return Ok(b);
        }
        if a.lanes().is_some() || b.lanes().is_some() {
            return vector_result(op, a, b);
        }
        if !self.scalar(a) || !self.scalar(b) {
            fail!("operator '{op}' requires scalar operands");
        }
        if (a == NULLPTR || b == NULLPTR) && !matches!(op, "==" | "!=" | "&&" | "||") {
            fail!("invalid nullptr operation '{op}'");
        }
        if matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||") {
            return Ok(INT);
        }
        if self.base(a).is_some() || self.base(b).is_some() {
            let valid = |t| self.base(t).is_some_and(|x| self.size(x) > 0);
            return match op {
                "-" if valid(a)
                    && valid(b)
                    && self.compatible(self.base(a).unwrap(), self.base(b).unwrap()) =>
                {
                    Ok(LONG)
                }
                "+" | "-" if valid(a) && b.integer() => Ok(a),
                "+" if valid(b) && a.integer() => Ok(b),
                _ => Err(format!("invalid pointer operation '{op}'")),
            };
        }
        if (a.float() || b.float()) && !matches!(op, "+" | "-" | "*" | "/") {
            fail!("operator '{op}' requires integers");
        }
        if matches!(op, "<<" | ">>") {
            Ok(a.promote())
        } else {
            self.common(a, b)
        }
    }
}

// GNU C applies an operator to each lane. A comparison gives all ones or
// zero in integers of the same width.
fn vector_result(op: &str, a: Ty, b: Ty) -> Res<Ty> {
    let (Some((x, n)), Some((y, m))) = (a.lanes(), b.lanes()) else {
        fail!("operator '{op}' requires two vectors");
    };
    // The lanes may differ by their signedness only.
    if a != b && (n != m || x.ir() != y.ir() || x.float() || y.float()) {
        fail!("operator '{op}' requires vectors of the same type");
    }
    match op {
        "+" | "-" | "*" | "/" => Ok(a),
        "%" | "&" | "|" | "^" | "<<" | ">>" if x.integer() => Ok(a),
        "==" | "!=" | "<" | "<=" | ">" | ">=" => {
            let bytes = x.ir().bytes();
            let lane = [I8, I16, INT, LONG][bytes.ilog2() as usize];
            Ok(Ty::vector(lane, n * bytes).unwrap())
        }
        _ => fail!("operator '{op}' does not apply to vectors"),
    }
}

// Keep feature probes and intrinsic selection in sync.
/// Whether `__has_builtin(name)` holds: the operations that accept every
/// operand that GNU C allows.
pub fn has_builtin(name: &str, ld64: bool) -> bool {
    unary_builtin(name).is_some_and(|(_, ty)| ty != LDOUBLE64 || ld64)
        || crate::parse::has_typed_overflow(name)
        || matches!(
            name,
            "__builtin_alloca"
                | "__builtin_assume_aligned"
                | "__builtin_bzero"
                | "__builtin_constant_p"
                | "__builtin_convertvector"
                | "__builtin_shufflevector"
                | "__builtin_expect"
                | "__builtin_expect_with_probability"
                | "__builtin_huge_val"
                | "__builtin_huge_valf"
                | "__builtin_choose_expr"
                | "__builtin_fpclassify"
                | "__builtin_inf"
                | "__builtin_inff"
                | "__builtin_isfinite"
                | "__builtin_isgreater"
                | "__builtin_isgreaterequal"
                | "__builtin_isinf"
                | "__builtin_isinf_sign"
                | "__builtin_isless"
                | "__builtin_islessequal"
                | "__builtin_islessgreater"
                | "__builtin_isnan"
                | "__builtin_isnormal"
                | "__builtin_isunordered"
                | "__builtin___memcpy_chk"
                | "__builtin___memmove_chk"
                | "__builtin___memset_chk"
                | "__builtin_object_size"
                | "__builtin_memcmp"
                | "__builtin_memcpy"
                | "__builtin_memmove"
                | "__builtin_memset"
                | "__builtin_nan"
                | "__builtin_nanf"
                | "__builtin_offsetof"
                | "__builtin_prefetch"
                | "__builtin_signbit"
                | "__builtin_signbitf"
                | "__builtin_strlen"
                | "__builtin_trap"
                | "__builtin_types_compatible_p"
                | "__builtin_unreachable"
                | "__builtin_va_arg"
                | "__builtin_va_copy"
                | "__builtin_va_end"
                | "__builtin_va_start"
                | "__sync_synchronize"
        )
}
/// Whether `__has_attribute(name)` holds: the attributes that have their
/// effect, and the hints and diagnostics that a compiler may ignore.
pub fn has_attribute(name: &str, x86: bool) -> bool {
    let name = name
        .strip_prefix("__")
        .and_then(|s| s.strip_suffix("__"))
        .unwrap_or(name);
    matches!(
        name,
        "alias"
            | "aligned"
            | "always_inline"
            | "constructor"
            | "destructor"
            | "cleanup"
            | "gnu_inline"
            | "noinline"
            | "packed"
            | "returns_twice"
            | "section"
            | "transparent_union"
            | "used"
            | "visibility"
            | "vector_size"
            | "weak"
    ) || x86 && name == "target"
        || attribute_hint(name)
}
/// Attributes that may be ignored: they do not affect layout, calling
/// convention or execution.
pub fn attribute_hint(name: &str) -> bool {
    matches!(
        name.trim_matches('_'),
        "access"
            | "alloc_align"
            | "alloc_size"
            | "artificial"
            | "cold"
            | "const"
            | "deprecated"
            | "error"
            | "fallthrough"
            | "format"
            | "format_arg"
            | "hot"
            | "leaf"
            | "malloc"
            | "may_alias"
            | "nonnull"
            | "noreturn"
            | "nothrow"
            | "pure"
            | "returns_nonnull"
            | "sentinel"
            | "unused"
            | "warn_unused_result"
            | "warning"
    )
}
pub fn unary_builtin(name: &str) -> Option<(forge_ir::UnaryOp, Ty)> {
    use forge_ir::UnaryOp as U;
    Some(match name {
        "__builtin_fabs" => (U::Fabs, DOUBLE),
        "__builtin_fabsf" => (U::Fabs, FLOAT),
        "__builtin_fabsl" => (U::Fabs, LDOUBLE64),
        "__builtin_floor" => (U::Floor, DOUBLE),
        "__builtin_floorf" => (U::Floor, FLOAT),
        "__builtin_floorl" => (U::Floor, LDOUBLE64),
        "__builtin_ceil" => (U::Ceil, DOUBLE),
        "__builtin_ceilf" => (U::Ceil, FLOAT),
        "__builtin_ceill" => (U::Ceil, LDOUBLE64),
        "__builtin_trunc" => (U::FTrunc, DOUBLE),
        "__builtin_truncf" => (U::FTrunc, FLOAT),
        "__builtin_truncl" => (U::FTrunc, LDOUBLE64),
        "__builtin_round" => (U::Round, DOUBLE),
        "__builtin_roundf" => (U::Round, FLOAT),
        "__builtin_roundl" => (U::Round, LDOUBLE64),
        "__builtin_roundeven" => (U::Nearest, DOUBLE),
        "__builtin_roundevenf" => (U::Nearest, FLOAT),
        "__builtin_roundevenl" => (U::Nearest, LDOUBLE64),
        "__builtin_bitreverse32" => (U::Bitrev, UINT),
        "__builtin_bitreverse64" => (U::Bitrev, ULLONG),
        "__builtin_bswap16" => (U::Bswap, U16),
        "__builtin_bswap32" => (U::Bswap, UINT),
        "__builtin_bswap64" => (U::Bswap, ULONG),
        "__builtin_clz" => (U::Clz, UINT),
        "__builtin_clzl" => (U::Clz, ULONG),
        "__builtin_clzll" => (U::Clz, ULLONG),
        "__builtin_ctz" => (U::Ctz, UINT),
        "__builtin_ctzl" => (U::Ctz, ULONG),
        "__builtin_ctzll" => (U::Ctz, ULLONG),
        "__builtin_popcount" => (U::Popcnt, UINT),
        "__builtin_popcountl" => (U::Popcnt, ULONG),
        "__builtin_popcountll" => (U::Popcnt, ULLONG),
        _ => return None,
    })
}

pub type E = u32;
pub type S = u32;
pub const NONE: u32 = u32::MAX;
/// What to say about a floating-point number.
#[derive(Clone, Copy, Debug)]
pub enum Class {
    Nan,
    Infinite,
    /// -1 or 1 for an infinity.
    InfiniteSign,
    Finite,
    Normal,
    /// One of the five expressions of this list of arguments.
    Of(u32),
}
// Bound the work handed to optimization independently of parser depth.
pub const MAX_CHAIN: usize = 32_768;
#[derive(Clone, Copy, Debug)]
pub enum Neon {
    Ops(forge_ir::llvm_intrinsic::Ops),
    Call(forge_ir::FuncId),
    Lane(u8),
}

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Intrinsic(forge_ir::UnaryOp, E),
    Overflow(forge_ir::OverflowOp, E, E, E),
    Memory(forge_ir::MemOpKind, E, E, E),
    Block(S, E),
    // Whether the program promises never to get there.
    Unreachable(bool),
    Fence(forge_ir::AtomicOrdering),
    SignalFence,
    Sequence(E, E),
    Frame,
    SignBit(E),
    Classify(Class, E),
    Compare(forge_ir::FloatCC, E, E),
    Alloca(E),
    // The target's hint, the address, and whether a write follows and the
    // temporal locality (0 to 3).
    Prefetch(forge_ir::FuncId, E, bool, u8),
    // An intrinsic of the processor and its arguments.
    Processor(u32, u32),
    Neon(Neon, u32),
    Shuffle(E, E, u32),
    ConvertVector(E),
    ScaledOffset(E, u32),
    AtomicLoad(E, forge_ir::AtomicOrdering),
    AtomicOutput(E, E),
    AtomicUpdate(
        Option<forge_ir::AtomicRmwOp>,
        E,
        E,
        forge_ir::AtomicOrdering,
        bool,
    ),
    AtomicCas(E, E, E, forge_ir::AtomicOrdering),
    SyncCas(E, E, E),
    VaStart,
    VaArg(E),
    Num(i64),
    LabelAddr(Id),
    Real(f64),
    Local(u32),
    Vla(u32, u32),
    Global(Symbol),
    Member(E, Field),
    Index(E, E),
    Deref(E),
    Addr(E),
    Cast(E),
    Expect(E, bool),
    // Retain both operands even when a required constant context could
    // ignore the second one. Runtime lowering must still evaluate it.
    DynamicExpect(E, E),
    Unary(Id, E),
    Binary(Id, E, E),
    Assign(Id, E, E),
    Step(E, bool, bool),
    Cond(E, E, E),
    Call(E, u32, u32),
    Compound(u32),
    // A vector from its lanes, or from the single value of all of them.
    Lanes(u32),
    Splat(E),
}
#[derive(Clone, Copy, Debug)]
pub struct Expr {
    depth: u16,
    pub chain: u16,
    pub ty: Ty,
    pub op: Op,
}
pub struct Assembly {
    pub unary: Option<forge_ir::UnaryOp>,
    pub callee: Option<forge_ir::FuncId>,
    pub outputs: Vec<E>,
    pub inputs: Vec<E>,
    pub tied: usize,
    pub clear_low: u64,
    pub memory: bool,
}
pub enum Stmt {
    Asm(Box<Assembly>),
    Vla(u32, u32, E, u32),
    Block(Vec<S>),
    Eval(E),
    Init(u32, u32),
    // An automatic object whose declaration has no initializer, and whether
    // every access to it comes after that declaration.
    Indeterminate(u32, bool),
    Ret(E),
    If(SmallVec<[(E, S); 1]>, S),
    Loop {
        pre: S,
        cond: E,
        step: E,
        body: S,
        post: bool,
    },
    Switch(E, S),
    Case(Option<i64>),
    Label(Id),
    Goto(Id),
    Indirect(E),
    Break,
    Continue,
}
pub struct Local {
    pub align: u32,
    pub ty: Ty,
    pub memory: bool,
}
#[derive(Clone, Copy)]
pub struct Init {
    pub off: u32,
    pub ty: Ty,
    // NONE clears a union subobject after an enclosing aggregate copy.
    pub expr: E,
    pub bits: Option<Bits>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConstUse {
    Fold,
    NumericHint,
}

impl ConstUse {
    // Retry only required constants. Ordinary folding (including prediction
    // selection) must never erase evaluation of a runtime operand. Keep the
    // original diagnostics and the existing rules for label addresses.
    pub fn required<T>(eval: impl Fn(Self) -> Res<T>) -> Res<T> {
        eval(Self::Fold).or_else(|err| eval(Self::NumericHint).map_err(|_| err))
    }

    fn binary(self, op: &str, ty: Ty, x: i128, y: i128) -> Res<i128> {
        if ty.wide() {
            return wide_op(op, x, y, !ty.signed());
        }
        let a = ty.truncate(x as i64);
        let b = ty.truncate(y as i64);
        // The ordinary folder wraps. Do not extend that behavior to accept
        // new constants with invalid shifts or signed overflow.
        if self == Self::NumericHint {
            let width = i128::from(ty.ir().bits());
            if matches!(op, "<<" | ">>") && !(0..width).contains(&y) {
                fail!("invalid constant shift");
            }
            if ty.signed() {
                let (x, y) = (i128::from(a), i128::from(b));
                let limit = 1_i128 << (width - 1);
                let value = match op {
                    "+" => x + y,
                    "-" => x - y,
                    "*" => x * y,
                    "<<" if x < 0 => fail!("negative left shift"),
                    "<<" => x << y,
                    "/" | "%" if x == -limit && y == -1 => limit,
                    _ => 0,
                };
                if !(-limit..limit).contains(&value) {
                    fail!("signed constant overflow");
                }
            }
        }
        int_op(op, a, b, !ty.signed()).map(i128::from)
    }
}

#[derive(Default)]
pub struct Body {
    pub allocators: Option<(forge_ir::FuncId, forge_ir::FuncId)>,
    pub callbacks: Vec<(usize, E)>,
    pub exits: Map<S, (usize, usize)>,
    pub targets: Vec<Id>,
    seen_targets: rustc_hash::FxHashSet<Id>,
    pub label_tables: Map<Symbol, Vec<Id>>,
    writable_tables: Vec<Symbol>,
    pub exprs: Vec<Expr>,
    pub stmts: Vec<Stmt>,
    pub locals: Vec<Local>,
    pub args: Vec<SmallVec<[E; 4]>>,
    pub shuffles: Vec<[u8; 32]>,
    pub processor: Vec<(crate::x86::Action, Option<forge_ir::FuncId>)>,
    pub inits: Vec<Vec<Init>>,
    // The loads and calls that a constant can contain, with their values:
    // GNU C reads string literals at compile time.
    pub folded: Map<E, i64>,
    // The names of functions that do not return.
    pub noreturn: rustc_hash::FxHashSet<E>,
}
impl Body {
    pub fn clear(&mut self) {
        self.allocators = None;
        self.callbacks.clear();
        self.exits.clear();
        self.targets.clear();
        self.seen_targets.clear();
        self.label_tables.clear();
        self.writable_tables.clear();
        self.exprs.clear();
        self.stmts.clear();
        self.locals.clear();
        self.args.clear();
        self.shuffles.clear();
        self.inits.clear();
        self.folded.clear();
        self.noreturn.clear();
    }
    // Keep source order without searching the label list at each occurrence.
    pub fn label_address(&mut self, ty: Ty, id: Id) -> E {
        if self.seen_targets.insert(id) {
            self.targets.push(id);
        }
        self.expr(ty, Op::LabelAddr(id))
    }
    // Only fully initialized, immutable arrays of label addresses qualify.
    // Keep sparse and reordered initializers on the ordinary load path.
    pub fn label_table(&mut self, sym: Symbol, init: u32, n: u32, writable: bool) {
        let entries = &self.inits[init as usize];
        if entries.len() != n as usize {
            return;
        }
        let mut labels = Vec::with_capacity(entries.len());
        for entry in entries {
            if entry.off as usize != labels.len() * 8 || entry.expr == NONE {
                return;
            }
            let Op::LabelAddr(id) = self.get(entry.expr).op else {
                return;
            };
            labels.push(id);
        }
        self.label_tables.insert(sym, labels);
        if writable {
            self.writable_tables.push(sym);
        }
    }
    // A block-scope table without `const` is still immutable when the
    // function names it only as `goto *table[i]`: nothing can store to it or
    // take its address. Every mention is a node of this function, including
    // the ones in static initializers and unevaluated operands.
    pub fn settle_label_tables(&mut self) {
        if self.writable_tables.is_empty() {
            return;
        }
        let mut jumps = rustc_hash::FxHashSet::default();
        for stmt in &self.stmts {
            if let Stmt::Indirect(e) = *stmt
                && let Some((base, _, _)) = self.indexed_jump(e)
            {
                jumps.insert(base);
            }
        }
        for (e, expr) in self.exprs.iter().enumerate() {
            if let Op::Global(sym) = expr.op
                && self.writable_tables.contains(&sym)
                && !jumps.contains(&(e as E))
            {
                self.label_tables.remove(&sym);
            }
        }
    }
    // The table expression, its symbol and the index of `goto *table[i]`.
    pub fn indexed_jump(&self, e: E) -> Option<(E, Symbol, E)> {
        if let Op::Deref(addr) = self.get(e).op
            && let Op::Index(base, index) = self.get(addr).op
            && let Op::Global(sym) = self.get(base).op
            && self.label_tables.contains_key(&sym)
        {
            Some((base, sym, index))
        } else {
            None
        }
    }
    pub fn add_args(&mut self, args: SmallVec<[E; 4]>) -> u32 {
        self.args.push(args);
        self.args.len() as u32 - 1
    }
    fn deepest(&self, args: u32) -> u16 {
        let depths = self.args[args as usize].iter();
        depths.map(|&e| self.get(e).depth).max().unwrap_or(0)
    }
    pub fn expr(&mut self, ty: Ty, op: Op) -> E {
        let i = self.exprs.len() as E;
        let depth = |e| self.exprs[e as usize].depth;
        let child = match op {
            Op::Classify(Class::Of(args), a) => self.deepest(args).max(depth(a)),
            Op::SignBit(a)
            | Op::Classify(_, a)
            | Op::Alloca(a)
            | Op::Prefetch(_, a, ..)
            | Op::ScaledOffset(a, _)
            | Op::AtomicLoad(a, _)
            | Op::Intrinsic(_, a)
            | Op::VaArg(a)
            | Op::Member(a, ..)
            | Op::Deref(a)
            | Op::Addr(a)
            | Op::Cast(a)
            | Op::Expect(a, _)
            | Op::Unary(_, a)
            | Op::ConvertVector(a)
            | Op::Splat(a)
            | Op::Step(a, ..) => depth(a),
            Op::Lanes(args) | Op::Neon(_, args) | Op::Processor(_, args) => self.deepest(args),
            Op::AtomicUpdate(_, a, b, _, _)
            | Op::AtomicOutput(a, b)
            | Op::Index(a, b)
            | Op::Shuffle(a, b, _)
            | Op::DynamicExpect(a, b)
            | Op::Sequence(a, b)
            | Op::Compare(_, a, b)
            | Op::Binary(_, a, b)
            | Op::Assign(_, a, b) => depth(a).max(depth(b)),
            Op::AtomicCas(a, b, c, _)
            | Op::SyncCas(a, b, c)
            | Op::Memory(_, a, b, c)
            | Op::Overflow(_, a, b, c)
            | Op::Cond(a, b, c) => depth(a).max(depth(b)).max(depth(c)),
            Op::Call(a, _, args) => self.deepest(args).max(depth(a)),
            Op::Block(_, e) if e != NONE => depth(e),
            Op::Compound(init) => self.inits[init as usize]
                .iter()
                .filter(|x| x.expr != NONE)
                .map(|x| depth(x.expr))
                .max()
                .unwrap_or(0),
            _ => 0,
        };
        self.exprs.push(Expr {
            ty,
            op,
            depth: child + 1,
            chain: 0,
        });
        i
    }
    // Eager numeric trees can be walked in postorder without one native
    // stack frame per operator. A conversion or short circuit stays a leaf.
    pub fn arithmetic(&mut self, ty: Ty, op: Id, a: E, b: E) -> E {
        let left = self.get(a);
        let right = self.get(b);
        let i = self.expr(ty, Op::Binary(op, a, b));
        if ty == left.ty && (ty.integer() || ty.float()) {
            let node = &mut self.exprs[i as usize];
            let right_chain = if right.ty == ty { right.chain } else { 0 };
            node.chain = left.chain.max(right_chain) + 1;
            node.depth = (left.depth + u16::from(left.chain == 0))
                .max(right.depth + u16::from(right_chain == 0));
        }
        i
    }
    pub fn fold_tree<T: Copy>(
        &self,
        e: E,
        mut eval: impl FnMut(E, Option<(Id, T, T)>) -> Res<T>,
    ) -> Res<T> {
        let ty = self.ty(e);
        let mut stack = SmallVec::<[(E, bool); 16]>::new();
        let mut values = SmallVec::<[T; 8]>::new();
        stack.push((e, false));
        while let Some((i, visited)) = stack.pop() {
            let node = self.get(i);
            if node.chain != 0 && node.ty == ty {
                let Op::Binary(op, a, b) = node.op else {
                    unreachable!()
                };
                if !visited {
                    stack.extend([(i, true), (b, false), (a, false)]);
                    continue;
                }
                let y = values.pop().unwrap();
                let x = values.pop().unwrap();
                values.push(eval(i, Some((op, x, y)))?);
            } else {
                values.push(eval(i, None)?);
            }
        }
        Ok(values.pop().unwrap())
    }
    pub fn check_depth(&self, e: E) -> Res<()> {
        if self.get(e).depth > 256 || self.get(e).chain as usize > MAX_CHAIN {
            fail!("expression nesting limit exceeded");
        }
        Ok(())
    }
    pub fn stmt(&mut self, s: Stmt) -> S {
        let i = self.stmts.len() as S;
        self.stmts.push(s);
        i
    }
    pub fn get(&self, i: E) -> Expr {
        self.exprs[i as usize]
    }
    pub fn ty(&self, i: E) -> Ty {
        self.get(i).ty
    }
    // Accept a conservative subset of side-effect-free integer hints.
    // Walk both arms and all operands, including through casts. Arithmetic
    // chains can be much deeper than the parser's nesting limit.
    pub fn pure_hint(&self, p: &Pool, expected: E) -> bool {
        const BINARY: &[&str] = &[
            "+", "-", "*", "&", "|", "^", "==", "!=", "<", "<=", ">", ">=", "&&", "||",
        ];
        let mut work = SmallVec::<[E; 8]>::new();
        work.push(expected);
        while let Some(e) = work.pop() {
            let Expr { ty, op, .. } = self.get(e);
            if !ty.integer() || ty.0 & (VOL | ATOMIC) != 0 {
                return false;
            }
            match op {
                Op::Local(_) | Op::Global(_) | Op::Num(_) => {}
                Op::Member(mut base, _) => loop {
                    if self.ty(base).0 & (VOL | ATOMIC) != 0 {
                        return false;
                    }
                    match self.get(base).op {
                        Op::Local(_) | Op::Global(_) => break,
                        Op::Member(parent, _) => base = parent,
                        _ => return false,
                    }
                },
                Op::Unary(_, a) | Op::Cast(a) | Op::Expect(a, _) => work.push(a),
                Op::DynamicExpect(a, b) => work.extend([a, b]),
                Op::Binary(id, a, b) if BINARY.contains(&p.get(id)) => work.extend([a, b]),
                Op::Cond(a, b, c) => work.extend([a, b, c]),
                _ => return false,
            }
        }
        true
    }
    // Unsigned values retain their bits in an i128. Convert it
    // directly to the destination precision, before any arithmetic or widening.
    pub fn real(&self, p: &Pool, types: &Types, i: E, dest: Ty, usage: ConstUse) -> Res<f64> {
        let Expr { ty, op, .. } = self.get(i);
        let single = dest.plain() == FLOAT;
        if ty.integer() {
            let v = self.integer_bits(p, types, i, usage)?;
            return Ok(match (ty.signed(), single) {
                (true, false) => v as f64,
                (false, false) => v as u128 as f64,
                (true, true) => v as f32 as f64,
                (false, true) => v as u128 as f32 as f64,
            });
        }
        let eval = |e| self.real(p, types, e, ty, usage);
        let v = match op {
            Op::Binary(..) if self.get(i).chain > 1 => self.fold_tree(i, |e, args| {
                let Some((id, x, y)) = args else {
                    return eval(e);
                };
                let r = real_op(p.get(id), x, y)?;
                Ok(if ty.plain() == FLOAT {
                    r as f32 as f64
                } else {
                    r
                })
            })?,
            Op::Real(n) => n,
            Op::Cast(e) if ty.float() => eval(e)?,
            Op::Intrinsic(forge_ir::UnaryOp::Fabs, e) => eval(e)?.abs(),
            Op::Unary(op, a) => match p.get(op) {
                "-" => -eval(a)?,
                "+" => eval(a)?,
                _ => fail!("unsupported floating operator"),
            },
            Op::Binary(op, a, b) => real_op(p.get(op), eval(a)?, eval(b)?)?,
            Op::Cond(a, b, c) => eval(if self.integer(p, types, a, usage)? != 0 {
                b
            } else {
                c
            })?,
            _ => fail!("expected a floating constant"),
        };
        Ok(if single || ty.plain() == FLOAT {
            v as f32 as f64
        } else {
            v
        })
    }
    pub fn real_to_int(&self, p: &Pool, types: &Types, e: E, t: Ty, usage: ConstUse) -> Res<i64> {
        self.real_to_bits(p, types, e, t, usage).map(|v| v as i64)
    }
    pub fn real_to_bits(&self, p: &Pool, types: &Types, e: E, t: Ty, usage: ConstUse) -> Res<i128> {
        let v = self.real(p, types, e, self.ty(e), usage)?;
        if t.plain() == BOOL {
            return Ok((v != 0.0) as i128);
        }
        let v = v.trunc();
        let limit = 2.0_f64.powi((8 * t.ir().bytes()) as i32 - i32::from(t.signed()));
        if !v.is_finite() || v >= limit || v < if t.signed() { -limit } else { 0.0 } {
            fail!("floating constant out of integer range");
        }
        Ok(if t.signed() {
            v as i128
        } else {
            v as u128 as i128
        })
    }
    pub fn constant(&self, p: &Pool, types: &Types, i: E) -> Res<i64> {
        self.integer(p, types, i, ConstUse::Fold)
    }
    pub fn integer(&self, p: &Pool, types: &Types, i: E, usage: ConstUse) -> Res<i64> {
        let n = self.integer_bits(p, types, i, usage)?;
        if self.ty(i).wide() && (i64::try_from(n).is_err() || !self.ty(i).signed() && n < 0) {
            fail!("constant does not fit in 64 bits");
        }
        Ok(n as i64)
    }
    pub fn integer_bits(&self, p: &Pool, types: &Types, i: E, usage: ConstUse) -> Res<i128> {
        let Expr { ty, op, .. } = self.get(i);
        // Label addresses are represented by internal IDs in jump tables.
        // Never reinterpret one (or a cast through a pointer) as a number.
        if usage == ConstUse::NumericHint && !ty.integer() {
            fail!("expected a numeric constant");
        }
        let eval = |e| self.integer_bits(p, types, e, usage);
        let n = match op {
            Op::Num(v) => i128::from(v),
            Op::LabelAddr(id) => i128::from(id),
            Op::DynamicExpect(a, expected)
                if usage == ConstUse::NumericHint && self.pure_hint(p, expected) =>
            {
                if self.ty(a).float() {
                    self.real_to_bits(p, types, a, LONG, usage)?
                } else {
                    eval(a)?
                }
            }
            Op::Cast(a) | Op::Expect(a, _) if ty.integer() && self.ty(a).float() => {
                self.real_to_bits(p, types, a, ty, usage)?
            }
            Op::Cast(a) | Op::Expect(a, _) if !ty.float() => eval(a)?,
            Op::SignBit(a) => i128::from(
                self.real(p, types, a, self.ty(a), usage)?
                    .is_sign_negative(),
            ),
            Op::Classify(class, a) => {
                use std::num::FpCategory as C;
                let x = self.real(p, types, a, self.ty(a), usage)?;
                let of = match self.ty(a).plain() {
                    FLOAT => (x as f32).classify(),
                    _ => x.classify(),
                };
                match class {
                    Class::Nan => (of == C::Nan).into(),
                    Class::Infinite => (of == C::Infinite).into(),
                    Class::InfiniteSign if of == C::Infinite => x.signum() as i128,
                    Class::InfiniteSign => 0,
                    Class::Finite => x.is_finite().into(),
                    Class::Normal => (of == C::Normal).into(),
                    Class::Of(args) => {
                        let order = [C::Nan, C::Infinite, C::Normal, C::Subnormal, C::Zero];
                        let i = order.iter().position(|&c| c == of).unwrap();
                        eval(self.args[args as usize][i])?
                    }
                }
            }
            Op::Compare(cc, a, b) => {
                use forge_ir::FloatCC as F;
                let [x, y] = [a, b].map(|e| self.real(p, types, e, self.ty(e), usage));
                let (x, y) = (x?, y?);
                i128::from(match cc {
                    F::Gt => x > y,
                    F::Ge => x >= y,
                    F::Lt => x < y,
                    F::Le => x <= y,
                    F::Uno => x.is_nan() || y.is_nan(),
                    _ => x.partial_cmp(&y).is_some_and(|order| order.is_ne()),
                })
            }
            Op::Unary(op, a) => {
                let x = eval(a)?;
                match p.get(op) {
                    "-" if usage == ConstUse::NumericHint => usage.binary("-", ty, 0, x)?,
                    "-" => x.wrapping_neg(),
                    "~" => !x,
                    "!" => (x == 0) as i128,
                    _ => x,
                }
            }
            Op::Binary(..) if self.get(i).chain > 1 => self.fold_tree(i, |e, args| {
                let Some((id, x, y)) = args else {
                    return eval(e);
                };
                let Op::Binary(_, _, b) = self.get(e).op else {
                    unreachable!()
                };
                let op = p.get(id);
                let t = if matches!(op, "<<" | ">>") {
                    ty
                } else {
                    types.common(ty, self.ty(b))?
                };
                Ok(ty.normalize(usage.binary(op, t, x, y)?))
            })?,
            Op::Binary(op, a, b) => {
                let op = p.get(op);
                let x = eval(a)?;
                if op == "&&" && x == 0 {
                    return Ok(0);
                }
                if op == "||" && x != 0 {
                    return Ok(1);
                }
                let t = if matches!(op, "<<" | ">>") {
                    self.ty(a).promote()
                } else {
                    types.common(self.ty(a), self.ty(b))?
                };
                if !t.integer() {
                    fail!("expected integer constant");
                }
                usage.binary(op, t, x, eval(b)?)?
            }
            Op::Cond(a, b, c) => eval(if eval(a)? != 0 { b } else { c })?,
            Op::Deref(_) | Op::Call(..) if self.folded.contains_key(&i) => {
                i128::from(self.folded[&i])
            }
            _ => fail!("expected an integer constant expression"),
        };
        Ok(ty.normalize(n))
    }
}
fn real_op(op: &str, x: f64, y: f64) -> Res<f64> {
    Ok(match op {
        "+" => x + y,
        "-" => x - y,
        "*" => x * y,
        "/" => x / y,
        _ => fail!("invalid floating constant operation"),
    })
}
fn wide_op(op: &str, a: i128, b: i128, u: bool) -> Res<i128> {
    if matches!(op, "<<" | ">>") && !(0..128).contains(&b) {
        fail!("invalid constant shift");
    }
    let (x, y) = (a as u128, b as u128);
    let ord = if u { x.cmp(&y) } else { a.cmp(&b) };
    Ok(match op {
        "+" => a.wrapping_add(b),
        "-" => a.wrapping_sub(b),
        "*" => a.wrapping_mul(b),
        "/" | "%" if b == 0 => fail!("division by zero in constant expression"),
        "/" if u => (x / y) as i128,
        "%" if u => (x % y) as i128,
        "/" => a.wrapping_div(b),
        "%" => a.wrapping_rem(b),
        "&" => a & b,
        "|" => a | b,
        "^" => a ^ b,
        "<<" => a.wrapping_shl(b as u32),
        ">>" if u => x.wrapping_shr(b as u32) as i128,
        ">>" => a.wrapping_shr(b as u32),
        "==" => (a == b) as i128,
        "!=" => (a != b) as i128,
        "<" => ord.is_lt() as i128,
        "<=" => ord.is_le() as i128,
        ">" => ord.is_gt() as i128,
        ">=" => ord.is_ge() as i128,
        "&&" => (a != 0 && b != 0) as i128,
        "||" => (a != 0 || b != 0) as i128,
        _ => fail!("unsupported constant operator '{op}'"),
    })
}
pub fn int_op(op: &str, a: i64, b: i64, u: bool) -> Res<i64> {
    let (x, y) = (a as u64, b as u64);
    let ord = if u { x.cmp(&y) } else { a.cmp(&b) };
    Ok(match op {
        "+" => a.wrapping_add(b),
        "-" => a.wrapping_sub(b),
        "*" => a.wrapping_mul(b),
        "/" | "%" if b == 0 => fail!("division by zero in constant expression"),
        "/" if u => (x / y) as i64,
        "%" if u => (x % y) as i64,
        "/" => a.wrapping_div(b),
        "%" => a.wrapping_rem(b),
        "&" => a & b,
        "|" => a | b,
        "^" => a ^ b,
        "<<" => a.wrapping_shl(b as u32),
        ">>" if u => x.wrapping_shr(b as u32) as i64,
        ">>" => a.wrapping_shr(b as u32),
        "==" => (a == b) as i64,
        "!=" => (a != b) as i64,
        "<" => ord.is_lt() as i64,
        "<=" => ord.is_le() as i64,
        ">" => ord.is_gt() as i64,
        ">=" => ord.is_ge() as i64,
        "&&" => (a != 0 && b != 0) as i64,
        "||" => (a != 0 || b != 0) as i64,
        _ => fail!("unsupported constant operator '{op}'"),
    })
}
