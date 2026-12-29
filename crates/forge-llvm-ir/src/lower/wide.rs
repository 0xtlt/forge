//! Moving lanes between registers of 128, 256 and 512 bits.
//!
//! A 256- or 512-bit vector is one `v256` or `v512` value, and the lane-wise
//! operations take it as they take a `v128`. What is left is moving lanes:
//! Forge's `Shuffle` works on 128-bit blocks, so a wide vector is taken
//! apart with `VHalf` and put together with `VConcat`, unless one AVX2 or
//! AVX-512 instruction does the whole move.

use forge_ir::{BinaryOp as FBin, InstData, Type as FType, Value, VecShape};

use super::func::Fx;
use super::ty::{Elem, int_container, vec_reg};

/// What the new bytes of a widened lane hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Extend {
    Zero,
    Sign,
    /// The lanes are all ones or zero, and stay so.
    Mask,
}

/// Where a byte of a shuffle comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Src {
    /// Anything will do.
    Undef,
    Zero,
    /// Byte `i` of the two operands one after the other.
    Byte(u32),
}

/// The first byte of the aligned block of `block.len()` bytes that `block`
/// is, as far as it is defined.
fn whole(block: &[Src]) -> Option<u32> {
    let n = block.len() as u32;
    let mut start = None;
    for (i, s) in (0u32..).zip(block) {
        let at = match *s {
            Src::Undef => continue,
            Src::Zero => return None,
            Src::Byte(b) => b.checked_sub(i)?,
        };
        if at % n != 0 || start.is_some_and(|s| s != at) {
            return None;
        }
        start = Some(at);
    }
    start
}

/// The aligned `n`-byte lanes `block` consists of (`None` for an undefined
/// one).
fn lanes_of(block: &[Src], n: usize) -> Option<Vec<Option<u32>>> {
    block
        .chunks(n)
        .map(|c| if c.iter().all(|s| *s == Src::Undef) { Some(None) } else { whole(c).map(|b| Some(b / n as u32)) })
        .collect()
}

/// The pattern every 16-byte block of `out` follows, if it only moves bytes
/// within the same block of two operands of `out.len()` bytes: bytes 0 to 15
/// are the first operand's block and 16 to 31 the second one's.
fn within_blocks(out: &[Src]) -> Option<[Src; 16]> {
    let size = out.len() as u32;
    let mut p = [Src::Undef; 16];
    for (i, &s) in (0u32..).zip(out) {
        let s = match s {
            Src::Undef => continue,
            Src::Zero => Src::Zero,
            Src::Byte(b) => {
                let (of, at) = (b / size, b % size);
                if at / 16 != i / 16 {
                    return None;
                }
                Src::Byte(16 * of + at % 16)
            }
        };
        let slot = &mut p[i as usize % 16];
        if *slot != Src::Undef && *slot != s {
            return None;
        }
        *slot = s;
    }
    Some(p)
}

/// True if every 16-byte block of `out` is the same and comes from one block
/// of the operands, each `size` bytes long.
fn repeats_one_block(out: &[Src], size: u32) -> bool {
    let block = |b: u32| (b / size, b % size / 16);
    let mut from = out[..16].iter().filter_map(|s| if let Src::Byte(b) = s { Some(block(*b)) } else { None });
    let first = from.next();
    from.all(|b| Some(b) == first) && out.chunks(16).all(|c| *c == out[..16])
}

/// True if `want` is `p` where `p` is defined.
fn matches(p: &[Src; 16], want: impl Fn(u32) -> u32) -> bool {
    (0u32..).zip(p).all(|(i, s)| *s == Src::Undef || *s == Src::Byte(want(i)))
}

/// Byte `i` of `punpckl` (`high` 0) or `punpckh` (`high` 8) of `n`-byte lanes.
fn unpacked(n: u32, high: u32, i: u32) -> u32 {
    let lane = i / n;
    high + lane / 2 * n + i % n + if lane % 2 == 1 { 16 } else { 0 }
}

/// Immediate of two-bit fields.
fn fields(lanes: &[Option<u32>]) -> u32 {
    (0u32..).zip(lanes).fold(0, |acc, (i, l)| acc | (l.unwrap_or(i) % 4) << (2 * i))
}

/// The letter of an integer lane of `bytes` bytes in x86 mnemonics.
fn letter(bytes: u32) -> char {
    match bytes {
        1 => 'b',
        2 => 'w',
        4 => 'd',
        _ => 'q',
    }
}

impl Fx<'_, '_, '_> {
    pub(super) fn zero(&mut self, reg: FType) -> Value {
        self.bytes_const(&[0; 64][..reg.bytes() as usize])
    }

    /// A vector constant of 16, 32 or 64 bytes.
    pub(super) fn bytes_const(&mut self, bytes: &[u8]) -> Value {
        if let Ok(b) = <[u8; 16]>::try_from(bytes) {
            return self.b.vconst(u128::from_le_bytes(b));
        }
        let (lo, hi) = bytes.split_at(bytes.len() / 2);
        let l = self.bytes_const(lo);
        let h = if lo == hi { l } else { self.bytes_const(hi) };
        self.b.vconcat(l, h)
    }

    /// A constant with `x` in every integer lane of the register.
    pub(super) fn lane_const(&mut self, elem: Elem, reg: FType, x: u64) -> Value {
        let lane = &x.to_le_bytes()[..elem.bytes() as usize];
        let bytes: Vec<u8> = lane.iter().copied().cycle().take(reg.bytes() as usize).collect();
        self.bytes_const(&bytes)
    }

    /// The vectors of one, two or four registers as one.
    pub(super) fn join_all(&mut self, mut parts: Vec<Value>) -> Value {
        while parts.len() > 1 {
            parts = parts.chunks(2).map(|p| self.b.vconcat(p[0], p[1])).collect();
        }
        parts[0]
    }

    /// The low and high half of the `bytes` bytes of `v`, each in the low
    /// bytes of its register.
    pub(super) fn split(&mut self, v: Value, bytes: u32) -> (Value, Value) {
        if bytes > 16 {
            return (self.b.vhalf(false, v), self.b.vhalf(true, v));
        }
        let half = bytes / 2;
        let idx = std::array::from_fn(|i| (i as u8 + half as u8) % 16);
        (v, self.b.shuffle(v, v, idx))
    }

    /// The opposite of [`Self::split`], `bytes` being those of the result.
    pub(super) fn join(&mut self, lo: Value, hi: Value, bytes: u32) -> Value {
        if bytes > 16 {
            return self.b.vconcat(lo, hi);
        }
        let half = bytes as u8 / 2;
        let idx = std::array::from_fn(|i| if (i as u8) < half { i as u8 } else { 16 + (i as u8 - half) % 16 });
        self.b.shuffle(lo, hi, idx)
    }

    /// Integer lanes of `from` bytes as lanes of `to` bytes, truncated or
    /// extended.
    pub(super) fn resize_lanes(&mut self, v: Value, from: u32, to: u32, lanes: u32, ext: Extend) -> Value {
        match to.cmp(&from) {
            std::cmp::Ordering::Equal => v,
            std::cmp::Ordering::Less => self.narrow(v, from, to, lanes),
            std::cmp::Ordering::Greater => self.widen(v, from, to, lanes, ext),
        }
    }

    fn widen(&mut self, v: Value, from: u32, to: u32, lanes: u32, ext: Extend) -> Value {
        let bytes = lanes * to;
        if bytes <= 16 {
            let zero = self.b.vconst(0);
            let mut idx = [16u8; 16];
            for (i, b) in (0u32..bytes).zip(&mut idx) {
                let (lane, k) = (i / to, i % to);
                let k = match ext {
                    Extend::Zero if k < from => k,
                    // At the top of the wide lane, to be shifted down.
                    Extend::Sign if k >= to - from => k - (to - from),
                    Extend::Mask => k % from,
                    _ => continue,
                };
                *b = (lane * from + k) as u8;
            }
            // Straight from the vector the lanes were taken out of.
            let v = match self.b.func.value_inst_data(self.b.func.resolve(v)) {
                Some(&InstData::Shuffle { args, idx: taken }) => {
                    let used = idx.iter().filter(|b| **b < 16).map(|b| taken[*b as usize]);
                    match used.clone().map(|b| b / 16).max() == used.map(|b| b / 16).min() {
                        true => {
                            let of = taken[idx.iter().find(|b| **b < 16).map_or(0, |b| *b as usize)] / 16;
                            idx.iter_mut().filter(|b| **b < 16).for_each(|b| *b = taken[*b as usize] % 16);
                            args[usize::from(of)]
                        }
                        false => v,
                    }
                }
                _ => v,
            };
            let x = self.b.shuffle(v, zero, idx);
            if ext != Extend::Sign {
                return x;
            }
            let wide = Elem::int(8 * to);
            let by = self.lane_const(wide, FType::V128, u64::from(8 * (to - from)));
            return self.b.vbinary(FBin::Sshr, wide.shape(FType::V128), x, by);
        }
        if bytes == 32 && self.has("avx2") {
            let kind = if ext == Extend::Zero { 'z' } else { 's' };
            return self.pseudo(&format!("__forge_x86_vpmov{kind}x{}{}_256", letter(from), letter(to)), &[v], FType::V256);
        }
        let (lo, hi) = self.split(v, lanes * from);
        let lo = self.widen(lo, from, to, lanes / 2, ext);
        let hi = self.widen(hi, from, to, lanes / 2, ext);
        self.b.vconcat(lo, hi)
    }

    fn narrow(&mut self, v: Value, from: u32, to: u32, lanes: u32) -> Value {
        let bytes = lanes * from;
        if bytes > 32 {
            if self.has(if from == 2 { "avx512bw" } else { "avx512f" }) {
                // Merging into zeros under a mask of all lanes.
                let reg = vec_reg(8 * lanes * to);
                let src = self.zero(reg);
                let all = self.b.iconst(int_container(lanes), -1);
                return self.pseudo(&format!("__forge_x86_vpmov{}{}_512", letter(from), letter(to)), &[v, src, all], reg);
            }
            let (lo, hi) = self.split(v, bytes);
            let lo = self.narrow(lo, from, to, lanes / 2);
            let hi = self.narrow(hi, from, to, lanes / 2);
            return self.join(lo, hi, lanes * to);
        }
        // The kept bytes are in one or two blocks.
        let (x, y) = if bytes > 16 { self.split(v, bytes) } else { (v, self.b.vconst(0)) };
        let mut idx = [if bytes > 16 { 0 } else { 16 }; 16];
        for (i, b) in (0u32..lanes * to).zip(&mut idx) {
            *b = (i / to * from + i % to) as u8;
        }
        self.b.shuffle(x, y, idx)
    }

    /// The bytes `out` (as many as in a 128-, 256- or 512-bit register) of
    /// the operands `xy`, each `size` bytes long.
    pub(super) fn gather(&mut self, xy: [Value; 2], size: u32, out: &[Src]) -> Value {
        let reg = vec_reg(8 * out.len() as u32);
        if out.iter().all(|s| !matches!(s, Src::Byte(_))) {
            return self.zero(reg);
        }
        if let Some(v) = self.aligned_part(xy, size, out) {
            return v;
        }
        if out.len() == 16 {
            return self.gather_block(xy, size, out);
        }
        // One block everywhere, as in a broadcast, needs no index vector.
        if !repeats_one_block(out, size)
            && out.len() == size as usize
            && let Some(v) = self.one_instruction(xy, reg, out)
        {
            return v;
        }
        let (lo, hi) = out.split_at(out.len() / 2);
        let l = self.gather(xy, size, lo);
        let h = if lo == hi { l } else { self.gather(xy, size, hi) };
        self.b.vconcat(l, h)
    }

    /// `out` if it is an operand or an aligned half or quarter of one.
    fn aligned_part(&mut self, xy: [Value; 2], size: u32, out: &[Src]) -> Option<Value> {
        let start = whole(out)?;
        let n = out.len() as u32;
        if n > size {
            return None;
        }
        let mut v = xy[(start / size) as usize];
        let (mut at, mut len) = (start % size, size);
        while len > n {
            len /= 2;
            v = self.b.vhalf(at >= len, v);
            at %= len;
        }
        Some(v)
    }

    /// One 128-bit block from any blocks of the operands.
    fn gather_block(&mut self, xy: [Value; 2], size: u32, out: &[Src]) -> Value {
        let len = size.max(16);
        let mut blocks: Vec<u32> = out.iter().filter_map(|s| if let Src::Byte(b) = s { Some((b / size * len + b % size) / 16) } else { None }).collect();
        blocks.sort_unstable();
        blocks.dedup();
        let zeros = out.contains(&Src::Zero);
        let mut acc: Option<Value> = None;
        // Two blocks take one shuffle, more one each: byte `i` is in place in
        // `acc` once its block is done.
        for pair in blocks.chunks(if blocks.len() <= 2 { 2 } else { 1 }) {
            let parts: Vec<Value> = pair
                .iter()
                .map(|&k| {
                    let k = 16 * k;
                    let want: Vec<Src> = (k..k + 16).map(Src::Byte).collect();
                    self.aligned_part(xy, len, &want).expect("a block of an operand")
                })
                .collect();
            let second = match (acc, parts.get(1)) {
                (Some(acc), _) => acc,
                (None, Some(&y)) => y,
                (None, None) if zeros => self.b.vconst(0),
                (None, None) => parts[0],
            };
            let idx = std::array::from_fn(|i| {
                let Src::Byte(b) = out[i] else { return 16 + i as u8 };
                let at = b / size * len + b % size;
                match pair.iter().position(|&k| k == at / 16) {
                    Some(p) => (16 * p as u32 + at % 16) as u8,
                    None => 16 + i as u8,
                }
            });
            acc = Some(self.b.shuffle(parts[0], second, idx));
        }
        let v = acc.expect("a defined byte");
        if !zeros || blocks.len() != 2 {
            return v;
        }
        // No operand was left for the zeros.
        let zero = self.b.vconst(0);
        self.b.shuffle(v, zero, std::array::from_fn(|i| if out[i] == Src::Zero { 16 } else { i as u8 }))
    }

    /// A move within one or two registers as wide as the result that AVX2 or
    /// AVX-512 has an instruction (or a pair) for.
    fn one_instruction(&mut self, xy: [Value; 2], reg: FType, out: &[Src]) -> Option<Value> {
        let wide = reg == FType::V512;
        let bits = reg.bits();
        let size = reg.bytes();
        if !self.has(if wide { "avx512f" } else { "avx2" }) {
            return None;
        }
        let bytes_too = !wide || self.has("avx512bw");
        let op = |fx: &mut Self, name: &str, args: &[Value]| Some(fx.pseudo(&format!("__forge_x86_{name}"), args, reg));

        // Each byte stays in place, in one operand or the other.
        if (0u32..).zip(out).all(|(i, s)| matches!(s, Src::Undef) || matches!(s, Src::Byte(b) if b % size == i)) {
            let mask: Vec<u8> = out.iter().map(|s| if matches!(s, Src::Byte(b) if *b >= size) { 0xFF } else { 0 }).collect();
            let mask = self.bytes_const(&mask);
            return Some(self.b.vselect(mask, xy[1], xy[0]));
        }
        if let Some(p) = within_blocks(out) {
            for (from, (x, y)) in [(0, (xy[0], xy[1])), (16, (xy[1], xy[0]))] {
                for (n, name) in [(4, "dq"), (8, "qdq"), (1, "bw"), (2, "wd")] {
                    if n < 4 && !bytes_too {
                        continue;
                    }
                    for (high, half) in [(0, 'l'), (8, 'h')] {
                        // Two operands, or one on both sides.
                        if matches(&p, |i| unpacked(n, high, i) ^ from) {
                            return op(self, &format!("vpunpck{half}{name}_{bits}"), &[x, y]);
                        }
                        if matches(&p, |i| unpacked(n, high, i) & 15 | from) {
                            return op(self, &format!("vpunpck{half}{name}_{bits}"), &[x, x]);
                        }
                    }
                }
                if let Some(d) = lanes_of(&p, 4) {
                    let of = |l: &[Option<u32>]| l.iter().flatten().all(|l| l / 4 == from / 16);
                    if of(&d) {
                        return op(self, &format!("vpshufd_{bits}_{}", fields(&d)), &[x]);
                    }
                    if of(&d[..2]) && d[2..].iter().flatten().all(|l| l / 4 != from / 16) {
                        let name = if wide { "vshufps_512" } else { "shufps_256" };
                        return op(self, &format!("{name}_{}", fields(&d)), &[x, y]);
                    }
                }
                if bytes_too {
                    // The bytes of `x` then `y` (or `x` again) from `n` on.
                    for n in 1..16u32 {
                        if matches(&p, |i| (i + n) ^ from) {
                            return op(self, &format!("vpalignr_{bits}_{n}"), &[y, x]);
                        }
                        if matches(&p, |i| ((i + n) % 16) | from) {
                            return op(self, &format!("vpalignr_{bits}_{n}"), &[x, x]);
                        }
                    }
                }
            }
            if bytes_too {
                let mut acc = None;
                for (k, &v) in xy.iter().enumerate() {
                    if !p.iter().any(|s| matches!(s, Src::Byte(b) if *b as usize / 16 == k)) {
                        continue;
                    }
                    let idx = p.map(|s| if let Src::Byte(b) = s && b as usize / 16 == k { (b % 16) as u8 } else { 0x80 });
                    let idx = self.bytes_const(&idx.repeat(size as usize / 16));
                    let part = self.pseudo(&format!("__forge_x86_vpshufb_{bits}"), &[v, idx], reg);
                    acc = Some(match acc {
                        None => part,
                        Some(a) => self.b.vbinary(FBin::Bor, VecShape::with_lane(FType::I64, bits)?, a, part),
                    });
                }
                return acc;
            }
        }
        if !wide
            && let Some(b) = lanes_of(out, 16)
            && b.iter().flatten().any(|b| b % 2 == 1)
        {
            // Two low halves are cheaper as one insertion.
            let side = |b: Option<u32>| b.unwrap_or(0);
            return op(self, &format!("vperm2i128_256_{}", side(b[0]) | side(b[1]) << 4), &[xy[0], xy[1]]);
        }
        if !wide
            && let Some(q) = lanes_of(out, 8)
        {
            for (k, &v) in (0u32..).zip(&xy) {
                if q.iter().flatten().all(|l| l / 4 == k) {
                    return op(self, &format!("vpermq_256_{}", fields(&q)), &[v]);
                }
            }
        }
        let any_lanes = wide || self.has("avx512vl");
        for n in [8usize, 4, 2, 1] {
            let ok = any_lanes
                && match n {
                    1 => self.has("avx512vbmi"),
                    2 => self.has("avx512bw"),
                    _ => true,
                };
            if !ok {
                continue;
            }
            let Some(lanes) = lanes_of(out, n) else { continue };
            let idx: Vec<u8> = lanes.iter().flat_map(|l| u64::from(l.unwrap_or(0)).to_le_bytes().into_iter().take(n)).collect();
            let idx = self.bytes_const(&idx);
            return op(self, &format!("vpermi2{}_{bits}", letter(n as u32)), &[xy[0], idx, xy[1]]);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(lanes: &[u32], n: u32) -> Vec<Src> {
        lanes.iter().flat_map(|&l| (0..n).map(move |k| Src::Byte(l * n + k))).collect()
    }

    #[test]
    fn patterns() {
        assert_eq!(whole(&bytes(&[4, 5, 6, 7], 4)), Some(16));
        assert_eq!(whole(&bytes(&[1, 2, 3, 4], 4)), None);
        assert_eq!(whole(&[Src::Undef, Src::Byte(17), Src::Undef, Src::Undef]), Some(16));
        assert_eq!(lanes_of(&bytes(&[3, 1], 8), 8), Some(vec![Some(3), Some(1)]));
        assert_eq!(lanes_of(&bytes(&[1, 2], 4), 8), None);
        // `_mm256_unpackhi_epi32`.
        let p = within_blocks(&bytes(&[2, 10, 3, 11, 6, 14, 7, 15], 4)).unwrap();
        assert!(matches(&p, |i| unpacked(4, 8, i)));
        assert!(!matches(&p, |i| unpacked(4, 0, i)));
        // A broadcast, of a lane or of a block.
        let splat = bytes(&[5; 8], 4);
        assert!(repeats_one_block(&splat, 32));
        assert!(repeats_one_block(&bytes(&[4, 5, 6, 7, 4, 5, 6, 7], 4), 32));
        assert!(!repeats_one_block(&bytes(&[3, 4, 5, 6, 3, 4, 5, 6], 4), 32));
        assert!(!repeats_one_block(&bytes(&[0, 1, 2, 3, 4, 5, 6, 7], 4), 32));
        // Crosses a block.
        assert_eq!(within_blocks(&bytes(&[4, 5, 6, 7, 0, 1, 2, 3], 4)), None);
        assert_eq!(fields(&[Some(2), None, Some(7), Some(0)]), 0b00_11_01_10);
    }
}
