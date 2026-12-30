//! Vector shuffles and element conversions. Only the low half is live
//! for an eight-byte vector. Keep the high half out of lane indexing.
use super::*;

impl Lower<'_, '_> {
    pub(super) fn shuffle_vector(&mut self, ty: Ty, a: E, b: E, index: u32) -> Res<Value> {
        let input = self.ty(a);
        let (lane, n) = input.lanes().unwrap();
        let (_, m) = ty.lanes().unwrap();
        let left = self.eval(a)?;
        let right = self.eval(b)?;
        let x = self.vector_operand(left);
        let y = self.vector_operand(right);
        let order = &self.ast.shuffles[index as usize][..m as usize];
        let value = if input.ir() == Type::V256 || ty.ir() == Type::V256 {
            let mut lanes = Values::new();
            for &k in order {
                let v = if k < n as u8 { x } else { y };
                lanes.push(self.b.extract_lane(input.shape().unwrap(), v, k % n as u8));
            }
            x86::from_lanes(&mut self.b, ty.shape().unwrap(), &lanes)
        } else {
            let mut bytes = [16; 16];
            let size = lane.ir().bytes() as usize;
            let mut second = false;
            for (dst, &k) in bytes.chunks_exact_mut(size).zip(order) {
                let hi = k >= n as u8;
                second |= hi;
                let start = usize::from(k % n as u8) * size + if hi { 16 } else { 0 };
                for (offset, byte) in dst.iter_mut().enumerate() {
                    *byte = (start + offset) as u8;
                }
            }
            let y = if second { y } else { self.b.vconst(0) };
            self.b.shuffle(x, y, bytes)
        };
        Ok(self.vector_result(ty, value))
    }

    pub(super) fn convert_vector(&mut self, ty: Ty, a: E) -> Res<Value> {
        let from = self.ty(a);
        let (src, n) = from.lanes().unwrap();
        let (dst, _) = ty.lanes().unwrap();
        let input = self.eval(a)?;
        if src.ir() == dst.ir() {
            return Ok(input);
        }
        let x = self.vector_operand(input);
        let shape = ty.shape().unwrap();
        let v =
            if src.integer() && dst.integer() && from.ir() != Type::V256 && ty.ir() != Type::V256 {
                // A change of width between 64 and 128 bits doubles or
                // halves each integer lane. The all-zero input supplies the
                // extra bytes of widened lanes, or the unused upper half.
                let (s, d) = (src.ir().bytes() as usize, dst.ir().bytes() as usize);
                let mut bytes = [16; 16];
                for i in 0..n as usize {
                    for j in 0..s.min(d) {
                        bytes[i * d + j] = (i * s + j) as u8;
                    }
                }
                let zero = self.b.vconst(0);
                let packed = self.b.shuffle(x, zero, bytes);
                if src.signed() && d > s {
                    let bits = self.b.iconst(dst.ir(), src.ir().bits().into());
                    let by = self.b.splat(shape, bits);
                    let top = self.b.vbinary(B::Ishl, shape, packed, by);
                    self.b.vbinary(B::Sshr, shape, top, by)
                } else {
                    packed
                }
            } else {
                let mut lanes = Values::new();
                for k in 0..n as u8 {
                    let item = self.b.extract_lane(from.shape().unwrap(), x, k);
                    lanes.push(self.cast(item, src, dst));
                }
                x86::from_lanes(&mut self.b, shape, &lanes)
            };
        Ok(self.vector_result(ty, v))
    }
}

impl Lower<'_, '_> {
    pub(super) fn emit_neon(&mut self, ty: Ty, op: Neon, args: u32) -> Res<Value> {
        let args = &self.ast.args[args as usize];
        let mut values = Values::new();
        for &e in args {
            let x = self.eval(e)?;
            values.push(self.vector_operand(x));
        }
        let result = match op {
            Neon::Lane(i) => self
                .b
                .extract_lane(self.ty(args[0]).shape().unwrap(), values[0], i),
            Neon::Ops(ops) => ops.emit(&mut self.b, &values, true),
            Neon::Call(id) => {
                let call = self.b.call(id, &values, &[Type::V128]);
                self.b.func.first_result(call)
            }
        };
        Ok(if ty.lanes().is_some() {
            self.vector_result(ty, result)
        } else {
            result
        })
    }
}
