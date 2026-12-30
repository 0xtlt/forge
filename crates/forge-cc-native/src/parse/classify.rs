//! GNU C's builtins that classify and compare floating-point numbers of any
//! type. They raise no exception for a quiet NaN.
use super::*;
use forge_ir::FloatCC;

impl Parser<'_> {
    // The builtin of this name, after which the argument list starts.
    pub(super) fn floating_builtin(&mut self, name: &str) -> Res<Option<E>> {
        let test = match name {
            "isnan" => Class::Nan,
            "isinf" => Class::Infinite,
            "isinf_sign" => Class::InfiniteSign,
            "isfinite" => Class::Finite,
            "isnormal" => Class::Normal,
            "fpclassify" => {
                self.pos += 1;
                self.expect("(")?;
                // The results for a NaN, an infinity, a normal and a
                // subnormal number and zero.
                let mut results = SmallVec::new();
                for _ in 0..5 {
                    let e = self.expr(2)?;
                    self.check_assign(INT, e)?;
                    results.push(self.body.expr(INT, Op::Cast(e)));
                    self.expect(",")?;
                }
                let x = self.floating_argument()?;
                self.expect(")")?;
                let results = self.body.add_args(results);
                return Ok(Some(
                    self.body.expr(INT, Op::Classify(Class::Of(results), x)),
                ));
            }
            _ => return self.floating_comparison(name),
        };
        self.pos += 1;
        self.expect("(")?;
        let x = self.floating_argument()?;
        self.expect(")")?;
        Ok(Some(self.body.expr(INT, Op::Classify(test, x))))
    }
    fn floating_argument(&mut self) -> Res<E> {
        let x = self.expr(2)?;
        let t = self.body.ty(x).plain();
        if !t.float() {
            fail!("expected floating argument");
        }
        Ok(self.body.expr(t, Op::Cast(x)))
    }
    fn floating_comparison(&mut self, name: &str) -> Res<Option<E>> {
        let cc = match name {
            "isgreater" => FloatCC::Gt,
            "isgreaterequal" => FloatCC::Ge,
            "isless" => FloatCC::Lt,
            "islessequal" => FloatCC::Le,
            "isunordered" => FloatCC::Uno,
            // Ordered and different, which no condition is alone.
            "islessgreater" => FloatCC::Ne,
            _ => return Ok(None),
        };
        self.pos += 1;
        self.expect("(")?;
        let a = self.expr(2)?;
        self.expect(",")?;
        let b = self.expr(2)?;
        self.expect(")")?;
        let t = self.ts.common(self.body.ty(a), self.body.ty(b))?;
        if !t.float() {
            fail!("expected floating argument");
        }
        let [a, b] = [a, b].map(|e| self.body.expr(t, Op::Cast(e)));
        Ok(Some(self.body.expr(INT, Op::Compare(cc, a, b))))
    }
}
