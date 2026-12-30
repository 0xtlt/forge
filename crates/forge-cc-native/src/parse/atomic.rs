//! C11 and GNU operations on atomic storage.
use super::*;

// The GNU families differ in spelling, argument count, and whether the
// expression yields the old value or the computed one. Both use a single
// read-modify-write even when the new value is needed.
pub(super) fn gnu_rmw(name: &str) -> Option<(forge_ir::AtomicRmwOp, bool)> {
    use forge_ir::AtomicRmwOp::*;
    let (op, new) = if let Some(name) = name.strip_prefix("__atomic_") {
        if let Some(op) = name.strip_prefix("fetch_") {
            (op, false)
        } else {
            (name.strip_suffix("_fetch")?, true)
        }
    } else {
        let name = name.strip_prefix("__sync_")?;
        if let Some(op) = name.strip_prefix("fetch_and_") {
            (op, false)
        } else {
            (name.strip_suffix("_and_fetch")?, true)
        }
    };
    Some((
        match op {
            "add" => Add,
            "sub" => Sub,
            "and" => And,
            "or" => Or,
            "xor" => Xor,
            "nand" => Nand,
            _ => return None,
        },
        new,
    ))
}

impl Parser<'_> {
    // Generic GNU atomics copy representations. Use an integer of the
    // same width even for a floating point value or a small record.
    fn atomic_address(&mut self, e: E, object: Ty, word: Ty, write: bool) -> Res<E> {
        let t = self
            .ts
            .base(self.body.ty(e))
            .ok_or("expected pointer for generic atomic argument")?;
        if !self.ts.compatible(t, object) || t.0 & ATOMIC != 0 || (write && t.0 & CONST != 0) {
            fail!("incompatible generic atomic pointer");
        }
        let ptr = self.ts.ptr(word.qual(t.0 & VOL));
        Ok(self.body.expr(ptr, Op::Cast(e)))
    }

    fn atomic_source(&mut self, address: E) -> E {
        let t = self.ts.base(self.body.ty(address)).unwrap();
        self.body.expr(t, Op::Deref(address))
    }

    // Keep consume distinct for the C compare-exchange strength check.
    // The IR implements it with the stronger acquire ordering.
    fn memory_order(
        &mut self,
        effects: &mut Vec<E>,
    ) -> Res<(Option<i64>, forge_ir::AtomicOrdering)> {
        use forge_ir::AtomicOrdering::*;
        let e = self.expr(2)?;
        if !self.body.ty(e).integer() {
            fail!("expected integer atomic memory order");
        }
        let Ok(value) = self.body.constant(self.p, &self.ts, e) else {
            // A runtime order can always be implemented by the strongest
            // operation. Preserve the argument, including volatile accesses.
            effects.push(e);
            return Ok((None, SeqCst));
        };
        let order = match value {
            0 => Relaxed,
            1 | 2 => Acquire,
            3 => Release,
            4 => AcqRel,
            5 => SeqCst,
            _ => fail!("invalid atomic memory order"),
        };
        Ok((Some(value), order))
    }
    pub(super) fn atomic_builtin(&mut self, s: &str) -> Res<E> {
        let mut effects = Vec::new();
        let mut result = self.atomic_operation(s, &mut effects)?;
        let ty = self.body.ty(result);
        for effect in effects.into_iter().rev() {
            result = self.body.expr(ty, Op::Sequence(effect, result));
        }
        Ok(result)
    }
    fn atomic_operation(&mut self, s: &str, effects: &mut Vec<E>) -> Res<E> {
        use forge_ir::{AtomicOrdering::*, AtomicRmwOp as R};
        self.pos += 1;
        self.expect("(")?;
        if matches!(
            s,
            "__forge_atomic_thread_fence" | "__atomic_thread_fence" | "__atomic_signal_fence"
        ) {
            let (_, order) = self.memory_order(effects)?;
            self.expect(")")?;
            let op = if s == "__atomic_signal_fence" && order != Relaxed {
                Op::SignalFence
            } else {
                Op::Fence(order)
            };
            return Ok(self.body.expr(VOID, op));
        }
        let sync = s.starts_with("__sync_");
        let gnu = s.starts_with("__atomic_") || sync;
        let update = gnu_rmw(s);
        let generic = matches!(
            s,
            "__atomic_load" | "__atomic_store" | "__atomic_exchange" | "__atomic_compare_exchange"
        );
        let (s, explicit) = match s.strip_suffix("_explicit") {
            Some(name) => (name, true),
            None => match s {
                "__atomic_load" | "__atomic_load_n" => ("__forge_atomic_load", true),
                "__atomic_store" | "__atomic_store_n" => ("__forge_atomic_store", true),
                "__atomic_exchange" | "__atomic_exchange_n" => ("__forge_atomic_exchange", true),
                "__sync_lock_test_and_set" => ("__forge_atomic_exchange", false),
                _ if update.is_some() => (s, !sync),
                "__atomic_compare_exchange" | "__atomic_compare_exchange_n" => {
                    ("__forge_atomic_compare_exchange_strong", true)
                }
                _ => (s, false),
            },
        };
        let ptr = self.expr(2)?;
        let object = self
            .ts
            .base(self.body.ty(ptr))
            .ok_or("expected an atomic pointer")?;
        let (ptr, t) = if generic {
            let size = self.ts.size(object);
            if self.ts.align(object) < size {
                fail!("insufficient alignment for generic atomic access");
            }
            let word = match size {
                1 => U8,
                2 => U16,
                4 => UINT,
                8 => ULONG,
                _ => fail!("unsupported generic atomic size"),
            };
            let address = self.atomic_address(ptr, object, word, s != "__forge_atomic_load")?;
            (address, word)
        } else {
            (ptr, object)
        };
        if matches!(s, "__atomic_test_and_set" | "__atomic_clear") {
            if t.0 & CONST != 0 {
                fail!("cannot update const atomic");
            }
            self.expect(",")?;
            let (_, order) = self.memory_order(effects)?;
            self.expect(")")?;
            // Both operations access exactly one byte, including through a
            // void pointer. The test converts any previous nonzero byte to true.
            let byte_ptr = self.ts.ptr(U8);
            let ptr = self.body.expr(byte_ptr, Op::Cast(ptr));
            let set = s == "__atomic_test_and_set";
            let v = self.body.expr(U8, Op::Num(i64::from(set)));
            return if set {
                let old = self
                    .body
                    .expr(U8, Op::AtomicUpdate(Some(R::Xchg), ptr, v, order, false));
                Ok(self.body.expr(BOOL, Op::Cast(old)))
            } else {
                if matches!(order, Acquire | AcqRel) {
                    fail!("invalid atomic clear order");
                }
                Ok(self
                    .body
                    .expr(VOID, Op::AtomicUpdate(None, ptr, v, order, false)))
            };
        }
        if t.wide() {
            fail!("unsupported 128-bit atomic access");
        }
        if (!gnu && t.0 & ATOMIC == 0) || (!t.integer() && !matches!(self.ts.kind(t), Kind::Ptr(_)))
        {
            fail!("expected an atomic object");
        }
        if sync && (t.0 & CONST != 0 || t.plain() == BOOL) {
            fail!("expected writable integer or pointer");
        }
        if s == "__sync_lock_release" {
            self.expect(")")?;
            let zero = self.body.expr(t.plain(), Op::Num(0));
            return Ok(self
                .body
                .expr(VOID, Op::AtomicUpdate(None, ptr, zero, Release, false)));
        }
        if matches!(
            s,
            "__sync_bool_compare_and_swap" | "__sync_val_compare_and_swap"
        ) {
            self.expect(",")?;
            let old = self.expr(2)?;
            self.check_assign(t, old)?;
            self.expect(",")?;
            let new = self.expr(2)?;
            self.check_assign(t, new)?;
            self.expect(")")?;
            let result = if s == "__sync_bool_compare_and_swap" {
                BOOL
            } else {
                t.plain()
            };
            return Ok(self.body.expr(result, Op::SyncCas(ptr, old, new)));
        }
        let pointer_offset = matches!(self.ts.kind(t), Kind::Ptr(_))
            && (matches!(update, Some((R::Add | R::Sub, _)))
                || matches!(s, "__forge_atomic_fetch_add" | "__forge_atomic_fetch_sub"));
        let load = s == "__forge_atomic_load";
        let cas = matches!(
            s,
            "__forge_atomic_compare_exchange_strong" | "__forge_atomic_compare_exchange_weak"
        );
        let mut a = NONE;
        let mut b = NONE;
        if !load {
            if t.0 & CONST != 0 {
                fail!("cannot update const atomic");
            }
            self.expect(",")?;
            a = self.expr(2)?;
            if generic {
                a = self.atomic_address(a, object, t, cas)?;
                if !cas {
                    a = self.atomic_source(a);
                }
            }
            if cas {
                let expected = self.ts.base(self.body.ty(a)).ok_or("expected pointer")?;
                if !self.ts.compatible(expected, t) || expected.0 & (ATOMIC | CONST) != 0 {
                    fail!("incompatible compare-exchange pointer");
                }
                self.expect(",")?;
                b = self.expr(2)?;
                if generic {
                    let source = self.atomic_address(b, object, t, false)?;
                    b = self.atomic_source(source);
                }
                self.check_assign(t, b)?;
                if gnu {
                    self.expect(",")?;
                    // A strong implementation must still evaluate weak.
                    let weak = self.expr(2)?;
                    self.check_assign(BOOL, weak)?;
                    if self.body.constant(self.p, &self.ts, weak).is_err() {
                        effects.push(weak);
                    }
                }
            } else if pointer_offset {
                if !self.body.ty(a).integer() {
                    fail!("expected integer pointer offset");
                }
                // GNU operations take bytes, C11 operations take elements.
                if !gnu {
                    self.ts.binary("+", t, self.body.ty(a))?;
                    let width = self.ts.size(self.ts.base(t).unwrap());
                    a = self.body.expr(LONG, Op::ScaledOffset(a, width));
                }
            } else {
                self.check_assign(t, a)?;
            }
        }
        let output = if generic && (load || s == "__forge_atomic_exchange") {
            self.expect(",")?;
            let result = self.expr(2)?;
            Some(self.atomic_address(result, object, t, true)?)
        } else {
            None
        };
        let order = if explicit {
            self.expect(",")?;
            let (success, order) = self.memory_order(effects)?;
            if cas {
                self.expect(",")?;
                let (failure, _) = self.memory_order(effects)?;
                if !matches!(
                    (success, failure),
                    (_, None | Some(0))
                        | (None, Some(1 | 2 | 5))
                        | (Some(1 | 2 | 4 | 5), Some(1))
                        | (Some(2 | 4 | 5), Some(2))
                        | (Some(5), Some(5))
                ) {
                    fail!("invalid compare-exchange failure order");
                }
            }
            order
        } else {
            SeqCst
        };
        self.expect(")")?;
        let (ty, op) = if load {
            if matches!(order, Release | AcqRel) {
                fail!("invalid atomic load order");
            }
            (t.plain(), Op::AtomicLoad(ptr, order))
        } else if cas {
            // The IR has one order and a strong CAS. Success ordering
            // covers the required failure ordering, including for weak CAS.
            (BOOL, Op::AtomicCas(ptr, a, b, order))
        } else {
            let rmw = match s {
                "__forge_atomic_store" => {
                    if matches!(order, Acquire | AcqRel) {
                        fail!("invalid atomic store order");
                    }
                    None
                }
                "__forge_atomic_exchange" => Some(R::Xchg),
                _ if (!t.integer() && !pointer_offset) || t.plain() == BOOL => {
                    fail!("expected atomic integer for fetch operation")
                }
                _ if let Some((op, _)) = update => Some(op),
                "__forge_atomic_fetch_add" => Some(R::Add),
                "__forge_atomic_fetch_sub" => Some(R::Sub),
                "__forge_atomic_fetch_and" => Some(R::And),
                "__forge_atomic_fetch_or" => Some(R::Or),
                "__forge_atomic_fetch_xor" => Some(R::Xor),
                _ => fail!("unsupported atomic operation"),
            };
            (
                if rmw.is_some() { t.plain() } else { VOID },
                Op::AtomicUpdate(rmw, ptr, a, order, update.is_some_and(|(_, new)| new)),
            )
        };
        let value = self.body.expr(ty, op);
        Ok(if let Some(dest) = output {
            self.body.expr(VOID, Op::AtomicOutput(dest, value))
        } else {
            value
        })
    }
}
