use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    Value,
    Read,
    Write,
    Take,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Physical {
    pub name: String,
    pub ty: String,
    pub mode: Mode,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoweredFunction {
    pub params: Vec<Physical>,
    pub returns: String,
    pub value: String,
    pub error: Option<String>,
    pub optional: bool,
    pub out: bool,
    pub unwind: bool,
    pub symbol: String,
}
impl LoweredFunction {
    pub fn status(&self) -> bool {
        self.optional || self.error.is_some()
    }
    pub fn presence(&self) -> bool {
        self.optional && self.error.is_some()
    }
}
impl Contract {
    pub(crate) fn record(&self, t: &str) -> bool {
        matches!(self.types.get(t), Some(Definition::Record(_) | Definition::Variant(_)))
    }
    pub(crate) fn widen(&self, t: &str) -> String {
        match t {
            "i8" | "i16" => "i32",
            "bool" | "u8" | "u16" => "u32",
            _ if matches!(self.types.get(t), Some(Definition::Enum(_))) => "u32",
            _ => t,
        }
        .into()
    }
    pub(crate) fn lower(&self, f: &Function) -> Result<LoweredFunction, String> {
        let mut params = vec![];
        let mut push = |name: String, ty: &str, mode| {
            params.push(Physical {
                name,
                ty: ty.into(),
                mode,
            })
        };
        for t in f.params.iter().map(|p| &p.ty).chain([f.success()]) {
            match t {
                Type::Own(n) | Type::Borrow(n) if !matches!(self.types.get(n), Some(Definition::Resource)) => {
                    return Err(format!("expected resource, found {n}"));
                }
                Type::OwnedVec(t) => {
                    t.pod()?;
                }
                _ => {}
            }
        }
        for (i, p) in f.params.iter().enumerate() {
            let name = format!("a{i}");
            if let Type::Slice(t) = &p.ty {
                t.pod()?;
            }
            if p.ty.element().is_some() {
                push(name, "fa_buffer_v1", Mode::Take)
            } else if matches!(p.ty, Type::Own(_)) {
                push(name, "u64", Mode::Take)
            } else if matches!(p.ty, Type::Borrow(_)) {
                push(name, "u64", Mode::Value)
            } else if let Some(t) = p.ty.view() {
                push(name, t, Mode::Read);
                push(format!("n{i}"), "usize", Mode::Value);
            } else {
                let t = p.ty.pod()?;
                if self.record(t) {
                    push(name, t, Mode::Read)
                } else {
                    push(name, &self.widen(t), Mode::Value)
                }
            }
        }
        let (success, error) = if let Type::Result(t, e) = &f.result {
            let Some(Definition::Enum(cases)) = self.types.get(e) else {
                return Err(format!("Result requires a closed error enum, found {e}"));
            };
            if !cases.keys().all(|n| (1..=0x7fff_ffff).contains(n)) {
                return Err("error codes must be in 1..=2147483647".into());
            }
            (t.as_ref(), Some(e.clone()))
        } else {
            (&f.result, None)
        };
        let optional = matches!(success, Type::Option(_));
        let value = match f.success() {
            Type::Value(n) if n != "unit" || !optional => n.as_str(),
            Type::Own(_) => "u64",
            t if t.element().is_some() => "fa_buffer_v1",
            _ => return Err("borrowed returns and nested results are unsupported".into()),
        };
        let status = optional || error.is_some();
        let out = value != "unit" && (self.record(value) || status || f.success().transfer());
        if optional && error.is_some() {
            push("present".into(), "u8", Mode::Write)
        }
        if out {
            push("out".into(), value, Mode::Write)
        }
        let returns = if status {
            "u32".into()
        } else if out {
            "unit".into()
        } else {
            self.widen(value)
        };
        Ok(LoweredFunction {
            params,
            returns,
            value: value.into(),
            error,
            optional,
            out,
            unwind: false,
            symbol: String::new(),
        })
    }
}

fn count(h: &mut Hasher, n: usize) {
    h.field((n as u64).to_le_bytes())
}
fn logical(h: &mut Hasher, t: &Type) {
    match t {
        Type::Value(n) => {
            h.field("value");
            h.field(n)
        }
        Type::OwnedBytes => h.field("take.bytes.v1"),
        Type::OwnedString => h.field("take.utf8.v1"),
        Type::OwnedVec(t) => {
            h.field("take.vec.v1");
            logical(h, t)
        }
        Type::Own(n) => {
            h.field("take.resource");
            h.field(n)
        }
        Type::Borrow(n) => {
            h.field("borrow.resource");
            h.field(n)
        }
        Type::BytesView => h.field("borrow.bytes"),
        Type::StrView => h.field("borrow.utf8"),
        Type::Slice(inner) => {
            h.field("borrow.slice");
            logical(h, inner)
        }
        Type::Option(inner) => {
            h.field("option");
            logical(h, inner)
        }
        Type::Result(inner, e) => {
            h.field("result");
            logical(h, inner);
            h.field(e)
        }
    }
}
impl Interface {
    /// This stream has no dependency on generated text or declaration order.
    pub(crate) fn fingerprint(&self) -> String {
        let mut h = Hasher::derive_key("forge hub abi v1");
        h.field(self.schema.to_le_bytes());
        h.field(&self.abi);
        h.field(&self.id);
        let t = &self.target;
        h.field(&t.triple);
        h.field(&t.minimum_os);
        h.field(&t.cpu);
        h.field([t.pointer_bits]);
        h.field(&t.endian);
        h.field(&t.convention);
        h.field("borrow:const,call,null-empty;option:0/1;success:0;error:1..2147483647;invalid:abort");
        count(&mut h, self.contract.types.len());
        for (n, d) in &self.contract.types {
            h.field(n);
            match d {
                Definition::Resource => h.field("resource.index32.generation32"),
                Definition::Record(fields) => {
                    h.field("record");
                    count(&mut h, fields.len());
                    for f in fields {
                        h.field(&f.name);
                        logical(&mut h, &f.ty)
                    }
                }
                Definition::Variant(cases) => {
                    h.field("variant");
                    count(&mut h, cases.len());
                    for (tag, case) in cases {
                        h.field(tag.to_le_bytes());
                        h.field(&case.name);
                        if let Some(t) = &case.payload {
                            logical(&mut h, t);
                        } else {
                            h.field("empty");
                        }
                    }
                }
                Definition::Enum(cases) => {
                    h.field("enum");
                    count(&mut h, cases.len());
                    for (v, n) in cases {
                        h.field(v.to_le_bytes());
                        h.field(n)
                    }
                }
            }
        }
        count(&mut h, self.layouts.len());
        for (n, l) in &self.layouts {
            h.field(n);
            h.field(l.size.to_le_bytes());
            h.field(l.align.to_le_bytes());
            count(&mut h, l.offsets.len());
            for o in &l.offsets {
                h.field(o.to_le_bytes())
            }
        }
        count(&mut h, self.lowered.len());
        for (n, l) in &self.lowered {
            h.field(n);
            let f = &self.contract.functions[n];
            count(&mut h, f.params.len());
            for p in &f.params {
                logical(&mut h, &p.ty)
            }
            logical(&mut h, &f.result);
            count(&mut h, l.params.len());
            for p in &l.params {
                h.field(&p.ty);
                h.field(match p.mode {
                    Mode::Read => "const*",
                    Mode::Value => "value",
                    Mode::Write => "out*",
                    Mode::Take => "take*",
                })
            }
            h.field(&l.returns);
            h.field(&l.value);
            h.field(l.error.as_deref().unwrap_or(""));
            h.field([l.unwind as u8, l.out as u8, l.optional as u8]);
        }
        h.hex()
    }
}
