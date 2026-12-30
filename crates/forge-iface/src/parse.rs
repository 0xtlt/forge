use super::*;

/// Both file contents and inline declarations are tokenized here.
pub fn parse(source: &str) -> Result<Contract, String> {
    let mut tokens = Vec::new();
    for (i, line) in source.lines().enumerate() {
        let mut rest = line.split("//").next().unwrap().trim();
        while !rest.is_empty() {
            let len = if rest.starts_with("->") {
                2
            } else if rest.starts_with(['(', ')', '{', '}', ',', ':', '<', '>', '=', ';', '.']) {
                1
            } else {
                rest.bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                    .count()
            };
            if len == 0 {
                return Err(format!("line {}: invalid token near {rest}", i + 1));
            }
            tokens.push((i + 1, &rest[..len]));
            rest = rest[len..].trim_start();
        }
    }
    let mut p = Parser {
        tokens: &tokens,
        line: 1,
    };
    p.contract().map_err(|e| format!("line {}: {e}", p.line))
}

pub fn inline(lines: &[String]) -> Result<Contract, String> {
    parse(&lines.join("\n"))
}

struct Parser<'a> {
    tokens: &'a [(usize, &'a str)],
    line: usize,
}
impl<'a> Parser<'a> {
    fn next(&mut self) -> Result<&'a str, String> {
        let Some((&(line, t), rest)) = self.tokens.split_first() else {
            return Err("unexpected end of contract".into());
        };
        self.line = line;
        self.tokens = rest;
        Ok(t)
    }
    fn eat(&mut self, t: &str) -> bool {
        if self.tokens.first().is_some_and(|(_, x)| *x == t) {
            self.next().unwrap();
            true
        } else {
            false
        }
    }
    fn expect(&mut self, t: &str) -> Result<(), String> {
        let got = self.next()?;
        if got != t {
            return Err(format!("expected {t}, found {got}"));
        }
        Ok(())
    }
    fn ident(&mut self) -> Result<String, String> {
        let name = self.next()?;
        if !identifier(name) {
            return Err(format!("invalid or reserved name '{name}'"));
        }
        Ok(name.into())
    }
    fn ty(&mut self, depth: u8) -> Result<Type, String> {
        if depth > 3 {
            return Err("unsupported nested type".into());
        }
        let n = self.next()?;
        let t = match n {
            "Option" | "Slice" | "Result" | "OwnedVec" | "Own" | "Borrow" => {
                self.expect("<")?;
                let inner = self.ty(depth + 1)?;
                let ty = match n {
                    "Option" => Type::Option(Box::new(inner)),
                    "Slice" => Type::Slice(Box::new(inner)),
                    "OwnedVec" => Type::OwnedVec(Box::new(inner)),
                    "Own" => Type::Own(inner.pod()?.into()),
                    "Borrow" => Type::Borrow(inner.pod()?.into()),
                    _ => {
                        self.expect(",")?;
                        Type::Result(Box::new(inner), self.ident()?)
                    }
                };
                self.expect(">")?;
                ty
            }
            "BytesView" => Type::BytesView,
            "StrView" => Type::StrView,
            "OwnedBytes" => Type::OwnedBytes,
            "OwnedString" => Type::OwnedString,
            "resource" | "async" | "variant" => {
                return Err(unsupported(n));
            }
            _ if scalar(n) || n == "unit" || identifier(n) => {
                if self.eat(".") {
                    Type::Value(format!("{n}.{}", self.ident()?))
                } else {
                    Type::Value(n.into())
                }
            }
            _ => return Err(format!("expected type, found {n}")),
        };
        Ok(t)
    }
    fn fields(&mut self, end: &str) -> Result<Vec<Field>, String> {
        let mut fields = Vec::new();
        let mut seen = BTreeSet::new();
        while !self.eat(end) {
            let name = self.ident()?;
            if !seen.insert(name.clone()) {
                return Err(format!("duplicate field or parameter {name}"));
            }
            self.expect(":")?;
            fields.push(Field { name, ty: self.ty(0)? });
            if !self.eat(",") {
                self.expect(end)?;
                break;
            }
        }
        Ok(fields)
    }
    fn contract(&mut self) -> Result<Contract, String> {
        let mut c = Contract::default();
        while !self.tokens.is_empty() {
            let kind = self.next()?;
            if !matches!(kind, "fn" | "record" | "enum" | "variant" | "resource") {
                return Err(unsupported(kind));
            }
            let name = self.ident()?;
            if c.types.contains_key(&name)
                || c.functions.contains_key(&name)
                || scalar(&name)
                || matches!(
                    name.as_str(),
                    "unit" | "Option" | "Slice" | "Result" | "StrView" | "BytesView"
                )
            {
                return Err(format!("duplicate or reserved declaration {name}"));
            }
            match kind {
                "resource" => {
                    c.types.insert(name, Definition::Resource);
                }
                "fn" => {
                    self.expect("(")?;
                    let params = self.fields(")")?;
                    self.expect("->")?;
                    let result = self.ty(0)?;
                    c.functions.insert(name, Function { params, result });
                }
                "record" => {
                    self.expect("{")?;
                    let fields = self.fields("}")?;
                    if fields.is_empty() {
                        return Err(format!("empty record {name}"));
                    }
                    c.types.insert(name, Definition::Record(fields));
                }
                _ => {
                    self.expect("{")?;
                    let mut cases = BTreeMap::new();
                    let mut names = BTreeSet::new();
                    while !self.eat("}") {
                        let variant = self.ident()?;
                        if kind == "variant" && reserved_variant_case(&variant) {
                            return Err(format!("reserved variant case {name}.{variant}"));
                        }
                        let payload = if kind == "variant" && self.eat("(") {
                            let ty = self.ty(0)?;
                            self.expect(")")?;
                            Some(ty)
                        } else {
                            None
                        };
                        self.expect("=")?;
                        let code = self
                            .next()?
                            .parse::<u32>()
                            .map_err(|_| "expected decimal u32 discriminant")?;
                        if !names.insert(variant.clone())
                            || cases.insert(code, Case { name: variant, payload }).is_some()
                        {
                            return Err(format!("duplicate variant or discriminant in {name}"));
                        }
                        if !self.eat(",") {
                            self.expect("}")?;
                            break;
                        }
                    }
                    if cases.is_empty() {
                        return Err(format!("empty enum {name}"));
                    }
                    let def = if kind == "variant" {
                        Definition::Variant(cases)
                    } else {
                        Definition::Enum(cases.into_iter().map(|(k, c)| (k, c.name)).collect())
                    };
                    c.types.insert(name, def);
                }
            }
            self.eat(";");
        }
        Ok(c)
    }
}
fn unsupported(n: &str) -> String {
    format!("'{n}' is unsupported in fh1: use synchronous functions, POD records, closed enums and borrowed views")
}
