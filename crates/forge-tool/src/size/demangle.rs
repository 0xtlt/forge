//! Rust symbol demangling (legacy `_ZN…E` and v0 `_R…`) and owning crate extraction.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Demangled {
    pub name: String,
    pub krate: Option<String>,
}

/// Demangles `sym` (with optional Mach-O leading `_`). Non-Rust symbols return unchanged with `krate: None`.
pub fn demangle(sym: &str) -> Demangled {
    let base = sym.split_once(".llvm.").map_or(sym, |(b, _)| b);
    for prefix in ["_R", "__R"] {
        if let Some(rest) = base.strip_prefix(prefix)
            && rest.starts_with(|c: char| c.is_ascii_uppercase() || c.is_ascii_digit())
            && let Some(d) = v0(rest)
        {
            return d;
        }
    }
    for prefix in ["_ZN", "__ZN"] {
        if let Some(rest) = base.strip_prefix(prefix)
            && let Some(name) = legacy(rest)
        {
            let krate = crate_of_legacy(&name);
            return Demangled { name, krate };
        }
    }
    Demangled { name: sym.to_string(), krate: None }
}

fn legacy(mut s: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    loop {
        if let Some(rest) = s.strip_prefix('E') {
            // Trailing characters other than `.` or `$` suffixes indicate C++ mangling.
            if !(rest.is_empty() || rest.starts_with('.') || rest.starts_with('$')) {
                return None;
            }
            break;
        }
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            return None;
        }
        let len: usize = s[..digits].parse().ok()?;
        let end = digits.checked_add(len)?;
        parts.push(s.get(digits..end)?.to_string());
        s = &s[end..];
    }
    if parts.is_empty() {
        return None;
    }
    if parts.len() > 1 && is_legacy_hash(parts.last()?) {
        parts.pop();
    }
    Some(parts.iter().map(|p| unescape_legacy(p)).collect::<Vec<_>>().join("::"))
}

fn is_legacy_hash(s: &str) -> bool {
    s.len() == 17 && s.starts_with('h') && s[1..].bytes().all(|b| b.is_ascii_hexdigit())
}

fn unescape_legacy(ident: &str) -> String {
    let mut rest = ident.strip_prefix("_$").map_or(ident, |_| &ident[1..]);
    let mut out = String::with_capacity(rest.len());
    while let Some(c) = rest.chars().next() {
        if let Some(after) = rest.strip_prefix("..") {
            out.push_str("::");
            rest = after;
            continue;
        }
        if c == '$'
            && let Some(end) = rest[1..].find('$')
        {
            let code = &rest[1..1 + end];
            let rep = match code {
                "SP" => Some('@'),
                "BP" => Some('*'),
                "RF" => Some('&'),
                "LT" => Some('<'),
                "GT" => Some('>'),
                "LP" => Some('('),
                "RP" => Some(')'),
                "C" => Some(','),
                _ => code.strip_prefix('u').and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32),
            };
            if let Some(r) = rep {
                out.push(r);
                rest = &rest[2 + end..];
                continue;
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

const STD_CRATES: &[&str] = &["std", "core", "alloc", "proc_macro", "test"];
const PRIMITIVE_TYPES: &[&str] = &[
    "bool", "char", "str", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64",
    "u128", "usize", "f16", "f32", "f64", "f128",
];

fn crate_of_legacy(name: &str) -> Option<String> {
    if let Some(inner) = name.strip_prefix('<') {
        let (ty, trait_) = split_as(inner);
        return match (path_root(ty), trait_.and_then(path_root)) {
            (Some(t), Some(tr)) if STD_CRATES.contains(&t.as_str()) && !STD_CRATES.contains(&tr.as_str()) => Some(tr),
            (Some(t), _) => Some(t),
            (None, tr) => tr,
        };
    }
    path_root(name)
}

fn split_as(s: &str) -> (&str, Option<&str>) {
    let (mut depth, bytes, mut i) = (0i32, s.as_bytes(), 0);
    while i < bytes.len() {
        match bytes[i] {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' if depth == 0 => return (&s[..i], None),
            b'>' | b')' | b']' => depth -= 1,
            b' ' if depth == 0 && s[i..].starts_with(" as ") => {
                let rest = &s[i + 4..];
                let mut d = 0i32;
                let end = rest
                    .char_indices()
                    .find(|&(_, c)| {
                        match c {
                            '<' | '(' | '[' => d += 1,
                            '>' if d == 0 => return true,
                            '>' | ')' | ']' => d -= 1,
                            _ => {}
                        }
                        false
                    })
                    .map_or(rest.len(), |(j, _)| j);
                return (&s[..i], Some(&rest[..end]));
            }
            _ => {}
        }
        i += 1;
    }
    (s, None)
}

fn path_root(path: &str) -> Option<String> {
    let first = path.split("::").next()?.split('<').next()?;
    (!PRIMITIVE_TYPES.contains(&first)
        && !first.is_empty()
        && first.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !first.starts_with(|c: char| c.is_ascii_digit()))
    .then(|| first.to_string())
}

// Bounds against exponential backref / punycode blowup on crafted v0 symbols.
const MAX_OUTPUT: usize = 16 * 1024;
const MAX_STEPS: u32 = 100_000;
const MAX_PUNYCODE_LEN: usize = 128;

fn v0(s: &str) -> Option<Demangled> {
    let mut p = V0 { s: s.as_bytes(), pos: 0, out: String::new(), krate: None, depth: 0, steps: 0, bound_lifetimes: 0 };
    if p.peek()?.is_ascii_digit() {
        return None;
    }
    p.path(true)?;
    if p.out.len() > MAX_OUTPUT {
        return None;
    }
    let mut rest = &s[p.pos..];
    if rest.starts_with(|c: char| c.is_ascii_uppercase()) {
        let saved = std::mem::take(&mut p.out);
        let parsed = p.path(false).is_some();
        p.out = saved;
        rest = if parsed { &s[p.pos..] } else { "" };
    }
    // Preserve nested numeric suffixes (`.0`, `.0.0`), drop decoration suffixes (`.cold`, `.llvm.*`).
    if let Some(suffix) = rest.strip_prefix('.')
        && suffix.split('.').all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    {
        p.out.push_str(rest);
    }
    Some(Demangled { name: p.out, krate: p.krate })
}

fn punycode_decode(text: &str) -> Option<String> {
    let (ascii, puny) = text.rfind('_').map_or(("", text), |i| (&text[..i], &text[i + 1..]));
    if puny.is_empty() || !ascii.is_ascii() || ascii.len() >= MAX_PUNYCODE_LEN {
        return None;
    }
    let mut out: Vec<char> = ascii.chars().collect();
    let mut bytes = puny.bytes().peekable();
    const BASE: u64 = 36;
    const T_MIN: u64 = 1;
    const T_MAX: u64 = 26;
    const SKEW: u64 = 38;
    let (mut damp, mut bias, mut i, mut n) = (700u64, 72u64, 0u64, 0x80u64);
    loop {
        let (mut delta, mut w, mut k) = (0u64, 1u64, 0u64);
        loop {
            k += BASE;
            let t = k.saturating_sub(bias).clamp(T_MIN, T_MAX);
            let d = match bytes.next()? {
                d @ b'a'..=b'z' => d - b'a',
                d @ b'0'..=b'9' => 26 + (d - b'0'),
                _ => return None,
            } as u64;
            delta = delta.checked_add(d.checked_mul(w)?)?;
            if d < t {
                break;
            }
            w = w.checked_mul(BASE - t)?;
        }
        if out.len() >= MAX_PUNYCODE_LEN {
            return None;
        }
        let len = out.len() as u64 + 1;
        i = i.checked_add(delta)?;
        n = n.checked_add(i / len)?;
        i %= len;
        out.insert(usize::try_from(i).ok()?, char::from_u32(u32::try_from(n).ok()?)?);
        i += 1;
        if bytes.peek().is_none() {
            return Some(out.into_iter().collect());
        }
        delta /= damp;
        damp = 2;
        delta += delta / len;
        let mut k = 0u64;
        while delta > ((BASE - T_MIN) * T_MAX) / 2 {
            delta /= BASE - T_MIN;
            k += BASE;
        }
        bias = k + ((BASE - T_MIN + 1) * delta) / (delta + SKEW);
    }
}

struct V0<'a> {
    s: &'a [u8],
    pos: usize,
    out: String,
    krate: Option<String>,
    depth: u32,
    steps: u32,
    bound_lifetimes: u32,
}

impl V0<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn list(&mut self, sep: &str, mut f: impl FnMut(&mut Self) -> Option<()>) -> Option<usize> {
        let mut n = 0;
        while !self.eat(b'E') {
            if n > 0 {
                self.out.push_str(sep);
            }
            f(self)?;
            n += 1;
        }
        Some(n)
    }

    fn base62(&mut self) -> Option<u64> {
        if self.eat(b'_') {
            return Some(0);
        }
        let mut x: u64 = 0;
        loop {
            let c = self.next()?;
            if c == b'_' {
                return x.checked_add(1);
            }
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'z' => 10 + c - b'a',
                b'A'..=b'Z' => 36 + c - b'A',
                _ => return None,
            };
            x = x.checked_mul(62)?.checked_add(d as u64)?;
        }
    }

    fn opt_base62(&mut self, tag: u8) -> Option<u64> {
        if self.eat(tag) { self.base62().and_then(|x| x.checked_add(1)) } else { Some(0) }
    }

    fn decimal(&mut self) -> Option<usize> {
        let first = self.next()?;
        if !first.is_ascii_digit() {
            return None;
        }
        if first == b'0' {
            return Some(0);
        }
        let mut n = usize::from(first - b'0');
        while let Some(d) = self.peek().filter(|c| c.is_ascii_digit()) {
            self.pos += 1;
            n = n.checked_mul(10)?.checked_add(usize::from(d - b'0'))?;
        }
        Some(n)
    }

    fn ident(&mut self) -> Option<(String, u64)> {
        let dis = self.opt_base62(b's')?;
        Some((self.undisambiguated_ident()?, dis))
    }

    fn undisambiguated_ident(&mut self) -> Option<String> {
        let puny = self.eat(b'u');
        let len = self.decimal()?;
        self.eat(b'_');
        let end = self.pos.checked_add(len)?;
        let bytes = self.s.get(self.pos..end)?;
        self.pos = end;
        if len > MAX_OUTPUT {
            return None;
        }
        let text = std::str::from_utf8(bytes).ok()?;
        Some(if puny { punycode_decode(text).unwrap_or_else(|| format!("{{punycode:{text}}}")) } else { text.to_string() })
    }

    fn enter(&mut self) -> Option<()> {
        self.depth += 1;
        self.steps += 1;
        (self.depth < 200 && self.steps <= MAX_STEPS && self.out.len() <= MAX_OUTPUT).then_some(())
    }

    fn backref<F: FnOnce(&mut Self) -> Option<()>>(&mut self, f: F) -> Option<()> {
        let target = usize::try_from(self.base62()?).ok()?;
        if target >= self.pos {
            return None;
        }
        let saved = self.pos;
        self.pos = target;
        self.enter()?;
        let r = f(self);
        self.depth -= 1;
        self.pos = saved;
        r
    }

    fn path(&mut self, top: bool) -> Option<()> {
        self.enter()?;
        match self.next()? {
            b'C' => {
                let (name, _) = self.ident()?;
                if self.krate.is_none() {
                    self.krate = Some(name.clone());
                }
                self.out.push_str(&name);
            }
            b'M' => {
                self.impl_path()?;
                self.out.push('<');
                self.ty()?;
                self.out.push('>');
            }
            b'X' => {
                self.impl_path()?;
                self.out.push('<');
                self.ty()?;
                self.out.push_str(" as ");
                self.path(false)?;
                self.out.push('>');
            }
            b'Y' => {
                self.out.push('<');
                self.ty()?;
                self.out.push_str(" as ");
                self.path(false)?;
                self.out.push('>');
            }
            b'N' => {
                let ns = self.next()?;
                self.path(top)?;
                let (name, dis) = self.ident()?;
                if ns.is_ascii_uppercase() {
                    self.out.push_str("::{");
                    match ns {
                        b'C' => self.out.push_str("closure"),
                        b'S' => self.out.push_str("shim"),
                        _ => self.out.push(ns as char),
                    }
                    if !name.is_empty() {
                        self.out.push(':');
                        self.out.push_str(&name);
                    }
                    self.out.push_str(&format!("#{dis}}}"));
                } else if !name.is_empty() {
                    self.out.push_str("::");
                    self.out.push_str(&name);
                }
            }
            b'I' => {
                self.path(top)?;
                if top {
                    self.out.push_str("::");
                }
                self.out.push('<');
                self.list(", ", |p| p.generic_arg())?;
                self.out.push('>');
            }
            b'B' => self.backref(|p| p.path(top))?,
            _ => return None,
        }
        self.depth -= 1;
        Some(())
    }

    fn impl_path(&mut self) -> Option<()> {
        self.opt_base62(b's')?;
        let saved = std::mem::take(&mut self.out);
        let r = self.path(false);
        self.out = saved;
        r
    }

    fn generic_arg(&mut self) -> Option<()> {
        if self.eat(b'L') {
            let l = self.base62()?;
            self.lifetime(l)
        } else if self.eat(b'K') {
            self.konst()
        } else {
            self.ty()
        }
    }

    fn lifetime(&mut self, l: u64) -> Option<()> {
        self.out.push('\'');
        if l == 0 {
            self.out.push('_');
            return Some(());
        }
        let depth = (self.bound_lifetimes as u64).checked_sub(l)?;
        if depth < 26 {
            self.out.push((b'a' + depth as u8) as char);
        } else {
            self.out.push('_');
            self.out.push_str(&depth.to_string());
        }
        Some(())
    }

    fn in_binder<F: FnOnce(&mut Self) -> Option<()>>(&mut self, f: F) -> Option<()> {
        let bound = u32::try_from(self.opt_base62(b'G')?).ok()?;
        self.steps = self.steps.checked_add(bound).filter(|&s| s <= MAX_STEPS)?;
        if bound > 0 {
            self.out.push_str("for<");
            for i in 0..bound {
                if i > 0 {
                    self.out.push_str(", ");
                }
                if self.out.len() > MAX_OUTPUT {
                    return None;
                }
                self.bound_lifetimes += 1;
                self.lifetime(1)?;
            }
            self.out.push_str("> ");
        }
        let r = f(self);
        self.bound_lifetimes -= bound;
        r
    }

    fn basic(c: u8) -> Option<&'static str> {
        Some(match c {
            b'a' => "i8", b'b' => "bool", b'c' => "char", b'd' => "f64", b'e' => "str",
            b'f' => "f32", b'h' => "u8", b'i' => "isize", b'j' => "usize", b'l' => "i32",
            b'm' => "u32", b'n' => "i128", b'o' => "u128", b's' => "i16", b't' => "u16",
            b'u' => "()", b'v' => "...", b'x' => "i64", b'y' => "u64", b'z' => "!", b'p' => "_",
            _ => return None,
        })
    }

    fn ty(&mut self) -> Option<()> {
        self.enter()?;
        if self.eat(b'w') {
            self.out.push_str("#[splat] ");
        }
        let c = self.peek()?;
        if let Some(b) = Self::basic(c) {
            self.pos += 1;
            self.out.push_str(b);
            self.depth -= 1;
            return Some(());
        }
        self.pos += 1;
        match c {
            b'R' | b'Q' => {
                self.out.push('&');
                if self.eat(b'L') {
                    let l = self.base62()?;
                    if l != 0 {
                        self.lifetime(l)?;
                        self.out.push(' ');
                    }
                }
                if c == b'Q' {
                    self.out.push_str("mut ");
                }
                self.ty()?;
            }
            b'P' => {
                self.out.push_str("*const ");
                self.ty()?;
            }
            b'O' => {
                self.out.push_str("*mut ");
                self.ty()?;
            }
            b'A' => {
                self.out.push('[');
                self.ty()?;
                self.out.push_str("; ");
                self.konst_value(true)?;
                self.out.push(']');
            }
            b'S' => {
                self.out.push('[');
                self.ty()?;
                self.out.push(']');
            }
            b'T' => {
                self.out.push('(');
                if self.list(", ", |p| p.ty())? == 1 {
                    self.out.push(',');
                }
                self.out.push(')');
            }
            b'F' => self.in_binder(|p| {
                if p.eat(b'U') {
                    p.out.push_str("unsafe ");
                }
                if p.eat(b'K') {
                    if p.eat(b'C') {
                        p.out.push_str("extern \"C\" ");
                    } else {
                        let abi = p.undisambiguated_ident()?;
                        p.out.push_str(&format!("extern \"{}\" ", abi.replace('_', "-")));
                    }
                }
                p.out.push_str("fn(");
                p.list(", ", |p| p.ty())?;
                p.out.push(')');
                if p.peek() == Some(b'u') {
                    p.pos += 1;
                } else {
                    p.out.push_str(" -> ");
                    p.ty()?;
                }
                Some(())
            })?,
            b'D' => {
                self.out.push_str("dyn ");
                self.in_binder(|p| p.list(" + ", |p| p.dyn_trait()).map(|_| ()))?;
                if !self.eat(b'L') {
                    return None;
                }
                let l = self.base62()?;
                if l != 0 {
                    self.out.push_str(" + ");
                    self.lifetime(l)?;
                }
            }
            b'B' => self.backref(|p| p.ty())?,
            _ => {
                self.pos -= 1;
                self.path(false)?;
            }
        }
        self.depth -= 1;
        Some(())
    }

    fn dyn_trait(&mut self) -> Option<()> {
        self.path(false)?;
        let mut first = true;
        while self.eat(b'p') {
            if first && self.out.ends_with('>') {
                self.out.pop();
                self.out.push_str(", ");
            } else if first {
                self.out.push('<');
            } else {
                self.out.push_str(", ");
            }
            first = false;
            let name = self.undisambiguated_ident()?;
            self.out.push_str(&name);
            self.out.push_str(" = ");
            if self.eat(b'K') {
                self.konst()?;
            } else {
                self.ty()?;
            }
        }
        if !first {
            self.out.push('>');
        }
        Some(())
    }

    fn konst(&mut self) -> Option<()> {
        self.konst_value(false)
    }

    fn konst_value(&mut self, in_value: bool) -> Option<()> {
        self.enter()?;
        let c = self.next()?;
        let mut braced = false;
        let mut open_brace = |this: &mut Self| {
            if !in_value {
                braced = true;
                this.out.push('{');
            }
        };
        match c {
            b'p' => self.out.push('_'),
            b'h' | b't' | b'm' | b'y' | b'o' | b'j' => self.konst_uint()?,
            b'a' | b's' | b'l' | b'x' | b'n' | b'i' => {
                if self.eat(b'n') {
                    self.out.push('-');
                }
                self.konst_uint()?;
            }
            b'b' => match self.hex_value()? {
                0 => self.out.push_str("false"),
                1 => self.out.push_str("true"),
                _ => return None,
            },
            b'c' => {
                let ch = char::from_u32(u32::try_from(self.hex_value()?).ok()?)?;
                self.out.push_str(&format!("{ch:?}"));
            }
            b'e' => {
                open_brace(self);
                self.out.push('*');
                self.konst_str()?;
            }
            b'R' | b'Q' => {
                if c == b'R' && self.eat(b'e') {
                    self.konst_str()?;
                } else {
                    open_brace(self);
                    self.out.push('&');
                    if c == b'Q' {
                        self.out.push_str("mut ");
                    }
                    self.konst_value(true)?;
                }
            }
            b'A' => {
                open_brace(self);
                self.out.push('[');
                self.list(", ", |p| p.konst_value(true))?;
                self.out.push(']');
            }
            b'T' => {
                open_brace(self);
                self.out.push('(');
                if self.list(", ", |p| p.konst_value(true))? == 1 {
                    self.out.push(',');
                }
                self.out.push(')');
            }
            b'V' => {
                open_brace(self);
                self.path(true)?;
                match self.next()? {
                    b'U' => {}
                    b'T' => {
                        self.out.push('(');
                        self.list(", ", |p| p.konst_value(true))?;
                        self.out.push(')');
                    }
                    b'S' => {
                        self.out.push_str(" { ");
                        self.list(", ", |p| {
                            p.opt_base62(b's')?;
                            let name = p.undisambiguated_ident()?;
                            p.out.push_str(&name);
                            p.out.push_str(": ");
                            p.konst_value(true)
                        })?;
                        self.out.push_str(" }");
                    }
                    _ => return None,
                }
            }
            b'B' => self.backref(|p| p.konst_value(in_value))?,
            _ => return None,
        }
        if braced {
            self.out.push('}');
        }
        self.depth -= 1;
        Some(())
    }

    fn hex_nibbles(&mut self) -> Option<&str> {
        let start = self.pos;
        loop {
            match self.next()? {
                b'_' => break,
                d if d.is_ascii_hexdigit() => {}
                _ => return None,
            }
        }
        std::str::from_utf8(&self.s[start..self.pos - 1]).ok()
    }

    fn hex_value(&mut self) -> Option<u128> {
        let hex = self.hex_nibbles()?;
        if hex.is_empty() { Some(0) } else { u128::from_str_radix(hex, 16).ok() }
    }

    fn konst_uint(&mut self) -> Option<()> {
        let hex = self.hex_nibbles()?.to_string();
        let digits = hex.trim_start_matches('0');
        let v = if digits.len() > 16 { None } else if digits.is_empty() { Some(0) } else { u64::from_str_radix(digits, 16).ok() };
        match v {
            Some(v) => self.out.push_str(&v.to_string()),
            None => {
                self.out.push_str("0x");
                self.out.push_str(&hex);
            }
        }
        Some(())
    }

    fn konst_str(&mut self) -> Option<()> {
        let hex = self.hex_nibbles()?;
        if hex.len() % 2 != 0 {
            return None;
        }
        let mut bytes = Vec::with_capacity(hex.len() / 2);
        for pair in hex.as_bytes().chunks(2) {
            let hi = (pair[0] as char).to_digit(16)?;
            let lo = (pair[1] as char).to_digit(16)?;
            bytes.push((hi * 16 + lo) as u8);
        }
        let text = String::from_utf8(bytes).ok()?;
        self.out.push_str(&format!("{text:?}"));
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demangle_legacy_and_v0_table() {
        const CASES: &[(&str, &str, Option<&str>)] = &[
            ("_ZN4core3fmt5write17h0123456789abcdefE", "core::fmt::write", Some("core")),
            ("__ZN3std2rt10lang_start17h0123456789abcdefE", "std::rt::lang_start", Some("std")),
            ("_ZN70_$LT$alloc..vec..Vec$LT$T$C$A$GT$$u20$as$u20$core..ops..drop..Drop$GT$4drop17h1111111111111111E", "<alloc::vec::Vec<T,A> as core::ops::drop::Drop>::drop", Some("alloc")),
            ("_ZN58_$LT$alloc..string..String$u20$as$u20$serde..Serialize$GT$9serialize17h2222222222222222E", "<alloc::string::String as serde::Serialize>::serialize", Some("serde")),
            ("_ZN42_$LT$$RF$T$u20$as$u20$core..fmt..Debug$GT$3fmt17h3333333333333333E", "<&T as core::fmt::Debug>::fmt", Some("core")),
            ("_ZN6my_app4main17h0123456789abcdefE.llvm.12345", "my_app::main", Some("my_app")),
            ("_ZN48_$LT$bool$u20$as$u20$demangle_repro..Visible$GT$7visible17h315cd49126f1734fE", "<bool as demangle_repro::Visible>::visible", Some("demangle_repro")),
            ("_ZN3foo3barEv", "_ZN3foo3barEv", None), ("malloc", "malloc", None), ("_main", "_main", None),
            ("_RNvCs1234_7mycrate3foo", "mycrate::foo", Some("mycrate")), ("_RNvNtCs1234_7mycrate3bar3baz", "mycrate::bar::baz", Some("mycrate")),
            ("__RNvCsdjJBDNaxZG_6my_app4main", "my_app::main", Some("my_app")), ("_RNCNvCs1234_7mycrate3foo0", "mycrate::foo::{closure#0}", Some("mycrate")),
            ("_RNCNvCs1234_7mycrate3foos_0", "mycrate::foo::{closure#1}", Some("mycrate")), ("_RNCNvCs1234_7mycrate3foo3bar", "mycrate::foo::{closure:bar#0}", Some("mycrate")),
            ("_RNvNKNvC3foo3bar00", "foo::bar::{K#0}", Some("foo")), ("_RNCNCNvCs1234_7mycrate3foos_00", "mycrate::foo::{closure#1}::{closure#0}", Some("mycrate")),
            ("_RINvCs1234_7mycrate3foohReE", "mycrate::foo::<u8, &str>", Some("mycrate")), ("_RNCINvCs1234_1a1fhE0", "a::f::<u8>::{closure#0}", Some("a")),
            ("_RIIC1TuEhE", "T::<()>::<u8>", Some("T")), ("_RNvMs_Cs1234_7mycrateNtB4_3Foo3new", "<mycrate::Foo>::new", Some("mycrate")),
            ("_RNvXCs1234_3appmNtNtCs5678_4core3fmt5Debug3fmt", "<u32 as core::fmt::Debug>::fmt", Some("app")),
            ("_RINvCs1234_1a1fTlmEE", "a::f::<(i32, u32)>", Some("a")), ("_RINvCs1234_1a1fShE", "a::f::<[u8]>", Some("a")),
            ("_RINvCs1234_1a1fAhj4_E", "a::f::<[u8; 4]>", Some("a")), ("_RINvCs1234_1a1fKe616263_E", "a::f::<{*\"abc\"}>", Some("a")),
            ("_RINvCs1234_1a1fKRe616263_E", "a::f::<\"abc\">", Some("a")), ("_RINvCs1234_1a1fKRh7b_E", "a::f::<{&123}>", Some("a")),
            ("_RINvCs1234_1a1fKQAh1_h2_EE", "a::f::<{&mut [1, 2]}>", Some("a")), ("_RINvCs1234_1a1fKRAh1_h2_EE", "a::f::<{&[1, 2]}>", Some("a")),
            ("_RINvCs1234_1a1fKTh1_b0_EE", "a::f::<{(1, false)}>", Some("a")), ("_RINvCs1234_1a1fKVNtC3foo3BarUE", "a::f::<{foo::Bar}>", Some("a")),
            ("_RINvCs1234_1a1fKVNtC3foo3BarS1sRe616263_2chc78_EE", "a::f::<{foo::Bar { s: \"abc\", ch: 'x' }}>", Some("a")),
            ("_RINvCs1234_1a1fKc2202_E", "a::f::<'∂'>", Some("a")), ("_RINvCs1234_1a1fKoff00ff00ff00ff00ff_E", "a::f::<0xff00ff00ff00ff00ff>", Some("a")),
            ("_RINvCs1234_1a1fFlEuE", "a::f::<fn(i32)>", Some("a")), ("_RINvCs1234_1a1fFKCEmE", "a::f::<extern \"C\" fn() -> u32>", Some("a")),
            ("_RMNvCsiksvdpJ6Jnj_14splat_mangling4mainINtB0_4TypeFwThmEEuE", "<splat_mangling::main::Type<fn(#[splat] (u8, u32))>>", Some("splat_mangling")),
            ("_RMs2_NvCsiksvdpJ6Jnj_14splat_mangling4mainINtB3_4TypePFwTmaEEuE", "<splat_mangling::main::Type<*const fn(#[splat] (u32, i8))>>", Some("splat_mangling")),
            ("_RINvC1a1fFG_RL0_hEuE", "a::f::<for<'a> fn(&'a u8)>", Some("a")), ("_RINvC1a1fFG0_RL0_hRL1_hEuE", "a::f::<for<'a, 'b> fn(&'b u8, &'a u8)>", Some("a")),
            ("_RINvC1a1fDNtC2ab5Traitp1NKj0_EL_E", "a::f::<dyn ab::Trait<N = 0>>", Some("a")),
            ("_RNvCsaypaf2xHbBH_4richu15unicode_caf_lbb", "rich::unicode_café", Some("rich")),
            ("_RNqCs4fqI2P2rA04_11utf8_identsu30____7hkackfecea1cbdathfdh9hlq6y", "utf8_idents::საჭმელად_გემრიელი_სადილი", Some("utf8_idents")),
            ("_RNvNtNtNtNtCs92dm3009vxr_4rand4rngs7adapter9reseeding4fork23FORK_HANDLER_REGISTERED.0.0", "rand::rngs::adapter::reseeding::fork::FORK_HANDLER_REGISTERED.0.0", Some("rand")),
            ("_RNvCs1234_1a3fooCs5678_1b.0", "a::foo.0", Some("a")), ("_RNvCs1234_1a3foo.cold", "a::foo", Some("a")), ("_RNvCs1234_1a3foo.llvm.12345", "a::foo", Some("a")),
            ("_RNvCs1234_7mycra", "_RNvCs1234_7mycra", None), ("_RNvCs1234_18446744073709551615x3foo", "_RNvCs1234_18446744073709551615x3foo", None),
            ("_ZN18446744073709551615xE", "_ZN18446744073709551615xE", None),
        ];
        for &(sym, name, krate) in CASES {
            let d = demangle(sym);
            assert_eq!((d.name.as_str(), d.krate.as_deref()), (name, krate), "{sym}");
        }
    }

    #[test]
    fn v0_blowups_are_bounded() {
        let base62 = |n: usize| -> String {
            if n == 0 { return "_".into(); }
            const D: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
            let (mut x, mut out) = (n - 1, Vec::new());
            while x > 0 || out.is_empty() { out.push(D[x % 62]); x /= 62; }
            out.reverse();
            String::from_utf8(out).unwrap() + "_"
        };
        let chain = |prefix: &str, init: &str, reps: usize, open: &str, close: &str, tail: &str| {
            let mut s = format!("{prefix}{init}");
            let mut prev = prefix.len() - 2;
            for _ in 0..reps {
                let (here, b) = (s.len() - 2, base62(prev));
                s.push_str(&format!("{open}B{b}B{b}{close}"));
                prev = here;
            }
            s + tail
        };
        // Exponential tuple backrefs + repeated big binders inside `impl_path` charging `MAX_STEPS`.
        let binder = format!("FG{}Eu", base62(1_499));
        let ok = demangle(&format!("_RMIC1a{binder}Eh"));
        assert_eq!((ok.name.as_str(), ok.krate.as_deref()), ("<u8>", Some("a")));
        for sym in [
            chain("_RINvCs1234_1a1f", "h", 60, "T", "E", "E"),
            chain("_RMIC1a", &format!("MIC1a{binder}Eh"), 10, "MI", "Eh", "Eh"),
        ] {
            let t = std::time::Instant::now();
            assert_eq!(demangle(&sym).name, sym);
            assert!(t.elapsed() < std::time::Duration::from_secs(2));
        }
        // Punycode length bounds (ASCII prefix, medium fallback, oversized mangled fallback).
        assert!(punycode_decode(&format!("{}_a", "x".repeat(MAX_PUNYCODE_LEN))).is_none());
        let (medium, huge) = ("a".repeat(12_000), "a".repeat(200_000));
        assert!(punycode_decode(&huge).is_none());
        let huge_sym = format!("_RNvCs1234_1au{}_{huge}", huge.len());
        let t = std::time::Instant::now();
        assert_eq!(demangle(&format!("_RNvCs1234_1au{}_{medium}", medium.len())).name, format!("a::{{punycode:{medium}}}"));
        assert_eq!(demangle(&huge_sym).name, huge_sym);
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }
}
