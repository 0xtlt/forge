//! Translation phases 1 through 3. Token spellings live once per translation unit.
use crate::Res;
use rustc_hash::FxHashMap;
use std::rc::Rc;
pub type Id = u32;

#[derive(Default)]
pub struct Pool {
    map: FxHashMap<Rc<str>, Id>,
    words: Vec<Rc<str>>,
    pub files: Vec<String>,
}
impl Pool {
    pub fn id(&mut self, s: &str) -> Id {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = self.words.len() as Id;
        let s = Rc::<str>::from(s);
        self.map.insert(s.clone(), id);
        self.words.push(s);
        id
    }
    pub fn find(&self, s: &str) -> Option<Id> {
        self.map.get(s).copied()
    }
    pub fn get(&self, id: Id) -> &str {
        &self.words[id as usize]
    }
    pub fn loc(&self, t: Tok) -> String {
        format!("{}:{}", self.files[t.file as usize], t.line)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tok {
    pub id: Id,
    pub line: u32,
    pub file: u16,
    pub space: bool,
    pub bol: bool,
    // This spelling was seen while its macro was disabled (C11 6.10.3.4).
    pub unavailable: bool,
}
pub fn ident(s: &str) -> bool {
    s.as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
}

// Phase 1 precedes line splicing, including in strings and comments.
// Pasted tokens and text from _Pragma have already passed this phase.
pub fn trigraphs(input: &str) -> std::borrow::Cow<'_, str> {
    let Some(mut i) = input.find("??") else {
        return input.into();
    };
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut start = 0;
    while i + 2 < bytes.len() {
        let c = match &bytes[i..i + 3] {
            b"??=" => '#',
            b"??/" => '\\',
            b"??'" => '^',
            b"??(" => '[',
            b"??)" => ']',
            b"??!" => '|',
            b"??<" => '{',
            b"??>" => '}',
            b"??-" => '~',
            _ => {
                i += 1;
                continue;
            }
        };
        out.push_str(&input[start..i]);
        out.push(c);
        i += 3;
        start = i;
    }
    out.push_str(&input[start..]);
    out.into()
}

/// Normalize physical line endings and remove continuations. Offsets in
/// the result keep __LINE__ and diagnostics on the original physical line.
fn lines<'a>(input: &'a str, spliced: &mut Vec<usize>) -> std::borrow::Cow<'a, str> {
    let b = input.as_bytes();
    let has_cr = input.contains('\r');
    let mut clean = String::new();
    let (mut start, mut pos) = (0, 0);
    while let Some(off) = if has_cr {
        input[pos..].find(['\\', '\r'])
    } else {
        input[pos..].find('\\')
    } {
        let at = pos + off;
        let slash = b[at] == b'\\';
        pos = at;
        if slash {
            pos += 1;
            while matches!(b.get(pos), Some(b' ' | b'\t' | 0x0b | 0x0c)) {
                pos += 1;
            }
            if !matches!(b.get(pos), Some(b'\r' | b'\n')) {
                continue;
            }
        }
        if start == 0 {
            clean.reserve_exact(input.len());
        }
        clean.push_str(&input[start..at]);
        let lf_cr = b[pos] == b'\n' && b.get(pos + 1) == Some(&b'\r');
        let cr_lf = b[pos] == b'\r' && b.get(pos + 1) == Some(&b'\n');
        pos += 1 + usize::from(lf_cr || cr_lf);
        if slash {
            spliced.push(clean.len());
            // Clang consumes LF-CR together after a backslash but counts
            // two lines unless the CR starts a following CR-LF pair.
            if lf_cr && b.get(pos) != Some(&b'\n') {
                spliced.push(clean.len());
            }
        } else {
            clean.push('\n');
        }
        start = pos;
    }
    if start == 0 {
        return input.into();
    }
    clean.push_str(&input[start..]);
    clean.into()
}

pub fn lex(pool: &mut Pool, file: u16, input: &str) -> Res<Vec<Tok>> {
    let mut spliced = Vec::new();
    let clean = lines(input, &mut spliced);
    let input = clean.as_ref();
    let b = input.as_bytes();
    let (mut i, mut line, mut next, mut bol, mut space) = (0, 1, 0, true, false);
    // Punctuation, small digits and one-letter names account for much of
    // a source file. Look up each single byte in the pool only once.
    let mut single = [None; 128];
    let mut out = Vec::with_capacity(b.len() / 3);
    while i < b.len() {
        while spliced.get(next).is_some_and(|&p| p <= i) {
            next += 1;
            line += 1;
        }
        let start = i;
        let c = b[i];
        i += 1;
        if c.is_ascii_whitespace() {
            if c == b'\n' {
                bol = true;
                line += 1;
            }
            space = true;
            continue;
        }
        if c == b'/' && b.get(i) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            space = true;
            continue;
        }
        if c == b'/' && b.get(i) == Some(&b'*') {
            i += 1;
            while i + 1 < b.len() && &b[i..i + 2] != b"*/" {
                if b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            if i + 1 >= b.len() {
                fail!("{}:{line}: unterminated comment", pool.files[file as usize]);
            }
            i += 2;
            space = true;
            continue;
        }
        if c == b'"' || c == b'\'' {
            loop {
                if i >= b.len() || b[i] == b'\n' {
                    fail!("{}:{line}: unterminated literal", pool.files[file as usize]);
                }
                if b[i] == c {
                    i += 1;
                    break;
                }
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
        } else if c.is_ascii_alphabetic() || c == b'_' {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
        } else if c.is_ascii_digit() || (c == b'.' && b.get(i).is_some_and(u8::is_ascii_digit)) {
            while i < b.len()
                && (b[i].is_ascii_alphanumeric()
                    || matches!(b[i], b'.' | b'_')
                    || (b[i] == b'\'' && b.get(i + 1).is_some_and(u8::is_ascii_alphanumeric))
                    || (matches!(b[i], b'+' | b'-')
                        && matches!(b[i - 1], b'e' | b'E' | b'p' | b'P')))
            {
                i += 1;
            }
        } else if !c.is_ascii() || c == 0 {
            fail!(
                "{}:{line}: unsupported source character",
                pool.files[file as usize]
            );
        } else if matches!(b.get(start..start + 3), Some(b"..." | b"<<=" | b">>=")) {
            i += 2;
        } else if matches!(
            b.get(start..start + 2),
            Some(
                b"##"
                    | b"->"
                    | b"++"
                    | b"--"
                    | b"<<"
                    | b">>"
                    | b"<="
                    | b">="
                    | b"=="
                    | b"!="
                    | b"&&"
                    | b"||"
                    | b"+="
                    | b"-="
                    | b"*="
                    | b"/="
                    | b"%="
                    | b"&="
                    | b"|="
                    | b"^="
            )
        ) {
            i += 1;
        }
        let spelling = &input[start..i];
        let id = if spelling.len() == 1 {
            *single[c as usize].get_or_insert_with(|| pool.id(spelling))
        } else {
            pool.id(spelling)
        };
        out.push(Tok {
            id,
            file,
            line,
            space,
            bol,
            unavailable: false,
        });
        bol = false;
        space = false;
    }
    Ok(out)
}

pub fn literal(s: &str) -> Res<Vec<u8>> {
    let mut x = s.as_bytes()[1..s.len() - 1].iter().copied().peekable();
    let mut data = Vec::new();
    while let Some(c) = x.next() {
        let c = if c != b'\\' {
            c
        } else {
            match x.next().ok_or("short escape")? {
                b'n' => 10,
                b't' => 9,
                b'r' => 13,
                b'b' => 8,
                b'f' => 12,
                b'a' => 7,
                b'v' => 11,
                c @ (b'\\' | b'\'' | b'"' | b'?') => c,
                c @ (b'0'..=b'7' | b'x') => {
                    let radix = if c == b'x' { 16 } else { 8 };
                    let mut n = if radix == 8 { (c - b'0') as u32 } else { 0 };
                    let mut k = 0;
                    while let Some(d) = x.peek().and_then(|&v| (v as char).to_digit(radix)) {
                        n = n * radix + d;
                        if n > 255 {
                            fail!("escape out of range");
                        }
                        x.next();
                        k += 1;
                        if radix == 8 && k == 2 {
                            break;
                        }
                    }
                    if radix == 16 && k == 0 {
                        fail!("invalid hex escape");
                    }
                    n as u8
                }
                _ => fail!("unsupported escape in {s}"),
            }
        };
        data.push(c);
    }
    Ok(data)
}
// Keep the spelling for token pasting and stringizing. Strip separators
// only when converting a number, after skipped branches have disappeared.
pub fn digits(s: &str, c23: bool) -> Res<std::borrow::Cow<'_, str>> {
    if !s.contains('\'') {
        return Ok(s.into());
    }
    let hex = s.starts_with("0x") || s.starts_with("0X");
    let exponent = if hex { s.find(['p', 'P']) } else { None };
    for (i, _) in s.match_indices('\'') {
        let valid = |d: u8| {
            if hex && exponent.is_none_or(|e| i < e) {
                d.is_ascii_hexdigit()
            } else {
                d.is_ascii_digit()
            }
        };
        if !c23
            || i == 0
            || !valid(s.as_bytes()[i - 1])
            || !s.as_bytes().get(i + 1).is_some_and(|&d| valid(d))
        {
            fail!("invalid digit separator in {s}");
        }
    }
    Ok(s.replace('\'', "").into())
}
pub fn number(s: &str) -> Res<(u64, bool, bool)> {
    let body = s.trim_end_matches(['u', 'U', 'l', 'L']);
    let suffix = &s[body.len()..];
    // U may come before or after a length suffix, but the two letters
    // of a long long suffix must have the same case (C11 6.4.4.1).
    let length = suffix
        .strip_prefix(['u', 'U'])
        .or_else(|| suffix.strip_suffix(['u', 'U']))
        .unwrap_or(suffix);
    let unsigned = length.len() != suffix.len();
    if !matches!(length, "" | "l" | "L" | "ll" | "LL") {
        fail!("invalid integer suffix in {s}");
    }
    let (d, r) = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        (h, 16)
    } else if let Some(b) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        (b, 2)
    } else if body.starts_with('0') {
        (body, 8)
    } else {
        (body, 10)
    };
    let n = u64::from_str_radix(d, r).map_err(|_| format!("invalid or unsupported integer {s}"))?;
    let wide =
        !length.is_empty() || n > u32::MAX as u64 || (r == 10 && !unsigned && n > i32::MAX as u64);
    let unsigned = unsigned || n > i64::MAX as u64 || (!wide && n > i32::MAX as u64);
    Ok((n, unsigned, wide))
}

pub fn prec(s: &str) -> u8 {
    match s {
        "," => 1,
        "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" => 2,
        "?" => 3,
        "||" => 4,
        "&&" => 5,
        "|" => 6,
        "^" => 7,
        "&" => 8,
        "==" | "!=" => 9,
        "<" | ">" | "<=" | ">=" => 10,
        "<<" | ">>" => 11,
        "+" | "-" => 12,
        "*" | "/" | "%" => 13,
        _ => 0,
    }
}

// Round hexadecimal literals directly to the destination precision, including
// subnormals. Keep one sticky bit for all digits below the leading 60 bits.
pub fn hex_float(text: &str, single: bool) -> Option<f64> {
    let (mantissa, power) = text.get(2..)?.split_once(['p', 'P'])?;
    let mut exp = power.parse::<i32>().ok()? as i64;
    let mut fraction = false;
    let mut digits = false;
    let mut value = 0u64;
    for c in mantissa.chars() {
        if c == '.' && !fraction {
            fraction = true;
            continue;
        }
        let d = u64::from(c.to_digit(16)?);
        digits = true;
        if fraction {
            exp -= 4;
        }
        if value < 1 << 56 {
            value = (value << 4) | d;
        } else {
            value |= u64::from(d != 0);
            exp += 4;
        }
    }
    if !digits {
        return None;
    }
    if value == 0 {
        return Some(0.0);
    }
    let (bits, bias) = if single { (23, 127) } else { (52, 1023) };
    let top = i64::from(value.ilog2());
    let exponent = exp + top;
    if exponent > bias {
        return Some(f64::INFINITY);
    }
    let field = (exponent + bias).max(1);
    let shift = field - bias - bits - exp;
    let rounded = if shift <= 0 {
        value << -shift
    } else if shift > 63 {
        0
    } else {
        let half = 1u64 << (shift - 1);
        let low = value & ((half << 1) - 1);
        let high = value >> shift;
        high + u64::from(low > half || (low == half && high & 1 != 0))
    };
    let raw = (((field - 1) as u64) << bits) + rounded;
    Some(if single {
        f32::from_bits(raw as u32) as f64
    } else {
        f64::from_bits(raw)
    })
}
