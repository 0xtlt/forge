//! Fast, zero-copy streaming lexer for LLVM text IR (`.ll`).

use crate::ast::IntArray;

/// A single lexed token with its byte offset in the source buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
    pub kind: TokenKind<'a>,
    pub offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind<'a> {
    /// End of input.
    Eof,
    /// Bare keyword, type name, opcode, or unquoted label word (e.g. `define`, `i32`, `if.then`).
    Word(&'a str),
    /// Signed or unsigned decimal integer literal (e.g. `0`, `-1`, `42`).
    Int(&'a str),
    /// Decimal floating-point literal (e.g. `1.000000e+00`, `-0.0`).
    Float(&'a str),
    /// LLVM IEEE hexadecimal float literal (e.g. `0x3FF0000000000000`, `0xK...`, `0xH...`, `0xL...`, `0xM...`, `0xR...`),
    /// or one of the spellings of LLVM 23: `f0x4B800000`, `+inf`, `-qnan`, `+nan(0x5)`, `-snan(0x1)`.
    HexFloat(&'a str),
    /// Double-quoted string literal (slice inside quotes, e.g. `"foo"` -> `foo`).
    StringLit(&'a str),
    /// Byte-string constant literal `c"..."` (slice inside quotes).
    CString(&'a str),
    /// Numbered local identifier `%0`, `%42`.
    LocalId(u32),
    /// Named unquoted local identifier `%foo`, `%struct.Bar` (without leading `%`).
    LocalName(&'a str),
    /// Quoted local identifier `%"foo bar"` (slice inside quotes).
    LocalQuoted(&'a str),
    /// Numbered global identifier `@0`.
    GlobalId(u32),
    /// Named unquoted global identifier `@foo`, `@llvm.memcpy.p0.p0.i64` (without leading `@`).
    GlobalName(&'a str),
    /// Quoted global identifier `@"\01_fopen"` (slice inside quotes).
    GlobalQuoted(&'a str),
    /// Comdat identifier `$foo` or `$"foo"`.
    ComdatIdent(&'a str),
    /// Attribute group reference `#0`, `#14`.
    AttrGroupId(u32),
    /// LLVM 19+ debug record keyword `#dbg_value`, `#dbg_declare`, `#dbg_assign`, `#dbg_label` (without `#`).
    DebugRecord(&'a str),
    /// Numbered metadata node `!0`, `!5214`.
    MetadataId(u32),
    /// Named metadata or attachment `!dbg`, `!tbaa`, `!DILocation`, `!llvm.ident` (without `!`).
    MetadataName(&'a str),
    /// Metadata string `!"clang version ..."` (slice inside quotes).
    MetadataString(&'a str),
    /// Bare `!` (typically followed by `{` for metadata tuples `!{...}`).
    Bang,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `<`
    LAngle,
    /// `>`
    RAngle,
    /// `,`
    Comma,
    /// `=`
    Equals,
    /// `:`
    Colon,
    /// `*`
    Star,
    /// `|`
    Pipe,
    /// `...`
    Ellipsis,
    /// Invalid or unterminated token.
    Error(&'static str),
}

impl TokenKind<'_> {
    /// Is this `other`, a token that is always spelled the same (punctuation, or the end)?
    /// Unlike `==`, this has no text to compare, and is inlined in the parser.
    #[inline(always)]
    pub(crate) fn is(&self, other: TokenKind<'_>) -> bool {
        let same = std::mem::discriminant(self) == std::mem::discriminant(&other);
        debug_assert_eq!(same, *self == other, "{other:?} has a payload");
        same
    }
}

/// Lookup table for characters allowed in LLVM unquoted identifiers (`[-a-zA-Z$._0-9]`).
static IDENT_CHAR: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = matches!(
            i as u8,
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'$'
        );
        i += 1;
    }
    t
};

/// Lookup table for characters allowed in metadata names (`[-a-zA-Z$._0-9\\]`).
static META_CHAR: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = matches!(
            i as u8,
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'$' | b'\\'
        );
        i += 1;
    }
    t
};

#[inline]
fn is_ident(b: u8) -> bool {
    IDENT_CHAR[b as usize]
}

#[inline]
fn is_meta(b: u8) -> bool {
    META_CHAR[b as usize]
}

/// Zero-copy streaming lexer over UTF-8 LLVM text IR.
pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    #[inline]
    pub fn new(src: &'a str) -> Self {
        Self::at(src, 0)
    }

    /// Resume at a token boundary recorded by an earlier lexer on this source.
    pub(crate) fn at(src: &'a str, pos: usize) -> Self {
        debug_assert!(src.is_char_boundary(pos));
        Self { src, bytes: src.as_bytes(), pos }
    }

    #[inline]
    pub fn source(&self) -> &'a str {
        self.src
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Skip whitespace, line comments and inline LLVM 23 annotations.
    #[inline]
    fn skip_ws_and_comments(&mut self) {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut p = self.pos;
        while p < len {
            let b = bytes[p];
            if b <= b' ' {
                p += 1;
            } else if b == b';' {
                p += 1;
                while p < len && bytes[p] != b'\n' {
                    p += 1;
                }
            } else if b == b'/' && bytes.get(p + 1) == Some(&b'*') {
                // Leave an unterminated comment at the invalid opening token.
                let Some(end) = self.src[p + 2..].find("*/") else { break };
                p += end + 4;
            } else {
                break;
            }
        }
        self.pos = p;
    }

    /// Scan a `"..."` quoted literal starting at the opening quote.
    /// LLVM text IR escapes quotes as `\22` rather than `\"`.
    #[inline]
    fn lex_quoted(&mut self) -> Result<&'a str, &'static str> {
        // Caller verified bytes[self.pos] == b'"'
        let start = self.pos + 1;
        let bytes = self.bytes;
        let len = bytes.len();
        let mut p = start;
        while p < len {
            let b = bytes[p];
            if b == b'"' {
                self.pos = p + 1;
                return Ok(&self.src[start..p]);
            }
            if b == b'\n' || b == b'\r' {
                self.pos = p;
                return Err("unterminated string literal");
            }
            p += 1;
        }
        self.pos = len;
        Err("unterminated string literal at EOF")
    }

    /// Try to skip an ignored metadata node just after its opening parenthesis.
    /// Only accept characters that cannot produce a lexer error on their own.
    /// Leave the cursor untouched on unusual tokens, comments or invalid input
    /// so the normal token loop can give the same diagnostic at the same byte.
    pub(crate) fn skip_metadata_body(&mut self, max_depth: usize) -> bool {
        static PLAIN: [bool; 256] = {
            let mut plain = [false; 256];
            let mut i = 0;
            while i < 256 {
                let b = i as u8;
                plain[i] = b <= b' ' || b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'!' | b',' | b':' | b'|' | b'{' | b'}');
                i += 1;
            }
            plain
        };
        let mut scan = Self { ..*self };
        let mut depth = 1;
        while let Some(&b) = scan.bytes.get(scan.pos) {
            if PLAIN[b as usize] {
                scan.pos += 1;
                continue;
            }
            match b {
                b'(' => {
                    depth += 1;
                    if depth > max_depth {
                        return false;
                    }
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        self.pos = scan.pos + 1;
                        return true;
                    }
                }
                b'"' => {
                    if scan.lex_quoted().is_err() {
                        return false;
                    }
                    continue;
                }
                _ => return false,
            }
            scan.pos += 1;
        }
        false
    }

    /// Scan an identifier payload after `%` or `@`.
    #[inline]
    fn lex_prefixed_ident(&mut self, is_global: bool) -> TokenKind<'a> {
        let bytes = self.bytes;
        let len = bytes.len();
        if self.pos >= len {
            return TokenKind::Error("unexpected EOF after identifier prefix");
        }
        let b = bytes[self.pos];
        if b == b'"' {
            return match self.lex_quoted() {
                Ok(s) => {
                    if is_global {
                        TokenKind::GlobalQuoted(s)
                    } else {
                        TokenKind::LocalQuoted(s)
                    }
                }
                Err(e) => TokenKind::Error(e),
            };
        }
        if !is_ident(b) {
            return TokenKind::Error("invalid character after identifier prefix");
        }
        let start = self.pos;
        let mut p = start;
        let mut all_digits = true;
        while p < len && is_ident(bytes[p]) {
            if !bytes[p].is_ascii_digit() {
                all_digits = false;
            }
            p += 1;
        }
        self.pos = p;
        let slice = &self.src[start..p];
        if all_digits
            && let Ok(id) = slice.parse::<u32>()
        {
            return if is_global {
                TokenKind::GlobalId(id)
            } else {
                TokenKind::LocalId(id)
            };
        }
        if is_global {
            TokenKind::GlobalName(slice)
        } else {
            TokenKind::LocalName(slice)
        }
    }

    /// Scan a number (integer, decimal float, IEEE hex float) or a digit-leading label word.
    fn lex_number_or_word(&mut self, start: usize) -> TokenKind<'a> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut p = start;

        let has_sign = bytes[p] == b'-' || bytes[p] == b'+';
        if has_sign {
            p += 1;
        }

        // Hex float literal: 0x..., 0xK..., 0xL..., 0xM..., 0xH..., 0xR...
        if !has_sign
            && p + 1 < len
            && bytes[p] == b'0'
            && (bytes[p + 1] == b'x' || bytes[p + 1] == b'X')
        {
            let mut q = p + 2;
            if q < len && matches!(bytes[q], b'K' | b'L' | b'M' | b'H' | b'R') {
                q += 1;
            }
            let hex_start = q;
            while q < len && bytes[q].is_ascii_hexdigit() {
                q += 1;
            }
            if q > hex_start && (q >= len || !is_ident(bytes[q])) {
                self.pos = q;
                return TokenKind::HexFloat(&self.src[start..q]);
            }
        }

        while p < len && bytes[p].is_ascii_digit() {
            p += 1;
        }

        // Check for decimal float: digits followed by `.` + digits or exponent.
        let mut is_float = false;
        if p < len && bytes[p] == b'.' {
            // Distinguish `1.0` / `1.e+2` from a label like `1.exit:`
            let next = if p + 1 < len { bytes[p + 1] } else { 0 };
            if next.is_ascii_digit() || matches!(next, b'e' | b'E') || !is_ident(next) {
                is_float = true;
                p += 1;
                while p < len && bytes[p].is_ascii_digit() {
                    p += 1;
                }
            }
        }

        if p < len && matches!(bytes[p], b'e' | b'E') {
            let mut q = p + 1;
            if q < len && matches!(bytes[q], b'+' | b'-') {
                q += 1;
            }
            let exp_start = q;
            while q < len && bytes[q].is_ascii_digit() {
                q += 1;
            }
            if q > exp_start {
                is_float = true;
                p = q;
            }
        }

        if is_float {
            // If immediately followed by non-digit ident char (e.g. `1.foo:`), treat as Word.
            if p < len && is_ident(bytes[p]) {
                while p < len && is_ident(bytes[p]) {
                    p += 1;
                }
                self.pos = p;
                return TokenKind::Word(&self.src[start..p]);
            }
            self.pos = p;
            return TokenKind::Float(&self.src[start..p]);
        }

        // If digits are immediately followed by ident chars (e.g. `0a:`, `1.exit:`),
        // scan the whole label word.
        if p < len && is_ident(bytes[p]) {
            while p < len && is_ident(bytes[p]) {
                p += 1;
            }
            self.pos = p;
            return TokenKind::Word(&self.src[start..p]);
        }

        self.pos = p;
        TokenKind::Int(&self.src[start..p])
    }

    /// The elements of an array of integer literals of one width, and its `]`, if that is
    /// what comes next, spelled as LLVM spells it: `i16 5, i16 -1]`. Takes nothing otherwise
    /// (other elements, spaces or comments), and the caller reads the elements one by one.
    pub(crate) fn int_array(&mut self) -> Option<IntArray> {
        let (bits, len) = match self.bytes.get(self.pos..)? {
            [b'i', b'8', b' ', ..] => (8, 3),
            [b'i', b'1', b'6', b' ', ..] => (16, 4),
            [b'i', b'3', b'2', b' ', ..] => (32, 4),
            [b'i', b'6', b'4', b' ', ..] => (64, 4),
            _ => return None,
        };
        let mut bytes = Vec::new();
        let end = match bits {
            8 => int_elements::<1>(self.bytes, self.pos, len, &mut bytes),
            16 => int_elements::<2>(self.bytes, self.pos, len, &mut bytes),
            32 => int_elements::<4>(self.bytes, self.pos, len, &mut bytes),
            _ => int_elements::<8>(self.bytes, self.pos, len, &mut bytes),
        }?;
        self.pos = end;
        Some(IntArray { bits, bytes })
    }

    /// Return the next token from the input stream.
    #[inline]
    pub fn next_token(&mut self) -> Token<'a> {
        self.skip_ws_and_comments();
        let offset = self.pos;
        let bytes = self.bytes;
        let len = bytes.len();
        if offset >= len {
            return Token {
                kind: TokenKind::Eof,
                offset,
            };
        }

        let b = bytes[offset];
        let kind = match b {
            b'(' => {
                self.pos = offset + 1;
                TokenKind::LParen
            }
            b')' => {
                self.pos = offset + 1;
                TokenKind::RParen
            }
            b'[' => {
                self.pos = offset + 1;
                TokenKind::LBracket
            }
            b']' => {
                self.pos = offset + 1;
                TokenKind::RBracket
            }
            b'{' => {
                self.pos = offset + 1;
                TokenKind::LBrace
            }
            b'}' => {
                self.pos = offset + 1;
                TokenKind::RBrace
            }
            b'<' => {
                self.pos = offset + 1;
                TokenKind::LAngle
            }
            b'>' => {
                self.pos = offset + 1;
                TokenKind::RAngle
            }
            b',' => {
                self.pos = offset + 1;
                TokenKind::Comma
            }
            b'=' => {
                self.pos = offset + 1;
                TokenKind::Equals
            }
            b':' => {
                self.pos = offset + 1;
                TokenKind::Colon
            }
            b'*' => {
                self.pos = offset + 1;
                TokenKind::Star
            }
            b'|' => {
                self.pos = offset + 1;
                TokenKind::Pipe
            }
            b'%' => {
                self.pos = offset + 1;
                self.lex_prefixed_ident(false)
            }
            b'@' => {
                self.pos = offset + 1;
                self.lex_prefixed_ident(true)
            }
            b'$' => {
                self.pos = offset + 1;
                if self.pos < len && bytes[self.pos] == b'"' {
                    match self.lex_quoted() {
                        Ok(s) => TokenKind::ComdatIdent(s),
                        Err(e) => TokenKind::Error(e),
                    }
                } else {
                    let start = self.pos;
                    let mut p = start;
                    while p < len && is_ident(bytes[p]) {
                        p += 1;
                    }
                    if p == start {
                        TokenKind::Error("expected identifier after `$`")
                    } else {
                        self.pos = p;
                        TokenKind::ComdatIdent(&self.src[start..p])
                    }
                }
            }
            b'#' => {
                self.pos = offset + 1;
                if self.pos >= len {
                    TokenKind::Error("unexpected EOF after `#`")
                } else if bytes[self.pos].is_ascii_digit() {
                    let start = self.pos;
                    let mut p = start;
                    while p < len && bytes[p].is_ascii_digit() {
                        p += 1;
                    }
                    self.pos = p;
                    match self.src[start..p].parse::<u32>() {
                        Ok(id) => TokenKind::AttrGroupId(id),
                        Err(_) => TokenKind::Error("attribute group id overflow"),
                    }
                } else if bytes[self.pos].is_ascii_alphabetic() || bytes[self.pos] == b'_' {
                    let start = self.pos;
                    let mut p = start;
                    while p < len && (bytes[p].is_ascii_alphanumeric() || bytes[p] == b'_') {
                        p += 1;
                    }
                    self.pos = p;
                    TokenKind::DebugRecord(&self.src[start..p])
                } else {
                    TokenKind::Error("invalid character after `#`")
                }
            }
            b'!' => {
                self.pos = offset + 1;
                if self.pos >= len || bytes[self.pos] == b'{' {
                    TokenKind::Bang
                } else if bytes[self.pos] == b'"' {
                    match self.lex_quoted() {
                        Ok(s) => TokenKind::MetadataString(s),
                        Err(e) => TokenKind::Error(e),
                    }
                } else if is_meta(bytes[self.pos]) {
                    let start = self.pos;
                    let mut p = start;
                    let mut all_digits = true;
                    while p < len && is_meta(bytes[p]) {
                        if !bytes[p].is_ascii_digit() {
                            all_digits = false;
                        }
                        p += 1;
                    }
                    self.pos = p;
                    let slice = &self.src[start..p];
                    if all_digits
                        && let Ok(id) = slice.parse::<u32>()
                    {
                        TokenKind::MetadataId(id)
                    } else {
                        TokenKind::MetadataName(slice)
                    }
                } else {
                    TokenKind::Bang
                }
            }
            b'"' => match self.lex_quoted() {
                Ok(s) => TokenKind::StringLit(s),
                Err(e) => TokenKind::Error(e),
            },
            b'c' if offset + 1 < len && bytes[offset + 1] == b'"' => {
                self.pos = offset + 1;
                match self.lex_quoted() {
                    Ok(s) => TokenKind::CString(s),
                    Err(e) => TokenKind::Error(e),
                }
            }
            b'.' if offset + 2 < len && bytes[offset + 1] == b'.' && bytes[offset + 2] == b'.' => {
                self.pos = offset + 3;
                TokenKind::Ellipsis
            }
            b'0'..=b'9' => self.lex_number_or_word(offset),
            b'-' | b'+' if offset + 1 < len && bytes[offset + 1].is_ascii_digit() => {
                self.lex_number_or_word(offset)
            }
            b'-' | b'+' | b'f' if let Some(end) = special_float(bytes, offset) => {
                self.pos = end;
                TokenKind::HexFloat(&self.src[offset..end])
            }
            _ if is_ident(b) => {
                let mut p = offset + 1;
                while p < len && is_ident(bytes[p]) {
                    p += 1;
                }
                self.pos = p;
                TokenKind::Word(&self.src[offset..p])
            }
            _ => {
                // Advance past at least one UTF-8 character so callers never infinite-loop.
                let ch_len = self.src[offset..].chars().next().map_or(1, char::len_utf8);
                self.pos = offset + ch_len;
                TokenKind::Error("unexpected character")
            }
        };

        Token { kind, offset }
    }
}

/// The end of a floating-point literal of LLVM 23 that starts at `start` and is no decimal
/// number: the bits of the value (`f0x4B800000`), an infinity or a NaN with its sign.
fn special_float(src: &[u8], start: usize) -> Option<usize> {
    let hex = |digits: usize| {
        let len = src[digits..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
        (len > 0).then_some(digits + len)
    };
    let rest = &src[start..];
    let end = if rest.starts_with(b"f0x") {
        hex(start + 3)?
    } else {
        let name = |text: &[u8]| rest[1..].starts_with(text).then_some(start + 1 + text.len());
        if let Some(digits) = name(b"nan(0x").or_else(|| name(b"snan(0x")) {
            let end = hex(digits)?;
            return (src.get(end) == Some(&b')')).then_some(end + 1);
        }
        name(b"inf").or_else(|| name(b"qnan"))?
    };
    // (`f0x12:` is the label of a block.)
    let ends = |b: &u8| !is_ident(*b) && *b != b':';
    src.get(end).is_none_or(ends).then_some(end)
}

/// Reads `i16 5, i16 -1]` from `start`: elements of `N` bytes, whose type is the first `ty`
/// bytes. Gives the position after the `]`. An element keeps its low bits, like any literal.
fn int_elements<const N: usize>(src: &[u8], start: usize, ty: usize, out: &mut Vec<u8>) -> Option<usize> {
    let ty = &src[start..start + ty];
    let mut rest = &src[start..];
    loop {
        rest = rest.strip_prefix(ty)?;
        let negative = rest.first() == Some(&b'-');
        rest = &rest[usize::from(negative)..];
        let mut value = 0u64;
        let mut digits = 0;
        while let Some(d) = rest.get(digits).map(|b| b.wrapping_sub(b'0')).filter(|&d| d < 10) {
            value = value.wrapping_mul(10).wrapping_add(u64::from(d));
            digits += 1;
        }
        // 19 digits always fit in 64 bits.
        if !(1..=19).contains(&digits) {
            return None;
        }
        let value = if negative { value.wrapping_neg() } else { value };
        out.extend_from_slice(&value.to_le_bytes()[..N]);
        rest = match &rest[digits..] {
            [b',', b' ', rest @ ..] => rest,
            [b']', rest @ ..] => return Some(src.len() - rest.len()),
            _ => return None,
        };
    }
}

/// Decode an LLVM escaped string (`\XX` hex escapes, `\\` literal backslash) into raw bytes.
pub fn decode_llvm_bytes(raw: &str) -> Vec<u8> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        if bytes[i] == b'\\' && i + 1 < len {
            if bytes[i + 1] == b'\\' {
                out.push(b'\\');
                i += 2;
                continue;
            }
            if i + 2 < len
                && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
            {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
