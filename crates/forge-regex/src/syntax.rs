//! Parse and bound the program before expanding any counted repetition.
use crate::class::{Class, Ranges};
use crate::Error;

const MAX_PATTERN: usize = 64 * 1024;
const MAX_PROGRAM: usize = 32 * 1024;
const MAX_RANGES: usize = 256 * 1024;
const MAX_DEPTH: usize = 64;
const MAX_GROUPS: usize = 256;

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Look {
    Start,
    End,
    LineStart(bool),
    LineEnd(bool),
    Word(Boundary, bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Boundary {
    Both,
    Neither,
    Start,
    End,
    StartHalf,
    EndHalf,
}

#[derive(Debug)]
pub(crate) enum Kind {
    Literal(char),
    Class(usize),
    Assert(Look),
    Seq(Vec<Expr>),
    Alt(Vec<Expr>),
    Capture(usize, Box<Expr>),
    Repeat {
        body: Box<Expr>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
    },
}

#[derive(Debug)]
pub(crate) struct Expr {
    pub kind: Kind,
    pub width: Option<usize>,
    size: usize,
    depth: usize,
}

impl Expr {
    pub fn nullable(&self) -> bool {
        match &self.kind {
            Kind::Literal(_) | Kind::Class(_) => false,
            Kind::Assert(_) => true,
            Kind::Seq(nodes) => nodes.iter().all(Expr::nullable),
            Kind::Alt(arms) => arms.iter().any(Expr::nullable),
            Kind::Capture(_, sub) => sub.nullable(),
            Kind::Repeat { body, min, .. } => *min == 0 || body.nullable(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Parsed {
    pub root: Expr,
    pub classes: Vec<Class>,
    pub names: Vec<Option<String>>,
}

const I: u8 = 1;
const M: u8 = 2;
const S: u8 = 4;
const X: u8 = 8;
const UNGREEDY: u8 = 16;
const UNICODE: u8 = 32;
const CRLF: u8 = 64;

struct Parser<'a> {
    text: &'a str,
    pos: usize,
    flags: u8,
    names: Vec<Option<String>>,
    classes: Vec<Class>,
    ranges_left: usize,
}

enum Atom {
    Char(char),
    Set(Ranges),
    Assert(Look),
}

pub(crate) fn parse(text: &str) -> Result<Parsed> {
    if text.len() > MAX_PATTERN {
        return Err(Error::new(0, "pattern exceeds 64 KiB"));
    }
    let mut p = Parser {
        text,
        pos: 0,
        flags: UNICODE,
        names: vec![None],
        classes: Vec::new(),
        ranges_left: MAX_RANGES,
    };
    let root = p.expression(0)?;
    if p.peek().is_some() {
        return Err(p.error("unmatched closing parenthesis"));
    }
    Ok(Parsed {
        root,
        classes: p.classes,
        names: p.names,
    })
}

impl<'a> Parser<'a> {
    fn error(&self, message: &'static str) -> Error {
        Error::new(self.pos, message)
    }

    fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }
    fn rest(&self) -> &'a str {
        &self.text[self.pos..]
    }
    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() != Some(c) {
            return false;
        }
        self.bump();
        true
    }

    fn skip(&mut self) {
        if !self.has(X) {
            return;
        }
        loop {
            self.whitespace();
            if !self.eat('#') {
                break;
            }
            self.pos += self.rest().find('\n').unwrap_or(self.rest().len());
        }
    }

    fn whitespace(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.bump();
        }
    }

    fn node(&self, kind: Kind) -> Result<Expr> {
        let (size, depth, width) = match &kind {
            Kind::Literal(c) => (1, 0, Some(c.len_utf8())),
            Kind::Class(id) => (1, 0, self.classes[*id].width()),
            Kind::Assert(_) => (1, 0, Some(0)),
            Kind::Capture(_, body) => (body.size + 2, body.depth + 1, body.width),
            Kind::Repeat { body, min, max, .. } => {
                let copies = max.unwrap_or((*min).max(1));
                let width = if *max == Some(*min) {
                    body.width.map(|w| w.saturating_mul(*min))
                } else if body.width == Some(0) {
                    Some(0)
                } else {
                    None
                };
                let overhead = max.map_or(if *min == 0 { 2 } else { 1 }, |n| n - min);
                (
                    body.size.saturating_mul(copies).saturating_add(overhead),
                    body.depth + 1,
                    width,
                )
            }
            Kind::Seq(nodes) | Kind::Alt(nodes) => {
                let alt = matches!(kind, Kind::Alt(_));
                let mut size = if alt {
                    nodes.len().saturating_sub(1)
                } else {
                    0
                };
                let mut depth = 0;
                let mut width = if alt {
                    nodes.first().and_then(|n| n.width)
                } else {
                    Some(0)
                };
                for n in nodes {
                    size = size.saturating_add(n.size);
                    depth = depth.max(n.depth + 1);
                    width = if alt {
                        width.filter(|_| width == n.width)
                    } else {
                        width.zip(n.width).map(|(a, b)| a.saturating_add(b))
                    };
                }
                (size, depth, width)
            }
        };
        // Charge empty expressions as well. A tree of nested {n} around
        // empty groups must not do unbounded work during lowering.
        if size >= MAX_PROGRAM {
            return Err(self.error("compiled program exceeds size limit"));
        }
        if depth > MAX_DEPTH {
            return Err(self.error("expression nesting limit exceeded"));
        }
        Ok(Expr {
            kind,
            size: size.max(1),
            depth,
            width,
        })
    }

    fn sequence(&self, mut nodes: Vec<Expr>) -> Result<Expr> {
        if nodes.len() == 1 {
            Ok(nodes.pop().unwrap())
        } else {
            self.node(Kind::Seq(nodes))
        }
    }

    fn expression(&mut self, depth: usize) -> Result<Expr> {
        if depth > MAX_DEPTH {
            return Err(self.error("group nesting limit exceeded"));
        }
        let mut arms = Vec::new();
        let mut seq = Vec::new();
        loop {
            self.skip();
            let ch = match self.peek() {
                None | Some(')') => break,
                Some(c) => c,
            };
            self.bump();
            let mut expr = match ch {
                '|' => {
                    arms.push(self.sequence(std::mem::take(&mut seq))?);
                    continue;
                }
                '(' => match self.group(depth + 1)? {
                    Some(expr) => expr,
                    None => continue,
                },
                '*' | '+' | '?' | '{' => return Err(self.error("repetition without expression")),
                '[' => {
                    let set = self.class(depth + 1)?;
                    self.set(set)?
                }
                '.' => {
                    let mut excluded = if self.has(S) {
                        Ranges::default()
                    } else {
                        Ranges::literal('\n')
                    };
                    if !self.has(S) && self.has(CRLF) {
                        excluded.0.push((13, 13));
                    }
                    excluded.negate();
                    self.set(excluded)?
                }
                '^' => self.node(Kind::Assert(if self.has(M) {
                    Look::LineStart(self.has(CRLF))
                } else {
                    Look::Start
                }))?,
                '$' => self.node(Kind::Assert(if self.has(M) {
                    Look::LineEnd(self.has(CRLF))
                } else {
                    Look::End
                }))?,
                _ => match if ch == '\\' {
                    self.escape(false)?
                } else {
                    Atom::Char(ch)
                } {
                    Atom::Char(c) if self.has(I) => {
                        let mut set = Ranges::literal(c);
                        set.fold(self.has(UNICODE));
                        self.set(set)?
                    }
                    Atom::Char(c) => self.node(Kind::Literal(c))?,
                    Atom::Set(set) => self.set(set)?,
                    Atom::Assert(look) => self.node(Kind::Assert(look))?,
                },
            };
            loop {
                self.skip();
                let (min, max) = match self.peek() {
                    Some('*') => {
                        self.bump();
                        (0, None)
                    }
                    Some('+') => {
                        self.bump();
                        (1, None)
                    }
                    Some('?') => {
                        self.bump();
                        (0, Some(1))
                    }
                    Some('{') => self.bounds()?,
                    _ => break,
                };
                self.skip();
                let greedy = self.eat('?') == self.has(UNGREEDY);
                expr = self.node(Kind::Repeat {
                    body: Box::new(expr),
                    min,
                    max,
                    greedy,
                })?;
            }
            seq.push(expr);
        }
        let last = self.sequence(seq)?;
        if arms.is_empty() {
            return Ok(last);
        }
        arms.push(last);
        self.node(Kind::Alt(arms))
    }

    fn decimal(&mut self) -> Result<usize> {
        self.whitespace();
        self.skip();
        let mut n = 0;
        let mut digits = 0;
        while let Some(d) = self.peek().and_then(|c| c.to_digit(10)) {
            self.bump();
            n = n * 10 + d as usize;
            if n >= MAX_PROGRAM {
                return Err(self.error("repetition exceeds program size limit"));
            }
            digits += 1;
            self.skip();
        }
        if digits == 0 {
            return Err(self.error("invalid repetition count"));
        }
        self.whitespace();
        Ok(n)
    }

    fn bounds(&mut self) -> Result<(usize, Option<usize>)> {
        self.bump();
        let min = self.decimal()?;
        let max = if self.eat(',') {
            self.skip();
            if self.peek() == Some('}') {
                None
            } else {
                Some(self.decimal()?)
            }
        } else {
            Some(min)
        };
        if !self.eat('}') {
            return Err(self.error("unclosed repetition"));
        }
        if max.is_some_and(|n| n < min) {
            return Err(self.error("reversed repetition range"));
        }
        Ok((min, max))
    }

    fn group(&mut self, depth: usize) -> Result<Option<Expr>> {
        let old_flags = self.flags;
        let mut name = None;
        let mut capture = true;
        if self.eat('?') {
            if self.rest().starts_with(['=', '!'])
                || self.rest().starts_with("<=")
                || self.rest().starts_with("<!")
            {
                return Err(self.error("lookaround is not supported"));
            }
            if self.rest().starts_with("P=") {
                return Err(self.error("backreferences are not supported"));
            }
            if self.rest().starts_with("P<") || self.peek() == Some('<') {
                self.eat('P');
                self.bump();
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if c == '>' {
                        break;
                    }
                    if !(c == '_'
                        || c.is_alphabetic()
                        || (self.pos > start && (c.is_numeric() || ".[]".contains(c))))
                    {
                        return Err(self.error("invalid capture name"));
                    }
                    self.bump();
                }
                let s = &self.text[start..self.pos];
                if s.is_empty() || !self.eat('>') {
                    return Err(self.error("empty or unclosed capture name"));
                }
                if self.names.iter().any(|n| n.as_deref() == Some(s)) {
                    return Err(self.error("duplicate capture name"));
                }
                name = Some(s.to_owned());
            } else {
                capture = false;
                if !self.eat(':') && self.flags()? {
                    return Ok(None);
                }
            }
        }
        let index = self.names.len();
        if capture {
            if index > MAX_GROUPS {
                return Err(self.error("capture group limit exceeded"));
            }
            self.names.push(name);
        }
        let body = self.expression(depth)?;
        if !self.eat(')') {
            return Err(self.error("unclosed group"));
        }
        self.flags = old_flags;
        if capture {
            self.node(Kind::Capture(index, Box::new(body))).map(Some)
        } else {
            Ok(Some(body))
        }
    }

    // True means a bare flag change for the remainder of this group.
    fn flags(&mut self) -> Result<bool> {
        let (mut seen, mut neg, mut dangling) = (0, false, false);
        loop {
            let c = self
                .bump()
                .ok_or_else(|| self.error("unclosed inline flags"))?;
            let bit = match c {
                'i' => I,
                'm' => M,
                's' => S,
                'x' => X,
                'U' => UNGREEDY,
                'u' => UNICODE,
                'R' => CRLF,
                '-' if !neg => {
                    neg = true;
                    dangling = true;
                    continue;
                }
                ':' | ')' if seen != 0 && !dangling => return Ok(c == ')'),
                _ => return Err(self.error("invalid or unsupported inline flags")),
            };
            if seen & bit != 0 {
                return Err(self.error("duplicate inline flag"));
            }
            dangling = false;
            seen |= bit;
            if neg {
                self.flags &= !bit;
            } else {
                self.flags |= bit;
            }
        }
    }

    fn hex(&mut self, width: usize) -> Result<char> {
        self.skip();
        let braces = self.eat('{');
        let mut value = 0u32;
        let mut digits = 0;
        loop {
            self.skip();
            if braces && self.eat('}') {
                break;
            }
            let digit = self
                .bump()
                .and_then(|d| d.to_digit(16))
                .ok_or_else(|| self.error("invalid hexadecimal escape"))?;
            value = value
                .checked_mul(16)
                .and_then(|v| v.checked_add(digit))
                .ok_or_else(|| self.error("Unicode escape out of range"))?;
            digits += 1;
            if !braces && digits == width {
                break;
            }
        }
        if digits == 0 {
            return Err(self.error("empty hexadecimal escape"));
        }
        if !self.has(UNICODE) && value >= 128 && width == 2 {
            return Err(self.error("escape can match invalid UTF-8"));
        }
        char::from_u32(value).ok_or_else(|| self.error("invalid Unicode scalar"))
    }

    fn escape(&mut self, in_class: bool) -> Result<Atom> {
        let c = self
            .bump()
            .ok_or_else(|| self.error("trailing backslash"))?;
        let unicode = self.has(UNICODE);
        let literal = match c {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'a' => '\x07',
            'f' => '\x0c',
            'v' => '\x0b',
            'x' => self.hex(2)?,
            'u' => self.hex(4)?,
            'U' => self.hex(8)?,
            '0'..='9' | 'k' | 'g' => return Err(self.error("backreferences are not supported")),
            's' | 'S' | 'd' | 'D' | 'w' | 'W' => {
                return Ok(Atom::Set(Ranges::shorthand(c, unicode)))
            }
            'p' | 'P' if unicode => {
                let name = if self.eat('{') {
                    let len = self
                        .rest()
                        .find('}')
                        .ok_or_else(|| self.error("unclosed Unicode property"))?;
                    let name = &self.rest()[..len];
                    self.pos += len + 1;
                    name
                } else {
                    let start = self.pos;
                    self.bump();
                    &self.text[start..self.pos]
                };
                let mut set = Ranges::property(name)
                    .ok_or_else(|| self.error("unknown or unsupported Unicode property"))?;
                if self.has(I) {
                    set.fold(true);
                }
                if c == 'P' {
                    set.negate();
                }
                return Ok(Atom::Set(set));
            }
            'A' if !in_class => return Ok(Atom::Assert(Look::Start)),
            'z' if !in_class => return Ok(Atom::Assert(Look::End)),
            'b' | 'B' | '<' | '>' if !in_class => {
                let mut kind = match c {
                    'b' => Boundary::Both,
                    'B' => Boundary::Neither,
                    '<' => Boundary::Start,
                    _ => Boundary::End,
                };
                if c == 'b' {
                    for (token, boundary) in [
                        ("{start}", Boundary::Start),
                        ("{end}", Boundary::End),
                        ("{start-half}", Boundary::StartHalf),
                        ("{end-half}", Boundary::EndHalf),
                    ] {
                        if self.rest().starts_with(token) {
                            self.pos += token.len();
                            kind = boundary;
                            break;
                        }
                    }
                }
                return Ok(Atom::Assert(Look::Word(kind, unicode)));
            }
            '<' | '>' => return Err(self.error("word assertion inside character class")),
            _ if c.is_ascii_punctuation() || c.is_ascii_whitespace() => c,
            _ => return Err(self.error("unrecognized escape")),
        };
        Ok(Atom::Char(literal))
    }

    fn charge(&mut self, n: usize) -> Result<()> {
        self.ranges_left = self
            .ranges_left
            .checked_sub(n)
            .ok_or_else(|| self.error("character class size limit exceeded"))?;
        Ok(())
    }

    fn set(&mut self, ranges: Ranges) -> Result<Expr> {
        if !self.has(UNICODE) && ranges.0.iter().any(|&(_, hi)| hi >= 128) {
            return Err(self.error("class can match invalid UTF-8"));
        }
        if let &[(lo, hi)] = ranges.0.as_slice() {
            if lo == hi {
                if let Some(ch) = char::from_u32(lo) {
                    return self.node(Kind::Literal(ch));
                }
            }
        }
        self.charge(ranges.0.len())?;
        let id = self.classes.len();
        self.classes.push(Class::new(ranges));
        self.node(Kind::Class(id))
    }

    fn class_atom(&mut self, depth: usize) -> Result<Atom> {
        match self.bump() {
            Some('\\') => self.escape(true),
            Some('[') => {
                // Only a recognized [:name:] denotes a POSIX class. Other
                // bracket expressions, including a leading colon, can nest.
                if let Some(tail) = self.rest().strip_prefix(':') {
                    let name = tail.strip_prefix('^').unwrap_or(tail);
                    let len = name.bytes().take_while(u8::is_ascii_alphabetic).count();
                    if name[len..].starts_with(":]") {
                        if let Some(mut set) = Ranges::ascii(&name[..len]) {
                            let invert = tail.starts_with('^');
                            self.pos += 3 + usize::from(invert) + len;
                            if self.has(I) {
                                set.fold(self.has(UNICODE));
                            }
                            if invert {
                                set.negate();
                            }
                            return Ok(Atom::Set(set));
                        }
                    }
                }
                self.class(depth + 1).map(Atom::Set)
            }
            Some(c) => Ok(Atom::Char(c)),
            None => Err(self.error("unclosed character class")),
        }
    }

    fn class(&mut self, depth: usize) -> Result<Ranges> {
        if depth > MAX_DEPTH {
            return Err(self.error("class nesting limit exceeded"));
        }
        self.skip();
        let invert = self.eat('^');
        self.skip();
        let mut lhs = Ranges::default();
        let mut op = None;
        let mut part = Ranges::default();
        while self.eat('-') {
            part.0.push((45, 45));
            self.skip();
        }
        if part.0.is_empty() && self.eat(']') {
            part.0.push((93, 93));
        }
        loop {
            self.skip();
            let next_op = ["&&", "--", "~~"]
                .into_iter()
                .find(|s| self.rest().starts_with(s));
            if self.peek() == Some(']') || next_op.is_some() {
                part.normalize();
                if self.has(I) {
                    part.fold(self.has(UNICODE));
                }
                if let Some(o) = op {
                    lhs.combine(o, part);
                } else {
                    lhs = part;
                }
                if self.eat(']') {
                    break;
                }
                op = self.peek();
                self.pos += 2;
                part = Ranges::default();
                continue;
            }
            let nested = self.peek() == Some('[');
            let atom = self.class_atom(depth)?;
            self.skip();
            if !nested && self.peek() == Some('-') && !self.rest().starts_with("--") {
                self.bump();
                self.skip();
                if self.peek() != Some(']') {
                    let end = self.class_atom(depth)?;
                    let (Atom::Char(a), Atom::Char(b)) = (atom, end) else {
                        return Err(self.error("range endpoints must be literals"));
                    };
                    if a > b {
                        return Err(self.error("reversed character range"));
                    }
                    part.0.push((a as u32, b as u32));
                    continue;
                }
                part.0.push((45, 45));
            }
            match atom {
                Atom::Char(c) => part.0.push((c as u32, c as u32)),
                Atom::Set(mut set) => {
                    self.charge(set.0.len())?;
                    part.0.append(&mut set.0);
                }
                Atom::Assert(_) => return Err(self.error("assertion inside character class")),
            }
        }
        if invert {
            lhs.negate();
        }
        Ok(lhs)
    }
}
