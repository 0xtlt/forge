//! Thompson program. A split always lists its higher-priority edge first.
//! Both engines take the same ordered epsilon closure at a UTF-8 boundary.
use crate::class::{is_word, Class};
use crate::syntax::{Boundary, Expr, Kind, Look};

pub(crate) const EDGE: u8 = 1;
const LF: u8 = 2;
const CR: u8 = 4;
pub(crate) const WORD: u8 = 8;
const ASCII_WORD: u8 = 16;

impl Look {
    fn mask(self) -> u8 {
        match self {
            Self::Start | Self::End => EDGE,
            Self::LineStart(crlf) | Self::LineEnd(crlf) => EDGE | LF | if crlf { CR } else { 0 },
            Self::Word(_, true) => WORD,
            Self::Word(_, false) => ASCII_WORD,
        }
    }

    pub fn matches(self, left: u8, right: u8) -> bool {
        match self {
            Self::Start => left & EDGE != 0,
            Self::End => right & EDGE != 0,
            Self::LineStart(crlf) => {
                left & (EDGE | LF) != 0 || (crlf && left & CR != 0 && right & LF == 0)
            }
            Self::LineEnd(crlf) => {
                right & EDGE != 0
                    || (right & LF != 0 && (!crlf || left & CR == 0))
                    || (crlf && right & CR != 0)
            }
            Self::Word(kind, unicode) => {
                let mask = if unicode { WORD } else { ASCII_WORD };
                let (l, r) = (left & mask != 0, right & mask != 0);
                match kind {
                    Boundary::Both => l != r,
                    Boundary::Neither => l == r,
                    Boundary::Start => !l && r,
                    Boundary::End => l && !r,
                    Boundary::StartHalf => !l,
                    Boundary::EndHalf => !r,
                }
            }
        }
    }
}

#[inline]
pub(crate) fn context(ch: Option<char>, mask: u8) -> u8 {
    if mask == 0 {
        return 0;
    }
    let bits = match ch {
        None => EDGE,
        Some('\n') => LF,
        Some('\r') => CR,
        Some(c) if c.is_ascii_alphanumeric() || c == '_' => WORD | ASCII_WORD,
        Some(c) if mask & WORD != 0 && !c.is_ascii() && is_word(c) => WORD,
        _ => 0,
    };
    bits & mask
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Test {
    Literal(char),
    Class(usize),
}

impl Test {
    #[inline]
    pub fn accepts(self, c: char, classes: &[Class]) -> bool {
        match self {
            Self::Literal(ch) => ch == c,
            Self::Class(id) => classes[id].contains(c),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Inst {
    Consume(Test, usize),
    Split(usize, usize),
    Assert(Look, usize),
    Save(usize, usize),
    Match,
}

#[derive(Debug)]
pub(crate) struct Program {
    pub code: Vec<Inst>,
    pub start: usize,
    pub mask: u8,
    pub reverse: bool,
}

impl Program {
    pub fn compile(root: &Expr, reverse: bool) -> Self {
        let mut p = Self {
            code: vec![Inst::Match],
            start: 0,
            mask: 0,
            reverse,
        };
        p.start = p.lower(root, 0);
        p
    }

    fn emit(&mut self, inst: Inst) -> usize {
        let id = self.code.len();
        self.code.push(inst);
        id
    }

    fn lower(&mut self, expr: &Expr, next: usize) -> usize {
        match &expr.kind {
            Kind::Literal(c) => self.emit(Inst::Consume(Test::Literal(*c), next)),
            Kind::Class(id) => self.emit(Inst::Consume(Test::Class(*id), next)),
            Kind::Assert(look) => {
                self.mask |= look.mask();
                self.emit(Inst::Assert(*look, next))
            }
            Kind::Seq(nodes) => {
                if self.reverse {
                    nodes.iter().fold(next, |tail, n| self.lower(n, tail))
                } else {
                    nodes.iter().rev().fold(next, |tail, n| self.lower(n, tail))
                }
            }
            Kind::Alt(arms) => {
                let mut arms = arms.iter().rev();
                let mut start = self.lower(arms.next().unwrap(), next);
                for arm in arms {
                    let first = self.lower(arm, next);
                    start = self.emit(Inst::Split(first, start));
                }
                start
            }
            Kind::Capture(_, body) if self.reverse => self.lower(body, next),
            Kind::Capture(id, body) => {
                let end = self.emit(Inst::Save(2 * id + 1, next));
                let at = self.lower(body, end);
                self.emit(Inst::Save(2 * id, at))
            }
            Kind::Repeat {
                body,
                min,
                max,
                greedy,
            } => {
                let split = |a| {
                    if *greedy {
                        Inst::Split(a, next)
                    } else {
                        Inst::Split(next, a)
                    }
                };
                let mut at = next;
                let mut required = *min;
                if let Some(max) = *max {
                    // Skipping an optional copy skips the entire remaining tail.
                    for _ in *min..max {
                        let head = self.lower(body, at);
                        at = self.emit(split(head));
                    }
                } else {
                    let back = self.emit(Inst::Match);
                    let head = self.lower(body, back);
                    self.code[back] = split(head);
                    // A nullable star needs (x+)? so its first empty path can
                    // write captures. Otherwise share the same split on entry
                    // and re-entry to retain priority inside nested loops.
                    if required == 0 {
                        at = if body.nullable() {
                            self.emit(split(head))
                        } else {
                            back
                        };
                    } else {
                        at = head;
                        required -= 1;
                    }
                }
                for _ in 0..required {
                    at = self.lower(body, at);
                }
                at
            }
        }
    }
}

pub(crate) struct Step<'a> {
    pub program: &'a Program,
    pub classes: &'a [Class],
    pub ch: Option<char>,
    pub left: u8,
    pub right: u8,
    pub pos: usize,
}

enum Frame {
    Visit(usize),
    Restore(usize, usize),
}

/// Generation stamps and an explicit stack bound both memory and work by
/// the number of instructions, even in a cycle of zero-width assertions.
pub(crate) struct Closure {
    seen: Vec<u32>,
    generation: u32,
    stack: Vec<Frame>,
}

impl Closure {
    pub fn new(size: usize) -> Self {
        Self {
            seen: vec![0; size],
            generation: 0,
            stack: Vec::with_capacity(size + 1),
        }
    }

    pub fn begin(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.seen.fill(0);
            self.generation = 1;
        }
    }

    /// The caller visits seeds in priority order, sharing a generation.
    /// The first path to a PC wins. Lower-ranked paths have the same future.
    pub fn visit(
        &mut self,
        start: usize,
        step: &Step<'_>,
        slots: &mut [usize],
        mut consume: impl FnMut(usize, &[usize]),
    ) -> bool {
        let mut matched = false;
        self.stack.clear();
        self.stack.push(Frame::Visit(start));
        while let Some(frame) = self.stack.pop() {
            let mut pc = match frame {
                Frame::Visit(pc) => pc,
                Frame::Restore(slot, old) => {
                    slots[slot] = old;
                    continue;
                }
            };
            while self.seen[pc] != self.generation {
                self.seen[pc] = self.generation;
                match step.program.code[pc] {
                    Inst::Split(a, b) => {
                        self.stack.push(Frame::Visit(b));
                        pc = a;
                    }
                    Inst::Assert(look, next) => {
                        if !look.matches(step.left, step.right) {
                            break;
                        }
                        pc = next;
                    }
                    Inst::Save(id, next) => {
                        if !slots.is_empty() {
                            self.stack.push(Frame::Restore(id, slots[id]));
                            slots[id] = step.pos;
                        }
                        pc = next;
                    }
                    Inst::Consume(test, next) => {
                        if step.ch.is_some_and(|c| test.accepts(c, step.classes)) {
                            consume(next, slots);
                        }
                        break;
                    }
                    Inst::Match => {
                        if !step.program.reverse {
                            return true;
                        }
                        matched = true;
                        break;
                    }
                }
            }
        }
        matched
    }
}
