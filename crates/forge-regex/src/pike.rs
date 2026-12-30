//! Prioritized Thompson VM. Each list has at most one outgoing thread per
//! consuming instruction. Offset rows exist only when captures are requested.
use crate::class::Class;
use crate::literal::Prefix;
use crate::program::{context, Closure, Program, Step};
use std::ops::Range;

#[derive(Default)]
struct Threads {
    seeds: Vec<(usize, usize)>,
    rows: Vec<usize>,
}

impl Threads {
    fn new(n: usize) -> Self {
        Self {
            seeds: Vec::with_capacity(n + 1),
            rows: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.seeds.clear();
        self.rows.clear();
    }
}

pub(crate) struct Pike {
    current: Threads,
    next: Threads,
}

impl Pike {
    pub fn new(size: usize) -> Self {
        Self {
            current: Threads::new(size),
            next: Threads::new(size),
        }
    }

    pub fn run(
        &mut self,
        vm: Vm<'_>,
        text: &str,
        from: usize,
        mode: Mode<'_>,
    ) -> (Option<Range<usize>>, usize) {
        let p = vm.program;
        let (slots, limit, earliest) = match mode {
            Mode::Find { earliest } => (&mut [][..], text.len(), earliest),
            Mode::Capture { end, slots } => (slots, end, false),
        };
        let width = slots.len();
        let anchored = width != 0;
        self.current.clear();
        let mut best = None;
        let mut pos = from;
        loop {
            if self.current.seeds.is_empty() {
                if best.is_some() || (anchored && pos != from) {
                    break;
                }
                if !anchored {
                    let Some(at) = vm.prefix.next(text, pos) else {
                        return (None, text.len());
                    };
                    pos = at;
                }
            }
            if best.is_none() && (!anchored || pos == from) {
                self.current.seeds.push((p.start, pos));
                self.current.rows.extend_from_slice(slots);
            }
            let ch = text[pos..].chars().next();
            let left = if p.mask == 0 {
                0
            } else {
                context(text[..pos].chars().next_back(), p.mask)
            };
            let step = Step {
                program: p,
                classes: vm.classes,
                ch,
                left,
                right: context(ch, p.mask),
                pos,
            };
            vm.closure.begin();
            self.next.clear();
            for (i, &(pc, start)) in self.current.seeds.iter().enumerate() {
                let row = &mut self.current.rows[i * width..(i + 1) * width];
                let hit = vm.closure.visit(pc, &step, row, |next, saved| {
                    self.next.seeds.push((next, start));
                    self.next.rows.extend_from_slice(saved);
                });
                if hit {
                    best = Some(start..pos);
                    if earliest {
                        return (best, pos);
                    }
                    if anchored && pos == limit {
                        slots.copy_from_slice(row);
                        return (best, pos);
                    }
                    // Only the higher-priority paths already emitted can
                    // improve this match. Do not start any new threads.
                    break;
                }
            }
            if pos == limit || (best.is_some() && self.next.seeds.is_empty()) {
                break;
            }
            std::mem::swap(&mut self.current, &mut self.next);
            pos += ch.unwrap().len_utf8();
        }
        (best, pos)
    }
}

pub(crate) enum Mode<'a> {
    Find { earliest: bool },
    Capture { end: usize, slots: &'a mut [usize] },
}

pub(crate) struct Vm<'a> {
    pub program: &'a Program,
    pub classes: &'a [Class],
    pub prefix: &'a Prefix,
    pub closure: &'a mut Closure,
}
