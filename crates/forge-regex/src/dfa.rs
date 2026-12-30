//! Bounded lazy subset construction over Thompson instruction lists.
//!
//! Forward states preserve priority, including the implicit final "try the
//! next start" branch. An acceptance prunes that branch and all lower paths.
//! The reverse DFA is anchored at the winning end and keeps *all* paths.
//! Its last acceptance is the earliest possible start of that same match.
use crate::class::Class;
use crate::literal::Prefix;
use crate::program::{context, Closure, Inst, Program, Step, Test, WORD};

const MATCH: u16 = 1 << 15;
const FRESH: u16 = 1 << 14;
const ID: u16 = FRESH - 1;
const UNKNOWN: u16 = u16::MAX;

pub(crate) struct Alphabet {
    ids: [u8; 128],
    stride: usize,
}

impl Alphabet {
    // Split ASCII into equivalence classes. Two bytes can share a column
    // only if all predicates and assertion contexts treat them identically.
    pub fn new(program: &Program, classes: &[Class]) -> Self {
        let mut sets = vec![u128::MAX];
        let mut split = |mask: u128| {
            for i in 0..sets.len() {
                let both = sets[i] & mask;
                if both != 0 && both != sets[i] {
                    sets[i] ^= both;
                    sets.push(both);
                }
            }
        };
        let mut literals = 0u128;
        for inst in &program.code {
            if let Inst::Consume(Test::Literal(c), _) = *inst {
                if c.is_ascii() {
                    literals |= 1 << c as u32;
                }
            }
        }
        while literals != 0 {
            split(1 << literals.trailing_zeros());
            literals &= literals - 1;
        }
        for class in classes {
            split(class.ascii);
        }
        if program.mask != 0 {
            let mut contexts = [0u128; 32];
            for b in 0..128u8 {
                contexts[context(Some(b as char), program.mask) as usize] |= 1 << b;
            }
            for mask in contexts {
                if mask != 0 {
                    split(mask);
                }
            }
        }
        let mut ids = [0; 128];
        for (i, &set) in sets.iter().enumerate() {
            let mut bits = set;
            while bits != 0 {
                ids[bits.trailing_zeros() as usize] = i as u8;
                bits &= bits - 1;
            }
        }
        Self {
            ids,
            stride: sets.len() + 1,
        } // include EOF
    }
}

#[derive(Clone, Copy)]
struct State {
    offset: usize,
    len: usize,
    context: u8,
    restart: bool,
}

#[derive(Debug)]
pub(crate) enum Fallback {
    Full,
    UnicodeBoundary,
}

type Result<T> = std::result::Result<T, Fallback>;

pub(crate) struct Cache {
    states: Vec<State>,
    table: Vec<u16>,
    pcs: Vec<usize>,
    output: Vec<usize>,
    index: Vec<u16>,
    starts: [u16; 32],
    stride: usize,
    max_states: usize,
    max_pcs: usize,
}

impl Cache {
    pub fn new(program: &Program, alphabet: &Alphabet) -> Self {
        let n = program.code.len();
        let max_states = (2 * n).clamp(64, 1024).next_power_of_two();
        let max_pcs = (32 * n).clamp(256, 65536);
        let stride = alphabet.stride;
        Self {
            states: Vec::with_capacity(max_states),
            table: Vec::with_capacity(max_states * stride),
            pcs: Vec::with_capacity(max_pcs),
            output: Vec::with_capacity(n),
            index: vec![0; 2 * max_states],
            starts: [0; 32],
            stride,
            max_states,
            max_pcs,
        }
    }

    fn reset(&mut self) {
        self.states.clear();
        self.pcs.clear();
        self.table.clear();
        self.index.fill(0);
        self.starts.fill(0);
    }

    fn intern(&mut self, context: u8, restart: bool) -> Result<u16> {
        if self.output.is_empty() && !restart {
            return Ok(0);
        }
        let mut hash = usize::from(context) * 2 + usize::from(restart);
        for &pc in &self.output {
            hash = (hash ^ pc).wrapping_mul(0x9e37_79b1).rotate_left(7);
        }
        let mut i = hash & (self.index.len() - 1);
        while self.index[i] != 0 {
            let id = self.index[i];
            let state = self.states[usize::from(id & ID) - 1];
            if state.context == context
                && state.restart == restart
                && self.output == self.pcs[state.offset..state.offset + state.len]
            {
                return Ok(id);
            }
            i = (i + 1) & (self.index.len() - 1);
        }
        if self.states.len() == self.max_states || self.pcs.len() + self.output.len() > self.max_pcs
        {
            // Abandon this search to the VM. Never restart determinization
            // repeatedly on adversarial input. The next search gets a clean cache.
            self.reset();
            return Err(Fallback::Full);
        }
        let mut id = (self.states.len() + 1) as u16;
        if self.output.is_empty() {
            id |= FRESH;
        }
        self.states.push(State {
            offset: self.pcs.len(),
            len: self.output.len(),
            context,
            restart,
        });
        self.pcs.extend_from_slice(&self.output);
        self.table.resize(self.table.len() + self.stride, UNKNOWN);
        self.index[i] = id;
        Ok(id)
    }

    fn start(&mut self, p: &Program, ctx: u8) -> Result<u16> {
        let known = self.starts[ctx as usize];
        if known != 0 {
            return Ok(known);
        }
        self.output.clear();
        if p.reverse {
            self.output.push(p.start);
        }
        let id = self.intern(ctx, !p.reverse)?;
        self.starts[ctx as usize] = id;
        Ok(id)
    }

    fn build(&mut self, search: &mut Search<'_>, index: usize, ch: Option<char>) -> Result<u16> {
        let state = self.states[index];
        let p = search.program;
        let ctx = context(ch, p.mask);
        let (left, right) = if p.reverse {
            (ctx, state.context)
        } else {
            (state.context, ctx)
        };
        let step = Step {
            program: p,
            classes: search.classes,
            ch,
            left,
            right,
            pos: 0,
        };
        search.closure.begin();
        self.output.clear();
        let mut hit = false;
        let mut advance = |next, _: &[usize]| self.output.push(next);
        for &pc in &self.pcs[state.offset..state.offset + state.len] {
            hit |= search.closure.visit(pc, &step, &mut [], &mut advance);
            if hit && !p.reverse {
                break;
            }
        }
        if state.restart && !hit {
            hit = search.closure.visit(p.start, &step, &mut [], advance);
        }
        let next = if ch.is_none() {
            0
        } else {
            self.intern(ctx, state.restart && !hit)?
        };
        Ok(next | if hit { MATCH } else { 0 })
    }

    #[inline]
    fn step(&mut self, search: &mut Search<'_>, id: u16, ch: Option<char>) -> Result<u16> {
        let index = usize::from(id & ID) - 1;
        let col = match ch {
            Some(c) if c.is_ascii() => search.alphabet.ids[c as usize] as usize,
            None => self.stride - 1,
            Some(_) if search.program.mask & WORD != 0 => return Err(Fallback::UnicodeBoundary),
            // Non-ASCII scalars may be distinct even inside a single UTF-8
            // lead-byte class. Compute the edge, still interning its target.
            Some(_) => return self.build(search, index, ch),
        };
        let slot = index * self.stride + col;
        let cached = self.table[slot];
        if cached != UNKNOWN {
            return Ok(cached);
        }
        let next = self.build(search, index, ch)?;
        self.table[slot] = next;
        Ok(next)
    }

    pub fn forward(
        &mut self,
        mut search: Search<'_>,
        prefix: &Prefix,
        text: &str,
        from: usize,
        earliest: bool,
    ) -> Result<(Option<usize>, usize)> {
        let p = search.program;
        let mut pos = from;
        let mut id = FRESH;
        let mut best = None;
        loop {
            if id & FRESH != 0 {
                let Some(at) = prefix.next(text, pos) else {
                    return Ok((best, text.len()));
                };
                pos = at;
                let ctx = if p.mask == 0 {
                    0
                } else {
                    context(text[..pos].chars().next_back(), p.mask)
                };
                id = self.start(p, ctx)?;
            }
            // Stay in a tight byte loop while all transitions are known
            // and none can produce a match or request a new prefix scan.
            while let Some(&b) = text.as_bytes().get(pos) {
                if !b.is_ascii() {
                    break;
                }
                let row = (usize::from(id & ID) - 1) * self.stride;
                let next = self.table[row + search.alphabet.ids[b as usize] as usize];
                if !(1..FRESH).contains(&next) {
                    break;
                }
                id = next;
                pos += 1;
            }
            let ch = text[pos..].chars().next();
            id = self.step(&mut search, id, ch)?;
            if id & MATCH != 0 {
                best = Some(pos);
                if earliest {
                    return Ok((best, pos));
                }
            }
            if id & ID == 0 {
                return Ok((best, pos));
            }
            pos += ch.unwrap().len_utf8();
        }
    }

    pub fn reverse(
        &mut self,
        mut search: Search<'_>,
        text: &str,
        from: usize,
        end: usize,
    ) -> Result<usize> {
        let p = search.program;
        let ctx = if p.mask == 0 {
            0
        } else {
            context(text[end..].chars().next(), p.mask)
        };
        let mut id = self.start(p, ctx)?;
        let mut pos = end;
        let mut best = None;
        loop {
            let ch = text[..pos].chars().next_back();
            id = self.step(&mut search, id, ch)?;
            if id & MATCH != 0 {
                best = Some(pos);
            }
            if id & ID == 0 || pos == from {
                break;
            }
            pos -= ch.unwrap().len_utf8();
        }
        // A successful forward pass always has a path in the reverse graph.
        Ok(best.expect("reverse path for a forward match"))
    }
}

pub(crate) struct Search<'a> {
    pub program: &'a Program,
    pub classes: &'a [Class],
    pub alphabet: &'a Alphabet,
    pub closure: &'a mut Closure,
}

#[cfg(test)]
mod tests {
    use crate::Regex;

    #[test]
    fn saturation_resets_forward_and_reverse_caches() {
        let re = Regex::new("(ab|a)+b").unwrap();
        for reverse in [false, true] {
            {
                let mut scratch = re.scratch();
                let cache = if reverse {
                    &mut scratch.reverse
                } else {
                    &mut scratch.forward
                };
                cache.reset();
                cache.max_states = 1;
            }
            assert_eq!(re.find("xxaabb").unwrap().range(), 2..6);
            let mut scratch = re.scratch();
            let cache = if reverse {
                &mut scratch.reverse
            } else {
                &mut scratch.forward
            };
            assert!(cache.states.is_empty());
            assert!(cache.table.is_empty());
            assert!(cache.pcs.is_empty());
            assert!(cache.starts.iter().all(|&id| id == 0));
            cache.max_states = 64;
        }
        assert_eq!(re.find("xxaabb").unwrap().range(), 2..6);
        assert!(re.find("aa").is_none());
    }

    #[test]
    fn populated_transition_tables_are_reused() {
        let re = Regex::new("(?:abc|ab|a)+?d").unwrap();
        let text = "zzabcababaaad";
        assert_eq!(re.find(text).unwrap().range(), 2..text.len());
        let states = || {
            let scratch = re.scratch();
            (scratch.forward.states.len(), scratch.reverse.states.len())
        };
        let before = states();
        assert!(before.0 > 1 && before.1 > 1);
        assert_eq!(re.find(text).unwrap().range(), 2..text.len());
        assert_eq!(states(), before);
    }
}
