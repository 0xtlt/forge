//! The check of where the pointers are in code with calls.
//!
//! At a call, the stack may move and a collection run. Go's stack maps tell
//! them the pointers of Go's frame, and nothing tells them of Forge's: a
//! pointer anywhere else is wrong from then on. So, on every way through the
//! code, for each register, each word of the frame and each pointer slot:
//!
//! * a register is read only after something wrote it, and a call leaves
//!   nothing in any but those of its results (what chooses between a register
//!   with nothing and another one makes nothing),
//! * a pointer does not outlive a call in the frame: what is known to be one
//!   is not read again, and what was loaded from memory, and may be one, is
//!   no address and no pointer to pass on anymore,
//! * a pointer slot that a call's mask names, or that is read, was written on
//!   every way there, and every call since named it,
//! * every address has a part that may be a pointer,
//! * the room for pointers that Go's write barrier gives is filled before the
//!   next call, and before the code ends.
//!
//! Go's compiler checks the same again, with code of its own.

use super::codegen::{Arch, How};
use super::general::Class;

/// What is known of a value. What holds where two ways meet is the larger.
type Known = u8;
/// A constant, or computed so that it is no address.
const NUMBER: Known = 0;
/// The address of something that does not move.
const STATIC: Known = 1;
/// Loaded from memory since the last call.
const LOADED: Known = 2;
/// A pointer.
const POINTER: Known = 3;
/// It may have been a pointer before a call.
const CROSSED: Known = 4;
/// It was a pointer before a call.
const STALE: Known = 5;
/// Nothing.
const NOTHING: Known = 6;

/// What an instruction makes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Made {
    /// A number.
    #[default]
    Number,
    /// Something out of these registers, such as their sum, and of the memory
    /// it loads.
    Of(u32),
    /// The bits of a vector register.
    Bits,
}

/// The bytes of the frame an instruction uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub offset: u32,
    pub size: u32,
}

/// What an instruction does, by register: bit `n` is register `n` as the
/// instruction set numbers them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Effect {
    pub reads: u32,
    pub writes: u32,
    /// The vector registers.
    pub vreads: u32,
    pub vwrites: u32,
    pub made: Made,
    /// Whether all it does is copy a register.
    pub copies: bool,
    /// Whether it makes one of the registers it reads, which the code may do
    /// before it knows whether it needs the result: then the other may have
    /// nothing.
    pub chooses: bool,
    /// Whether it loads from memory or the frame, and whether it stores.
    pub loads: bool,
    pub stores: bool,
    /// The registers of its address in memory, when it has one.
    pub address: Option<u32>,
    /// The register of the address that it changes too.
    pub back: u32,
    /// Where it stores: this far from a register, so many bytes.
    pub to: Option<(u8, i64, u32)>,
    pub frame: Option<Place>,
}

/// An instruction of the code, or what stands for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Does(Effect),
    /// To this step, and to the next one if `or`. It reads registers.
    Jump { to: usize, or: bool, reads: u32 },
    Ret,
    /// Of [`Shape::calls`].
    Call(usize),
    Symbol { reg: u8 },
    Slot { load: bool, reg: u8, slot: u8 },
}

/// What is known of a call.
#[derive(Clone, Debug)]
pub(crate) struct Callee {
    /// What it calls, or how many pointers the write barrier makes room for.
    pub how: Result<How, u32>,
    pub args: Vec<Class>,
    pub results: Vec<Class>,
    pub safepoint: bool,
    pub mask: u64,
}

/// What is known of the code.
#[derive(Debug)]
pub(crate) struct Shape {
    pub arch: Arch,
    pub inputs: Vec<Class>,
    pub results: Vec<Class>,
    pub calls: Vec<Callee>,
    /// The bytes of the frame.
    pub frame: u32,
    pub slots: usize,
}

/// The registers of the integers of the `gocc` convention.
pub(crate) fn integers(arch: Arch) -> &'static [u8] {
    match arch {
        Arch::Arm64 => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25],
        Arch::Amd64 => &[0, 3, 1, 7, 6, 8, 9, 10, 2, 12, 13],
    }
}

/// What each place holds at a point of the code.
#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    registers: [Known; 32],
    /// The vector registers that hold something.
    vectors: u32,
    /// By 8 bytes of the frame.
    words: Vec<Known>,
    /// The pointer slots that hold a pointer the collector knows.
    slots: u64,
    /// The registers that have the address of the write barrier's buffer, and
    /// the pointers it waits for.
    buffer: u32,
    owed: u32,
}

impl State {
    /// What holds whether the code comes from here or from there.
    fn join(&mut self, other: &State) -> bool {
        let before = self.clone();
        for (a, b) in self.registers.iter_mut().zip(&other.registers).chain(self.words.iter_mut().zip(&other.words)) {
            *a = (*a).max(*b);
        }
        self.vectors &= other.vectors;
        self.slots &= other.slots;
        self.buffer &= other.buffer;
        self.owed |= other.owed;
        *self != before
    }

    fn set(&mut self, reg: u8, known: Known) {
        self.registers[usize::from(reg)] = known;
        self.buffer &= !(1 << reg);
    }

    fn pass(&mut self, classes: &[Class], ints: &[u8]) {
        let (mut int, mut float) = (0, 0);
        for c in classes {
            if c.general() {
                self.set(ints[int], if *c == Class::Pointer { POINTER } else { NUMBER });
                int += 1;
            } else {
                self.vectors |= 1 << float;
                float += 1;
            }
        }
    }

    /// Whether the registers of `classes` hold what they say.
    fn holds(&self, classes: &[Class], ints: &[u8]) -> Result<(), String> {
        let (mut int, mut float) = (0, 0);
        for c in classes {
            if c.general() {
                let known = self.registers[usize::from(ints[int])];
                if known > CROSSED {
                    return Err(format!("register {} without its value", ints[int]));
                }
                if *c == Class::Pointer && known == CROSSED {
                    return Err(format!("register {} with a pointer from before a call", ints[int]));
                }
                int += 1;
            } else {
                if self.vectors >> float & 1 == 0 {
                    return Err(format!("float register {float} without its value"));
                }
                float += 1;
            }
        }
        Ok(())
    }
}

fn bits(mask: u32) -> impl Iterator<Item = u8> {
    (0..32u8).filter(move |r| mask >> r & 1 == 1)
}

/// Says what is wrong with the code, if anything is.
pub(crate) fn check(steps: &[Step], shape: &Shape) -> Result<(), String> {
    let ints = integers(shape.arch);
    let mut first = State { registers: [NOTHING; 32], vectors: 0, words: vec![NUMBER; shape.frame.div_ceil(8) as usize], slots: 0, buffer: 0, owed: 0 };
    if shape.arch == Arch::Arm64 {
        first.registers[31] = NUMBER; // The zero register.
    }
    first.pass(&shape.inputs, ints);
    let mut starts: Vec<Option<State>> = vec![None; steps.len()];
    let mut leads = vec![false; steps.len()];
    for step in steps {
        if let Step::Jump { to, .. } = step {
            leads[*to] = true;
        }
    }
    let mut work = vec![0];
    starts[0] = Some(first);
    leads[0] = true;
    while let Some(start) = work.pop() {
        let Some(mut now) = starts[start].clone() else { continue };
        let mut at = start;
        loop {
            let Some(step) = steps.get(at) else { return Err("the code runs past its end".into()) };
            let fail = |why: String| Err(format!("{why}, at instruction {at}"));
            let mut go = |to: usize, now: &State, work: &mut Vec<usize>| {
                let changed = match &mut starts[to] {
                    Some(known) => known.join(now),
                    none => {
                        *none = Some(now.clone());
                        true
                    }
                };
                if changed && !work.contains(&to) {
                    work.push(to);
                }
            };
            match step {
                Step::Ret => {
                    if let Err(why) = now.holds(&shape.results, ints).and_then(|()| owes(&now)) {
                        return fail(why);
                    }
                    break;
                }
                Step::Jump { to, or, reads } => {
                    if let Some(r) = bits(*reads).find(|&r| now.registers[usize::from(r)] >= STALE) {
                        return fail(format!("register {r} has no value"));
                    }
                    go(*to, &now, &mut work);
                    if !or {
                        break;
                    }
                }
                Step::Call(call) => {
                    let call = &shape.calls[*call];
                    if let Err(why) = crosses(&mut now, call, shape.arch, ints) {
                        return fail(why);
                    }
                }
                Step::Symbol { reg } => now.set(*reg, STATIC),
                Step::Slot { load: true, reg, slot } => {
                    if now.slots >> slot & 1 == 0 {
                        return fail(format!("slot {slot} without a pointer"));
                    }
                    now.set(*reg, POINTER);
                }
                Step::Slot { reg, slot, .. } => {
                    if now.registers[usize::from(*reg)] > POINTER || usize::from(*slot) >= shape.slots {
                        return fail(format!("register {reg} is no pointer for slot {slot}"));
                    }
                    now.slots |= 1 << slot;
                }
                Step::Does(e) => {
                    if let Err(why) = does(&mut now, e) {
                        return fail(why);
                    }
                }
            }
            at += 1;
            if leads.get(at) == Some(&true) {
                go(at, &now, &mut work);
                break;
            }
        }
    }
    Ok(())
}

/// Nothing may stop the code while the write barrier waits for its pointers.
fn owes(now: &State) -> Result<(), String> {
    if now.owed == 0 { Ok(()) } else { Err("a write barrier without its pointers".into()) }
}

/// What a call needs, and what it leaves.
fn crosses(now: &mut State, call: &Callee, arch: Arch, ints: &[u8]) -> Result<(), String> {
    owes(now)?;
    now.buffer = 0;
    let how = match call.how {
        Ok(how) => how,
        Err(pointers) => {
            // Go's write barrier changes no general register but these.
            let gone: &[u8] = if arch == Arch::Arm64 { &[16, 17, 25] } else { &[11] };
            gone.iter().for_each(|&r| now.set(r, NOTHING));
            now.vectors = 0;
            now.set(0, STATIC);
            (now.buffer, now.owed) = (1, (1 << pointers) - 1);
            return Ok(());
        }
    };
    let mut args = call.args.clone();
    let passed = args.iter().filter(|c| c.general()).count();
    if how == How::Closure && passed == 7 && arch == Arch::Amd64 {
        args.push(Class::Int);
    }
    args.extend(std::iter::repeat_n(Class::Pointer, if how == How::Closure { 2 } else { usize::from(how == How::Inter) }));
    now.holds(&args, ints)?;
    if call.safepoint {
        if call.mask & !now.slots != 0 {
            return Err(format!("a stack map with slots {:x} of {:x}", call.mask, now.slots));
        }
        now.slots &= call.mask;
        for word in &mut now.words {
            *word = match *word {
                LOADED => CROSSED,
                POINTER => STALE,
                known => known,
            };
        }
    } else if call.mask != 0 {
        return Err("a stack map where there is none".into());
    }
    for r in 0..if arch == Arch::Arm64 { 31 } else { 32 } {
        now.set(r, NOTHING);
    }
    now.vectors = 0;
    now.pass(&call.results, ints);
    Ok(())
}

fn does(now: &mut State, e: &Effect) -> Result<(), String> {
    if let Some(r) = bits(e.reads).find(|&r| now.registers[usize::from(r)] >= STALE) {
        if e.chooses {
            bits(e.writes).for_each(|r| now.set(r, NOTHING));
            return Ok(());
        }
        return Err(format!("register {r} has no value"));
    }
    if e.vreads & !now.vectors != 0 {
        return Err(format!("vector registers {:x} have no value", e.vreads & !now.vectors));
    }
    if let Some(address) = e.address
        && !bits(address).any(|r| (STATIC..=POINTER).contains(&now.registers[usize::from(r)]))
    {
        return Err("an address without a pointer".into());
    }
    let words = e.frame.map(|p| (p.offset / 8) as usize..(p.offset + p.size).div_ceil(8) as usize);
    if words.as_ref().is_some_and(|w| w.end > now.words.len()) {
        return Err("an access out of the frame".into());
    }
    // The closest to an address of what it is made of.
    let closer = |a: Known, b: Known| {
        let rank = |k: Known| [0, 2, 3, 4, 1][usize::from(k.min(CROSSED))];
        if rank(a) >= rank(b) { a } else { b }
    };
    let mut made = match e.made {
        Made::Number => NUMBER,
        Made::Bits => CROSSED,
        Made::Of(from) => bits(from).map(|r| now.registers[usize::from(r)]).fold(NUMBER, closer),
    };
    if e.loads {
        match &words {
            None => {
                if matches!(e.made, Made::Of(_)) {
                    made = closer(made, LOADED);
                }
            }
            Some(words) => {
                for &word in &now.words[words.clone()] {
                    if word == STALE {
                        return Err("a pointer from before a call in the frame".into());
                    }
                    if matches!(e.made, Made::Of(_)) {
                        made = closer(made, word);
                    }
                }
            }
        }
    }
    if e.stores {
        if let Some(words) = words {
            let whole = e.frame.is_some_and(|p| p.size == 8 && p.offset % 8 == 0);
            for word in &mut now.words[words] {
                *word = if whole { made } else { CROSSED };
            }
        } else if let Some((base, offset, size)) = e.to
            && now.buffer >> base & 1 == 1
        {
            for at in (0..i64::from(size)).step_by(8).map(|n| offset + n) {
                if at % 8 != 0 || size % 8 != 0 || !(0..64).contains(&at) || now.owed >> (at / 8) & 1 == 0 {
                    return Err("a store out of the room of the write barrier".into());
                }
                now.owed &= !(1 << (at / 8));
            }
        }
    }
    // A copy of the address of the buffer is that address too.
    let buffer = e.copies && now.buffer & e.reads != 0;
    now.buffer &= !e.back;
    bits(e.writes).for_each(|r| now.set(r, made));
    if buffer {
        now.buffer |= e.writes;
    }
    now.vectors |= e.vwrites;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call of a function that takes and returns these, with a stack map
    /// that names `mask`.
    fn function(args: &[Class], results: &[Class], mask: u64) -> Callee {
        Callee { how: Ok(How::Static), args: args.to_vec(), results: results.to_vec(), safepoint: true, mask }
    }

    fn barrier(pointers: u32) -> Callee {
        Callee { how: Err(pointers), args: Vec::new(), results: Vec::new(), safepoint: false, mask: 0 }
    }

    /// The code of a function that takes a pointer and a number, with 32 bytes
    /// of frame and two pointer slots, and returns a pointer.
    fn checked(arch: Arch, calls: &[Callee], steps: &[Step]) -> Result<(), String> {
        check(steps, &Shape { arch, inputs: vec![Class::Pointer, Class::Int], results: vec![Class::Pointer], calls: calls.to_vec(), frame: 32, slots: 2 })
    }

    fn copy(to: u8, from: u8) -> Step {
        Step::Does(Effect { reads: 1 << from, writes: 1 << to, made: Made::Of(1 << from), copies: true, ..Effect::default() })
    }

    fn load(to: u8, base: u8) -> Step {
        Step::Does(Effect { reads: 1 << base, writes: 1 << to, made: Made::Of(0), loads: true, address: Some(1 << base), ..Effect::default() })
    }

    fn store(base: u8, offset: i64, reg: u8) -> Step {
        Step::Does(Effect { reads: 1 << base | 1 << reg, stores: true, address: Some(1 << base), to: Some((base, offset, 8)), ..Effect::default() })
    }

    /// Keeps register `reg` in the frame, or reads it again.
    fn keep(offset: u32, reg: u8, loads: bool) -> Step {
        let at = Some(Place { offset, size: 8 });
        Step::Does(match loads {
            true => Effect { writes: 1 << reg, made: Made::Of(0), loads, frame: at, ..Effect::default() },
            false => Effect { reads: 1 << reg, made: Made::Of(1 << reg), stores: true, frame: at, ..Effect::default() },
        })
    }

    fn slot(load: bool, reg: u8, slot: u8) -> Step {
        Step::Slot { load, reg, slot }
    }

    const P: Class = Class::Pointer;
    const N: Class = Class::Int;

    #[test]
    fn a_pointer_lives_across_a_call_in_a_slot_alone() {
        use Step::{Call, Ret};
        for arch in [Arch::Arm64, Arch::Amd64] {
            let second = integers(arch)[1];
            let calls = [function(&[P], &[N], 1), function(&[P], &[N], 0), function(&[P], &[P, N], 3)];
            // Written before the call, named by its stack map, read again.
            assert_eq!(checked(arch, &calls, &[slot(false, 0, 1), slot(false, 0, 0), Call(0), slot(true, 0, 0), Ret]), Ok(()));
            for (steps, why) in [
                // Not named: the collector does not see it, or the stack moves
                // and it does not.
                (vec![slot(false, 0, 0), Call(1), slot(true, 0, 0), Ret], "slot 0 without a pointer, at instruction 2"),
                // Named with nothing in it: the collector takes it for one.
                (vec![Call(0), slot(true, 0, 0), Ret], "a stack map with slots 1 of 0, at instruction 0"),
                (vec![slot(false, 0, 0), Call(2), Ret], "a stack map with slots 3 of 1, at instruction 1"),
                // In a register, or elsewhere in the frame.
                (vec![copy(9, 0), Call(1), copy(0, 9), Ret], "register 9 has no value, at instruction 2"),
                (vec![keep(8, 0, false), Call(1), keep(8, 0, true), Ret], "a pointer from before a call in the frame, at instruction 2"),
                // A number is no pointer, whatever the slot says later.
                (vec![Call(1), slot(false, second, 0), Ret], if arch == Arch::Arm64 { "register 1 is no pointer for slot 0, at instruction 1" } else { "register 3 is no pointer for slot 0, at instruction 1" }),
            ] {
                assert_eq!(checked(arch, &calls, &steps), Err(why.to_string()), "{steps:?}");
            }
        }
    }

    #[test]
    fn what_was_loaded_before_a_call_is_no_address_after_it() {
        use Step::{Call, Ret};
        let calls = [function(&[N], &[P], 1), function(&[P], &[P], 1)];
        let start = [slot(false, 0, 0), load(2, 0), keep(0, 2, false)];
        let with = |rest: &[Step]| checked(Arch::Arm64, &calls, &[&start[..], rest].concat());
        // It may be a number: then it still is one.
        assert_eq!(with(&[Call(0), keep(0, 2, true), keep(16, 2, false), Ret]), Ok(()));
        assert_eq!(with(&[load(3, 2), copy(0, 3), Ret]), Ok(()));
        assert_eq!(with(&[Call(0), keep(0, 2, true), load(3, 2), copy(0, 3), Ret]), Err("an address without a pointer, at instruction 5".into()));
        assert_eq!(with(&[Call(0), keep(0, 0, true), Call(1), Ret]), Err("register 0 with a pointer from before a call, at instruction 5".into()));
        assert_eq!(with(&[Call(0), keep(0, 0, true), Ret]), Err("register 0 with a pointer from before a call, at instruction 5".into()));
        // The address of a variable never moves.
        let symbol = [Step::Symbol { reg: 4 }, keep(8, 4, false), Call(0), keep(8, 4, true), load(5, 4), copy(0, 5), Ret];
        assert_eq!(with(&symbol), Ok(()));
    }

    /// What holds is what holds on every way to a place.
    #[test]
    fn ways_meet_with_what_both_have() {
        use Step::{Call, Jump, Ret};
        let calls = [function(&[P], &[P], 1)];
        let reads = 1 << 1;
        let one = |written: Step| vec![Jump { to: 2, or: true, reads }, written, Call(0), slot(true, 0, 0), Ret];
        assert_eq!(checked(Arch::Arm64, &calls, &one(slot(false, 0, 0))), Err("a stack map with slots 1 of 0, at instruction 2".into()));
        // A loop: the second time round, the register has nothing.
        let turns = [slot(false, 0, 0), copy(5, 0), Call(0), Jump { to: 1, or: true, reads: 0 }, Ret];
        assert_eq!(checked(Arch::Arm64, &calls, &turns), Ok(()));
        let turns = [slot(false, 0, 0), copy(5, 1), Call(0), Jump { to: 1, or: true, reads: 0 }, Ret];
        assert_eq!(checked(Arch::Arm64, &calls, &turns), Err("register 1 has no value, at instruction 1".into()));
    }

    #[test]
    fn a_write_barrier_gets_all_its_pointers() {
        use Step::{Call, Jump, Ret};
        let calls = [barrier(2), function(&[P], &[P], 0)];
        for arch in [Arch::Arm64, Arch::Amd64] {
            let with = |rest: &[Step]| checked(arch, &calls, &[&[copy(6, 0), copy(7, 0), Call(0)], rest].concat());
            // It keeps the registers but those of its own. (The old pointer,
            // and the new one.)
            assert_eq!(with(&[store(0, 0, 6), store(0, 8, 7), copy(0, 6), Ret]), Ok(()));
            assert_eq!(with(&[copy(8, 0), store(8, 8, 6), store(0, 0, 7), copy(0, 6), Ret]), Ok(()));
            for (rest, why) in [
                (vec![copy(0, 6), Ret], "a write barrier without its pointers, at instruction 4"),
                (vec![store(0, 0, 6), copy(0, 6), Ret], "a write barrier without its pointers, at instruction 5"),
                (vec![store(0, 0, 6), copy(0, 6), Call(1), Ret], "a write barrier without its pointers, at instruction 5"),
                (vec![store(0, 0, 6), store(0, 0, 7), copy(0, 6), Ret], "a store out of the room of the write barrier, at instruction 4"),
                (vec![store(0, 16, 6), copy(0, 6), Ret], "a store out of the room of the write barrier, at instruction 3"),
                // On one way only.
                (vec![store(0, 0, 6), Jump { to: 6, or: true, reads: 0 }, store(0, 8, 7), copy(0, 6), Ret], "a write barrier without its pointers, at instruction 7"),
            ] {
                assert_eq!(with(&rest), Err(why.to_string()), "{rest:?}");
            }
            let gone = if arch == Arch::Arm64 { 17 } else { 11 };
            let code = [copy(gone, 0), copy(6, 0), copy(7, 0), Call(0), store(0, 0, 6), store(0, 8, gone), copy(0, 6), Ret];
            assert_eq!(checked(arch, &calls, &code), Err(format!("register {gone} has no value, at instruction 5")));
        }
    }
}
