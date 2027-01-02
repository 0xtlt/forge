//! `forge go --forge-internal-codegen`: the helper Go's patched compiler
//! asks about each candidate function. The packaged driver can share one
//! helper among all compilers in the same build.
//!
//! A request describes a function in Go's SSA form, right before Go lowers
//! it to machine operations. The helper matches it against a few shapes it
//! can prove safe to run instead of Go's code, translates it to Forge IR,
//! compiles it for AArch64 or x86-64 with Forge's optimizer, checks the
//! machine code ([`super::a64`], [`super::x64`]) and answers with the code and
//! the guards under which it replaces Go's: a fast path. Anything else is
//! declined with a reason, and Go compiles the function alone.
//!
//! The shapes:
//!
//! * `scalar`: one block of integer arithmetic on register arguments.
//! * `reduce`: `for i := 0; i < n; i++ { acc op= s[i] }` over one slice, with
//!   `op` one of `+`, `^`, `|`, `&`.
//! * `dot`: `for i := 0; i < n; i++ { acc += a[i] * b[i] }`.
//! * `minmax`: the smallest or largest integer of a slice, or of something
//!   computed from each of its elements.
//! * `count`: how many elements satisfy a condition.
//! * `map`: `dst[i] = f(a[i], b[i], ..., k)`, of integers or floats, where
//!   `dst` may be one of the slices read ([`super::lanes`] has what `f` can be).
//!
//! A loop runs from 0 by steps of 1 to a bound held in an argument register;
//! its guards require the bound to be at least [`MIN_LEN`] (shorter loops
//! stay in Go's code, which is faster for them) and at most [`MAX_LEN`] (the
//! fast path cannot be preempted, so its work is bounded), and every slice it
//! accesses, and every bounds check it skips, to be at least as long as the
//! bound. Inside the guards no element is out of bounds and no bounds check
//! fails, so the fast path computes exactly what Go's code would. The array a
//! map writes must be the very one it reads or have no byte in common with
//! it: with any other overlap Go's loop reads what it wrote before. A loop
//! Forge does not vectorize is declined (`no vector code`): Go's own loop is
//! as fast.
//!
//! A function a profile shows to be cold, or that `--forge-go-only` leaves
//! out, is answered `cold` ([`super::profile`]).
//!
//! Frames on stdin and stdout: a little-endian `u32` length and that many
//! bytes. The helper answers every request, even one it cannot read, and
//! exits when stdin closes.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{self, Read, Write};

use super::general::{self, Class, General, Site, Way};
use super::lanes::{Kernel, WIDE_FEATURES};
use super::profile::Selection;
use super::x64::{self, Level};
use super::{a64, flow, profile};

/// The protocol, as the compiler side spells it.
pub(crate) const PROTOCOL: &str = "forge-go-codegen 4";
/// The shortest loop a fast path runs: shorter ones stay in Go's code.
pub(crate) const MIN_LEN: i64 = 8;
/// The longest loop a fast path runs: it cannot be preempted.
pub(crate) const MAX_LEN: i64 = 4096;
/// The largest request, in bytes.
const MAX_REQUEST: usize = 1 << 20;
/// The largest fast path, in bytes of code.
const MAX_CODE: usize = 4096;
/// The largest function compiled whole, in bytes of code.
const MAX_GENERAL: usize = 32768;
/// The most blocks before a loop, and the most of its body.
const MAX_BLOCKS: usize = 16;

#[cfg(unix)]
mod worker;

/// Serves requests until stdin closes; the exit code.
pub(crate) fn serve() -> i32 {
    let selection = match profile::selection() {
        Ok(selection) => selection,
        Err(e) => {
            eprintln!("forge go: codegen helper: {e}");
            return 1;
        }
    };
    #[cfg(unix)]
    if let Ok(target) = std::env::var(super::CODEGEN_ENV)
        && let Some(path) = target.strip_prefix("listen:")
    {
        return i32::from(worker::listen(std::path::Path::new(path), selection).is_err());
    }
    match serve_stream(&mut io::stdin().lock(), &mut io::stdout().lock(), &selection) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("forge go: codegen helper: {e}");
            1
        }
    }
}

fn serve_stream(input: &mut impl Read, output: &mut impl Write, selection: &Selection) -> io::Result<()> {
    while let Some(request) = read_frame(input)? {
        write_frame(output, answer(&request, selection).as_bytes())?;
    }
    Ok(())
}

/// Reads one frame, or `None` at the end of the input.
fn read_frame(r: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut size = [0u8; 4];
    let mut got = 0;
    while got < size.len() {
        match r.read(&mut size[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "a truncated frame")),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    let n = u32::from_le_bytes(size) as usize;
    if n > MAX_REQUEST {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("a request of {n} bytes")));
    }
    let mut request = vec![0; n];
    r.read_exact(&mut request)?;
    Ok(Some(request))
}

fn write_frame(w: &mut impl Write, payload: &[u8]) -> io::Result<()> {
    let n = u32::try_from(payload.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "an oversized answer"))?;
    w.write_all(&n.to_le_bytes())?;
    w.write_all(payload)?;
    w.flush()
}

/// Why a function gets no fast path, and the shape it had, if any.
#[derive(Debug)]
pub(crate) struct Reject {
    shape: &'static str,
    reason: String,
    /// Whether it could have one, and is not worth it or not wanted.
    cold: bool,
}

fn reject<T>(shape: &'static str, reason: impl Into<String>) -> Result<T, Reject> {
    Err(Reject { shape, reason: reason.into(), cold: false })
}

/// The answer to one request.
pub(crate) fn answer(request: &[u8], selection: &Selection) -> String {
    match std::panic::catch_unwind(|| compiled(request, selection)) {
        Ok(Ok(answer)) => answer,
        Ok(Err(r)) => format!("{} {} {}\n", if r.cold { "cold" } else { "reject" }, r.shape, one_line(&r.reason)),
        Err(_) => "reject - internal error\n".into(),
    }
}

fn one_line(s: &str) -> String {
    let s: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let s = s.trim();
    if s.is_empty() { "-".into() } else { s.chars().take(200).collect() }
}

/// A guard on integer argument registers at the function's entry, as signed
/// numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Guard {
    /// The register is at least the value.
    Ge(u8, i64),
    /// The register is at most the value.
    Le(u8, i64),
    /// The first register is at least the second.
    Gr(u8, u8),
    /// The arrays two registers point to, of as many elements as the third
    /// says, of `1 << shift` bytes each, are the same or disjoint.
    Disjoint { a: u8, b: u8, len: u8, shift: u8 },
    /// The processor has SSE4.1.
    Sse41,
}

/// What a register Forge's code takes an argument in holds at its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// This integer argument of Go's, which is in another register.
    Move(u8),
    Const(u64),
}

/// The instructions of a checked fast path.
#[derive(Debug)]
enum Items {
    Arm64(Vec<a64::Item>),
    Amd64(Vec<x64::Item>),
}

/// A checked fast path.
#[derive(Debug)]
pub(crate) struct Fast {
    shape: &'static str,
    align: u32,
    /// How many fused multiplications the code has: as many as Go's.
    fused: usize,
    guards: Vec<Guard>,
    /// How the results of two parts of a loop make that of both.
    combine: Option<Combine>,
    /// Why a longer loop cannot be cut into parts, if it cannot.
    uncut: Option<&'static str>,
    sources: Vec<(u8, Source)>,
    items: Items,
}

/// An operation that combines what two parts of a loop return, after taking
/// away what the second started with: a constant, or an integer argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Combine {
    pub op: &'static str,
    pub start: Start,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Start {
    Const(i64),
    Arg(u8),
}

impl Fast {
    fn encode(&self) -> String {
        let mut s = format!("ok {} {} {}\n", self.shape, self.align.clamp(4, 64), self.fused);
        for g in &self.guards {
            s += &match *g {
                Guard::Ge(r, n) => format!("guard ge {r} {n}\n"),
                Guard::Le(r, n) => format!("guard le {r} {n}\n"),
                Guard::Gr(r, r2) => format!("guard gr {r} {r2}\n"),
                Guard::Disjoint { a, b, len, shift } => format!("guard dj {a} {b} {len} {shift}\n"),
                Guard::Sse41 => "guard sse41\n".into(),
            };
        }
        if let Some(Combine { op, start }) = self.combine {
            s += &match start {
                Start::Const(c) => format!("combine {op} const {c}\n"),
                Start::Arg(reg) => format!("combine {op} arg {reg}\n"),
            };
        }
        if let Some(why) = self.uncut {
            s += &format!("uncut {why}\n");
        }
        for (slot, source) in &self.sources {
            s += &match *source {
                Source::Move(reg) => format!("move {slot} {reg}\n"),
                Source::Const(c) => format!("const {slot} {c:016x}\n"),
            };
        }
        s + &self.items.encode(&[]) + "end\n"
    }
}

impl Items {
    /// `sites` has what the calls call.
    fn encode(&self, sites: &[Site]) -> String {
        let called = |sites: &[Site], site: usize| sites.get(site).map_or(String::new(), |s| if s.value == general::PAUSE { format!("pause {:x}\n", s.mask) } else { format!("call {} {:x}\n", s.value, s.mask) });
        let mut s = String::new();
        match self {
            Items::Arm64(items) => {
                for item in items {
                    s += &match *item {
                        a64::Item::Word(w) => format!("w {w:08x}\n"),
                        a64::Item::Frame { load, float, size, reg, offset } => {
                            let (what, file) = (if load { "ld" } else { "st" }, if float { 'f' } else { 'r' });
                            format!("{what} {file}{size} {reg} {offset}\n")
                        }
                        a64::Item::Ret => "ret\n".into(),
                        a64::Item::B { cond, target } => format!("b {cond} {target}\n"),
                        a64::Item::Cbz { nonzero, wide, reg, target } => {
                            format!("{} {} {reg} {target}\n", if nonzero { "cbnz" } else { "cbz" }, if wide { "x" } else { "w" })
                        }
                        a64::Item::Tbz { nonzero, bit, reg, target } => format!("{} {bit} {reg} {target}\n", if nonzero { "tbnz" } else { "tbz" }),
                        a64::Item::Call(site) => called(sites, site),
                        a64::Item::Symbol { reg, value } => format!("sym {reg} {value}\n"),
                        a64::Item::Slot { load, reg, slot } => format!("{} {reg} {slot}\n", if load { "sl" } else { "ss" }),
                    };
                }
            }
            Items::Amd64(items) => {
                for item in items {
                    s += &match item {
                        x64::Item::Bytes(b) => format!("x {}\n", b.iter().map(|b| format!("{b:02x}")).collect::<String>()),
                        x64::Item::Frame { before, offset, after } => {
                            let hex = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect::<String>();
                            format!("xs {} {offset} {}\n", hex(before), if after.is_empty() { "-".into() } else { hex(after) })
                        }
                        x64::Item::Ret => "ret\n".into(),
                        x64::Item::Jump { cond, target } => format!("j {cond} {target}\n"),
                        x64::Item::Call(site) => called(sites, *site),
                        x64::Item::Symbol { reg, value } => format!("sym {reg} {value}\n"),
                        x64::Item::Slot { load, reg, slot } => format!("{} {reg} {slot}\n", if *load { "sl" } else { "ss" }),
                    };
                }
            }
        }
        s
    }
}

/// The code of a whole function, checked.
#[derive(Debug)]
struct Whole {
    general: General,
    align: u32,
    /// The bytes of the frame it keeps registers and variables in.
    frame: u32,
    items: Items,
}

impl Whole {
    fn encode(&self) -> String {
        let g = &self.general;
        let classes = |list: &[Class]| if list.is_empty() { "-".to_string() } else { list.iter().map(|c| c.letter()).collect() };
        let list = |list: Vec<String>| if list.is_empty() { "-".to_string() } else { list.join(",") };
        let live = |v: &[(u32, usize)]| list(v.iter().map(|(v, slot)| format!("{v}:{slot}")).collect());
        let mut s = format!("ok general {} {}\n", self.align.clamp(4, 64), g.fused);
        s += &format!("frame {}\nslots {}\n", self.frame, g.pointers);
        s += &format!("in {}\n", list(g.inputs.iter().map(ToString::to_string).collect()));
        s += &format!("state {}\nout {}\n", classes(&g.state), classes(&g.out));
        s += &format!("yields {}\n", list(g.yields.iter().map(ToString::to_string).collect()));
        s += &format!("start {}\n", list(g.start.iter().map(|v| v.map_or("0".into(), |v| v.to_string())).collect()));
        s += &format!("result {}\n", list(g.results.iter().map(ToString::to_string).collect()));
        for e in &g.exits {
            s += &match e.way {
                Way::Edge { from, succ } => format!("exit {from} {succ} {}\n", live(&e.live)),
                Way::Nil { check } => format!("nil {check} {}\n", live(&e.live)),
            };
        }
        s + &self.items.encode(&g.sites) + "end\n"
    }
}

/// The answer for a function Forge compiles: a fast path for one of the
/// kernels, or the whole function.
fn compiled(request: &[u8], selection: &Selection) -> Result<String, Reject> {
    let text = std::str::from_utf8(request).or_else(|_| reject("-", "malformed request"))?;
    let mut rq = Request::parse(text).or_else(|e| reject("-", format!("malformed request: {e}")))?;
    let kernel = match fast_path(&rq, selection) {
        Ok(fast) => return Ok(fast.encode()),
        Err(r) if r.cold || !rq.general => return Err(r),
        Err(r) => r,
    };
    match whole(&mut rq, selection) {
        Ok(whole) => Ok(whole.encode()),
        // What a kernel lacked says more when the function is one.
        Err(r) if r.cold || kernel.shape == "-" => Err(r),
        Err(_) => Err(kernel),
    }
}

/// Compiles a whole function, when it has loops or enough to compute, or was
/// asked for by its name.
fn whole(rq: &mut Request, selection: &Selection) -> Result<Whole, Reject> {
    let general = general::translate(rq, matches!(selection, Selection::Only(_))).or_else(|e| reject("-", e))?;
    if let Some(why) = selection.leaves_out(&rq.name) {
        return Err(Reject { shape: "general", reason: why.into(), cold: true });
    }
    let allowed = |level: Level| match level {
        Level::Sse2 => true,
        Level::Sse41 | Level::V2 => rq.target.level >= 2,
        Level::V3 => rq.target.level >= 3,
    };
    let refused = |e: String| Reject { shape: "general", reason: format!("code check: {e}"), cold: false };
    let rules = Rules { stores: general.stores, divides: general.divides, whole: true, crc: rq.goos == "darwin" };
    let build = |passes: Passes| compile(&general.ir, &rq.goos, rq.target.arch, passes).or_else(|e| reject("general", e));
    let mut built = build(Passes::Function)?;
    let outside = |code: &Code| code.outside(&general);
    let (items, frame, fmas) = match rq.target.arch {
        Arch::Arm64 => {
            let (items, frame) = a64::check(&built.code, rules, &outside(&built)).map_err(refused)?;
            let fmas = a64::fused(&items);
            (Items::Arm64(items), frame, fmas)
        }
        Arch::Amd64 => {
            let mut checked = x64::check(&built.code, rules, &outside(&built)).map_err(refused)?;
            if !allowed(checked.level) {
                // Vectors take what the first processors lack.
                built = build(Passes::Scalar)?;
                checked = x64::check(&built.code, rules, &outside(&built)).map_err(refused)?;
            }
            if !allowed(checked.level) {
                return reject("general", format!("needs {:?} instructions, for GOAMD64=v{}", checked.level, rq.target.level));
            }
            (Items::Amd64(checked.items), checked.frame, checked.fused)
        }
    };
    // What Go fuses is written as such, and must all be there; the optimizer
    // must fuse nothing else. Go's compiler counts its own again.
    fused_as_go(fmas, general.fused).map_err(refused)?;
    if fmas != built.fused {
        return Err(refused(format!("{fmas} fused multiplication instructions, of which {} are Go's", built.fused)));
    }
    if !general.sites.is_empty() {
        // Go's compiler counts them too.
        let kept: HashSet<u32> = built.links.values().filter_map(|l| if let Link::Call(site) = l { Some(general.sites[*site].value) } else { None }).collect();
        if general.sites.iter().any(|s| s.value != general::PAUSE && !kept.contains(&s.value)) {
            return reject("general", "a call that never runs");
        }
        let steps = match &items {
            Items::Arm64(items) => a64::steps(items),
            Items::Amd64(items) => x64::steps(items),
        };
        flow::check(&steps, &shape(rq, &general, frame)).map_err(refused)?;
    }
    Ok(Whole { general, align: built.align, frame, items })
}

/// What the check of the pointers knows of a function with calls.
fn shape(rq: &Request, g: &General, frame: u32) -> flow::Shape {
    let callee = |site: &Site| {
        if site.value == general::PAUSE {
            return flow::Callee { how: Ok(How::Static), args: Vec::new(), results: Vec::new(), safepoint: true, mask: site.mask };
        }
        let v = rq.value(site.value);
        let (args, results) = match v.aux {
            Aux::Call(call) => (rq.calls[call].args.clone(), rq.calls[call].results.clone()),
            _ => (Vec::new(), Vec::new()),
        };
        flow::Callee { how: site.how.ok_or(v.aux_int as u32), args, results, safepoint: site.safepoint, mask: site.mask }
    };
    let number = |there: bool| there.then_some(Class::Int);
    let status = !g.yields.is_empty() || !g.exits.is_empty();
    flow::Shape {
        arch: rq.target.arch,
        inputs: g.inputs.iter().filter_map(|&v| Class::of(rq.value(v).ty).ok()).chain(g.state.iter().copied()).chain(number(!g.yields.is_empty())).collect(),
        results: g.out.iter().copied().chain(number(status)).collect(),
        calls: g.sites.iter().map(callee).collect(),
        frame,
        slots: g.pointers,
    }
}

/// What an instruction that names something outside the code names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Link {
    /// The function the IR imports with this number, which it calls.
    Call(usize),
    /// What Go's value with this number names: its address.
    Symbol(u32),
    /// The first half of one of those.
    Page,
}

/// What the check of the code knows besides the code.
#[derive(Clone, Debug, Default)]
pub(crate) struct Outside {
    /// By offset in the code: on arm64 of the instruction, on amd64 of its
    /// operand.
    pub links: BTreeMap<u32, Link>,
    /// Where each pointer slot is in the frame.
    pub pointers: Vec<u32>,
}

impl Outside {
    /// The pointer slot that an access of the frame is of, or where it is in
    /// what the frame has besides them. A slot is only used `whole`.
    pub(crate) fn place(&self, offset: u32, size: u32, whole: bool) -> Result<Result<u8, u32>, String> {
        if let Some(slot) = self.pointers.iter().position(|&p| offset < p + 8 && offset + size > p) {
            if !whole || offset != self.pointers[slot] {
                return Err("a part of a pointer slot".into());
            }
            return Ok(Ok(slot as u8));
        }
        // The slots are together: what comes after them moves down.
        let (Some(&first), Some(&last)) = (self.pointers.iter().min(), self.pointers.iter().max()) else { return Ok(Err(offset)) };
        let room = last + 8 - first;
        let together = room as usize == self.pointers.len() * 8;
        Ok(Err(if together && offset > last { offset - room / 16 * 16 } else { offset }))
    }
}

/// What the code of a function may do besides computing: what the function
/// itself does.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Rules {
    /// Write memory.
    pub stores: bool,
    /// Divide, which raises an exception when the divisor is 0: Go's code
    /// tests it first.
    pub divides: bool,
    /// The code is of a whole function: it may use a frame, at a constant
    /// distance from `sp`, and compute with single floats.
    pub whole: bool,
    /// Compute checksums with arm64's instructions for them, which not every
    /// processor has.
    pub crc: bool,
}

fn fast_path(rq: &Request, selection: &Selection) -> Result<Fast, Reject> {
    let plan = rq.plan()?;
    if let Some(why) = selection.leaves_out(&rq.name) {
        return Err(Reject { shape: plan.shape, reason: why.into(), cold: true });
    }
    let (ir, slots) = rq.write(&plan).or_else(|e| reject(plan.shape, e))?;
    let Code { code, align, .. } = compile(&ir, &rq.goos, rq.target.arch, Passes::Module).or_else(|e| reject(plan.shape, e))?;
    let refused = |e: String| Reject { shape: plan.shape, reason: format!("code check: {e}"), cold: false };
    let rules = Rules { stores: plan.shape == "map", ..Rules::default() };
    let mut guards = plan.guards;
    let (items, vectors, fmas) = match rq.target.arch {
        Arch::Arm64 => {
            let (items, _) = a64::check(&code, rules, &Outside::default()).map_err(refused)?;
            let (vectors, fmas) = (a64::has_vectors(&items), a64::fused(&items));
            (Items::Arm64(items), vectors, fmas)
        }
        Arch::Amd64 => {
            let checked = x64::check(&code, rules, &Outside::default()).map_err(refused)?;
            match (checked.level, rq.target.level) {
                (Level::Sse2, _) | (Level::Sse41 | Level::V2, 2..) | (Level::V3, 3..) => {}
                // Go asks the processor for it too.
                (Level::Sse41, _) if plan.shape != "scalar" => guards.push(Guard::Sse41),
                (level, v) => return reject(plan.shape, format!("needs {level:?} instructions, for GOAMD64=v{v}")),
            }
            (Items::Amd64(checked.items), checked.vectors, checked.fused)
        }
    };
    // A loop Forge did not vectorize is no faster than Go's own.
    if plan.shape != "scalar" && !vectors {
        return reject(plan.shape, "no vector code");
    }
    let fused = plan.kernel.as_ref().map_or(0, Kernel::fused);
    fused_as_go(fmas, fused).map_err(refused)?;
    let combine = plan.kernel.as_ref().map_or(plan.combine, Kernel::combine).filter(|_| plan.uncut.is_none());
    Ok(Fast { shape: plan.shape, align, fused, guards, combine, uncut: plan.uncut, sources: slots.sources(), items })
}

/// Refuses code whose fused multiplications are not Go's: each one Go fuses
/// takes an instruction or more (the loop repeats it), and the optimizer must
/// fuse none of its own. Go's compiler counts its own again, in the end.
fn fused_as_go(instructions: usize, go: usize) -> Result<(), String> {
    if instructions < go || (go == 0 && instructions > 0) {
        return Err(format!("{instructions} fused multiplication instructions for {go} of Go's"));
    }
    Ok(())
}

/// The optimizations of a piece of code.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Passes {
    /// Those of a module, for a kernel.
    Module,
    /// Those of one function, for a whole one: the passes of a module make
    /// tables and other functions, which Go's assembler would not know.
    Function,
    /// The same without vectors.
    Scalar,
}

/// The machine code of a function.
struct Code {
    code: Vec<u8>,
    align: u32,
    /// How many of its instructions its IR names as a fused multiplication.
    fused: usize,
    links: BTreeMap<u32, Link>,
    /// Where the pointer slots are in the frame.
    pointers: Option<u32>,
}

/// The bytes of the slot of the IR that has so many pointer slots. No other one
/// has such a size: the optimizer changes the order of the slots.
pub(crate) fn pointers_size(pointers: usize) -> usize {
    8 * pointers + 4
}

impl Code {
    fn outside(&self, general: &General) -> Outside {
        let pointers = self.pointers.map_or(Vec::new(), |at| (0..general.pointers as u32).map(|i| at + 8 * i).collect());
        Outside { links: self.links.clone(), pointers }
    }
}

/// What a relocation of the code names, by the names the IR imports.
fn link(module: &forge::ir::Module, reloc: &forge::codegen::Reloc) -> Result<Link, String> {
    use forge::codegen::{RelocKind, RelocTarget};
    let calls = matches!(reloc.kind, RelocKind::Arm64Call26 | RelocKind::X86CallPc32 | RelocKind::X86GotPcRel32);
    let loads = matches!(reloc.kind, RelocKind::Arm64GotPageOff12 | RelocKind::X86GotPcRel32);
    let number = |name: &str, prefix: &str| name.strip_prefix(prefix).and_then(|n| n.parse::<u32>().ok());
    let found = match reloc.target {
        RelocTarget::Func(id) if calls => {
            let name = &module.decls.func(id).name;
            let light = format!("{}_", forge::ir::GO_LIGHT_PREFIX);
            number(name, "c").or_else(|| number(name, &light)).map(|site| Link::Call(site as usize))
        }
        RelocTarget::Data(id) if loads => number(&module.decls.data(id).name, "s").map(Link::Symbol),
        RelocTarget::Data(_) if reloc.kind == RelocKind::Arm64GotPage21 => Some(Link::Page),
        _ => None,
    };
    found.filter(|_| reloc.addend == 0).ok_or_else(|| format!("code with a relocation {:?}", reloc.kind))
}

/// The fused multiplications that the functions of `module` name as arm64
/// instructions: FMADD, FMSUB, FNMADD and FNMSUB.
fn named_fused(module: &forge::ir::Module) -> usize {
    let is = |f: &forge::ir::Function, inst| match f.inst(inst) {
        forge::ir::InstData::Call { callee, .. } => module.decls.funcs[callee.index()].name.starts_with("__forge_a64_raw_1f"),
        _ => false,
    };
    module.bodies.iter().flatten().map(|f| f.layout_insts().filter(|&(_, inst)| is(f, inst)).count()).sum()
}

/// Compiles the IR of one function for Go's target, `whole` or a kernel.
fn compile(ir: &str, goos: &str, arch: Arch, passes: Passes) -> Result<Code, String> {
    let triple = match (goos, arch) {
        ("darwin", Arch::Arm64) => "aarch64-apple-darwin",
        ("linux", Arch::Arm64) => "aarch64-unknown-linux-gnu",
        // Code without symbols is the same for both systems.
        ("darwin" | "linux", Arch::Amd64) => "x86_64-unknown-linux-gnu",
        _ => return Err(format!("GOOS {goos}")),
    };
    let mut module = forge::ir::parse::parse_module(ir).map_err(|e| format!("IR: {e}"))?;
    forge::ir::verify::verify_module(&module).map_err(|e| format!("IR: {e}"))?;
    if passes == Passes::Module {
        forge_opt::optimize_module_hooked_for_target(&mut module, forge::OptLevel::O3, None, triple, forge::InlinePolicy::Default);
    } else {
        (module.decls.x86_64, module.decls.aarch64) = (arch == Arch::Amd64, arch == Arch::Arm64);
        let optimize = if passes == Passes::Scalar { forge_opt::optimize_function_scalar } else { forge_opt::optimize_function };
        for f in module.bodies.iter_mut().flatten() {
            optimize(f, &module.decls, forge::OptLevel::O3);
        }
    }
    forge::ir::verify::verify_module(&module).map_err(|e| format!("optimized IR: {e}"))?;
    let fused = named_fused(&module);
    let isa = forge::lookup_isa_embedded(triple).map_err(|e| e.to_string())?;
    let (funcs, _) = forge::compile_functions(&*isa, &module, 1).map_err(|e| e.to_string())?;
    let [(_, f)] = <[_; 1]>::try_from(funcs).map_err(|f: Vec<_>| format!("{} functions", f.len()))?;
    let links = f.relocs.iter().map(|r| link(&module, r).map(|link| (r.offset, link))).collect::<Result<_, _>>()?;
    let slots = module.bodies.iter().flatten().flat_map(|f| &f.slots);
    let mut pointers = slots.enumerate().filter(|(_, s)| s.size > 8 && s.size % 8 == 4).map(|(slot, _)| slot as u32);
    let pointers = match (pointers.next(), pointers.next()) {
        (None, _) => None,
        (Some(slot), None) => {
            let at = f.debug_slots.iter().find(|(s, _)| *s == slot).and_then(|&(_, at)| u32::try_from(at).ok());
            Some(at.filter(|at| at % 8 == 0).ok_or("no place for the pointer slots")?)
        }
        _ => return Err("other slots of the size of the pointer slots".into()),
    };
    if !f.jump_tables.is_empty() {
        return Err("code with jump tables".into());
    }
    if !f.lsda.is_empty() {
        return Err("code with landing pads".into());
    }
    if f.code.len() > if passes == Passes::Module { MAX_CODE } else { MAX_GENERAL } {
        return Err(format!("{} bytes of code", f.code.len()));
    }
    Ok(Code { code: f.code, align: f.align, fused, links, pointers })
}

/// The processor Go compiles for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arch {
    Arm64,
    Amd64,
}

/// How many integers and floats the `gocc` calling convention has registers
/// for.
pub(crate) fn registers(arch: Arch) -> (usize, usize) {
    if arch == Arch::Arm64 { (23, 16) } else { (11, 14) }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    pub arch: Arch,
    /// `GOAMD64`, or 0.
    pub level: u8,
    /// Whether Go fuses wherever it can: `GOFMAHASH` picks some places.
    pub fma: bool,
}

impl Target {
    /// Whether Go fuses `x*y + z`.
    pub(crate) fn fuses(self) -> bool {
        self.arch == Arch::Arm64 || self.level >= 3
    }

    /// The bits of the vectors Forge uses.
    pub(crate) fn width(self) -> u32 {
        if self.level >= 3 { 256 } else { 128 }
    }
}

/// The registers Forge's code takes its arguments in, those of the C calling
/// convention, and what each holds. An integer argument of Go's that is in one
/// already stays there; the others, and constants, go to the rest.
#[derive(Debug)]
pub(crate) struct Slots {
    arch: Arch,
    used: BTreeMap<u8, Source>,
}

impl Slots {
    /// Slots for the integer argument registers `regs`.
    pub(crate) fn new(arch: Arch, regs: &BTreeSet<u8>) -> Result<Slots, String> {
        let mut slots = Slots { arch, used: BTreeMap::new() };
        let (home, away): (Vec<u8>, Vec<u8>) = regs.iter().partition(|&&reg| slots.home(reg).is_some());
        for reg in home {
            let slot = slots.home(reg).ok_or("an argument register")?;
            slots.used.insert(slot, Source::Move(reg));
        }
        for reg in away {
            let slot = slots.free()?;
            slots.used.insert(slot, Source::Move(reg));
        }
        Ok(slots)
    }

    /// The slot that is the register of Go's integer argument `reg`.
    fn home(&self, reg: u8) -> Option<u8> {
        match self.arch {
            Arch::Arm64 => (reg < 8).then_some(reg),
            // Go: AX BX CX DI SI R8 R9 R10 R11. C: DI SI DX CX R8 R9.
            Arch::Amd64 => [None, None, Some(3), Some(0), Some(1), Some(4), Some(5)].get(usize::from(reg)).copied().flatten(),
        }
    }

    fn free(&self) -> Result<u8, String> {
        (0..self.len()).find(|slot| !self.used.contains_key(slot)).ok_or_else(|| "too many arguments and constants".into())
    }

    pub(crate) fn len(&self) -> u8 {
        if self.arch == Arch::Arm64 { 8 } else { 6 }
    }

    /// The parameter that has Go's integer argument `reg`.
    pub(crate) fn name(&self, reg: u8) -> Result<String, String> {
        let slot = self.used.iter().find(|(_, source)| **source == Source::Move(reg));
        slot.map(|(slot, _)| format!("p{slot}")).ok_or_else(|| format!("argument register {reg}"))
    }

    /// The parameter that has the constant `c`.
    pub(crate) fn constant(&mut self, c: u64) -> Result<String, String> {
        let slot = match self.used.iter().find(|(_, source)| **source == Source::Const(c)) {
            Some((slot, _)) => *slot,
            None => self.free()?,
        };
        self.used.insert(slot, Source::Const(c));
        Ok(format!("p{slot}"))
    }

    /// What must be done before the code runs: moves first, from registers
    /// that are no slots.
    fn sources(&self) -> Vec<(u8, Source)> {
        let away = |(slot, source): (&u8, &Source)| match *source {
            Source::Move(reg) if self.home(reg) == Some(*slot) => None,
            source => Some((*slot, source)),
        };
        let mut all: Vec<(u8, Source)> = self.used.iter().filter_map(away).collect();
        all.sort_by_key(|(_, source)| matches!(source, Source::Const(_)));
        all
    }
}

/// Go's `int`.
const INT: Ty = Ty::Int { signed: true, bits: 64 };

/// The type of an SSA value, as the compiler names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ty {
    Mem,
    Bool,
    Int { signed: bool, bits: u8 },
    Float(u8),
    Ptr,
    Results,
    Other,
}

impl Ty {
    fn parse(s: &str) -> Result<Ty, String> {
        Ok(match s {
            "mem" => Ty::Mem,
            "bool" => Ty::Bool,
            "ptr" => Ty::Ptr,
            "results" => Ty::Results,
            "tuple" | "other" => Ty::Other,
            _ => {
                let (signed, bits) = match s.split_at_checked(1) {
                    Some(("i", bits)) => (true, bits),
                    Some(("u", bits)) => (false, bits),
                    Some(("f", "32")) => return Ok(Ty::Float(32)),
                    Some(("f", "64")) => return Ok(Ty::Float(64)),
                    _ => return Err(format!("type {s}")),
                };
                match bits.parse() {
                    Ok(bits @ (8 | 16 | 32 | 64)) => Ty::Int { signed, bits },
                    _ => return Err(format!("type {s}")),
                }
            }
        })
    }

    /// The width of the integer Forge IR holds a value of this type in.
    pub(crate) fn bits(self) -> Option<u8> {
        match self {
            Ty::Int { bits, .. } => Some(bits),
            Ty::Bool => Some(8),
            Ty::Ptr => Some(64),
            _ => None,
        }
    }

    /// The bytes a value of this type has in memory.
    pub(crate) fn size(self) -> Option<i64> {
        match self {
            Ty::Float(bits) => Some(i64::from(bits) / 8),
            ty => ty.bits().map(|bits| i64::from(bits) / 8),
        }
    }
}

/// What an integer argument register holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// The pointer of a slice of elements of this many bytes.
    SlicePtr(u64),
    SliceLen,
    SliceCap,
    Int,
    Other,
}

#[derive(Debug)]
pub(crate) struct Block {
    pub id: u32,
    pub kind: String,
    /// The successor of an `If` that Go says it seldom goes to.
    pub seldom: Option<usize>,
    pub succs: Vec<u32>,
    pub preds: Vec<u32>,
    pub controls: Vec<u32>,
    pub values: Vec<u32>,
}

#[derive(Debug)]
pub(crate) struct Value {
    pub id: u32,
    pub op: String,
    pub ty: Ty,
    pub aux_int: i64,
    pub aux: Aux,
    pub args: Vec<u32>,
}

/// What the symbol, the variable or the type of an SSA value says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Aux {
    None,
    /// Nothing the helper uses.
    Some,
    /// The type of what a store writes.
    Stored(Ty),
    /// The memory cleared or copied has no pointers.
    Plain,
    Local(Local),
    /// One of [`Request::calls`].
    Call(usize),
}

/// What a call calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum How {
    /// A function of a known name.
    Static,
    /// A function value: the address of the code is the first argument, and
    /// that of the value, which the function finds in a register, the second.
    Closure,
    /// A method of an interface: the address of the code is the first argument.
    Inter,
}

/// A call, all of whose arguments and results are in registers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    pub how: How,
    pub args: Vec<Class>,
    pub results: Vec<Class>,
    /// Whether the stack may move and a collection run there. Not when Go's
    /// runtime copies memory with pointers into its write barrier's buffer.
    pub safepoint: bool,
}

impl Call {
    /// `call:<s, c or i>:<arguments>:<results>:<0 or 1>`, after `call:`.
    fn parse(f: &[&str]) -> Result<Call, String> {
        let classes = |s: &str| if s == "-" { Some(Vec::new()) } else { s.chars().map(Class::parse).collect() };
        let &[how, args, results, safepoint @ ("0" | "1")] = f else { return Err("a call".into()) };
        let how = match how {
            "s" => How::Static,
            "c" => How::Closure,
            "i" => How::Inter,
            _ => return Err("a call".into()),
        };
        let (Some(args), Some(results)) = (classes(args), classes(results)) else { return Err("a call".into()) };
        Ok(Call { how, args, results, safepoint: safepoint == "1" })
    }
}

/// A variable on the stack of the function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Local {
    /// Which one: numbers are the compiler's.
    pub index: i64,
    pub size: i64,
    /// Whether it may hold pointers.
    pub pointers: bool,
}

impl Aux {
    fn parse(s: &str) -> Result<Aux, String> {
        let f: Vec<&str> = s.split(':').collect();
        let number = |s: &str| s.parse::<i64>().ok().filter(|&n| n >= 0).ok_or("a variable");
        Ok(match f.as_slice() {
            ["-"] => Aux::None,
            ["aux"] => Aux::Some,
            ["plain"] => Aux::Plain,
            ["type", ty] => Aux::Stored(Ty::parse(ty)?),
            ["local", index, size, pointers @ ("0" | "1")] => Aux::Local(Local { index: number(index)?, size: number(size)?, pointers: *pointers == "1" }),
            _ => return Err(format!("aux {s}")),
        })
    }
}

/// A function as the compiler describes it.
#[derive(Debug)]
pub(crate) struct Request {
    /// The function, with its package.
    name: String,
    goos: String,
    pub target: Target,
    /// Whether the function may be compiled whole.
    general: bool,
    roles: HashMap<u8, Role>,
    /// The width of each float argument, by its register.
    pub floats: HashMap<u8, u8>,
    /// Whether some arguments come in memory.
    stack: bool,
    pub calls: Vec<Call>,
    /// `None` for a function without results.
    result: Option<Ty>,
    pub entry: u32,
    pub blocks: Vec<Block>,
    block_at: HashMap<u32, usize>,
    values: HashMap<u32, Value>,
    /// The block of each value.
    home: HashMap<u32, u32>,
}

fn ids(s: &str) -> Result<Vec<u32>, String> {
    if s == "-" {
        return Ok(Vec::new());
    }
    s.split(',').map(|id| id.parse().map_err(|_| format!("id {id}"))).collect()
}

impl Request {
    pub(crate) fn parse(text: &str) -> Result<Request, String> {
        let mut lines = text.lines();
        if lines.next() != Some(PROTOCOL) {
            return Err("protocol".into());
        }
        let mut rq = Request {
            name: String::new(),
            goos: String::new(),
            target: Target { arch: Arch::Arm64, level: 0, fma: false },
            general: false,
            roles: HashMap::new(),
            floats: HashMap::new(),
            stack: false,
            calls: Vec::new(),
            result: None,
            entry: u32::MAX,
            blocks: Vec::new(),
            block_at: HashMap::new(),
            values: HashMap::new(),
            home: HashMap::new(),
        };
        let mut ended = false;
        for line in lines {
            if ended {
                return Err("text after the end".into());
            }
            let f: Vec<&str> = line.split(' ').collect();
            match (f[0], f.len()) {
                ("func", 2) => rq.name = f[1].into(),
                ("goos", 2) => rq.goos = f[1].into(),
                ("goarch", 4) => {
                    let arch = match f[1] {
                        "arm64" => Arch::Arm64,
                        "amd64" => Arch::Amd64,
                        arch => return Err(format!("architecture {arch}")),
                    };
                    rq.target = Target { arch, level: f[2].parse().map_err(|_| "level")?, fma: f[3] == "1" };
                }
                ("general", 2) => rq.general = f[1] == "1",
                ("param", 2) if f[1] == "stack" => rq.stack = true,
                ("param", n) if n >= 2 => {
                    let (roles, regs): (&[Role], &[&str]) = match f[1] {
                        "slice" if n == 6 => {
                            let size = f[2].parse().map_err(|_| "slice element size")?;
                            (&[Role::SlicePtr(size), Role::SliceLen, Role::SliceCap], &f[3..])
                        }
                        "other" => (&[], &f[2..]),
                        ty => {
                            Ty::parse(ty)?;
                            (&[Role::Int], &f[2..])
                        }
                    };
                    for (i, reg) in regs.iter().enumerate() {
                        if let Some(reg) = reg.strip_prefix('f') {
                            let reg: u8 = reg.parse().map_err(|_| format!("register f{reg}"))?;
                            if let Ok(Ty::Float(bits)) = Ty::parse(f[1]) {
                                rq.floats.insert(reg, bits);
                            }
                            continue;
                        }
                        let reg: u8 = reg.parse().map_err(|_| format!("register {reg}"))?;
                        let role = roles.get(i).copied().unwrap_or(Role::Other);
                        if rq.roles.insert(reg, if roles.len() == regs.len() { role } else { Role::Other }).is_some() {
                            return Err(format!("register {reg} twice"));
                        }
                    }
                }
                ("result", 2) => rq.result = if f[1] == "-" { None } else { Some(Ty::parse(f[1])?) },
                ("entry", 2) => rq.entry = f[1].parse().map_err(|_| "entry")?,
                ("block", 6) => {
                    let id: u32 = f[1].parse().map_err(|_| "block id")?;
                    if rq.block_at.insert(id, rq.blocks.len()).is_some() {
                        return Err(format!("block {id} twice"));
                    }
                    let (kind, seldom) = match f[2] {
                        "If+" => ("If", Some(1)),
                        "If-" => ("If", Some(0)),
                        kind => (kind, None),
                    };
                    rq.blocks.push(Block {
                        id,
                        kind: kind.into(),
                        seldom,
                        succs: ids(f[3])?,
                        preds: ids(f[4])?,
                        controls: ids(f[5])?,
                        values: Vec::new(),
                    });
                }
                ("v", 8) => {
                    let id: u32 = f[1].parse().map_err(|_| "value id")?;
                    let block: u32 = f[2].parse().map_err(|_| "value block")?;
                    match rq.blocks.last_mut() {
                        Some(b) if b.id == block => b.values.push(id),
                        _ => return Err(format!("value {id} outside its block")),
                    }
                    let aux = match f[6].strip_prefix("call:") {
                        Some(call) => {
                            rq.calls.push(Call::parse(&call.split(':').collect::<Vec<_>>())?);
                            Aux::Call(rq.calls.len() - 1)
                        }
                        None => Aux::parse(f[6])?,
                    };
                    let value = Value {
                        id,
                        op: f[3].into(),
                        ty: Ty::parse(f[4])?,
                        aux_int: f[5].parse().map_err(|_| "auxint")?,
                        aux,
                        args: ids(f[7])?,
                    };
                    if rq.values.insert(id, value).is_some() {
                        return Err(format!("value {id} twice"));
                    }
                    rq.home.insert(id, block);
                }
                ("end", 1) => ended = true,
                _ => return Err(format!("line {line:?}")),
            }
        }
        if !ended {
            return Err("no end".into());
        }
        if !rq.block_at.contains_key(&rq.entry) {
            return Err("no entry block".into());
        }
        for b in &rq.blocks {
            for id in b.succs.iter().chain(&b.preds) {
                if !rq.block_at.contains_key(id) {
                    return Err(format!("block {id}"));
                }
            }
            for id in &b.controls {
                if !rq.values.contains_key(id) {
                    return Err(format!("value {id}"));
                }
            }
        }
        for v in rq.values.values() {
            for id in &v.args {
                if !rq.values.contains_key(id) {
                    return Err(format!("value {id}"));
                }
            }
        }
        Ok(rq)
    }

    pub(crate) fn block(&self, id: u32) -> &Block {
        &self.blocks[self.block_at[&id]]
    }

    pub(crate) fn value(&self, id: u32) -> &Value {
        &self.values[&id]
    }

    /// Replace a conversion with an operation of the same type.
    pub(crate) fn replace_conversion(&mut self, id: u32, op: &str, args: &[u32]) {
        let v = self.values.get_mut(&id).unwrap();
        debug_assert_eq!(v.op, "Convert");
        v.op = op.to_owned();
        v.args = args.to_vec();
    }

    /// The value `id` copies, through any `Copy`.
    pub(crate) fn resolve(&self, mut id: u32) -> &Value {
        for _ in 0..64 {
            let v = self.value(id);
            if v.op != "Copy" || v.args.len() != 1 {
                return v;
            }
            id = v.args[0];
        }
        self.value(id)
    }

    pub(crate) fn constant(&self, id: u32) -> Option<i64> {
        let v = self.resolve(id);
        matches!(v.op.as_str(), "Const8" | "Const16" | "Const32" | "Const64").then_some(v.aux_int)
    }

    /// The variable on the stack `v` is about.
    pub(crate) fn local(&self, v: &Value) -> Option<Local> {
        match v.aux {
            Aux::Local(local) => Some(local),
            _ => None,
        }
    }

    /// Whether `v`, which clears or copies memory, is of memory without
    /// pointers.
    pub(crate) fn plain(&self, v: &Value) -> bool {
        v.aux == Aux::Plain
    }

    /// How many times `id` is used.
    pub(crate) fn uses(&self, id: u32) -> usize {
        let used = self.values.values().flat_map(|v| &v.args).chain(self.blocks.iter().flat_map(|b| &b.controls));
        used.filter(|&&used| used == id).count()
    }

    /// The block of value `id`.
    pub(crate) fn home(&self, id: u32) -> u32 {
        self.home[&id]
    }

    /// The argument register `id` is, and what it holds.
    pub(crate) fn arg(&self, id: u32) -> Option<(u8, Role)> {
        let v = self.resolve(id);
        let reg = u8::try_from(v.aux_int).ok()?;
        (v.op == "ArgIntReg").then(|| (reg, self.roles.get(&reg).copied().unwrap_or(Role::Other)))
    }

    fn plan(&self) -> Result<Plan, Reject> {
        if self.result == Some(Ty::Other) {
            return reject("-", "result");
        }
        if self.stack {
            return reject("-", "stack arguments");
        }
        if self.blocks.len() == 1 { self.plan_scalar() } else { self.plan_loop() }
    }

    fn plan_scalar(&self) -> Result<Plan, Reject> {
        let b = self.block(self.entry);
        if self.result_of(b).is_none() {
            return reject("-", "control flow");
        }
        let mut work = 0;
        for &id in &b.values {
            let v = self.value(id);
            match v.op.as_str() {
                "InitMem" | "MakeResult" | "ArgIntReg" => {}
                op if idle(op) => {}
                op if scalar_op(op) => work += 1,
                op => return reject("-", format!("operation {op}")),
            }
        }
        if work == 0 {
            return reject("-", "no arithmetic");
        }
        Ok(Plan { shape: "scalar", guards: Vec::new(), proven: HashSet::new(), kernel: None, combine: None, uncut: None })
    }

    /// The value a `Ret` block returns, when it returns one value and the
    /// memory `mem`; `Some(None)` when it returns the memory alone.
    fn returned(&self, b: &Block, mem: u32) -> Option<Option<u32>> {
        if b.kind != "Ret" || b.controls.len() != 1 || !b.succs.is_empty() {
            return None;
        }
        let mr = self.resolve(b.controls[0]);
        let (&last, results) = mr.args.split_last()?;
        if mr.op != "MakeResult" || results.len() > 1 || self.resolve(last).id != mem {
            return None;
        }
        Some(results.first().copied())
    }

    /// The function's initial memory.
    fn memory(&self) -> Option<u32> {
        self.blocks.iter().flat_map(|b| &b.values).copied().find(|&id| self.value(id).op == "InitMem")
    }

    fn result_of(&self, b: &Block) -> Option<u32> {
        self.returned(b, self.memory()?)?
    }

    /// The limit of the bounds check at the end of `b` and the index it
    /// checks, when that is all `b` ends with: one way goes on, the other
    /// panics.
    fn bounds_check<'a>(&'a self, b: &'a Block) -> Result<Option<(&'a Value, u32, u8)>, Reject> {
        let (&[_, panic], &[control]) = (b.succs.as_slice(), b.controls.as_slice()) else { return reject("-", "control flow") };
        let check = self.value(control);
        if !matches!(check.op.as_str(), "IsInBounds" | "IsSliceInBounds") || check.args.len() != 2 {
            return Ok(None);
        }
        let Some((limit, Role::SliceLen | Role::SliceCap | Role::Int)) = self.arg(check.args[1]) else {
            return reject("-", "bounds check");
        };
        let p = self.block(panic);
        let only_panics = p.values.iter().all(|&id| matches!(self.value(id).op.as_str(), "PanicBounds" | "InitMem"));
        if p.kind != "Exit" || p.preds != [b.id] || !only_panics {
            return reject("-", "bounds check");
        }
        Ok(Some((check, self.resolve(check.args[0]).id, limit)))
    }

    /// Matches the one loop of the function: what runs before it, its
    /// header, which compares a counter from 0 by steps of 1 with a bound in
    /// an argument register and has one other phi, and its exit, which
    /// returns that.
    fn find_loop(&self) -> Result<Loop, Reject> {
        let shape_err = |reason: &str| reject::<Loop>("-", reason);
        let mut lp = Loop::default();
        // Before the loop: arguments, constants, and bounds checks that the
        // guards prove.
        let mut first_checks = Vec::new();
        let (mut prev, mut at) = (None, self.entry);
        let header = loop {
            let b = self.block(at);
            if b.preds != prev.as_slice() || lp.proven.len() > MAX_BLOCKS {
                return shape_err("control flow");
            }
            for &id in &b.values {
                match self.value(id).op.as_str() {
                    "InitMem" | "ArgIntReg" | "ArgFloatReg" | "IsInBounds" | "IsSliceInBounds" => {}
                    "Load" => lp.before.push(id),
                    op if idle(op) => {}
                    _ => return shape_err("work before the loop"),
                }
            }
            let next = match (b.kind.as_str(), b.succs.as_slice()) {
                ("Plain", &[next]) => next,
                ("If", &[next, _]) => {
                    let Some((check, index, limit)) = self.bounds_check(b)? else { return shape_err("control flow") };
                    first_checks.push((check.op == "IsSliceInBounds", index));
                    lp.limits.push(limit);
                    lp.proven.insert(at);
                    next
                }
                _ => return shape_err("control flow"),
            };
            (prev, at) = (Some(at), next);
            if self.block(next).preds.len() != 1 {
                break self.block(next);
            }
        };
        let before = prev.unwrap_or(self.entry);
        // The header: `i < bound`, with `i` and the other phi.
        if header.kind != "If" || header.preds.len() != 2 || header.controls.len() != 1 || header.succs.len() != 2 {
            return shape_err("control flow");
        }
        let Some(from_entry) = header.preds.iter().position(|&p| p == before) else {
            return shape_err("control flow");
        };
        let from_latch = 1 - from_entry;
        let latch = header.preds[from_latch];
        if latch == before {
            return shape_err("control flow");
        }
        let cond = self.value(header.controls[0]);
        if cond.op != "Less64" || cond.args.len() != 2 {
            return shape_err("loop condition");
        }
        let iv = self.resolve(cond.args[0]).id;
        let phis: Vec<u32> = header.values.iter().copied().filter(|&id| self.value(id).op == "Phi").collect();
        if phis.len() != 2 || header.values.len() != 3 || !phis.contains(&iv) || self.home.get(&cond.id) != Some(&header.id) {
            return shape_err("loop header");
        }
        let other = if phis[0] == iv { phis[1] } else { phis[0] };
        let Some((bound, Role::SliceLen | Role::Int)) = self.arg(cond.args[1]) else {
            return shape_err("loop bound");
        };
        if self.resolve(cond.args[1]).ty != INT {
            return shape_err("loop bound");
        }
        // `i` runs from 0 by steps of 1.
        let iv_phi = self.value(iv);
        if iv_phi.ty != INT || iv_phi.args.len() != 2 || self.constant(iv_phi.args[from_entry]) != Some(0) {
            return shape_err("loop counter");
        }
        let step = self.resolve(iv_phi.args[from_latch]);
        if step.op != "Add64" || step.args.len() != 2 {
            return shape_err("loop counter");
        }
        let (a, b) = (self.resolve(step.args[0]).id, self.resolve(step.args[1]).id);
        if !(a == iv && self.constant(b) == Some(1) || b == iv && self.constant(a) == Some(1)) {
            return shape_err("loop counter");
        }
        // The guards prove the checks before the loop: of the bound against
        // a capacity, or of a small constant against a length.
        for (slice, index) in first_checks {
            let known = match (slice, self.arg(index), self.constant(index)) {
                (true, Some((reg, _)), _) => reg == bound,
                (false, _, Some(c)) => (0..MIN_LEN).contains(&c),
                _ => false,
            };
            if !known {
                return shape_err("bounds check");
            }
        }
        // The exit returns the other phi: an accumulator, or the memory.
        let phi = self.value(other);
        if phi.args.len() != 2 {
            return shape_err("accumulator");
        }
        let exit = self.block(header.succs[1]);
        let returned = match phi.ty {
            Ty::Mem => self.memory().is_some_and(|m| self.resolve(phi.args[from_entry]).id == m) && self.returned(exit, other) == Some(None),
            _ => self.result_of(exit).is_some_and(|r| self.resolve(r).id == other),
        };
        if !returned || exit.preds != [header.id] {
            return shape_err("loop exit");
        }
        for &id in &exit.values {
            if !matches!(self.value(id).op.as_str(), "MakeResult" | "Copy") {
                return shape_err("work after the loop");
            }
        }
        (lp.header, lp.first, lp.other, lp.iv, lp.bound) = (header.id, header.succs[0], other, iv, bound);
        (lp.from_entry, lp.from_latch) = (from_entry, from_latch);
        lp.used.insert(step.id);
        self.body(&mut lp, latch)?;
        Ok(lp)
    }

    /// The body: blocks that each come before their successors, the last of
    /// which goes back to the header. Bounds checks of `i` do not count as
    /// branches.
    fn body(&self, lp: &mut Loop, latch: u32) -> Result<(), Reject> {
        let control = || reject("-", "loop body control flow");
        let mut open = HashSet::new();
        let mut done = HashSet::new();
        let mut stack = vec![(lp.first, false)];
        while let Some((at, left)) = stack.pop() {
            if left {
                open.remove(&at);
                done.insert(at);
                lp.region.push(at);
                continue;
            }
            if done.contains(&at) {
                continue;
            }
            if at == self.entry || at == lp.header || !open.insert(at) || done.len() + open.len() > MAX_BLOCKS {
                return control();
            }
            let b = self.block(at);
            let next = match (b.kind.as_str(), b.succs.as_slice()) {
                ("Plain", [_]) => &b.succs[..],
                ("If", [_, _]) if b.controls.len() == 1 => match self.bounds_check(b)? {
                    Some((check, index, limit)) => {
                        if check.op != "IsInBounds" || index != lp.iv {
                            return control();
                        }
                        lp.limits.push(limit);
                        lp.used.insert(check.id);
                        lp.proven.insert(at);
                        &b.succs[..1]
                    }
                    None => {
                        lp.branches = true;
                        &b.succs[..]
                    }
                },
                _ => return control(),
            };
            stack.push((at, true));
            stack.extend(next.iter().filter(|&&s| s != lp.header).map(|&s| (s, false)));
        }
        lp.region.reverse();
        let inside = |p: &u32| lp.region.contains(p);
        let entered = |&b: &u32| if b == lp.first { self.block(b).preds == [lp.header] } else { self.block(b).preds.iter().all(inside) };
        if !lp.region.iter().all(entered) || !inside(&latch) {
            return control();
        }
        Ok(())
    }

    fn plan_loop(&self) -> Result<Plan, Reject> {
        let mut lp = self.find_loop()?;
        let mut combine = None;
        let (shape, kernel) = match self.accumulation(&lp) {
            Some((shape, slices, how)) => {
                lp.limits.splice(0..0, slices.iter().map(|&ptr| ptr + 1));
                combine = Some(how);
                (shape, None)
            }
            None => match Kernel::of(self, &lp, self.target) {
                Ok((shape, kernel)) => {
                    let lengths: Vec<u8> = kernel.slices().iter().map(|ptr| ptr + 1).collect();
                    lp.limits.splice(0..0, lengths);
                    (shape, Some(kernel))
                }
                Err((shape, why)) => return reject(shape, why),
            },
        };
        // Inside the guards, every access and every skipped check is below a
        // length at least the bound.
        let bound = lp.bound;
        let least = kernel.as_ref().map_or(MIN_LEN, |k| k.least(self.target, MIN_LEN));
        let mut guards = vec![Guard::Ge(bound, least), Guard::Le(bound, MAX_LEN)];
        for &limit in &lp.limits {
            if limit != bound && !guards.contains(&Guard::Gr(limit, bound)) {
                guards.push(Guard::Gr(limit, bound));
            }
        }
        if let Some(k) = &kernel
            && let Some(to) = k.writes()
        {
            let apart = k.reads.iter().filter(|&&from| from != to);
            guards.extend(apart.map(|&from| Guard::Disjoint { a: to, b: from, len: bound, shift: k.shift() }));
        }
        // A part of a longer loop has its turns for the bound, for every length
        // the loop depends on, and for those of every slice, which starts
        // with the part.
        let replaced = |reg: u8| reg == bound || lp.limits.contains(&reg) || matches!(self.roles.get(&reg), Some(Role::SliceLen | Role::SliceCap));
        let uncut = kernel.as_ref().and_then(|k| k.uncut(replaced));
        Ok(Plan { shape, guards, proven: lp.proven, kernel, combine, uncut })
    }

    /// The shape and the slices of `acc op= a[i]` and `acc += a[i] * b[i]`,
    /// whose elements may be narrower than the accumulator.
    fn accumulation(&self, lp: &Loop) -> Option<(&'static str, Vec<u8>, Combine)> {
        let phi = self.value(lp.other);
        let Ty::Int { bits: acc_bits, .. } = phi.ty else { return None };
        if lp.branches || !lp.before.is_empty() {
            return None;
        }
        let start = Start::Const(self.constant(phi.args[lp.from_entry])?);
        let acc = phi.id;
        let next = self.resolve(phi.args[lp.from_latch]);
        let (op, x) = match (next.op.as_str(), next.args.as_slice()) {
            (op, &[a, b]) if self.resolve(a).id == acc => (op, b),
            (op, &[a, b]) if self.resolve(b).id == acc => (op, a),
            _ => return None,
        };
        let mut used = lp.used.clone();
        used.insert(next.id);
        let mut slices = Vec::new();
        let (shape, op) = if op == format!("Add{acc_bits}") && self.resolve(x).op == format!("Mul{acc_bits}") {
            let m = self.resolve(x);
            used.insert(m.id);
            for &e in &m.args {
                slices.push(self.widened(e, lp, acc_bits, &mut used)?);
            }
            ("dot", "add")
        } else {
            let names = [("Add", "add"), ("Xor", "xor"), ("Or", "or"), ("And", "and")];
            let (_, name) = names.into_iter().find(|(o, _)| op == format!("{o}{acc_bits}"))?;
            slices.push(self.widened(x, lp, acc_bits, &mut used)?);
            ("reduce", name)
        };
        let mut all = lp.region.iter().flat_map(|&b| &self.block(b).values).map(|&id| self.value(id));
        all.all(|v| used.contains(&v.id) || idle(&v.op)).then_some((shape, slices, Combine { op, start }))
    }

    /// The register of the slice pointer `id` reads element `i` of, when `id`
    /// is such a read of `bits` (or a read of fewer bits extended to them),
    /// adding the values it takes to `used`.
    fn widened(&self, id: u32, lp: &Loop, bits: u8, used: &mut HashSet<u32>) -> Option<u8> {
        let mut v = self.resolve(id);
        if let Some(from) = extension(&v.op, bits) {
            used.insert(v.id);
            v = self.resolve(*v.args.first()?);
            if v.ty.bits() != Some(from) {
                return None;
            }
        }
        if !matches!(v.ty, Ty::Int { .. }) {
            return None;
        }
        self.element(v, lp, used)
    }

    /// The register of the slice pointer `v` loads element `i` of, when that
    /// is what `v` does, adding the values it takes to `used`.
    pub(crate) fn element(&self, v: &Value, lp: &Loop, used: &mut HashSet<u32>) -> Option<u8> {
        let bits = match v.ty {
            Ty::Int { bits, .. } | Ty::Float(bits) => bits,
            _ => return None,
        };
        let ("Load", &[address, mem]) = (v.op.as_str(), v.args.as_slice()) else { return None };
        // It reads the memory each turn starts with, before what is stored.
        let mem = self.resolve(mem).id;
        let before = if self.value(lp.other).ty == Ty::Mem { lp.other } else { self.memory()? };
        if mem != before {
            return None;
        }
        let (reg, size) = self.address(address, lp, used)?;
        if size * 8 != u64::from(bits) {
            return None;
        }
        used.insert(v.id);
        Some(reg)
    }

    /// The slice element `i` of which is at address `id`: the register of its
    /// pointer and the size of its elements.
    pub(crate) fn address(&self, id: u32, lp: &Loop, used: &mut HashSet<u32>) -> Option<(u8, u64)> {
        let iv = lp.iv;
        let a = self.resolve(id);
        let ("AddPtr", &[ptr, index]) = (a.op.as_str(), a.args.as_slice()) else { return None };
        let (reg, size) = self.slice(ptr)?;
        let i = self.resolve(index);
        let scaled = match (i.op.as_str(), i.args.as_slice()) {
            _ if i.id == iv => size == 1,
            ("Lsh64x64", &[x, k]) => self.resolve(x).id == iv && self.constant(k).is_some_and(|k| (0..8).contains(&k) && 1 << k == size),
            ("Mul64", &[x, y]) => {
                let elem = i64::try_from(size).ok();
                self.resolve(x).id == iv && self.constant(y) == elem || self.resolve(y).id == iv && self.constant(x) == elem
            }
            _ => false,
        };
        if !scaled {
            return None;
        }
        if i.id != iv {
            used.insert(i.id);
        }
        used.insert(a.id);
        Some((reg, size))
    }

    /// The register and the size of the elements of the slice `id` is the
    /// pointer of.
    fn slice(&self, id: u32) -> Option<(u8, u64)> {
        let (reg, Role::SlicePtr(size)) = self.arg(id)? else { return None };
        (self.roles.get(&(reg + 1)) == Some(&Role::SliceLen)).then_some((reg, size))
    }

    /// The register of the slice pointer `id`, of elements of `bits`.
    pub(crate) fn first_element(&self, id: u32, bits: u8) -> Option<u8> {
        self.slice(id).filter(|&(_, size)| size * 8 == u64::from(bits)).map(|(reg, _)| reg)
    }

    /// The Forge IR of a plan, and what its parameters are.
    fn write(&self, plan: &Plan) -> Result<(String, Slots), String> {
        let Some(kernel) = &plan.kernel else { return self.translate(plan) };
        let mut slots = Slots::new(self.target.arch, &kernel.registers())?;
        let ir = kernel.emit(self, self.target, &mut slots)?;
        Ok((ir, slots))
    }

    /// Forge IR for the function as it is: `func @k(i64 × slots) -> i64`, the
    /// result extended as its Go type.
    fn translate(&self, plan: &Plan) -> Result<(String, Slots), String> {
        let Some(Ty::Int { signed: result_signed, bits: result_bits }) = self.result else {
            return Err("result type".into());
        };
        // The blocks that run, in reverse postorder.
        let succs = |b: &Block| -> Vec<u32> { if plan.proven.contains(&b.id) { vec![b.succs[0]] } else { b.succs.clone() } };
        let mut order = Vec::new();
        let mut seen = HashSet::from([self.entry]);
        let mut stack = vec![(self.entry, 0usize)];
        while let Some((id, i)) = stack.pop() {
            let next = succs(self.block(id));
            if let Some(&s) = next.get(i) {
                stack.push((id, i + 1));
                if seen.insert(s) {
                    stack.push((s, 0));
                }
            } else {
                order.push(id);
            }
        }
        order.reverse();
        // The arguments the code needs: not those of the bounds checks.
        let mut regs = BTreeSet::new();
        let skipped = |op: &str| matches!(op, "IsInBounds" | "IsSliceInBounds" | "PanicBounds");
        for v in order.iter().flat_map(|&id| &self.block(id).values).map(|&id| self.value(id)).filter(|v| !skipped(&v.op)) {
            regs.extend(v.args.iter().filter_map(|&a| self.arg(a)).map(|(reg, _)| reg));
        }
        let slots = Slots::new(self.target.arch, &regs)?;
        let mut out = Emitter { text: String::new(), names: HashMap::new(), temps: 0, slots };
        let params: Vec<String> = (0..out.slots.len()).map(|i| format!("p{i}: i64")).collect();
        let features = if self.target.width() == 256 { WIDE_FEATURES } else { "" };
        out.text += &format!("func @k({}) -> i64 export{features} {{\n", vec!["i64"; params.len()].join(", "));
        for &id in &order {
            let b = self.block(id);
            let phis: Vec<&Value> = b.values.iter().map(|&v| self.value(v)).filter(|v| v.op == "Phi").collect();
            let mut header = format!("block{}", b.id);
            if id == self.entry {
                if !phis.is_empty() || !b.preds.is_empty() {
                    return Err("entry block".into());
                }
                header += &format!("({})", params.join(", "));
            } else if !phis.is_empty() {
                let mut ps = Vec::new();
                for phi in &phis {
                    let Some(bits) = phi.ty.bits() else { return Err("phi type".into()) };
                    ps.push(format!("v{}: i{bits}", phi.id));
                    out.names.insert(phi.id, format!("v{}", phi.id));
                }
                header += &format!("({})", ps.join(", "));
            }
            out.text += &format!("{header}:\n");
            for v in self.ordered(b)? {
                self.emit(v, &mut out)?;
            }
            let jump = |out: &Emitter, to: u32| -> Result<String, String> {
                let target = self.block(to);
                let k = target.preds.iter().position(|&p| p == id).ok_or("an edge")?;
                if target.preds.iter().filter(|&&p| p == id).count() != 1 {
                    return Err("a repeated edge".into());
                }
                let mut args = Vec::new();
                for &v in &target.values {
                    let phi = self.value(v);
                    if phi.op == "Phi" {
                        args.push(out.name(*phi.args.get(k).ok_or("a phi")?)?);
                    }
                }
                Ok(if args.is_empty() { format!("block{to}") } else { format!("block{to}({})", args.join(", ")) })
            };
            let end = match (b.kind.as_str(), b.succs.as_slice()) {
                ("Plain", &[to]) => format!("jump {}", jump(&out, to)?),
                ("If", &[to, _]) if plan.proven.contains(&id) => format!("jump {}", jump(&out, to)?),
                ("If", &[t, e]) if b.controls.len() == 1 => {
                    let c = out.name(b.controls[0])?;
                    format!("brif {c}, {}, {}", jump(&out, t)?, jump(&out, e)?)
                }
                ("Ret", []) => {
                    let Some(r) = self.result_of(b) else { return Err("return".into()) };
                    if self.resolve(r).ty.bits() != Some(result_bits) {
                        return Err("result type".into());
                    }
                    let r = out.name(r)?;
                    let r = if result_bits == 64 { r } else { out.unary(if result_signed { "sext.i64" } else { "uext.i64" }, &r) };
                    format!("return {r}")
                }
                (kind, _) => return Err(format!("a block of kind {kind}")),
            };
            out.text += &format!("  {end}\n");
        }
        out.text += "}\n";
        Ok((out.text, out.slots))
    }

    /// The values of `b` other than its phis, each after its arguments.
    fn ordered<'a>(&'a self, b: &'a Block) -> Result<Vec<&'a Value>, String> {
        let mut done = HashSet::new();
        let mut visiting = HashSet::new();
        let mut out = Vec::new();
        for &id in &b.values {
            let mut stack = vec![(id, false)];
            while let Some((id, ready)) = stack.pop() {
                if done.contains(&id) || self.home.get(&id) != Some(&b.id) {
                    continue;
                }
                let v = self.value(id);
                if v.op == "Phi" {
                    continue;
                }
                if ready {
                    done.insert(id);
                    out.push(v);
                    continue;
                }
                if !visiting.insert(id) {
                    return Err("a cycle".into());
                }
                stack.push((id, true));
                stack.extend(v.args.iter().map(|&a| (a, false)));
            }
        }
        Ok(out)
    }

    /// Emits the Forge IR of one value.
    fn emit(&self, v: &Value, out: &mut Emitter) -> Result<(), String> {
        let bits = |ty: Ty| ty.bits().ok_or_else(|| format!("{} of type {ty:?}", v.op));
        let arg = |out: &Emitter, i: usize| -> Result<String, String> { out.name(*v.args.get(i).ok_or("an argument")?) };
        let op = v.op.as_str();
        let def = format!("v{}", v.id);
        let line = match op {
            "InitMem" | "MakeResult" | "IsInBounds" | "IsSliceInBounds" | "PanicBounds" | "InlMark" => return Ok(()),
            "Copy" => {
                let a = arg(out, 0)?;
                out.names.insert(v.id, a);
                return Ok(());
            }
            "ArgIntReg" => {
                let reg = u8::try_from(v.aux_int).map_err(|_| "a register")?;
                // One that is not among the slots is not needed.
                let Ok(p) = out.slots.name(reg) else { return Ok(()) };
                if bits(v.ty)? == 64 {
                    out.names.insert(v.id, p);
                    return Ok(());
                }
                format!("trunc.i{} {p}", bits(v.ty)?)
            }
            "Const8" | "Const16" | "Const32" | "Const64" | "ConstBool" => format!("iconst.i{} {}", bits(v.ty)?, v.aux_int),
            "ConstNil" => "iconst.i64 0".into(),
            "Load" => format!("load.i{} {}", bits(v.ty)?, arg(out, 0)?),
            "AddPtr" => format!("iadd {}, {}", arg(out, 0)?, arg(out, 1)?),
            _ => {
                if let Some(op) = binary(op) {
                    let (x, mut y) = (arg(out, 0)?, arg(out, 1)?);
                    if op == "rotl" {
                        // Go rotates by an amount of any width, modulo the value's.
                        let y_bits = bits(self.value(v.args[1]).ty)?;
                        y = out.amount(&y, y_bits, bits(v.ty)?);
                    }
                    format!("{op} {x}, {y}")
                } else if let Some(op) = unary(op) {
                    format!("{op}.i{} {}", bits(v.ty)?, arg(out, 0)?)
                } else if let Some(cc) = compare(op) {
                    format!("icmp {cc} {}, {}", arg(out, 0)?, arg(out, 1)?)
                } else if let Some(to) = conversion(op) {
                    let (from, into) = (bits(self.value(v.args[0]).ty)?, bits(v.ty)?);
                    if from == into {
                        return Err(format!("operation {op} of a narrower value"));
                    }
                    format!("{to}.i{into} {}", arg(out, 0)?)
                } else if let Some((kind, x_bits, y_bits)) = shift(op) {
                    let (x, y) = (arg(out, 0)?, arg(out, 1)?);
                    out.shift(&def, kind, x_bits, &x, y_bits, &y, v.aux_int != 0);
                    out.names.insert(v.id, def);
                    return Ok(());
                } else {
                    return Err(format!("operation {op}"));
                }
            }
        };
        out.text += &format!("  {def} = {line}\n");
        out.names.insert(v.id, def);
        Ok(())
    }
}

/// A Forge IR function being written.
struct Emitter {
    text: String,
    names: HashMap<u32, String>,
    temps: u32,
    slots: Slots,
}

impl Emitter {
    fn name(&self, id: u32) -> Result<String, String> {
        self.names.get(&id).cloned().ok_or_else(|| format!("value {id} used before it is computed"))
    }

    fn temp(&mut self, inst: &str) -> String {
        self.temps += 1;
        let t = format!("t{}", self.temps);
        self.text += &format!("  {t} = {inst}\n");
        t
    }

    fn unary(&mut self, op: &str, x: &str) -> String {
        self.temp(&format!("{op} {x}"))
    }

    /// A shift or rotate amount `y` of `y_bits` as a value of `x_bits`: the
    /// same modulo `x_bits`.
    fn amount(&mut self, y: &str, y_bits: u8, x_bits: u8) -> String {
        match y_bits.cmp(&x_bits) {
            std::cmp::Ordering::Less => self.unary(&format!("uext.i{x_bits}"), y),
            std::cmp::Ordering::Greater => self.unary(&format!("trunc.i{x_bits}"), y),
            std::cmp::Ordering::Equal => y.to_string(),
        }
    }

    /// Go's shift `x << y`, `x >> y` (`kind` 'l', 'r' signed, 'u'
    /// unsigned) into `def`: amounts of the width or more shift everything
    /// out, unless the compiler proved them smaller (`bounded`).
    #[allow(clippy::too_many_arguments)]
    fn shift(&mut self, def: &str, kind: char, x_bits: u8, x: &str, y_bits: u8, y: &str, bounded: bool) {
        let amount = |e: &mut Emitter, y: &str| e.amount(y, y_bits, x_bits);
        let op = match kind {
            'l' => "ishl",
            'u' => "ushr",
            _ => "sshr",
        };
        if bounded {
            let n = amount(self, y);
            self.text += &format!("  {def} = {op} {x}, {n}\n");
            return;
        }
        let width = self.temp(&format!("iconst.i{y_bits} {x_bits}"));
        let big = self.temp(&format!("icmp uge {y}, {width}"));
        if kind == 'r' {
            let top = self.temp(&format!("iconst.i{y_bits} {}", x_bits - 1));
            let clamped = self.temp(&format!("select {big}, {top}, {y}"));
            let n = amount(self, &clamped);
            self.text += &format!("  {def} = sshr {x}, {n}\n");
        } else {
            let n = amount(self, y);
            let shifted = self.temp(&format!("{op} {x}, {n}"));
            let zero = self.temp(&format!("iconst.i{x_bits} 0"));
            self.text += &format!("  {def} = select {big}, {zero}, {shifted}\n");
        }
    }
}

/// How a function becomes a fast path.
#[derive(Debug)]
struct Plan {
    shape: &'static str,
    guards: Vec<Guard>,
    /// Bounds checks the guards prove: their blocks go on to their first
    /// successor.
    proven: HashSet<u32>,
    /// The vector code to write; without it, Go's operations are translated
    /// as they are, for Forge to vectorize.
    kernel: Option<Kernel>,
    /// How two parts of the loop make one, without a kernel.
    combine: Option<Combine>,
    /// Why the loop cannot be cut into parts, if it cannot.
    uncut: Option<&'static str>,
}

/// The loop of a function: `for i := 0; i < bound; i++`.
#[derive(Debug, Default)]
pub(crate) struct Loop {
    pub header: u32,
    /// The first block of the body.
    pub first: u32,
    /// The blocks of the body, each before its successors.
    pub region: Vec<u32>,
    /// The counter, a phi of the header.
    pub iv: u32,
    /// The header's other phi: an accumulator, or the memory when the body
    /// writes it.
    pub other: u32,
    /// Which argument of those phis comes from before the loop, and which
    /// from its last block.
    pub from_entry: usize,
    pub from_latch: usize,
    /// The argument register of the bound.
    pub bound: u8,
    /// The registers of the lengths and capacities of skipped bounds checks.
    limits: Vec<u8>,
    /// Loads before the loop.
    pub before: Vec<u32>,
    /// Whether the body branches, but for bounds checks.
    branches: bool,
    /// The step of the counter and the proven bounds checks.
    pub used: HashSet<u32>,
    /// The blocks that end in a bounds check the guards prove.
    pub proven: HashSet<u32>,
}

/// Width suffixes of Go's sized operations.
fn width(s: &str) -> Option<u8> {
    match s {
        "8" => Some(8),
        "16" => Some(16),
        "32" => Some(32),
        "64" => Some(64),
        _ => None,
    }
}

/// `op` without its width, when it ends in one.
fn sized<'a>(op: &'a str, names: &[&'a str]) -> Option<&'a str> {
    names.iter().copied().find(|n| op.strip_prefix(n).and_then(width).is_some())
}

pub(crate) fn binary(op: &str) -> Option<&'static str> {
    Some(match sized(op, &["Add", "Sub", "Mul", "And", "Or", "Xor", "RotateLeft"])? {
        "Add" => "iadd",
        "Sub" => "isub",
        "Mul" => "imul",
        "And" => "band",
        "Or" => "bor",
        "Xor" => "bxor",
        _ => "rotl",
    })
}

pub(crate) fn unary(op: &str) -> Option<&'static str> {
    Some(match sized(op, &["Com", "Neg"])? {
        "Com" => "bnot",
        _ => "ineg",
    })
}

pub(crate) fn compare(op: &str) -> Option<&'static str> {
    // Longest names first: `Less64U` is not `Less` of width `64U`.
    for (name, cc) in [("Less", "slt"), ("Leq", "sle"), ("Eq", "eq"), ("Neq", "ne")] {
        if let Some(rest) = op.strip_prefix(name) {
            if let Some(w) = rest.strip_suffix('U') {
                if width(w).is_some() && (name == "Less" || name == "Leq") {
                    return Some(if name == "Less" { "ult" } else { "ule" });
                }
            } else if width(rest).is_some() {
                return Some(cc);
            }
        }
    }
    None
}

/// `ZeroExt8to64` and the like: the Forge conversion.
pub(crate) fn conversion(op: &str) -> Option<&'static str> {
    let (name, rest) = [("ZeroExt", "uext"), ("SignExt", "sext"), ("Trunc", "trunc")].into_iter().find_map(|(n, f)| Some((f, op.strip_prefix(n)?)))?;
    let (from, to) = rest.split_once("to")?;
    let (from, to) = (width(from)?, width(to)?);
    let ok = if name == "trunc" { from > to } else { from < to };
    ok.then_some(name)
}

/// A widening of `bits`, from the width it returns.
fn extension(op: &str, bits: u8) -> Option<u8> {
    let rest = op.strip_prefix("ZeroExt").or_else(|| op.strip_prefix("SignExt"))?;
    let (from, to) = rest.split_once("to")?;
    (width(to)? == bits).then_some(width(from)?)
}

/// `Lsh64x8` and the like: the kind and the widths of the value and amount.
pub(crate) fn shift(op: &str) -> Option<(char, u8, u8)> {
    let (kind, rest) = if let Some(r) = op.strip_prefix("Lsh") {
        ('l', r)
    } else {
        let r = op.strip_prefix("Rsh")?;
        if let Some((x, y)) = r.split_once("Ux") {
            return Some(('u', width(x)?, width(y)?));
        }
        ('r', r)
    };
    let (x, y) = rest.split_once('x')?;
    Some((kind, width(x)?, width(y)?))
}

/// An operation that does nothing at run time: a constant, a copy, or the mark
/// of where a call was inlined, which is for tracebacks.
pub(crate) fn idle(op: &str) -> bool {
    op.starts_with("Const") || op == "Copy" || op == "InlMark"
}

/// The operations of a `scalar` fast path.
fn scalar_op(op: &str) -> bool {
    binary(op).is_some() || unary(op).is_some() || conversion(op).is_some() || shift(op).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `func SumU32(x []uint32) uint32 { for _, v := range x { a += v } }`
    /// as go1.27.4 describes it.
    const SUM_U32: &str = "forge-go-codegen 4
func k.SumU32
goos darwin
goarch arm64 0 1
param slice 4 0 1 2
result u32
general 0
entry 1
block 1 Plain 2 - -
v 1 1 InitMem mem 0 - -
v 7 1 Const32 u32 0 - -
v 8 1 Const64 i64 0 - -
v 23 1 Const64 i64 1 - -
v 15 1 ArgIntReg ptr 0 aux -
v 14 1 ArgIntReg i64 1 aux -
block 2 If 4,5 1,4 12
v 10 2 Phi i64 0 - 8,24
v 29 2 Phi u32 0 - 7,21
v 12 2 Less64 bool 0 - 10,14
block 4 Plain 2 2 -
v 24 4 Add64 i64 0 - 10,23
v 22 4 Const64 u64 2 - -
v 26 4 Lsh64x64 i64 1 - 10,22
v 17 4 AddPtr ptr 0 - 15,26
v 19 4 Load u32 0 - 17,1
v 21 4 Add32 u32 0 - 29,19
block 5 Ret - 2 27
v 27 5 MakeResult results 0 - 29,1
end
";

    /// `func DotN(a, b []int64, n int) int64`, with both bounds checks.
    const DOT_N: &str = "forge-go-codegen 4
func k.DotN
goos linux
goarch arm64 0 1
param slice 8 0 1 2
param slice 8 3 4 5
param i64 6
result i64
general 0
entry 1
block 1 Plain 2 - -
v 1 1 InitMem mem 0 - -
v 10 1 ArgIntReg i64 6 aux -
v 11 1 Const64 i64 0 - -
v 12 1 Const64 i64 0 - -
v 40 1 Const64 i64 1 - -
v 25 1 ArgIntReg ptr 0 aux -
v 43 1 ArgIntReg i64 1 aux -
v 39 1 ArgIntReg ptr 3 aux -
v 18 1 ArgIntReg i64 4 aux -
block 2 If 3,5 1,4 15
v 13 2 Phi i64 0 - 12,41
v 47 2 Phi i64 0 - 11,38
v 15 2 Less64 bool 0 - 13,10
block 3 If 6,7 2 20
v 20 3 IsInBounds bool 0 - 13,43
block 4 Plain 2 6 -
v 41 4 Add64 i64 0 - 13,40
v 34 4 AddPtr ptr 0 - 39,21
v 36 4 Load i64 0 - 34,1
v 37 4 Mul64 i64 0 - 26,36
v 38 4 Add64 i64 0 - 47,37
block 5 Ret - 2 44
v 44 5 MakeResult results 0 - 47,1
block 6 If 4,9 3 30
v 30 6 IsInBounds bool 0 - 13,18
v 31 6 Const64 u64 3 - -
v 21 6 Lsh64x64 i64 1 - 13,31
v 24 6 AddPtr ptr 0 - 25,21
v 26 6 Load i64 0 - 24,1
block 7 Exit - 3 22
v 22 7 PanicBounds mem 0 - 13,43,1
block 9 Exit - 6 32
v 32 9 PanicBounds mem 0 - 13,18,1
end
";

    const MIX: &str = "forge-go-codegen 4
func k.Mix
goos darwin
goarch arm64 0 1
param u64 0
param u64 1
result u64
general 0
entry 1
block 1 Ret - - 13
v 1 1 InitMem mem 0 - -
v 7 1 ArgIntReg u64 0 aux -
v 8 1 ArgIntReg u64 1 aux -
v 10 1 Mul64 u64 0 - 7,8
v 11 1 Add64 u64 0 - 10,8
v 12 1 Xor64 u64 0 - 11,7
v 13 1 MakeResult results 0 - 12,1
end
";

    fn parse(text: &str) -> Request {
        Request::parse(text).unwrap()
    }

    fn rejected(text: &str) -> String {
        let answer = ask(text);
        assert!(answer.starts_with("reject "), "{answer}");
        answer
    }

    /// The answer when nothing is left out.
    fn ask(text: &str) -> String {
        answer(text.as_bytes(), &Selection::All)
    }

    #[test]
    fn code_fuses_the_multiplications_go_fuses_and_no_other() {
        assert_eq!(fused_as_go(0, 0), Ok(()));
        assert_eq!(fused_as_go(6, 1), Ok(()));
        assert_eq!(fused_as_go(2, 2), Ok(()));
        assert_eq!(fused_as_go(6, 0), Err("6 fused multiplication instructions for 0 of Go's".into()));
        assert!(fused_as_go(0, 1).is_err() && fused_as_go(1, 2).is_err());
    }

    #[test]
    fn a_range_sum_becomes_a_guarded_reduction() {
        let plan = parse(SUM_U32).plan().unwrap();
        assert_eq!(plan.shape, "reduce");
        // Bound and length are the same register: no other guard.
        assert_eq!(plan.guards, [Guard::Ge(1, MIN_LEN), Guard::Le(1, MAX_LEN)]);
        let answer = ask(SUM_U32);
        assert!(answer.starts_with("ok reduce "), "{answer}");
        assert!(answer.contains("\nguard ge 1 8\nguard le 1 4096\n"), "{answer}");
        assert!(answer.ends_with("ret\nend\n"), "{answer}");
    }

    #[test]
    fn a_counted_dot_product_guards_both_lengths_and_proves_its_checks() {
        let plan = parse(DOT_N).plan().unwrap();
        assert_eq!(plan.shape, "dot");
        assert_eq!(plan.guards, [Guard::Ge(6, MIN_LEN), Guard::Le(6, MAX_LEN), Guard::Gr(1, 6), Guard::Gr(4, 6)]);
        assert_eq!(plan.proven, HashSet::from([3, 6]));
        let (ir, _) = parse(DOT_N).translate(&plan).unwrap();
        assert!(!ir.contains("block7") && !ir.contains("block9"), "{ir}");
        // NEON multiplies no 64-bit lanes: Forge's code for `int64` is
        // scalar, and Go keeps its own.
        assert_eq!(ask(DOT_N), "reject dot no vector code\n");
        // The same loop over `uint32` is vector code.
        let dot_u32 = DOT_N
            .replace("param slice 8", "param slice 4")
            .replace("result i64", "result u32")
            .replace("v 11 1 Const64 i64 0", "v 11 1 Const32 u32 0")
            .replace("Phi i64 0 - 11,38", "Phi u32 0 - 11,38")
            .replace("Load i64", "Load u32")
            .replace("Mul64 i64", "Mul32 u32")
            .replace("v 38 4 Add64 i64", "v 38 4 Add32 u32")
            .replace("v 31 6 Const64 u64 3", "v 31 6 Const64 u64 2");
        let answer = ask(&dot_u32);
        assert!(answer.starts_with("ok dot ") && answer.contains("\nguard gr 1 6\nguard gr 4 6\n"), "{answer}");
    }

    #[test]
    fn scalar_arithmetic_compiles_without_guards() {
        let answer = ask(MIX);
        assert!(answer.starts_with("ok scalar "), "{answer}");
        assert!(!answer.contains("guard"), "{answer}");
    }

    #[test]
    fn changed_bodies_are_declined() {
        // `a += v + 1`: the element is no longer added as it is.
        let plus_one = SUM_U32.replace("v 21 4 Add32 u32 0 - 29,19", "v 30 4 Const32 u32 1 - -\nv 31 4 Add32 u32 0 - 19,30\nv 21 4 Add32 u32 0 - 29,31");
        assert!(rejected(&plus_one).contains("not a supported reduction"));
        // A subtraction is no reduction either.
        let sub = SUM_U32.replace("Add32 u32 0 - 29,19", "Sub32 u32 0 - 29,19");
        assert!(rejected(&sub).contains("not a supported reduction"));
        // Reading the next element: `x[i+1]` is not proven in bounds.
        let next = SUM_U32.replace("v 26 4 Lsh64x64 i64 1 - 10,22", "v 26 4 Lsh64x64 i64 1 - 24,22");
        assert!(rejected(&next).contains("not a supported reduction"));
        // A read of a wider element than the slice holds.
        let wide = SUM_U32.replace("param slice 4 0 1 2", "param slice 2 0 1 2");
        assert!(rejected(&wide).contains("not a supported reduction"));
        // Counting from 1.
        let from_one = SUM_U32.replace("v 10 2 Phi i64 0 - 8,24", "v 10 2 Phi i64 0 - 23,24");
        assert!(rejected(&from_one).contains("loop counter"));
        // Counting by 2.
        let by_two = SUM_U32.replace("v 24 4 Add64 i64 0 - 10,23", "v 24 4 Add64 i64 0 - 10,22");
        assert!(rejected(&by_two).contains("loop counter"));
        // An unproven bounds check of another index.
        let other = DOT_N.replace("v 30 6 IsInBounds bool 0 - 13,18", "v 30 6 IsInBounds bool 0 - 41,18");
        assert!(rejected(&other).contains("loop body control flow"));
        // A loop bound that is not an argument.
        let constant = SUM_U32.replace("v 12 2 Less64 bool 0 - 10,14", "v 12 2 Less64 bool 0 - 10,23");
        assert!(rejected(&constant).contains("loop bound"));
        // Extra work in the body.
        let extra = SUM_U32.replace("v 21 4 Add32", "v 40 4 Mul32 u32 0 - 19,19\nv 21 4 Add32");
        assert!(rejected(&extra).contains("not a supported reduction"));
    }

    #[test]
    fn unknown_operations_and_shapes_are_declined() {
        let div = MIX.replace("Xor64 u64 0 - 11,7", "Div64u u64 0 - 11,7");
        assert!(rejected(&div).contains("operation Div64u"));
        let ret_only = "forge-go-codegen 4\nfunc k.Id\ngoos darwin\ngoarch arm64 0 1\nparam u64 0\nresult u64\ngeneral 0\nentry 1\nblock 1 Ret - - 3\nv 1 1 InitMem mem 0 - -\nv 2 1 ArgIntReg u64 0 aux -\nv 3 1 MakeResult results 0 - 2,1\nend\n";
        assert!(rejected(ret_only).contains("no arithmetic"));
        let windows = MIX.replace("goos darwin", "goos windows");
        assert!(rejected(&windows).contains("GOOS windows"));
        let ninth = MIX.replace("param u64 1\n", "param u64 8\n").replace("ArgIntReg u64 1 aux", "ArgIntReg u64 8 aux");
        // It is moved to a register C has for it.
        let answer = ask(&ninth);
        assert!(answer.starts_with("ok scalar ") && answer.contains("\nmove 1 8\n"), "{answer}");
    }

    #[test]
    fn malformed_requests_get_an_answer() {
        for bad in ["", "forge-go-codegen 3\nend\n", "forge-go-codegen 4\n", "forge-go-codegen 4\nblock x\nend\n", "\u{0}\u{1}"] {
            assert!(rejected(bad).contains("malformed request"), "{bad:?}");
        }
        assert!(rejected(&SUM_U32.replace("v 21 4 Add32 u32 0 - 29,19", "v 21 4 Add32 u32 0 - 29,99")).contains("malformed"));
        assert!(rejected(&SUM_U32.replace("\nend\n", "\n")).contains("no end"));
        let invalid_utf8 = [b"forge-go-codegen 4\n".as_slice(), &[0xff, 0xfe]].concat();
        assert!(answer(&invalid_utf8, &Selection::All).starts_with("reject - malformed request"));
    }

    #[test]
    fn go_shifts_saturate_unless_bounded() {
        let slots = Slots::new(Arch::Arm64, &BTreeSet::new()).unwrap();
        let mut out = Emitter { text: String::new(), names: HashMap::new(), temps: 0, slots };
        out.shift("v1", 'l', 64, "x", 64, "y", false);
        out.shift("v2", 'r', 32, "x", 8, "y", false);
        out.shift("v3", 'u', 8, "x", 64, "y", true);
        let text = out.text;
        assert!(text.contains("icmp uge y, t1") && text.contains("v1 = select t2, t4, t3"), "{text}");
        assert!(text.contains("t9 = uext.i32 t8") && text.contains("v2 = sshr x, t9"), "{text}");
        assert!(text.contains("t10 = trunc.i8 y") && text.contains("v3 = ushr x, t10"), "{text}");
    }

    #[test]
    fn the_translated_shift_semantics_match_go() {
        // `x << y` and `x >> y` with every amount class, through Forge.
        for (op, x, y, want) in [
            ("Lsh64x64", 1u64, 63u64, 1u64 << 63),
            ("Lsh64x64", 1, 64, 0),
            ("Lsh64x64", 1, 1 << 40, 0),
            ("Rsh64Ux64", u64::MAX, 65, 0),
            ("Rsh64x64", u64::MAX << 1, 200, u64::MAX),
            ("Rsh64x64", 1 << 62, 3, 1 << 59),
        ] {
            let text = format!(
                "forge-go-codegen 4\nfunc k.S\ngoos darwin\ngoarch arm64 0 1\nparam u64 0\nparam u64 1\nresult u64\ngeneral 0\nentry 1\nblock 1 Ret - - 4\nv 1 1 InitMem mem 0 - -\nv 2 1 ArgIntReg u64 0 aux -\nv 3 1 ArgIntReg u64 1 aux -\nv 5 1 {op} u64 0 - 2,3\nv 4 1 MakeResult results 0 - 5,1\nend\n"
            );
            let rq = parse(&text);
            let (ir, _) = rq.translate(&rq.plan().unwrap()).unwrap();
            let module = forge::ir::parse::parse_module(&ir).unwrap();
            forge::ir::verify::verify_module(&module).unwrap();
            let got = fold(&ir, x, y);
            assert_eq!(got, Some(want), "{op} {x:#x} {y}\n{ir}");
        }
    }

    /// Evaluates a straight-line translation of two `u64` arguments.
    fn fold(ir: &str, x: u64, y: u64) -> Option<u64> {
        let mut vals: HashMap<String, (u64, u8)> = HashMap::from([("p0".into(), (x, 64)), ("p1".into(), (y, 64))]);
        let mask = |v: u64, bits: u8| if bits == 64 { v } else { v & ((1 << bits) - 1) };
        for line in ir.lines().map(str::trim) {
            if let Some(r) = line.strip_prefix("return ") {
                return vals.get(r).map(|v| v.0);
            }
            let Some((def, inst)) = line.split_once(" = ") else { continue };
            let (op, args) = inst.split_once(' ')?;
            let args: Vec<&str> = args.split(", ").collect();
            let get = |i: usize| vals.get(args[i]).copied();
            let v = match op {
                "iconst.i8" | "iconst.i32" | "iconst.i64" => {
                    let bits = op[8..].parse().ok()?;
                    (mask(args[0].parse::<i64>().ok()? as u64, bits), bits)
                }
                "icmp" => {
                    let (cc, rest) = args[0].split_once(' ')?;
                    let (a, b) = (vals.get(rest)?.0, get(1)?.0);
                    assert_eq!(cc, "uge");
                    (u64::from(a >= b), 8)
                }
                "select" => {
                    let (c, a, b) = (get(0)?, get(1)?, get(2)?);
                    if c.0 != 0 { a } else { b }
                }
                "ishl" | "ushr" | "sshr" => {
                    let (a, n) = (get(0)?, get(1)?);
                    let n = (n.0 % u64::from(a.1)) as u32;
                    let v = match op {
                        "ishl" => a.0 << n,
                        "ushr" => a.0 >> n,
                        _ => ((a.0 as i64) >> n) as u64,
                    };
                    (mask(v, a.1), a.1)
                }
                _ => return None,
            };
            vals.insert(def.to_string(), v);
        }
        None
    }

    #[test]
    fn frames_round_trip_and_bad_frames_end_the_helper() {
        let mut buf = Vec::new();
        write_frame(&mut buf, b"hello").unwrap();
        assert_eq!(buf, [5, 0, 0, 0, b'h', b'e', b'l', b'l', b'o']);
        let mut r = &buf[..];
        assert_eq!(read_frame(&mut r).unwrap().as_deref(), Some(&b"hello"[..]));
        assert_eq!(read_frame(&mut r).unwrap(), None);
        // Truncated in the size or in the payload.
        assert!(read_frame(&mut &buf[..2]).is_err());
        assert!(read_frame(&mut &buf[..7]).is_err());
        // Oversized.
        let big = ((MAX_REQUEST + 1) as u32).to_le_bytes();
        assert!(read_frame(&mut &big[..]).is_err());
    }

    #[test]
    fn answers_name_their_items_as_the_compiler_reads_them() {
        let fast = Fast {
            shape: "reduce",
            align: 16,
            fused: 2,
            guards: vec![Guard::Ge(1, 16), Guard::Le(1, 4096), Guard::Gr(4, 1), Guard::Disjoint { a: 0, b: 3, len: 1, shift: 2 }],
            combine: Some(Combine { op: "add", start: Start::Const(7) }),
            uncut: None,
            sources: vec![(5, Source::Move(9)), (2, Source::Const(0x10))],
            items: Items::Arm64(vec![
                a64::Item::Word(0x8b020020),
                a64::Item::Cbz { nonzero: true, wide: false, reg: 3, target: 0 },
                a64::Item::Tbz { nonzero: false, bit: 33, reg: 9, target: 4 },
                a64::Item::B { cond: 1, target: 0 },
                a64::Item::Ret,
            ]),
        };
        assert_eq!(
            fast.encode(),
            "ok reduce 16 2\nguard ge 1 16\nguard le 1 4096\nguard gr 4 1\nguard dj 0 3 1 2\ncombine add const 7\nmove 5 9\nconst 2 0000000000000010\n\
             w 8b020020\ncbnz w 3 0\ntbz 33 9 4\nb 1 0\nret\nend\n"
        );
        let items = vec![x64::Item::Bytes(vec![0xc5, 0xf8, 0x77]), x64::Item::Jump { cond: 5, target: 0 }, x64::Item::Ret];
        let fast = Fast { guards: vec![Guard::Sse41], combine: None, uncut: Some("it computes with a length"), sources: Vec::new(), items: Items::Amd64(items), ..fast };
        assert_eq!(fast.encode(), "ok reduce 16 2\nguard sse41\nuncut it computes with a length\nx c5f877\nj 5 0\nret\nend\n");
    }
}
