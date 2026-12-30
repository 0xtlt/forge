//! Preprocess directly to interned tokens. Ordinary source runs need no
//! per-line buffers. Macro arguments are prescanned except next to # or ##.
use crate::{Config, Res, Standard, headers, lex::*, x86::Features};
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};
use std::path::{Path, PathBuf};
use std::rc::Rc;

struct Macro {
    args: Option<Map<Id, usize>>,
    variadic: bool,
    body: Vec<Tok>,
}
// Only materialize an argument cache if prescanning it has side effects
// or __VA_OPT__ needs to test the expanded tokens before substitution.
struct Arguments<'a> {
    raw: Vec<&'a [Tok]>,
    expanded: Vec<Option<Vec<Tok>>>,
    omitted: bool,
}

// One counter covers the whole translation unit, including headers, argument
// prescans, rescans and directives. Limit the share a single invocation can
// consume so even an empty replacement tree fails before doing millions of calls.
const TU_BUDGET: usize = 32_000_000;
const INVOCATION_BUDGET: usize = 1 << 18;

struct Pp<'a> {
    work: usize,
    limit: usize,
    depth: usize,
    opt: &'a Config,
    p: Pool,
    macros: Map<Id, Rc<Macro>>,
    // Names which may expand outside a condition, indexed by spelling.
    // Leaving an entry set after #undef only costs a table lookup.
    expandable: Vec<bool>,
    // The last token out names a function macro and ended the input of its
    // scan: a '(' that follows calls it. Nothing came after it, not even a
    // macro that expands to nothing.
    open: bool,
    once: Set<PathBuf>,
    deps: crate::deps::Inputs,
    in_system_header: bool,
    output: Vec<Tok>,
    file_id: Id,
    line_id: Id,
    counter_id: Option<Id>,
    counter: u32,
    condition_file: Option<(u16, usize)>,
    // Those of the functions to come, and what #pragma GCC push_options kept.
    features: Features,
    options: Vec<Features>,
}
pub fn preprocess(opt: &Config, path: &Path) -> Res<(Pool, Vec<Tok>)> {
    tokens(opt, path, true)
}

pub fn tokens(opt: &Config, path: &Path, compile: bool) -> Res<(Pool, Vec<Tok>)> {
    let mut pp = Pp::new(opt);
    let mut head = String::from(
        "#define __STDC__ 1\n#define __STDC_HOSTED__ 1\n#define __LP64__ 1\n#define _LP64 1\n#define __SIZEOF_POINTER__ 8\n#define __SIZEOF_INT128__ 16\n#define __SIZEOF_LONG__ 8\n#define __SIZEOF_INT__ 4\n#define __ORDER_LITTLE_ENDIAN__ 1234\n#define __BYTE_ORDER__ 1234\n",
    );
    let version = match opt.standard {
        Standard::C99 => 199901,
        Standard::C11 => 201112,
        Standard::C17 => 201710,
        Standard::C23 => 202311,
    };
    head.push_str(&format!("#define __STDC_VERSION__ {version}L\n"));
    if opt.standard >= Standard::C11 {
        head.push_str("#define __STDC_NO_VLA__ 1\n");
    }
    if opt.pthread {
        head.push_str("#define _REENTRANT 1\n");
    }
    let pic = if opt.apple() { 2 } else { opt.pic };
    if pic != 0 {
        head.push_str(&format!("#define __pic__ {pic}\n#define __PIC__ {pic}\n"));
        if opt.pie && !opt.apple() {
            head.push_str(&format!("#define __pie__ {pic}\n#define __PIE__ {pic}\n"));
        }
    }
    if opt.strict {
        head.push_str("#define __STRICT_ANSI__ 1\n");
    }
    head.push_str(if opt.apple() {
        "#define __APPLE__ 1\n#define __MACH__ 1\n#define __BIGGEST_ALIGNMENT__ 8\n"
    } else {
        "#define __linux__ 1\n#define __unix__ 1\n#define __BIGGEST_ALIGNMENT__ 16\n"
    });
    head.push_str(if opt.x86() {
        "#define __x86_64__ 1\n#define __amd64__ 1\n#define __SSE__ 1\n#define __SSE2__ 1\n#define __SSE_MATH__ 1\n#define __SSE2_MATH__ 1\n"
    } else {
        headers::AARCH64
    });
    if !opt.char_ty().signed() {
        head.push_str("#define __CHAR_UNSIGNED__ 1\n");
    }
    if opt.apple() {
        head.push_str("#define __arm64__ 1\n#define __ARM_FEATURE_CRC32 1\n");
    }
    if opt.level != forge::OptLevel::O0 {
        head.push_str("#define __OPTIMIZE__ 1\n");
    }
    if matches!(
        opt.inline,
        forge::InlinePolicy::Size | forge::InlinePolicy::MinSize
    ) {
        head.push_str("#define __OPTIMIZE_SIZE__ 1\n");
    }
    head.push_str(headers::EXTENSIONS);
    head.push_str(if opt.apple() || opt.x86() {"#define __WCHAR_MAX__ 2147483647\n#define __WCHAR_MIN__ (-__WCHAR_MAX__-1)\n#define __WCHAR_TYPE__ int\n"} else {"#define __WCHAR_MAX__ 4294967295U\n#define __WCHAR_MIN__ 0U\n#define __WCHAR_TYPE__ unsigned int\n"});
    head.push_str(if opt.apple() || opt.ld64 {
        "#define __SIZEOF_LONG_DOUBLE__ 8\n"
    } else {
        "#define __SIZEOF_LONG_DOUBLE__ 16\n"
    });
    if opt.hosted || opt.nostd {
        head.push_str(headers::HOSTED);
        head.push_str(if opt.apple() { "#define __APPLE_CC__ 6000\n#define __LITTLE_ENDIAN__ 1\n#define __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ 110000\n" } else { "#define __ELF__ 1\n" });
    }
    for name in opt.features.macros() {
        head.push_str(&format!("#define {name} 1\n"));
    }
    for (define, name) in &opt.defines {
        if *define {
            let (k, v) = name.split_once('=').unwrap_or((name, "1"));
            head.push_str(&format!("#define {k} {v}\n"));
        } else {
            head.push_str(&format!("#undef {name}\n"));
        }
    }
    pp.source(Path::new("<command-line>"), &head, 0, 0)?;
    if compile {
        // The parser's ABI declarations are internal. In particular,
        // emitting them with -E would redeclare Clang's __builtin_va_list.
        pp.source(Path::new("<compiler>"), headers::VARARGS, 0, 0)?;
    }
    if opt.deps.enabled {
        if opt.apple() {
            let settings = opt.sdk.join("SDKSettings.json");
            if settings.is_file() {
                pp.deps.record(&settings, false);
            }
        }
        if path != Path::new("-") {
            pp.deps.record(path, true);
        }
    }
    for name in &opt.forced {
        let Some(header) = pp.locate(Path::new("<command-line>"), name, true, 0) else {
            if opt.deps.generated {
                pp.deps.record(Path::new(name), false);
                continue;
            }
            fail!("include file '{name}' not found");
        };
        pp.read_header(header, 0)?;
    }
    if path == Path::new("-") {
        let input = std::io::read_to_string(std::io::stdin().lock()).map_err(|e| e.to_string())?;
        pp.source(Path::new("<stdin>"), &input, 0, 0)?;
    } else {
        pp.read(path, 0, 0)?;
    }
    let t = pp.output.last().copied().unwrap_or_default();
    pp.output.push(Tok { id: 0, ..t });
    if opt.deps.enabled {
        pp.deps.emit(&opt.deps, path)?;
    }
    Ok((pp.p, pp.output))
}
struct Header {
    system: bool,
    path: PathBuf,
    text: Option<&'static str>,
    resume: usize,
}
impl<'a> Pp<'a> {
    fn new(opt: &'a Config) -> Self {
        let mut p = Pool::default();
        p.id("");
        let line_id = p.id("__LINE__");
        let file_id = p.id("__FILE__");
        let counter_id = Some(p.id("__COUNTER__"));
        p.id("__forge_has_builtin");
        p.id("__forge_has_attribute");
        let last = p.id("__forge_has_c_attribute");
        Self {
            expandable: vec![true; last as usize + 1],
            open: false,
            work: 0,
            limit: TU_BUDGET,
            depth: 0,
            opt,
            line_id,
            counter_id,
            counter: 0,
            condition_file: None,
            file_id,
            p,
            macros: Map::default(),
            once: Set::default(),
            deps: crate::deps::Inputs::default(),
            in_system_header: false,
            output: vec![],
            features: opt.features,
            options: vec![],
        }
    }
    fn read(&mut self, path: &Path, depth: u32, resume: usize) -> Res<()> {
        let key = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if self.once.contains(&key) {
            return Ok(());
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.source(path, &text, depth, resume)
    }
    fn header_name(&mut self, tokens: &[Tok], blocked: &mut Vec<Id>) -> Res<(String, bool)> {
        let mut line = vec![];
        // Literal header names are opaque, even when a component (stat, for
        // example) has a function or object macro of the same name.
        let tokens = if tokens.first().is_some_and(|t| self.p.get(t.id) == "<") {
            tokens
        } else {
            self.expand(tokens, blocked, &mut line)?;
            &line
        };
        let mut name = tokens.iter().map(|t| self.p.get(t.id)).collect::<String>();
        let quoted = name.starts_with('"') && name.ends_with('"');
        if name.len() < 3 || !(quoted || (name.starts_with('<') && name.ends_with('>'))) {
            fail!("invalid include {name}");
        }
        name.pop();
        name.remove(0);
        Ok((name, quoted))
    }
    // Remember the search slot that succeeded. Prefix matching the path
    // cannot distinguish a nested include directory from its parent.
    fn locate(&self, path: &Path, name: &str, quoted: bool, start: usize) -> Option<Header> {
        // All of these have the same declarations here.
        let own = match name {
            _ if !self.opt.x86() => name,
            "emmintrin.h" | "pmmintrin.h" | "tmmintrin.h" | "smmintrin.h" | "nmmintrin.h"
            | "wmmintrin.h" | "x86intrin.h" | "xmmintrin.h" => "immintrin.h",
            _ => name,
        };
        if start == 0
            && quoted
            && let Some(parent) = path.parent()
        {
            let f = parent.join(name);
            if f.is_file() {
                return Some(Header {
                    path: f,
                    text: None,
                    resume: 0,
                    system: self.in_system_header,
                });
            }
        }
        // Preserve absolute search slots even when an angle include
        // skips quote-only directories. Explicit system paths survive
        // -nostdinc and follow all user paths regardless of option order.
        let start = if quoted {
            start
        } else {
            start.max(self.opt.quotes.len())
        };
        let dirs = self
            .opt
            .quotes
            .iter()
            .chain(&self.opt.includes)
            .chain(&self.opt.user_system)
            .map(Some)
            .chain((!self.opt.nostd).then_some(None))
            .chain(self.opt.system.iter().filter(|_| !self.opt.nostd).map(Some));
        for (i, dir) in dirs.enumerate().skip(start) {
            let resume = i + 1;
            if let Some(dir) = dir {
                let f = dir.join(name);
                if f.is_file() {
                    return Some(Header {
                        path: f,
                        text: None,
                        system: i >= self.opt.quotes.len() + self.opt.includes.len(),
                        resume,
                    });
                }
            } else if (!self.opt.hosted
                || matches!(
                    own,
                    "stddef.h"
                        | "stdbool.h"
                        | "stdarg.h"
                        | "stdatomic.h"
                        | "limits.h"
                        | "float.h"
                        | "arm_acle.h"
                        | "arm_neon.h"
                        | "immintrin.h"
                        | "mm_malloc.h"
                        | "cpuid.h"
                ))
                && let Some(text) = headers::header(own, self.opt.apple(), self.opt.x86())
            {
                return Some(Header {
                    path: PathBuf::from(format!("<{own}>")),
                    text: Some(text),
                    system: true,
                    resume,
                });
            }
        }
        None
    }
    fn include(&mut self, path: &Path, tokens: &[Tok], depth: u32, next: Option<usize>) -> Res<()> {
        let (name, quoted) = self.header_name(tokens, &mut vec![])?;
        let Some(header) = self.locate(path, &name, quoted && next.is_none(), next.unwrap_or(0))
        else {
            if self.opt.deps.generated {
                self.deps.record(Path::new(&name), false);
                return Ok(());
            }
            fail!("include file '{name}' not found");
        };
        self.read_header(header, depth)
    }
    fn dependency(&mut self, header: &Header) {
        if self.opt.deps.enabled
            && header.text.is_none()
            && !(header.system && self.opt.deps.users_only)
        {
            self.deps.record(&header.path, false);
        }
    }
    fn read_header(&mut self, header: Header, depth: u32) -> Res<()> {
        self.dependency(&header);
        let previous = std::mem::replace(&mut self.in_system_header, header.system);
        let result = if let Some(text) = header.text {
            if self.once.contains(&header.path) {
                Ok(())
            } else {
                self.source(&header.path, text, depth + 1, header.resume)
            }
        } else {
            self.read(&header.path, depth + 1, header.resume)
        };
        self.in_system_header = previous;
        result
    }
    fn source(&mut self, path: &Path, text: &str, depth: u32, resume: usize) -> Res<()> {
        if depth > 64 {
            fail!("include nesting limit exceeded");
        }
        // Expansion alone misses comments, whitespace and skipped branches.
        // Debit included bytes before lexing and tokens before filtering.
        if depth != 0 {
            self.include_work(path, text.len())?;
        }
        let file = self
            .p
            .files
            .len()
            .try_into()
            .map_err(|_| "too many files")?;
        self.p.files.push(path.display().to_string());
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let converted;
        let text = if self
            .opt
            .trigraphs
            .unwrap_or(self.opt.strict && self.opt.standard < Standard::C23)
        {
            converted = trigraphs(text);
            &converted
        } else {
            text
        };
        let mut src = lex(&mut self.p, file, text)?;
        if depth != 0 {
            self.include_work(path, src.len())?;
        }
        let mut logical = file;
        let mut delta = 0i64;
        // Each conditional stores parent state, whether any branch was
        // selected, and whether an else has already appeared.
        let mut stack: Vec<(bool, bool, bool)> = vec![];
        let mut active = true;
        let mut i = 0;
        while i < src.len() {
            let t = src[i];
            let start = i;
            i += 1;
            if !t.bol || self.p.get(t.id) != "#" {
                while i < src.len() && !(src[i].bol && self.p.get(src[i].id) == "#") {
                    i += 1;
                }
                if active {
                    if delta != 0 || logical != file {
                        for token in &mut src[start..i] {
                            token.file = logical;
                            token.line = (i64::from(token.line) + delta)
                                .try_into()
                                .map_err(|_| "line number overflow")?;
                        }
                    }
                    let mut out = std::mem::take(&mut self.output);
                    let begin = out.len();
                    self.expand(&src[start..i], &mut vec![], &mut out)?;
                    self.pragmas(path, &mut out, begin)?;
                    self.output = out;
                }
                continue;
            }
            while i < src.len() && !src[i].bol {
                i += 1;
            }
            let physical = t.line;
            if delta != 0 || logical != file {
                for token in &mut src[start..i] {
                    token.file = logical;
                    token.line = (i64::from(token.line) + delta)
                        .try_into()
                        .map_err(|_| "line number overflow")?;
                }
            }
            let t = src[start];
            let Some((cmd, args)) = src[start + 1..i].split_first() else {
                continue;
            };
            let first = args.first().map_or(0, |t| t.id);
            let name = self.p.get(cmd.id);
            match name {
                "if" | "ifdef" | "ifndef" => {
                    let selected = active
                        && if name == "if" {
                            self.cond(args, file, resume)?
                        } else {
                            if args.len() != 1 {
                                fail!("{}: expected one macro name", self.p.loc(t));
                            }
                            self.defined(first) != (name == "ifndef")
                        };
                    stack.push((active, selected, false));
                    active = selected;
                }
                "else" | "elif" | "elifdef" | "elifndef" => {
                    let (parent, seen, done) =
                        stack.last_mut().ok_or("unmatched #else or #elif")?;
                    if *done {
                        fail!("{}: directive after #else", self.p.loc(t));
                    }
                    *done = name == "else";
                    active = *parent
                        && !*seen
                        && match name {
                            "else" => true,
                            "elif" => self.cond(args, file, resume)?,
                            _ => {
                                if args.len() != 1 || !ident(self.p.get(first)) {
                                    fail!("{}: expected one macro name", self.p.loc(t));
                                }
                                self.defined(first) != (name == "elifndef")
                            }
                        };
                    *seen |= active;
                }
                "endif" => active = stack.pop().ok_or("unmatched #endif")?.0,
                _ if !active => {}
                "pragma" if self.p.get(first) == "once" => {
                    self.once
                        .insert(path.canonicalize().unwrap_or_else(|_| path.to_owned()));
                }
                "define" => self.define(args)?,
                "undef" if args.len() == 1 => {
                    self.macros.remove(&first);
                    if self.counter_id == Some(first) {
                        self.counter_id = None;
                    }
                }
                "pragma" if self.p.get(first) == "GCC" => {
                    let mut out = std::mem::take(&mut self.output);
                    self.gcc_pragma(t, &args[1..], &mut out)?;
                    self.output = out;
                }
                "pragma" if self.p.get(first) == "pack" => {
                    self.charge(t, args.len())?;
                    self.output.push(Tok {
                        id: self.p.id("__forge_pack"),
                        ..t
                    });
                    self.output.extend_from_slice(&args[1..]);
                }
                "line" => {
                    let mut args2 = vec![];
                    self.expand(args, &mut vec![], &mut args2)?;
                    let (num, rest) = args2.split_first().ok_or("missing line number")?;
                    let n = self
                        .p
                        .get(num.id)
                        .parse::<i32>()
                        .map_err(|_| "bad line number")?;
                    // GNU line markers can restart an amalgamated file at zero.
                    if n < 0 {
                        fail!("bad line number");
                    }
                    delta = i64::from(n) - i64::from(physical) - 1;
                    if let [name] = rest
                        && self.p.get(name.id).starts_with('"')
                    {
                        let bytes = literal(self.p.get(name.id))?;
                        logical = self
                            .p
                            .files
                            .len()
                            .try_into()
                            .map_err(|_| "too many files")?;
                        self.p
                            .files
                            .push(String::from_utf8(bytes).map_err(|_| "bad #line filename")?);
                    } else if !rest.is_empty() {
                        fail!("invalid #line directive");
                    }
                }
                "warning" => eprintln!("{}: warning: {}", self.p.loc(t), self.join(args)),
                "pragma" if matches!(self.p.get(first), "clang" | "mark" | "STDC") => {}
                "include" | "include_next" => self
                    .include(
                        path,
                        args,
                        depth,
                        (name == "include_next").then_some(resume),
                    )
                    .map_err(|e| format!("{}: {e}", self.p.loc(t)))?,
                "error" => fail!("{}: #error {}", self.p.loc(t), self.join(args)),
                _ => fail!(
                    "{}: unsupported directive #{name} {}",
                    self.p.loc(t),
                    self.join(args)
                ),
            }
        }
        if !stack.is_empty() {
            fail!("{}: missing #endif", path.display());
        }
        Ok(())
    }
    // C11 6.10.9: destringize after macro replacement. Compact the run
    // in one pass so repeated operators never shift the remaining tail.
    fn pragmas(&mut self, path: &Path, out: &mut Vec<Tok>, start: usize) -> Res<()> {
        let pragma = self.p.id("_Pragma");
        let Some(first) = out[start..].iter().position(|t| t.id == pragma) else {
            return Ok(());
        };
        let expanded = out.split_off(start + first);
        let mut rest = expanded.as_slice();
        while let Some((&t, tail)) = rest.split_first() {
            rest = tail;
            if t.id != pragma {
                out.push(t);
                continue;
            }
            let [l, token, r, tail @ ..] = rest else {
                fail!("incomplete _Pragma")
            };
            let text = self.p.get(token.id);
            if self.p.get(l.id) != "(" || !text.starts_with('"') || self.p.get(r.id) != ")" {
                fail!("invalid _Pragma");
            }
            rest = tail;
            let value = String::from_utf8(literal(text)?).map_err(|_| "invalid pragma text")?;
            self.charge(t, value.len())?;
            let args = lex(&mut self.p, t.file, &value)?;
            let Some(first) = args.first() else { continue };
            match self.p.get(first.id) {
                "once" => {
                    self.once
                        .insert(path.canonicalize().unwrap_or_else(|_| path.to_owned()));
                }
                "pack" => {
                    out.push(Tok {
                        id: self.p.id("__forge_pack"),
                        ..t
                    });
                    out.extend_from_slice(&args[1..]);
                }
                "GCC" => self.gcc_pragma(t, &args[1..], out)?,
                "clang" | "mark" | "STDC" => {}
                _ => fail!("unsupported _Pragma {value}"),
            }
        }
        Ok(())
    }
    // Those that change the code: the extensions of the functions that
    // follow, for the parser and in the macros that announce them.
    fn gcc_pragma(&mut self, t: Tok, args: &[Tok], out: &mut Vec<Tok>) -> Res<()> {
        let Some((name, args)) = args.split_first() else {
            return Ok(());
        };
        let features = match self.p.get(name.id) {
            "visibility" => {
                let argument = match args {
                    [op] if self.p.get(op.id) == "pop" => "pop".to_owned(),
                    [op, left, kind, right]
                        if self.p.get(op.id) == "push"
                            && self.p.get(left.id) == "("
                            && self.p.get(right.id) == ")"
                            && matches!(
                                self.p.get(kind.id),
                                "default" | "hidden" | "internal" | "protected"
                            ) =>
                    {
                        format!("push({})", self.p.get(kind.id))
                    }
                    _ => fail!("{}: unsupported #pragma GCC visibility", self.p.loc(t)),
                };
                let spelling = format!("#pragma GCC visibility {argument}");
                out.push(Tok {
                    id: self.p.id(&spelling),
                    bol: true,
                    ..t
                });
                return Ok(());
            }
            // As the attribute. The other options are left out, as by Clang.
            "optimize" => {
                for arg in args {
                    let text = self.p.get(arg.id);
                    let off = |s: &[u8]| matches!(s, b"O0" | b"-O0" | b"0");
                    if match text.starts_with('"') {
                        true => literal(text)?.split(|&c| c == b',').any(off),
                        false => off(text.as_bytes()),
                    } {
                        fail!("{}: unsupported #pragma GCC optimize {text}", self.p.loc(t));
                    }
                }
                return Ok(());
            }
            _ if !self.opt.x86() => return Ok(()),
            "push_options" => {
                self.options.push(self.features);
                return Ok(());
            }
            "pop_options" => self.options.pop().ok_or("unmatched pop_options")?,
            "reset_options" => self.opt.features,
            "target" => {
                let mut all = self.features;
                for arg in args {
                    match self.p.get(arg.id) {
                        "(" | ")" | "," => {}
                        text if text.starts_with('"') => {
                            let list = String::from_utf8(literal(text)?)
                                .map_err(|_| "invalid target options")?;
                            all = all.with(Features::parse(&list)?);
                        }
                        text => fail!("invalid target options '{text}'"),
                    }
                }
                all
            }
            _ => return Ok(()),
        };
        for name in self.features.macros().chain(features.macros()) {
            let id = self.p.id(name);
            self.macros.remove(&id);
        }
        for name in features.macros() {
            let one = [name, "1"].map(|s| Tok {
                id: self.p.id(s),
                bol: false,
                space: true,
                ..t
            });
            self.define(&one)?;
        }
        self.features = features;
        let bits = features.bits().to_string();
        out.extend(["__forge_target", &bits].map(|s| Tok {
            id: self.p.id(s),
            ..t
        }));
        Ok(())
    }
    fn defined(&self, id: Id) -> bool {
        id == self.line_id
            || id == self.file_id
            || self.counter_id == Some(id)
            || self.macros.contains_key(&id)
    }
    fn define(&mut self, line: &[Tok]) -> Res<()> {
        let (key, mut body) = line.split_first().ok_or("missing macro name")?;
        if !ident(self.p.get(key.id)) {
            fail!("invalid macro name");
        }
        let mut args = None;
        let mut variadic = false;
        if body
            .first()
            .is_some_and(|t| !t.space && self.p.get(t.id) == "(")
        {
            body = &body[1..];
            let mut ids = Map::default();
            loop {
                let (t, rest) = body.split_first().ok_or("unterminated macro definition")?;
                body = rest;
                if self.p.get(t.id) == ")" {
                    break;
                }
                if self.p.get(t.id) == "..." {
                    let (end, rest) = body.split_first().ok_or("unterminated variadic macro")?;
                    if self.p.get(end.id) != ")" {
                        fail!("ellipsis must be last");
                    }
                    body = rest;
                    ids.insert(self.p.id("__VA_ARGS__"), ids.len());
                    variadic = true;
                    break;
                }
                if !ident(self.p.get(t.id))
                    || self.p.get(t.id) == "__VA_ARGS__"
                    || ids.contains_key(&t.id)
                {
                    fail!("{}: invalid or unsupported macro parameter", self.p.loc(*t));
                }
                ids.insert(t.id, ids.len());
                let (sep, rest) = body.split_first().ok_or("unterminated macro definition")?;
                body = rest;
                match self.p.get(sep.id) {
                    ")" => break,
                    "," => {}
                    "..." if body.first().is_some_and(|t| self.p.get(t.id) == ")") => {
                        body = &body[1..];
                        variadic = true;
                        break;
                    }
                    _ => fail!("expected ',' or ')' in macro"),
                }
            }
            args = Some(ids);
        }
        if self.counter_id == Some(key.id) {
            self.counter_id = None;
        }
        if variadic {
            let mut j = 0;
            while j < body.len() {
                if self.p.get(body[j].id) == "__VA_OPT__" {
                    j = self.va_end(body, j + 1)?;
                }
                j += 1;
            }
        }
        let id = key.id as usize;
        if id >= self.expandable.len() {
            self.expandable.resize(id + 1, false);
        }
        self.expandable[id] = true;
        self.macros.insert(
            key.id,
            Rc::new(Macro {
                args,
                variadic,
                body: body.to_vec(),
            }),
        );
        Ok(())
    }
    fn join(&self, s: &[Tok]) -> String {
        let mut str = String::new();
        for t in s {
            if !str.is_empty() && t.space {
                str.push(' ');
            }
            str.push_str(self.p.get(t.id));
        }
        str
    }
    fn include_work(&mut self, path: &Path, n: usize) -> Res<()> {
        if n > self.limit - self.work {
            fail!("{}: preprocessor include budget exceeded", path.display());
        }
        self.work += n;
        Ok(())
    }
    fn charge(&mut self, t: Tok, n: usize) -> Res<()> {
        if n > self.limit - self.work {
            fail!("{}: macro expansion budget exceeded", self.p.loc(t));
        }
        self.work += n;
        Ok(())
    }
    // The closing parenthesis of a va-opt replacement list. Validate even
    // unused definitions and empty calls. Nested va-opt is ill-formed.
    fn va_end(&self, body: &[Tok], open: usize) -> Res<usize> {
        if body.get(open).is_none_or(|t| self.p.get(t.id) != "(") {
            fail!("expected '(' after __VA_OPT__");
        }
        let mut depth = 0;
        for (i, t) in body.iter().enumerate().skip(open + 1) {
            match self.p.get(t.id) {
                "__VA_OPT__" => fail!("nested __VA_OPT__"),
                "(" => depth += 1,
                ")" if depth == 0 => {
                    if i > open + 1
                        && [body[open + 1], body[i - 1]]
                            .iter()
                            .any(|x| self.p.get(x.id) == "##")
                    {
                        fail!("misplaced ## in __VA_OPT__");
                    }
                    return Ok(i);
                }
                ")" => depth -= 1,
                _ => {}
            }
        }
        fail!("unterminated __VA_OPT__")
    }
    fn stringize(&mut self, t: Tok, tokens: &[Tok]) -> Res<Tok> {
        // Nested stringizing can double the spelling of a single token on
        // every pass. Charge before allocating it.
        for a in tokens {
            self.charge(t, self.p.get(a.id).len() + 1)?;
        }
        let value = format!("{:?}", self.join(tokens));
        Ok(Tok {
            id: self.p.id(&value),
            ..t
        })
    }
    fn argument(
        &mut self,
        t: Tok,
        args: &mut Arguments<'_>,
        n: usize,
        blocked: &mut Vec<Id>,
        out: &mut Vec<Tok>,
        remember: bool,
    ) -> Res<()> {
        if let Some(Some(saved)) = args.expanded.get(n) {
            self.charge(t, saved.len())?;
            out.extend_from_slice(saved);
            return Ok(());
        }
        let start = out.len();
        let counter = self.counter;
        if self.expand(args.raw[n], blocked, out)? {
            out.push(Tok {
                id: 0,
                space: true,
                ..t
            });
        }
        if remember || self.counter != counter {
            self.charge(t, out.len() - start)?;
            if args.expanded.is_empty() {
                args.expanded.resize_with(args.raw.len(), || None);
            }
            args.expanded[n] = Some(out[start..].to_vec());
        }
        Ok(())
    }
    fn substitute(
        &mut self,
        t: Tok,
        m: &Macro,
        body: &[Tok],
        args: &mut Arguments<'_>,
        blocked: &mut Vec<Id>,
    ) -> Res<(Vec<Tok>, bool)> {
        let arg = |id| m.args.as_ref().and_then(|a| a.get(&id).copied());
        self.charge(t, body.len())?;
        let mut sub = Vec::with_capacity(body.len());
        let mut j = 0;
        let mut paste = false;
        while j < body.len() {
            let k = body[j];
            j += 1;
            let old = sub.len();
            match self.p.get(k.id) {
                "##" => {
                    if j == 1 || j == body.len() {
                        fail!("misplaced ##");
                    }
                    if m.variadic
                        && self.p.get(body[j - 2].id) == ","
                        && arg(body[j].id) == Some(args.raw.len() - 1)
                    {
                        if args.omitted {
                            sub.pop();
                            j += 1;
                        }
                        continue;
                    }
                    paste = true;
                    continue;
                }
                op @ ("__VA_OPT__" | "#")
                    if m.variadic
                        && (op == "__VA_OPT__"
                            || body
                                .get(j)
                                .is_some_and(|x| self.p.get(x.id) == "__VA_OPT__")) =>
                {
                    let stringify = op == "#";
                    j += usize::from(stringify);
                    let end = self.va_end(body, j)?;
                    let mut expanded = vec![];
                    self.argument(t, args, args.raw.len() - 1, blocked, &mut expanded, true)?;
                    let tokens = if expanded.iter().any(|x| x.id != 0) {
                        self.substitute(t, m, &body[j + 1..end], args, blocked)?.0
                    } else {
                        vec![]
                    };
                    if stringify {
                        sub.push(self.stringize(t, &tokens)?);
                    } else {
                        sub.extend(tokens);
                    }
                    j = end + 1;
                }
                "#" if m.args.is_some() => {
                    let n = body
                        .get(j)
                        .and_then(|a| arg(a.id))
                        .ok_or("# requires a macro parameter")?;
                    j += 1;
                    sub.push(self.stringize(t, args.raw[n])?);
                }
                _ => {
                    if let Some(n) = arg(k.id) {
                        if paste || body.get(j).is_some_and(|a| self.p.get(a.id) == "##") {
                            self.charge(t, args.raw[n].len())?;
                            sub.extend_from_slice(args.raw[n]);
                        } else {
                            self.argument(t, args, n, blocked, &mut sub, false)?;
                        }
                    } else {
                        sub.push(Tok { id: k.id, ..t });
                    }
                }
            }
            // Use the parameter's separation in the replacement list.
            // Keep a placemarker even for an empty expanded argument.
            if sub.len() == old {
                sub.push(Tok { id: 0, ..t });
            }
            // A leading empty parameter must not leak the whitespace
            // between the definition's name and its first token.
            sub[old].space = old != 0 && k.space;
            if paste {
                if old == 0 {
                    fail!("invalid ## operand");
                }
                self.charge(
                    t,
                    self.p.get(sub[old - 1].id).len() + self.p.get(sub[old].id).len(),
                )?;
                let glued = format!("{}{}", self.p.get(sub[old - 1].id), self.p.get(sub[old].id));
                if !glued.is_empty() && lex(&mut self.p, t.file, &glued)?.len() != 1 {
                    fail!("invalid token paste '{glued}'");
                }
                if sub[old - 1].id == 0 {
                    sub[old - 1] = Tok {
                        space: sub[old - 1].space,
                        ..sub[old]
                    };
                } else if sub[old].id != 0 {
                    sub[old - 1].id = self.p.id(&glued);
                    sub[old - 1].unavailable = false;
                }
                sub.remove(old);
                paste = false;
            }
        }
        let mut space = false;
        sub.retain_mut(|x| {
            if x.id == 0 {
                space |= x.space;
                return false;
            }
            x.space |= std::mem::take(&mut space);
            true
        });
        Ok((sub, space))
    }
    // Return any trailing separation left by an empty replacement. It belongs
    // to the next token even when that token is outside this rescan.
    fn expand(&mut self, s: &[Tok], blocked: &mut Vec<Id>, out: &mut Vec<Tok>) -> Res<bool> {
        // Prescans and alias calls recurse without disabling another name.
        if self.depth > 128 {
            fail!("macro nesting limit exceeded");
        }
        self.depth += 1;
        let mut i = 0;
        let mut pending_space = false;
        self.open = false;
        while i < s.len() {
            self.open = false;
            // Copy ordinary top-level runs together. These tokens each cost
            // one unit, have no disabled names and start no invocation.
            if self.depth == 1 && self.condition_file.is_none() && !pending_space {
                let start = i;
                // Let the normal path diagnose the first token over budget.
                let end = s.len().min(i + (TU_BUDGET - self.work));
                while i < end && !matches!(self.expandable.get(s[i].id as usize), Some(true)) {
                    i += 1;
                }
                if i > start {
                    self.work += i - start;
                    out.extend_from_slice(&s[start..i]);
                    if i == s.len() {
                        break;
                    }
                }
            }
            let mut t = s[i];
            if self.depth == 1 {
                self.limit = TU_BUDGET.min(self.work + INVOCATION_BUDGET);
            }
            // Each iteration emits one token or performs one expansion,
            // including macros that expand to nothing. Also account for
            // copying long spellings out of the intern pool (e.g. -E).
            let extra = if self.depth > 1 {
                self.p.get(t.id).len() / size_of::<Tok>()
            } else {
                0
            };
            let start_work = self.work;
            let start_counter = self.counter;
            self.charge(t, 1 + extra)?;
            t.space |= std::mem::take(&mut pending_space);
            i += 1;
            // The public macros prescan their argument, including token
            // pastes. Accept one identifier and leave unknown probes false.
            if self.p.get(t.id) == "__forge_has_c_attribute" {
                let [open, name, ..] = &s[i..] else {
                    fail!("invalid C attribute query")
                };
                if self.p.get(open.id) != "(" {
                    fail!("invalid C attribute query");
                }
                let name = self.p.get(name.id).trim_matches('_');
                let n = if let [a, b, attr, ..] = &s[i + 2..]
                    && self.p.get(a.id) == ":"
                    && self.p.get(b.id) == ":"
                {
                    i += 3;
                    if name == "gnu"
                        && crate::sema::has_attribute(self.p.get(attr.id), self.opt.x86())
                    {
                        "1"
                    } else {
                        "0"
                    }
                } else {
                    match name {
                        "nodiscard" => "202003L",
                        "maybe_unused" => "202106L",
                        "deprecated" => "201904L",
                        "noreturn" => "202202L",
                        "fallthrough" => "201910L",
                        _ => "0",
                    }
                };
                if !s.get(i + 2).is_some_and(|tok| self.p.get(tok.id) == ")") {
                    fail!("invalid C attribute query");
                }
                out.push(Tok {
                    id: self.p.id(n),
                    ..t
                });
                i += 3;
                continue;
            }
            let query = match self.p.get(t.id) {
                "__forge_has_builtin" => Some(false),
                "__forge_has_attribute" => Some(true),
                _ => None,
            };
            if let Some(attribute) = query {
                let [open, name, close, ..] = &s[i..] else {
                    fail!("invalid feature query");
                };
                if self.p.get(open.id) != "(" || self.p.get(close.id) != ")" {
                    fail!("invalid feature query");
                }
                let name = self.p.get(name.id);
                let yes = if attribute {
                    crate::sema::has_attribute(name, self.opt.x86())
                } else {
                    crate::sema::has_builtin(name, self.opt.apple() || self.opt.ld64)
                };
                out.push(Tok {
                    id: self.p.id(if yes { "1" } else { "0" }),
                    ..t
                });
                i += 3;
                continue;
            }
            if let Some((file, resume)) = self.condition_file
                && matches!(self.p.get(t.id), "__has_include" | "__has_include_next")
            {
                let next = self.p.get(t.id) == "__has_include_next";
                if s.get(i).is_none_or(|t| self.p.get(t.id) != "(") {
                    fail!("expected header name");
                }
                i += 1;
                let start = i;
                let mut nested = 0;
                loop {
                    self.charge(t, 1)?;
                    let tok = s.get(i).ok_or("missing ')' after __has_include")?;
                    match self.p.get(tok.id) {
                        "(" => nested += 1,
                        ")" if nested == 0 => break,
                        ")" => nested -= 1,
                        _ => {}
                    }
                    i += 1;
                }
                let (name, quoted) = self.header_name(&s[start..i], blocked)?;
                i += 1;
                let path = Path::new(&self.p.files[usize::from(file)]);
                let header =
                    self.locate(path, &name, quoted && !next, if next { resume } else { 0 });
                if let Some(h) = &header {
                    self.dependency(h);
                }
                let exists = header.is_some();
                out.push(Tok {
                    id: self.p.id(if exists { "1" } else { "0" }),
                    ..t
                });
                continue;
            }
            if self.condition_file.is_some() && self.p.get(t.id) == "defined" {
                let paren = s.get(i).is_some_and(|x| self.p.get(x.id) == "(");
                i += usize::from(paren);
                let yes = self.defined(s.get(i).ok_or("missing argument to defined")?.id);
                i += 1;
                if paren {
                    if s.get(i).is_none_or(|x| self.p.get(x.id) != ")") {
                        fail!("expected ')' after defined");
                    }
                    i += 1;
                }
                out.push(Tok {
                    id: self.p.id(if yes { "1" } else { "0" }),
                    ..t
                });
                continue;
            }
            if t.id == self.line_id || t.id == self.file_id || Some(t.id) == self.counter_id {
                let value = if Some(t.id) == self.counter_id {
                    let value = self.counter;
                    self.counter += 1;
                    value.to_string()
                } else if t.id == self.line_id {
                    t.line.to_string()
                } else {
                    format!("{:?}", self.p.files[t.file as usize])
                };
                out.push(Tok {
                    id: self.p.id(&value),
                    ..t
                });
                continue;
            }
            // Argument prescan and replacement rescans share this token.
            // A disabled name cannot become eligible again on a later pass.
            if t.unavailable || blocked.contains(&t.id) {
                out.push(Tok {
                    unavailable: true,
                    ..t
                });
                continue;
            }
            let Some(m) = self.macros.get(&t.id).cloned() else {
                out.push(t);
                continue;
            };
            let mut raw = vec![];
            let mut omitted = false;
            if let Some(params) = &m.args {
                if s.get(i).is_none_or(|x| self.p.get(x.id) != "(") {
                    self.open = i == s.len();
                    out.push(t);
                    continue;
                }
                let mut nesting = 0;
                i += 1;
                let mut start = i;
                loop {
                    self.charge(t, 1)?;
                    let a = s.get(i).ok_or("unterminated macro invocation")?;
                    i += 1;
                    match self.p.get(a.id) {
                        "(" => nesting += 1,
                        ")" | "," if nesting == 0 => {
                            let end = self.p.get(a.id) == ")";
                            if !end && m.variadic && raw.len() + 1 == params.len() {
                                continue;
                            }
                            if !(end && start == i - 1 && params.is_empty()) {
                                raw.push(&s[start..i - 1]);
                            }
                            if end {
                                break;
                            }
                            start = i;
                        }
                        ")" => nesting -= 1,
                        _ => {}
                    }
                }
                if m.variadic && raw.len() + 1 == params.len() {
                    raw.push(&[]);
                    omitted = true;
                }
                if raw.len() != params.len() {
                    fail!(
                        "{}: wrong number of arguments for {}",
                        self.p.loc(t),
                        self.p.get(t.id)
                    );
                }
            }
            let mut args = Arguments {
                raw,
                expanded: vec![],
                omitted,
            };
            let (mut sub, space) = self.substitute(t, &m, &m.body, &mut args, blocked)?;
            // The first replacement token occupies the invocation site.
            // Whitespace after the macro name in #define is not part of it.
            if let Some(first) = sub.first_mut() {
                first.space = t.space;
            }
            blocked.push(t.id);
            let mark = out.len();
            pending_space = self.expand(&sub, blocked, out)? || space;
            blocked.pop();
            // Identical adjacent object macros in a rescan see the same
            // disabled names and source location. An empty expansion
            // consumes no following tokens. Reuse its trailing space and
            // charge the full work for each copy, even in a doubling tree.
            if self.depth > 1
                && out.len() == mark
                && m.args.is_none()
                && self.counter == start_counter
            {
                let cost = self.work - start_work;
                while s.get(i) == Some(&t) {
                    self.charge(t, cost)?;
                    i += 1;
                }
            }
            // Each replacement can expose another function macro just before
            // '('. Only the token that ended the most recent call can use it.
            while self.open && s.get(i).is_some_and(|x| self.p.get(x.id) == "(") {
                let mut more = vec![out.pop().unwrap()];
                let mut d = 0;
                while i < s.len() {
                    let a = s[i];
                    i += 1;
                    self.charge(t, 1)?;
                    more.push(a);
                    match self.p.get(a.id) {
                        "(" => d += 1,
                        ")" => d -= 1,
                        _ => {}
                    }
                    if d == 0 {
                        break;
                    }
                }
                pending_space = self.expand(&more, blocked, out)?;
            }
            pending_space |= out.len() == mark && t.space;
        }
        self.depth -= 1;
        if self.depth == 0 {
            self.limit = TU_BUDGET;
        }
        Ok(pending_space)
    }
    fn cond(&mut self, s: &[Tok], file: u16, resume: usize) -> Res<bool> {
        let mut b = vec![];
        self.condition_file = Some((file, resume));
        self.expand(s, &mut vec![], &mut b)?;
        self.condition_file = None;
        let mut expr = Condition {
            c23: self.opt.standard == Standard::C23,
            char_ty: self.opt.char_ty(),
            p: &self.p,
            s: &b,
            depth: 0,
        };
        let val = expr
            .eval(3, true)
            .map_err(|e| format!("{e} in {}", self.join(&b)))?;
        if !expr.s.is_empty() {
            fail!("unsupported #if expression: {}", self.join(s));
        }
        Ok(val.0 != 0)
    }
}

struct Condition<'a> {
    c23: bool,
    char_ty: crate::sema::Ty,
    depth: usize,
    p: &'a Pool,
    s: &'a [Tok],
}
impl<'a> Condition<'a> {
    fn peek(&self) -> &'a str {
        self.s.first().map_or("", |t| self.p.get(t.id))
    }
    fn take(&mut self) -> Res<&'a str> {
        let t = self.peek();
        if t.is_empty() {
            fail!("incomplete #if");
        }
        self.s = &self.s[1..];
        Ok(t)
    }
    fn eval(&mut self, min: u8, live: bool) -> Res<(i64, bool)> {
        if self.depth >= 128 {
            fail!("#if nesting limit exceeded");
        }
        self.depth += 1;
        let op = self.take()?;
        let (mut a, mut u) = match op {
            "(" => {
                let v = self.eval(3, live)?;
                if self.take()? != ")" {
                    fail!("expected ')' in #if");
                }
                v
            }
            "+" | "-" | "!" | "~" => {
                let (n, u) = self.eval(14, live)?;
                match op {
                    "+" => (n, u),
                    "-" => (n.wrapping_neg(), u),
                    "!" => ((n == 0) as i64, false),
                    _ => (!n, u),
                }
            }
            "true" if self.c23 => (1, false),
            _ if ident(op) => (0, false),
            _ if op.starts_with('\'') => {
                let bytes = literal(op)?;
                if bytes.len() != 1 {
                    fail!("unsupported multibyte character constant");
                }
                (self.char_ty.truncate(i64::from(bytes[0])), false)
            }
            _ => {
                let (v, _, _) = number(&digits(op, self.c23)?)?;
                // In #if all signed and unsigned ranks use intmax_t and uintmax_t.
                (v as i64, op.contains(['U', 'u']) || v > i64::MAX as u64)
            }
        };
        while prec(self.peek()) >= min {
            let op = self.take()?;
            if op == "?" {
                let b = self.eval(3, live && a != 0)?;
                if self.take()? != ":" {
                    fail!("expected ':' in #if");
                }
                let c = self.eval(3, live && a == 0)?;
                (a, u) = (if a != 0 { b.0 } else { c.0 }, b.1 || c.1);
                continue;
            }
            let (b, v) = self.eval(
                prec(op) + 1,
                live && !(op == "&&" && a == 0 || op == "||" && a != 0),
            )?;
            if !matches!(op, "<<" | ">>") {
                u |= v;
            }
            if live {
                a = crate::sema::int_op(op, a, b, u)?;
            }
            if matches!(prec(op), 4 | 5 | 9 | 10) {
                u = false;
            }
        }
        self.depth -= 1;
        Ok((a, u))
    }
}

#[test]
fn included_bytes_and_inactive_tokens_are_charged() {
    let opt = Config::default();
    for (header, budget) in [("/* comment */", 12), ("#if 0\nx y z\n#endif\n", 21)] {
        let mut pp = Pp::new(&opt);
        pp.work = TU_BUDGET - budget;
        let err = pp.source(Path::new("repeat.h"), header, 1, 0).unwrap_err();
        assert!(err.contains("include budget exceeded"), "{err}");
    }
}

#[test]
fn budget_spans_sources_and_directives() {
    let opt = Config::default();
    let mut pp = Pp::new(&opt);
    pp.work = TU_BUDGET - 3;
    pp.source(Path::new("one.h"), "#define EMPTY\nEMPTY token\n", 0, 0)
        .unwrap();
    pp.source(Path::new("two.h"), "#if 1\n#endif\n", 0, 0)
        .unwrap();
    let err = pp.source(Path::new("main.c"), "more", 0, 0).unwrap_err();
    assert!(err.contains("macro expansion budget exceeded"), "{err}");
}

#[test]
fn character_constants_follow_target_char_in_conditions() {
    for (target, negative) in [
        ("x86_64-unknown-linux-gnu", true),
        ("aarch64-apple-darwin", true),
        ("aarch64-unknown-linux-gnu", false),
    ] {
        let opt = Config {
            target: target.into(),
            ..Config::default()
        };
        let mut pp = Pp::new(&opt);
        for text in [r"'\xff' < 0", r"'\200' == -128"] {
            let tokens = lex(&mut pp.p, 0, text).unwrap();
            assert_eq!(
                pp.cond(&tokens, 0, 0).unwrap(),
                negative,
                "{target}: {text}"
            );
        }
    }
}

#[test]
fn ordinary_runs_stop_at_the_first_token_over_budget() {
    let opt = Config::default();
    let mut pp = Pp::new(&opt);
    pp.work = TU_BUDGET - 3;
    let err = pp
        .source(Path::new("run.c"), "one two three\nfour five", 0, 0)
        .unwrap_err();
    assert_eq!(err, "run.c:2: macro expansion budget exceeded");
}

#[test]
fn optional_tokens_validate_even_the_unselected_list() {
    let opt = Config::default();
    for body in [
        "__VA_OPT__",
        "__VA_OPT__(x",
        "__VA_OPT__(__VA_OPT__(x))",
        "__VA_OPT__(## x)",
        "__VA_OPT__(x ##)",
    ] {
        let mut pp = Pp::new(&opt);
        let text = format!("#define M(...) {body}\n");
        assert!(
            pp.source(Path::new("probe.c"), &text, 0, 0).is_err(),
            "{body}"
        );
    }
}

#[test]
fn counter_effects_survive_empty_replacements() {
    let opt = Config::default();
    let mut pp = Pp::new(&opt);
    let text = r#"
#define EFFECT(...) __VA_OPT__()
#define EMPTY EFFECT(__COUNTER__)
#define MANY EMPTY EMPTY EMPTY
MANY __COUNTER__
#undef __COUNTER__
#ifdef __COUNTER__
#error still defined
#endif
#define __COUNTER__ 17
__COUNTER__
"#;
    pp.source(Path::new("probe.c"), text, 0, 0).unwrap();
    let words: Vec<_> = pp.output.iter().map(|t| pp.p.get(t.id)).collect();
    assert_eq!(words, ["3", "17"]);
}
