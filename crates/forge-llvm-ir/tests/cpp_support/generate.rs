//! Random C++ programs about exceptions: `try`, handlers of several types,
//! destructors, rethrows, `noexcept`, exception specifications, loops, and
//! functions that the compiler must, may or must not inline into each other.
//!
//! Each program prints every step it takes. One step in a run throws: the
//! program runs itself once for each of its first steps, and once for none.

use std::fmt::Write as _;

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 16
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// True `percent` times out of a hundred.
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    fn pick<'a>(&mut self, of: &[&'a str]) -> &'a str {
        of[self.below(of.len() as u64) as usize]
    }
}

/// A header and two files that include it.
pub struct Program {
    pub header: String,
    pub files: [String; 2],
}

/// What can be thrown, in C++'s names and as a handler declares it.
const HANDLERS: &[(&str, &str)] = &[
    ("int e", "e"),
    ("const Base &e", "e.id()"),
    ("Base &e", "e.id() + (e.n += 7)"),
    ("Derived e", "e.n + e.d"),
    ("const Derived &e", "e.id()"),
    ("Other &e", "e.o"),
    ("double e", "(int)(e * 4)"),
    ("const char *e", "e[0]"),
    ("const Text &e", "(int)e.text.size()"),
    ("long e", "(int)e"),
];

const PRELUDE: &str = r#"#pragma once
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

extern int left;
void say(const char *what, int n, int v);
void fling(int n);

struct Base { int n; explicit Base(int n) : n(n) {} virtual ~Base() {} virtual int id() const { return n; } };
struct Other { int o = 9; virtual ~Other() {} };
struct Derived : Base { int d = 2; explicit Derived(int n) : Base(n) {} int id() const override { return n + 1000; } };
struct Both : Derived, Other { explicit Both(int n) : Derived(n) { o = n; } int id() const override { return n + o; } };
struct Text { std::string text; explicit Text(int n) : text(n % 40, 't') {} };

// Steps of the program. The one that comes when `left` is 0 throws.
__attribute__((noinline)) int step(int n, int v);
inline int quick(int n, int v) { if (left-- == 0) fling(n); return v + n; }
__attribute__((noinline)) int sure(int n, int v) noexcept;

struct Guard { int n; int &v; Guard(int n, int &v) : n(n), v(v) { step(n, v); } ~Guard() { v += n; say("~", n, v); } };
// Its destructor can throw, when no other exception is in flight.
struct Risky { int n, v; Risky(int n, int v) : n(n), v(v) {} ~Risky() noexcept(false) { if (!std::uncaught_exception()) step(n, v); else say("~risky", n, v); } };
struct Named { std::string name; int &v; Named(int n, int &v) : name(n % 60, 'n'), v(v) {} ~Named() { v ^= (int)name.size(); say("~named", (int)name.size(), v); } };
"#;

const MAIN: &str = r#"int left = -1;
void say(const char *what, int n, int v) { std::printf("%s%d:%d ", what, n, v); }
__attribute__((noinline)) int sure(int n, int v) noexcept { say("sure", n, v); return v ^ n; }
void fling(int n) {
    say("throw", n, n % 8);
    switch (n % 8) {
    case 0: throw n;
    case 1: throw Base(n);
    case 2: throw Derived(n);
    case 3: throw Both(n);
    case 4: throw n * 0.25;
    case 5: throw "characters" + n % 10;
    case 6: throw Text(n);
    default: throw (long)n;
    }
}
__attribute__((noinline)) int step(int n, int v) { say("", n, v); if (left-- == 0) fling(n); return v * 3 + n; }

int main() {
    alarm(50);
    std::set_terminate([] { std::puts("terminate"); std::fflush(stdout); _exit(3); });
    for (int start = -1; start < STEPS; start++) {
        std::printf("\n[%d] ", start);
        std::fflush(stdout);
        // Only what ends in `terminate` needs a process of its own.
        pid_t child = MAY_END ? fork() : 0;
        if (child == 0) {
            left = start;
            try {
                std::printf("= %d", TOP(start & 7));
            } catch (int e) { say("main int", e, 0);
            } catch (Other &e) { say("main Other", e.o, 0);
            } catch (Base &e) { say("main Base", e.id(), 0);
            } catch (Text &e) { say("main Text", (int)e.text.size(), 0);
            } catch (...) { say("main ...", 0, 0); }
            if (std::uncaught_exception()) std::printf("in flight");
            std::fflush(stdout);
            if (MAY_END) _exit(0);
            continue;
        }
        int status = 0;
        waitpid(child, &status, 0);
        if (status) std::printf("status %x", status);
    }
    std::printf("\n");
}
"#;

struct Gen {
    rng: Rng,
    /// The next number of a step: all different.
    n: u32,
    /// The functions a new one can call: their numbers.
    callees: Vec<usize>,
    out: String,
    indent: usize,
    /// Instructions left for the function.
    budget: i32,
}

impl Gen {
    fn line(&mut self, text: &str) {
        let _ = writeln!(self.out, "{:1$}{text}", "", 4 * self.indent);
    }

    fn id(&mut self) -> u32 {
        self.n += 1 + self.rng.below(3) as u32;
        self.n
    }

    /// `in_loop`: `break` and `continue` mean something. `in_handler`: so does
    /// `throw;`.
    fn block(&mut self, in_loop: bool, in_handler: bool, depth: u32) {
        self.indent += 1;
        for _ in 0..1 + self.rng.below(4) {
            self.statement(in_loop, in_handler, depth);
        }
        self.indent -= 1;
    }

    fn statement(&mut self, in_loop: bool, in_handler: bool, depth: u32) {
        self.budget -= 1;
        let n = self.id();
        let nest = depth < 4 && self.budget > 0;
        match self.rng.below(100) {
            0..=17 => self.line(&format!("a = step({n}, a);")),
            18..=23 => self.line(&format!("b += quick({n}, a & 63);")),
            24..=27 => self.line(&format!("c = sure({n}, c + b);")),
            28..=32 => {
                let what = self.rng.pick(&["a += b * 5;", "b ^= a; a++;", "c = a - c;", "d += (b & 255) * 0.5; b += (int)d & 15;", "w = (w << 9) + a; c ^= (int)(w >> 40);"]);
                self.line(what);
            }
            33..=37 => self.line(&format!("say(\"see\", {n}, a ^ b ^ c);")),
            38..=47 if !self.callees.is_empty() => {
                let k = self.callees[self.rng.below(self.callees.len() as u64) as usize];
                let into = self.rng.pick(&["a", "b", "c"]);
                self.line(&format!("{into} += f{k}(a + {n});"));
            }
            48..=59 if nest => {
                self.line("{");
                let guard = match self.rng.below(6) {
                    0 => format!("    Risky r{n}({n}, b);"),
                    1 => format!("    Named n{n}({n}, c);"),
                    _ => format!("    Guard g{n}({n}, {});", self.rng.pick(&["a", "b", "c"])),
                };
                self.line(&guard);
                self.block(in_loop, in_handler, depth + 1);
                self.line("}");
            }
            60..=78 if nest => self.try_statement(in_loop, in_handler, depth, None),
            79..=84 if nest => {
                let cond = format!("if (({} + {n}) % {} {} 0) {{", self.rng.pick(&["a", "b", "c", "k"]), 2 + self.rng.below(3), self.rng.pick(&["==", "!="]));
                self.line(&cond);
                self.block(in_loop, in_handler, depth + 1);
                if self.rng.chance(50) {
                    self.line("} else {");
                    self.block(in_loop, in_handler, depth + 1);
                }
                self.line("}");
            }
            85..=88 if nest => {
                let count = 2 + self.rng.below(2);
                self.line(&format!("for (int i{n} = 0; i{n} < {count}; i{n}++) {{"));
                self.block(true, in_handler, depth + 1);
                self.line("}");
            }
            89..=90 => self.line(&format!("if ((a ^ {n}) % 3 == 0) fling({n});")),
            91..=92 if in_handler => self.line("throw;"),
            93..=94 if in_handler => self.line("if (b & 1) throw;"),
            95..=96 if in_loop => {
                let what = self.rng.pick(&["if (a & 1) break;", "if (b & 1) continue;"]);
                self.line(what);
            }
            97 => self.line(&format!("if (a % 5 == {}) return a + b;", n % 5)),
            _ => self.line(&format!("b = step({n}, b);")),
        }
    }

    /// `first`: what to call before anything else.
    fn try_statement(&mut self, in_loop: bool, in_handler: bool, depth: u32, first: Option<usize>) {
        self.line("try {");
        if let Some(k) = first {
            self.line(&format!("    c += f{k}(b);"));
        }
        self.block(in_loop, in_handler, depth + 1);
        let count = self.rng.below(4);
        let mut names: Vec<&str> = Vec::new();
        for _ in 0..count {
            let (name, value) = HANDLERS[self.rng.below(HANDLERS.len() as u64) as usize];
            if names.contains(&name) {
                continue;
            }
            names.push(name);
            self.line(&format!("}} catch ({name}) {{"));
            let n = self.id();
            self.line(&format!("    say(\"caught\", {n}, {value}); say(\"with\", a, b);"));
            self.block(in_loop, true, depth + 1);
        }
        if names.is_empty() || self.rng.chance(35) {
            self.line("} catch (...) {");
            let n = self.id();
            self.line(&format!("    say(\"any\", {n}, a - b + c);"));
            self.block(in_loop, true, depth + 1);
        }
        self.line("}");
    }
}

/// The program of a seed.
pub fn program(seed: u64) -> Program {
    let mut g = Gen {
        rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
        n: 0,
        callees: Vec::new(),
        out: String::new(),
        indent: 0,
        budget: 0,
    };
    let mut header = PRELUDE.to_string();
    let mut files = ["#include \"HEADER\"\n".to_string(), "#include \"HEADER\"\n".to_string()];
    let functions = 4 + g.rng.below(4) as usize;
    let mut may_end = false;
    for k in 0..functions {
        g.budget = 6 + g.rng.below(14) as i32;
        let last = k + 1 == functions;
        // What the compiler does with it, and where it is.
        let attribute = if last { "" } else { g.rng.pick(&["__attribute__((always_inline)) inline ", "__attribute__((noinline)) ", "inline ", "", ""]) };
        let in_header = attribute.ends_with("inline ");
        let spec = match g.rng.below(100) {
            0..=9 if !last => " noexcept",
            10..=15 if !last => " throw(int, Base, const char *)",
            16..=18 if !last => " throw()",
            _ => "",
        };
        may_end |= !spec.is_empty();
        let signature = format!("int f{k}(int k){spec}");
        let function_try = g.rng.chance(10);
        g.line(&format!("{attribute}{signature} {}{{", if function_try { "try " } else { "" }));
        g.line("    int a = k, b = 1, c = 2; double d = 0.5; unsigned __int128 w = 1;");
        g.block(false, false, 0);
        // The last one calls all the others.
        for callee in (0..k).filter(|_| last) {
            g.budget = 8;
            g.indent = 1;
            let n = g.id();
            if g.rng.chance(50) {
                g.line(&format!("Guard g{n}({n}, a);"));
            }
            g.try_statement(false, false, 1, Some(callee));
            g.indent = 0;
        }
        let n = g.id();
        g.line(&format!("    say(\"end\", {n}, a + b + c);"));
        g.line("    return a + b * 2 + c * 3 + (int)d + (int)(w >> 60);");
        if function_try {
            g.line("} catch (const Derived &e) { say(\"function\", k, e.n); return e.d;");
        }
        g.line("}");
        let text = std::mem::take(&mut g.out);
        if in_header {
            header += &text;
        } else {
            let _ = writeln!(header, "{signature};");
            files[k % 2] += &text;
        }
        g.callees.push(k);
    }
    let main = MAIN.replace("TOP", &format!("f{}", functions - 1)).replace("STEPS", "60").replace("MAY_END", if may_end { "true" } else { "false" });
    files[0] += &main;
    Program { header, files }
}
