//! Differential stress test: random structured programs (straight-line code,
//! if/else, counted loops, switches, calls, stack memory, narrow integer ops,
//! selects) are generated together with a direct Rust evaluation, compiled
//! with Forge, run on the machine, and compared.

mod common;

use common::reference as rf;
use forge::ir::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

#[derive(Clone, Debug)]
enum Expr {
    Var(usize),
    Const(i64),
    Bin(BinaryOp, Box<Expr>, Box<Expr>),
    /// op on truncated operands of `ty`, result sign- (true) or zero-extended
    Narrow(Type, BinaryOp, Box<Expr>, Box<Expr>, bool),
    Un(UnaryOp, Type, Box<Expr>),
    Cmp(IntCC, Type, Box<Expr>, Box<Expr>),
    Sel(Box<Expr>, Box<Expr>, Box<Expr>),
    Load(Type, u32),
}

#[derive(Clone, Debug)]
enum Stmt {
    Assign(usize, Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    Loop(u32, Vec<Stmt>),
    Switch(Expr, Vec<(u64, Vec<Stmt>)>, Vec<Stmt>),
    Call(usize, usize, Expr, Expr),
    Store(Type, u32, Expr),
}

const BIN_OPS: &[BinaryOp] = &[
    BinaryOp::Iadd,
    BinaryOp::Isub,
    BinaryOp::Imul,
    BinaryOp::Band,
    BinaryOp::Bor,
    BinaryOp::Bxor,
    BinaryOp::Ishl,
    BinaryOp::Ushr,
    BinaryOp::Sshr,
    BinaryOp::Rotl,
    BinaryOp::Smin,
    BinaryOp::Umax,
    BinaryOp::Udiv,
    BinaryOp::Srem,
    BinaryOp::Umulhi,
];

const NUM_HELPERS: usize = 3;

fn helper(k: usize, a: u64, b: u64) -> u64 {
    match k {
        0 => a.wrapping_mul(31) ^ (b >> 3),
        1 => a.wrapping_sub(b).rotate_left(13),
        _ => a.wrapping_add(b.wrapping_mul(5)).wrapping_add(7),
    }
}

const HELPERS_IR: &str = r#"
func @h0(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 31
  v3 = imul v0, v2
  v4 = iconst.i64 3
  v5 = ushr v1, v4
  v6 = bxor v3, v5
  return v6
}
func @h1(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = isub v0, v1
  v3 = iconst.i64 13
  v4 = rotl v2, v3
  return v4
}
func @h2(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 5
  v3 = imul v1, v2
  v4 = iadd v0, v3
  v5 = iconst.i64 7
  v6 = iadd v4, v5
  return v6
}
"#;

struct GenCfg {
    nvars: usize,
    depth: u32,
}

fn gen_expr(r: &mut Rng, c: &GenCfg, d: u32) -> Expr {
    if d == 0 || r.chance(25) {
        return if r.chance(70) {
            Expr::Var(r.below(c.nvars as u64) as usize)
        } else {
            let k = match r.below(6) {
                0 => r.below(16) as i64,
                1 => -(r.below(5000) as i64),
                2 => r.next() as i64,
                3 => 1i64 << r.below(63),
                4 => r.below(4096) as i64,
                _ => (r.below(255) as i64) << (8 * r.below(4)),
            };
            Expr::Const(k)
        };
    }
    let sub = |r: &mut Rng| Box::new(gen_expr(r, c, d - 1));
    match r.below(20) {
        0..=8 => {
            let op = BIN_OPS[r.below(BIN_OPS.len() as u64) as usize];
            Expr::Bin(op, sub(r), sub(r))
        }
        9..=11 => {
            let ty = [Type::I8, Type::I16, Type::I32][r.below(3) as usize];
            let op = BIN_OPS[r.below(BIN_OPS.len() as u64) as usize];
            Expr::Narrow(ty, op, sub(r), sub(r), r.chance(50))
        }
        12..=13 => {
            let ty = [Type::I8, Type::I16, Type::I32, Type::I64][r.below(4) as usize];
            let op = [UnaryOp::Ineg, UnaryOp::Bnot, UnaryOp::Clz, UnaryOp::Ctz, UnaryOp::Popcnt, UnaryOp::Bswap][r.below(6) as usize];
            Expr::Un(op, ty, sub(r))
        }
        14..=16 => {
            let ty = [Type::I8, Type::I16, Type::I32, Type::I64, Type::I64][r.below(5) as usize];
            Expr::Cmp(IntCC::ALL[r.below(10) as usize], ty, sub(r), sub(r))
        }
        17..=18 => Expr::Sel(sub(r), sub(r), sub(r)),
        _ => {
            let ty = [Type::I8, Type::I16, Type::I32, Type::I64][r.below(4) as usize];
            Expr::Load(ty, (r.below(8) * 8) as u32)
        }
    }
}

fn gen_stmts(r: &mut Rng, c: &GenCfg, depth: u32, n: usize) -> Vec<Stmt> {
    let mut v = Vec::new();
    for _ in 0..n {
        let x = r.below(c.nvars as u64) as usize;
        let s = match r.below(20) {
            0..=9 => Stmt::Assign(x, gen_expr(r, c, 3)),
            10..=11 if depth > 0 => {
                let n1 = 1 + r.below(4) as usize;
                let n2 = r.below(3) as usize;
                Stmt::If(gen_expr(r, c, 2), gen_stmts(r, c, depth - 1, n1), gen_stmts(r, c, depth - 1, n2))
            }
            12 if depth > 0 => {
                let n1 = 1 + r.below(4) as usize;
                Stmt::Loop(1 + r.below(5) as u32, gen_stmts(r, c, depth - 1, n1))
            }
            13 if depth > 0 => {
                let ncases = 1 + r.below(9) as usize;
                let mut cases = Vec::new();
                let mut used = Vec::new();
                for _ in 0..ncases {
                    let k = if r.chance(70) { r.below(12) } else { r.below(1000) };
                    if used.contains(&k) {
                        continue;
                    }
                    used.push(k);
                    let n1 = r.below(3) as usize;
                    cases.push((k, gen_stmts(r, c, depth - 1, n1)));
                }
                let n2 = r.below(2) as usize;
                Stmt::Switch(gen_expr(r, c, 2), cases, gen_stmts(r, c, depth - 1, n2))
            }
            14..=15 => Stmt::Call(x, r.below(NUM_HELPERS as u64) as usize, gen_expr(r, c, 2), gen_expr(r, c, 2)),
            16..=17 => {
                let ty = [Type::I8, Type::I16, Type::I32, Type::I64][r.below(4) as usize];
                Stmt::Store(ty, (r.below(8) * 8) as u32, gen_expr(r, c, 2))
            }
            _ => Stmt::Assign(x, gen_expr(r, c, 1)),
        };
        v.push(s);
    }
    v
}

// ------------------------------------------------------------- evaluation

struct Eval {
    vars: Vec<u64>,
    mem: [u8; 64],
}

fn safe_rhs(op: BinaryOp, ty: Type, b: u64) -> u64 {
    match op {
        BinaryOp::Udiv | BinaryOp::Urem => (b | 1) & ty.mask(),
        BinaryOp::Sdiv | BinaryOp::Srem => (b & 0x7f) | 1,
        _ => b,
    }
}

impl Eval {
    fn expr(&mut self, e: &Expr) -> u64 {
        match e {
            Expr::Var(i) => self.vars[*i],
            Expr::Const(k) => *k as u64,
            Expr::Bin(op, a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                rf::binary(*op, Type::I64, a, safe_rhs(*op, Type::I64, b)).unwrap()
            }
            Expr::Narrow(ty, op, a, b, s) => {
                let (a, b) = (self.expr(a), self.expr(b));
                let r = rf::binary(*op, *ty, a, safe_rhs(*op, *ty, b)).unwrap();
                if *s { rf::sext(*ty, r) as u64 } else { r }
            }
            Expr::Un(op, ty, a) => {
                let a = self.expr(a);
                rf::unary(*op, *ty, *ty, a)
            }
            Expr::Cmp(cc, ty, a, b) => {
                let (a, b) = (self.expr(a), self.expr(b));
                rf::icmp(*cc, *ty, a, b)
            }
            Expr::Sel(c, a, b) => {
                let c = self.expr(c);
                let (a, b) = (self.expr(a), self.expr(b));
                if c != 0 { a } else { b }
            }
            Expr::Load(ty, off) => {
                let o = *off as usize;
                let mut v = 0u64;
                for k in 0..ty.bytes() as usize {
                    v |= (self.mem[o + k] as u64) << (8 * k);
                }
                v
            }
        }
    }
    fn stmts(&mut self, s: &[Stmt]) {
        for st in s {
            match st {
                Stmt::Assign(x, e) => self.vars[*x] = self.expr(e),
                Stmt::If(c, a, b) => {
                    if self.expr(c) != 0 {
                        self.stmts(a)
                    } else {
                        self.stmts(b)
                    }
                }
                Stmt::Loop(n, body) => {
                    for _ in 0..*n {
                        self.stmts(body)
                    }
                }
                Stmt::Switch(e, cases, def) => {
                    let v = self.expr(e) & 0xff;
                    match cases.iter().find(|c| c.0 == v) {
                        Some(c) => self.stmts(&c.1),
                        None => self.stmts(def),
                    }
                }
                Stmt::Call(x, h, a, b) => {
                    let (a, b) = (self.expr(a), self.expr(b));
                    self.vars[*x] = helper(*h, a, b);
                }
                Stmt::Store(ty, off, e) => {
                    let v = self.expr(e);
                    for k in 0..ty.bytes() as usize {
                        self.mem[*off as usize + k] = (v >> (8 * k)) as u8;
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------- IR emission

struct Emit {
    out: String,
    tmp: usize,
    blk: usize,
    vars: Vec<String>,
}

impl Emit {
    fn t(&mut self) -> String {
        self.tmp += 1;
        format!("t{}", self.tmp)
    }
    fn b(&mut self) -> String {
        self.blk += 1;
        format!("block{}", self.blk)
    }
    fn line(&mut self, s: String) {
        self.out += "  ";
        self.out += &s;
        self.out += "\n";
    }
    fn args(&self) -> String {
        self.vars.join(", ")
    }
    /// Starts block `name` with fresh params for all variables.
    fn start_block(&mut self, name: &str) {
        let mut ps = Vec::new();
        for i in 0..self.vars.len() {
            let p = self.t();
            ps.push(format!("{p}: i64"));
            self.vars[i] = p;
        }
        self.out += &format!("{name}({}):\n", ps.join(", "));
    }
    fn konst(&mut self, ty: Type, k: i64) -> String {
        let t = self.t();
        self.line(format!("{t} = iconst.{ty} {}", rf::sext(ty, k as u64 & ty.mask())));
        t
    }
    fn trunc(&mut self, ty: Type, v: &str) -> String {
        if ty == Type::I64 {
            return v.to_string();
        }
        let t = self.t();
        self.line(format!("{t} = trunc.{ty} {v}"));
        t
    }
    fn widen(&mut self, ty: Type, v: &str, signed: bool) -> String {
        if ty == Type::I64 {
            return v.to_string();
        }
        let t = self.t();
        self.line(format!("{t} = {}.i64 {v}", if signed { "sext" } else { "uext" }));
        t
    }
    fn rhs(&mut self, op: BinaryOp, ty: Type, b: &str) -> String {
        match op {
            BinaryOp::Udiv | BinaryOp::Urem => {
                let one = self.konst(ty, 1);
                let t = self.t();
                self.line(format!("{t} = bor {b}, {one}"));
                t
            }
            BinaryOp::Sdiv | BinaryOp::Srem => {
                let m = self.konst(ty, 0x7f);
                let t = self.t();
                self.line(format!("{t} = band {b}, {m}"));
                let one = self.konst(ty, 1);
                let t2 = self.t();
                self.line(format!("{t2} = bor {t}, {one}"));
                t2
            }
            _ => b.to_string(),
        }
    }
    /// Emits `e` as an i64 value.
    fn expr(&mut self, e: &Expr) -> String {
        match e {
            Expr::Var(i) => self.vars[*i].clone(),
            Expr::Const(k) => self.konst(Type::I64, *k),
            Expr::Bin(op, a, b) => {
                let a = self.expr(a);
                let b = self.expr(b);
                let b = self.rhs(*op, Type::I64, &b);
                let t = self.t();
                self.line(format!("{t} = {} {a}, {b}", op.name()));
                t
            }
            Expr::Narrow(ty, op, a, b, s) => {
                let a = self.expr(a);
                let b = self.expr(b);
                let (a, b) = (self.trunc(*ty, &a), self.trunc(*ty, &b));
                let b = self.rhs(*op, *ty, &b);
                let t = self.t();
                self.line(format!("{t} = {} {a}, {b}", op.name()));
                self.widen(*ty, &t, *s)
            }
            Expr::Un(op, ty, a) => {
                let a = self.expr(a);
                let a = self.trunc(*ty, &a);
                let t = self.t();
                self.line(format!("{t} = {}.{ty} {a}", op.name()));
                self.widen(*ty, &t, false)
            }
            Expr::Cmp(..) => {
                let c = self.cond(e);
                let t = self.t();
                self.line(format!("{t} = uext.i64 {c}"));
                t
            }
            Expr::Sel(c, a, b) => {
                let c = self.cond(c);
                let a = self.expr(a);
                let b = self.expr(b);
                let t = self.t();
                self.line(format!("{t} = select {c}, {a}, {b}"));
                t
            }
            Expr::Load(ty, off) => {
                let addr = self.t();
                self.line(format!("{addr} = stack_addr ss0"));
                let t = self.t();
                self.line(format!("{t} = load.{ty} {addr}+{off}"));
                self.widen(*ty, &t, false)
            }
        }
    }
    /// Emits a branch condition (an icmp result or an i64 value).
    fn cond(&mut self, e: &Expr) -> String {
        match e {
            Expr::Cmp(cc, ty, a, b) => {
                let a = self.expr(a);
                let b = self.expr(b);
                let (a, b) = (self.trunc(*ty, &a), self.trunc(*ty, &b));
                let t = self.t();
                self.line(format!("{t} = icmp {} {a}, {b}", cc.name()));
                t
            }
            _ => self.expr(e),
        }
    }
    fn stmts(&mut self, s: &[Stmt]) {
        for st in s {
            match st {
                Stmt::Assign(x, e) => {
                    let v = self.expr(e);
                    self.vars[*x] = v;
                }
                Stmt::If(c, a, b) => {
                    let c = self.cond(c);
                    let (bt, be, bj) = (self.b(), self.b(), self.b());
                    let args = self.args();
                    self.line(format!("brif {c}, {bt}({args}), {be}({args})"));
                    self.start_block(&bt);
                    self.stmts(a);
                    let args = self.args();
                    self.line(format!("jump {bj}({args})"));
                    self.start_block(&be);
                    self.stmts(b);
                    let args = self.args();
                    self.line(format!("jump {bj}({args})"));
                    self.start_block(&bj);
                }
                Stmt::Loop(n, body) => {
                    let (bh, bb, bx) = (self.b(), self.b(), self.b());
                    let zero = self.konst(Type::I64, 0);
                    let args = self.args();
                    self.line(format!("jump {bh}({args}, {zero})"));
                    // header: vars + counter
                    let mut ps = Vec::new();
                    for i in 0..self.vars.len() {
                        let p = self.t();
                        ps.push(format!("{p}: i64"));
                        self.vars[i] = p;
                    }
                    let ctr = self.t();
                    ps.push(format!("{ctr}: i64"));
                    self.out += &format!("{bh}({}):\n", ps.join(", "));
                    let lim = self.konst(Type::I64, *n as i64);
                    let c = self.t();
                    self.line(format!("{c} = icmp ult {ctr}, {lim}"));
                    let args = self.args();
                    self.line(format!("brif {c}, {bb}({args}), {bx}({args})"));
                    self.start_block(&bb);
                    self.stmts(body);
                    let one = self.konst(Type::I64, 1);
                    let c2 = self.t();
                    self.line(format!("{c2} = iadd {ctr}, {one}"));
                    let args = self.args();
                    self.line(format!("jump {bh}({args}, {c2})"));
                    self.start_block(&bx);
                }
                Stmt::Switch(e, cases, def) => {
                    let v = self.expr(e);
                    let v8 = self.trunc(Type::I8, &v);
                    let names: Vec<String> = cases.iter().map(|_| self.b()).collect();
                    let (bd, bj) = (self.b(), self.b());
                    let args = self.args();
                    let tbl: Vec<String> = cases.iter().zip(&names).map(|(c, n)| format!("{}: {n}({args})", c.0)).collect();
                    // Cases >= 256 can never match the i8 selector.
                    self.line(format!("switch {v8}, {bd}({args}) [{}]", tbl.join(", ")));
                    for ((_, body), n) in cases.iter().zip(&names) {
                        self.start_block(n);
                        self.stmts(body);
                        let args = self.args();
                        self.line(format!("jump {bj}({args})"));
                    }
                    self.start_block(&bd);
                    self.stmts(def);
                    let args = self.args();
                    self.line(format!("jump {bj}({args})"));
                    self.start_block(&bj);
                }
                Stmt::Call(x, h, a, b) => {
                    let a = self.expr(a);
                    let b = self.expr(b);
                    let t = self.t();
                    self.line(format!("{t} = call @h{h}({a}, {b})"));
                    self.vars[*x] = t;
                }
                Stmt::Store(ty, off, e) => {
                    let v = self.expr(e);
                    let v = self.trunc(*ty, &v);
                    let addr = self.t();
                    self.line(format!("{addr} = stack_addr ss0"));
                    self.line(format!("store {v}, {addr}+{off}"));
                }
            }
        }
    }
}

struct Prog {
    nvars: usize,
    body: Vec<Stmt>,
}

fn eval_prog(p: &Prog, args: [u64; 4]) -> u64 {
    let mut e = Eval { vars: vec![0; p.nvars], mem: [0; 64] };
    for i in 0..p.nvars {
        e.vars[i] = args[i % 4].wrapping_mul(i as u64 + 1);
    }
    e.stmts(&p.body);
    let mut h = 0u64;
    for (i, v) in e.vars.iter().enumerate() {
        h = h.rotate_left(5) ^ v.wrapping_add(i as u64);
    }
    for k in 0..8 {
        h = h.wrapping_add(u64::from_le_bytes(e.mem[k * 8..k * 8 + 8].try_into().unwrap()));
    }
    h
}

fn emit_prog(name: &str, p: &Prog) -> String {
    let mut e = Emit { out: String::new(), tmp: 0, blk: 0, vars: Vec::new() };
    e.out += &format!("func @{name}(i64, i64, i64, i64) -> i64 export {{\n  ss0 = slot 64 align 8\nblock0(a0: i64, a1: i64, a2: i64, a3: i64):\n");
    // zero the slot
    let addr = e.t();
    e.line(format!("{addr} = stack_addr ss0"));
    let z = e.konst(Type::I8, 0);
    let len = e.konst(Type::I64, 64);
    e.line(format!("memset {addr}, {z}, {len}"));
    for i in 0..p.nvars {
        let k = e.konst(Type::I64, i as i64 + 1);
        let t = e.t();
        e.line(format!("{t} = imul a{}, {k}", i % 4));
        e.vars.push(t);
    }
    e.stmts(&p.body);
    let mut h = e.konst(Type::I64, 0);
    for i in 0..p.nvars {
        let five = e.konst(Type::I64, 5);
        let r = e.t();
        e.line(format!("{r} = rotl {h}, {five}"));
        let ki = e.konst(Type::I64, i as i64);
        let s = e.t();
        e.line(format!("{s} = iadd {}, {ki}", e.vars[i].clone()));
        let x = e.t();
        e.line(format!("{x} = bxor {r}, {s}"));
        h = x;
    }
    for k in 0..8 {
        let addr = e.t();
        e.line(format!("{addr} = stack_addr ss0"));
        let l = e.t();
        e.line(format!("{l} = load.i64 {addr}+{}", k * 8));
        let s = e.t();
        e.line(format!("{s} = iadd {h}, {l}"));
        h = s;
    }
    e.line(format!("return {h}"));
    e.out += "}\n";
    e.out
}

fn run_batch(seed: u64, nfuncs: usize, opt: forge::OptLevel) {
    let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut ir = String::from(HELPERS_IR);
    let mut progs = Vec::new();
    for k in 0..nfuncs {
        let c = GenCfg { nvars: 2 + r.below(if k % 4 == 0 { 30 } else { 10 }) as usize, depth: 1 + r.below(3) as u32 };
        let n = 3 + r.below(12) as usize;
        let body = gen_stmts(&mut r, &c, c.depth, n);
        let p = Prog { nvars: c.nvars, body };
        ir += &emit_prog(&format!("rnd{k}"), &p);
        progs.push(p);
    }
    let inputs: Vec<[u64; 4]> = (0..4)
        .map(|i| match i {
            0 => [0, 1, 2, 3],
            1 => [u64::MAX, 0x8000_0000_0000_0000, 7, 0xff],
            _ => [r.next(), r.next(), r.next() >> (r.below(64)), r.below(300)],
        })
        .collect();
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\n");
    for k in 0..nfuncs {
        c += &format!("uint64_t rnd{k}(uint64_t, uint64_t, uint64_t, uint64_t);\n");
    }
    c += "int main(void) {\n";
    for k in 0..nfuncs {
        for inp in &inputs {
            c += &format!(
                "  printf(\"%llx\\n\", (unsigned long long)rnd{k}({:#x}ull, {:#x}ull, {:#x}ull, {:#x}ull));\n",
                inp[0], inp[1], inp[2], inp[3]
            );
        }
    }
    c += "  return 0;\n}\n";
    if let Ok(path) = std::env::var("FORGE_STRESS_DUMP") {
        std::fs::write(format!("{path}.{seed}.fir"), &ir).unwrap();
    }
    let out = common::run_opt(&format!("stress{seed}"), &ir, &c, opt);
    let lines: Vec<&str> = out.lines().collect();
    let mut li = 0;
    for (k, p) in progs.iter().enumerate() {
        for inp in &inputs {
            let want = eval_prog(p, *inp);
            let got = u64::from_str_radix(lines[li], 16).unwrap();
            if got != want {
                let fname = format!("rnd{k}");
                // Triage: evaluate the optimized IR with the reference
                // interpreter to tell optimizer bugs from backend bugs.
                let mut m = forge::ir::parse::parse_module(&ir).unwrap();
                forge::optimize_module(&mut m, opt);
                let fid = m.decls.func_by_name(&fname).unwrap();
                let args: Vec<forge_interp::Val> = inp.iter().map(|&x| forge_interp::Val::u64(x)).collect();
                let interp = forge_interp::run_outcome(&m, fid, &args, 10_000_000).result.map(|v| v[0].as_u64());
                let blame = match interp {
                    Ok(x) if x == want => "BACKEND (optimized IR interprets correctly)",
                    Ok(_) => "OPTIMIZER (optimized IR interprets to the wrong value)",
                    Err(_) => "unknown (interpreter trapped)",
                };
                let opt_text = forge::ir::print::function_to_string(m.body(fid).unwrap(), Some(&m.decls));
                let start = ir.find(&format!("func @{fname}(")).unwrap();
                let end = ir[start..].find("\n}\n").unwrap() + start + 3;
                panic!(
                    "seed {seed} {fname} inputs {inp:x?}: got {got:#x} want {want:#x} interp(optimized) {interp:x?}\nblame: {blame}\nprogram: {:#?}\nIR:\n{}\noptimized IR:\n{opt_text}",
                    p.body,
                    &ir[start..end]
                );
            }
            li += 1;
        }
    }
}

#[test]
fn random_programs_o0() {
    require_cc!();
    let n: u64 = std::env::var("FORGE_STRESS_BATCHES").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
    for seed in 1..=n {
        run_batch(seed, 40, forge::OptLevel::O0);
    }
}

#[test]
fn random_programs_o2() {
    require_cc!();
    let n: u64 = std::env::var("FORGE_STRESS_BATCHES").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    for seed in 1000..1000 + n {
        run_batch(seed, 40, forge::OptLevel::O2);
    }
}
