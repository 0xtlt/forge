//! Optimizer throughput on a large synthetic module.
//! `cargo run --release -p forge-opt --example bench -- [funcs] [stmts]`
use std::time::Instant;

use forge_interp::progen::{self, GenConfig};
use forge_opt::*;
#[path = "common/cputime.rs"]
mod cputime;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let funcs: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(10_000);
    let stmts: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(60);
    let t = Instant::now();
    let cfg = GenConfig { funcs, stmts, max_nest: 3, ..GenConfig::default() };
    let p = progen::generate(42, &cfg);
    let m = p.module;
    let insts: usize = m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum();
    let blocks: usize = m.defined_funcs().map(|(_, f)| f.layout.len()).sum();
    println!(
        "module: {} functions, {} insts ({:.0}/fn), {} blocks; generated in {:.2}s",
        m.defined_funcs().count(),
        insts,
        insts as f64 / funcs as f64,
        blocks,
        t.elapsed().as_secs_f64()
    );
    for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        let mut mm = m.clone();
        let t = Instant::now();
        let c0 = cputime::user_cpu();
        optimize_module(&mut mm, level);
        let dt = t.elapsed().as_secs_f64();
        let cpu = cputime::user_cpu() - c0;
        let out: usize = mm.defined_funcs().map(|(_, f)| f.num_live_insts()).sum();
        println!(
            "{level:?}: {:.3}s wall, {:.3}s cpu  {:.2} M insts/s wall, {:.2} M insts/s per cpu-second; output {} insts in {} fns",
            dt,
            cpu,
            insts as f64 / dt / 1e6,
            insts as f64 / cpu / 1e6,
            out,
            mm.defined_funcs().count()
        );
    }
    // Per-function pipeline only, single thread (no inlining).
    for level in [OptLevel::O1, OptLevel::O2] {
        let mut mm = m.clone();
        let decls = mm.decls.clone();
        let t = Instant::now();
        let c0 = cputime::user_cpu();
        for b in mm.bodies.iter_mut().flatten() {
            optimize_function(b, &decls, level);
        }
        let dt = t.elapsed().as_secs_f64();
        let cpu = cputime::user_cpu() - c0;
        println!("{level:?} optimize_function, 1 thread: {:.3}s wall {:.3}s cpu  {:.2} M insts/s per cpu-second", dt, cpu, insts as f64 / cpu / 1e6);
    }
}
