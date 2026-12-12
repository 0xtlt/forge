//! Single-thread O2 per-function pipeline, or a comma-separated pass list,
//! in a loop (for sampling profilers).
//! `cargo run --release -p forge-opt --example profile -- [iters] [pass,pass,...]`
use forge_interp::progen::{self, GenConfig};
use forge_opt::*;
#[path = "common/cputime.rs"]
mod cputime;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let iters: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(10);
    let pass: Option<String> = a.get(2).cloned();
    let cfg = GenConfig { funcs: 3000, stmts: 60, max_nest: 3, ..GenConfig::default() };
    let m = progen::generate(42, &cfg).module;
    let decls = m.decls.clone();
    let t = std::time::Instant::now();
    let c0 = cputime::user_cpu();
    for _ in 0..iters {
        let mut mm = m.clone();
        for b in mm.bodies.iter_mut().flatten() {
            match &pass {
                Some(p) => { let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None }; for p in p.split(',') { run_pass(p, b, &cx); } }
                None => optimize_function(b, &decls, OptLevel::O2),
            }
        }
    }
    let insts: usize = m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum();
    let cpu = cputime::user_cpu() - c0;
    if std::env::var("FORGE_OPT_TIME").is_ok() { forge_opt::print_timings(); }
    eprintln!("{:.2} M insts/s wall, {:.2} M insts/s cpu", (insts * iters) as f64 / t.elapsed().as_secs_f64() / 1e6, (insts * iters) as f64 / cpu / 1e6);
}
