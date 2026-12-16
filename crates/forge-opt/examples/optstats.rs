//! Instruction-mix statistics before/after optimization over generated programs.
use forge_interp::progen::{self, GenConfig};
use forge_ir::*;
use forge_opt::*;

fn stats(m: &Module) -> [usize; 8] {
    let mut s = [0usize; 8];
    for (_, f) in m.defined_funcs() {
        s[7] += f.layout.len();
        for (_, i) in f.layout_insts() {
            s[0] += 1;
            match f.inst(i) {
                InstData::Load { .. } => s[1] += 1,
                InstData::Store { .. } => s[2] += 1,
                InstData::Call { .. } | InstData::CallIndirect { .. } => s[3] += 1,
                InstData::Iconst { .. } | InstData::Fconst { .. } => s[4] += 1,
                InstData::MemOp { .. } => s[5] += 1,
                InstData::StackAddr { .. } => s[6] += 1,
                _ => {}
            }
        }
    }
    s
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let passes: Option<Vec<String>> = a.get(1).map(|s| s.split(',').map(String::from).collect());
    let mut tot = vec![[0usize; 8]; 4];
    for seed in 0..300u64 {
        let p = progen::generate(seed, &GenConfig::default());
        let s0 = stats(&p.module);
        for k in 0..8 { tot[0][k] += s0[k]; }
        for (li, level) in [OptLevel::O1, OptLevel::O2, OptLevel::O3].into_iter().enumerate() {
            let mut m = p.module.clone();
            if let Some(ps) = &passes {
                let decls = m.decls.clone();
                let cx = PassCtx { decls: &decls, level, attrs: None };
                for b in m.bodies.iter_mut().flatten() { for p in ps { run_pass(p, b, &cx); } }
            } else {
                optimize_module(&mut m, level);
            }
            let s = stats(&m);
            for k in 0..8 { tot[li + 1][k] += s[k]; }
        }
    }
    println!("{:>6} {:>8} {:>7} {:>7} {:>6} {:>7} {:>6} {:>6} {:>6}", "", "insts", "loads", "stores", "calls", "consts", "memops", "saddr", "blocks");
    for (n, t) in ["orig", "O1", "O2", "O3"].iter().zip(&tot) {
        println!("{:>6} {:>8} {:>7} {:>7} {:>6} {:>7} {:>6} {:>6} {:>6}", n, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
    }
}
