//! Optimizes IR dumped by `FORGE_DUMP_MODULE=1 FORGE_OPT=0 rustc -Zcodegen-backend=...`.
//! `cargo run --release --example realir -- dump.log [O1|O2|O3] [func-filter]`
use std::time::Instant;

use forge_ir::*;
use forge_opt::*;

fn stats(m: &Module) -> [usize; 7] {
    let mut s = [0usize; 7];
    for (_, f) in m.defined_funcs() {
        s[6] += f.layout.len();
        for (_, i) in f.layout_insts() {
            s[0] += 1;
            match f.inst(i) {
                InstData::Load { .. } => s[1] += 1,
                InstData::Store { .. } => s[2] += 1,
                InstData::Call { .. } | InstData::CallIndirect { .. } => s[3] += 1,
                InstData::MemOp { .. } => s[4] += 1,
                InstData::StackAddr { .. } => s[5] += 1,
                _ => {}
            }
        }
    }
    s
}

/// Re-derive operand-inferred result types to a fixpoint.
///
/// `forge_ir::parse` already performs this inference for forward references;
/// this extra pass is an idempotent defensive check for the example.
fn fix_types(m: &mut Module) {
    for f in m.bodies.iter_mut().flatten() {
        loop {
            let mut changed = false;
            for i in 0..f.insts.len() {
                let inst = Inst::new(i);
                let (src, n) = match f.insts[i] {
                    InstData::Binary { args, .. } => (args[0], 1),
                    InstData::Overflow { args, .. } => (args[0], 1),
                    InstData::Select { args, .. } => (args[0], 1),
                    _ => continue,
                };
                if f.results[i].len == 0 {
                    continue;
                }
                let ty = f.value_type(f.resolve(src));
                for k in 0..n {
                    let r = f.result(inst, k);
                    if f.values[r.index()].ty != ty {
                        f.values[r.index()].ty = ty;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let level = match a.get(2).map(|s| s.as_str()) {
        Some("O1") => OptLevel::O1,
        Some("O3") => OptLevel::O3,
        _ => OptLevel::O2,
    };
    let filter = a.get(3).cloned();
    let mut modules = Vec::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        if line.starts_with("; ===== module") {
            if let Some(c) = cur.take() {
                modules.push(c);
            }
            cur = Some(String::new());
            continue;
        }
        if let Some(c) = &mut cur {
            if line.starts_with("error") || line.starts_with("warning") || line.starts_with("[forge]") {
                modules.push(cur.take().unwrap());
                continue;
            }
            c.push_str(line);
            c.push('\n');
        }
    }
    if let Some(c) = cur.take() {
        modules.push(c);
    }
    for (mi, src) in modules.iter().enumerate() {
        let m = match forge_ir::parse::parse_module(src) {
            Ok(mut m) => {
                fix_types(&mut m);
                m
            }
            Err(e) => {
                println!("module {mi}: parse error {e}");
                continue;
            }
        };
        if let Err(e) = forge_ir::verify::verify_module(&m) {
            println!("module {mi}: input does not verify: {e}");
            continue;
        }
        let s0 = stats(&m);
        let reps: usize = std::env::var("REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let mut o = m.clone();
        let t = Instant::now();
        for r in 0..reps {
            o = m.clone();
            optimize_module(&mut o, level);
            let _ = r;
        }
        let dt = t.elapsed() / reps as u32;
        if let Err(e) = forge_ir::verify::verify_module(&o) {
            println!("module {mi}: OUTPUT does not verify: {e}");
        }
        let s1 = stats(&o);
        println!(
            "module {mi}: {} fns -> {} fns; insts {} -> {}; loads {} -> {}; stores {} -> {}; calls {} -> {}; memops {} -> {}; stack_addr {} -> {}; blocks {} -> {}; {:.2} ms",
            m.defined_funcs().count(), o.defined_funcs().count(), s0[0], s1[0], s0[1], s1[1], s0[2], s1[2], s0[3], s1[3], s0[4], s1[4], s0[5], s1[5], s0[6], s1[6],
            dt.as_secs_f64() * 1e3
        );
        if let Some(fl) = &filter {
            for (id, f) in m.defined_funcs() {
                if f.name.contains(fl.as_str()) {
                    println!("--- before\n{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
                    match o.body(id) {
                        Some(g) => println!("--- after\n{}", forge_ir::print::function_to_string(g, Some(&o.decls))),
                        None => println!("--- after: removed"),
                    }
                }
            }
        }
    }
}
