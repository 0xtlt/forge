//! Debug helper: `cargo run --example fuzzone -- <seed> <passes|O1|O2|O3> [func]`
//! Prints the generated module before and after, plus the outcomes.
//! `seed % 4` selects one of four generator configurations.
use forge_interp::progen::{self, GenConfig};
use forge_interp::{check_refines, run_outcome};
use forge_ir::verify::verify_function;
use forge_opt::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let seed: u64 = a[1].parse().unwrap();
    let mut c = GenConfig::default();
    match seed % 4 {
        0 => {}
        1 => { c.funcs = 5; c.stmts = 16; }
        2 => { c.floats = false; c.wide = false; c.stmts = 40; }
        _ => { c.funcs = 2; c.max_nest = 4; c.stmts = 30; }
    }
    let p = progen::generate(seed, &c);
    let only = a.get(3).cloned();
    println!("=== before\n{}", p.module);
    let mut m = p.module.clone();
    match a[2].as_str() {
        "O1" => optimize_module(&mut m, OptLevel::O1),
        "O2" => optimize_module(&mut m, OptLevel::O2),
        "O3" => optimize_module(&mut m, OptLevel::O3),
        list => {
            let decls = m.decls.clone();
            let cx = PassCtx { decls: &decls, level: OptLevel::O2, attrs: None };
            for (id, body) in m.bodies.iter_mut().enumerate() {
                let Some(body) = body else { continue };
                if only.as_deref().is_some_and(|o| o != body.name) { continue; }
                for pass in list.split(',') {
                    let before = forge_ir::print::function_to_string(body, Some(&decls));
                    run_pass(pass, body, &cx);
                    if let Err(e) = verify_function(body, Some(&decls)) {
                        println!("=== {pass} broke fn{id}: {e}\n--- input:\n{before}\n--- output:\n{}", forge_ir::print::function_to_string(body, Some(&decls)));
                        return;
                    }
                }
            }
        }
    }
    println!("=== after\n{m}");
    for (f, args) in &p.cases {
        let o = run_outcome(&p.module, *f, args, 2_000_000);
        let n = run_outcome(&m, *f, args, 8_000_000);
        println!("{f:?} {args:?}\n  orig {:?}\n  new  {:?}\n  {:?}", o.result, n.result, check_refines(&o, &n));
    }
}
