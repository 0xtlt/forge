//! `cargo run --example optfile -- file.fir [O0|O1|O2|O3|pass,pass,...]` : prints the optimized module.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&a[1]).unwrap();
    let mut m = forge_ir::parse::parse_module(&src).unwrap();
    let arg = a.get(2).cloned().unwrap_or_else(|| "O2".into());
    let level = match arg.as_str() {
        "O0" => Some(forge_opt::OptLevel::O0),
        "O1" => Some(forge_opt::OptLevel::O1),
        "O2" => Some(forge_opt::OptLevel::O2),
        "O3" => Some(forge_opt::OptLevel::O3),
        _ => None,
    };
    match level {
        Some(l) => forge_opt::optimize_module(&mut m, l),
        None => {
            let decls = m.decls.clone();
            let cx = forge_opt::PassCtx { decls: &decls, level: forge_opt::OptLevel::O2, attrs: None };
            for b in m.bodies.iter_mut().flatten() {
                for p in arg.split(',') {
                    forge_opt::run_pass(p, b, &cx);
                }
            }
        }
    }
    forge_ir::verify::verify_module(&m).unwrap();
    print!("{m}");
}
