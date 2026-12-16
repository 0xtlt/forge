//! `runir file.fir func ty:val...` : runs a function in the interpreter, prints the outcome.
use forge_interp::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&a[1]).unwrap();
    let m = forge_ir::parse::parse_module(&src).unwrap_or_else(|e| panic!("{e}"));
    if let Err(e) = forge_ir::verify::verify_module(&m) { println!("VERIFY: {e}"); }
    let args: Vec<Val> = a[3..].iter().map(|s| {
        let (t, v) = s.split_once(':').unwrap();
        let ty = forge_ir::Type::from_name(t).unwrap();
        Val::new(ty, v.parse::<i128>().unwrap() as u128)
    }).collect();
    let id = m.decls.func_by_name(&a[2]).unwrap();
    let o = run_outcome(&m, id, &args, 10_000_000);
    println!("{:?}", o.result);
    for e in &o.log { println!("  {} {:?} {:?}", e.name, e.args, e.mem); }
}
