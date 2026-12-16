//! Developer aid (ignored): `FORGE_DEBUG_IR=file.fir FORGE_DEBUG_FN=name
//! cargo test --test zz_debug -- --ignored --nocapture` compiles one
//! function taking four u64 args, runs it natively and in forge-interp.
mod common;

#[test]
#[ignore]
fn debug_one() {
    let path = std::env::var("FORGE_DEBUG_IR").unwrap();
    let name = std::env::var("FORGE_DEBUG_FN").unwrap();
    let args: Vec<u64> = std::env::var("FORGE_DEBUG_ARGS")
        .unwrap_or("0,1,2,3".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let ir = std::fs::read_to_string(&path).unwrap().replace(" local {", " export {");
    let m = forge::ir::parse::parse_module(&ir).unwrap();
    let fid = m.decls.func_by_name(&name).unwrap();
    let vals: Vec<forge_interp::Val> = args.iter().map(|&x| forge_interp::Val::u64(x)).collect();
    let want = forge_interp::run_outcome(&m, fid, &vals, 10_000_000).result.unwrap()[0].as_u64();
    let c = format!(
        "#include <stdio.h>\n#include <stdint.h>\nuint64_t {name}(uint64_t,uint64_t,uint64_t,uint64_t);\nint main(void){{printf(\"%llx\\n\",(unsigned long long){name}({}ull,{}ull,{}ull,{}ull));return 0;}}\n",
        args[0], args[1], args[2], args[3]
    );
    let got = common::run("debug", &ir, &c);
    println!("native {} interp {want:x}", got.trim());
    if std::env::var("FORGE_DEBUG_DISASM").is_ok() {
        println!("{}", common::disasm_ir(&ir));
    }
}
