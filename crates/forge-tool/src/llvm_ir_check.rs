//! Dev subcommand: `forge llvm-ir-check <file.ll> [--census]`.

use std::io::Read as _;
use std::time::Instant;

use forge_llvm_ir::Census;

const USAGE: &str = "usage: forge llvm-ir-check <file.ll|-> [--census]";

pub fn cmd(args: &[String]) -> i32 {
    let mut input: Option<&str> = None;
    let mut show_census = false;

    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return 0;
            }
            "--census" => show_census = true,
            s if s.len() > 1 && s.starts_with('-') => {
                eprintln!("forge: unknown option `{s}`\n{USAGE}");
                return 2;
            }
            path => {
                if input.is_some() {
                    eprintln!("forge: unexpected argument `{path}`\n{USAGE}");
                    return 2;
                }
                input = Some(path);
            }
        }
    }

    let Some(path) = input else {
        eprintln!("forge: missing input file\n{USAGE}");
        return 2;
    };

    let src = if path == "-" {
        let mut buf = String::new();
        if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
            eprintln!("forge: stdin: {e}");
            return 1;
        }
        buf
    } else {
        match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("forge: {path}: {e}");
                return 1;
            }
        }
    };

    let t0 = Instant::now();
    let module = match forge_llvm_ir::parse(&src) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{path}:{e}");
            return 1;
        }
    };
    let elapsed = t0.elapsed();

    let defined = module.functions.iter().filter(|f| !f.is_declaration).count();
    let declared = module.functions.len() - defined;
    let blocks: usize = module.functions.iter().map(|f| f.blocks.len()).sum();
    let insts: usize = module
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .map(|b| b.insts.len())
        .sum();

    println!(
        "parsed {path} in {:.2} ms ({} B): {defined} defined fns, {declared} declared fns, {} globals, {blocks} blocks, {insts} insts",
        elapsed.as_secs_f64() * 1000.0,
        src.len(),
        module.globals.len(),
    );

    if show_census {
        let census = Census::analyze(&module);
        print!("{}", census.format_report());
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llvm_ir_check_valid_and_invalid_files() {
        let dir = crate::store::test_dir("llvm-ir-check");
        let valid = dir.join("ok.ll");
        std::fs::write(
            &valid,
            "target datalayout = \"e-m:o-i64:64-i128:128-n32:64-S128\"\n\
             define i32 @add(i32 %a, i32 %b) {\n\
             entry:\n\
               %r = add nsw i32 %a, %b\n\
               ret i32 %r\n\
             }\n",
        )
        .unwrap();

        let code = cmd(&[valid.to_string_lossy().into_owned(), "--census".into()]);
        assert_eq!(code, 0);

        let typed_ptr = dir.join("typed.ll");
        std::fs::write(&typed_ptr, "define i8* @old(i8* %p) { ret i8* %p }\n").unwrap();
        let code = cmd(&[typed_ptr.to_string_lossy().into_owned()]);
        assert_eq!(code, 1);

        let usage_code = cmd(&["--bogus".into()]);
        assert_eq!(usage_code, 2);

        std::fs::remove_dir_all(dir).unwrap();
    }
}
