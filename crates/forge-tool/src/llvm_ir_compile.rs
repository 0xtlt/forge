//! Dev subcommand: `forge llvm-ir-compile <in.ll> -o <out.o>`: compiles
//! Clang's textual LLVM IR with Forge's optimizer and code generator.

use std::io::Read as _;
use std::time::Instant;

use forge::{CompileOptions, FramePointers, OptLevel};
use forge_llvm_ir::lower::FramePointerPolicy;
use forge_llvm_ir::{LowerError, LowerOptions};

const USAGE: &str = "usage: forge llvm-ir-compile <in.ll|-> -o <out.o|-> [-O0|-O1|-O2|-O3] [--target <triple>]
                             [--emit-fir <path>] [--verify] [--indirect-branches] [--quad-math] [-v]

Compiles LLVM text IR (`clang -O2 -Xclang -disable-llvm-passes -S -emit-llvm`) to an object file.
Exits with 3 if the module uses a construct Forge does not compile: use the C compiler for it.";

/// Exit code for a module outside the supported subset.
const EXIT_UNSUPPORTED: i32 = 3;

#[derive(Debug, PartialEq)]
struct Args {
    input: String,
    output: String,
    opt: OptLevel,
    target: Option<String>,
    emit_fir: Option<String>,
    verify: bool,
    verbose: bool,
    indirect_branches: bool,
    quad_math: bool,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let (mut input, mut output, mut opt) = (None, None, OptLevel::O2);
    let (mut target, mut emit_fir, mut verify, mut verbose) = (None, None, false, false);
    let (mut indirect_branches, mut quad_math) = (false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("`{name}` needs a value"));
        match a.as_str() {
            "-o" => output = Some(value("-o")?),
            "--target" => target = Some(value("--target")?),
            "--emit-fir" => emit_fir = Some(value("--emit-fir")?),
            "-O0" => opt = OptLevel::O0,
            "-O1" => opt = OptLevel::O1,
            "-O2" => opt = OptLevel::O2,
            "-O3" => opt = OptLevel::O3,
            "--verify" => verify = true,
            "--indirect-branches" => indirect_branches = true,
            "--quad-math" => quad_math = true,
            "-v" | "--verbose" => verbose = true,
            s if s.starts_with("--target=") => target = Some(s["--target=".len()..].to_string()),
            s if s.starts_with("--emit-fir=") => emit_fir = Some(s["--emit-fir=".len()..].to_string()),
            s if s.len() > 1 && s.starts_with('-') => return Err(format!("unknown option `{s}`")),
            s if input.is_some() => return Err(format!("unexpected argument `{s}`")),
            s => input = Some(s.to_string()),
        }
    }
    let input = input.ok_or("missing input file")?;
    // Writing only the Forge IR needs no object file.
    let output = match output {
        Some(o) => o,
        None if emit_fir.is_some() => String::new(),
        None => return Err("missing `-o <out.o>`".into()),
    };
    Ok(Args { input, output, opt, target, emit_fir, verify, verbose, indirect_branches, quad_math })
}

pub fn cmd(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return 0;
    }
    let args = match parse_args(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("forge: {e}\n{USAGE}");
            return 2;
        }
    };
    let t = Instant::now();
    let src = if args.input == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf).map(|_| buf)
    } else {
        std::fs::read_to_string(&args.input)
    };
    let src = match src {
        Ok(s) => s,
        Err(e) => {
            eprintln!("forge: {}: {e}", args.input);
            return 1;
        }
    };
    match compile(&src, &args, t) {
        Ok(()) => 0,
        Err((code, e)) => {
            eprintln!("forge: {}: {e}", args.input);
            code
        }
    }
}

fn compile(src: &str, args: &Args, start: Instant) -> Result<(), (i32, String)> {
    let fail = |e: String| (1, e);
    let read = start.elapsed();
    let t = Instant::now();
    let module = forge_llvm_ir::parse_module(src).map_err(|e| fail(e.to_string()))?;
    let parse = t.elapsed();

    let t = Instant::now();
    let options = LowerOptions { triple: args.target.clone(), indirect_branches: args.indirect_branches, quad_math: args.quad_math, ..LowerOptions::default() };
    let lowered = forge_llvm_ir::lower_module(&module, &options).map_err(|e| match e {
        LowerError::Unsupported(_) => (EXIT_UNSUPPORTED, e.to_string()),
        LowerError::Malformed(_) => fail(e.to_string()),
    })?;
    let lower = t.elapsed();
    drop(module);
    if args.verify {
        forge::ir::verify::verify_module(&lowered.module).map_err(|e| fail(format!("invalid Forge IR: {e:?}")))?;
    }
    if let Some(path) = &args.emit_fir {
        crate::write_output(path, forge::ir::print::module_to_string(&lowered.module).as_bytes()).map_err(fail)?;
    }
    if args.output.is_empty() {
        return Ok(());
    }

    let t = Instant::now();
    let opts = CompileOptions {
        triple: lowered.triple,
        opt_level: args.opt,
        verify: args.verify,
        frame_pointers: match lowered.frame_pointers {
            FramePointerPolicy::MayOmit => FramePointers::MayOmit,
            FramePointerPolicy::NonLeaf => FramePointers::NonLeaf,
            FramePointerPolicy::Always => FramePointers::Always,
        },
        ..CompileOptions::default()
    };
    let object = if lowered.unwind_tables {
        forge::compile_module(lowered.module, &opts)
    } else {
        forge::compile_module_without_unwind_tables(lowered.module, &opts)
    };
    let object = object.map_err(|e| fail(e.to_string()))?;
    let codegen = t.elapsed();
    crate::write_output(&args.output, &object).map_err(fail)?;

    if args.verbose || forge::ir::time::enabled() {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        let s = &lowered.stats;
        forge::ir::time::print(format_args!(
            "llvm-ir-compile: read {:.1} ms, parse {:.1} ms, lower {:.1} ms, opt+codegen {:.1} ms, total {:.1} ms",
            ms(read),
            ms(parse),
            ms(lower),
            ms(codegen),
            ms(start.elapsed())
        ));
        forge::ir::time::print(format_args!(
            "llvm-ir-compile: {} functions, {} globals, {} instructions, {} of {} allocas in registers, {} byte object",
            s.functions,
            s.globals,
            s.insts,
            s.promoted_allocas,
            s.promoted_allocas + s.stack_slots,
            object.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32\"\n\
                          target triple = \"arm64-apple-macosx15.0.0\"\n";

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn llvm_ir_compile_args() {
        let a = parse_args(&strings(&["in.ll", "-o", "out.o", "-O3", "--target=x86_64-unknown-linux-gnu", "--emit-fir", "x.fir", "-v"]));
        let a = a.unwrap();
        assert_eq!((a.input.as_str(), a.output.as_str(), a.opt), ("in.ll", "out.o", OptLevel::O3));
        assert_eq!(a.target.as_deref(), Some("x86_64-unknown-linux-gnu"));
        assert_eq!(a.emit_fir.as_deref(), Some("x.fir"));
        assert!(a.verbose && !a.verify);
        for bad in [&["in.ll"][..], &["-o", "x"], &["a", "b", "-o", "x"], &["a", "-o"], &["a", "-o", "x", "--bogus"]] {
            assert!(parse_args(&strings(bad)).is_err(), "{bad:?}");
        }
        assert_eq!(cmd(&strings(&["--bogus"])), 2);
        assert_eq!(cmd(&strings(&["--help"])), 0);
    }

    #[test]
    fn llvm_ir_compile_objects_and_fallback() {
        let dir = crate::store::test_dir("llvm-ir-compile");
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        std::fs::write(dir.join("ok.ll"), format!("{HEADER}define i32 @add(i32 %a, i32 %b) {{\n  %r = add nsw i32 %a, %b\n  ret i32 %r\n}}\n"))
            .unwrap();
        for opt in ["-O0", "-O1", "-O2", "-O3"] {
            let args = strings(&[&path("ok.ll"), "-o", &path("ok.o"), opt, "--verify", "--emit-fir", &path("ok.fir")]);
            assert_eq!(cmd(&args), 0);
            assert_eq!(std::fs::read(dir.join("ok.o")).unwrap()[..4], [0xcf, 0xfa, 0xed, 0xfe]);
        }
        assert!(std::fs::read_to_string(dir.join("ok.fir")).unwrap().contains("iadd"));

        // Unwind tables are written exactly when the module asks for them, or
        // something may unwind through one of its functions.
        let has = |section: &str| {
            let bytes = std::fs::read(dir.join("unwind.o")).unwrap();
            bytes.windows(section.len()).any(|w| w == section.as_bytes())
        };
        let linux = "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\"\n\
                     target triple = \"x86_64-unknown-linux-gnu\"\n";
        let module_flag = "!llvm.module.flags = !{!0}\n!0 = !{i32 7, !\"uwtable\", i32 2}\n";
        for (header, section) in [(HEADER, "__compact_unwind"), (linux, ".eh_frame")] {
            for (attr, flag, want) in [("nounwind", "", false), ("", "", true), ("uwtable nounwind", "", true), ("nounwind", module_flag, true)] {
                std::fs::write(dir.join("unwind.ll"), format!("{header}define i32 @f(i32 %a) {attr} {{\n  ret i32 %a\n}}\n{flag}")).unwrap();
                assert_eq!(cmd(&strings(&[&path("unwind.ll"), "-o", &path("unwind.o")])), 0);
                assert_eq!(has(section), want, "{section} with `{attr}{flag}`");
            }
        }

        // Identical functions fold unless their addresses must differ.
        let twins = |attr: &str| {
            let f = |n: &str| format!("define i32 @{n}(i32 %a) {attr} {{\n  %r = mul i32 %a, 12345\n  ret i32 %r\n}}\n");
            std::fs::write(dir.join("twins.ll"), format!("{HEADER}{}{}", f("fn_a"), f("fn_b"))).unwrap();
            assert_eq!(cmd(&strings(&[&path("twins.ll"), "-o", &path("twins.o")])), 0);
            let bytes = std::fs::read(dir.join("twins.o")).unwrap();
            // `mov w?, #12345`, the only constant of each body.
            let mov = |w: &&[u8]| u32::from_le_bytes([w[0], w[1], w[2], w[3]]) & !0x1f == 0x5280_0000 | 12345 << 5;
            bytes.windows(4).filter(mov).count()
        };
        assert_eq!((twins(""), twins("unnamed_addr")), (2, 1));

        let bad = format!("{HEADER}define x86_fp80 @f(x86_fp80 %a) {{\n  ret x86_fp80 %a\n}}\n");
        std::fs::write(dir.join("bad.ll"), bad).unwrap();
        assert_eq!(cmd(&strings(&[&path("bad.ll"), "-o", &path("bad.o")])), EXIT_UNSUPPORTED);
        assert!(!dir.join("bad.o").exists());

        let other = strings(&[&path("ok.ll"), "-o", &path("x.o"), "--target", "x86_64-unknown-linux-gnu"]);
        assert_eq!(cmd(&other), EXIT_UNSUPPORTED);
        assert_eq!(cmd(&strings(&[&path("missing.ll"), "-o", &path("x.o")])), 1);
        std::fs::write(dir.join("syntax.ll"), "define i32 @f( {").unwrap();
        assert_eq!(cmd(&strings(&[&path("syntax.ll"), "-o", &path("x.o")])), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
