//! Runs compiled functions of two words (under Rosetta on an Apple host).

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::CompiledFunction;

#[path = "mod.rs"]
mod common;
use common::image;

/// Two arguments and the result they must give.
type Case = (u64, u64, u64);

/// Runs each function on each pair of arguments. Quietly skipped without a
/// C compiler for the target or a way to run its programs.
pub fn run(name: &str, funcs: &[(CompiledFunction, Vec<Case>)]) {
    let arch: &[&str] = if cfg!(target_os = "macos") {
        &["-arch", "x86_64"]
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        &[]
    } else {
        return;
    };
    let mut asm = String::from(".text\n");
    let mut c = String::from("#include <stdio.h>\n#include <stdint.h>\ntypedef uint64_t u;\n");
    let mut main = String::from("int main(void) {\n int bad = 0;\n");
    for (i, (f, cases)) in funcs.iter().enumerate() {
        let sym = if cfg!(target_os = "macos") { format!("_f{i}") } else { format!("f{i}") };
        assert!(f.relocs.is_empty(), "{name}: the bytes run on their own");
        let bytes: Vec<_> = image(f).iter().map(|b| b.to_string()).collect();
        writeln!(asm, ".globl {sym}\n.p2align 4\n{sym}: .byte {}", bytes.join(",")).unwrap();
        writeln!(c, "u f{i}(u, u);\nstatic const u t{i}[][3] = {{").unwrap();
        for (a, b, want) in cases {
            writeln!(c, "{{{a}ull, {b}ull, {want}ull}},").unwrap();
        }
        writeln!(c, "}};").unwrap();
        writeln!(
            main,
            " for (int k = 0; k < {}; k++) {{ u y = f{i}(t{i}[k][0], t{i}[k][1]); if (y != t{i}[k][2]) {{ bad = 1;\n\
             printf(\"f{i}(%llx, %llx) = %llx, not %llx\\n\", (long long)t{i}[k][0], (long long)t{i}[k][1], (long long)y, (long long)t{i}[k][2]); }} }}",
            cases.len()
        )
        .unwrap();
    }
    c += &main;
    c += " if (!bad) puts(\"ok\");\n return bad;\n}\n";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [s, o, exe] = ["s", "c", "exe"].map(|e| dir.join(format!("x64-run-{name}.{e}")));
    std::fs::write(&s, asm).unwrap();
    std::fs::write(&o, c).unwrap();
    let built = Command::new("cc").args(arch).arg("-w").arg(&s).arg(&o).arg("-o").arg(&exe).output();
    if built.is_ok_and(|b| b.status.success())
        && let Ok(out) = Command::new(&exe).output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && text == "ok\n", "{}\n{text}{}", out.status, String::from_utf8_lossy(&out.stderr));
    } else {
        eprintln!("x86-64 programs do not run here: {name} only compiled");
    }
    for f in [s, o, exe] {
        let _ = std::fs::remove_file(f);
    }
}
