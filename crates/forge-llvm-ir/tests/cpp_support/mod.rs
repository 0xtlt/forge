//! What the tests that compile C++ with Forge and with `clang++` share.

// (No test file uses all of it.)
#![allow(dead_code)]

pub mod generate;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use forge::{CompileOptions, InlinePolicy, OptLevel};
use forge_llvm_ir::{LowerOptions, lower_module, parse_module};

/// `-O1`, `-O2`, `-O3` and `-Os`.
pub const LEVELS: [(OptLevel, InlinePolicy); 4] = [
    (OptLevel::O1, InlinePolicy::Default),
    (OptLevel::O2, InlinePolicy::Default),
    (OptLevel::O3, InlinePolicy::Default),
    (OptLevel::O2, InlinePolicy::Size),
];
pub const CFLAGS: &[&str] = &["-O2", "-w", "-ffp-contract=off", "-pthread"];
/// The LLVM IR that `forge c++` asks for.
pub const EMIT: &[&str] = &["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm"];

pub struct Env {
    pub dir: PathBuf,
    /// `clang++` arguments selecting each architecture this machine can run.
    pub targets: Vec<(&'static str, Vec<&'static str>)>,
}

impl Drop for Env {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// `None` when there is no `clang++` (the test is then skipped).
pub fn env(tag: &str) -> Option<Env> {
    if !Command::new("clang++").arg("--version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("skipping {tag}: `clang++` not found in PATH");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("forge-cpp-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut targets = Vec::new();
    if cfg!(target_os = "macos") {
        for arch in ["arm64", "x86_64"] {
            if Command::new("/usr/bin/arch").args([&format!("-{arch}"), "/usr/bin/true"]).output().is_ok_and(|o| o.status.success()) {
                targets.push((arch, vec!["-arch", arch]));
            }
        }
    } else {
        targets.push((std::env::consts::ARCH, Vec::new()));
    }
    Some(Env { dir, targets })
}

pub fn source(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cpp").join(name).to_str().unwrap().to_string()
}

pub fn tool(name: &str, args: &[&str]) {
    let out = Command::new(name).args(args).output().unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(out.status.success(), "{name} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

/// Runs `clang++` with [`CFLAGS`].
pub fn compile(target: &[&str], args: &[&str]) {
    // Some Apple linkers fold identical instructions even when the LSDA
    // names different catch types. Keep each specialization's handlers
    // distinct in both the reference executable and mixed-object links.
    let link: &[&str] = if cfg!(target_os = "macos") && !args.contains(&"-c") && !args.contains(&"-S") {
        &["-Wl,-no_deduplicate"]
    } else {
        &[]
    };
    tool("clang++", &[target, CFLAGS, link, args].concat());
}

/// Compiles the LLVM IR file `ll` to the object `obj`, as `forge c++` does.
pub fn forge_compile(ll: &str, obj: &str, (opt_level, inline_policy): (OptLevel, InlinePolicy)) {
    let src = std::fs::read_to_string(ll).unwrap();
    let module = parse_module(&src).unwrap_or_else(|e| panic!("{ll}: {e}"));
    let lowered = lower_module(&module, &LowerOptions::default()).unwrap_or_else(|e| panic!("{ll}: {e}"));
    forge::ir::verify::verify_module(&lowered.module).unwrap_or_else(|e| panic!("{ll}: {e}"));
    let opts = CompileOptions {
        triple: lowered.triple,
        opt_level,
        inline_policy,
        verify: true,
        function_sections: true,
        fold_identical: false,
        ..CompileOptions::default()
    };
    let bytes = forge::compile_module(lowered.module, &opts).unwrap_or_else(|e| panic!("{ll} at {opt_level:?}: {e}"));
    std::fs::write(obj, bytes).unwrap();
}

pub fn run(exe: &str) -> Output {
    Command::new(exe).output().unwrap_or_else(|e| panic!("{exe}: {e}"))
}

pub fn assert_same(what: &str, want: &Output, got: &Output) {
    let (w, g) = (String::from_utf8_lossy(&want.stdout), String::from_utf8_lossy(&got.stdout));
    for (i, (a, b)) in w.lines().zip(g.lines()).enumerate() {
        assert_eq!(a, b, "{what}: line {} (clang left, forge right)", i + 1);
    }
    assert_eq!(w.len(), g.len(), "{what}: output length\n{g}");
    assert_eq!(want.status, got.status, "{what}: exit status");
}

/// Compares the program `tests/cpp/<name>.cpp` as Forge and as Clang compile it.
pub fn check_program(name: &str, flags: &[&str], levels: &[(OptLevel, InlinePolicy)]) {
    let Some(env) = env(name) else { return };
    let src = source(&format!("{name}.cpp"));
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        let (reference, ll) = (path("ref"), path("in.ll"));
        compile(target, &[flags, &[&src, "-o", &reference]].concat());
        compile(target, &[flags, EMIT, &[&src, "-o", &ll]].concat());
        let want = run(&reference);
        assert!(want.status.code().is_some() && !want.stdout.is_empty(), "{name}: the clang build crashed: {want:?}");
        std::thread::scope(|s| {
            for (i, level) in levels.iter().copied().enumerate() {
                let (obj, exe) = (path(&format!("{i}.o")), path(&format!("{i}")));
                let (ll, want) = (&ll, &want);
                s.spawn(move || {
                    forge_compile(ll, &obj, level);
                    compile(target, &[&obj, "-o", &exe]);
                    assert_same(&format!("{name} {arch} {level:?}"), want, &run(&exe));
                });
            }
        });
    }
}
