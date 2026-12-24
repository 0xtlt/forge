//! `forge` command-line driver: Cargo front-end, build store/tools, and Forge IR tools.

mod audit;
mod binfmt;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod cache_disk;
mod child;
#[cfg(windows)]
mod child_job;
mod deps;
mod dev_dylib;
mod dist;
mod docker;
mod doctor;
mod explain;
mod file_lock;
#[cfg(target_os = "macos")]
mod framework;
mod front;
#[cfg(test)]
mod fuzz;
mod hash;
mod install;
mod macro_scan;
#[cfg(unix)]
mod native_cache;
#[cfg(unix)]
mod native_objects;
mod noop_seal;
mod power;
mod private_tmp;
mod s3;
mod scheduler;
mod self_update;
mod semver;
mod sha256;
mod size;
mod sshsig;
mod store;
mod test_runner;
mod timings;
#[cfg(unix)]
mod trust;
mod util;
mod watch;
#[cfg(unix)]
mod worktree;
mod wrapper;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use forge::{CompileOptions, OptLevel};

pub(crate) use util::normalized_path;

struct Args {
    cmd: String,
    input: Option<String>,
    output: Option<String>,
    opt: OptLevel,
    verify: bool,
    triple: Option<String>,
    threads: usize,
    iters: usize,
    count: Option<usize>,
    big: bool,
}

fn usage_text() -> &'static str {
    "forge: cargo, with the Forge backend and a shared build store\n\n\
         usage:\n  forge build | run | test | check | install | doc | clippy ... [cargo args]\n\
         \x20     --llvm       compile with LLVM instead of the Forge backend\n\
         \x20     --unwind     compile the units without panic=abort with Forge too (the default\n\
         \x20                  unless the profile says panic = \"abort\"; wasm32 units that unwind\n\
         \x20                  stay on LLVM)\n\
         \x20     --no-store   do not read or write the shared store\n\
         \x20     --explain-misses  record what went into the key of each unit stored or reused, and end\n\
         \x20                  with why units were compiled instead of taken from the store (also\n\
         \x20                  FORGE_EXPLAIN_MISSES=1; off by default, and then free)\n\
         \x20     --no-host-macros  compile proc-macros and host libraries with LLVM (also\n\
         \x20                  FORGE_HOST_MACROS=0). By default Forge compiles them too on macOS and\n\
         \x20                  Linux glibc hosts, and one that rustc cannot load, or that crashes it,\n\
         \x20                  goes back to LLVM by itself; --host-macros turns it on again (the last\n\
         \x20                  flag wins, and a flag wins over FORGE_HOST_MACROS)\n\
         \x20     --no-llvm-fallback  fail instead of falling back to LLVM for target code, proc-macros\n\
         \x20                  or host libraries (also FORGE_NO_LLVM_FALLBACK=1; for CI and release gates)\n\
         \x20     --power auto|eco|max  how much of the machine to use (also FORGE_POWER): auto leaves up to\n\
         \x20                  4 cores free on AC, and is eco on battery: half the P-cores, low clocks\n\
         \x20 forge <any other cargo command>   (passed to cargo unchanged)\n\
         \x20 forge watch [-x CMD]... [-s SHELL]... [-w PATH]... [-i GLOB]... [--debounce-ms N] [--clear]\n\
         \x20             [--postpone] [--once] [--poll] [--no-vcs-ignores] [-- ARGS]   run `forge CMD` (default: check) again\n\
         \x20                  when the sources change (forge watch --help)\n\
         \x20 forge test --fast [-j N] [--retries N] [--timeout SECS] [--no-fail-fast] [--junit PATH]\n\
         \x20             [--filter SUBSTR] [--ignored | --include-ignored] [--list] [--no-capture]\n\
         \x20             [--slow SECS] [--build-jobs N]\n\
         \x20                  every test in its own process, in parallel (forge test --fast --help)\n\
         \x20 forge store status | gc [--older-than AGE] [--max-size N[K|M|G]] [--all] [--lock-timeout SECS] | verify [--dry-run] | path | s3 check\n\
         \x20                  AGE: a number of days, or 12h / 2w / 1.5d (default: 30 days)\n\
         \x20 forge store explain PACKAGE[@VERSION]   how the stored variants of a package differ (key records\n\
         \x20                  of --explain-misses builds)\n\
         \x20 forge store config [set [--project [DIR]] PATH | unset [--project [DIR]]]\n\
         \x20 forge store config set --max-size N[K|M|G] | unset --max-size   collect the store after builds\n\
         \x20 forge du [DIR]                     real disk use of a target dir\n\
         \x20 forge cache doctor [OPTIONS]       local incremental usage and optional disk budgets (Linux/macOS)\n\
         \x20 forge worktree seed [FROM] [--force]   clone another worktree's dependencies into target (Unix)\n\
         \x20 forge dist [--targets LIST] [--out-dir DIR] [--format auto|tar.gz|zip|none] [--dry-run] [--json]\n\
         \x20                                    build the package for each target (macos-arm64, linux-x64,\n\
         \x20                                    windows-x64, wasi, all-desktop, a triple...) and pack the\n\
         \x20                                    release archives with SHA256SUMS (forge dist --help)\n\
         \x20 forge cross TARGET [build|check|test|...]   that cargo command for the target (linux-x64, wasm32...)\n\
         \x20 forge setup [--backend PATH | --download | --version TAG | --no-download]\n\
         \x20                                    install the plugin and forge under ~/.forge; with no plugin,\n\
         \x20                                    download this release's backend and check its signature\n\
         \x20 forge doctor                       check the installation (exits with 1 if it is broken)\n\
         \x20 forge self-update [--version vX.Y.Z | --nightly] [--check] [--force]\n\
         \x20                                    install the latest (or that) release from GitHub in ~/.forge\n\
         \x20 forge --version | -V               Forge's version, then the version of the cargo it wraps\n\
         \x20                                    (-vV: both in full, Forge's with its toolchains and host)\n\
         \x20 forge --forge-version              Forge's version, commit, release channel, toolchains and host\n\
         \x20 forge audit [--lockfile P] [--db DIR] [--no-fetch] [--ignore ID].. [--deny-warnings]\n\
         \x20             [--licenses] [--sbom cyclonedx|spdx] [--sbom-out P] [--json]\n\
         \x20                                  RustSec advisories, licenses and SBOMs for Cargo.lock\n\
         \x20 forge unused [--manifest-path P] [--workspace] [--json]\n\
         \x20                                  dependencies that no source file names\n\
         \x20 forge outdated [--manifest-path P] [--workspace] [--root-deps-only] [--offline] [--json]\n\
         \x20                                  newer releases on crates.io (Compat and Latest)\n\
         \x20 forge size [PATH] [--release] [--bin NAME] [--target T] [--crates] [--sections] [-n TOP]\n\
         \x20            [--filter S] [--diff BASELINE_OR_BIN] [--save-baseline FILE] [--json]\n\
         \x20                                    sections, crates and functions of a binary (alias: bloat;\n\
         \x20                                    builds the project's binary without PATH)\n\
         \x20 forge timings [--release] [--html PATH] [--json] [--top N] [-- cargo build args]\n\
         \x20                                    build with per-crate timings: store hits, phases, critical path\n\
         \x20 forge docker init [--target musl|gnu|T] [--base scratch|distroless|alpine|debian] [--bin N]\n\
         \x20                  [--port P] [--llvm] [--output PATH] [--force]\n\
         \x20                                    multi-stage Dockerfile + .dockerignore, compiled in the image\n\
         \x20                                    by the Forge backend (--llvm: by LLVM)\n\
         \x20 forge docker build [-t TAG] [-f FILE] [--platform P] [--forge-src DIR] [CONTEXT] [-- docker args]\n\
         \x20 forge docker prepare [--recipe-path recipe.json]   the manifests and lockfile, no sources\n\
         \x20 forge docker cook [--recipe-path recipe.json] [--release] [--target T] [build args]\n\
         \x20                  compile the recipe's dependencies only\n\n\
         environment: FORGE_STORE (overrides $FORGE_HOME/config.toml; default ~/.forge/store), FORGE_HOME, FORGE_BACKEND, FORGE_THREADS,\n\
         \x20 FORGE_JOBS (cargo's -j), FORGE_CODEGEN_THREADS (per rustc), FORGE_SCHEDULER=0 (do not\n\
         \x20 share the CPU budget with the other builds of the machine),\n\
         \x20 FORGE_BUILD_STD=1 (build and run, nightly with rust-src: compile std with Forge too, once per toolchain and flags),\n\
         \x20 FORGE_PGO_GEN=<dir> (the program writes .fprof profiles there when it runs), FORGE_PGO_USE=<file|dir> (optimize with them),\n\
         \x20 FORGE_NATIVE_CACHE=0 (do not cache C/C++ objects; 1: use the built-in cache even when ccache is installed),\n\
         \x20 FORGE_STORE_VERIFY=1 (quarantine store entries that fail verification, and say so),\n\
         \x20 FORGE_TURBO=true|1 (enable preview speedups: FORGE_FAST_NOOP=1, FORGE_CGU_CACHE=1, FORGE_LINKER=auto; explicit flags override),\n\
         \x20 FORGE_FAST_NOOP=1|shadow|0 (skip spawning cargo on provably clean build/check no-ops; shadow logs disagreements),\n\
         \x20 FORGE_CGU_CACHE=1|verify|0 (per-CGU function opt/codegen cache at O1+; verify checks byte parity),\n\
         \x20 FORGE_LINKER=auto|wild|mold|lld|system (select linker on Linux GNU, or lld on Windows MSVC; also [build] linker in config.toml),\n\
         \x20 FORGE_HOST_LINKER=keep (Windows MSVC: link build scripts and proc-macros with the configured linker, not rust-lld),\n\
         \x20 FORGE_DEV_DYLIB=1 (Linux GNU and macOS dev bin/test links: bundle third-party deps into a cached dylib),\n\
         \x20 FORGE_TRACE=front (print front-end startup timing spans to stderr),\n\
         \x20 FORGE_ALLOW_UNTRUSTED_BACKEND=1 (load a plugin that other users could have replaced)\n\n\
         IR tools (`-` as the output: stdout):\n  forge compile in.fir [-o out.o] [-O0..-O3] [--verify] [--target T] [-j N]\n\
         \x20 forge disasm in.fir [-O0..-O3] [--verify] [--target T] [-j N]\n  forge opt in.fir [-O0..-O3]   (print optimized IR)\n\
         \x20 forge bench in.fir [-O0..-O3] [--target T] [-j N] [-n ITERS]\n\
         \x20 forge gen out.fir [N] [--big]  (N functions; --big: N diamond segments in one function)"
}

fn usage() -> ExitCode {
    eprintln!("{}", usage_text());
    ExitCode::from(2)
}

fn help() -> ExitCode {
    println!("{}", usage_text());
    ExitCode::SUCCESS
}

fn ir_tool(cmd: &str) -> (&'static [&'static str], &'static str) {
    match cmd {
        "compile" => (&["-o", "-O", "--verify", "--target", "-j"], "forge compile in.fir [-o out.o|-] [-O0..-O3] [--verify] [--target T] [-j N]"),
        "disasm" => (&["-O", "--verify", "--target", "-j"], "forge disasm in.fir [-O0..-O3] [--verify] [--target T] [-j N]"),
        "opt" => (&["-O"], "forge opt in.fir [-O0..-O3]"),
        "bench" => (&["-O", "--target", "-j", "-n"], "forge bench in.fir [-O0..-O3] [--target T] [-j N] [-n ITERS]"),
        "gen" => (&["--big"], "forge gen out.fir|- [N] [--big]"),
        _ => (&[], "forge --help"),
    }
}

fn ir_tool_usage(cmd: &str, why: &str) -> ExitCode {
    eprintln!("forge: {why}\nusage: {}", ir_tool(cmd).1);
    ExitCode::from(2)
}

fn take(given: &mut Vec<&'static str>, cmd: &str, flag: &'static str, once: bool) -> Result<(), String> {
    if !ir_tool(cmd).0.contains(&flag) {
        return Err(format!("{flag} is not an option of `forge {cmd}`"));
    }
    if once && given.contains(&flag) {
        return Err(format!("{flag} given more than once"));
    }
    given.push(flag);
    Ok(())
}

/// Rejects missing values and option-like tokens; `-` alone is a valid value (stdout).
fn separate_value(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    match it.next() {
        Some(s) if s.len() > 1 && s.starts_with('-') => Err(format!("{flag} needs a value, not `{s}`")),
        Some(s) => Ok(s),
        None => Err(format!("{flag} needs a value")),
    }
}

fn number_value(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<usize, String> {
    let s = separate_value(it, flag)?;
    s.parse().map_err(|_| format!("{flag} needs a number, not `{s}`"))
}

fn parse_args(mut it: impl Iterator<Item = String>) -> Result<Args, String> {
    let cmd = it.next().ok_or("no command")?;
    let mut a = Args { cmd, input: None, output: None, opt: OptLevel::O0, verify: false, triple: None, threads: 1, iters: 5, count: None, big: false };
    let mut given: Vec<&'static str> = Vec::new();
    while let Some(s) = it.next() {
        match s.as_str() {
            "-o" => {
                take(&mut given, &a.cmd, "-o", true)?;
                a.output = Some(separate_value(&mut it, "-o")?);
            }
            "-O0" | "-O1" | "-O2" | "-O3" => {
                take(&mut given, &a.cmd, "-O", false)?;
                a.opt = match s.as_str() {
                    "-O0" => OptLevel::O0,
                    "-O1" => OptLevel::O1,
                    "-O2" => OptLevel::O2,
                    _ => OptLevel::O3,
                };
            }
            "--verify" => {
                take(&mut given, &a.cmd, "--verify", false)?;
                a.verify = true;
            }
            "--target" => {
                take(&mut given, &a.cmd, "--target", true)?;
                a.triple = Some(separate_value(&mut it, "--target")?);
            }
            _ if s.starts_with("--target=") => {
                take(&mut given, &a.cmd, "--target", true)?;
                a.triple = Some(s["--target=".len()..].to_string());
            }
            "-j" => {
                take(&mut given, &a.cmd, "-j", true)?;
                a.threads = number_value(&mut it, "-j")?;
            }
            "-n" => {
                take(&mut given, &a.cmd, "-n", true)?;
                a.iters = number_value(&mut it, "-n")?;
            }
            "--big" => {
                take(&mut given, &a.cmd, "--big", true)?;
                a.big = true;
            }
            _ if s.len() > 1 && s.starts_with('-') => return Err(format!("unknown option `{s}`")),
            _ if a.input.is_none() => a.input = Some(s),
            _ if a.cmd == "gen" && a.count.is_none() => {
                a.count = Some(s.parse().map_err(|_| format!("the count `{s}` is not a number"))?);
            }
            _ => return Err(format!("unexpected argument `{s}`")),
        }
    }
    if a.iters == 0 {
        return Err("-n needs at least 1 iteration".into());
    }
    Ok(a)
}

fn load(path: &str) -> Result<forge::ir::Module, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    forge::ir::parse::parse_module(&src).map_err(|e| format!("{path}:{e}"))
}

fn options(a: &Args) -> CompileOptions {
    let mut o = CompileOptions { opt_level: a.opt, verify: a.verify, threads: a.threads, ..Default::default() };
    if let Some(t) = &a.triple {
        o.triple = t.clone();
    }
    o
}

fn toolchain_objdump(target_libdir: &Path) -> Option<PathBuf> {
    let tool = target_libdir.parent()?.join("bin").join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX));
    tool.is_file().then_some(tool)
}

fn objdump() -> Option<PathBuf> {
    if let Ok(out) = Command::new("rustc").args(["--print", "target-libdir"]).output()
        && out.status.success()
        && let Some(tool) = toolchain_objdump(Path::new(String::from_utf8_lossy(&out.stdout).trim()))
    {
        return Some(tool);
    }
    Command::new("llvm-objdump").arg("--version").output().ok().filter(|o| o.status.success()).map(|_| "llvm-objdump".into())
}

fn run(a: Args) -> Result<(), String> {
    match a.cmd.as_str() {
        "compile" => {
            let input = a.input.clone().ok_or("missing input")?;
            let out = a.output.clone().unwrap_or_else(|| format!("{}.o", input.strip_suffix(".fir").unwrap_or(&input)));
            let obj = forge::compile_module(load(&input)?, &options(&a)).map_err(|e| e.to_string())?;
            write_output(&out, &obj)
        }
        "disasm" => {
            let input = a.input.clone().ok_or("missing input")?;
            let obj = forge::compile_module(load(&input)?, &options(&a)).map_err(|e| e.to_string())?;
            let od = objdump().ok_or("llvm-objdump not found")?;
            // Fresh private temp dir avoids symlink squatting in shared `/tmp`.
            let dir = private_tmp::PrivateDir::new("disasm").map_err(|e| e.to_string())?;
            dir.create_file("out.o").and_then(|mut f| std::io::Write::write_all(&mut f, &obj)).map_err(|e| e.to_string())?;
            let result = Command::new(od).args(["-d", "-r", "--no-show-raw-insn"]).arg(dir.path().join("out.o")).output();
            drop(dir);
            let o = result.map_err(|e| e.to_string())?;
            if !o.status.success() {
                return Err(String::from_utf8_lossy(&o.stderr).into_owned());
            }
            print!("{}", String::from_utf8_lossy(&o.stdout));
            Ok(())
        }
        "opt" => {
            let mut m = load(&a.input.clone().ok_or("missing input")?)?;
            forge::optimize_module(&mut m, a.opt);
            print!("{}", forge::ir::print::module_to_string(&m));
            Ok(())
        }
        "bench" => bench(load(&a.input.clone().ok_or("missing input")?)?, &a),
        "gen" => {
            let out = a.input.clone().ok_or("missing output path")?;
            let n = a.count.unwrap_or(1000);
            let text = if a.big { gen_big(n) } else { gen_module(n) };
            write_output(&out, text.as_bytes())
        }
        _ => Err(format!("unknown command {}", a.cmd)),
    }
}

fn write_output(path: &str, bytes: &[u8]) -> Result<(), String> {
    if path != "-" {
        return std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"));
    }
    let mut stdout = std::io::stdout().lock();
    std::io::Write::write_all(&mut stdout, bytes)
        .and_then(|()| std::io::Write::flush(&mut stdout))
        .map_err(|e| format!("cannot write to stdout: {e}"))
}

#[cfg(windows)]
fn thread_cpu_secs() -> f64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn GetThreadTimes(thread: *mut std::ffi::c_void, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = (0, 0, 0, 0);
    unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    (kernel + user) as f64 * 1e-7
}

#[cfg(unix)]
fn thread_cpu_secs() -> f64 {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clk: u32, ts: *mut Timespec) -> i32;
    }
    #[cfg(target_os = "macos")]
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_THREAD_CPUTIME_ID: u32 = 3;
    let mut ts = Timespec { sec: 0, nsec: 0 };
    unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.sec as f64 + ts.nsec as f64 * 1e-9
}

fn bench(m: forge::ir::Module, a: &Args) -> Result<(), String> {
    let opts = options(a);
    let isa = forge::lookup_isa(&opts.triple).map_err(|e| e.to_string())?;
    let mut m2 = m.clone();
    let t0 = Instant::now();
    forge::optimize_module(&mut m2, opts.opt_level);
    let opt_time = t0.elapsed();
    let (mut best, mut best_cpu, mut stats) = (f64::MAX, f64::MAX, None);
    for _ in 0..a.iters.max(1) {
        let (t, c0) = (Instant::now(), thread_cpu_secs());
        let (funcs, st) = forge::compile_functions(&*isa, &m2, opts.threads).map_err(|e| e.to_string())?;
        best = best.min(t.elapsed().as_secs_f64());
        best_cpu = best_cpu.min(thread_cpu_secs() - c0);
        std::hint::black_box(&funcs);
        stats = Some(st);
    }
    let st = stats.unwrap();
    let t = Instant::now();
    let (funcs, _) = forge::compile_functions(&*isa, &m2, opts.threads).map_err(|e| e.to_string())?;
    let obj = forge::codegen_object(&*isa, &m2, &funcs);
    let obj_time = t.elapsed().as_secs_f64() - best;
    println!("{} functions, {} IR insts -> {} machine insts, {} code bytes", st.functions, st.ir_insts, st.machine_insts, st.code_bytes_or(&funcs));
    println!("optimizer ({:?}): {:.2} ms", opts.opt_level, opt_time.as_secs_f64() * 1e3);
    println!("codegen (isel+regalloc+emit, {} thread(s)): {:.2} ms = {:.2} M IR insts/s", st.threads_used, best * 1e3, st.ir_insts as f64 / best / 1e6);
    if st.threads_used == 1 {
        println!("codegen thread CPU time: {:.2} ms = {:.2} M IR insts/s per thread", best_cpu * 1e3, st.ir_insts as f64 / best_cpu / 1e6);
    }
    println!("object writing: ~{:.2} ms ({} bytes)", obj_time.max(0.0) * 1e3, obj.len());
    Ok(())
}

fn gen_module(n: usize) -> String {
    let mut s = String::from("decl @ext(i64, i64) -> i64 import\n");
    for k in 0..n {
        s.push_str(&format!(
            r#"func @f{k}(i64, i64, i64) -> i64 export {{
  ss0 = slot 64 align 8
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = iconst.i64 {c1}
  jump block1(v3, v0)
block1(v5: i64, v6: i64):
  v7 = imul v6, v4
  v8 = iadd v7, v1
  v9 = ushr v8, v4
  v10 = bxor v8, v9
  v11 = iconst.i64 7
  v12 = band v5, v11
  v13 = ishl v12, v11
  v14 = stack_addr ss0
  v15 = iadd v14, v13
  store v10, v14+8
  v16 = load.i64 v14+8
  v17 = iadd v16, v5
  v18 = iconst.i64 1
  v19 = iadd v5, v18
  v20 = icmp ult v19, v2
  brif v20, block1(v19, v17), block2
block2:
  v21 = icmp eq v17, v3
  brif v21, block3, block4
block3:
  v22 = call @ext(v17, v1)
  v23 = iadd v22, v0
  return v23
block4:
  v24 = sdiv v17, v4
  v25 = select v21, v24, v6
  v26 = smax v25, v1
  return v26
}}
"#,
            c1 = 3 + k % 7
        ));
    }
    s
}

fn gen_big(n: usize) -> String {
    let mut s = String::from("decl @ext(i64, i64) -> i64 import\nfunc @big(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n");
    let mut vals: Vec<String> = vec!["a".into(), "b".into()];
    let (mut blk, mut x) = (0, 12345u64);
    let mut rnd = |m: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % m as u64) as usize
    };
    for k in 0..n {
        let p = vals[vals.len() - 1 - rnd(vals.len().min(40))].clone();
        let q = vals[vals.len() - 1 - rnd(vals.len().min(200))].clone();
        let (bt, be, bj) = (blk + 1, blk + 2, blk + 3);
        blk += 3;
        let else_op = if k % 8 == 0 { format!("call @ext(x{k}, {p})") } else { format!("isub x{k}, {q}") };
        s += &format!(
            "  c{k} = iconst.i64 {}\n  m{k} = imul {p}, c{k}\n  x{k} = bxor m{k}, {q}\n  t{k} = icmp ult x{k}, {p}\n  brif t{k}, block{bt}, block{be}\n\
             block{bt}:\n  y{k} = iadd x{k}, {q}\n  jump block{bj}(y{k})\n\
             block{be}:\n  z{k} = {else_op}\n  jump block{bj}(z{k})\nblock{bj}(w{k}: i64):\n",
            k % 97 + 3
        );
        vals.push(format!("x{k}"));
        vals.push(format!("w{k}"));
    }
    let mut acc = "a".to_string();
    for k in (0..n).step_by((n / 50).max(1)) {
        s += &format!("  r{k} = iadd {acc}, w{k}\n");
        acc = format!("r{k}");
    }
    s += &format!("  return {acc}\n}}\n");
    s
}

fn rustc_like(arg: &str) -> bool {
    let name = Path::new(arg).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) {
        name.eq_ignore_ascii_case("rustc.exe") || name.eq_ignore_ascii_case("clippy-driver.exe")
    } else {
        matches!(name, "rustc" | "clippy-driver")
    }
}

fn wrapped_invocation(argv: &[String]) -> bool {
    argv.first().is_some_and(|arg| rustc_like(arg)) || wrapper::is_wrapper_invocation(argv)
}

fn child_exit_code(code: i32) -> ExitCode {
    #[cfg(windows)]
    {
        use std::os::windows::process::ExitCodeExt;
        // Preserve full 32-bit DWORD/NTSTATUS exit codes for Cargo.
        ExitCode::from_raw(code as u32)
    }
    #[cfg(not(windows))]
    {
        ExitCode::from(code.clamp(0, 255) as u8)
    }
}

fn split_leading_toolchain(argv: &[String]) -> Option<(&str, &str, &[String])> {
    let (first, rest) = argv.split_first()?;
    let name = first.strip_prefix('+').filter(|t| !t.is_empty())?;
    Some((first.as_str(), name, rest))
}

fn dist_or_cross_args(argv: &[String]) -> Option<(&str, Vec<String>)> {
    match argv {
        [cmd, rest @ ..] if matches!(cmd.as_str(), "dist" | "cross") => Some((cmd.as_str(), rest.to_vec())),
        _ => {
            let (tc, _, rest) = split_leading_toolchain(argv)?;
            let (cmd, tail) = rest.split_first()?;
            if !matches!(cmd.as_str(), "dist" | "cross") {
                return None;
            }
            let mut args = Vec::with_capacity(tail.len() + 1);
            args.push(tc.to_string());
            args.extend(tail.iter().cloned());
            Some((cmd.as_str(), args))
        }
    }
}

const FORGE_COMMANDS: &[&str] = &[
    "store", "worktree", "du", "dist", "cross", "setup", "doctor", "self-update", "audit", "unused", "outdated", "size",
    "bloat", "timings", "watch", "docker",
];

/// Cargo runs `RUSTDOC` with flags or `@argfile`, whereas `RUSTC_WRAPPER` starts with the compiler path.
fn starts_rustdoc(first: &std::ffi::OsStr) -> bool {
    matches!(first.as_encoded_bytes().first(), Some(b'-' | b'@'))
}

/// Matches Cargo-style `[+TOOLCHAIN] -V/--version [-v/--verbose]` requests; returns `Some(verbose)`.
fn version_request(argv: &[String]) -> Option<bool> {
    let flags = match argv {
        [tc, rest @ ..] if tc.len() > 1 && tc.starts_with('+') => rest,
        _ => argv,
    };
    let (mut version, mut verbose) = (false, false);
    for flag in flags {
        match flag.as_str() {
            "--version" => version = true,
            "--verbose" => verbose = true,
            short if short.len() > 1 && short.starts_with('-') && short[1..].bytes().all(|b| matches!(b, b'v' | b'V')) => {
                version |= short.contains('V');
                verbose |= short.contains('v');
            }
            _ => return None,
        }
    }
    version.then_some(verbose)
}

fn version(argv: &[String], verbose: bool) -> ExitCode {
    let info = self_update::BuildInfo::current();
    println!("{}", if verbose { info.describe() } else { info.headline() });
    if let Some(cargo) = front::cargo_version(argv) {
        println!("{cargo}");
    }
    ExitCode::SUCCESS
}

fn help_for_forge_command(argv: &[String]) -> Option<Vec<String>> {
    let rest = split_leading_toolchain(argv).map_or(argv, |(_, _, rest)| rest);
    match rest {
        [help, cmd] if help == "help" && FORGE_COMMANDS.contains(&cmd.as_str()) => Some(vec![cmd.clone(), "--help".into()]),
        _ => None,
    }
}

fn main() -> ExitCode {
    #[cfg(unix)]
    unsafe {
        // SAFETY: the disposition of SIGPIPE is set once, before any thread runs.
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let mut args = std::env::args_os();
    let argv0 = args.next();
    #[cfg(unix)]
    if let Some(status) = argv0.as_deref().and_then(|name| native_cache::run(name, &mut args)) {
        return ExitCode::from(status);
    }
    let mut args = args.peekable();
    if let Some(rustdoc) = std::env::var_os("__FORGE_RUSTDOC")
        && args.peek().is_some_and(|arg| starts_rustdoc(arg))
    {
        return child_exit_code(wrapper::run_rustdoc(&rustdoc, args.collect()));
    }
    let valid_name = argv0.as_deref().is_none_or(|name| name.to_str().is_some());
    let Some(argv) = valid_name.then(|| args.map(|arg| arg.into_string().ok()).collect::<Option<Vec<String>>>()).flatten() else {
        // Non-UTF-8 arguments fall back directly to rustc (wrapper mode) or cargo.
        let mut args = std::env::args_os().skip(1);
        let compiler = if std::env::var_os("__FORGE_WRAPPER").is_some() { args.next() } else { None };
        let status = Command::new(compiler.as_deref().unwrap_or(std::ffi::OsStr::new("cargo"))).args(args).status();
        return child_exit_code(status.ok().and_then(|s| s.code()).unwrap_or(1));
    };
    if std::env::var_os("__FORGE_WRAPPER").is_some() && wrapped_invocation(&argv) {
        return child_exit_code(wrapper::run(&argv));
    }
    let argv = help_for_forge_command(&argv).unwrap_or(argv);
    if let Some((cmd, args)) = dist_or_cross_args(&argv) {
        return child_exit_code(match cmd {
            "dist" => dist::dist_cmd(&args),
            "cross" => dist::cross_cmd(&args),
            _ => unreachable!(),
        });
    }
    if !front::from_plugin()
        && let Some(verbose) = version_request(&argv)
    {
        return version(&argv, verbose);
    }
    if argv.is_empty() {
        return usage();
    }
    let (tc_arg, tc_name, rest) = match split_leading_toolchain(&argv) {
        Some((raw, name, rest)) => (Some(raw), Some(name), rest),
        None => (None, None, argv.as_slice()),
    };
    match rest.first().map(String::as_str) {
        None => return child_exit_code(front::cargo(&argv)),
        Some("-h" | "--help") if tc_name.is_none() || rest.len() == 1 => return help(),
        Some("help") if rest.len() == 1 => return help(),
        Some("compile" | "disasm" | "opt" | "gen") if tc_name.is_none() => {}
        Some("bench") if tc_name.is_none() && argv.iter().skip(1).take_while(|a| *a != "--").any(|a| a.ends_with(".fir")) => {}
        Some("store") => return child_exit_code(front::store_cmd(&rest[1..])),
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        Some("cache") if rest.get(1).is_some_and(|s| s == "doctor") => return child_exit_code(cache_disk::cmd(&rest[1..])),
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        Some("cache") if rest.get(1).is_some_and(|s| s == "doctor") => {
            eprintln!("forge: `forge cache doctor` is only available on Linux and macOS");
            return ExitCode::FAILURE;
        }
        #[cfg(unix)]
        Some("worktree") => return child_exit_code(worktree::cmd(&rest[1..])),
        #[cfg(not(unix))]
        Some("worktree") => {
            eprintln!("forge: `forge worktree seed` is only available on Unix");
            return ExitCode::FAILURE;
        }
        Some("du") => return child_exit_code(front::du_cmd(&rest[1..])),
        Some("doctor") => {
            let code = doctor::run_with_toolchain(tc_name, &rest[1..]);
            if rest[1..].is_empty() {
                noop_seal::print_doctor_shadow_status(&store::forge_home());
            }
            return child_exit_code(code);
        }
        Some("audit") => return child_exit_code(audit::run(&rest[1..])),
        Some("unused") => return child_exit_code(deps::unused_cmd(&rest[1..])),
        Some("outdated") => return child_exit_code(deps::outdated_cmd(&rest[1..])),
        Some("docker") => return child_exit_code(docker::cmd_with_toolchain(tc_name, &rest[1..])),
        Some("self-update") => return child_exit_code(self_update::cmd(&rest[1..])),
        Some("--forge-version") if tc_name.is_none() || rest.len() == 1 => {
            println!("{}", self_update::BuildInfo::current().describe());
            return ExitCode::SUCCESS;
        }
        Some("setup") => return child_exit_code(front::setup_cmd_with_toolchain(tc_name, &rest[1..])),
        Some("size" | "bloat") => return child_exit_code(size::cmd_with_toolchain(tc_arg, &rest[1..])),
        Some("timings") => {
            let args: Vec<String> = match tc_arg {
                Some(tc) => std::iter::once(tc.to_string()).chain(rest[1..].iter().cloned()).collect(),
                None => rest[1..].to_vec(),
            };
            return child_exit_code(timings::cmd(&args));
        }
        Some("watch") => return child_exit_code(watch::cmd_with_toolchain(tc_name, &rest[1..])),
        Some(_) if test_runner::wanted(&argv) => return child_exit_code(test_runner::run(&argv)),
        Some(_) => return child_exit_code(front::cargo(&argv)),
    }
    let cmd = argv[0].clone();
    let a = match parse_args(argv.into_iter()) {
        Ok(a) => a,
        Err(why) => return ir_tool_usage(&cmd, &why),
    };
    match run(a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("forge: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_s(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn ir_parse_edge_cases_and_compile_name() {
        let parse = |items: &[&str]| parse_args(items.iter().map(|s| s.to_string()));
        let bad: &[(&[&str], &str)] = &[
            (&["compile", "in.fir", "-o", "--verify"], "-o needs a value, not `--verify`"),
            (&["compile", "in.fir", "--target"], "--target needs a value"),
            (&["bench", "in.fir", "-j", "two"], "-j needs a number, not `two`"),
            (&["bench", "x.fir", "-n", "0"], "-n needs at least 1 iteration"),
            (&["gen", "--help"], "unknown option `--help`"),
        ];
        for (argv, expect) in bad {
            assert_eq!(parse(argv).err().as_deref(), Some(*expect), "{argv:?}");
        }
        let a = parse(&["compile", "in.fir", "-o", "-", "--target", "x86_64-unknown-linux-gnu", "-j", "2"]).unwrap();
        assert_eq!((a.output.as_deref(), a.triple.as_deref(), a.threads), (Some("-"), Some("x86_64-unknown-linux-gnu"), 2));

        let dir = store::test_dir("compile-output-name");
        let input = dir.join("demo.fir.fir");
        std::fs::write(&input, "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();
        run(parse(&["compile", input.to_str().unwrap()]).unwrap()).unwrap();
        assert!(dir.join("demo.fir.o").is_file() && !dir.join("demo.o").exists());
        std::fs::remove_dir_all(dir).unwrap();

        let m = forge::ir::parse::parse_module("func @f(i64) -> i64 export {\nblock0(v0: i64):\n  return v0\n}\n").unwrap();
        assert!(bench(m, &parse(&["bench", "f.fir", "--target", "bogus-tgt"]).unwrap()).unwrap_err().contains("unsupported architecture"));
    }

    #[test]
    fn objdump_wrapper_and_rustdoc() {
        let root = store::test_dir("toolchain-objdump");
        let (libdir, bin) = (root.join("lib/rustlib/t/lib"), root.join("lib/rustlib/t/bin"));
        std::fs::create_dir_all(&libdir).unwrap();
        assert_eq!(toolchain_objdump(&libdir), None);
        std::fs::create_dir_all(&bin).unwrap();
        let tool = bin.join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&tool, b"").unwrap();
        assert_eq!(toolchain_objdump(&libdir), Some(tool));
        std::fs::remove_dir_all(root).unwrap();

        let exe = std::env::consts::EXE_SUFFIX;
        let rustc = format!("/tc/bin/rustc{exe}");
        assert!(rustc_like(&format!("bin/rustc{exe}")) && !rustc_like("bin/rustc.exe.bak"));
        assert_eq!((rustc_like("bin/Rustc.EXE"), rustc_like("bin/CLIPPY-driver.Exe")), (cfg!(windows), cfg!(windows)));
        for (argv, expect) in [
            (vec_s(&[&rustc, "--crate-name", "x"]), true),
            (vec_s(&["clippy-driver", &rustc, "--crate-name", "x"]), true),
            (vec_s(&["/w/wrap", &rustc, "--crate-name", "x"]), true),
            (vec_s(&["/w/wrap", &rustc, "@args"]), true),
            (vec_s(&["build", "--release"]), false),
            (vec_s(&[]), false),
            (vec_s(&["/w/wrap", &rustc]), false),
            (vec_s(&["/w/wrap", &rustc, "src/lib.rs"]), false),
        ] {
            assert_eq!(wrapped_invocation(&argv), expect, "{argv:?}");
        }
        for (arg, expect) in [("--test", true), ("-vV", true), ("@/tmp/a", true), ("rustc", false), ("build", false), ("+nightly", false), ("", false)] {
            assert_eq!(starts_rustdoc(arg.as_ref()), expect, "{arg}");
        }
    }

    #[test]
    fn toolchain_version_and_command_routing() {
        let doc = vec_s(&["+nightly-2026-11-13", "doctor", "--help"]);
        assert_eq!(split_leading_toolchain(&doc), Some(("+nightly-2026-11-13", "nightly-2026-11-13", &doc[1..])));
        for none in [&[][..], &["+"], &["+", "doctor"], &["--", "+nightly", "build"], &["doctor"]] {
            assert_eq!(split_leading_toolchain(&vec_s(none)), None, "{none:?}");
        }
        assert_eq!(dist_or_cross_args(&vec_s(&["+nightly", "dist", "--dry-run"])), Some(("dist", vec_s(&["+nightly", "--dry-run"]))));
        assert_eq!(dist_or_cross_args(&vec_s(&["+1.100.1", "cross", "linux-x64", "check"])), Some(("cross", vec_s(&["+1.100.1", "linux-x64", "check"]))));
        assert_eq!(dist_or_cross_args(&vec_s(&["dist", "--json"])), Some(("dist", vec_s(&["--json"]))));
        assert_eq!((dist_or_cross_args(&vec_s(&["+nightly", "build"])), dist_or_cross_args(&vec_s(&["+", "dist"]))), (None, None));
        assert_eq!(help_for_forge_command(&vec_s(&["+nightly", "help", "doctor"])), Some(vec_s(&["doctor", "--help"])));
        assert_eq!(help_for_forge_command(&vec_s(&["help", "doctor"])), Some(vec_s(&["doctor", "--help"])));
        assert_eq!((help_for_forge_command(&vec_s(&["+nightly", "help", "build"])), help_for_forge_command(&vec_s(&["+", "help", "doctor"]))), (None, None));
        let ver_cases: &[(&[&str], Option<bool>)] = &[
            (&["--version"], Some(false)), (&["+nightly", "-V"], Some(false)), (&["-vV"], Some(true)),
            (&["--verbose", "-V"], Some(true)), (&["+nightly", "-vvV"], Some(true)), (&[], None),
            (&["-v"], None), (&["+", "-V"], None), (&["-V", "build"], None), (&["-qV"], None), (&["--forge-version"], None),
        ];
        for (argv, expect) in ver_cases {
            assert_eq!(version_request(&vec_s(argv)), *expect, "{argv:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn child_status_preserves_the_windows_exit_code() {
        use std::os::windows::process::ExitCodeExt;
        for raw in [0, 101, 256, 0xc000_0005, 0xc000_0409] {
            assert_eq!(child_exit_code(raw as i32), ExitCode::from_raw(raw));
        }
    }
}
