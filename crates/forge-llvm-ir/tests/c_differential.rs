//! Differential tests on real C programs: each one is compiled to LLVM IR by
//! the local `clang`, lowered and compiled by Forge at every optimization
//! level, linked and run, and must behave like the program `clang -O2`
//! builds (same output, same exit code).
//!
//! On macOS every program also runs as x86-64 when Rosetta is installed.

#![cfg(unix)]

mod x86_model;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use forge::ir::{InstData, IntCC, Type};
use forge::{CompileOptions, OptLevel};
use forge_llvm_ir::{LowerError, LowerOptions, Lowered, ReasonKind, lower_module, parse_module};

const LEVELS: [OptLevel; 4] = [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3];

/// Options of both compilers. Floating-point contraction is off because the
/// two sides may fuse different operations.
const CFLAGS: &[&str] = &["-std=gnu11", "-O2", "-w", "-fno-common", "-ffp-contract=off", "-pthread"];

struct Env {
    dir: PathBuf,
    /// `clang` arguments selecting each architecture this machine can run.
    targets: Vec<(&'static str, Vec<&'static str>)>,
}

impl Drop for Env {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// `None` when there is no `clang` (the test is then skipped).
fn env(tag: &str) -> Option<Env> {
    if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("skipping {tag}: `clang` not found in PATH");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("forge-llvm-ir-{tag}-{}", std::process::id()));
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

fn source(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c").join(name)
}

fn clang(target: &[&str], args: &[&str]) {
    let out = Command::new("clang").args(target).args(CFLAGS).args(args).output().unwrap();
    assert!(out.status.success(), "clang {args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

/// What a program needs besides its own objects: a source for `clang`.
fn runtime() -> Option<PathBuf> {
    (!cfg!(target_os = "macos")).then(|| source("muloti4.c"))
}

fn link(target: &[&str], objects: &[&str], exe: &str) {
    let out = Command::new("clang").args(target).args(objects).args(runtime()).args(["-o", exe, "-pthread", "-lm"]).output().unwrap();
    assert!(out.status.success(), "link {objects:?}: {}", String::from_utf8_lossy(&out.stderr));
}

fn lower(ll: &str) -> Result<Lowered, LowerError> {
    lower_as(ll, &LowerOptions::default())
}

fn lower_as(ll: &str, options: &LowerOptions) -> Result<Lowered, LowerError> {
    let src = std::fs::read_to_string(ll).unwrap();
    let module = parse_module(&src).unwrap_or_else(|e| panic!("{ll}: {e}"));
    lower_module(&module, options)
}

/// Compiles the LLVM IR file `ll` to the object `obj`.
fn forge_compile(ll: &str, obj: &str, opt_level: OptLevel) {
    forge_compile_as(ll, obj, opt_level, &LowerOptions::default());
}

fn forge_compile_as(ll: &str, obj: &str, opt_level: OptLevel, options: &LowerOptions) {
    let lowered = lower_as(ll, options).unwrap_or_else(|e| panic!("{ll}: {e}"));
    forge::ir::verify::verify_module(&lowered.module).unwrap_or_else(|e| panic!("{ll}: {e}"));
    let opts = CompileOptions { triple: lowered.triple, opt_level, verify: true, ..CompileOptions::default() };
    let bytes = forge::compile_module(lowered.module, &opts).unwrap_or_else(|e| panic!("{ll} at {opt_level:?}: {e}"));
    std::fs::write(obj, bytes).unwrap();
}

fn run(exe: &str) -> Output {
    Command::new(exe).output().unwrap_or_else(|e| panic!("{exe}: {e}"))
}

fn assert_same(what: &str, want: &Output, got: &Output) {
    let (w, g) = (String::from_utf8_lossy(&want.stdout), String::from_utf8_lossy(&got.stdout));
    for (i, (a, b)) in w.lines().zip(g.lines()).enumerate() {
        assert_eq!(a, b, "{what}: line {} (clang left, forge right)", i + 1);
    }
    assert_eq!(w.len(), g.len(), "{what}: output length\n{g}");
    assert_eq!(want.status, got.status, "{what}: exit status");
}

fn check_program(name: &str, flags: &[&str]) {
    if let Some(env) = env(name) {
        check_in(&env, name, flags);
    }
}

fn check_in(env: &Env, name: &str, flags: &[&str]) {
    let src = source(&format!("{name}.c"));
    let src = src.to_str().unwrap();
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        let (reference, ll) = (path("ref"), path("in.ll"));
        const EMIT: &[&str] = &["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm"];
        let runtime = runtime();
        let runtime: Vec<&str> = runtime.iter().map(|p| p.to_str().unwrap()).collect();
        clang(target, &[flags, &[src], &runtime, &["-lm", "-o", &reference]].concat());
        clang(target, &[flags, EMIT, &[src, "-o", &ll]].concat());
        let want = run(&reference);
        assert!(want.status.code().is_some() && !want.stdout.is_empty(), "{name}: the clang build crashed: {want:?}");
        for opt in LEVELS {
            let (obj, exe) = (path("out.o"), path("out"));
            forge_compile(&ll, &obj, opt);
            link(target, &[&obj], &exe);
            assert_same(&format!("{name} {arch} {opt:?}"), &want, &run(&exe));
        }
    }
}

macro_rules! programs {
    ($($name:ident $flags:expr;)*) => {
        $(#[test]
        fn $name() {
            check_program(stringify!($name), &$flags);
        })*
    };
}

programs! {
    structs [];
    fnptr [];
    varargs [];
    atomics [];
    control [];
    globals [];
    fortify ["-D_FORTIFY_SOURCE=2"];
    stack_clash ["-fstack-clash-protection"];
    vectors [];
    ints [];
    floats [];
    programs [];
    loops [];
}

/// The loops of `loops.c` that have vector code, by their names: see there.
#[test]
fn c_loops_are_vectorized() {
    let Some(env) = env("vectorized") else { return };
    let src = source("loops.c");
    for (arch, target) in &env.targets {
        let ll = env.dir.join(format!("{arch}.ll")).to_str().unwrap().to_string();
        clang(target, &[CFLAGS, &["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", src.to_str().unwrap(), "-o", &ll]].concat());
        for opt in [OptLevel::O2, OptLevel::O3] {
            let Lowered { module: mut m, triple, .. } = lower(&ll).unwrap();
            forge_opt::optimize_module_hooked_for_target(&mut m, opt, None, &triple, forge_opt::InlinePolicy::Default);
            let mut seen = 0;
            for (id, f) in m.defined_funcs() {
                let name = m.decls.func(id).name.trim_start_matches('_');
                let insts = || f.layout_insts().map(|(_, i)| f.inst(i));
                let vector = insts().any(|d| matches!(d, InstData::Load { ty: Type::V128, .. } | InstData::VBinary { .. } | InstData::Vconst { .. }));
                // The ends of two ranges of addresses are compared with `ule`.
                let overlap_tests = insts().filter(|d| matches!(d, InstData::Icmp { cc: IntCC::Ule, .. })).count();
                let what = || format!("{arch} {opt:?} {name}\n{f}");
                match name.split('_').next().unwrap() {
                    "v" => assert!(vector, "no vector code: {}", what()),
                    "a" => assert!(vector || *arch == "x86_64", "no vector code: {}", what()),
                    "r" => assert!(vector && overlap_tests == 0, "restrict: {}", what()),
                    "s" => assert!(!vector, "a recurrence has vector code: {}", what()),
                    _ => continue,
                }
                seen += 1;
            }
            assert!(seen > 45, "{seen} loops");
        }
    }
}

/// Arguments and results of every ABI class cross the boundary between code
/// compiled by Forge and by `clang`, in both directions.
#[test]
fn calls_between_forge_and_clang_objects() {
    let Some(env) = env("abi") else { return };
    check_calls(&env, "abi", &[]);
}

/// Structures of floating-point members or vectors on the stack, where Clang
/// writes `alignstack`: for Linux, and for macOS with `-mabi=aapcs`.
#[test]
fn hfas_between_forge_and_clang_objects() {
    let Some(mut env) = env("hfa") else { return };
    env.targets.retain(|(arch, _)| *arch != "x86_64");
    if cfg!(target_os = "linux") {
        check_calls(&env, "hfa", &["-DNO_PACKED"]);
        check_packed_structures(&env);
    } else {
        check_calls(&env, "hfa", &[]);
        // Apple Clang 21 crashes on every va_arg with this flag.
        check_calls(&env, "hfa", &["-mabi=aapcs", "-DNO_VA_ARG"]);
        // As `forge cc` lowers it, beside any Clang that optimizes.
        let optimized = LowerOptions { optimized_clang: true, ..LowerOptions::default() };
        for level in ["-O1", "-O2", "-Oz"] {
            check_calls_as(&env, "hfa", &["-mabi=aapcs", "-DNO_VA_ARG", "-DONE_MEMBER", level], &optimized);
        }
    }
}

/// The same with AVX, where 256-bit vectors travel in registers.
#[test]
fn calls_with_avx() {
    let Some(mut env) = env("abi-avx") else { return };
    if runs_x86(&env, "avx2") {
        env.targets.retain(|(arch, _)| *arch == "x86_64");
        check_calls(&env, "abi", &["-mavx2"]);
    }
}

/// The same with AVX-512, where 512-bit vectors do.
#[test]
fn calls_with_avx512() {
    let Some(env) = env("abi-avx512") else { return };
    if runs_avx512(&["-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq"]) {
        check_calls(&env, "abi", &["-mavx512f"]);
        check_calls(&env, "abi", &["-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq"]);
    }
}

fn check_calls(env: &Env, name: &str, flags: &[&str]) {
    check_calls_as(env, name, flags, &LowerOptions::default());
}

fn check_calls_as(env: &Env, name: &str, flags: &[&str], options: &LowerOptions) {
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        for side in ["caller", "callee"] {
            let src = source(&format!("{name}_{side}.c"));
            let src = src.to_str().unwrap();
            clang(target, &[flags, &["-c", src, "-o", &path(&format!("{side}-clang.o"))]].concat());
            clang(target, &[flags, &["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", src, "-o", &path(&format!("{side}.ll"))]].concat());
        }
        let build = |caller: &str, callee: &str| {
            let exe = path(&format!("{caller}-{callee}"));
            link(target, &[&path(&format!("caller-{caller}.o")), &path(&format!("callee-{callee}.o"))], &exe);
            run(&exe)
        };
        let want = build("clang", "clang");
        assert!(want.status.success(), "{want:?}");
        for opt in LEVELS {
            for side in ["caller", "callee"] {
                forge_compile_as(&path(&format!("{side}.ll")), &path(&format!("{side}-forge.o")), opt, options);
            }
            for (caller, callee) in [("forge", "clang"), ("clang", "forge"), ("forge", "forge")] {
                assert_same(&format!("{arch} {opt:?}: {caller} calls {callee}"), &want, &build(caller, callee));
            }
        }
    }
}

/// `ir` as rustc writes it for arm64 Linux, where Clang starts a packed
/// structure of 128-bit vectors at a multiple of 8 bytes and rustc, without
/// this attribute, at a multiple of 16. It moves nothing else there.
fn as_rustc(ir: &str) -> String {
    ir.replace(" alignstack(4)", "").replace(" alignstack(8)", "")
}

/// The packed structures of `hfa` on arm64 Linux. Forge has them where rustc
/// has, so each side agrees with the Clang that compiles [`as_rustc`], and not
/// with Clang as it is. `docs/cli.md` says so: if the second part of this fails,
/// the two agree now, and the page is wrong.
fn check_packed_structures(env: &Env) {
    let Some((_, target)) = env.targets.first() else { return };
    let path = |n: &str| env.dir.join(format!("packed-{n}")).to_str().unwrap().to_string();
    for side in ["caller", "callee"] {
        let src = source(&format!("hfa_{side}.c"));
        let src = src.to_str().unwrap();
        clang(target, &["-c", src, "-o", &path(&format!("{side}-clang.o"))]);
        clang(target, &["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", src, "-o", &path(&format!("{side}.ll"))]);
        let ir = std::fs::read_to_string(path(&format!("{side}.ll"))).unwrap();
        std::fs::write(path(&format!("{side}-rustc.ll")), as_rustc(&ir)).unwrap();
        clang(target, &["-c", &path(&format!("{side}-rustc.ll")), "-o", &path(&format!("{side}-rustc.o"))]);
    }
    let build = |caller: &str, callee: &str| {
        let exe = path(&format!("{caller}-{callee}"));
        link(target, &[&path(&format!("caller-{caller}.o")), &path(&format!("callee-{callee}.o"))], &exe);
        run(&exe)
    };
    let want = build("rustc", "rustc");
    assert!(want.status.success(), "{want:?}");
    assert_same("clang without the attribute", &build("clang", "clang"), &want);
    for opt in LEVELS {
        for side in ["caller", "callee"] {
            forge_compile(&path(&format!("{side}.ll")), &path(&format!("{side}-forge.o")), opt);
        }
        for (caller, callee) in [("forge", "rustc"), ("rustc", "forge"), ("forge", "forge")] {
            assert_same(&format!("packed {opt:?}: {caller} calls {callee}"), &want, &build(caller, callee));
        }
        for (caller, callee) in [("forge", "clang"), ("clang", "forge")] {
            let got = build(caller, callee);
            let (want, got) = (String::from_utf8_lossy(&want.stdout), String::from_utf8_lossy(&got.stdout));
            assert_eq!(want.lines().count(), got.lines().count());
            // The second of every three lines is about these structures.
            for (n, (want, got)) in want.lines().zip(got.lines()).enumerate() {
                assert_eq!(want != got, n % 3 == 1, "packed {opt:?}: {caller} calls {callee}, line {}: {want} and {got}", n + 1);
            }
        }
    }
}

/// Results of x86-64 that take three registers of a kind: those Blood has, and
/// what else fits. Only `fastcc` has the third one of floating-point numbers.
const THREE_REGISTERS: [&[&str]; 12] = [
    &["i64", "i64", "i64"],
    &["ptr", "i64", "i64"],
    &["i8", "i32", "i64"],
    &["i1", "i1", "i1"],
    &["i16", "ptr", "i8"],
    &["i64", "i128"],
    &["i128", "i64"],
    &["i64", "double", "i32", "double", "ptr"],
    &["float", "i64", "i64", "i64"],
    &["double", "double", "double"],
    &["float", "double", "float"],
    &["double", "i64", "double", "ptr", "double", "i8"],
];

/// The conventions of each of [`THREE_REGISTERS`] with its functions' names.
fn three_register_functions() -> impl Iterator<Item = (&'static str, String, &'static [&'static str])> {
    let all = THREE_REGISTERS.iter().enumerate();
    all.flat_map(|(n, &tys)| {
        let floats = tys.iter().filter(|t| matches!(**t, "float" | "double")).count();
        let ccs: &[&str] = if floats > 2 { &["fastcc"] } else { &["ccc", "fastcc", "win64cc"] };
        ccs.iter().map(move |&cc| (cc, format!("{cc}_{n}"), tys))
    })
}

/// The LLVM IR of a function `ret_*` for each of [`three_register_functions`],
/// or of what calls them: directly, through a pointer, from a function that
/// forwards the result, and where two results join. A narrow field is
/// truncated from a wider value, whose other bits its register keeps.
fn three_register_ir(callee: bool) -> String {
    let mut ir = String::from("declare i64 @mix(i64)\ndeclare void @report(i64)\n");
    for (cc, name, tys) in three_register_functions() {
        let st = format!("{{ {} }}", tys.join(", "));
        if callee {
            ir += &format!("define {cc} {st} @ret_{name}(i64 %x) {{\n  %k = call i64 @mix(i64 %x)\n");
            let mut from = "undef".to_string();
            for (i, ty) in tys.iter().enumerate() {
                ir += &format!("  %m{i} = mul i64 %k, {}\n", 2 * i + 3);
                ir += &match *ty {
                    "i64" => format!("  %v{i} = xor i64 %m{i}, %x\n"),
                    "ptr" => format!("  %v{i} = inttoptr i64 %m{i} to ptr\n"),
                    "i128" => format!("  %z{i} = zext i64 %m{i} to i128\n  %h{i} = shl i128 %z{i}, 37\n  %v{i} = xor i128 %h{i}, %z{i}\n"),
                    "double" | "float" => format!("  %b{i} = and i64 %m{i}, 65535\n  %v{i} = uitofp i64 %b{i} to {ty}\n"),
                    _ => format!("  %v{i} = trunc i64 %m{i} to {ty}\n"),
                };
                ir += &format!("  %s{i} = insertvalue {st} {from}, {ty} %v{i}, {i}\n");
                from = format!("%s{i}");
            }
            ir += &format!("  ret {st} {from}\n}}\n");
            continue;
        }
        let report = |r: &str| {
            let mut out = String::new();
            for (i, ty) in tys.iter().enumerate() {
                let v = format!("%{r}{i}");
                out += &format!("  {v} = extractvalue {st} %{r}, {i}\n");
                out += &match *ty {
                    "i64" => format!("  {v}.r = add i64 {v}, 0\n"),
                    "ptr" => format!("  {v}.r = ptrtoint ptr {v} to i64\n"),
                    "i128" => {
                        let high =
                            format!("  {v}.s = lshr i128 {v}, 64\n  {v}.h = trunc i128 {v}.s to i64\n  call void @report(i64 {v}.h)\n");
                        high + &format!("  {v}.r = trunc i128 {v} to i64\n")
                    }
                    "double" | "float" => format!("  {v}.r = fptoui {ty} {v} to i64\n"),
                    _ => format!("  {v}.r = zext {ty} {v} to i64\n"),
                };
                out += &format!("  call void @report(i64 {v}.r)\n");
            }
            out
        };
        let call = |to: &str, callee: &str, arg: &str| format!("  {to} = call {cc} {st} {callee}(i64 {arg})\n");
        let (ret, forward) = (format!("@ret_{name}"), format!("@forward_{name}"));
        ir += &format!("declare {cc} {st} {ret}(i64)\n@at_{name} = global ptr {ret}\n");
        ir += &format!("define {cc} {st} {forward}(i64 %x) noinline {{\n  %y = add i64 %x, 40\n");
        ir += &format!("  %r = tail call {cc} {st} {ret}(i64 %y)\n  ret {st} %r\n}}\n");
        ir += &format!("define void @use_{name}(i64 %x) {{\n{}{}", call("%a", &ret, "%x"), report("a"));
        ir += &format!("  %p = load volatile ptr, ptr @at_{name}\n  %y = add i64 %x, 20\n{}{}", call("%b", "%p", "%y"), report("b"));
        ir += &format!("{}{}", call("%c", &forward, "%x"), report("c"));
        ir += "  %odd = trunc i64 %x to i1\n  br i1 %odd, label %one, label %two\n";
        ir += &format!("one:\n{}  br label %both\n", call("%one.r", &ret, "%y"));
        ir += &format!("two:\n{}  br label %both\n", call("%two.r", &forward, "%y"));
        ir += &format!("both:\n  %d = phi {st} [ %one.r, %one ], [ %two.r, %two ]\n{}", report("d"));
        ir += "  call void @report(i64 %x)\n  ret void\n}\n";
    }
    if !callee {
        ir += "define void @use_all(i64 %x) {\n";
        for (_, name, _) in three_register_functions() {
            ir += &format!("  call void @use_{name}(i64 %x)\n");
        }
        ir += "  ret void\n}\n";
    }
    ir
}

/// The third register of an x86-64 result, which no C function uses, between
/// code compiled by Forge and by `clang`, in both directions.
#[test]
fn three_register_returns_between_forge_and_clang_objects() {
    let Some(env) = env("abi-three") else { return };
    check_ir_calls(&env, "x86_64", "", three_register_ir, 1500);
}

/// The LLVM IR of functions that take and return 256-bit vectors, with others
/// in between or eight of them (all the registers there are), or of what calls
/// them: directly, through a pointer and from a function that forwards the
/// result, while another such vector is alive.
fn wide_vector_ir(callee: bool, attrs: &str) -> String {
    let mut ir = format!("attributes #0 = {{ noinline nounwind {attrs} }}\ndeclare i64 @mix(i64) #0\ndeclare void @report(i64) #0\n");
    let mut users = String::new();
    for (n, ty) in ["<4 x i64>", "<32 x i8>", "<16 x i16>", "<8 x i32>", "<8 x float>", "<4 x double>"].into_iter().enumerate() {
        for cc in ["ccc", "fastcc"] {
            let (some, all) = (format!("@some_{cc}_{n}"), format!("@all_{cc}_{n}"));
            let eight = |value: &str| (0..8).map(|i| format!("{ty} {value}{i}")).collect::<Vec<_>>().join(", ");
            if callee {
                ir += &format!("define {cc} {ty} {some}({ty} %a, i64 %x, {ty} %b, <2 x i64> %c, double %d) #0 {{\n");
                ir +=
                    &format!("  %ai = bitcast {ty} %a to <4 x i64>\n  %bi = bitcast {ty} %b to <4 x i64>\n  %s = sub <4 x i64> %ai, %bi\n");
                ir += "  %cw = shufflevector <2 x i64> %c, <2 x i64> poison, <4 x i32> <i32 0, i32 1, i32 1, i32 0>\n  %t = xor <4 x i64> %s, %cw\n";
                ir += "  %di = fptoui double %d to i64\n  %k = add i64 %x, %di\n  %u = insertelement <4 x i64> %t, i64 %k, i32 2\n";
                ir += &format!("  %r = bitcast <4 x i64> %u to {ty}\n  ret {ty} %r\n}}\n");
                ir += &format!("define {cc} {ty} {all}({}) #0 {{\n  %r0 = bitcast {ty} %v0 to <4 x i64>\n", eight("%v"));
                for i in 1..8 {
                    let r = i - 1;
                    ir += &format!("  %d{i} = add <4 x i64> %r{r}, %r{r}\n  %w{i} = bitcast {ty} %v{i} to <4 x i64>\n");
                    ir += &format!("  %r{i} = xor <4 x i64> %d{i}, %w{i}\n");
                }
                ir += &format!("  %r = bitcast <4 x i64> %r7 to {ty}\n  ret {ty} %r\n}}\n");
                continue;
            }
            let params = format!("{ty}, i64, {ty}, <2 x i64>, double");
            let args = format!("{ty} %v1, i64 %x, {ty} %v2, <2 x i64> <i64 5, i64 -9>, double 77.0");
            ir += &format!("declare {cc} {ty} {some}({params}) #0\ndeclare {cc} {ty} {all}({}) #0\n", [ty; 8].join(", "));
            ir += &format!("@at_{cc}_{n} = global ptr {some}\ndefine {cc} {ty} @forward_{cc}_{n}({}) #0 {{\n", eight("%v"));
            ir += &format!("  %r = tail call {cc} {ty} {all}({})\n  ret {ty} %r\n}}\n", eight("%v"));
            ir += &format!(
                "define void @use_{cc}_{n}(i64 %x) #0 {{\n  %m = call i64 @mix(i64 %x)\n  %e = insertelement <4 x i64> poison, i64 %m, i32 0\n"
            );
            ir += "  %b = shufflevector <4 x i64> %e, <4 x i64> poison, <4 x i32> zeroinitializer\n";
            for i in 0..8 {
                ir += &format!("  %i{i} = add <4 x i64> %b, <i64 {i}, i64 {}, i64 {}, i64 {}>\n", 10 * i + 1, 100 * i + 2, 1000 * i + 3);
                ir += &format!("  %v{i} = bitcast <4 x i64> %i{i} to {ty}\n");
            }
            ir += &format!("  %r0 = call {cc} {ty} {some}({args})\n  %p = load volatile ptr, ptr @at_{cc}_{n}\n");
            ir += &format!("  %r1 = call {cc} {ty} %p({})\n", args.replace("%v2", "%r0"));
            ir += &format!("  %r2 = call {cc} {ty} {all}({})\n", eight("%v").replace("%v5", "%r1"));
            ir += &format!("  %r3 = call {cc} {ty} @forward_{cc}_{n}({})\n", eight("%v").replace("%v7", "%r2"));
            for r in ["r0", "r1", "r2", "r3", "v6"] {
                ir += &format!("  %{r}.i = bitcast {ty} %{r} to <4 x i64>\n");
                for lane in 0..4 {
                    ir += &format!("  %{r}.{lane} = extractelement <4 x i64> %{r}.i, i32 {lane}\n  call void @report(i64 %{r}.{lane})\n");
                }
            }
            ir += "  ret void\n}\n";
            users += &format!("  call void @use_{cc}_{n}(i64 %x)\n");
        }
    }
    if !callee {
        ir += &format!("define void @use_all(i64 %x) {{\n{users}  ret void\n}}\n");
    }
    ir
}

/// 256-bit vectors in registers between code compiled by Forge and by `clang`,
/// where the processor's name alone, or one feature, says that there are such
/// registers.
#[test]
fn wide_vectors_between_forge_and_clang_objects() {
    let Some(env) = env("abi-wide") else { return };
    if !runs_x86(&env, "avx2") {
        return;
    }
    for attrs in [r#""target-cpu"="x86-64-v3""#, r#""target-cpu"="haswell""#, r#""target-features"="+avx2""#] {
        check_ir_calls(&env, "x86_64", attrs, |callee| wide_vector_ir(callee, attrs), 900);
    }
}

/// An argument type of AArch64, the type of its scalars, where they are in it
/// (nowhere for a scalar) and its attribute.
type Narrow = (&'static str, &'static str, &'static [&'static str], &'static str);

/// Integers of fewer than 32 bits and arrays of 32 bits, and next to them
/// what always had its place: `clang` has one for each at any level.
const NARROW: [Narrow; 16] = [
    ("[4 x i32]", "i32", &["0", "1", "2", "3"], ""),
    ("[6 x i32]", "i32", &["0", "1", "2", "3", "4", "5"], ""),
    ("[2 x { i32, i32 }]", "i32", &["0, 0", "0, 1", "1, 0", "1, 1"], ""),
    ("[3 x i24]", "i24", &["0", "1", "2"], ""),
    ("[3 x i12]", "i12", &["0", "1", "2"], ""),
    ("{ i7, i7 }", "i7", &["0", "1"], ""),
    // `_BitInt(7)` and others in C.
    ("i7", "i7", &[], "signext"),
    ("i5", "i5", &[], "zeroext"),
    ("i12", "i12", &[], "signext"),
    ("i12", "i12", &[], ""),
    ("i1", "i1", &[], "zeroext"),
    ("i8", "i8", &[], "signext"),
    ("i16", "i16", &[], "zeroext"),
    ("i20", "i20", &[], "signext"),
    ("{ i32, i32, i32 }", "i32", &["0", "1", "2"], ""),
    ("[3 x i64]", "i64", &["0", "1", "2"], ""),
];

/// Members 4 bytes apart on the stack of macOS in what `clang` makes at `-O1`
/// and above, and 1 or 2 in most of what it makes at `-O0`.
const SMALL_MEMBERS: [Narrow; 6] = [
    ("[4 x i16]", "i16", &["0", "1", "2", "3"], ""),
    ("[5 x i8]", "i8", &["0", "1", "2", "3", "4"], ""),
    ("[2 x i1]", "i1", &["0", "1"], ""),
    ("[1 x i16]", "i16", &["0"], ""),
    ("{ i16, i16, i16 }", "i16", &["0", "1", "2"], ""),
    ("[2 x { i8, i8 }]", "i8", &["0, 0", "0, 1", "1, 0", "1, 1"], ""),
];

const BYTE: Narrow = ("i8", "i8", &[], "signext");
const LONG: Narrow = ("i64", "i64", &[], "");
const DOUBLE: Narrow = ("double", "double", &[], "");

/// Arrays that stay together on the stack and start there where `alignstack`
/// says, before the alignment of their members or after it, and types whose
/// place it does not change.
const BLOCKS: [Narrow; 16] = [
    ("[2 x half]", "half", &["0", "1"], "alignstack(4)"),
    ("[3 x half]", "half", &["0", "1", "2"], "alignstack(8)"),
    ("[2 x half]", "half", &["0", "1"], "alignstack(1)"),
    ("[2 x float]", "float", &["0", "1"], "alignstack(8)"),
    ("[4 x float]", "float", &["0", "1", "2", "3"], "alignstack(8)"),
    ("[3 x float]", "float", &["0", "1", "2"], "alignstack(2)"),
    ("[2 x { float, float }]", "float", &["0, 0", "0, 1", "1, 0", "1, 1"], "alignstack(8)"),
    ("[2 x double]", "double", &["0", "1"], "alignstack(4)"),
    ("[3 x double]", "double", &["0", "1", "2"], "alignstack(8)"),
    ("[2 x i64]", "i64", &["0", "1"], "alignstack(4)"),
    ("[2 x <2 x i64>]", "<2 x i64>", &["0", "1"], "alignstack(8)"),
    ("[3 x <2 x i64>]", "<2 x i64>", &["0", "1", "2"], "alignstack(4)"),
    ("[2 x <2 x i64>]", "<2 x i64>", &["0", "1"], "alignstack(16)"),
    ("[2 x i32]", "i32", &["0", "1"], "alignstack(8)"),
    ("{ float, float }", "float", &["0", "1"], "alignstack(8)"),
    ("float", "float", &[], "alignstack(8)"),
];

/// The LLVM IR of functions that take some `i64`s and then the arguments of
/// `sigs`, or of what calls them. An integer with an attribute is used as the
/// whole register it promises.
fn narrow_ir(sigs: &[(usize, Vec<Narrow>)], callee: bool) -> String {
    let mut ir = String::from("declare i64 @mix(i64)\ndeclare void @report(i64)\n");
    let mut users = String::new();
    for (n, (before, args)) in sigs.iter().enumerate() {
        let (mut body, mut list) = (String::new(), vec!["i64 %x".to_string(); *before]);
        for (a, &(ty, scalar, places, attr)) in args.iter().enumerate() {
            let mut from = "poison".to_string();
            for (k, place) in places.iter().copied().chain(places.is_empty().then_some("")).enumerate() {
                let v = if place.is_empty() { format!("%a{a}") } else { format!("%v{a}.{k}") };
                if callee {
                    if !place.is_empty() {
                        body += &format!("  {v} = extractvalue {ty} %a{a}, {place}\n");
                    }
                    let ext = if attr == "signext" { "sext" } else { "zext" };
                    body += &match scalar {
                        "i64" => format!("  call void @report(i64 {v})\n"),
                        "i32" => format!("  {v}.r = zext i32 {v} to i64\n  call void @report(i64 {v}.r)\n"),
                        "half" | "float" | "double" => {
                            let int = float_bits(scalar);
                            format!("  {v}.b = bitcast {scalar} {v} to {int}\n  {v}.r = zext {int} {v}.b to i128\n  {v}.t = trunc i128 {v}.r to i64\n  call void @report(i64 {v}.t)\n")
                        }
                        "<2 x i64>" => (0..2).map(|l| format!("  {v}.r{l} = extractelement {scalar} {v}, i32 {l}\n  call void @report(i64 {v}.r{l})\n")).collect(),
                        _ => format!("  {v}.w = {ext} {scalar} {v} to i32\n  {v}.r = zext i32 {v}.w to i64\n  call void @report(i64 {v}.r)\n"),
                    };
                    continue;
                }
                body += &format!("  {v}.s = add i64 %x, {}\n  {v}.m = call i64 @mix(i64 {v}.s)\n", 10 * a + k);
                body += &match scalar {
                    "i64" => format!("  {v} = add i64 {v}.m, 0\n"),
                    "double" => format!("  {v} = bitcast i64 {v}.m to double\n"),
                    "half" | "float" => {
                        let int = float_bits(scalar);
                        format!("  {v}.t = trunc i64 {v}.m to {int}\n  {v} = bitcast {int} {v}.t to {scalar}\n")
                    }
                    "<2 x i64>" => format!("  {v}.l = insertelement {scalar} poison, i64 {v}.m, i32 0\n  {v} = insertelement {scalar} {v}.l, i64 {v}.s, i32 1\n"),
                    _ => format!("  {v} = trunc i64 {v}.m to {scalar}\n"),
                };
                if !place.is_empty() {
                    body += &format!("  %a{a}.{k} = insertvalue {ty} {from}, {scalar} {v}, {place}\n");
                    from = format!("%a{a}.{k}");
                }
            }
            list.push(format!("{ty} {attr} {}", if callee || places.is_empty() { format!("%a{a}") } else { from }));
        }
        let list = list.join(", ");
        if callee {
            ir += &format!("define void @take_{n}({}) {{\n{body}  ret void\n}}\n", list.replace("i64 %x", "i64"));
        } else {
            let types: Vec<String> = args.iter().map(|(ty, _, _, attr)| format!("{ty} {attr}")).collect();
            ir += &format!("declare void @take_{n}({}{})\n", "i64, ".repeat(*before), types.join(", "));
            ir += &format!("define void @use_{n}(i64 %x) {{\n{body}  call void @take_{n}({list})\n  ret void\n}}\n");
            users += &format!("  call void @use_{n}(i64 %x)\n");
        }
    }
    if !callee {
        ir += &format!("define void @use_all(i64 %x) {{\n{users}  ret void\n}}\n");
    }
    ir
}

/// Integers that do not fill a register, in registers, on the stack and on
/// both, between code compiled by Forge and by `clang`, in both directions.
#[test]
fn narrow_arguments_between_forge_and_clang_objects() {
    let Some(env) = env("abi-narrow") else { return };
    let arch = if cfg!(target_os = "macos") { "arm64" } else { "aarch64" };
    let sigs: Vec<_> = NARROW.iter().flat_map(|&ty| [0, 4, 5, 6, 7, 8].map(|n| (n, vec![ty, ty, BYTE, LONG]))).collect();
    check_ir_calls(&env, arch, "", |callee| narrow_ir(&sigs, callee), 2000);
}

fn float_bits(ty: &str) -> &'static str {
    match ty {
        "half" => "i16",
        "float" => "i32",
        _ => "i64",
    }
}

/// [`BLOCKS`] in registers and on the stack, after what leaves it at a
/// multiple of 1, 2 or 8 bytes.
#[test]
fn blocks_with_alignstack_between_forge_and_clang_objects() {
    let Some(env) = env("abi-blocks") else { return };
    let arch = if cfg!(target_os = "macos") { "arm64" } else { "aarch64" };
    let mut sigs = Vec::new();
    for ty in BLOCKS {
        for (longs, doubles) in [(0, 0), (7, 0), (8, 0), (0, 6), (0, 8), (8, 8)] {
            for before in [&[BYTE][..], &[("half", "half", &[], "")], &[LONG], &[LONG, LONG]] {
                sigs.push((longs, [&[DOUBLE; 8][..doubles], before, &[ty, ty, BYTE, LONG]].concat()));
            }
        }
    }
    if cfg!(target_os = "linux") {
        let (elsewhere, same): (Vec<_>, Vec<_>) = sigs.into_iter().partition(|(longs, args)| packed_vectors_elsewhere(*longs, args));
        check_ir_calls(&env, arch, "", |callee| narrow_ir(&same, callee), 10000);
        check_ir_calls_as_rustc(&env, arch, &elsewhere);
    } else {
        check_ir_calls(&env, arch, "", |callee| narrow_ir(&sigs, callee), 10000);
    }
}

/// Whether a block of 128-bit vectors with an `alignstack` below 16 follows an
/// odd number of 8-byte slots on the stack of arm64 Linux: Clang starts it
/// there, and Forge at the next slot, as rustc does ([`as_rustc`]).
fn packed_vectors_elsewhere(longs: usize, args: &[Narrow]) -> bool {
    let (mut ints, mut fps, mut slots) = (longs.min(8), 0, longs.saturating_sub(8));
    for &(_, scalar, places, attr) in args {
        let (regs, members) = if scalar.starts_with('i') { (&mut ints, 1) } else { (&mut fps, places.len().max(1)) };
        if *regs + members <= 8 {
            *regs += members;
            continue;
        }
        *regs = 8;
        if scalar == "<2 x i64>" {
            if attr != "alignstack(16)" && slots % 2 == 1 {
                return true;
            }
            slots = slots.next_multiple_of(2) + 2 * members;
        } else {
            slots += members;
        }
    }
    false
}

/// `sigs`, for each of which [`packed_vectors_elsewhere`] holds: Forge agrees
/// with the Clang that compiles [`as_rustc`], and with Clang as it is for none.
fn check_ir_calls_as_rustc(env: &Env, arch: &str, sigs: &[(usize, Vec<Narrow>)]) {
    let ir = |callee: bool| narrow_ir(sigs, callee);
    check_ir_calls_beside(env, arch, "as rustc", ir, |callee| as_rustc(&ir(callee)), 400);
    let Some((_, target)) = env.targets.iter().find(|(a, _)| *a == arch) else { return };
    // The files `check_ir_calls_beside` leaves.
    let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
    let build = |caller: &str, callee: &str| {
        let exe = path("elsewhere");
        link(target, &[&path("main.o"), &path(&format!("caller-{caller}.o")), &path(&format!("callee-{callee}.o"))], &exe);
        String::from_utf8(run(&exe).stdout).unwrap()
    };
    for side in ["caller", "callee"] {
        clang(target, &["-c", &path(&format!("{side}.ll")), "-o", &path(&format!("{side}-attribute.o"))]);
    }
    let want = build("forge", "forge");
    for (caller, callee) in [("forge", "attribute"), ("attribute", "forge")] {
        let got = build(caller, callee);
        assert_eq!(want.lines().count(), got.lines().count());
        let (mut want, mut got) = (want.lines(), got.lines());
        for (longs, args) in std::iter::repeat_n(sigs, 4).flatten() {
            let lines = args.iter().map(|(_, scalar, places, _)| places.len().max(1) * if *scalar == "<2 x i64>" { 2 } else { 1 }).sum();
            let one = |of: &mut std::str::Lines| of.take(lines).map(str::to_string).collect::<Vec<_>>();
            assert_ne!(one(&mut want), one(&mut got), "{caller} calls {callee}, {longs} integers before {args:?}");
        }
        assert!(want.next().is_none());
    }
}

/// The anonymous arguments of macOS are all on the stack, in slots of 8 bytes:
/// `alignstack` does not move them. The named ones do not end at such a slot,
/// and the vectors do not start at a multiple of 16.
#[test]
fn anonymous_blocks_with_alignstack_between_forge_and_clang_objects() {
    if !cfg!(target_os = "macos") {
        return;
    }
    let Some(env) = env("abi-anonymous") else { return };
    let types = [("[2 x float]", 1), ("[4 x half]", 1), ("[3 x i64]", 3), ("[2 x <2 x i64>]", 4)];
    let sigs: Vec<_> = types.iter().flat_map(|&(ty, words)| [1, 4, 8].map(|align| (ty, words, align))).collect();
    let ir = |callee: bool| {
        let mut ir = String::from("declare void @report(i64)\ndeclare i64 @mix(i64)\ndeclare void @llvm.va_start.p0(ptr)\n");
        let cells = |n: usize, value: &dyn Fn(usize) -> String| -> String {
            (0..n).map(|k| format!("  %p{k} = getelementptr i64, ptr %m, i64 {k}\n{}", value(k))).collect()
        };
        let named = "float, [2 x float], half, ...";
        for (n, (ty, words, align)) in sigs.iter().enumerate() {
            if callee {
                let params = "float %f, [2 x float] alignstack(8) %b, half %h, ...";
                ir += &format!("define void @take_{n}({}{params}) {{\n  %m = alloca [3 x i64], align 8\n", "double, ".repeat(8));
                ir += &cells(3, &|k| format!("  store i64 0, ptr %p{k}, align 8\n"));
                ir += "  store float %f, ptr %p0, align 8\n  store [2 x float] %b, ptr %p1, align 8\n  store half %h, ptr %p2, align 8\n";
                ir += "  %ap = alloca ptr, align 8\n  call void @llvm.va_start.p0(ptr %ap)\n  %va = load ptr, ptr %ap, align 8\n";
                for (from, count) in [("m", 3), ("va", words + 3)] {
                    for k in 0..count {
                        let v = format!("%{from}{k}");
                        ir += &format!("  {v}.p = getelementptr i64, ptr %{from}, i64 {k}\n  {v} = load i64, ptr {v}.p, align 8\n  call void @report(i64 {v})\n");
                    }
                }
                ir += "  ret void\n}\n";
                continue;
            }
            ir += &format!("declare void @take_{n}({}{named})\n", "double, ".repeat(8));
            ir += &format!("define void @use_{n}(i64 %x) {{\n  %m = alloca [9 x i64], align 16\n");
            ir += &cells(9, &|k| format!("  %s{k} = add i64 %x, {k}\n  %v{k} = call i64 @mix(i64 %s{k})\n  store i64 %v{k}, ptr %p{k}, align 8\n"));
            for (v, ty, k) in [("f", "float", 0), ("b", "[2 x float]", 1), ("h", "half", 2), ("t", ty, 4)] {
                ir += &format!("  %{v} = load {ty}, ptr %p{k}, align 8\n");
            }
            ir += &format!("  call void ({}{named}) @take_{n}({}", "double, ".repeat(8), "double 0.0, ".repeat(8));
            ir += &format!("float %f, [2 x float] alignstack(8) %b, half %h, i64 %v3, i64 %v7, {ty} alignstack({align}) %t, i64 %v8)\n  ret void\n}}\n");
        }
        if !callee {
            let users: String = (0..sigs.len()).map(|n| format!("  call void @use_{n}(i64 %x)\n")).collect();
            ir += &format!("define void @use_all(i64 %x) {{\n{users}  ret void\n}}\n");
        }
        ir
    };
    check_ir_calls(&env, "arm64", "", ir, 300);
}

/// Small members where every level of `clang` has the same place for them: in
/// registers, or one of them alone in its 8 bytes of stack. With a second one
/// there, macOS has two conventions, and Forge refuses to choose.
#[test]
fn small_members_between_forge_and_clang_objects() {
    let Some(env) = env("abi-small") else { return };
    let (macos, arch) = if cfg!(target_os = "macos") { (true, "arm64") } else { (false, "aarch64") };
    let sigs = SMALL_MEMBERS.iter().flat_map(|&ty| (0..=8).map(move |n| (n, vec![ty, LONG])));
    let (one_place, two_places): (Vec<_>, Vec<_>) = sigs.partition(|(n, args)| !macos || n + args[0].2.len() <= 9);
    check_ir_calls(&env, arch, "", |callee| narrow_ir(&one_place, callee), 600);
    let Some((_, target)) = env.targets.iter().find(|(a, _)| *a == arch) else { return };
    let path = |n: &str| env.dir.join(n).to_str().unwrap().to_string();
    std::fs::write(path("empty.c"), "").unwrap();
    let header = header(target, &path("empty.c"), &path("empty.ll"));
    for sig in &two_places {
        for callee in [false, true] {
            std::fs::write(path("two.ll"), header.clone() + &narrow_ir(std::slice::from_ref(sig), callee)).unwrap();
            match lower(&path("two.ll")) {
                Err(LowerError::Unsupported(r)) => assert_eq!(r.kind, ReasonKind::AbiAttribute, "{r}"),
                Err(e) => panic!("{sig:?}: {e}"),
                Ok(_) => panic!("accepted, callee {callee}: {sig:?}"),
            }
        }
    }
}

/// Compiles the caller and the callee `ir` gives (for false and true) with
/// Forge and `clang` for `arch`, and compares what each pair reports with
/// `clang`'s own, of more than `least` lines.
fn check_ir_calls(env: &Env, arch: &str, what: &str, ir: impl Fn(bool) -> String, least: usize) {
    check_ir_calls_beside(env, arch, what, &ir, &ir, least);
}

/// The same where `clang` compiles what `beside` gives instead.
fn check_ir_calls_beside(env: &Env, arch: &str, what: &str, ir: impl Fn(bool) -> String, beside: impl Fn(bool) -> String, least: usize) {
    let Some((arch, target)) = env.targets.iter().find(|(a, _)| *a == arch) else { return };
    let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
    let main = "#include <stdio.h>\nlong mix(long x) { return (x * 0x9e3779b97f4a7c15ull) ^ x; }\nvoid report(long x) { printf(\"%lx\\n\", x); }\n\
                void use_all(long);\nint main(void) { for (long x = 1; x < 5; x++) use_all(x); }\n";
    std::fs::write(path("main.c"), main).unwrap();
    clang(target, &["-c", &path("main.c"), "-o", &path("main.o")]);
    clang(target, &["-S", "-emit-llvm", &path("main.c"), "-o", &path("main.ll")]);
    let header = std::fs::read_to_string(path("main.ll")).unwrap();
    let header: String = header.lines().filter(|l| l.starts_with("target ")).flat_map(|l| [l, "\n"]).collect();
    for side in ["caller", "callee"] {
        std::fs::write(path(&format!("{side}.ll")), header.clone() + &ir(side == "callee")).unwrap();
        std::fs::write(path(&format!("{side}-beside.ll")), header.clone() + &beside(side == "callee")).unwrap();
        for opt in ["-O0", "-O2"] {
            clang(target, &[opt, "-c", &path(&format!("{side}-beside.ll")), "-o", &path(&format!("{side}-clang{opt}.o"))]);
        }
    }
    let build = |caller: &str, callee: &str| {
        let exe = path(&format!("{caller}-{callee}"));
        link(target, &[&path("main.o"), &path(&format!("caller-{caller}.o")), &path(&format!("callee-{callee}.o"))], &exe);
        run(&exe)
    };
    let want = build("clang-O2", "clang-O2");
    let lines = String::from_utf8_lossy(&want.stdout).lines().count();
    assert!(want.status.success() && lines > least, "{what} {lines} lines, {}", want.status);
    assert_same(&format!("{what} clang -O0"), &want, &build("clang-O0", "clang-O0"));
    for opt in LEVELS {
        for side in ["caller", "callee"] {
            forge_compile(&path(&format!("{side}.ll")), &path(&format!("{side}-forge.o")), opt);
        }
        for (caller, callee) in
            [("forge", "clang-O0"), ("forge", "clang-O2"), ("clang-O0", "forge"), ("clang-O2", "forge"), ("forge", "forge")]
        {
            assert_same(&format!("{what} {opt:?}: {caller} calls {callee}"), &want, &build(caller, callee));
        }
    }
}

/// The lines that name the target in the LLVM IR `clang` writes, to `ll`, for the source `c`.
fn header(target: &[&str], c: &str, ll: &str) -> String {
    clang(target, &["-S", "-emit-llvm", c, "-o", ll]);
    let text = std::fs::read_to_string(ll).unwrap();
    text.lines().filter(|l| l.starts_with("target ")).flat_map(|l| [l, "\n"]).collect()
}

/// Constants above the leaf limit whose packed type has its pointers at
/// unaligned offsets, linked before and after data of an odd size: ld64
/// accepts them, and the program finds in memory what it does with `clang`,
/// whether it changes the constant, stores it over other data or takes it
/// apart.
#[test]
fn packed_constants_next_to_odd_data() {
    let Some(env) = env("packed") else { return };
    let ptr = |k: usize| format!("ptr getelementptr (i32, ptr @t, i64 {k})");
    let table = format!("[300 x ptr] [{}]", (0..300).map(ptr).collect::<Vec<_>>().join(", "));
    let pairs = (0..300).map(|k| format!("<{{ i8, ptr }}> <{{ i8 9, {} }}>", ptr(k))).collect::<Vec<_>>().join(", ");
    // The type, the value, the indices of a pointer, and those of a field with
    // its type and its offset.
    let cases = [
        ("<{ i8, [300 x ptr] }>", format!("<{{ i8 9, {table} }}>"), "1, 3", ("1", "[300 x ptr]", 1)),
        ("<{ [300 x ptr], i8 }>", format!("<{{ {table}, i8 9 }}>"), "0, 3", ("1", "i8", 2400)),
        (
            "<{ ptr, i8, [300 x ptr], i8 }>",
            format!("<{{ {}, i8 9, {table}, i8 9 }}>", ptr(1)),
            "2, 3",
            ("2", "[300 x ptr]", 9),
        ),
        (
            "{ [300 x ptr], <{ i8, ptr, [7 x i8] }> }",
            format!("{{ {table}, <{{ i8, ptr, [7 x i8] }}> <{{ i8 9, {}, [7 x i8] c\"abcdefg\" }}> }}", ptr(300)),
            "0, 3",
            ("1", "<{ i8, ptr, [7 x i8] }>", 2400),
        ),
        (
            "{ i128, <{ i32, [300 x ptr], [3 x i32] }> }",
            format!(
                "{{ i128 9, <{{ i32, [300 x ptr], [3 x i32] }}> <{{ i32 9, {table}, [3 x i32] [i32 1, i32 2, i32 3] }}> }}"
            ),
            "1, 1, 3",
            ("1", "<{ i32, [300 x ptr], [3 x i32] }>", 16),
        ),
        ("[300 x <{ i8, ptr }>]", format!("[{pairs}]"), "3, 1", ("7", "<{ i8, ptr }>", 63)),
        (
            "<{ i8, [2 x [150 x <{ i8, ptr }>]] }>",
            format!(
                "<{{ i8 9, [2 x [150 x <{{ i8, ptr }}>]] [[150 x <{{ i8, ptr }}>] zeroinitializer, [150 x <{{ i8, ptr }}>] [{}]] }}>",
                pairs.split_inclusive("}>, ").take(150).collect::<String>().trim_end_matches(", ")
            ),
            "1, 1, 3, 1",
            ("1, 1", "[150 x <{ i8, ptr }>]", 1351),
        ),
    ];
    let mut main = String::from(
        "#include <stdio.h>\n#include <string.h>\nint t[400];\n\
         static void show(void (*store)(void *, int *)) {\n  unsigned char a[5600];\n  memset(a, 0xaa, sizeof a);\n  store(a, &t[399]);\n\
         for (size_t i = 0; i < sizeof a;) {\n    unsigned long p = 0;\n    memcpy(&p, a + i, sizeof a - i < 8 ? sizeof a - i : 8);\n\
         if (p - (unsigned long)t < sizeof t) { printf(\"%zu: t + %lu\\n\", i, p - (unsigned long)t); i += 8; }\n\
         else { printf(\"%zu: %d\\n\", i, a[i]); i++; }\n  }\n}\n",
    );
    let mut ir = String::from("@t = external global [400 x i32]\n");
    let mut calls = String::new();
    for (n, (ty, value, fourth, (index, field, offset))) in cases.iter().enumerate() {
        ir += &format!(
            r#"define void @store_{n}(ptr %p, ptr %q) {{
  %v = insertvalue {ty} {value}, ptr %q, {fourth}
  store {ty} %v, ptr %p, align 1
  ret void
}}
define void @direct_{n}(ptr %p, ptr %q) {{
  store {ty} {value}, ptr %p, align 1
  ret void
}}
define void @over_{n}(ptr %p, ptr %q) {{
  call void @store_{n}(ptr %p, ptr %q)
  %old = load {ty}, ptr %p, align 1
  store {ty} {value}, ptr %p, align 1
  %new = load {ty}, ptr %p, align 1
  store {ty} %old, ptr %p, align 1
  %r = getelementptr i8, ptr %p, i64 2790
  store {ty} %new, ptr %r, align 1
  ret void
}}
define void @field_{n}(ptr %p, ptr %q) {{
  %f = extractvalue {ty} {value}, {index}
  %e = extractvalue {ty} {value}, {fourth}
  %r = getelementptr i8, ptr %p, i64 {offset}
  store {field} %f, ptr %r, align 1
  store ptr %e, ptr %p, align 1
  ret void
}}
"#
        );
        for function in ["store", "direct", "over", "field"] {
            main += &format!("void {function}_{n}(void *, int *);\n");
            calls += &format!("  show({function}_{n});\n");
        }
    }
    main += &format!("int main(void) {{\n{calls}  return 0;\n}}\n");
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        std::fs::write(path("main.c"), &main).unwrap();
        clang(target, &["-c", &path("main.c"), "-o", &path("main.o")]);
        let header = header(target, &path("main.c"), &path("main.ll"));
        std::fs::write(
            path("odd.ll"),
            header.clone() + "@odd = constant <{ ptr, i8 }> <{ ptr @odd, i8 7 }>, align 8\n",
        )
        .unwrap();
        std::fs::write(path("in.ll"), header + &ir).unwrap();
        for name in ["odd", "in"] {
            clang(target, &["-c", &path(&format!("{name}.ll")), "-o", &path(&format!("{name}.o"))]);
        }
        let build = |object: &str| {
            let (main, odd, object, exe) = (path("main.o"), path("odd.o"), path(object), path("out"));
            link(target, &[&main, &object, &odd], &exe);
            let last = run(&exe);
            link(target, &[&odd, &main, &object], &exe);
            let first = run(&exe);
            assert_same("the odd data first", &last, &first);
            first
        };
        let want = build("in.o");
        assert!(want.status.success(), "{}", want.status);
        for opt in LEVELS {
            forge_compile(&path("in.ll"), &path("forge.o"), opt);
            assert_same(&format!("{arch} {opt:?}"), &want, &build("forge.o"));
        }
    }
}

/// Two uses of a constant of 1 MiB whose pointers have two offsets modulo 8.
/// Copies of it on the stack would be over the limit for a function.
#[test]
fn large_packed_constant_used_twice() {
    let Some(env) = env("large-packed") else { return };
    let rest = (1 << 20) - 17;
    let text: String = ('a'..='z').cycle().take(rest).collect();
    let ty = format!("<{{ ptr, i8, ptr, [{rest} x i8] }}>");
    let value = format!("<{{ ptr @t, i8 9, ptr getelementptr (i32, ptr @t, i64 1), [{rest} x i8] c\"{text}\" }}>");
    let ir = format!(
        r#"@t = external global [2 x i32]
define void @store(ptr %p, ptr %q) {{
  store {ty} {value}, ptr %p, align 1
  store {ty} {value}, ptr %q, align 1
  ret void
}}
"#
    );
    let main = format!(
        r#"int t[2];
static struct __attribute__((packed)) {{ int *a; char b; int *c; char d[{rest}]; }} m[2];
void store(void *, void *);
int main(void) {{
  store(&m[1], &m[0]);
  for (int i = 0; i < 2; i++) {{
    if (m[i].a != t || m[i].b != 9 || m[i].c != t + 1) return 1;
    for (int k = 0; k < {rest}; k++) if (m[i].d[k] != 'a' + k % 26) return 2;
  }}
  return 0;
}}
"#
    );
    for (arch, target) in &env.targets {
        let path = |n: &str| env.dir.join(format!("{arch}-{n}")).to_str().unwrap().to_string();
        std::fs::write(path("main.c"), &main).unwrap();
        clang(target, &["-c", &path("main.c"), "-o", &path("main.o")]);
        std::fs::write(path("in.ll"), header(target, &path("main.c"), &path("main.ll")) + &ir).unwrap();
        // (So that a copy on the stack fails here and not at run time.)
        assert_eq!(lower(&path("in.ll")).unwrap().stats.stack_slots, 0, "{arch}");
        for opt in LEVELS {
            forge_compile(&path("in.ll"), &path("forge.o"), opt);
            link(target, &[&path("main.o"), &path("forge.o")], &path("out"));
            assert!(run(&path("out")).status.success(), "{arch} {opt:?}");
        }
    }
}

/// True if this machine runs x86-64 programs that use `feature` (Rosetta
/// translates AVX2 since macOS 15, also when `cpuid` does not say so).
fn runs_x86(env: &Env, feature: &str) -> bool {
    let Some((_, target)) = env.targets.iter().find(|(arch, _)| *arch == "x86_64") else { return false };
    let path = |n: &str| env.dir.join(n).to_str().unwrap().to_string();
    let src = match feature {
        "avx2" => "#include <immintrin.h>\nint main(int n, char **a) { return _mm256_extract_epi32(_mm256_add_epi32(_mm256_set1_epi32(n), _mm256_set1_epi32(-n)), 7); }",
        other => panic!("{other}"),
    };
    std::fs::write(path("probe.c"), src).unwrap();
    clang(target, &[&format!("-m{feature}"), &path("probe.c"), "-o", &path("probe")]);
    Command::new(path("probe")).output().is_ok_and(|o| o.status.success())
}

/// [`check_program`] on one architecture, if this machine runs `feature`.
fn check_on(tag: &str, arch: &str, feature: Option<&str>, name: &str, flags: &[&str]) {
    let Some(mut env) = env(tag) else { return };
    if feature.is_some_and(|f| !runs_x86(&env, f)) {
        eprintln!("skipping {tag}: no {feature:?}");
        return;
    }
    env.targets.retain(|(a, _)| *a == arch);
    check_in(&env, name, flags);
}

/// 256-bit vectors, which are one register with AVX2.
#[test]
fn wide_avx2() {
    check_on("wide-avx2", "x86_64", Some("avx2"), "wide", &["-mavx2"]);
}

#[test]
fn intrinsics_neon() {
    let arch = if cfg!(target_os = "macos") { "arm64" } else { "aarch64" };
    check_on("neon", arch, None, "neon", &[]);
}

#[test]
fn intrinsics_sse() {
    check_on("sse", "x86_64", None, "simd_x86", &["-msse4.2"]);
}

#[test]
fn intrinsics_avx2() {
    let flags = ["-mavx2", "-mfma", "-mbmi", "-mbmi2", "-mlzcnt", "-maes", "-mpclmul"];
    check_on("avx2", "x86_64", Some("avx2"), "simd_x86", &flags);
}

/// The vectors of `wide.c` on every AVX-512 variant that changes how they are
/// lowered, in the interpreter (few machines have AVX-512) and on the CPU if
/// it has it. The result must be what `clang` computes without it.
#[test]
fn wide_avx512() {
    let Some(env) = env("wide-avx512") else { return };
    let vl: &[&str] = &["-mavx512f", "-mavx512vl"];
    let all: &[&str] = &["-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq", "-mavx512vbmi"];
    for (width, features) in [(64, &["-mavx512f"][..]), (64, &["-mavx512f", "-mavx512bw"]), (64, all), (32, &["-mavx"]), (32, &["-mavx2"]), (32, vl), (32, all)] {
        let w = format!("-DW={width}");
        let own = [features, &[&w]].concat();
        check_interpreted(&env, "wide", &[&w], &own, false);
        check_native(&env, "wide", &[&w], &own, false);
    }
}

/// The AVX-512 intrinsics of `avx512.c`, whose plain C for each of them is
/// the reference.
#[test]
fn intrinsics_avx512() {
    let Some(env) = env("avx512") else { return };
    // Without BW or VL `run` leaves that part of `out` zero.
    let f: &[&str] = &["-mavx512f"];
    check_interpreted(&env, "avx512", &[], f, true);
    check_native(&env, "avx512", &[], f, true);
    let all = ["-mavx512f", "-mavx512vl", "-mavx512bw", "-mavx512dq"];
    check_interpreted(&env, "avx512", &[], &all, true);
    check_native(&env, "avx512", &[], &all, true);
    let all = [&all[..], &["-mavx512vbmi2"]].concat();
    check_interpreted(&env, "avx512", &[], &all, false);
    check_native(&env, "avx512", &[], &all, false);
}

/// The C directory of the newest BLAKE3 crate that Cargo has downloaded.
fn blake3() -> Option<PathBuf> {
    let home = std::env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| Some(Path::new(&std::env::var_os("HOME")?).join(".cargo")))?;
    let crates = std::fs::read_dir(home.join("registry/src")).ok()?.flatten().flat_map(|index| std::fs::read_dir(index.path()).into_iter().flatten().flatten());
    let found = crates.map(|c| c.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("blake3-")));
    let dir = found.map(|p| p.join("c")).filter(|c| c.join("blake3_neon.c").exists()).max();
    if dir.is_none() {
        eprintln!("skipping: no BLAKE3 sources in {}", home.display());
    }
    dir
}

/// Every vector implementation of BLAKE3 against the portable one.
#[test]
fn blake3_implementations() {
    let (Some(env), Some(dir)) = (env("blake3"), blake3()) else { return };
    let include = format!("-I{}", dir.to_str().unwrap());
    let src = source("blake3.c");
    let src = src.to_str().unwrap();
    let variant = |suffix: &str, defines: &[&str]| -> Vec<String> {
        let own = [include.clone(), format!("-DSUF={suffix}"), format!("-DIMPL=\"blake3_{suffix}.c\"")];
        own.into_iter().chain(defines.iter().map(|d| d.to_string())).collect()
    };
    // What an implementation leaves to a narrower one, unused here.
    let rest: String = ["hash_many_sse41", "hash_many_portable", "compress_in_place_portable"]
        .map(|f| format!("__attribute__((weak)) void blake3_{f}(void *p, unsigned long n) {{ if (n) __builtin_trap(); }}\n"))
        .concat();
    let hash_only = ["-DNO_COMPRESS", "-DSTEP=8"];
    for (arch, target) in &env.targets {
        let variants: &[(&str, &[&str], &[&str])] = if arch.ends_with("64") && *arch != "x86_64" {
            &[("neon", &["-DNO_COMPRESS", "-DSTEP=4"], &[])]
        } else {
            &[("sse2", &[], &[]), ("sse41", &[], &["-msse4.1"]), ("avx2", &hash_only, &["-mavx2"])]
        };
        for (suffix, defines, features) in variants {
            if *suffix == "avx2" && !runs_x86(&env, "avx2") {
                continue;
            }
            let path = |n: &str| env.dir.join(format!("{arch}-{suffix}-{n}")).to_str().unwrap().to_string();
            let (reference, own) = (variant("portable", defines), variant(suffix, defines));
            let args = |flags: &[String], rest: &[&str]| -> Vec<String> { flags.iter().cloned().chain(rest.iter().map(|s| s.to_string())).collect() };
            clang(target, &strs(&args(&reference, &[src, "-o", &path("ref")])));
            let emit = args(&own, &["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", src, "-o", &path("in.ll")]);
            clang(target, &[features, &strs(&emit)[..]].concat());
            std::fs::write(path("rest.c"), &rest).unwrap();
            let want = run(&path("ref"));
            assert!(want.status.success() && !want.stdout.is_empty(), "{want:?}");
            for opt in LEVELS {
                forge_compile(&path("in.ll"), &path("out.o"), opt);
                link(target, &[&path("out.o"), &path("rest.c")], &path("out"));
                assert_same(&format!("blake3_{suffix} {arch} {opt:?}"), &want, &run(&path("out")));
            }
        }
    }
    let reference = variant("portable", &["-DXOF_EACH"]);
    let mut own = variant("avx512", &["-DXOF_MANY"]);
    own.extend(["-mavx512f", "-mavx512vl"].map(String::from));
    check_interpreted(&env, "blake3", &strs(&reference), &strs(&own), false);
    check_native(&env, "blake3", &strs(&reference), &strs(&own), false);
}

fn strs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

/// Runs `run` of the program `name`, built for x86-64 with the flags `own`,
/// in the interpreter. It must leave in `out` what the program prints when
/// `clang` builds it for this machine with the flags `reference`; only bytes
/// that stay zero may differ if it leaves parts out (`partial`).
fn check_interpreted(env: &Env, name: &str, reference: &[&str], own: &[&str], partial: bool) {
    let Some(x86) = compiles_x86() else { return };
    let path = |n: &str| env.dir.join(n).to_str().unwrap().to_string();
    let src = source(&format!("{name}.c"));
    let src = src.to_str().unwrap();
    clang(&env.targets[0].1, &[reference, &[src, "-lm", "-o", &path("ref")]].concat());
    let want = printed_bytes(&run(&path("ref")));
    let emit = ["-DNO_MAIN", "-D_FORTIFY_SOURCE=0", "-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", src, "-o"];
    clang(x86, &[own, &emit[..], &[&path("in.ll")]].concat());
    for (opt, out) in interpret(&path("in.ll"), "run", "out") {
        let wrong = |i: &usize| out[*i] != want[*i] && (!partial || out[*i] != 0);
        let bad = (0..want.len()).find(wrong);
        assert!(bad.is_none(), "{name} {own:?} {opt:?}: byte {bad:?} of {} differs", want.len());
    }
}

/// [`check_interpreted`] on this CPU, if it runs the instructions that `own`
/// enables.
fn check_native(env: &Env, name: &str, reference: &[&str], own: &[&str], partial: bool) {
    if !runs_avx512(own) {
        eprintln!("skipping {name} {own:?} on the CPU, which has no AVX-512");
        return;
    }
    let path = |n: &str| env.dir.join(format!("native-{n}")).to_str().unwrap().to_string();
    let src = source(&format!("{name}.c"));
    let src = src.to_str().unwrap();
    clang(&[], &[reference, &[src, "-lm", "-o", &path("ref")]].concat());
    let want = printed_bytes(&run(&path("ref")));
    clang(&[], &[own, &["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm", src, "-o", &path("in.ll")]].concat());
    for opt in LEVELS {
        forge_compile(&path("in.ll"), &path("out.o"), opt);
        link(&[], &[&path("out.o")], &path("out"));
        let got = printed_bytes(&run(&path("out")));
        assert_eq!(got.len(), want.len(), "{name} {own:?} {opt:?}");
        let bad = (0..want.len()).find(|&i| got[i] != want[i] && (!partial || got[i] != 0));
        assert!(bad.is_none(), "{name} {own:?} {opt:?} on the CPU: byte {bad:?} of {} differs", want.len());
    }
}

/// The bytes of `out`, as the programs print them: in hexadecimal, then
/// their number.
fn printed_bytes(output: &Output) -> Vec<u8> {
    assert!(output.status.success(), "{:?}", output.status);
    let printed = String::from_utf8_lossy(&output.stdout);
    let (hex, used) = printed.trim_end().rsplit_once('\n').unwrap();
    let hex = hex.replace('\n', "");
    let bytes: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
    assert_eq!(used, bytes.len().to_string());
    bytes
}

/// True if this CPU runs programs built with the `-mavx...` options of
/// `flags`.
#[cfg(target_arch = "x86_64")]
fn runs_avx512(flags: &[&str]) -> bool {
    flags.iter().all(|f| match *f {
        "-mavx" => is_x86_feature_detected!("avx"),
        "-mavx2" => is_x86_feature_detected!("avx2"),
        "-mavx512f" => is_x86_feature_detected!("avx512f"),
        "-mavx512vl" => is_x86_feature_detected!("avx512vl"),
        "-mavx512bw" => is_x86_feature_detected!("avx512bw"),
        "-mavx512dq" => is_x86_feature_detected!("avx512dq"),
        "-mavx512vbmi" => is_x86_feature_detected!("avx512vbmi"),
        "-mavx512vbmi2" => is_x86_feature_detected!("avx512vbmi2"),
        _ => !f.starts_with("-mavx"),
    })
}

#[cfg(not(target_arch = "x86_64"))]
fn runs_avx512(_: &[&str]) -> bool {
    false
}

/// The `clang` arguments for x86-64 where the system has its headers, whether
/// or not the programs run.
fn compiles_x86() -> Option<&'static [&'static str]> {
    if cfg!(target_os = "macos") {
        Some(&["-arch", "x86_64"])
    } else {
        cfg!(target_arch = "x86_64").then_some(&[])
    }
}

/// Runs the function `entry` of the LLVM IR file `ll` in the interpreter, as
/// lowered and after each level of the optimizer, and returns the contents of
/// the global `result`.
fn interpret(ll: &str, entry: &str, result: &str) -> Vec<(OptLevel, Vec<u8>)> {
    LEVELS
        .into_iter()
        .map(|opt| {
            // The code generator must have every instruction the lowering chose.
            forge_compile(ll, &format!("{ll}.o"), opt);
            let mut m = lower(ll).unwrap_or_else(|e| panic!("{ll}: {e}")).module;
            forge::optimize_module(&mut m, opt);
            forge::ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{ll} at {opt:?}: {e}"));
            let mut it = forge_interp::Interpreter::new(&m);
            it.step_limit = 2_000_000_000;
            x86_model::register(&mut it, &m);
            it.call(entry, &[]).unwrap_or_else(|e| panic!("{ll} at {opt:?}: {e:?}"));
            assert!(it.log.is_empty(), "{ll}: call to {}", it.log[0].name);
            (opt, it.data_bytes(m.decls.data_by_name(result).expect(result)).to_vec())
        })
        .collect()
}

/// Real C for each construct that must fall back, as `clang` emits it.
#[test]
fn c_constructs_that_fall_back() {
    let Some(env) = env("fallback") else { return };
    let cases: &[(&str, &[&str], ReasonKind)] = &[
        ("#include <setjmp.h>\njmp_buf b; int f(void) { return setjmp(b); }", &[], ReasonKind::ReturnsTwice),
        ("int f(int n) { void *t[] = { &&a, &&b }; goto *t[n]; a: return 1; b: return 2; }", &[], ReasonKind::IndirectBranch),
        ("void g(char *); void f(int n) { char a[n]; g(a); }", &[], ReasonKind::DynamicAlloca),
        ("int f(int x) { __asm__(\"\" : : : \"cc\"); __asm__ volatile(\"nop; nop\" : \"+r\"(x)); return x; }", &[], ReasonKind::InlineAsm),
        ("__attribute__((visibility(\"hidden\"))) int x;", &["-fcommon"], ReasonKind::CommonLinkage),
        (
            if cfg!(target_os = "macos") {
                "__attribute__((section(\"__TEXT,__mine\"))) int f(void) { return 1; }"
            } else {
                "__attribute__((section(\".mine\"))) int f(void) { return 1; }"
            },
            &[],
            ReasonKind::FunctionSection,
        ),
        ("int f(void) { return 1; }", &["-fno-builtin"], ReasonKind::NoBuiltins),
        ("double f(double a) { return a + 1; }", &["-ffp-model=strict"], ReasonKind::StrictFp),
        ("typedef int v __attribute__((vector_size(1024))); v f(v *a) { return *a + 1; }", &[], ReasonKind::WideVector),
        ("int f(int x) { return x; }", &["-O0"], ReasonKind::OptNone),
    ];
    let (_, target) = &env.targets[0];
    for (i, (src, flags, want)) in cases.iter().enumerate() {
        let path = |ext: &str| env.dir.join(format!("{i}.{ext}")).to_str().unwrap().to_string();
        std::fs::write(path("c"), src).unwrap();
        clang(target, &[&["-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm"][..], flags, &[&path("c"), "-o", &path("ll")]].concat());
        match lower(&path("ll")) {
            Err(LowerError::Unsupported(r)) => assert_eq!(r.kind, *want, "{src}: {r}"),
            other => panic!("{src}: expected {want:?}, got {:?}", other.map(|l| l.stats)),
        }
    }
}
