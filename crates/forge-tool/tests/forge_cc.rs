//! `FORGE_CC=forge` and `FORGE_CXX=forge`: the C and the C++ of build scripts
//! compiled by Forge, through an alias of the forge binary, `forge cc`,
//! `forge c++`, and whole builds.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
/// What starts a module in the payload (`forge_ir::c_payload`).
const MAGIC: &[u8] = b"\xffFCCIR";
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

const ADD: &str = "int add(int a, int b) { return a + b; }\n";
const ASM: &str = "int one(void) { int x; __asm__(\"mov %w0, #1\" : \"=r\"(x)); return x; }\n";
const ASM_X86: &str = "int one(void) { int x; __asm__(\"movl $1, %0\" : \"=r\"(x)); return x; }\n";

fn asm() -> &'static str {
    if cfg!(target_arch = "x86_64") { ASM_X86 } else { ASM }
}

/// A Clang that Forge reads the LLVM IR of. Without one, as on a Linux
/// machine that only has gcc, there is nothing to test.
fn clang() -> Option<PathBuf> {
    let mut names = vec!["/usr/bin/cc".to_string(), "/usr/bin/clang".into()];
    names.extend((15..40).rev().map(|v| format!("/usr/bin/clang-{v}")));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let extra = std::env::split_paths(&path).filter(|dir| dir.is_absolute()).map(|dir| dir.join("clang"));
    let found = names.into_iter().map(PathBuf::from).chain(extra).find(|file| {
        let out = Command::new(file).arg("-v").output();
        let text = out.map(|o| String::from_utf8_lossy(&o.stderr).into_owned()).unwrap_or_default();
        let major = text.split_once("clang version ").and_then(|t| t.1.split('.').next()?.parse::<u32>().ok());
        major.is_some_and(|m| m >= 15)
    });
    if found.is_none() {
        eprintln!("no Clang 15 or newer: skipped");
    }
    found
}

/// The C++ driver of `clang`.
fn clang_cxx(clang: &Path) -> PathBuf {
    let name = clang.file_name().unwrap().to_str().unwrap();
    clang.with_file_name(if name == "cc" { "c++".to_string() } else { name.replacen("clang", "clang++", 1) })
}

/// The compiler of the tests: notes each run, then is Clang. With `TEST_MEET`,
/// the preprocessing and the run that writes LLVM IR each wait for the other
/// to have started. `TEST_FIRST` names the one that is done, and then renames
/// `new.h` to `h.h`, before the other starts. `TEST_HANG` names one that never
/// ends by itself.
const COUNTER: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
static void wait_for(const char *line) {
    for (int i = 0; i < 2000; i++) {
        char text[4096];
        FILE *f = fopen("RUNS", "r");
        size_t n = f ? fread(text, 1, sizeof text - 1, f) : 0;
        if (f) fclose(f);
        text[n] = 0;
        if (strstr(text, line)) return;
        usleep(5000);
    }
    exit(99);
}
static void note(const char *line) { FILE *f = fopen("RUNS", "a"); fprintf(f, "%s\n", line); fclose(f); }
int main(int argc, char **argv) {
    const char *kind = "other";
    int verbose = 0, resolve = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v")) verbose = 1;
        if (!strcmp(argv[i], "-###")) resolve = 1;
        if (!strcmp(argv[i], "-E")) kind = "preprocess";
        if (!strcmp(argv[i], "-emit-llvm")) kind = "ir";
        if (!strcmp(argv[i], "-c")) kind = "compile";
        if (!strcmp(argv[i], "/dev/null")) { kind = verbose ? "dirs" : "probe"; break; }
    }
    if (resolve) kind = "resolve";
    if (getenv("TEST_DRIVER_QUERIES") && argc == 2 &&
        (verbose || !strncmp(argv[1], "-print-prog-name=", 17))) kind = argv[1];
    int ir = !strcmp(kind, "ir"), side = ir || !strcmp(kind, "preprocess");
    const char *first = getenv("TEST_FIRST"), *hang = getenv("TEST_HANG");
    if (side && first && strcmp(first, kind)) wait_for("edited");
    note(kind);
    if (getenv("TEST_DRIVER_FAIL") && !strcmp(kind, "-v")) return 70;
    const char *replace = getenv("TEST_DRIVER_REPLACE");
    if (replace && !strcmp(kind, replace)) rename("replacement", argv[0]);
    const char *helper = getenv("TEST_HELPER_ANSWER");
    if (helper && !strcmp(kind, "-print-prog-name=cc1")) {
        fputs(helper, stdout);
        return getenv("TEST_HELPER_FAIL") ? 70 : 0;
    }
    if (side && getenv("TEST_MEET")) wait_for(ir ? "preprocess" : "ir");
    if (hang && !strcmp(hang, kind)) for (int i = 0; i < 60; i++) sleep(1);
    argv[0] = "CLANG";
    if (first && !strcmp(first, kind) && !access("new.h", F_OK)) {
        int status = 1;
        pid_t pid = fork();
        if (!pid) { execv(argv[0], argv); _exit(127); }
        waitpid(pid, &status, 0);
        rename("new.h", "h.h");
        note("edited");
        return status != 0;
    }
    execv(argv[0], argv);
    return 127;
}
"#;

struct Fixture {
    dir: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Fixture {
    /// `cc` and `c++` are aliases of forge, and the compilers behind them
    /// programs that note each run and call Clang.
    fn new(name: &str) -> Option<Fixture> {
        let clang = clang()?;
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("forge-cc-{}-{id}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for d in ["home/cache/native-wrappers/x", "tools", "src"] {
            fs::create_dir_all(dir.join(d)).unwrap();
        }
        let dir = dir.canonicalize().unwrap();
        for (name, driver) in [("cc", clang.clone()), ("c++", clang_cxx(&clang))] {
            symlink(FORGE, dir.join("home/cache/native-wrappers/x").join(name)).unwrap();
            let counter = dir.join("counter.c");
            let text = COUNTER.replace("RUNS", &dir.join("runs").display().to_string()).replace("CLANG", &driver.display().to_string());
            fs::write(&counter, text).unwrap();
            assert!(Command::new(&clang).arg(&counter).arg("-o").arg(dir.join("tools").join(name)).status().unwrap().success());
        }
        fs::write(dir.join("src/add.c"), ADD).unwrap();
        fs::write(dir.join("src/asm.c"), asm()).unwrap();
        Some(Fixture { dir })
    }

    fn src(&self, name: &str) -> PathBuf {
        self.dir.join("src").join(name)
    }

    fn command(&self, program: impl AsRef<Path>, envs: &[(&str, &str)]) -> Command {
        let mut cmd = Command::new(program.as_ref());
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy().into_owned();
            if ["FORGE_", "__FORGE_", "CARGO_", "CC", "CXX", "HOST_C", "TARGET_C", "CFLAGS"].iter().any(|p| text.starts_with(p)) || text == "OUT_DIR" {
                cmd.env_remove(name);
            }
        }
        let dirs = [self.dir.join("home/cache/native-wrappers/x"), self.dir.join("tools"), "/usr/bin".into(), "/bin".into()];
        cmd.current_dir(self.dir.join("src"))
            .env("PATH", std::env::join_paths(dirs).unwrap())
            .env("PWD", self.dir.join("src"))
            .env("FORGE_HOME", self.dir.join("home"))
            .env("__FORGE_SESSION", self.dir.join("session"))
            .envs(envs.iter().copied());
        cmd
    }

    /// The alias, as a build script runs it. `mode`: `__FORGE_CC`.
    fn cc(&self, mode: &str, args: &[&str], envs: &[(&str, &str)]) -> Output {
        self.alias("cc", mode, args, envs)
    }

    fn alias(&self, name: &str, mode: &str, args: &[&str], envs: &[(&str, &str)]) -> Output {
        // Sources written just now are not stored where times are coarse.
        std::thread::sleep(Duration::from_millis(60));
        let mut cmd = self.command(self.dir.join("home/cache/native-wrappers/x").join(name), envs);
        cmd.env("__FORGE_NATIVE_STORE", self.dir.join("home/native-cache"));
        if !mode.is_empty() {
            cmd.env("__FORGE_CC", mode);
        }
        cmd.args(args).output().unwrap()
    }

    fn ok(&self, mode: &str, args: &[&str], envs: &[(&str, &str)]) -> Output {
        let out = self.cc(mode, args, envs);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        out
    }

    fn cxx_ok(&self, mode: &str, args: &[&str], envs: &[(&str, &str)]) -> Output {
        let out = self.alias("c++", mode, args, envs);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        out
    }

    /// What ran since the last call: preprocessings, LLVM IR, compilations.
    fn runs(&self) -> [usize; 3] {
        let text = fs::read_to_string(self.dir.join("runs")).unwrap_or_default();
        let _ = fs::remove_file(self.dir.join("runs"));
        ["preprocess", "ir", "compile"].map(|kind| text.lines().filter(|l| *l == kind).count())
    }

    /// Every run of the compiler since the last call, sorted.
    fn all_runs(&self) -> Vec<String> {
        let text = fs::read_to_string(self.dir.join("runs")).unwrap_or_default();
        let _ = fs::remove_file(self.dir.join("runs"));
        let mut runs: Vec<String> = text.lines().map(str::to_string).collect();
        runs.sort_unstable();
        runs
    }

    /// The next call is the first of a build on another machine: nothing is
    /// in the cache, and no compiler was asked anything.
    fn forget(&self) {
        for name in ["home/native-cache", "home/cache/native-compiler-probes", "session"] {
            let _ = fs::remove_dir_all(self.dir.join(name));
            let _ = fs::remove_file(self.dir.join(name));
        }
        let others = fs::read_dir(&self.dir).unwrap().map(|e| e.unwrap().path());
        for memo in others.filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("session")) {
            let _ = fs::remove_file(&memo).or_else(|_| fs::remove_dir_all(&memo));
        }
    }

    /// The names of the files of the object cache: the keys are in them.
    fn stored(&self) -> Vec<PathBuf> {
        let (mut dirs, mut files) = (vec![self.dir.join("home/native-cache")], Vec::new());
        while let Some(dir) = dirs.pop() {
            for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() { dirs.push(path) } else { files.push(path) }
            }
        }
        files.sort_unstable();
        files
    }

    /// No file of a compilation that is over is next to its object.
    fn assert_clean(&self) {
        let names = fs::read_dir(self.dir.join("src")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned());
        let left: Vec<String> = names.filter(|n| n.starts_with(".forge-tmp")).collect();
        assert!(left.is_empty(), "{left:?}");
    }

    /// The session's log since the last call.
    fn log(&self) -> Vec<String> {
        let text = fs::read_to_string(self.dir.join("session")).unwrap_or_default();
        let _ = fs::remove_file(self.dir.join("session"));
        text.lines().map(str::to_string).collect()
    }

    fn payload(&self, object: &str) -> Option<Vec<u8>> {
        forge::read_ir_payload(&fs::read(self.src(object)).unwrap()).map(<[u8]>::to_vec)
    }

    /// Links `objects` with a `main` that returns `expr`, which must be 0.
    fn run_with(&self, objects: &[&str], decl: &str, expr: &str) -> Vec<u8> {
        fs::write(self.src("main.c"), format!("{decl}\nint main(void) {{ return {expr}; }}\n")).unwrap();
        let exe = self.src("main");
        let out = self.command(self.dir.join("tools/cc"), &[]).args(["main.c", "-o", "main"]).args(objects).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(Command::new(&exe).status().unwrap().code(), Some(0), "{expr}");
        self.runs();
        fs::read(exe).unwrap()
    }
}

fn has_payload(bytes: &[u8]) -> bool {
    bytes.windows(MAGIC.len()).any(|w| w == MAGIC)
}

#[test]
fn the_default_mode_is_the_cache_as_it_was() {
    let Some(f) = Fixture::new("default") else { return };
    let args = ["-O2", "-c", "add.c", "-o", "add.o"];
    f.ok("", &args, &[]);
    assert_eq!(f.runs(), [1, 0, 1]);
    assert_eq!(f.payload("add.o"), None);
    // What the user's variables say is not in the key.
    let all = [("FORGE_CC", "forge"), ("FORGE_CC_EMBED_IR", "0"), ("FORGE_CC_CLANG", "/x"), ("FORGE_CC_ALLOW", "ring"), ("FORGE_CC_TIMEOUT", "0")];
    f.ok("", &args, &all);
    assert_eq!(f.runs(), [0, 0, 0]);
    assert_eq!(f.log(), ["cc-miss\tadd.c\t0\t0\t", "cc-hit\tadd.c\t0\t0\t"]);
    // Forge's object is another, and does not take the place of this one.
    f.ok("forge", &args, &[]);
    assert_eq!(f.runs(), [1, 1, 0]);
    f.ok("", &args, &[]);
    assert_eq!((f.runs(), f.payload("add.o")), ([0, 0, 0], None));
}

#[test]
fn forge_compiles_c_and_keeps_its_module() {
    let Some(f) = Fixture::new("forge") else { return };
    let args = ["-O2", "-c", "add.c", "-o", "add.o"];
    f.ok("forge", &args, &[]);
    assert_eq!(f.runs(), [1, 1, 0]);
    let payload = f.payload("add.o").unwrap();
    assert!(payload.starts_with(MAGIC));
    let exe = f.run_with(&["add.o"], "int add(int, int);", "add(2, 3) - 5");
    assert!(!has_payload(&exe), "the linker must leave the payload out");

    // The second compilation is a hit in direct mode, in another place too.
    for output in ["add.o", "other.o"] {
        f.ok("forge", &["-O2", "-c", "add.c", "-o", output], &[]);
        assert_eq!((f.runs(), f.payload(output)), ([0, 0, 0], Some(payload.clone())));
    }
    assert_eq!(f.log(), ["cc-forge\tadd.c\t0\t0\t", "cc-hit\tadd.c\t0\t0\t", "cc-hit\tadd.c\t0\t0\t"]);

    // Without the module it is another object.
    f.ok("forge\tembed-ir=0", &args, &[]);
    assert_eq!((f.runs(), f.payload("add.o")), ([1, 1, 0], None));
    f.run_with(&["add.o"], "int add(int, int);", "add(2, 3) - 5");
}

#[test]
fn joined_objects_keep_every_module() {
    let Some(f) = Fixture::new("joined") else { return };
    fs::write(f.src("sub.c"), "static int twice(int a) { return 2 * a; }\nint sub(int a, int b) { return twice(a) - a - b; }\n").unwrap();
    for name in ["add", "sub"] {
        f.ok("forge", &["-O2", "-c", &format!("{name}.c"), "-o", &format!("{name}.o")], &[]);
    }
    assert!(Command::new("ld").args(["-r", "add.o", "sub.o", "-o", "both.o"]).current_dir(f.dir.join("src")).status().unwrap().success());
    let payload = f.payload("both.o");
    // Apple's linker leaves debug sections out of the object it makes, and
    // the payload with them: such an object is like the C compiler's.
    assert_eq!(payload.is_none(), cfg!(target_os = "macos"));
    if let Some(payload) = payload {
        let sidecars = forge::ir::c_payload::sidecars(&payload).unwrap();
        let modules: Vec<_> = sidecars.into_iter().map(|(_, s)| forge::ir::c_payload::read_module(s).unwrap()).collect();
        assert_eq!(modules.len(), 2);
        assert!(modules.iter().any(|m| m.decls.func_by_name("add").is_some()));
        assert!(modules.iter().any(|m| m.decls.func_by_name("sub").is_some() && m.decls.func_by_name("twice").is_some()));
    }
    f.runs();
    f.run_with(&["both.o"], "int add(int, int), sub(int, int);", "add(2, 3) - sub(9, 4)");
}

#[test]
fn unsupported_sources_go_to_the_compiler_and_are_remembered() {
    let Some(f) = Fixture::new("asm") else { return };
    let args = ["-O2", "-c", "asm.c", "-o", "asm.o"];
    let out = f.ok("forge", &args, &[("FORGE_VERBOSE", "1")]);
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(text.starts_with("forge cc: asm.c: fallback (unsupported: inline-asm"), "{text}");
    // Both preprocessings are the cache's: one for each object.
    assert_eq!(f.runs(), [2, 1, 1]);
    let log = f.log();
    assert_eq!(log.len(), 2, "{log:?}");
    assert!(log[0].starts_with("cc-fallback\tasm.c\tunsupported: inline-asm"), "{log:?}");
    assert_eq!(log[1], "cc-miss\tasm.c\t0\t0\t");
    f.run_with(&["asm.o"], "int one(void);", "one() - 1");

    // Nothing runs the next time, and in silence.
    let out = f.ok("forge", &args, &[]);
    assert!(out.stderr.is_empty());
    assert_eq!(f.runs(), [0, 0, 0]);
    let log = f.log();
    assert!(log[0].starts_with("cc-fallback\tasm.c\tknown bad: unsupported: inline-asm"), "{log:?}");
    assert_eq!(log[1], "cc-hit\tasm.c\t0\t0\t");

    // The record is of this source.
    fs::write(f.src("asm.c"), "int one(void) { return 1; }\n").unwrap();
    f.ok("forge", &args, &[]);
    assert_eq!(f.runs(), [1, 1, 0]);
    assert!(f.payload("asm.o").is_some());
}

#[test]
fn a_timeout_is_a_fallback() {
    let Some(f) = Fixture::new("timeout") else { return };
    let args = ["-O2", "-c", "add.c", "-o", "add.o"];
    f.ok("forge", &args, &[("FORGE_CC_TIMEOUT", "0")]);
    assert_eq!(f.runs(), [2, 1, 1]);
    assert!(f.log()[0].starts_with("cc-fallback\tadd.c\ttimeout"));
    f.run_with(&["add.o"], "int add(int, int);", "add(2, 3) - 5");
    f.ok("forge", &args, &[("FORGE_CC_TIMEOUT", "0")]);
    assert_eq!(f.runs(), [0, 0, 0]);
    assert!(f.log()[0].starts_with("cc-fallback\tadd.c\tknown bad: timeout"));
    // With more time it is tried again, and what comes of it is for all.
    f.ok("forge", &args, &[]);
    assert_eq!((f.runs(), f.log()), ([1, 1, 0], vec!["cc-forge\tadd.c\t0\t0\t".to_string()]));
    assert!(f.payload("add.o").is_some());
    f.ok("forge", &args, &[("FORGE_CC_TIMEOUT", "0")]);
    assert_eq!((f.runs(), f.log()), ([0, 0, 0], vec!["cc-hit\tadd.c\t0\t0\t".to_string()]));

    // A compilation that is still running is left behind.
    let many: String = (0..2000).map(|i| format!("int f{i}(int *p, int n) {{ int s = {i}; for (int i = 0; i < n; i++) s += p[i] * i; return s; }}\n")).collect();
    fs::write(f.src("many.c"), many).unwrap();
    f.ok("forge", &["-O2", "-c", "many.c", "-o", "many.o"], &[("FORGE_CC_TIMEOUT", "0.001")]);
    assert_eq!(f.runs(), [2, 1, 1]);
    let log = f.log();
    assert!(log[0].starts_with("cc-fallback\tmany.c\ttimeout: more than 0.001 s") && log[1].starts_with("cc-miss\t"), "{log:?}");
    f.assert_clean();
    f.run_with(&["many.o"], "int f7(int *, int);", "f7(0, 0) - 7");
}

/// Cargo's jobserver has as many tokens after a timeout as before it,
/// whatever the threads that were left behind held.
#[test]
fn a_timeout_keeps_no_token_of_the_jobserver() {
    use std::io::{Read as _, Write as _};
    use std::os::unix::fs::OpenOptionsExt as _;
    let Some(f) = Fixture::new("jobserver") else { return };
    let fifo = f.dir.join("jobserver");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let mut server = fs::File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&fifo).unwrap();
    server.write_all(b"++++").unwrap();
    let auth = format!("-j --jobserver-fds=fifo:{0} --jobserver-auth=fifo:{0}", fifo.display());
    let many: String = (0..3000).map(|i| format!("int f{i}(int *p, int n) {{ int s = {i}; for (int i = 0; i < n; i++) s += p[i] * i; return s; }}\n")).collect();
    fs::write(f.src("many.c"), many).unwrap();
    let mut timeouts = 0;
    for ms in (50..1000).step_by(50) {
        let limit = format!("0.{ms:03}");
        f.ok("forge", &["-O2", "-c", "many.c", "-o", "many.o"], &[("FORGE_CC_TIMEOUT", &limit), ("CARGO_MAKEFLAGS", &auth), ("FORGE_CODEGEN_THREADS", "4")]);
        let mut tokens = [0; 8];
        assert_eq!(server.read(&mut tokens).unwrap_or(0), 4, "after {limit} s");
        f.assert_clean();
        server.write_all(&tokens[..4]).unwrap();
        if f.log()[0].starts_with("cc-forge\t") {
            break;
        }
        timeouts += 1;
    }
    assert!(timeouts > 0);
    f.runs();
    f.run_with(&["many.o"], "int f7(int *, int);", "f7(0, 0) - 7");
}

#[test]
fn errors_and_warnings_are_the_compiler_s() {
    let Some(f) = Fixture::new("errors") else { return };
    fs::write(f.src("bad.c"), "int f(void) { return x; }\n").unwrap();
    let args = ["-O2", "-c", "bad.c", "-o", "bad.o"];
    let expected = f.command(f.dir.join("tools/cc"), &[]).args(args).output().unwrap();
    let found = f.cc("forge", &args, &[]);
    assert_eq!((found.status.code(), &found.stdout, &found.stderr), (expected.status.code(), &expected.stdout, &expected.stderr));
    assert!(!expected.status.success() && !f.src("bad.o").exists());

    fs::write(f.src("warn.c"), "int f(void) { int unused; return 1; }\n").unwrap();
    let args = ["-O2", "-Wall", "-c", "warn.c", "-o", "warn.o"];
    let expected = f.command(f.dir.join("tools/cc"), &[]).args(args).output().unwrap();
    for _ in 0..2 {
        // Compiled, then from the cache.
        assert_eq!(f.ok("forge", &args, &[]).stderr, expected.stderr);
        assert!(f.payload("warn.o").is_some());
    }
}

/// A build script with `-flto` gets an object for any linker, which is not the
/// one of the same command without it.
#[test]
fn link_time_optimization_of_build_scripts_has_native_objects() {
    let Some(f) = Fixture::new("lto") else { return };
    let compile = |mode: &str, lto: &[&str]| {
        f.ok(mode, &[&["-O2"], lto, &["-c", "add.c", "-o", "add.o"]].concat(), &[]);
        f.runs()
    };
    assert_eq!(compile("forge", &[]), [1, 1, 0]);
    let payload = f.payload("add.o").unwrap();
    assert_eq!(compile("forge", &["-flto"]), [1, 1, 0]);
    assert_eq!(f.payload("add.o"), Some(payload));
    f.run_with(&["add.o"], "int add(int, int);", "add(2, 3) - 5");
    assert_eq!(compile("forge", &["-flto"]), [0, 0, 0]);
    assert_eq!(compile("forge", &["-flto=thin"]), [1, 1, 0]);
    assert_eq!(compile("forge", &["-flto=thin", "-fno-lto"]), [0, 0, 0]);
    // The compiler's own, with LLVM bitcode: no IR in the objects, another
    // language, and options of LLVM's optimization.
    let bitcode = |args: &[&str]| {
        assert_eq!(f.runs()[..2], [0, 0], "{args:?}");
        let object = fs::read(f.src("add.o")).unwrap();
        object.starts_with(b"BC\xc0\xde") || object.starts_with(b"\xde\xc0\x17\x0b")
    };
    for (mode, args) in [("forge\tembed-ir=0", &["-flto"][..]), ("cache", &["-flto"]), ("forge", &["-flto=thin", "-fsplit-lto-unit"])] {
        f.ok(mode, &[&["-O2"], args, &["-c", "add.c", "-o", "add.o"]].concat(), &[]);
        assert!(bitcode(args), "{mode} {args:?}");
    }
    f.cxx_ok("forge", &["-O2", "-flto", "-c", "-x", "c++", "add.c", "-o", "add.o"], &[]);
    assert!(bitcode(&["-x", "c++"]));
}

#[test]
fn other_commands_are_not_forge_s() {
    let Some(f) = Fixture::new("others") else { return };
    fs::write(f.src("x.cpp"), "int f() { return 1; }\n").unwrap();
    fs::write(f.src("y.S"), "").unwrap();
    for args in [&["-O0", "-c", "add.c", "-o", "o"][..], &["-c", "add.c", "-o", "o"], &["-O2", "-c", "x.cpp", "-o", "o"], &["-O2", "-c", "y.S", "-o", "o"], &["-O2", "-x", "c++", "-c", "add.c", "-o", "o"]] {
        f.ok("forge", args, &[]);
        assert_eq!(f.runs()[1..], [0, 1], "{args:?}");
        assert!(f.log().iter().all(|l| l.starts_with("cc-miss\t")), "{args:?}");
    }
    let many = ["-O2", "-c", "add.c", "asm.c"];
    f.ok("forge", &many, &[]);
    assert_eq!((f.runs(), f.log().len()), ([0, 0, 1], 0));
}

#[test]
fn dependency_files_are_those_of_the_compiler() {
    let Some(f) = Fixture::new("depfile") else { return };
    fs::write(f.src("h.h"), "#define ONE 1\n").unwrap();
    fs::write(f.src("dep.c"), "#include \"h.h\"\n#include <stddef.h>\nint one(void) { return ONE; }\n").unwrap();
    let args = ["-O2", "-MD", "-MF", "dep.d", "-MT", "dep.o", "-c", "dep.c", "-o", "dep.o"];
    f.command(f.dir.join("tools/cc"), &[]).args(args).status().unwrap();
    let expected = fs::read_to_string(f.src("dep.d")).unwrap();
    assert!(expected.contains("h.h"));
    for _ in 0..2 {
        fs::remove_file(f.src("dep.d")).unwrap();
        f.ok("forge", &args, &[]);
        assert_eq!(fs::read_to_string(f.src("dep.d")).unwrap(), expected);
    }
    assert_eq!(f.log(), ["cc-forge\tdep.c\t0\t0\t", "cc-hit\tdep.c\t0\t0\t"]);
    // A header that changed is another source.
    fs::write(f.src("h.h"), "#define ONE 2\n").unwrap();
    f.ok("forge", &args, &[]);
    f.run_with(&["dep.o"], "int one(void);", "one() - 2");
}

/// One thread, so that Clang is asked one thing after the other.
const IN_TURN: (&str, &str) = ("FORGE_CODEGEN_THREADS", "1");
/// Threads to spare.
const AHEAD: (&str, &str) = ("FORGE_CODEGEN_THREADS", "4");
/// Fails unless the two runs of Clang overlap.
const MEET: (&str, &str) = ("TEST_MEET", "1");

#[test]
fn llvm_ir_written_ahead_gives_the_same_objects_keys_and_files() {
    let Some(f) = Fixture::new("ahead") else { return };
    fs::write(f.src("with space.h"), "#define TWO 2\n").unwrap();
    fs::write(f.src("h.h"), "#include \"with space.h\"\nstatic inline int one(void) { int unused; return 1; }\n").unwrap();
    fs::write(f.src("a.c"), "#include \"h.h\"\n#include <stddef.h>\nint f(int *p, int n) { int s = TWO; for (int i = 0; i < n; i++) s += p[i] * one(); return s; }\n").unwrap();
    for options in [&["-O2", "-Wall"][..], &["-O3", "-g", "-fPIC"], &["-Os", "-MD", "-MF", "a.d", "-MT", "a.o"], &["-O1", "-std=c11", "-DX=1"]] {
        let args = [options, &["-c", "a.c", "-o", "a.o"]].concat();
        let direct = f.command(f.dir.join("tools/cc"), &[]).args(&args).output().unwrap();
        let depfile = fs::read(f.src("a.d")).ok();
        f.all_runs();
        let mut seen = Vec::new();
        for envs in [&[IN_TURN][..], &[AHEAD, MEET]] {
            f.forget();
            let _ = fs::remove_file(f.src("a.d"));
            let out = f.ok("forge", &args, envs);
            assert_eq!((f.runs(), &out.stderr), ([1, 1, 0], &direct.stderr), "{options:?} {envs:?}");
            assert_eq!(fs::read(f.src("a.d")).ok(), depfile, "{options:?} {envs:?}");
            assert_eq!(f.log(), ["cc-forge\ta.c\t0\t0\t"]);
            f.assert_clean();
            seen.push((fs::read(f.src("a.o")).unwrap(), f.stored()));
            // What one way stored is there for the other one.
            for envs in [IN_TURN, AHEAD] {
                fs::remove_file(f.src("a.o")).unwrap();
                f.ok("forge", &args, &[envs]);
                assert_eq!((f.runs(), fs::read(f.src("a.o")).unwrap() == seen.last().unwrap().0), ([0, 0, 0], true), "{options:?}");
            }
            f.log();
        }
        assert!(seen[0].1.len() > 1 && seen[0] == seen[1], "{options:?}: {:?} {:?}", seen[0].1, seen[1].1);
        let _ = fs::remove_file(f.src("a.d"));
    }
}

/// Direct mode misses for a comment, and the preprocessed source is the same:
/// the LLVM IR is not needed, and nobody waits for it.
#[test]
fn a_hit_stops_the_clang_that_writes_llvm_ir() {
    use std::io::{Read as _, Write as _};
    use std::os::unix::fs::OpenOptionsExt as _;
    let Some(f) = Fixture::new("cancel") else { return };
    let args = ["-O2", "-MD", "-MF", "add.d", "-MT", "add.o", "-c", "add.c", "-o", "add.o"];
    f.ok("forge", &args, &[]);
    let object = fs::read(f.src("add.o")).unwrap();
    assert_eq!(f.runs(), [1, 1, 0]);
    fs::write(f.src("add.c"), format!("{} // A comment.\n", ADD.trim_end())).unwrap();
    let fifo = f.dir.join("jobserver");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let mut server = fs::File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&fifo).unwrap();
    server.write_all(b"++").unwrap();
    let auth = format!("-j --jobserver-fds=fifo:{0} --jobserver-auth=fifo:{0}", fifo.display());
    let start = std::time::Instant::now();
    f.ok("forge", &args, &[AHEAD, MEET, ("TEST_HANG", "ir"), ("CARGO_MAKEFLAGS", &auth)]);
    assert!(start.elapsed() < Duration::from_secs(30), "{:?}", start.elapsed());
    assert_eq!((f.runs(), f.log().last().unwrap().as_str()), ([1, 1, 0], "cc-hit\tadd.c\t0\t0\t"));
    assert!(fs::read(f.src("add.o")).unwrap() == object && f.src("add.d").exists());
    f.assert_clean();
    let mut tokens = [0; 4];
    assert_eq!(server.read(&mut tokens).unwrap_or(0), 2, "a token of the jobserver is missing");
}

/// A header changes while Clang preprocesses the source for the key and writes
/// its LLVM IR. The object of one header never gets the key of the other one.
#[test]
fn a_header_that_changes_meanwhile_is_not_stored_as_another() {
    let Some(f) = Fixture::new("changes") else { return };
    fs::write(f.src("dep.c"), "#include \"h.h\"\nint value(void) { return VALUE; }\n").unwrap();
    let args = ["-O2", "-c", "dep.c", "-o", "dep.o"];
    let header = |name: &str, value: i32| fs::write(f.src(name), format!("#define VALUE {value}\n")).unwrap();
    let value = |value: i32| drop(f.run_with(&["dep.o"], "int value(void);", &format!("value() - {value}")));
    for (first, envs) in [("ir", AHEAD), ("preprocess", AHEAD), ("preprocess", IN_TURN)] {
        f.forget();
        header("h.h", 1);
        header("new.h", 2);
        // The object of this time is that of the second header: both were there.
        f.ok("forge", &args, &[envs, ("TEST_FIRST", first)]);
        assert!(!f.src("new.h").exists());
        f.all_runs();
        value(2);
        f.assert_clean();
        // From here on each header has its own, with or without the cache.
        for n in [2, 1, 2, 1] {
            header("h.h", n);
            f.ok("forge", &args, &[envs]);
            value(n);
        }
    }
}

/// Clang fails on a header that is not complete yet, and the preprocessing
/// for the key reads the complete one: the source is not one that Forge must
/// leave to the C compiler.
#[test]
fn an_error_of_a_half_written_header_is_not_remembered() {
    let Some(f) = Fixture::new("half") else { return };
    fs::write(f.src("dep.c"), "#include \"h.h\"\nint value(void) { return VALUE; }\n").unwrap();
    fs::write(f.src("h.h"), "enum { VALUE =").unwrap();
    fs::write(f.src("new.h"), "enum { VALUE = 3 };\n").unwrap();
    let args = ["-O2", "-c", "dep.c", "-o", "dep.o"];
    f.ok("forge", &args, &[AHEAD, ("TEST_FIRST", "ir")]);
    assert_eq!(f.log(), ["cc-forge\tdep.c\t0\t0\t"]);
    f.assert_clean();
    f.all_runs();
    f.run_with(&["dep.o"], "int value(void);", "value() - 3");
    f.ok("forge", &args, &[]);
    assert!(!f.log()[0].starts_with("cc-fallback") && f.payload("dep.o").is_some());
}

#[test]
fn compilers_are_asked_what_they_know_once() {
    let Some(f) = Fixture::new("probes") else { return };
    let file = f.dir.join("home/cache/native-compiler-probes");
    let count = |kind: &str, runs: &[String]| runs.iter().filter(|r| *r == kind).count();
    let args = ["-O2", "-c", "add.c", "-o", "add.o"];
    // As it always was: once per build, and nothing is kept.
    for _ in 0..2 {
        let _ = fs::remove_dir_all(f.dir.join("home/native-cache"));
        f.ok("", &args, &[]);
        let runs = f.all_runs();
        assert!(!file.exists());
        if cfg!(target_os = "macos") {
            assert_eq!(runs, ["compile", "dirs", "other", "preprocess", "probe", "probe"]);
        } else {
            assert_eq!((count("probe", &runs), count("dirs", &runs), count("ir", &runs)), (2, 1, 0), "{runs:?}");
        }
        f.forget();
    }
    let mut seen = Vec::new();
    for (probes, envs) in [(2, AHEAD), (0, AHEAD), (0, IN_TURN)] {
        let _ = fs::remove_dir_all(f.dir.join("home/native-cache"));
        let kept = fs::read(&file).ok();
        f.log();
        f.forget();
        if let Some(kept) = &kept {
            fs::write(&file, kept).unwrap();
        }
        f.ok("forge", &args, &[envs]);
        let runs = f.all_runs();
        assert_eq!((count("probe", &runs), count("dirs", &runs)), (probes, 1), "{runs:?}");
        seen.push((fs::read(&file).unwrap(), f.stored()));
    }
    assert!(seen[0] == seen[1] && seen[1] == seen[2]);
    // The record is of that compiler.
    f.forget();
    fs::write(&file, "0".repeat(64) + "\n").unwrap();
    f.ok("forge", &args, &[]);
    assert_eq!((count("probe", &f.all_runs()), fs::read_to_string(&file).unwrap().lines().count()), (2, 2));
}

#[test]
fn constant_time_crates_stay_with_the_compiler() {
    let Some(f) = Fixture::new("denied") else { return };
    let args = ["-O2", "-c", "add.c", "-o", "add.o"];
    f.ok("forge", &args, &[("CARGO_PKG_NAME", "ring")]);
    assert_eq!((f.runs()[1..].to_vec(), f.payload("add.o")), (vec![0, 1], None));
    assert!(f.log()[0].starts_with("cc-fallback\tadd.c\tring has constant-time code"));
    f.ok("forge\tallow=aws-lc-sys", &args, &[("CARGO_PKG_NAME", "ring")]);
    assert_eq!(f.payload("add.o"), None);
    f.ok("forge\tallow=ring", &args, &[("CARGO_PKG_NAME", "ring")]);
    assert!(f.payload("add.o").is_some());
}

#[test]
fn the_cc_command_chooses_the_compiler() {
    let Some(f) = Fixture::new("command") else { return };
    let compile = |flags: &[&str], rest: &[&str], envs: &[(&str, &str)]| {
        std::thread::sleep(Duration::from_millis(60));
        let cc = f.dir.join("tools/cc");
        let envs = [&[("CC", cc.to_str().unwrap())], envs].concat();
        f.command(FORGE, &envs).arg("cc").args(flags).arg("--").args(rest).output().unwrap()
    };
    let args = ["-O2", "-c", "add.c", "-o", "add.o"];
    let check = |out: Output, runs: [usize; 3], forge: bool, says: &str| {
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success() && text.contains(says) && text.is_empty() == says.is_empty(), "{text}");
        assert_eq!((f.runs(), f.payload("add.o").is_some()), (runs, forge));
        f.run_with(&["add.o"], "int add(int, int);", "add(2, 3) - 5");
    };
    check(compile(&["--clang"], &args, &[]), [1, 0, 1], false, "");
    check(compile(&["--forge", "--explain"], &args, &[]), [1, 1, 0], true, "add.c: compiled by Forge in ");
    check(compile(&["--clang", "--explain"], &args, &[]), [0, 0, 0], false, "add.c: object from the cache");
    check(compile(&["--auto"], &args, &[("FORGE_CC", "forge")]), [0, 0, 0], true, "");
    check(compile(&["--auto"], &args, &[]), [0, 0, 0], false, "");
    check(compile(&[], &args, &[("FORGE_CC", "off")]), [0, 0, 1], false, "");
    // With no setting at all the command is Forge's compiler.
    check(compile(&[], &args, &[]), [0, 0, 0], true, "");
    check(compile(&["--forge-mode=cache"], &args, &[("FORGE_CC", "forge")]), [0, 0, 0], false, "");
    check(compile(&["--forge-mode=off"], &args, &[("FORGE_CC", "forge")]), [0, 0, 1], false, "");
    // Its options can be anywhere, as a build system adds them.
    let with = [&args[..], &["--forge-explain", "--forge-no-embed-ir"]].concat();
    let out = f.command(FORGE, &[("CC", f.dir.join("tools/cc").to_str().unwrap())]).arg("cc").args(with).output().unwrap();
    check(out, [1, 1, 0], false, "add.c: compiled by Forge in ");
    let out = compile(&["--forge", "--explain"], &["-O2", "-c", "asm.c", "-o", "asm.o"], &[]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("asm.c: fallback (unsupported: inline-asm"), "{out:?}");
    // Everything else is the compiler's, with its status.
    assert!(compile(&["--forge"], &["--version"], &[]).status.success());
    assert!(!compile(&["--forge"], &["-O2", "-c", "absent.c", "-o", "absent.o"], &[]).status.success());
    for wrong in ["--forge-wrong", "--forge-mode=fast", "--forge-lto=thin", "--forge-frontend=/absent/clang"] {
        assert_eq!(compile(&[wrong], &args, &[]).status.code(), Some(2), "{wrong}");
    }
    assert_eq!(f.command(FORGE, &[]).args(["cc", "--forge"]).output().unwrap().status.code(), Some(2));
}

// ------------------------------------------------------------------- C++

/// Templates, an inline function with a guarded variable, a virtual table, and
/// a constructor that runs at the start.
const SHAPES: &str = r#"
struct Shape { virtual int area() const = 0; virtual ~Shape() {} };
template <class T> struct Square : Shape { T side; Square(T s) : side(s) {} int area() const override { return int(side * side); } };
int seed();
inline int &count() { static int n = seed(); return n; }
static struct Start { int n; Start() : n(count()) {} } start;
int area(const Shape &s) { return s.area() + start.n; }
extern "C" int both(int side) { Square<int> a(side); Square<double> b(side + 0.5); return area(a) + area(b); }
"#;

#[test]
fn forge_compiles_cxx_and_says_so_in_its_module() {
    let Some(f) = Fixture::new("cxx") else { return };
    fs::write(f.src("shapes.cpp"), SHAPES).unwrap();
    fs::write(f.src("seed.cpp"), "int seed() { return 7; }\n").unwrap();
    let args = ["-O2", "-fno-exceptions", "-c", "shapes.cpp", "-o", "shapes.o"];
    let check = || {
        f.cxx_ok("", &["-O2", "-c", "seed.cpp", "-o", "seed.o"], &[]);
        let library = if cfg!(target_os = "macos") { "-lc++" } else { "-lstdc++" };
        f.run_with(&["shapes.o", "seed.o", library], "int both(int);", "both(3) - 35");
        f.log();
    };
    // The C setting is C's alone.
    f.cxx_ok("forge", &args, &[]);
    assert_eq!((f.runs(), f.payload("shapes.o"), f.log()), ([1, 0, 1], None, vec!["cc-miss\tshapes.cpp\t0\t0\t".into()]));
    f.cxx_ok("cache\tcxx=forge", &args, &[]);
    assert_eq!((f.runs(), f.log()), ([1, 1, 0], vec!["cxx-forge\tshapes.cpp\t0\t0\t".into()]));
    let payload = f.payload("shapes.o").unwrap();
    let sidecars = forge::ir::c_payload::sidecars(&payload).unwrap();
    assert_eq!((sidecars.len(), sidecars[0].0), (1, forge::ir::c_payload::SourceLang::Cxx));
    let module = forge::ir::c_payload::read_module(sidecars[0].1).unwrap();
    assert!(module.decls.func_by_name("both").is_some());
    check();
    // A C file with the same setting is not Forge's.
    f.ok("cache\tcxx=forge", &["-O2", "-c", "add.c", "-o", "add.o"], &[]);
    assert_eq!(f.payload("add.o"), None);
    f.runs();
    f.log();
    f.cxx_ok("cache\tcxx=forge", &args, &[]);
    assert_eq!((f.runs(), f.payload("shapes.o").as_ref()), ([0, 0, 0], Some(&payload)));
    check();
}

/// Exceptions go between the objects of both compilers, and what Forge does not
/// compile of C++ stays with the compiler, for good.
#[test]
fn cxx_exceptions_are_forge_s_and_coroutines_are_not() {
    let Some(f) = Fixture::new("throws") else { return };
    let mode = "cache\tcxx=forge";
    fs::write(f.src("seed.cpp"), "int seed() { throw 7; }\n").unwrap();
    let throws = "int seed();\nextern \"C\" int run(int a) { try { if (a > 5) throw a; seed(); } catch (int b) { return b * 2; } return a; }\n";
    fs::write(f.src("throws.cpp"), throws).unwrap();
    fs::write(f.src("main.c"), "int run(int);\nint main(void) { return run(9) + run(3) - 32; }\n").unwrap();
    f.ok("", &["-O2", "-c", "main.c", "-o", "main.o"], &[]);
    let args = ["-O2", "-c", "throws.cpp", "-o", "throws.o"];
    f.log();
    f.runs();
    f.cxx_ok(mode, &args, &[]);
    assert_eq!((f.runs()[2], f.log()), (0, vec!["cxx-forge\tthrows.cpp\t0\t0\t".into()]));
    assert!(f.payload("throws.o").is_some());
    let clang = clang_cxx(&clang().unwrap());
    for mode in ["", mode] {
        f.cxx_ok(mode, &["-O2", "-c", "seed.cpp", "-o", "seed.o"], &[]);
        let link = Command::new(&clang).args(["main.o", "throws.o", "seed.o", "-o", "main"]).current_dir(f.dir.join("src")).status();
        assert!(link.unwrap().success() && Command::new(f.src("main")).status().unwrap().success(), "{mode}");
    }
    f.log();
    f.runs();

    let coroutine = "#include <coroutine>\nstruct Task { struct promise_type { Task get_return_object() { return {}; } std::suspend_never initial_suspend() { return {}; }\n\
        std::suspend_never final_suspend() noexcept { return {}; } void return_void() {} void unhandled_exception() {} }; };\nTask start(int *p) { *p = 1; co_return; }\n";
    fs::write(f.src("task.cpp"), coroutine).unwrap();
    let args = ["-std=c++20", "-O2", "-c", "task.cpp", "-o", "task.o"];
    let out = f.cxx_ok(mode, &args, &[("FORGE_VERBOSE", "1")]);
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(text.starts_with("forge c++: task.cpp: fallback (unsupported: "), "{text}");
    assert_eq!((f.runs()[1..].to_vec(), f.payload("task.o")), (vec![1, 1], None));
    assert!(f.log()[0].starts_with("cxx-fallback\ttask.cpp\tunsupported: "));
    // It is remembered, as with C.
    f.cxx_ok(mode, &args, &[]);
    assert_eq!(f.runs(), [0, 0, 0]);
}

#[test]
fn the_cxx_command_chooses_the_compiler() {
    let Some(f) = Fixture::new("cxx-command") else { return };
    fs::write(f.src("twice.cpp"), "template <class T> T twice(T v) { return v + v; }\nextern \"C\" int four(int a) { return twice(twice(a)); }\n").unwrap();
    let cxx = f.dir.join("tools/c++").into_os_string().into_string().unwrap();
    let args = ["-O2", "-c", "twice.cpp", "-o", "twice.o"];
    let compile = |command: &str, flags: &[&str], envs: &[(&str, &str)]| {
        std::thread::sleep(Duration::from_millis(60));
        let envs = [&[("CXX", &*cxx)], envs].concat();
        let out = f.command(FORGE, &envs).arg(command).args(flags).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let found = (f.runs(), f.payload("twice.o").is_some(), String::from_utf8(out.stderr).unwrap());
        f.run_with(&["twice.o"], "int four(int);", "four(3) - 12");
        found
    };
    assert_eq!(compile("c++", &["--forge-mode=cache"], &[]), ([1, 0, 1], false, String::new()));
    let (runs, forge, text) = compile("c++", &["--forge-explain"], &[]);
    assert!(runs == [1, 1, 0] && forge && text.contains("twice.cpp: compiled by Forge in "), "{runs:?} {text}");
    // `FORGE_CC` says nothing of C++.
    assert_eq!(compile("cxx", &[], &[("FORGE_CC", "cache")]), ([0, 0, 0], true, String::new()));
    assert_eq!(compile("c++", &[], &[("FORGE_CXX", "cache")]), ([0, 0, 0], false, String::new()));
    assert_eq!(compile("cxx", &[], &[("FORGE_CXX", "off")]), ([0, 0, 1], false, String::new()));
    for command in ["c++", "cxx"] {
        let help = f.command(FORGE, &[]).args([command, "--help"]).output().unwrap();
        assert!(help.status.success() && String::from_utf8_lossy(&help.stdout).contains("forge c++"));
        assert_eq!(f.command(FORGE, &[]).arg(command).output().unwrap().status.code(), Some(2));
    }
}

// ---------------------------------------------------------------- builds

/// A package whose build script compiles C with `$CC` or `cc`, and tells the
/// program whether the object is Forge's.
struct Project {
    f: Fixture,
}

impl Project {
    fn new(name: &str) -> Option<Project> {
        let f = Fixture::new(name)?;
        let dir = f.dir.join("proj");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(f.dir.join("cargo_home")).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
        fs::write(dir.join("add.c"), ADD).unwrap();
        let build = r#"
use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=add.c");
    println!("cargo:rerun-if-env-changed=CC");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or("cc".into());
    let status = Command::new(cc).args(["-O2", "-fPIC", "-c", "add.c", "-o"]).arg(out.join("add.o")).status().unwrap();
    assert!(status.success());
    let object = fs::read(out.join("add.o")).unwrap();
    let forge = object.windows(6).any(|w| w == b"\xffFCCIR");
    let _ = fs::remove_file(out.join("libadd.a"));
    assert!(Command::new("ar").arg("crs").arg(out.join("libadd.a")).arg(out.join("add.o")).status().unwrap().success());
    println!("cargo:rustc-env=BY={}", if forge { "forge" } else { "clang" });
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=add");
}
"#;
        fs::write(dir.join("build.rs"), build).unwrap();
        let main = "extern \"C\" { fn add(a: i32, b: i32) -> i32; }\nfn main() { println!(\"{} {}\", env!(\"BY\"), unsafe { add(2, 3) }); }\n";
        fs::write(dir.join("src/main.rs"), main).unwrap();
        Some(Project { f })
    }

    /// Builds, and returns what the program prints and what the build says.
    fn build(&self, envs: &[(&str, &str)]) -> (String, String) {
        // Seals and stamps need files older than the build.
        std::thread::sleep(Duration::from_millis(60));
        let cargo = Path::new(env!("CARGO"));
        let rustc = cargo.with_file_name("rustc");
        let mut cmd = self.f.command(FORGE, envs);
        let dirs = [self.f.dir.join("tools"), "/usr/bin".into(), "/bin".into()];
        let out = cmd
            .args(["build", "--llvm", "--offline"])
            .current_dir(self.f.dir.join("proj"))
            .env("PATH", std::env::join_paths(dirs).unwrap())
            .env("FORGE_CARGO", cargo)
            .env("FORGE_RUSTC", if rustc.is_file() { rustc } else { "rustc".into() })
            .env("CARGO_HOME", self.f.dir.join("cargo_home"))
            .env_remove("__FORGE_SESSION")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{text}");
        let program = self.f.dir.join("proj/target/debug/demo");
        assert!(!has_payload(&fs::read(&program).unwrap()));
        (String::from_utf8(Command::new(program).output().unwrap().stdout).unwrap(), text)
    }
}

#[test]
fn changing_the_setting_runs_build_scripts_again_after_a_seal() {
    let Some(p) = Project::new("seal") else { return };
    let seal = [("FORGE_FAST_NOOP", "1"), ("FORGE_TRACE", "front,noop")];
    let with = |more: &[(&'static str, &'static str)]| p.build(&[&seal[..], more].concat());
    assert_eq!(with(&[]).0, "clang 5\n");
    let sealed = (0..4).map(|_| with(&[]).1).collect::<Vec<_>>();
    assert!(sealed[3].contains("noop_seal_hit"), "{sealed:?}");
    p.f.runs();

    let (said, text) = with(&[("FORGE_CC", "forge")]);
    assert_eq!(said, "forge 5\n", "{text}");
    assert!(text.contains("; C: 1 object compiled by Forge, 0 left to the C compiler"), "{text}");
    assert_eq!(p.f.runs()[1..], [1, 0]);
    for _ in 0..4 {
        assert_eq!(with(&[("FORGE_CC", "forge")]).0, "forge 5\n");
    }
    assert!(with(&[("FORGE_CC", "forge")]).1.contains("noop_seal_hit"));

    // Back: `cache` is the same build as no setting.
    assert_eq!(with(&[]).0, "clang 5\n");
    for setting in [("FORGE_CC", "cache"), ("FORGE_CC_EMBED_IR", "0"), ("FORGE_CC_TIMEOUT", "1")] {
        let (said, text) = with(&[setting]);
        assert_eq!(said, "clang 5\n");
        assert!(!text.contains("Compiling demo"), "{setting:?}: {text}");
    }
    assert_eq!(p.f.runs(), [0, 0, 0]);
}

#[test]
fn compilers_given_by_path_or_by_target_are_wrapped() {
    let Some(p) = Project::new("explicit") else { return };
    let tools = p.f.dir.join("tools");
    for name in ["my-own-linux-gnu-gcc", "clang-99"] {
        symlink(tools.join("cc"), tools.join(name)).unwrap();
    }
    let path = tools.join("cc").into_os_string().into_string().unwrap();
    for cc in [&path, "my-own-linux-gnu-gcc", "clang-99"] {
        p.f.runs();
        assert_eq!(p.build(&[("FORGE_CC", "forge"), ("CC", cc)]).0, "forge 5\n", "{cc}");
        // Only a path needs an alias of its own (`.real` is in its directory).
        let own = fs::read_dir(p.f.dir.join("home/cache/native-wrappers")).unwrap().filter(|d| d.as_ref().unwrap().path().join(".real").exists());
        assert_eq!(own.count(), 1, "{cc}");
        // The default mode leaves the variable alone.
        assert_eq!(p.build(&[("CC", cc)]).0, "clang 5\n", "{cc}");
    }
    // `cc` has one path in every mode (`x` is the fixture's). When the path
    // of its compiler changes, CMake forgets the options of the build script.
    let dirs = fs::read_dir(p.f.dir.join("home/cache/native-wrappers")).unwrap().map(|d| d.unwrap().path());
    let (of_cc, others): (Vec<_>, Vec<_>) = dirs.filter(|d| !d.join(".real").exists() && !d.ends_with("x")).partition(|d| d.join("cc").exists());
    assert_eq!((of_cc.len(), others.len()), (1, 1), "{of_cc:?} {others:?}");
    // An alias is a compiler in any environment.
    assert!(p.f.command(others[0].join("clang-99"), &[]).arg("--version").output().unwrap().status.success());
    // The cache has no say without an alias.
    assert!(p.f.runs()[2] > 0);
}

#[test]
fn off_is_neither_forge_nor_the_cache() {
    let Some(p) = Project::new("off") else { return };
    assert_eq!(p.build(&[("FORGE_CC", "off")]).0, "clang 5\n");
    assert_eq!(p.f.runs(), [0, 0, 1]);
    assert!(!p.f.dir.join("home/native-cache").exists());
    // Forge needs the cache, and says so.
    let (said, text) = p.build(&[("FORGE_CC", "forge"), ("FORGE_NATIVE_CACHE", "0")]);
    assert_eq!(said, "clang 5\n");
    assert!(text.contains("note: FORGE_CC=forge needs the C object cache"), "{text}");
}

#[test]
fn doctor_says_what_writes_the_ir() {
    let Some(f) = Fixture::new("doctor") else { return };
    let doctor = |envs: &[(&str, &str)]| {
        let dirs = std::env::join_paths([f.dir.join("tools"), "/usr/bin".into(), "/bin".into()]).unwrap();
        let out = f.command(FORGE, envs).arg("doctor").env("PATH", dirs).env_remove("__FORGE_SESSION").output().unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
    };
    let line = |envs: &[(&str, &str)]| {
        let text = doctor(envs);
        text.lines().find(|l| l.contains("forge cc")).unwrap_or_else(|| panic!("{text}")).to_string()
    };
    let off = line(&[]);
    assert!(off.contains("pass") && off.contains("off (FORGE_CC=forge") && off.contains("Clang "), "{off}");
    let on = line(&[("FORGE_CC", "forge")]);
    assert!(on.contains("pass") && on.contains("on (FORGE_CC=forge)"), "{on}");
    assert!(line(&[("FORGE_CC", "frge")]).contains("warn"));
    // C++ has a line of its own.
    let cxx = |envs: &[(&str, &str)]| doctor(envs).lines().find(|l| l.contains("forge c++")).unwrap().to_string();
    assert!(cxx(&[("FORGE_CC", "forge")]).contains("off (FORGE_CXX=forge"));
    let on = cxx(&[("FORGE_CXX", "forge")]);
    assert!(on.contains("pass") && on.contains("on (FORGE_CXX=forge)"), "{on}");
}

// ------------------------------------------------- `forge cc` as a compiler

/// `forge cc` (or `forge c++`, `forge cxx`) in front of the fixture's compiler,
/// as a build system or a person runs it: no `--`. Temporary files go to the
/// fixture's `tmp`.
fn standalone(f: &Fixture, command: &str, args: &[&str], envs: &[(&str, &str)]) -> Output {
    std::thread::sleep(Duration::from_millis(60));
    let (var, tool) = if command == "cc" { ("CC", "tools/cc") } else { ("CXX", "tools/c++") };
    let compiler = f.dir.join(tool).into_os_string().into_string().unwrap();
    let tmp = f.dir.join("tmp");
    fs::create_dir_all(&tmp).unwrap();
    let envs = [&[(var, &*compiler), ("TMPDIR", tmp.to_str().unwrap())], envs].concat();
    f.command(FORGE, &envs).arg(command).args(args).output().unwrap()
}

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// `--forge-explain` for a source whose LLVM IR Clang wrote by its own
/// command, which the driver resolved for all the sources of the command.
const REUSED: &str = ": Clang's command from the driver's run for all the sources";

/// A `rustc` first on `PATH`, which notes that it ran.
fn watch_for_rustc(f: &Fixture) {
    let rustc = f.dir.join("tools/rustc");
    fs::write(&rustc, format!("#!/bin/sh\necho rustc >> '{}'\nexit 1\n", f.dir.join("runs").display())).unwrap();
    use std::os::unix::fs::PermissionsExt as _;
    fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
}

/// What a program says, and its status.
fn run(f: &Fixture, program: &str) -> (String, Option<i32>) {
    let out = Command::new(f.src(program)).current_dir(f.dir.join("src")).output().unwrap();
    (String::from_utf8(out.stdout).unwrap(), out.status.code())
}

#[test]
fn forge_cc_compiles_and_links_several_sources() {
    let Some(f) = Fixture::new("several") else { return };
    watch_for_rustc(&f);
    let main = "#include <stdio.h>\nint add(int, int);\nint twice(int);\nint main(void) { printf(\"sum %d\\n\", twice(add(2, 3))); return add(1, 1); }\n";
    fs::write(f.src("main.c"), main).unwrap();
    fs::write(f.src("twice.c"), "int twice(int a) { return 2 * a; }\n").unwrap();
    let cc = f.dir.join("tools/cc").display().to_string();
    let args = ["--forge-explain", "-O2", "main.c", "add.c", "twice.c", "-o", "app"];
    let out = standalone(&f, "cc", &args, &[]);
    let text = said(&out);
    assert!(out.status.success() && out.stdout.is_empty(), "{text}");
    let lines: Vec<&str> = text.lines().filter(|l| !l.ends_with(REUSED)).collect();
    assert!(lines[0].starts_with("forge cc: 3 sources, ") && lines[0].ends_with(&format!(", then linked by {cc}")), "{text}");
    for (line, source) in lines[1..].iter().zip(["main.c", "add.c", "twice.c"]) {
        assert!(line.starts_with(&format!("forge cc: {source}: compiled by Forge in ")), "{text}");
    }
    assert_eq!(lines.len(), 4, "{text}");
    assert_eq!(run(&f, "app"), ("sum 10\n".into(), Some(2)));
    // Clang wrote LLVM IR (by its own command or by the driver), linked, and
    // nothing ran rustc.
    assert_eq!(f.runs(), [3, 3 - text.matches(REUSED).count(), 0]);
    assert!(f.log().iter().filter(|l| l.starts_with("cc-forge\t")).count() == 3);
    // The objects were temporary, in a directory of their own.
    assert_eq!(fs::read_dir(f.dir.join("tmp")).unwrap().count(), 0);
    let objects = fs::read_dir(f.dir.join("src")).unwrap().filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "o"));
    assert_eq!(objects.count(), 0);
    f.assert_clean();

    // Again: the objects of the cache.
    let text = said(&standalone(&f, "cc", &args, &[]));
    for source in ["main.c", "add.c", "twice.c"] {
        assert!(text.contains(&format!("forge cc: {source}: object from the cache")), "{text}");
    }
    assert_eq!(f.runs(), [0, 0, 0]);
    // No `-o`: `a.out`, as with the compiler.
    assert!(standalone(&f, "cc", &["-O2", "main.c", "add.c", "twice.c"], &[]).status.success());
    assert_eq!(run(&f, "a.out"), ("sum 10\n".into(), Some(2)));
    // `-c`: the objects next to the command, with their module.
    assert!(standalone(&f, "cc", &["-O2", "-c", "main.c", "add.c", "twice.c"], &[]).status.success());
    for object in ["main.o", "add.o", "twice.o"] {
        assert!(f.payload(object).is_some(), "{object}");
    }
    // An error: every source is compiled, nothing is linked.
    fs::write(f.src("bad.c"), "int bad(void) { return nope; }\n").unwrap();
    let out = standalone(&f, "cc", &["-O2", "main.c", "bad.c", "twice.c", "add.c", "-o", "broken"], &[]);
    let text = said(&out);
    assert!(out.status.code() == Some(1) && text.contains("bad.c:1:") && text.contains("nope"), "{text}");
    assert!(!f.src("broken").exists());
    // A source Forge does not compile is the compiler's alone.
    fs::write(f.src("one.c"), "int one(void);\nint main(void) { return one() - 1; }\n").unwrap();
    let out = standalone(&f, "cc", &["--forge-explain", "-O2", "one.c", "asm.c", "-o", "mixed"], &[]);
    let text = said(&out);
    assert!(out.status.success() && text.contains("one.c: compiled by Forge") && text.contains("asm.c: fallback (unsupported: inline-asm"), "{text}");
    assert_eq!(run(&f, "mixed"), (String::new(), Some(0)));
    assert!(!f.all_runs().iter().any(|r| r == "rustc"));
    assert_eq!(fs::read_dir(f.dir.join("tmp")).unwrap().count(), 0);
}

const THROWER: &str = r#"
#include <stdexcept>
#include <string>
struct Oops : std::runtime_error { int code; Oops(const std::string &m, int c) : std::runtime_error(m), code(c) {} };
int checked(int v) { if (v < 0) throw Oops("negative: " + std::to_string(v), v); return v * 2; }
void rethrow_as_logic(int v) { try { checked(v); } catch (const Oops &e) { throw std::logic_error(std::string("wrapped ") + e.what()); } }
"#;

const CATCHER: &str = r#"
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <algorithm>
int checked(int v);
void rethrow_as_logic(int v);
struct Guard { const char *n; ~Guard() { std::printf("unwound %s\n", n); } };
int main() {
    std::vector<int> v{5, -3, 2};
    std::sort(v.begin(), v.end());
    int total = 0;
    for (int x : v) {
        try { Guard g{"loop"}; total += checked(x); }
        catch (const std::runtime_error &e) { std::printf("caught: %s\n", e.what()); }
    }
    try { rethrow_as_logic(-7); } catch (const std::logic_error &e) { std::printf("logic: %s\n", e.what()); }
    std::printf("total=%d\n", total);
    return total == 14 ? 0 : 1;
}
"#;

#[test]
fn several_sources_take_clang_s_commands_from_one_run_of_the_driver() {
    let Some(f) = Fixture::new("resolved") else { return };
    fs::write(f.src("h.h"), "#define TWICE(x) (2 * (x))\n").unwrap();
    let sources = ["a.c", "b.c", "c.c", "d.c"];
    for (n, source) in sources.iter().enumerate() {
        fs::write(f.src(source), format!("#include \"h.h\"\nint f{n}(void) {{ return TWICE((int)sizeof(WORD) + {n}); }}\n")).unwrap();
    }
    let other_home = f.dir.join("other-home").into_os_string().into_string().unwrap();
    let mut reused = 0;
    // Clang's commands only count when they are there in time: until one is.
    for attempt in 0..6 {
        let attempt = format!("-DATTEMPT={attempt}");
        let options = ["-O2", "-g", "-DWORD=\"a b$c\"", &attempt, "-c"];
        let out = standalone(&f, "cc", &[&["--forge-explain"], &options[..], &sources].concat(), &[]);
        let text = said(&out);
        assert!(out.status.success(), "{text}");
        assert_eq!(text.matches(": compiled by Forge in ").count(), 4, "{text}");
        reused += text.matches(REUSED).count();
        let together: Vec<Vec<u8>> = sources.iter().map(|s| fs::read(f.src(&s.replace(".c", ".o"))).unwrap()).collect();
        assert_eq!(f.all_runs().iter().filter(|r| *r == "resolve").count(), 1);
        // The same objects, each source alone, with a store of its own.
        for (source, object) in sources.iter().zip(&together) {
            let out = standalone(&f, "cc", &[&options[..], &[source]].concat(), &[("FORGE_HOME", &other_home)]);
            assert!(out.status.success(), "{}", said(&out));
            assert!(fs::read(f.src(&source.replace(".c", ".o"))).unwrap() == *object, "{source}");
        }
        assert_eq!(f.all_runs().iter().filter(|r| *r == "resolve").count(), 0);
        if reused > 0 {
            break;
        }
    }
    assert!(reused > 0);
    assert_eq!(fs::read_dir(f.dir.join("tmp")).unwrap().count(), 0);
}

#[test]
fn the_compiler_of_forge_cc_is_never_forge_cc_again() {
    let Some(f) = Fixture::new("again") else { return };
    fs::write(f.src("a.c"), "int a(void) { return 1; }\n").unwrap();
    // CMake runs the compiler with `CC` set to its first word.
    for args in [&["--forge-explain", "-O2", "-c", "a.c", "-o", "a.o"][..], &["-c", "a.c", "-o", "b.o"]] {
        let out = standalone(&f, "cc", args, &[("CC", FORGE)]);
        assert!(out.status.success(), "{}", said(&out));
    }
    assert!(f.payload("a.o").is_some() && f.src("b.o").exists());
    // A script that runs `forge cc`: once, not over and over.
    let script = f.dir.join("tools/again-cc");
    fs::write(&script, format!("#!/bin/sh\nd=$((${{DEPTH:-0}} + 1))\n[ $d -gt 3 ] && exit 99\nDEPTH=$d exec {FORGE} cc \"$@\"\n")).unwrap();
    fs::set_permissions(&script, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let out = standalone(&f, "cc", &["-O2", "-c", "a.c", "-o", "c.o"], &[("CC", script.to_str().unwrap())]);
    assert!(out.status.success(), "{}", said(&out));
    assert!(f.src("c.o").exists());
}

/// An executable script.
fn script(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
}

/// `forge build` gives a build script an alias in `CC`, and the compiler it
/// stands for in `__FORGE_NATIVE_REAL_<id>`: that compiler is `forge cc`'s.
#[test]
fn the_compiler_of_an_alias_in_cc_is_forge_cc_s() {
    let Some(f) = Fixture::new("behind") else { return };
    fs::write(f.src("a.c"), "int a(void) { return 1; }\n").unwrap();
    let mine = f.dir.join("tools/mine-cc");
    script(&mine, &format!("#!/bin/sh\necho mine >> '{}'\nexec '{}' \"$@\"\n", f.dir.join("runs").display(), f.dir.join("tools/cc").display()));
    let alias = f.dir.join("home/cache/native-wrappers/x/cc");
    let envs = [("CC", alias.to_str().unwrap()), ("__FORGE_NATIVE_REAL_x", mine.to_str().unwrap())];
    let out = standalone(&f, "cc", &["--forge-mode=off", "-c", "a.c", "-o", "a.o"], &envs);
    assert!(out.status.success(), "{}", said(&out));
    assert!(f.src("a.o").exists() && f.all_runs().contains(&"mine".to_string()));
}

/// A `cc` first on `PATH` that runs `forge cc`, with no `CC`: once, not over
/// and over.
#[test]
fn a_cc_on_path_that_runs_forge_cc_runs_it_once() {
    let Some(f) = Fixture::new("path-again") else { return };
    fs::write(f.src("a.c"), "int a(void) { return 1; }\n").unwrap();
    let bin = f.dir.join("bin");
    fs::create_dir_all(&bin).unwrap();
    script(&bin.join("cc"), &format!("#!/bin/sh\nd=$((${{DEPTH:-0}} + 1))\n[ $d -gt 3 ] && exit 99\nDEPTH=$d exec {FORGE} cc \"$@\"\n"));
    let tmp = f.dir.join("tmp");
    fs::create_dir_all(&tmp).unwrap();
    let path = std::env::join_paths([bin, f.dir.join("tools"), "/usr/bin".into(), "/bin".into()]).unwrap();
    let envs = [("PATH", path.to_str().unwrap()), ("TMPDIR", tmp.to_str().unwrap())];
    let out = f.command(FORGE, &envs).args(["cc", "-O2", "-c", "a.c", "-o", "a.o"]).output().unwrap();
    assert!(out.status.success(), "{}", said(&out));
    assert!(f.src("a.o").exists());
}

/// A build tool stops `forge cc` while it compiles several sources: their
/// temporary objects do not stay behind.
#[test]
fn a_command_that_is_stopped_leaves_no_temporary_directory() {
    use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
    let Some(f) = Fixture::new("stopped") else { return };
    for name in ["a", "b"] {
        fs::write(f.src(&format!("{name}.c")), format!("int {name}(void) {{ return 1; }}\n")).unwrap();
    }
    let (slow, started) = (f.dir.join("tools/slow-cc"), f.dir.join("started"));
    let text = format!("#!/bin/sh\ncase \" $* \" in *\" -c \"*) touch '{}'; exec sleep 30;; esac\nexec '{}' \"$@\"\n", started.display(), f.dir.join("tools/cc").display());
    script(&slow, &text);
    let tmp = f.dir.join("tmp");
    fs::create_dir_all(&tmp).unwrap();
    let mut cmd = f.command(FORGE, &[("CC", slow.to_str().unwrap()), ("TMPDIR", tmp.to_str().unwrap())]);
    // (Its own group, as Ninja or a shell gives it.)
    let child = cmd.args(["cc", "--forge-mode=off", "a.c", "b.c", "-o", "app"]).process_group(0).stderr(Stdio::piped()).spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while !started.exists() {
        assert!(Instant::now() < deadline, "no source started");
        std::thread::sleep(Duration::from_millis(20));
    }
    // SAFETY: a child of this test, not reaped yet.
    assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGTERM) }, 0);
    let clock = Instant::now();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.signal(), Some(libc::SIGTERM), "{}", said(&out));
    assert!(clock.elapsed() < Duration::from_secs(20), "the sources were not stopped");
    let left: Vec<_> = fs::read_dir(&tmp).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert!(left.is_empty(), "{left:?}");
}

/// A precompiled header replaced while the cache preprocesses the source:
/// the object of the new one is never found again by the direct keys of the
/// old one, with the compiler's objects or with Forge's.
#[test]
fn a_precompiled_header_replaced_meanwhile_keeps_its_own_object() {
    let Some(f) = Fixture::new("pch-swap") else { return };
    // Two of the same header: the preprocessed source is the same with
    // either, and the objects are not.
    fs::write(f.src("base.h"), "#pragma once\nstatic inline int base(void) { return BASE; }\n").unwrap();
    fs::write(f.src("dep.c"), "#include \"base.h\"\nint value(void) { return base(); }\n").unwrap();
    for (base, pch) in [("-DBASE=1", "one.pch"), ("-DBASE=2", "two.pch")] {
        let out = f.command(f.dir.join("tools/cc"), &[]).args(["-O2", base, "-x", "c-header", "base.h", "-o", pch]).output().unwrap();
        assert!(out.status.success(), "{}", said(&out));
    }
    let args = ["-O2", "-include-pch", "h.h", "-c", "dep.c", "-o", "dep.o"];
    let value = |value: i32| drop(f.run_with(&["dep.o"], "int value(void);", &format!("value() - {value}")));
    for mode in ["", "forge"] {
        f.forget();
        // `TEST_FIRST`: `new.h` takes the place of `h.h` once the source is
        // preprocessed.
        fs::copy(f.src("one.pch"), f.src("h.h")).unwrap();
        fs::copy(f.src("two.pch"), f.src("new.h")).unwrap();
        f.ok(mode, &args, &[IN_TURN, ("TEST_FIRST", "preprocess")]);
        assert!(!f.src("new.h").exists());
        value(2);
        fs::copy(f.src("one.pch"), f.src("h.h")).unwrap();
        f.ok(mode, &args, &[IN_TURN]);
        value(1);
        // Direct mode has this one now.
        f.ok(mode, &args, &[IN_TURN]);
        assert_eq!(f.runs(), [0, 0, 0]);
        value(1);
    }
}

#[test]
fn forge_cxx_links_exceptions_across_sources() {
    let Some(f) = Fixture::new("several-cxx") else { return };
    watch_for_rustc(&f);
    fs::write(f.src("main.cpp"), CATCHER).unwrap();
    fs::write(f.src("thrower.cpp"), THROWER).unwrap();
    let out = standalone(&f, "c++", &["--forge-explain", "-std=c++20", "-O2", "main.cpp", "thrower.cpp", "-o", "app"], &[]);
    let text = said(&out);
    assert!(out.status.success(), "{text}");
    for source in ["main.cpp", "thrower.cpp"] {
        assert!(text.contains(&format!("forge c++: {source}: compiled by Forge in ")), "{text}");
    }
    let expected = "unwound loop\ncaught: negative: -3\nunwound loop\nunwound loop\nlogic: wrapped negative: -7\ntotal=14\n";
    assert_eq!(run(&f, "app"), (expected.to_string(), Some(0)));
    // As Clang alone builds it.
    let clang = clang_cxx(&clang().unwrap());
    let built = Command::new(clang).args(["-std=c++20", "-O2", "main.cpp", "thrower.cpp", "-o", "by-clang"]).current_dir(f.dir.join("src")).status();
    assert!(built.unwrap().success());
    assert_eq!(run(&f, "by-clang"), (expected.to_string(), Some(0)));
    // `forge cxx` is the same, and the objects say they are C++.
    assert!(standalone(&f, "cxx", &["-std=c++20", "-O2", "-c", "main.cpp", "thrower.cpp"], &[]).status.success());
    let payload = f.payload("thrower.o").unwrap();
    let sidecars = forge::ir::c_payload::sidecars(&payload).unwrap();
    assert_eq!(sidecars[0].0, forge::ir::c_payload::SourceLang::Cxx);
    assert!(!f.all_runs().iter().any(|r| r == "rustc"));
}

/// Programs of nothing but array loops, many on arrays that overlap, print
/// what Clang's print.
#[test]
fn vectorized_loops_do_what_clang_s_do() {
    let Some(f) = Fixture::new("loops") else { return };
    let clang = clang().unwrap();
    let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../forge-llvm-ir/tests");
    for (command, file, driver) in [("cc", "c/loops.c", clang.clone()), ("c++", "cpp/loops.cpp", clang_cxx(&clang))] {
        let file = sources.join(file);
        let name = file.file_name().unwrap().to_str().unwrap();
        fs::copy(&file, f.src(name)).unwrap();
        // (Each compiler fuses its own choice of products and sums.)
        let args = [if command == "cc" { "-std=gnu11" } else { "-std=c++17" }, "-ffp-contract=off", name, "-o"];
        let built = Command::new(driver).args(args).args(["by-clang", "-O2"]).current_dir(f.dir.join("src")).status();
        assert!(built.unwrap().success());
        let expected = run(&f, "by-clang");
        assert_eq!(expected.1, Some(0));
        for level in ["-O2", "-O3"] {
            let out = standalone(&f, command, &[&["--forge-explain"][..], &args, &["app", level]].concat(), &[]);
            let text = said(&out);
            assert!(out.status.success() && text.contains(&format!("forge {command}: {name}: compiled by Forge in ")), "{text}");
            let got = run(&f, "app");
            for (want, got) in expected.0.lines().zip(got.0.lines()) {
                assert_eq!(want, got, "{name} {level} (Clang left, Forge right)");
            }
            assert_eq!(expected, got);
        }
    }
}

/// Structures of one member for macOS with `-mabi=aapcs`, which Clang has in two
/// places on the stack. Forge follows the optimized Clang it stands for, and
/// keeps the module. With the selector of `-O0`, the compiler gets the source.
#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn structures_of_one_member_are_where_optimized_clang_has_them() {
    let Some(f) = Fixture::new("one-member") else { return };
    let head = "typedef float v4 __attribute__((vector_size(16)));\n\
        typedef struct { float a; } F1; typedef struct __attribute__((packed)) { v4 a; } P1; typedef struct { _Float16 a; } H1;\n\
        #define FULL double r0, double r1, double r2, double r3, double r4, double r5, double r6, double r7\n\
        float f1(FULL, float x, F1 s, float y); float p1(FULL, float x, P1 s, float y); float h1(FULL, float x, H1 s, float y);\n";
    let callee = "float f1(FULL, float x, F1 s, float y) { return x * 100 + s.a * 10 + y; }\n\
        float p1(FULL, float x, P1 s, float y) { return x * 100 + s.a[1] * 10 + y; }\n\
        float h1(FULL, float x, H1 s, float y) { return x * 100 + (float)s.a * 10 + y; }\n";
    let caller = "#include <stdio.h>\nint main(void) {\n  F1 a = { 2 }; P1 b = { { 2, 2, 2, 2 } }; H1 c = { 2 };\n  \
        printf(\"%g %g %g\\n\", f1(0, 0, 0, 0, 0, 0, 0, 0, 1, a, 3), p1(0, 0, 0, 0, 0, 0, 0, 0, 1, b, 3), h1(0, 0, 0, 0, 0, 0, 0, 0, 1, c, 3));\n}\n";
    fs::write(f.src("callee.c"), format!("{head}{callee}")).unwrap();
    fs::write(f.src("caller.c"), format!("{head}{caller}")).unwrap();
    let clang = |args: &[&str]| assert!(Command::new(clang().unwrap()).args(args).current_dir(f.dir.join("src")).status().unwrap().success());
    for file in ["caller", "callee"] {
        let (source, object) = (format!("{file}.c"), format!("{file}-clang.o"));
        clang(&["-mabi=aapcs", "-O2", "-c", &source, "-o", &object]);
        let object = format!("{file}-forge.o");
        let out = standalone(&f, "cc", &["--forge-explain", "-mabi=aapcs", "-O2", "-c", &source, "-o", &object], &[]);
        assert!(out.status.success() && said(&out).contains(": compiled by Forge in "), "{}", said(&out));
        assert!(f.payload(&object).is_some());
        let out = standalone(&f, "cc", &["--forge-explain", "-mabi=aapcs", "-O2", "-fglobal-isel", "-c", &source, "-o", "selector.o"], &[]);
        assert!(out.status.success() && said(&out).contains("two places on the stack"), "{}", said(&out));
        assert!(f.payload("selector.o").is_none());
    }
    for (caller, callee) in [("forge", "clang"), ("clang", "forge"), ("forge", "forge")] {
        clang(&[&format!("caller-{caller}.o"), &format!("callee-{callee}.o"), "-o", "app"]);
        assert_eq!(run(&f, "app"), ("123 123 123\n".to_string(), Some(0)), "{caller} calls {callee}");
    }
}

#[test]
fn probes_and_other_commands_are_the_compiler_s() {
    let Some(f) = Fixture::new("probes") else { return };
    watch_for_rustc(&f);
    let cc = f.dir.join("tools/cc");
    for args in [&["--version"][..], &["-dumpmachine"], &["-print-search-dirs"], &["-E", "add.c"], &["-dM", "-E", "-x", "c", "/dev/null"], &["-v"]] {
        let ours = standalone(&f, "cc", args, &[]);
        let theirs = f.command(&cc, &[]).args(args).output().unwrap();
        assert_eq!((ours.status.code(), &ours.stdout), (theirs.status.code(), &theirs.stdout), "{args:?}");
    }
    assert!(f.log().is_empty());
    // `-S` and `-fsyntax-only` are the compiler's too.
    assert!(standalone(&f, "cc", &["-O2", "-S", "add.c", "-o", "add.s"], &[]).status.success());
    assert!(fs::read_to_string(f.src("add.s")).unwrap().contains("add"));
    let out = standalone(&f, "cc", &["-fsyntax-only", "-Wall", "-Werror", "add.c"], &[]);
    assert!(out.status.success() && out.stdout.is_empty() && f.log().is_empty(), "{}", said(&out));
    // A link of objects alone.
    fs::write(f.src("main.c"), "int add(int, int);\nint main(void) { return add(2, 3) - 5; }\n").unwrap();
    assert!(standalone(&f, "cc", &["-O2", "-c", "main.c", "add.c"], &[]).status.success());
    f.all_runs();
    assert!(standalone(&f, "cc", &["main.o", "add.o", "-o", "linked"], &[]).status.success());
    assert_eq!(run(&f, "linked"), (String::new(), Some(0)));
    assert_eq!(f.runs(), [0, 0, 0]);
    // A response file, as Clang reads it.
    fs::write(f.src("args.rsp"), "-O3 -c\n\"add.c\" -o 'add3.o'\n").unwrap();
    let out = standalone(&f, "cc", &["--forge-explain", "@args.rsp"], &[]);
    assert!(out.status.success() && said(&out).contains("add.c: compiled by Forge"), "{}", said(&out));
    assert!(f.payload("add3.o").is_some());
    assert!(!f.all_runs().iter().any(|r| r == "rustc"));
}

// Give make and Clang distinct whole-second timestamps even on coarse
// filesystems, without waiting for the clock or dating inputs in the future.
fn backdate(path: PathBuf, seconds: u64) {
    let time = std::time::SystemTime::now() - Duration::from_secs(seconds);
    fs::File::options().write(true).open(path).unwrap().set_modified(time).unwrap();
}

#[test]
fn make_keeps_its_dependency_graph() {
    let Some(f) = Fixture::new("make") else { return };
    if Command::new("make").arg("--version").output().is_err() {
        eprintln!("no make: skipped");
        return;
    }
    watch_for_rustc(&f);
    let makefile = "OBJS = main.o add.o mul.o\nCFLAGS = -O2 -MMD -MP\napp: $(OBJS)\n\t$(CC) $(OBJS) -o app\nclean:\n\trm -f $(OBJS) app\n-include $(OBJS:.o=.d)\n";
    fs::write(f.src("Makefile"), makefile).unwrap();
    fs::write(f.src("ops.h"), "#define SCALE 3\nint add(int, int);\nint mul(int, int);\n").unwrap();
    fs::write(f.src("main.c"), "#include \"ops.h\"\nint main(void) { return add(mul(2, 3), SCALE); }\n").unwrap();
    fs::write(f.src("add.c"), "#include \"ops.h\"\nint add(int a, int b) { return a + b + SCALE - SCALE; }\n").unwrap();
    fs::write(f.src("mul.c"), "int mul(int a, int b) { return a * b; }\n").unwrap();
    for input in ["main.c", "add.c", "mul.c", "ops.h"] {
        backdate(f.src(input), 6);
    }
    let make = |target: &str| {
        let cc = format!("{FORGE} cc");
        let out = f.command("make", &[]).args(["-j3", target]).arg(format!("CC={cc}")).output().unwrap();
        assert!(out.status.success(), "{}", said(&out));
        let mut log: Vec<String> = f.log().into_iter().map(|l| l.split('\t').take(2).collect::<Vec<_>>().join(" ")).collect();
        log.sort_unstable();
        log
    };
    let forged = |names: &[&str]| names.iter().map(|n| format!("cc-forge {n}")).collect::<Vec<_>>();
    assert_eq!(make("app"), forged(&["add.c", "main.c", "mul.c"]));
    assert_eq!(run(&f, "app"), (String::new(), Some(9)));
    let deps = fs::read_to_string(f.src("main.d")).unwrap();
    assert!(deps.starts_with("main.o:") && deps.contains("ops.h") && deps.contains("\nops.h:"), "{deps}");
    // Nothing changed: nothing to do.
    assert_eq!(make("app"), [""; 0]);
    // From scratch: the cache.
    make("clean");
    assert_eq!(make("app"), ["cc-hit add.c", "cc-hit main.c", "cc-hit mul.c"]);
    assert_eq!(fs::read_to_string(f.src("main.d")).unwrap(), deps);
    assert_eq!(run(&f, "app"), (String::new(), Some(9)));
    // A header changes: what includes it, and only that.
    // Make 3.81 must see the rebuilt objects as newer than the executable.
    for output in ["main.o", "add.o", "mul.o", "app"] {
        backdate(f.src(output), 4);
    }
    fs::write(f.src("ops.h"), "#define SCALE 4\nint add(int, int);\nint mul(int, int);\n").unwrap();
    backdate(f.src("ops.h"), 2);
    assert_eq!(make("app"), forged(&["add.c", "main.c"]));
    assert_eq!(run(&f, "app"), (String::new(), Some(10)));
    assert!(!f.all_runs().iter().any(|r| r == "rustc"));
}

#[test]
fn precompiled_headers_are_the_compiler_s_and_key_forge_s_objects() {
    let Some(f) = Fixture::new("pch") else { return };
    let header = |scale: i32| format!("#pragma once\n#include <vector>\n#include <algorithm>\ninline int scale() {{ return {scale}; }}\n");
    fs::write(f.src("common.hpp"), header(3)).unwrap();
    fs::write(f.src("a.cpp"), "#include \"common.hpp\"\nint a(int k) { std::vector<int> v{k, 2, 1}; std::sort(v.begin(), v.end()); return v[0] * scale(); }\n").unwrap();
    fs::write(f.src("main.cpp"), "#include \"common.hpp\"\n#include <cstdio>\nint a(int);\nint main() { std::printf(\"%d\\n\", a(5)); return 0; }\n").unwrap();
    let pch = ["-std=c++20", "-O2", "-x", "c++-header", "common.hpp", "-o", "common.hpp.pch"];
    let build = || {
        f.log();
        let out = standalone(&f, "c++", &pch, &[]);
        assert!(out.status.success() && f.src("common.hpp.pch").exists(), "{}", said(&out));
        assert!(f.log().is_empty());
    };
    backdate(f.src("common.hpp"), 4);
    build();
    let args = ["--forge-explain", "-std=c++20", "-O2", "-include-pch", "common.hpp.pch", "main.cpp", "a.cpp", "-o", "app"];
    let compiled = |out: Output, how: &str| {
        let text = said(&out);
        assert!(out.status.success(), "{text}");
        assert!(!text.contains("Clang batches") && !text.contains("precompiled system headers"), "{text}");
        for source in ["main.cpp", "a.cpp"] {
            assert!(text.contains(&format!("forge c++: {source}: {how}")), "{text}");
        }
    };
    compiled(standalone(&f, "c++", &args, &[]), "compiled by Forge in ");
    assert_eq!(run(&f, "app"), ("3\n".into(), Some(0)));
    f.runs();
    compiled(standalone(&f, "c++", &args, &[]), "object from the cache");
    // Direct mode knows the precompiled header: no preprocessing.
    assert_eq!(f.runs(), [0, 0, 0]);
    // `-include` finds the same one next to the header.
    let out = standalone(&f, "c++", &["--forge-explain", "-std=c++20", "-O2", "-include", "common.hpp", "-c", "a.cpp", "-o", "a.o"], &[]);
    assert!(said(&out).contains("a.cpp: compiled by Forge in "), "{}", said(&out));
    assert!(f.payload("a.o").is_some());
    // Another header, another precompiled header: other objects.
    fs::write(f.src("common.hpp"), header(4)).unwrap();
    backdate(f.src("common.hpp"), 2);
    build();
    compiled(standalone(&f, "c++", &args, &[]), "compiled by Forge in ");
    assert_eq!(run(&f, "app"), ("4\n".into(), Some(0)));
    // One older than its header is the compiler's error.
    fs::write(f.src("common.hpp"), header(5) + "// changed\n").unwrap();
    let out = standalone(&f, "c++", &args, &[]);
    assert!(!out.status.success() && said(&out).contains("precompiled header"), "{}", said(&out));
}

#[test]
fn batched_failures_skip_the_backend_until_the_source_or_timeout_changes() {
    let Some(f) = Fixture::new("batch-fallback") else { return };
    let files = ["a.c", "b.c", "c.c", "d.c", "e.c", "f.c", "g.c"];
    for (i, file) in files.iter().enumerate() {
        fs::write(f.src(file), format!("int f{i}(void) {{ return {i}; }}\n")).unwrap();
    }
    let args = [&["--forge-explain", "-O2", "-c", "unit.c"][..], &files].concat();
    let build = |limit| {
        let out = standalone(&f, "cc", &args, &[("FORGE_JOBS", "2"), ("FORGE_CC_TIMEOUT", limit)]);
        assert!(out.status.success(), "{}", said(&out));
        said(&out)
    };
    let fallback = |limit, reason: &str| {
        let first = build(limit);
        assert!(first.contains("Clang batches") && first.contains(&format!("unit.c: fallback ({reason}")), "{first}");
        assert!(f.payload("unit.o").is_none());
        let native = fs::read(f.src("unit.o")).unwrap();
        fs::remove_file(f.src("unit.o")).unwrap();
        f.runs();
        let again = build(limit);
        // The isolated alias can hit even when the batch just retried the backend.
        assert!(!again.contains("Clang batches"), "{again}");
        assert!(again.contains(&format!("unit.c: fallback (known bad: {reason}")), "{again}");
        assert_eq!(again.matches("object from the cache").count(), 8, "{again}");
        assert_eq!(f.runs(), [0, 0, 0]);
        assert_eq!(fs::read(f.src("unit.o")).unwrap(), native);
    };
    fs::write(f.src("unit.c"), asm()).unwrap();
    fallback("2", "unsupported: inline-asm");
    // Keep the seven hits, but give the changed input too little time.
    fs::write(f.src("unit.c"), format!("unsigned one(unsigned x) {{\n{}return x;\n}}\n", "x += 1;\n".repeat(300))).unwrap();
    fallback("0.000001", "timeout:");
    let retried = build("120");
    assert!(retried.contains("Clang batches") && retried.contains("unit.c: compiled by Forge"), "{retried}");
    assert!(f.payload("unit.o").is_some());
}

#[test]
fn batched_headerless_misses_retry_silent_and_diagnostic_units_separately() {
    let Some(f) = Fixture::new("batches") else { return };
    let env = [("FORGE_JOBS", "2")];
    for (driver, ext) in [("cc", "c"), ("c++", "cpp")] {
        let names: Vec<_> = (0..8).map(|i| format!("batch{i}.{ext}")).collect();
        let files: Vec<_> = names.iter().map(String::as_str).collect();
        for (i, source) in files.iter().enumerate() {
            fs::write(f.src(source), format!("#ifdef LEAK\n#error leak\n#endif\n#define LEAK\nint f{i}(void) {{return {i}+__COUNTER__;}}\n")).unwrap();
        }
        fs::write(f.src("batch0.ll"), "private").unwrap();
        let args = [&["--forge-explain", "-O2", "-c"][..], &files].concat();
        let out = standalone(&f, driver, &args, &env);
        let text = said(&out);
        assert!(out.status.success() && text.contains("8 misses in 2 Clang batches"), "{text}");
        assert_eq!(text.matches("compiled by Forge").count(), 8, "{text}");
        assert_eq!(fs::read_to_string(f.src("batch0.ll")).unwrap(), "private");
        let again = said(&standalone(&f, driver, &args, &env));
        assert_eq!(again.matches("object from the cache").count(), 8, "{again}");
        assert!(!again.contains("Clang batches"));
        let zero = [&["--forge-explain", "-O2", "-O0", "-c"][..], &files].concat();
        let out = standalone(&f, driver, &zero, &env);
        let text = said(&out);
        assert!(out.status.success() && text.contains("8 misses in 2 Clang batches"), "{text}");
        assert_eq!(text.matches("compiled by Forge").count(), 8, "{text}");
        assert!(f.payload("batch4.o").is_none());
        let again = said(&standalone(&f, driver, &zero, &env));
        assert_eq!(again.matches("object from the cache").count(), 8, "{again}");
        // Return to the optimized objects before testing isolated retries.
        assert!(standalone(&f, driver, &args, &env).status.success());
        let bad = "int broken(void) { return no_such_value; }\n";
        fs::write(f.src(files[2]), bad).unwrap();
        for i in [3, 4, 5] {
            fs::write(f.src(files[i]), format!("int f{i}(void) {{return {i}+42;}}\n")).unwrap();
        }
        let isolated = f.command(f.dir.join("tools").join(driver), &[]).args(["-O2", "-c", files[2]]).output().unwrap();
        let retry = standalone(&f, driver, &[&["-O2", "-c"][..], &files].concat(), &env);
        assert!(!isolated.status.success());
        assert_eq!(retry.status.code(), isolated.status.code());
        assert_eq!(said(&retry), said(&isolated));
        assert!(f.payload("batch4.o").is_some());

        // A successful frontend can still have diagnostics. Do not lose or
        // duplicate them when retrying its stripe.
        fs::write(f.src(files[2]), "int warn(void) {}\n").unwrap();
        fs::write(f.src(files[3]), "int other(void) { return 7; }\n").unwrap();
        let alone = f.command(f.dir.join("tools").join(driver), &[]).args(["-O2", "-c", files[2]]).output().unwrap();
        let together = standalone(&f, driver, &[&["-O2", "-c"][..], &files].concat(), &env);
        assert!(alone.status.success() && together.status.success() && said(&alone).contains("warning:"));
        assert_eq!(said(&together), said(&alone));
    }
    f.assert_clean();
}

#[cfg(target_os = "macos")]
#[test]
fn automatic_prefix_replays_native_dependencies_and_reuses_only_validated_inputs() {
    let Some(f) = Fixture::new("prefix") else { return };
    let workers = std::thread::available_parallelism().map_or(2, |n| n.get()).clamp(2, 4);
    let workers_env = workers.to_string();
    let env = [("FORGE_JOBS", workers_env.as_str())];
    let includes = "#include <algorithm>\n#include <vector>\n#include <numeric>\n#include <string>\n#include <iostream>\n\
        #include <map>\n#include <unordered_map>\n#include <optional>\n#include <tuple>\n#include <memory>\n";
    let mut names: Vec<_> = (0..32).map(|i| format!("part{i}.cpp")).collect();
    names[1] = "part #$1.cpp".into();
    let files: Vec<_> = names.iter().map(String::as_str).collect();
    let source = |i, value| format!("{includes}#ifdef LEAK\n#error leak\n#endif\n#define LEAK\nstatic_assert(__COUNTER__ == 0);\nint f{i}() {{return {value};}}\n");
    fs::create_dir(f.src("earlier")).unwrap();
    for (i, name) in files.iter().enumerate() {
        fs::write(f.src(name), source(i, i)).unwrap();
    }
    let build = |flags: &[&str], n| {
        let args = [&["--forge-explain", "-std=c++20", "-O2", "-Iearlier", "-c"][..], flags, &files[..n]].concat();
        let out = standalone(&f, "c++", &args, &env);
        assert!(out.status.success(), "{}", said(&out));
        said(&out)
    };
    let cold = build(&[], workers);
    assert!(!cold.contains("precompiled"));
    assert!(fs::read_dir(f.dir.join("home/native-cache/pch")).unwrap().all(|d| !d.unwrap().path().join("prefix.pch").exists()));
    let again = build(&[], workers);
    assert_eq!(again.matches("object from the cache").count(), workers, "{again}");
    let plain = fs::read(f.src("part0.o")).unwrap();
    let wide = build(&[], 16);
    assert!(wide.contains("built precompiled system headers") && wide.contains("Clang batches"), "{wide}");
    assert!(fs::read(f.src("part0.o")).unwrap() == plain);
    let isolated = standalone(&f, "c++", &["-std=c++20", "-O2", "-Iearlier", "-c", files[8], "-o", "isolated.o"], &env);
    assert!(isolated.status.success(), "{}", said(&isolated));
    assert!(fs::read(f.src("part8.o")).unwrap() == fs::read(f.src("isolated.o")).unwrap());
    let home = f.dir.join("home/native-cache/pch");
    let pch = fs::read_dir(&home).unwrap().next().unwrap().unwrap().path().join("prefix.pch");
    assert!(pch.is_file());
    for (k, flags) in [
        &["-MD"][..], &["-MD", "-MP", "-MT", "left right", "-MQ", "quoted #$ target"],
        &["-MMD"], &["-MMD", "-MP", "-MQ", "a b", "-MT", "other"],
    ].iter().enumerate() {
        fs::write(f.src(files[0]), source(0, 40 + k)).unwrap();
        let text = build(flags, 2);
        assert!(text.contains("reusing precompiled") && text.matches("object from the cache").count() == 1, "{text}");
        for name in &files[..2] {
            let path = f.src(name).with_extension("d");
            let actual = fs::read(&path).unwrap();
            let oracle = f.command(f.dir.join("tools/c++"), &[]).args(["-std=c++20", "-O2", "-Iearlier", "-c"])
                .args(*flags).args([name, "-MF", "oracle.d"]).output().unwrap();
            assert!(oracle.status.success(), "{}", said(&oracle));
            assert!(actual == fs::read(f.src("oracle.d")).unwrap(), "{name} {flags:?}");
            let text = String::from_utf8(actual).unwrap();
            assert!(!text.contains("prefix.hpp") && !text.contains("prefix.pch"));
            if flags[0] == "-MD" {
                for header in ["c++/v1/algorithm", "c++/v1/iostream", "stddef.h", "stdint.h"] {
                    assert!(text.contains(header), "{header}");
                }
            } else {
                assert!(!text.contains("c++/v1/algorithm"), "{text}");
            }
        }
    }
    let changed = build(&["-DVALUE=17"], 32);
    assert!(changed.contains("built precompiled") && !changed.contains("object from the cache"), "{changed}");
    assert!(changed.contains(&format!("32 misses in {workers} Clang batches")), "{changed}");
    assert!(fs::read(f.src("part0.o")).unwrap() != plain);
    assert_eq!(build(&["-DVALUE=17"], 32).matches("object from the cache").count(), 32);

    // Check an error after the shared prefix has already been accepted.
    fs::write(f.src(files[0]), format!("{includes}int f0() {{ return unknown; }}\n")).unwrap();
    let opts = ["-std=c++20", "-O2", "-Iearlier", "-c"];
    let oracle = f.command(f.dir.join("tools/c++"), &[]).args(opts).arg(files[0]).output().unwrap();
    let retry = standalone(&f, "c++", &[&opts[..], &files[..2]].concat(), &env);
    assert!(!oracle.status.success());
    assert_eq!(retry.status.code(), oracle.status.code());
    assert_eq!(said(&retry), said(&oracle));

    fs::write(&pch, "not a precompiled header").unwrap();
    fs::write(f.src(files[0]), source(0, 100)).unwrap();
    let few = build(&[], 16);
    assert!(!few.contains("precompiled") && few.matches("object from the cache").count() == 15, "{few}");
    fs::write(f.src("earlier/algorithm"), "#error shadowing header\n").unwrap();
    let shadowed = standalone(&f, "c++", &["-std=c++20", "-O2", "-Iearlier", "-c", files[0], files[1]], &env);
    assert!(!shadowed.status.success() && said(&shadowed).contains("shadowing header"), "{}", said(&shadowed));
    f.assert_clean();
}

#[cfg(target_os = "macos")]
#[path = "forge_cc/link_plan.rs"]
mod link_plan;

#[test]
fn explicit_o0_uses_forge_only_for_plain_standalone_objects() {
    let Some(f) = Fixture::new("plain-o0") else { return };
    fs::write(f.src("plain.cpp"), "template<class T> T add(T a, T b) { return a + b; }\nextern \"C\" int total(int x) { return add(x, 2); }\n").unwrap();
    for (command, source, name) in [("cc", "add.c", "add"), ("c++", "plain.cpp", "total")] {
        let args = ["--forge-explain", "-O2", "-O0", "-c", source, "-o", "zero.o"];
        let compile = || standalone(&f, command, &args, &[]);
        let first = compile();
        assert!(first.status.success() && said(&first).contains("compiled by Forge in"), "{}", said(&first));
        assert!(f.payload("zero.o").is_none());
        let bytes = fs::read(f.src("zero.o")).unwrap();
        fs::remove_file(f.src("zero.o")).unwrap();
        let second = compile();
        assert!(second.status.success() && said(&second).contains("object from the cache"), "{}", said(&second));
        assert_eq!(fs::read(f.src("zero.o")).unwrap(), bytes);
        if name == "add" {
            f.run_with(&["zero.o"], "int add(int, int);", "add(2, 3) - 5");
        } else {
            f.run_with(&["zero.o"], "int total(int);", "total(3) - 5");
        }
        let debug = standalone(&f, command, &["--forge-explain", "-O0", "-g", "-c", source, "-o", "debug.o"], &[]);
        assert!(debug.status.success() && !said(&debug).contains("compiled by Forge"), "{}", said(&debug));
    }
}

#[test]
#[cfg(target_os = "macos")]
fn standalone_apple_header_edits_shadowing_and_clock_macros() {
    let Some(f) = Fixture::new("apple-headers") else {
        return;
    };
    fs::create_dir(f.src("inc")).unwrap();
    fs::write(f.src("inc/value.h"), "#define VALUE 13\n").unwrap();
    fs::write(
        f.src("with.c"),
        "#include \"value.h\"\nint main(void) { return VALUE; }\n",
    )
    .unwrap();
    let compile = || {
        let out = f
            .command(FORGE, &[("CC", "/usr/bin/clang")])
            .env_remove("__FORGE_SESSION")
            .args([
                "cc",
                "--forge-explain",
                "-Iinc",
                "-O0",
                "-c",
                "with.c",
                "-o",
                "with.o",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stderr).unwrap()
    };
    let run = || {
        let result = f
            .command("/usr/bin/clang", &[])
            .args(["with.o", "-o", "app"])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Command::new(f.src("app")).status().unwrap().code().unwrap()
    };
    let first = compile();
    assert_eq!(run(), 13);
    if first.contains("Apple Clang probes") {
        assert!(compile().contains("object from the cache"));
    }
    fs::write(f.src("inc/value.h"), "#define VALUE 16\n").unwrap();
    compile();
    assert_eq!(run(), 16);
    fs::write(f.src("value.h"), "#define VALUE 19\n").unwrap();
    compile();
    assert_eq!(run(), 19);
    fs::write(f.src("value.h"), "#define VALUE (__TIME__[7] - '0')\n").unwrap();
    assert!(!compile().contains("Apple Clang probes"));
    assert!(!compile().contains("object from the cache"));
}

#[test]
#[cfg(target_os = "macos")]
fn local_header_groups_use_independent_clang_inputs() {
    let Some(f) = Fixture::new("local-headers") else {
        return;
    };
    let files = ["a.c", "b.c", "c.c", "d.c", "e.c"];
    let env = [("FORGE_JOBS", "2")];
    fs::write(f.src("inner.h"), "#define BASE 100\n").unwrap();
    fs::write(
        f.src("outer.h"),
        "#pragma once\n#include \"inner.h\"\nenum { counter = __COUNTER__ };\n",
    )
    .unwrap();
    fs::write(f.src("only.h"), "").unwrap();
    for (i, file) in files.iter().enumerate() {
        let local = if i == 2 { "#include \"only.h\"\n" } else { "" };
        let text = format!(
            "{local}#include \"outer.h\"\n#include \"outer.h\"\n_Static_assert(counter == 0, \"each unit resets\");\nint f{i}(void) {{ return {i} + BASE; }}\n"
        );
        fs::write(f.src(file), text).unwrap();
    }
    for level in ["-O0", "-O2", "-O3"] {
        let args = [&["--forge-explain", level, "-c"][..], &files].concat();
        let build = || {
            let out = standalone(&f, "cc", &args, &env);
            let text = said(&out);
            assert!(
                out.status.success() && text.contains("5 independent Clang inputs"),
                "{text}"
            );
            text
        };
        fs::write(f.src("inner.h"), "#define BASE 100\n").unwrap();
        assert_eq!(build().matches("compiled by Forge").count(), 5);
        let before = fs::read(f.src("a.o")).unwrap();
        fs::remove_file(f.src("a.o")).unwrap();
        assert_eq!(build().matches("object from the cache").count(), 5);
        assert_eq!(before, fs::read(f.src("a.o")).unwrap());
        fs::write(f.src("inner.h"), "#define BASE 101\n").unwrap();
        assert_eq!(build().matches("compiled by Forge").count(), 5);
        assert_ne!(before, fs::read(f.src("a.o")).unwrap());
        fs::write(f.src("only.h"), "#warning report-once\n").unwrap();
        assert_eq!(build().matches("warning: report-once").count(), 1);
        fs::write(f.src("only.h"), "").unwrap();
        let deps = standalone(&f, "cc", &[&args[..], &["-MMD"]].concat(), &env);
        assert!(
            deps.status.success() && !said(&deps).contains("independent Clang inputs"),
            "{}",
            said(&deps)
        );
        assert!(fs::read_to_string(f.src("c.d")).unwrap().contains("only.h"));
    }
}

#[test]
#[cfg(target_os = "macos")]
fn standalone_apple_job_preserves_modes_errors_and_timeout_fallback() {
    let Some(f) = Fixture::new("standalone-apple") else {
        return;
    };
    for (lang, binary, file) in [
        ("cc", "/usr/bin/clang", "main.c"),
        ("c++", "/usr/bin/clang++", "main.cpp"),
    ] {
        fs::write(f.src(file), "int main(void) { return 73; }\n").unwrap();
        let launch = |flags: &[&str], timeout: &str| {
            f.command(FORGE, &[])
                .env_remove("__FORGE_SESSION")
                .env("CC", binary)
                .env("CXX", binary)
                .env("FORGE_CC_TIMEOUT", timeout)
                .args([lang, "--forge-explain", "-O0"])
                .args(flags)
                .args(["-c", file, "-o", "main.o"])
                .output()
                .unwrap()
        };
        let run = || {
            let status = f
                .command(binary, &[])
                .args(["main.o", "-o", "app"])
                .status()
                .unwrap();
            assert!(status.success());
            assert_eq!(f.command("./app", &[]).status().unwrap().code(), Some(73));
        };
        let cold = launch(&[], "120");
        assert!(cold.status.success(), "{}", said(&cold));
        run();
        // Installations with custom config files or nonstandard developer
        // directories keep the ordinary compiler discovery path.
        if said(&cold).contains("Apple Clang") {
            assert!(
                said(&cold).contains("Apple Clang in process"),
                "{}",
                said(&cold)
            );
        }
        let retry = launch(&["-DTIMEOUT=1"], "0.0000001");
        assert!(
            retry.status.success() && said(&retry).contains("timeout:"),
            "{}",
            said(&retry)
        );
        run();
        let off = launch(&["--forge-mode=off"], "120");
        assert!(
            off.status.success() && !said(&off).contains("compiled by Forge"),
            "{}",
            said(&off)
        );
        run();
        fs::write(f.src(file), "int main(void) { return undeclared_name; }\n").unwrap();
        let error = launch(&[], "120");
        let reference = f
            .command(binary, &[])
            .args(["-O0", "-c", file, "-o", "main.o"])
            .output()
            .unwrap();
        assert!(!error.status.success());
        assert_eq!(error.status.code(), reference.status.code());
        assert_eq!(
            said(&error).matches("error:").count(),
            said(&reference).matches("error:").count()
        );
        assert!(said(&error).contains("undeclared_name"));
    }
}

#[test]
#[cfg(target_os = "macos")]
fn apple_make_rechecks_opaque_include_probes_on_o0_hits() {
    let Some(f) = Fixture::new("opaque-include") else {
        return;
    };
    fs::create_dir(f.src("inc")).unwrap();
    fs::write(f.src("inc/probe.h"), "#define HAS __has_include\n#if HAS(\"optional.h\")\n#include \"optional.h\"\n#else\n#define N 19\n#endif\n").unwrap();
    fs::write(
        f.src("probe.c"),
        "#include \"probe.h\"\nint main(void) { return N; }\n",
    )
    .unwrap();
    fs::write(f.src("Makefile"), "all:\n\t@\"$(COMPILER)\" cc --forge-mode=forge --forge-explain -Iinc -O0 -c probe.c -o p.o\n").unwrap();
    let opt = f.src("inc/optional.h");
    for (i, want) in [19, 19, 57, 57, 62, 62, 19].into_iter().enumerate() {
        match i {
            2 => fs::write(&opt, "#define N 57\n").unwrap(),
            4 => fs::write(&opt, "#define N 62\n").unwrap(),
            6 => fs::remove_file(&opt).unwrap(),
            _ => {}
        }
        let out = f
            .command(
                "/usr/bin/make",
                &[("CC", "/usr/bin/clang"), ("COMPILER", FORGE)],
            )
            .env_remove("__FORGE_SESSION")
            .arg("-j2")
            .output()
            .unwrap();
        let log = said(&out);
        assert!(out.status.success(), "{log}");
        if log.contains("Apple Clang") && i == 0 {
            assert!(log.contains("exact frontend IR"), "{log}");
        }
        let link = f
            .command("/usr/bin/clang", &[])
            .args(["p.o", "-o", "run"])
            .output()
            .unwrap();
        assert!(link.status.success(), "{}", said(&link));
        assert_eq!(
            Command::new(f.src("run")).status().unwrap().code(),
            Some(want),
            "{log}"
        );
    }
}

#[test]
#[cfg(target_os = "macos")]
fn apple_make_checks_both_header_spellings_before_reusing_an_object() {
    let Some(f) = Fixture::new("literal-include") else {
        return;
    };
    fs::create_dir_all(f.src("inc/Api")).unwrap();
    let literal = f.src(r"inc/Api\Headers.h");
    let other = f.src("inc/Api/Headers.h");
    fs::write(
        f.src("probe.c"),
        r"#if __has_include(<Api\Headers.h>)
#include <Api\Headers.h>
#else
#define N 19
#endif
int main(void) { return N; }
",
    )
    .unwrap();
    fs::write(f.src("Makefile"), "all:\n\t@\"$(COMPILER)\" cc --forge-mode=forge --forge-explain -Iinc -O0 -c probe.c -o p.o\n").unwrap();
    for i in 0..7 {
        match i {
            1 => fs::write(&other, "#define N 42\n").unwrap(),
            2 => fs::write(&literal, "#define N 67\n").unwrap(),
            4 => fs::write(&literal, "#define N 71\n").unwrap(),
            5 => fs::write(&other, "#define N 53\n").unwrap(),
            6 => fs::remove_file(&literal).unwrap(),
            _ => {}
        }
        let out = f
            .command(
                "/usr/bin/make",
                &[("CC", "/usr/bin/clang"), ("COMPILER", FORGE)],
            )
            .env_remove("__FORGE_SESSION")
            .arg("-j2")
            .output()
            .unwrap();
        let log = said(&out);
        assert!(out.status.success(), "{log}");
        if i == 0 && log.contains("Apple Clang") {
            assert!(log.contains("dependencies from the frontend"), "{log}");
        }
        let execute = |input: &str| {
            let link = f
                .command("/usr/bin/clang", &[])
                .args(["-Iinc", "-O0", input, "-o", "run"])
                .output()
                .unwrap();
            assert!(link.status.success(), "{}", said(&link));
            Command::new(f.src("run")).status().unwrap().code().unwrap()
        };
        assert_eq!(execute("p.o"), execute("probe.c"), "{log}");
    }
}

#[test]
fn cpp_preamble_follows_new_lookups_and_checks_the_serialized_bytes() {
    let Some(f) = Fixture::new("cpp-preamble") else { return };
    let cxx = clang_cxx(&clang().unwrap());
    if !cxx.is_file() {
        return;
    }
    fs::create_dir(f.src("inc")).unwrap();
    let header = f.src("inc/large.h");
    let padding = " ".repeat(1 << 20);
    fs::write(&header, format!(r#"#pragma once
#include "inner.h"
#if __has_include("optional.h")
# define EXTRA 50
#else
# define EXTRA 0
#endif
static_assert(__INCLUDE_LEVEL__ == 1);
static_assert(__builtin_strcmp(__BASE_FILE__, "unit.cpp") == 0);
static_assert(__COUNTER__ == 0);
/*{padding}*/
"#)).unwrap();
    symlink("inc/large.h", f.src("alias.h")).unwrap();
    let inner = f.src("inc/inner.h");
    fs::write(&inner, "#define VALUE 11\n").unwrap();
    let compile = |edit: u32, want: u32, action: &str| {
        let source = format!(r#"#include "large.h"
static_assert(__LINE__ == 2);
static_assert(__COUNTER__ == 1);
static_assert(__builtin_strcmp(__FILE__, "unit.cpp") == 0);
extern "C" int get(void) {{ return VALUE + EXTRA + {edit}; }}
"#);
        let source = if edit == 2 { source + "#include \"alias.h\"\n" } else { source };
        fs::write(f.src("unit.cpp"), source).unwrap();
        let out = f.command(FORGE, &[])
            .env_remove("__FORGE_SESSION")
            .env("CXX", &cxx)
            .env("FORGE_CXX_CLANG", &cxx)
            .args(["c++", "--forge-mode=forge", "--forge-explain", "-std=c++20", "-O2",
                   "-Iinc", "-c", "unit.cpp", "-o", "unit.o"])
            .output().unwrap();
        let diag = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{diag}");
        if action.is_empty() {
            assert!(!diag.contains("verified C++ preamble"), "{diag}");
        } else {
            assert!(diag.contains(&format!("{action} verified C++ preamble")), "{diag}");
        }
        f.run_with(&["unit.o"], "int get(void);", &format!("get() != {want}"));
        f.assert_clean();
    };
    compile(0, 11, "built");
    compile(1, 12, "reused");
    compile(2, 13, "reused");
    let pch = f.stored().into_iter().find(|p| p.ends_with("header.pch")).unwrap();
    let mut bytes = fs::read(&pch).unwrap();
    bytes[0] ^= 1;
    fs::write(pch, bytes).unwrap();
    compile(3, 14, "built");
    let time = fs::metadata(&inner).unwrap().modified().unwrap();
    fs::write(&inner, "#define VALUE 22\n").unwrap();
    fs::File::open(&inner).unwrap().set_modified(time).unwrap();
    compile(4, 26, "built");
    fs::write(f.src("inc/optional.h"), "").unwrap();
    compile(5, 77, "built");
    fs::remove_file(f.src("inc/optional.h")).unwrap();
    compile(6, 28, "built");
    fs::write(f.src("large.h"), "#define VALUE 90\n#define EXTRA 0\nstatic_assert(__COUNTER__ == 0);\n").unwrap();
    compile(7, 97, "");
    fs::remove_file(f.src("large.h")).unwrap();
    fs::write(&inner, "#define VALUE 11\n#define CLOCK __TIME__\n").unwrap();
    compile(8, 19, "");
}

#[test]
fn cpp_preamble_ignores_only_unrelated_system_header_warnings() {
    let Some(f) = Fixture::new("cpp-preamble-warnings") else { return };
    let cxx = clang_cxx(&clang().unwrap());
    if !cxx.is_file() {
        return;
    }
    let padding = " ".repeat(1 << 20);
    fs::write(f.src("large.h"), format!("#include \"inner.h\"\n/*{padding}*/\n")).unwrap();
    let inner = f.src("inner.h");
    let compile = |edit: u32| {
        let source = format!("#include \"large.h\"\nextern \"C\" int get() {{ return VALUE + {edit}; }}\n");
        fs::write(f.src("unit.cpp"), source).unwrap();
        let out = f.command(FORGE, &[])
            .env_remove("__FORGE_SESSION")
            .env("CXX", &cxx)
            .env("FORGE_CXX_CLANG", &cxx)
            .args(["c++", "--forge-mode=forge", "--forge-explain", "-std=c++20", "-O2",
                   "-c", "unit.cpp", "-o", "unit.o"])
            .output().unwrap();
        let diag = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{diag}");
        f.run_with(&["unit.o"], "int get(void);", &format!("get() != {}", 2 + edit));
        f.assert_clean();
        diag
    };

    let system = "#pragma GCC system_header\n";
    let redefinition = "#define VALUE 1\n#define VALUE 2\n";
    fs::write(&inner, format!("{system}{redefinition}")).unwrap();
    for (edit, action) in [(0, "built"), (1, "reused")] {
        let diag = compile(edit);
        assert!(diag.contains(&format!("{action} verified C++ preamble")), "{diag}");
        assert!(!diag.contains("warning:"), "{diag}");
    }

    // The same redefinition in a user header must still reach the caller.
    fs::write(&inner, redefinition).unwrap();
    let diag = compile(2);
    assert!(!diag.contains("verified C++ preamble"), "{diag}");
    assert!(diag.contains("-Wmacro-redefined"), "{diag}");

    // Token pasting also exercises the clock check beyond a literal byte scan.
    for (edit, clock) in [(3, "__DATE__"), (4, "JOIN(__TI, ME__)"), (5, "__TIMESTAMP__")] {
        let header = format!("{system}#define VALUE 2\n#define JOIN(a, b) a ## b\nstatic_assert(sizeof({clock}) > 1);\n");
        fs::write(&inner, header).unwrap();
        let diag = compile(edit);
        assert!(!diag.contains("verified C++ preamble"), "{diag}");
    }
}

#[test]
fn cpp_preamble_does_not_capture_a_transient_link_target() {
    let Some(f) = Fixture::new("cpp-preamble-link") else { return };
    let cxx = clang_cxx(&clang().unwrap());
    if !cxx.is_file() {
        return;
    }
    fs::write(f.src("large.h"), format!("#include \"inner.h\"\n/*{}*/\n", " ".repeat(1 << 20))).unwrap();
    fs::write(f.src("original.h"), "#define VALUE 11\n").unwrap();
    fs::write(f.src("transient.h"), "#define VALUE 22\n").unwrap();
    symlink("original.h", f.src("inner.h")).unwrap();

    // Switch the name only while Clang serializes the header, then restore
    // it before returning. Both endpoint checks see the same settled file.
    let wrapper = f.src("clang++");
    let driver = r#"
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
int main(int argc, char **argv) {
    int overlay = 0, build = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-ivfsoverlay")) overlay = 1;
        if (strstr(argv[i], "/header.pch")) build = 1;
    }
    argv[0] = "CLANG";
    if (!(overlay && build)) return execv(argv[0], argv);
    if (unlink("inner.h") || symlink("transient.h", "inner.h")) return 1;
    pid_t pid = fork();
    if (!pid) return execv(argv[0], argv);
    int status = 1;
    if (pid < 0 || waitpid(pid, &status, 0) < 0) return 2;
    if (unlink("inner.h") || symlink("original.h", "inner.h")) return 3;
    fclose(fopen("switched", "w"));
    return status != 0;
}
"#;
    fs::write(f.src("driver.c"), driver.replace("CLANG", cxx.to_str().unwrap())).unwrap();
    assert!(Command::new(clang().unwrap()).arg(f.src("driver.c")).arg("-o").arg(&wrapper).status().unwrap().success());
    for (expr, action) in [("11", "built"), ("VALUE", "reused")] {
        fs::write(f.src("unit.cpp"), format!("#include \"large.h\"\nextern \"C\" int get() {{ return {expr}; }}\n")).unwrap();
        let out = f.command(FORGE, &[])
            .env_remove("__FORGE_SESSION")
            .env("CXX", &wrapper)
            .env("FORGE_CXX_CLANG", &wrapper)
            .args(["c++", "--forge-mode=forge", "--forge-explain", "-std=c++20", "-O2",
                   "-c", "unit.cpp", "-o", "unit.o"])
            .output().unwrap();
        let diag = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && diag.contains(&format!("{action} verified C++ preamble")), "{diag}");
        assert!(f.src("switched").is_file(), "{diag}");
        f.run_with(&["unit.o"], "int get(void);", "get() != 11");
        f.assert_clean();
    }
}


#[cfg(target_os = "linux")]
#[path = "forge_cc/standalone.rs"]
mod standalone_linux;
