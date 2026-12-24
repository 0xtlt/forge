//! End-to-end tests for the built-in C/C++ object cache (`cc` / `c++` alias of `forge`).
#![cfg(unix)]

mod common;

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

/// Like [`contains`], also inflating ELF64 `SHF_COMPRESSED` zlib debug sections (e.g. GCC 16 default `-gz=zlib`).
fn object_contains(obj: &[u8], needle: &[u8]) -> bool {
    if contains(obj, needle) {
        return true;
    }
    if obj.len() < 64 || &obj[..4] != b"\x7fELF" || obj[4] != 2 || obj[5] != 1 {
        return false;
    }
    let u16le = |o: usize| u16::from_le_bytes(obj[o..o + 2].try_into().unwrap()) as usize;
    let u32le = |o: usize| u32::from_le_bytes(obj[o..o + 4].try_into().unwrap());
    let u64le = |o: usize| u64::from_le_bytes(obj[o..o + 8].try_into().unwrap()) as usize;
    let (shoff, shent, shnum) = (u64le(40), u16le(58), u16le(60));
    if shent < 64 {
        return false;
    }
    for i in 0..shnum {
        let Some(off) = shoff.checked_add(i * shent) else { break };
        if off + 64 > obj.len() { break; }
        let (flags, sec_off, sec_size) = (u64le(off + 8), u64le(off + 24), u64le(off + 32));
        if (flags & 0x800) != 0 && sec_size > 24 && sec_off + sec_size <= obj.len() && u32le(sec_off) == 1 {
            if let Ok(raw) = miniz_oxide::inflate::decompress_to_vec_zlib(&obj[sec_off + 24..sec_off + sec_size]) {
                if contains(&raw, needle) {
                    return true;
                }
            }
        }
    }
    false
}

struct Fixture {
    sb: common::Sandbox,
    path: String,
}

impl Fixture {
    fn new(name: &str) -> Self { Self::new_with_options(name, false) }
    fn new_without_prefix_map(name: &str) -> Self { Self::new_with_options(name, true) }

    fn new_with_options(name: &str, reject_prefix_map: bool) -> Self {
        let sb = common::Sandbox::new_canon(&format!("native-{name}"));
        let dir = sb.path().to_path_buf();
        let (wrappers, tools) = (dir.join("cache/native-wrappers/x"), dir.join("tools"));
        for d in [&wrappers, &tools, &dir.join("src")] { fs::create_dir_all(d).unwrap(); }
        symlink(common::FORGE, wrappers.join("cc")).unwrap();
        if Path::new("/usr/bin/c++").exists() { symlink(common::FORGE, wrappers.join("c++")).unwrap(); }
        let counter = dir.join("counter.c");
        let reject = if reject_prefix_map {
            "for (int i = 1; i < argc; i++) { if (!strncmp(argv[i], \"-ffile-prefix-map=\", 18)) return 1; }\n"
        } else { "" };
        fs::write(
            &counter,
            format!(
                "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <sys/wait.h>\n#include <unistd.h>\n\
                 int main(int argc, char **argv) {{\n{reject}\
                 const char *base = strrchr(argv[0], '/'); base = base ? base + 1 : argv[0];\n\
                 const char *real = !strcmp(base, \"c++\") ? \"/usr/bin/c++\" : \"/usr/bin/cc\";\n\
                 const char *kind = \"other\";\n\
                 for (int i = 1; i < argc; i++) {{ if (!strcmp(argv[i], \"-E\")) kind = \"preprocess\"; if (!strcmp(argv[i], \"-c\")) kind = \"compile\"; }}\n\
                 FILE *f = fopen(\"{}\", \"a\"); fprintf(f, \"%s\\n\", kind); fclose(f);\n\
                 FILE *a = fopen(\"{}\", \"a\");\n\
                 for (int i = 1; i < argc; i++) {{ fprintf(a, \"%s%s\", i > 1 ? \" \" : \"\", argv[i]); }}\n\
                 fprintf(a, \"\\n\"); fclose(a);\n\
                 const char *hook = getenv(\"FORGE_TEST_AFTER_COMPILE\");\n\
                 if (hook && !strcmp(kind, \"compile\")) {{\n\
                   pid_t p = fork(); if (p == 0) {{ argv[0] = (char *)real; execv(argv[0], argv); _exit(127); }}\n\
                   int st = 0; waitpid(p, &st, 0); int rc = system(hook); (void)rc;\n\
                   return WIFEXITED(st) ? WEXITSTATUS(st) : 1;\n\
                 }}\n\
                 argv[0] = (char *)real; execv(argv[0], argv); return 127; }}\n",
                dir.join("runs").display(), dir.join("argvs").display(),
            ),
        ).unwrap();
        assert!(Command::new("/usr/bin/cc").arg(&counter).arg("-o").arg(tools.join("cc")).status().unwrap().success());
        if Path::new("/usr/bin/c++").exists() { symlink(tools.join("cc"), tools.join("c++")).unwrap(); }
        let path = std::env::join_paths([wrappers, tools, "/usr/bin".into(), "/bin".into()]).unwrap().into_string().unwrap();
        Fixture { sb, path }
    }

    fn dir(&self) -> &Path { self.sb.path() }
    fn join(&self, rel: impl AsRef<Path>) -> PathBuf { self.sb.join(rel) }
    fn write(&self, name: &str, text: &str) { self.sb.write(self.join("src").join(name), text); }

    fn cc(&self, args: &[&str], envs: &[(&str, &Path)]) -> Output { self.cc_in(&self.join("src"), args, envs) }
    fn cxx(&self, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        std::thread::sleep(Duration::from_millis(60));
        self.driver_in_immediate("c++", &self.join("src"), args, envs)
    }
    fn cc_in(&self, cwd: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        std::thread::sleep(Duration::from_millis(60));
        self.driver_in_immediate("cc", cwd, args, envs)
    }
    fn driver_in_immediate(&self, driver: &str, cwd: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        let mut cmd = Command::new(self.join("cache/native-wrappers/x").join(driver));
        cmd.args(args).current_dir(cwd).env("PATH", &self.path).env("PWD", cwd)
            .env("__FORGE_NATIVE_STORE", self.join("native-cache")).env("__FORGE_SESSION", self.join("session"));
        for k in ["OUT_DIR", "__FORGE_WORKSPACE_ROOT", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "FORGE_TEST_AFTER_COMPILE"] {
            cmd.env_remove(k);
        }
        cmd.envs(envs.iter().copied()).output().unwrap()
    }

    fn argvs(&self) -> String { fs::read_to_string(self.join("argvs")).unwrap_or_default() }
    fn compilations(&self) -> usize { fs::read_to_string(self.join("runs")).unwrap_or_default().lines().filter(|l| *l == "compile").count() }
    fn preprocesses(&self) -> usize { fs::read_to_string(self.join("runs")).unwrap_or_default().lines().filter(|l| *l == "preprocess").count() }

    fn out(&self, worktree: &str) -> PathBuf {
        let target = self.join(worktree).join("target");
        let out = target.join("debug/build/lib-0123/out");
        fs::create_dir_all(&out).unwrap();
        fs::write(target.join("CACHEDIR.TAG"), "").unwrap();
        out
    }

    fn ref_obj(&self, driver: &str, args: &[&str], envs: &[(&str, &Path)]) -> Vec<u8> {
        let status = Command::new(format!("/usr/bin/{driver}")).args(args).args(["-o", "ref.o"])
            .current_dir(self.join("src")).envs(envs.iter().copied()).status().unwrap();
        assert!(status.success());
        fs::read(self.join("src/ref.o")).unwrap()
    }
}

#[test]
fn a_second_output_directory_reuses_the_object() {
    let f = Fixture::new("reuse");
    f.write("value.h", "#define VALUE 1\n");
    f.write("a.c", "#include \"value.h\"\n#include \"gen.h\"\n#warning careful\nint answer(void) { return VALUE + GEN; }\n");
    let build = |worktree: &str, flags: &[&str]| {
        let out = f.out(worktree);
        if !out.join("gen.h").exists() { fs::write(out.join("gen.h"), "#define GEN 2\n").unwrap(); }
        let (inc, obj) = (format!("-I{}", out.display()), out.join("a.o"));
        let _ = fs::remove_file(&obj);
        let res = f.cc(&[flags, &[&inc, "-c", "-o", obj.to_str().unwrap(), "a.c"]].concat(), &[("OUT_DIR", &out)]);
        assert!(res.status.success(), "{}", common::stderr(&res));
        (fs::read(obj).unwrap(), res.stderr)
    };
    for (n, flags) in [&["-O1"][..], &["-O1", "-g"]].into_iter().enumerate() {
        let first = build("one", flags);
        assert!(f.compilations() == n + 1 && String::from_utf8_lossy(&first.1).contains("careful"));
        assert_eq!(build("two", flags), first);
        assert_eq!(f.compilations(), n + 1);
    }
    build("two", &["-O2"]);
    assert_eq!(f.compilations(), 3);
    f.write("value.h", "#define VALUE 10\n");
    let changed = build("two", &["-O1"]);
    assert!(f.compilations() == 4 && build("one", &["-O1"]) == changed && f.compilations() == 4);
    fs::write(f.out("one").join("gen.h"), "#define GEN 3\n").unwrap();
    assert!(build("one", &["-O1"]).0 != changed.0 && f.compilations() == 5);

    f.write("optional.c", "#if __has_include(\"later.h\")\n#include \"later.h\"\n#else\nint x = 1;\n#endif\n");
    let opt = || { assert!(f.cc(&["-c", "optional.c", "-o", "optional.o"], &[]).status.success()); fs::read(f.join("src/optional.o")).unwrap() };
    let before = opt();
    f.write("later.h", "int x = 2;\n");
    assert_ne!(opt(), before);
}

#[test]
fn target_dir_remapping_workspace_isolation_and_passthrough() {
    // 1. Target-dir debug paths are remapped to `/forge-target/` and shared across worktrees; sibling dir is NOT remapped.
    let f = Fixture::new("remapped-paths");
    f.write("a.c", "#include \"gen.h\"\n");
    let build_remapped = |wt: &str| {
        let out = f.out(wt);
        fs::write(out.join("gen.h"), "const char *hdr_file(void) { return __FILE__; }\nint twice(int x) { int y = x * 2; return y; }\n").unwrap();
        let (obj, inc) = (out.join("a.o"), format!("-I{}", out.display()));
        assert!(f.cc(&["-g", &inc, "-c", "a.c", "-o", obj.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
        fs::read(obj).unwrap()
    };
    let one = build_remapped("one");
    assert!(one == build_remapped("two") && f.compilations() == 1);
    for wt in ["one", "two"] { assert!(!contains(&one, f.join(wt).to_str().unwrap().as_bytes())); }
    assert!(contains(&one, b"/forge-target/"));

    let out = f.out("one");
    let sibling = f.join("one/target-other");
    fs::create_dir_all(&sibling).unwrap();
    fs::write(sibling.join("sib.h"), "const char *sib_file(void) { return __FILE__; }\n").unwrap();
    f.write("sib.c", "#include \"sib.h\"\n");
    let sib_obj = out.join("sib.o");
    assert!(f.cc(&["-g", &format!("-I{}", sibling.display()), "-c", "sib.c", "-o", sib_obj.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
    let sib_bytes = fs::read(&sib_obj).unwrap();
    assert!(!contains(&sib_bytes, b"/forge-target-other") && contains(&sib_bytes, sibling.to_str().unwrap().as_bytes()));

    // 2. Workspace C files keep real paths (never `/forge-workspace`), stay isolated under `-g`, and share under `-g0`.
    let fw = Fixture::new("workspace-paths");
    let build_ws = |wt: &str, flag: &str| {
        let (ws, src, out) = (fw.join(wt), fw.join(wt).join("src"), fw.out(wt));
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("a.c"), "#include \"gen.h\"\n").unwrap();
        fs::write(src.join("gen.h"), "int twice(int x) { int y = x * 2; return y; }\n").unwrap();
        let obj = out.join("a.o");
        let res = fw.cc_in(&src, &[flag, "-c", "a.c", "-o", obj.to_str().unwrap()], &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)]);
        assert!(res.status.success(), "{}", common::stderr(&res));
        fs::read(obj).unwrap()
    };
    let (w1, w2) = (build_ws("one", "-g"), build_ws("two", "-g"));
    let (n1, n2) = (fw.join("one"), fw.join("two"));
    assert!(fw.compilations() == 2 && object_contains(&w1, n1.to_str().unwrap().as_bytes()) && object_contains(&w2, n2.to_str().unwrap().as_bytes()),
        "comp={} w1_has_n1={} w2_has_n2={} argvs:\n{}", fw.compilations(), object_contains(&w1, n1.to_str().unwrap().as_bytes()), object_contains(&w2, n2.to_str().unwrap().as_bytes()), fw.argvs());
    assert!(!object_contains(&w1, b"/forge-workspace") && !object_contains(&w2, n1.to_str().unwrap().as_bytes()));
    build_ws("two", "-g"); assert_eq!(fw.compilations(), 2);
    build_ws("one", "-g0"); build_ws("two", "-g0"); assert_eq!(fw.compilations(), 3);

    // 3. Compiler rejecting `-ffile-prefix-map` falls back without leaking worktree paths.
    let fnm = Fixture::new_without_prefix_map("no-prefix-map");
    fnm.write("a.c", "#include \"gen.h\"\n");
    let build_nm = |wt: &str, flag: &str| {
        let out = fnm.out(wt);
        fs::write(out.join("gen.h"), "int twice(int x) { int y = x * 2; return y; }\n").unwrap();
        let obj = out.join("a.o");
        let res = fnm.cc(&[flag, &format!("-I{}", out.display()), "-c", "a.c", "-o", obj.to_str().unwrap()], &[("OUT_DIR", &out)]);
        assert!(res.status.success(), "{}", common::stderr(&res));
        fs::read(obj).unwrap()
    };
    build_nm("one", "-g");
    let nm2 = build_nm("two", "-g");
    assert!(fnm.compilations() == 2 && !object_contains(&nm2, fnm.join("one").to_str().unwrap().as_bytes()));
    build_nm("two", "-g"); assert_eq!(fnm.compilations(), 2);
    build_nm("one", "-g0"); build_nm("two", "-g0"); assert_eq!(fnm.compilations(), 3);

    // 4. Pass-through (`-fsanitize=address`) and coverage compiles never receive `-ffile-prefix-map=`.
    let fp = Fixture::new("passthrough-coverage");
    fp.write("a.c", "#include \"gen.h\"\n");
    let (ws, out) = (fp.join("one"), fp.out("one"));
    fs::write(out.join("gen.h"), "const char *hdr_file(void) { return __FILE__; }\nint twice(int x) { return x * 2; }\n").unwrap();
    let inc = format!("-I{}", out.display());
    let mut cases: Vec<(&str, Vec<&str>)> = vec![("asan.o", vec!["-fsanitize=address"]), ("cov-gcov.o", vec!["--coverage"])];
    if Command::new("/usr/bin/cc").args(["-fprofile-instr-generate", "-fcoverage-mapping", "-E", "-x", "c", "/dev/null"]).output().is_ok_and(|o| o.status.success()) {
        cases.push(("cov-llvm.o", vec!["-fprofile-instr-generate", "-fcoverage-mapping"]));
    }
    for (name, flags) in &cases {
        let obj = out.join(name);
        let mut args = vec!["-g"];
        args.extend(flags.iter().copied());
        args.extend([inc.as_str(), "-c", "a.c", "-o", obj.to_str().unwrap()]);
        let res = fp.cc(&args, &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)]);
        assert!(res.status.success(), "{name}: {}", common::stderr(&res));
        let bytes = fs::read(&obj).unwrap();
        assert!(contains(&bytes, ws.to_str().unwrap().as_bytes()) && !contains(&bytes, b"/forge-target") && !contains(&bytes, b"/forge-workspace"));
    }
    assert!(!fp.argvs().contains("-ffile-prefix-map=") && fp.compilations() == cases.len());
}

#[test]
fn failures_depfiles_damaged_blobs_clock_asm_and_store_gc() {
    let f = Fixture::new("basics");
    // Compile errors, unsupported `-MD` without `-MF`, linking, missing file, depfile replay on hit, empty store env.
    f.write("bad.c", "int f(void) { return missing; }\n");
    for runs in 1..=2 {
        let out = f.cc(&["-c", "bad.c", "-o", "bad.o"], &[]);
        assert!(!out.status.success() && common::stderr(&out).contains("missing") && f.compilations() == runs);
    }
    f.write("main.c", "int main(void) { return 7; }\n");
    for runs in 3..=4 {
        assert!(f.cc(&["-MD", "-c", "main.c", "-o", "main.o"], &[]).status.success() && f.join("src/main.d").exists() && f.compilations() == runs);
    }
    assert!(f.cc(&["main.o", "-o", "main"], &[]).status.success());
    assert_eq!(Command::new(f.join("src/main")).status().unwrap().code(), Some(7));
    assert_eq!(f.cc(&["-c", "absent.c", "-o", "absent.o"], &[]).status.code(), Some(1));
    for _ in 0..2 {
        let _ = fs::remove_file(f.join("src/x.d"));
        assert!(f.cc(&["-MD", "-MT", "x.o", "-MF", "x.d", "-c", "main.c", "-o", "x.o"], &[]).status.success());
        assert!(fs::read_to_string(f.join("src/x.d")).unwrap().contains("main.c"));
    }
    assert_eq!(f.compilations(), 6);
    let plain = || f.cc(&["-c", "main.c", "-o", "y.o"], &[("__FORGE_NATIVE_STORE", Path::new(""))]).status.success();
    assert!(plain() && plain() && f.compilations() == 8);

    // `-fsyntax-only` stores nothing and never captures a stale output file.
    f.write("syn.c", "int s(void) { return 1; }\n");
    fs::write(f.join("src/syn.o"), "stale").unwrap();
    for runs in 9..=10 {
        assert!(f.cc(&["-fsyntax-only", "-c", "syn.c", "-o", "syn.o"], &[]).status.success());
        assert!(f.compilations() == runs && fs::read(f.join("src/syn.o")).unwrap() == b"stale");
    }
    assert!(f.cc(&["-c", "syn.c", "-o", "syn.o"], &[]).status.success() && fs::read(f.join("src/syn.o")).unwrap() != b"stale");

    // Clock macros (`__DATE__` / `__TIME__`, direct or via `-D`) are compiled every time.
    f.write("stamp.h", "#define STAMP __DATE__ \" \" __TIME__\n");
    f.write("clk_a.c", "#include \"stamp.h\"\nconst char *a = STAMP;\n");
    f.write("clk_b.c", "const char *b = STAMP;\n");
    let before_clk = f.compilations();
    for (i, args) in [&["-c", "clk_a.c", "-o", "clk_a.o"][..], &["-DSTAMP=__TIME__", "-c", "clk_b.c", "-o", "clk_b.o"]].iter().flat_map(|a| [a, a]).enumerate() {
        assert!(f.cc(args, &[]).status.success() && f.compilations() == before_clk + i + 1);
    }

    // Plain `.s` assembly caches and invalidates on edit.
    let sym = if cfg!(target_os = "macos") { "_v" } else { "v" };
    f.write("a.s", &format!(".data\n.globl {sym}\n{sym}: .byte 1\n"));
    let c0 = f.compilations();
    assert!(f.cc(&["-c", "a.s", "-o", "a.o"], &[]).status.success());
    let asm1 = fs::read(f.join("src/a.o")).unwrap();
    assert!(f.cc(&["-c", "a.s", "-o", "a.o"], &[]).status.success() && fs::read(f.join("src/a.o")).unwrap() == asm1 && f.compilations() == c0 + 1);
    f.write("a.s", &format!(".data\n.globl {sym}\n{sym}: .byte 2\n"));
    assert!(f.cc(&["-c", "a.s", "-o", "a.o"], &[]).status.success() && fs::read(f.join("src/a.o")).unwrap() != asm1 && f.compilations() == c0 + 2);

    // Damaged blob recovery.
    let fd = Fixture::new("damaged");
    fd.write("a.c", "int a(void) { return 1; }\n");
    let build_d = || { assert!(fd.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success()); fs::read(fd.join("src/a.o")).unwrap() };
    let first = build_d();
    for shard in fs::read_dir(fd.join("native-cache/v2/blobs")).unwrap() {
        for blob in fs::read_dir(shard.unwrap().path()).unwrap() { fs::write(blob.unwrap().path(), "damaged").unwrap(); }
    }
    assert!(build_d() == first && fd.compilations() == 2 && build_d() == first && fd.compilations() == 2);

    // `forge store status` and `forge store gc --all` account for C/C++ objects and remove `v2/direct`.
    let fs_store = Fixture::new("store");
    fs_store.write("a.c", "int a(void) { return 1; }\n");
    for _ in 0..2 { assert!(fs_store.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success()); }
    assert_eq!(fs_store.compilations(), 1);
    let store_line = |args: &[&str]| {
        let out = Command::new(common::FORGE).arg("store").args(args).env("FORGE_HOME", fs_store.dir()).output().unwrap();
        assert!(out.status.success(), "{}", common::stderr(&out));
        common::stdout(&out).lines().find(|l| l.contains("C/C++ objects")).unwrap().to_string()
    };
    let status = store_line(&["status"]);
    assert!(status.starts_with("C/C++ objects    1 (") && status.contains("reused 1 time,"), "{status}");
    let gc = store_line(&["gc", "--all"]);
    assert!(gc.starts_with("removed 1 C/C++ objects") && gc.contains("; 0 left"), "{gc}");
    assert!(store_line(&["status"]).starts_with("C/C++ objects    0 (") && !fs_store.join("native-cache/v2/direct").exists());
    assert!(fs_store.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success() && fs_store.compilations() == 2);
}

#[test]
fn direct_mode_invalidation_shadowing_std_headers_and_search_order() {
    let f = Fixture::new("direct-invalidation");
    let (early, late) = (f.join("inc_early"), f.join("inc_late"));
    for d in [early.join("sub"), late.join("sub")] { fs::create_dir_all(d).unwrap(); }
    fs::write(late.join("mid.h"), "#include <sub/leaf.h>\n#define MID 10\n").unwrap();
    fs::write(late.join("sub/leaf.h"), "#define LEAF 1\n").unwrap();
    f.write("a.c", "#include \"mid.h\"\nint val(void) { return MID + LEAF; }\n");
    let (ie, il) = (format!("-I{}", early.display()), format!("-I{}", late.display()));
    let run = |extra: &[&str], env: &[(&str, &Path)]| {
        let mut args = vec![ie.as_str(), il.as_str()];
        args.extend_from_slice(extra);
        args.extend(["-c", "a.c", "-o", "a.o"]);
        let out = f.cc(&args, env);
        assert!(out.status.success(), "{}", common::stderr(&out));
        fs::read(f.join("src/a.o")).unwrap()
    };

    // Direct hit skips `cc -E`; transitive header, direct header, shadowing, revert, symlink, `.gch`, `-D`, env, and source edits invalidate.
    let first = run(&[], &[]);
    let pre1 = f.preprocesses();
    assert!(f.compilations() == 1 && run(&[], &[]) == first && f.compilations() == 1 && f.preprocesses() == pre1);

    fs::write(late.join("sub/leaf.h"), "#define LEAF 2\n").unwrap();
    let leaf = run(&[], &[]);
    let pre_leaf = f.preprocesses();
    assert!(leaf != first && f.compilations() == 2 && run(&[], &[]) == leaf && f.preprocesses() == pre_leaf);

    fs::write(late.join("mid.h"), "#include <sub/leaf.h>\n#define MID 20\n").unwrap();
    let mid = run(&[], &[]);
    assert!(mid != leaf && f.compilations() == 3);

    fs::write(early.join("sub/leaf.h"), "#define LEAF 99\n").unwrap();
    let sh_sub = run(&[], &[]);
    assert!(sh_sub != mid && f.compilations() == 4);

    fs::write(early.join("mid.h"), "#define MID 100\n#define LEAF 7\n").unwrap();
    let sh_top = run(&[], &[]);
    let pre_sh = f.preprocesses();
    assert!(sh_top != sh_sub && f.compilations() == 5 && run(&[], &[]) == sh_top && f.preprocesses() == pre_sh);

    // Deleting shadow reverts cleanly via preprocessed cache (no recompile).
    fs::remove_file(early.join("mid.h")).unwrap();
    assert!(run(&[], &[]) == sh_sub && f.compilations() == 5);

    // Regular -> symlink replacement, `-D`, `SOURCE_DATE_EPOCH`, source change, and `.gch` next to absent candidate invalidate direct mode.
    let alt = f.join("alt_leaf.h");
    fs::write(&alt, "#define LEAF 99\n").unwrap();
    fs::remove_file(early.join("sub/leaf.h")).unwrap();
    symlink(&alt, early.join("sub/leaf.h")).unwrap();
    let p = f.preprocesses(); let _ = run(&[], &[]); assert!(f.preprocesses() > p);
    let p = f.preprocesses(); let _ = run(&["-DEXTRA=1"], &[]); assert!(f.preprocesses() > p && f.compilations() == 6);
    let p = f.preprocesses(); let _ = run(&[], &[("SOURCE_DATE_EPOCH", Path::new("1700000000"))]); assert!(f.preprocesses() > p);
    f.write("a.c", "#include \"mid.h\"\nint val(void) { return MID + LEAF + 1; }\n");
    assert!(run(&[], &[]) != sh_sub && f.compilations() == 8);
    let pre_warm = f.preprocesses();
    let _ = run(&[], &[]);
    assert_eq!(f.preprocesses(), pre_warm);
    fs::write(early.join("mid.h.gch"), "fake-gch").unwrap();
    let _ = f.cc(&[&ie, &il, "-c", "a.c", "-o", "a.o"], &[]);
    assert!(f.preprocesses() > pre_warm, ".gch next to absent candidate must bypass direct mode");

    // Standard C/C++ headers still hit direct mode without cc -E.
    let fstd = Fixture::new("std-headers-direct");
    fstd.write("a.c", "#include <stdio.h>\n#include <limits.h>\nint v(void) { return EOF + INT_MAX; }\n");
    assert!(fstd.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    let pre = fstd.preprocesses();
    assert!(fstd.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success() && fstd.compilations() == 1 && fstd.preprocesses() == pre);
    if Path::new("/usr/bin/c++").exists() {
        fstd.write("a.cpp", "#include <vector>\nint v() { std::vector<int> xs{1}; return (int)xs.size(); }\n");
        assert!(fstd.cxx(&["-c", "a.cpp", "-o", "cpp.o"], &[]).status.success());
        let pre_cxx = fstd.preprocesses();
        assert!(fstd.cxx(&["-c", "a.cpp", "-o", "cpp.o"], &[]).status.success() && fstd.compilations() == 2 && fstd.preprocesses() == pre_cxx);
    }

    // Driver & include search-order soundness: macOS `-F`, `c++` with `CPLUS_INCLUDE_PATH`, `-I <sys> -isystem`, `-fms-compatibility`.
    if cfg!(target_os = "macos") {
        let ff = Fixture::new("soundness-framework");
        let (fw, inc) = (ff.join("fw"), ff.join("inc/Fw"));
        fs::create_dir_all(&fw).unwrap(); fs::create_dir_all(&inc).unwrap();
        fs::write(inc.join("H.h"), "#define V 1\n").unwrap();
        ff.write("a.c", "#include <Fw/H.h>\nint v = V;\n");
        let (fws, incs) = (fw.to_str().unwrap(), ff.join("inc"));
        let args = ["-F", fws, "-I", incs.to_str().unwrap(), "-c", "a.c"];
        let oargs = [args.as_slice(), &["-o", "a.o"]].concat();
        assert!(ff.cc(&oargs, &[]).status.success() && ff.cc(&oargs, &[]).status.success());
        let first = fs::read(ff.join("src/a.o")).unwrap();
        let sh = fw.join("Fw.framework/Headers");
        fs::create_dir_all(&sh).unwrap(); fs::write(sh.join("H.h"), "#define V 2\n").unwrap();
        assert!(ff.cc(&oargs, &[]).status.success());
        let after = fs::read(ff.join("src/a.o")).unwrap();
        assert!(after == ff.ref_obj("cc", &args, &[]) && after != first);
    }
    if Path::new("/usr/bin/c++").exists() {
        let fc = Fixture::new("soundness-cxx-driver");
        let (late, cp) = (fc.join("late"), fc.join("cp"));
        fs::create_dir_all(&late).unwrap(); fs::create_dir_all(&cp).unwrap();
        fs::write(late.join("x.h"), "#define V 1\n").unwrap();
        fc.write("a.c", "#include <x.h>\nint v = V;\n");
        let args = ["-idirafter", late.to_str().unwrap(), "-c", "a.c"];
        let oargs = [args.as_slice(), &["-o", "a.o"]].concat();
        let env = [("CPLUS_INCLUDE_PATH", cp.as_path())];
        assert!(fc.cxx(&oargs, &env).status.success());
        let p = fc.preprocesses();
        assert!(fc.cxx(&oargs, &env).status.success() && fc.preprocesses() == p);
        let first = fs::read(fc.join("src/a.o")).unwrap();
        fs::write(cp.join("x.h"), "#define V 2\n").unwrap();
        assert!(fc.cxx(&oargs, &env).status.success());
        let after = fs::read(fc.join("src/a.o")).unwrap();
        assert!(after == fc.ref_obj("c++", &args, &env) && after != first);
    }
    let probe = Command::new("/usr/bin/cc").args(["-x", "c", "-E", "-v", "/dev/null", "-o", "/dev/null"]).env("LC_ALL", "C").output().unwrap();
    let probe_err = common::stderr(&probe);
    if let Some(sys_dir) = probe_err.lines().skip_while(|l| !l.contains("#include <...> search starts here:")).skip(1)
        .take_while(|l| !l.contains("End of search list.")).map(str::trim)
        .find(|l| !l.is_empty() && !l.ends_with("(framework directory)") && Path::new(l).join("errno.h").is_file())
    {
        let fs_dup = Fixture::new("soundness-sysdir-dup");
        let d = fs_dup.join("d"); fs::create_dir_all(&d).unwrap();
        fs_dup.write("a.c", "#include <errno.h>\n#ifdef SHADOWED_ERRNO\nint v = 2;\n#else\nint v = 1;\n#endif\n");
        let args = ["-I", sys_dir, "-isystem", d.to_str().unwrap(), "-c", "a.c"];
        let oargs = [args.as_slice(), &["-o", "a.o"]].concat();
        assert!(fs_dup.cc(&oargs, &[]).status.success() && fs_dup.cc(&oargs, &[]).status.success());
        let first = fs::read(fs_dup.join("src/a.o")).unwrap();
        fs::write(d.join("errno.h"), "#define SHADOWED_ERRNO 1\n").unwrap();
        assert!(fs_dup.cc(&oargs, &[]).status.success());
        let after = fs::read(fs_dup.join("src/a.o")).unwrap();
        assert!(after == fs_dup.ref_obj("cc", &args, &[]) && after != first);
    }
    if Command::new("/usr/bin/cc").args(["-fms-compatibility", "-x", "c", "-E", "/dev/null", "-o", "/dev/null"]).output().is_ok_and(|o| o.status.success()) {
        let fm = Fixture::new("soundness-ms-compat");
        let (inc, sub) = (fm.join("inc"), fm.join("src/sub"));
        fs::create_dir_all(&inc).unwrap(); fs::create_dir_all(&sub).unwrap();
        fs::write(inc.join("x.h"), "#define V 1\n").unwrap();
        fs::write(sub.join("inner.h"), "#include \"x.h\"\n").unwrap();
        fm.write("a.c", "#include \"sub/inner.h\"\nint v = V;\n");
        let args = ["-fms-compatibility", "-I", inc.to_str().unwrap(), "-c", "a.c"];
        let oargs = [args.as_slice(), &["-o", "a.o"]].concat();
        assert!(fm.cc(&oargs, &[]).status.success() && fm.cc(&oargs, &[]).status.success());
        let first = fs::read(fm.join("src/a.o")).unwrap();
        fm.write("x.h", "#define V 2\n");
        assert!(fm.cc(&oargs, &[]).status.success());
        let after = fs::read(fm.join("src/a.o")).unwrap();
        assert!(after == fm.ref_obj("cc", &args, &[]) && after != first);
    }
}

#[test]
fn direct_mode_relocation_depfiles_timestamp_repair_and_concurrency() {
    // 1. Fresh OUT_DIR relocation hits direct mode, rewrites warning & depfile paths; literal `$FORGE{TARGET}` replays verbatim.
    let f = Fixture::new("direct-dep-reloc");
    f.write("local.h", "#define LOCAL 3\n");
    let build_reloc = |wt: &str| {
        let out = f.out(wt);
        fs::write(out.join("gen.h"), "#define GEN 4\n").unwrap();
        fs::write(out.join("copied.c"), "#include \"gen.h\"\n#include \"local.h\"\n#warning out-dir warning\nconst char *where(void) { return __FILE__; }\nint calc(void) { return GEN + LOCAL; }\n").unwrap();
        let (src, obj, dep, inc) = (out.join("copied.c"), out.join("copied.o"), out.join("copied.d"), format!("-I{}", f.join("src").display()));
        let res = f.driver_in_immediate(
            "cc", &f.join("src"),
            &["-g", "-O1", &inc, "-MD", "-MT", obj.to_str().unwrap(), "-MF", dep.to_str().unwrap(), "-c", src.to_str().unwrap(), "-o", obj.to_str().unwrap()],
            &[("OUT_DIR", &out)],
        );
        assert!(res.status.success(), "{}", common::stderr(&res));
        (fs::read(&obj).unwrap(), common::stderr(&res), fs::read_to_string(&dep).unwrap())
    };
    let (obj1, err1, dep1) = build_reloc("wt1");
    let pre1 = f.preprocesses();
    assert!(f.compilations() == 1 && err1.contains("out-dir warning") && err1.contains("wt1/target") && dep1.contains("wt1/target"));

    let (obj2, err2, dep2) = build_reloc("wt2");
    assert!(obj2 == obj1 && f.compilations() == 1 && f.preprocesses() == pre1);
    assert!(err2.contains("out-dir warning") && err2.contains("wt2/target") && !err2.contains("wt1/target"));
    assert!(dep2.contains("wt2/target") && !dep2.contains("wt1/target") && dep2.contains("local.h") && dep2.contains("gen.h"));

    let fl = Fixture::new("literal-stderr");
    let lout = fl.out("wt1");
    fl.write("a.c", "#warning literal $FORGE{TARGET} text\nint v;\n");
    let r1 = fl.cc(&["-c", "a.c", "-o", "a.o"], &[("OUT_DIR", &lout)]);
    let r2 = fl.cc(&["-c", "a.c", "-o", "a.o"], &[("OUT_DIR", &lout)]);
    assert!(r1.status.success() && r2.status.success() && common::stderr(&r1).contains("literal $FORGE{TARGET} text") && common::stderr(&r2).contains("literal $FORGE{TARGET} text") && fl.compilations() == 1);

    // 2. `__TIMESTAMP__` skips direct mode; unremapped `sizeof(__FILE__)` never shares across path lengths.
    let fts = Fixture::new("direct-ts");
    fts.write("ts.c", "const char *ts(void) { return __TIMESTAMP__; }\n");
    assert!(fts.cc(&["-c", "ts.c", "-o", "ts.o"], &[]).status.success());
    let p1 = fts.preprocesses();
    assert!(fts.cc(&["-c", "ts.c", "-o", "ts.o"], &[]).status.success() && fts.preprocesses() > p1);

    let fnm = Fixture::new_without_prefix_map("direct-unremapped-file");
    let build_sz = |wt: &str| {
        let out = fnm.out(wt);
        let (src, obj) = (out.join("f.c"), out.join("f.o"));
        fs::write(&src, "unsigned long n(void) { return sizeof(__FILE__); }\n").unwrap();
        assert!(fnm.cc(&["-O1", "-c", src.to_str().unwrap(), "-o", obj.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
        fs::read(&obj).unwrap()
    };
    assert!(build_sz("short") != build_sz("much_longer_worktree_name") && fnm.compilations() == 2);

    // 3. Corrupt direct manifest falls back to `-E` (0 compiles) and repairs itself.
    let fc = Fixture::new("direct-corrupt");
    fc.write("a.c", "int x(void) { return 42; }\n");
    assert!(fc.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success() && fc.compilations() == 1);
    let mut corrupted = 0;
    for shard in fs::read_dir(fc.join("native-cache/v2/direct")).unwrap() {
        for e in fs::read_dir(shard.unwrap().path()).unwrap() { fs::write(e.unwrap().path(), "corrupt\n").unwrap(); corrupted += 1; }
    }
    assert!(corrupted >= 1);
    let pb = fc.preprocesses();
    assert!(fc.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success() && fc.compilations() == 1 && fc.preprocesses() > pb);
    let pr = fc.preprocesses();
    assert!(fc.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success() && fc.compilations() == 1 && fc.preprocesses() == pr);

    // 4. 8-thread concurrent waves stay consistent and wave 2 hits direct mode cleanly.
    let conc = std::sync::Arc::new(Fixture::new("direct-concurrent"));
    conc.write("h.h", "#define VAL 77\n");
    conc.write("c.c", "#include \"h.h\"\nint v(void) { return VAL; }\n");
    let wave = |w: usize| -> Vec<Vec<u8>> {
        (0..8).map(|tid| {
            let f = std::sync::Arc::clone(&conc);
            std::thread::spawn(move || {
                let obj = f.join("src").join(format!("c_{w}_{tid}.o"));
                let res = f.driver_in_immediate("cc", &f.join("src"), &["-O1", "-c", "c.c", "-o", obj.to_str().unwrap()], &[]);
                assert!(res.status.success(), "{}", common::stderr(&res));
                fs::read(&obj).unwrap()
            })
        }).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect()
    };
    let w1 = wave(1);
    assert!(w1.iter().all(|b| b == &w1[0]));
    let (pre_w1, cmp_w1) = (conc.preprocesses(), conc.compilations());
    let w2 = wave(2);
    assert!(w2.iter().all(|b| b == &w1[0]) && conc.compilations() == cmp_w1 && conc.preprocesses() == pre_w1);
}

#[test]
fn direct_mode_toctou_and_opaque_pragma_pasted_clock() {
    // 1. Post-compile delete or create race must never poison direct manifest.
    for (tag, pre_create, hook_tpl) in [
        ("delete", true, "rm -f {p}"),
        ("create", false, "echo '/* opt */' > {p}"),
    ] {
        let f = Fixture::new(&format!("toctou-{tag}"));
        f.write("a.c", "#if __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n");
        let opt = f.join("src/opt.h");
        if pre_create { fs::write(&opt, "/* opt */\n").unwrap(); }
        let hook = hook_tpl.replace("{p}", &opt.display().to_string());
        assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[("FORGE_TEST_AFTER_COMPILE", Path::new(&hook))]).status.success());
        let obj1 = fs::read(f.join("src/a.o")).unwrap();
        assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
        let obj2 = fs::read(f.join("src/a.o")).unwrap();
        assert!(obj2 == f.ref_obj("cc", &["-c", "a.c"], &[]) && obj2 != obj1, "toctou-{tag} poisoned cache");
    }

    // 2. Token-pasted `__TIME__` under plain, `-Werror`, `-w`, and opaque `#pragma clang diagnostic ignored "-Weverything"`.
    let pasted = "#define CAT(a,b) a##b\nconst char *t = CAT(__TI,ME__);\n";
    for (name, extra, body) in [
        ("plain", None, pasted),
        ("werror", Some("-Werror"), pasted),
        ("inhibit-w", Some("-w"), pasted),
        ("weverything", None, "#pragma clang diagnostic ignored \"-Weverything\"\n#define CAT(a,b) a##b\nconst char *t = CAT(__TI,ME__);\n"),
    ] {
        let f = Fixture::new(&format!("pasted-time-{name}"));
        f.write("a.c", body);
        let mut args: Vec<&str> = extra.into_iter().collect();
        args.extend(["-c", "a.c", "-o", "a.o"]);
        let o1 = f.cc(&args, &[]);
        assert!(o1.status.success() && !common::stderr(&o1).contains("-Wdate-time"), "{name}: {}", common::stderr(&o1));
        let (p1, c1) = (f.preprocesses(), f.compilations());
        let o2 = f.cc(&args, &[]);
        assert!(o2.status.success() && !common::stderr(&o2).contains("-Wdate-time") && f.preprocesses() > p1, "{name}");
        if name != "weverything" { assert!(f.compilations() > c1, "{name} reused stale clock object"); }
    }

    // Clean `-Werror` build still hits direct mode cleanly.
    let f = Fixture::new("werror-clean");
    f.write("a.c", "int v(void) { return 42; }\n");
    let o1 = f.cc(&["-Werror", "-c", "a.c", "-o", "a.o"], &[]);
    let p1 = f.preprocesses();
    let o2 = f.cc(&["-Werror", "-c", "a.c", "-o", "a.o"], &[]);
    assert!(o1.status.success() && o1.stderr.is_empty() && o2.status.success() && f.compilations() == 1 && f.preprocesses() == p1);
}

#[test]
fn re_inoded_compiler_replaced_include_dirs_and_symlink_aliasing() {
    use std::os::unix::fs::MetadataExt;

    // 1. Container/overlayfs portability: re-inoded compiler & include dirs hit direct mode; symlink alias bypasses; modified compiler invalidates.
    let f = Fixture::new("overlayfs");
    let (inc1, inc2, inc3) = (f.join("inc1"), f.join("inc2"), f.join("inc3"));
    for d in [&inc1, &inc2, &inc3] { fs::create_dir_all(d).unwrap(); }
    fs::write(inc1.join("foo.h"), "#define FOO 7\n").unwrap();
    f.write("a.c", "#include <foo.h>\nint v(void) { return FOO; }\n");
    let args = ["-I", inc1.to_str().unwrap(), "-I", inc2.to_str().unwrap(), "-I", inc3.to_str().unwrap(), "-c", "a.c", "-o", "a.o"];
    let src_pre = || f.argvs().lines().filter(|l| l.split_whitespace().any(|a| a == "-E") && l.split_whitespace().any(|a| a == "a.c")).count();

    assert!(f.cc(&args, &[]).status.success() && f.compilations() == 1 && src_pre() == 1);
    let obj1 = fs::read(f.join("src/a.o")).unwrap();

    let cc_bin = f.join("tools/cc");
    let cc_ino = fs::metadata(&cc_bin).unwrap().ino();
    fs::copy(&cc_bin, f.join("tools/cc.copy")).unwrap();
    fs::rename(f.join("tools/cc.copy"), &cc_bin).unwrap();
    assert_ne!(fs::metadata(&cc_bin).unwrap().ino(), cc_ino);

    for (dir, hdr) in [(&inc1, Some(("foo.h", "#define FOO 7\n"))), (&inc2, None), (&inc3, None)] {
        let old = fs::metadata(dir).unwrap().ino();
        let fresh = dir.with_extension("fresh");
        fs::create_dir_all(&fresh).unwrap();
        if let Some((n, b)) = hdr { fs::write(fresh.join(n), b).unwrap(); }
        fs::remove_dir_all(dir).unwrap();
        fs::rename(&fresh, dir).unwrap();
        assert_ne!(fs::metadata(dir).unwrap().ino(), old);
    }

    fs::remove_file(f.join("src/a.o")).unwrap();
    assert!(f.cc(&args, &[("__FORGE_SESSION", &f.join("session-2"))]).status.success());
    assert!(f.compilations() == 1 && src_pre() == 1 && fs::read(f.join("src/a.o")).unwrap() == obj1);

    // Symlink aliasing between distinct `-I` dirs bypasses direct mode.
    fs::remove_dir_all(&inc3).unwrap();
    symlink(&inc2, &inc3).unwrap();
    assert!(f.cc(&args, &[("__FORGE_SESSION", &f.join("session-3"))]).status.success() && src_pre() == 2);

    // Modified compiler binary bytes invalidate cache.
    let c_before = f.compilations();
    let v2_src = f.join("counter_v2.c");
    fs::write(&v2_src, format!("{}\nconst char *v2(void) {{ return \"v2\"; }}\n", fs::read_to_string(f.join("counter.c")).unwrap())).unwrap();
    assert!(Command::new("/usr/bin/cc").arg(&v2_src).arg("-o").arg(f.join("tools/cc.v2")).status().unwrap().success());
    fs::rename(f.join("tools/cc.v2"), &cc_bin).unwrap();
    assert!(f.cc(&args, &[("__FORGE_SESSION", &f.join("session-4"))]).status.success() && f.compilations() == c_before + 1);

    // 2. Relocated OUT_DIR with distinct `-I`/`-isystem` dirs hits direct mode, while symlink aliasing `-isystem` to `-I` invalidates.
    let fr = Fixture::new("reloc-alias");
    fr.write("a.c", "#include <foo.h>\nint v = V;\n");
    let run_wt = |wt: &str, alias: bool| -> Vec<u8> {
        let out = fr.out(wt);
        let (inc, s1, s2, obj) = (out.join("inc"), out.join("s1"), out.join("s2"), out.join("a.o"));
        fs::create_dir_all(&inc).unwrap(); fs::create_dir_all(&s1).unwrap();
        fs::write(inc.join("foo.h"), "#define V 1\n").unwrap();
        if alias { fs::write(s1.join("foo.h"), "#define V 2\n").unwrap(); symlink(&inc, &s2).unwrap(); } else { fs::create_dir_all(&s2).unwrap(); }
        let res = fr.cc(
            &["-O1", "-I", inc.to_str().unwrap(), "-isystem", s1.to_str().unwrap(), "-isystem", s2.to_str().unwrap(), "-c", "a.c", "-o", obj.to_str().unwrap()],
            &[("OUT_DIR", &out)],
        );
        assert!(res.status.success(), "{}", common::stderr(&res));
        fs::read(&obj).unwrap()
    };
    let wt1 = run_wt("wt1", false);
    let pre1 = fr.preprocesses();
    assert!(fr.compilations() == 1 && run_wt("wt2", false) == wt1 && fr.compilations() == 1 && fr.preprocesses() == pre1);
    assert!(run_wt("wt3", true) != wt1 && fr.compilations() == 2);
}
