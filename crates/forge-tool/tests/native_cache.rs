//! The built-in C object cache, through an alias of the forge binary.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

struct Fixture {
    dir: PathBuf,
    path: String,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Fixture {
    /// `cc` is an alias of forge, and the compiler behind it a program that
    /// notes each run and calls the system's.
    fn new(name: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-native-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let (wrappers, tools) = (dir.join("cache/native-wrappers/x"), dir.join("tools"));
        for d in [&wrappers, &tools, &dir.join("src")] {
            fs::create_dir_all(d).unwrap();
        }
        let dir = dir.canonicalize().unwrap();
        symlink(env!("CARGO_BIN_EXE_forge"), wrappers.join("cc")).unwrap();
        let counter = dir.join("counter.c");
        fs::write(
            &counter,
            format!(
                "#include <stdio.h>\n#include <string.h>\n#include <unistd.h>\n\
                 int main(int argc, char **argv) {{\n\
                 const char *kind = \"other\";\n\
                 for (int i = 1; i < argc; i++) {{ if (!strcmp(argv[i], \"-E\")) kind = \"preprocess\"; if (!strcmp(argv[i], \"-c\")) kind = \"compile\"; }}\n\
                 FILE *f = fopen(\"{}\", \"a\"); fprintf(f, \"%s\\n\", kind); fclose(f);\n\
                 argv[0] = \"/usr/bin/cc\"; execv(argv[0], argv); return 127; }}\n",
                dir.join("runs").display()
            ),
        )
        .unwrap();
        assert!(Command::new("/usr/bin/cc").arg(&counter).arg("-o").arg(dir.join("tools/cc")).status().unwrap().success());
        let path = std::env::join_paths([dir.join("cache/native-wrappers/x"), dir.join("tools"), "/usr/bin".into(), "/bin".into()]).unwrap();
        Fixture { path: path.into_string().unwrap(), dir }
    }

    fn cc(&self, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        // Sources written just now are not stored where times are coarse.
        std::thread::sleep(Duration::from_millis(60));
        Command::new(self.dir.join("cache/native-wrappers/x/cc"))
            .args(args)
            .current_dir(self.dir.join("src"))
            .env("PATH", &self.path)
            .env("PWD", self.dir.join("src"))
            .env("__FORGE_NATIVE_STORE", self.dir.join("native-cache"))
            .env("__FORGE_SESSION", self.dir.join("session"))
            .env_remove("OUT_DIR")
            .envs(envs.iter().copied())
            .output()
            .unwrap()
    }

    fn compilations(&self) -> usize {
        fs::read_to_string(self.dir.join("runs")).unwrap_or_default().lines().filter(|l| *l == "compile").count()
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.dir.join("src").join(name), text).unwrap();
    }

    /// A target directory, and the `OUT_DIR` of a build script in it.
    fn out(&self, worktree: &str) -> PathBuf {
        let target = self.dir.join(worktree).join("target");
        let out = target.join("debug/build/lib-0123/out");
        fs::create_dir_all(&out).unwrap();
        fs::write(target.join("CACHEDIR.TAG"), "").unwrap();
        out
    }
}

#[test]
fn a_second_output_directory_reuses_the_object() {
    let f = Fixture::new("reuse");
    f.write("value.h", "#define VALUE 1\n");
    f.write("a.c", "#include \"value.h\"\n#include \"gen.h\"\n#warning careful\nint answer(void) { return VALUE + GEN; }\n");
    let build = |worktree: &str, flags: &[&str]| {
        let out = f.out(worktree);
        if !out.join("gen.h").exists() {
            fs::write(out.join("gen.h"), "#define GEN 2\n").unwrap();
        }
        let (include, object) = (format!("-I{}", out.display()), out.join("a.o"));
        let _ = fs::remove_file(&object);
        let result = f.cc(&[flags, &[&include, "-c", "-o", object.to_str().unwrap(), "a.c"]].concat(), &[("OUT_DIR", &out)]);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        (fs::read(object).unwrap(), result.stderr)
    };
    for (n, flags) in [&["-O1"][..], &["-O1", "-g"]].into_iter().enumerate() {
        let first = build("one", flags);
        assert_eq!(f.compilations(), n + 1);
        assert!(String::from_utf8_lossy(&first.1).contains("careful"));
        // The second directory has the same object and the same warnings
        // without running the compiler.
        assert_eq!(build("two", flags), first);
        assert_eq!(f.compilations(), n + 1);
    }
    // Other options, another header, and a header that appears.
    build("two", &["-O2"]);
    assert_eq!(f.compilations(), 3);
    f.write("value.h", "#define VALUE 10\n");
    let changed = build("two", &["-O1"]);
    assert_eq!(f.compilations(), 4);
    assert_eq!(build("one", &["-O1"]), changed);
    assert_eq!(f.compilations(), 4);
    fs::write(f.out("one").join("gen.h"), "#define GEN 3\n").unwrap();
    assert_ne!(build("one", &["-O1"]).0, changed.0);
    assert_eq!(f.compilations(), 5);
    f.write("optional.c", "#if __has_include(\"later.h\")\n#include \"later.h\"\n#else\nint x = 1;\n#endif\n");
    let optional = || {
        assert!(f.cc(&["-c", "optional.c", "-o", "optional.o"], &[]).status.success());
        fs::read(f.dir.join("src/optional.o")).unwrap()
    };
    let before = optional();
    f.write("later.h", "int x = 2;\n");
    assert_ne!(optional(), before);
}

#[test]
fn target_dir_debug_paths_are_remapped_and_shared_across_worktrees() {
    let f = Fixture::new("remapped-paths");
    f.write("a.c", "#include \"gen.h\"\n");
    let build = |worktree: &str| {
        let out = f.out(worktree);
        fs::write(
            out.join("gen.h"),
            "const char *hdr_file(void) { return __FILE__; }\nint twice(int x) { int y = x * 2; return y; }\n",
        )
        .unwrap();
        let object = out.join("a.o");
        let include = format!("-I{}", out.display());
        assert!(f.cc(&["-g", &include, "-c", "a.c", "-o", object.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
        fs::read(object).unwrap()
    };
    let one = build("one");
    let two = build("two");
    // `-ffile-prefix-map` removes the target directory from DWARF and `__FILE__`
    // so both worktrees produce and reuse the same relocatable object.
    assert_eq!(one, two);
    assert_eq!(f.compilations(), 1);
    for worktree in ["one", "two"] {
        let needle = f.dir.join(worktree);
        let needle = needle.to_str().unwrap().as_bytes();
        assert!(!one.windows(needle.len()).any(|w| w == needle), "target_dir leaked for {worktree}");
    }
    assert!(one.windows(b"/forge-target".len()).any(|w| w == b"/forge-target"));
}

#[test]
fn an_object_with_a_path_stays_where_the_path_is_right() {
    let f = Fixture::new("paths");
    f.write("a.c", "const char *where(void) { return OUT_PATH; }\n");
    let build = |worktree: &str, macro_val: Option<&str>| {
        let out = f.out(worktree);
        let object = out.join("a.o");
        let def = format!("-DOUT_PATH=\"{}\"", macro_val.unwrap_or_else(|| out.to_str().unwrap()));
        assert!(f.cc(&["-g", &def, "-c", "a.c", "-o", object.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
        fs::read(object).unwrap()
    };
    // An explicit macro string embedding OUT_DIR is not rewritten by
    // `-ffile-prefix-map` and must stay keyed to its own worktree.
    build("one", None);
    let two = build("two", None);
    assert_eq!(f.compilations(), 2);
    let needle = f.dir.join("one");
    let needle = needle.to_str().unwrap().as_bytes();
    assert!(!two.windows(needle.len()).any(|w| w == needle));
    build("two", None);
    assert_eq!(f.compilations(), 2);
    // Without the local path embedded, both worktrees share the object.
    build("one", Some("portable"));
    build("two", Some("portable"));
    assert_eq!(f.compilations(), 3);
}

#[test]
fn failures_and_other_commands_are_the_compiler_s() {
    let f = Fixture::new("failures");
    f.write("bad.c", "int f(void) { return missing; }\n");
    for runs in 1..=2 {
        let out = f.cc(&["-c", "bad.c", "-o", "bad.o"], &[]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("missing"));
        assert_eq!(f.compilations(), runs);
    }
    f.write("main.c", "int main(void) { return 7; }\n");
    for runs in 3..=4 {
        // A dependency file without its name is not understood.
        assert!(f.cc(&["-MD", "-c", "main.c", "-o", "main.o"], &[]).status.success());
        assert!(f.dir.join("src/main.d").exists());
        assert_eq!(f.compilations(), runs);
    }
    assert!(f.cc(&["main.o", "-o", "main"], &[]).status.success());
    assert_eq!(Command::new(f.dir.join("src/main")).status().unwrap().code(), Some(7));
    assert_eq!(f.cc(&["-c", "absent.c", "-o", "absent.o"], &[]).status.code(), Some(1));
    // A hit still writes the dependency file that was asked for.
    for _ in 0..2 {
        let _ = fs::remove_file(f.dir.join("src/x.d"));
        assert!(f.cc(&["-MD", "-MT", "x.o", "-MF", "x.d", "-c", "main.c", "-o", "x.o"], &[]).status.success());
        assert!(fs::read_to_string(f.dir.join("src/x.d")).unwrap().contains("main.c"));
    }
    assert_eq!(f.compilations(), 6, "the missing file and one of the two");
    // Without the front-end's variable the alias is only the compiler.
    let plain = || f.cc(&["-c", "main.c", "-o", "y.o"], &[("__FORGE_NATIVE_STORE", Path::new(""))]).status.success();
    assert!(plain() && plain());
    assert_eq!(f.compilations(), 8);
}

#[test]
fn a_damaged_entry_is_compiled_again() {
    let f = Fixture::new("damaged");
    f.write("a.c", "int a(void) { return 1; }\n");
    let build = || {
        assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
        fs::read(f.dir.join("src/a.o")).unwrap()
    };
    let first = build();
    for shard in fs::read_dir(f.dir.join("native-cache/v1/blobs")).unwrap() {
        for blob in fs::read_dir(shard.unwrap().path()).unwrap() {
            fs::write(blob.unwrap().path(), "damaged").unwrap();
        }
    }
    assert_eq!(build(), first);
    assert_eq!(f.compilations(), 2);
    assert_eq!(build(), first);
    assert_eq!(f.compilations(), 2);
}

#[test]
fn a_compilation_without_an_object_stores_nothing() {
    let f = Fixture::new("syntax-only");
    f.write("a.c", "int a(void) { return 1; }\n");
    fs::write(f.dir.join("src/a.o"), "stale").unwrap();
    for runs in 1..=2 {
        assert!(f.cc(&["-fsyntax-only", "-c", "a.c", "-o", "a.o"], &[]).status.success());
        assert_eq!(f.compilations(), runs);
        assert_eq!(fs::read(f.dir.join("src/a.o")).unwrap(), b"stale");
    }
    // The stale file is not taken for the object.
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_ne!(fs::read(f.dir.join("src/a.o")).unwrap(), b"stale");
}

#[test]
fn sources_that_name_the_clock_are_compiled_each_time() {
    let f = Fixture::new("clock");
    f.write("stamp.h", "#define STAMP __DATE__ \" \" __TIME__\n");
    f.write("a.c", "#include \"stamp.h\"\nconst char *a = STAMP;\n");
    f.write("b.c", "const char *b = STAMP;\n");
    let builds = [&["-c", "a.c", "-o", "a.o"][..], &["-DSTAMP=__TIME__", "-c", "b.c", "-o", "b.o"]];
    for (n, args) in builds.iter().flat_map(|args| [args, args]).enumerate() {
        assert!(f.cc(args, &[]).status.success());
        assert_eq!(f.compilations(), n + 1);
    }
}

#[test]
fn store_commands_include_the_objects() {
    let f = Fixture::new("store");
    f.write("a.c", "int a(void) { return 1; }\n");
    for _ in 0..2 {
        assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    }
    assert_eq!(f.compilations(), 1);
    let store = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_forge")).arg("store").args(args).env("FORGE_HOME", &f.dir).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8(out.stdout).unwrap();
        text.lines().find(|l| l.contains("C/C++ objects")).unwrap_or_else(|| panic!("{text}")).to_string()
    };
    let status = store(&["status"]);
    assert!(status.starts_with("C/C++ objects    1 (") && status.contains("reused 1 times"), "{status}");
    let gc = store(&["gc", "--all"]);
    assert!(gc.starts_with("removed 1 C/C++ objects") && gc.contains("; 0 left"), "{gc}");
    assert!(store(&["status"]).starts_with("C/C++ objects    0 ("));
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_eq!(f.compilations(), 2);
}
