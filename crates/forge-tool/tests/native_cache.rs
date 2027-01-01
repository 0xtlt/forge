//! The built-in C object cache, through an alias of the forge binary.
#![cfg(unix)]

use std::fs;
use std::io::Read;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

/// Checks whether `needle` appears in raw `object` bytes or inside any
/// decompressed ELF `SHF_COMPRESSED` (zlib or zstd) section.
fn object_contains_bytes(object: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return false;
    }
    if object.windows(needle.len()).any(|w| w == needle) {
        return true;
    }
    if !object.starts_with(b"\x7fELF") || object.len() < 0x34 {
        return false;
    }
    let is64 = match object[4] {
        1 => false,
        2 => true,
        _ => return false,
    };
    if is64 && object.len() < 0x40 {
        return false;
    }
    let be = match object[5] {
        1 => false,
        2 => true,
        _ => return false,
    };
    let u16_at = |buf: &[u8], off: usize| {
        let b: [u8; 2] = buf[off..off + 2].try_into().unwrap();
        if be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }
    };
    let u32_at = |buf: &[u8], off: usize| {
        let b: [u8; 4] = buf[off..off + 4].try_into().unwrap();
        if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
    };
    let u64_at = |buf: &[u8], off: usize| {
        let b: [u8; 8] = buf[off..off + 8].try_into().unwrap();
        if be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) }
    };
    let (shoff, shentsize, mut shnum) = if is64 {
        (u64_at(object, 0x28) as usize, u16_at(object, 0x3a) as usize, u16_at(object, 0x3c) as usize)
    } else {
        (u32_at(object, 0x20) as usize, u16_at(object, 0x2e) as usize, u16_at(object, 0x30) as usize)
    };
    if shoff == 0 || shentsize < if is64 { 0x40 } else { 0x28 } {
        return false;
    }
    if shnum == 0 {
        let sh0 = &object[shoff..shoff + shentsize];
        shnum = if is64 { u64_at(sh0, 0x20) as usize } else { u32_at(sh0, 0x14) as usize };
    }
    for i in 0..shnum {
        let h = &object[shoff + i * shentsize..shoff + (i + 1) * shentsize];
        let (ty, flags, off, size) = if is64 {
            (u32_at(h, 4), u64_at(h, 8), u64_at(h, 0x18) as usize, u64_at(h, 0x20) as usize)
        } else {
            (u32_at(h, 4), u64::from(u32_at(h, 8)), u32_at(h, 0x10) as usize, u32_at(h, 0x14) as usize)
        };
        if ty == 0 || ty == 8 || (flags & 0x800) == 0 {
            continue;
        }
        let sec = &object[off..off + size];
        let (ch_type, ch_size, payload) = if is64 {
            (u32_at(sec, 0), u64_at(sec, 8) as usize, &sec[24..])
        } else {
            (u32_at(sec, 0), u32_at(sec, 4) as usize, &sec[12..])
        };
        let decoded = match ch_type {
            1 => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(payload, ch_size).unwrap(),
            2 => {
                let mut dec = zstd::stream::read::Decoder::with_buffer(payload).unwrap();
                let mut out = Vec::with_capacity(ch_size);
                dec.read_to_end(&mut out).unwrap();
                out
            }
            other => panic!("unexpected ELF compression type {other}"),
        };
        if decoded.windows(needle.len()).any(|w| w == needle) {
            return true;
        }
    }
    false
}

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
        Fixture::new_with_options(name, false, None)
    }

    fn new_without_prefix_map(name: &str) -> Fixture {
        Fixture::new_with_options(name, true, None)
    }

    fn new_with_options(
        name: &str,
        reject_prefix_map: bool,
        extra_compile_flag: Option<&str>,
    ) -> Fixture {
        let dir = std::env::temp_dir().join(format!("forge-native-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let (wrappers, tools) = (dir.join("cache/native-wrappers/x"), dir.join("tools"));
        for d in [&wrappers, &tools, &dir.join("src")] {
            fs::create_dir_all(d).unwrap();
        }
        let dir = dir.canonicalize().unwrap();
        symlink(env!("CARGO_BIN_EXE_forge"), wrappers.join("cc")).unwrap();
        if Path::new("/usr/bin/c++").exists() {
            symlink(env!("CARGO_BIN_EXE_forge"), wrappers.join("c++")).unwrap();
        }
        let counter = dir.join("counter.c");
        let reject = if reject_prefix_map {
            "for (int i = 1; i < argc; i++) { if (!strncmp(argv[i], \"-ffile-prefix-map=\", 18)) return 1; }\n"
        } else {
            ""
        };
        let extra = match extra_compile_flag {
            Some(flag) => format!(
                "char **call_argv = argv;\n\
                 if (!strcmp(kind, \"compile\")) {{\n\
                   call_argv = malloc((size_t)(argc + 2) * sizeof(char *));\n\
                   for (int i = 0; i < argc; i++) call_argv[i] = argv[i];\n\
                   call_argv[argc] = \"{flag}\";\n\
                   call_argv[argc + 1] = NULL;\n\
                 }}\n"
            ),
            None => "char **call_argv = argv;\n".to_string(),
        };
        fs::write(
            &counter,
            format!(
                "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <sys/wait.h>\n#include <unistd.h>\n\
                 int main(int argc, char **argv) {{\n\
                 {reject}\
                 const char *base = strrchr(argv[0], '/'); base = base ? base + 1 : argv[0];\n\
                 const char *real = !strcmp(base, \"c++\") ? \"/usr/bin/c++\" : \"/usr/bin/cc\";\n\
                 const char *kind = \"other\";\n\
                 for (int i = 1; i < argc; i++) {{ if (!strcmp(argv[i], \"-E\")) kind = \"preprocess\"; if (!strcmp(argv[i], \"-c\")) kind = \"compile\"; }}\n\
                 FILE *f = fopen(\"{}\", \"a\"); fprintf(f, \"%s\\n\", kind); fclose(f);\n\
                 FILE *a = fopen(\"{}\", \"a\");\n\
                 for (int i = 1; i < argc; i++) {{ fprintf(a, \"%s%s\", i > 1 ? \" \" : \"\", argv[i]); }}\n\
                 fprintf(a, \"\\n\"); fclose(a);\n\
                 {extra}\
                 const char *before = !strcmp(kind, \"compile\") ? getenv(\"FORGE_TEST_BEFORE_COMPILE\") : NULL;\n\
                 if (before && system(before) != 0) return 1;\n\
                 const char *hook = !strcmp(kind, \"compile\") ? getenv(\"FORGE_TEST_AFTER_COMPILE\") :\n\
                     !strcmp(kind, \"preprocess\") && strcmp(argv[argc-1], \"/dev/null\") ? getenv(\"FORGE_TEST_AFTER_PREPROCESS\") : NULL;\n\
                 if (hook) {{\n\
                   pid_t p = fork();\n\
                   if (p == 0) {{ call_argv[0] = (char *)real; execv(call_argv[0], call_argv); _exit(127); }}\n\
                   int st = 0; waitpid(p, &st, 0);\n\
                   int rc = system(hook); (void)rc;\n\
                   return WIFEXITED(st) ? WEXITSTATUS(st) : 1;\n\
                 }}\n\
                 call_argv[0] = (char *)real; execv(call_argv[0], call_argv); return 127; }}\n",
                dir.join("runs").display(),
                dir.join("argvs").display(),
            ),
        )
        .unwrap();
        assert!(Command::new("/usr/bin/cc").arg(&counter).arg("-o").arg(dir.join("tools/cc")).status().unwrap().success());
        if Path::new("/usr/bin/c++").exists() {
            symlink(dir.join("tools/cc"), dir.join("tools/c++")).unwrap();
        }
        let path = std::env::join_paths([dir.join("cache/native-wrappers/x"), dir.join("tools"), "/usr/bin".into(), "/bin".into()]).unwrap();
        Fixture { path: path.into_string().unwrap(), dir }
    }

    fn cc(&self, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        self.cc_in(&self.dir.join("src"), args, envs)
    }

    fn cxx(&self, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        std::thread::sleep(Duration::from_millis(60));
        self.driver_in_immediate("c++", &self.dir.join("src"), args, envs)
    }

    fn cc_in(&self, cwd: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        // Sources written just now are not stored where times are coarse.
        std::thread::sleep(Duration::from_millis(60));
        self.cc_in_immediate(cwd, args, envs)
    }

    fn cc_in_immediate(&self, cwd: &Path, args: &[&str], envs: &[(&str, &Path)]) -> Output {
        self.driver_in_immediate("cc", cwd, args, envs)
    }

    fn driver_in_immediate(
        &self,
        driver: &str,
        cwd: &Path,
        args: &[&str],
        envs: &[(&str, &Path)],
    ) -> Output {
        Command::new(self.dir.join("cache/native-wrappers/x").join(driver))
            .args(args)
            .current_dir(cwd)
            .env("PATH", &self.path)
            .env("PWD", cwd)
            .env("__FORGE_NATIVE_STORE", self.dir.join("native-cache"))
            .env("__FORGE_SESSION", self.dir.join("session"))
            .env_remove("OUT_DIR")
            .env_remove("__FORGE_WORKSPACE_ROOT")
            .env_remove("CPATH")
            .env_remove("C_INCLUDE_PATH")
            .env_remove("CPLUS_INCLUDE_PATH")
            .env_remove("OBJC_INCLUDE_PATH")
            .env_remove("OBJCPLUS_INCLUDE_PATH")
            .env_remove("FORGE_TEST_BEFORE_COMPILE")
            .env_remove("FORGE_TEST_AFTER_COMPILE")
            .env_remove("FORGE_TEST_AFTER_PREPROCESS")
            .envs(envs.iter().copied())
            .output()
            .unwrap()
    }

    fn argvs(&self) -> String {
        fs::read_to_string(self.dir.join("argvs")).unwrap_or_default()
    }

    fn compilations(&self) -> usize {
        fs::read_to_string(self.dir.join("runs")).unwrap_or_default().lines().filter(|l| *l == "compile").count()
    }

    fn preprocesses(&self) -> usize {
        fs::read_to_string(self.dir.join("runs")).unwrap_or_default().lines().filter(|l| *l == "preprocess").count()
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.dir.join("src").join(name), text).unwrap();
    }

    fn write_bytes(&self, name: &str, bytes: &[u8]) {
        fs::write(self.dir.join("src").join(name), bytes).unwrap();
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
    // `-ffile-prefix-map=<target_dir>/=/forge-target/` removes the target directory
    // from DWARF and `__FILE__` so both worktrees produce and reuse the same relocatable object.
    assert_eq!(one, two);
    assert_eq!(f.compilations(), 1);
    for worktree in ["one", "two"] {
        let needle = f.dir.join(worktree);
        let needle = needle.to_str().unwrap().as_bytes();
        assert!(!object_contains_bytes(&one, needle), "target_dir leaked for {worktree}");
    }
    assert!(object_contains_bytes(&one, b"/forge-target/"));

    // Sibling directories such as `<target_dir>-other` must NOT be remapped.
    let out = f.out("one");
    let sibling = f.dir.join("one/target-other");
    fs::create_dir_all(&sibling).unwrap();
    fs::write(sibling.join("sib.h"), "const char *sib_file(void) { return __FILE__; }\n").unwrap();
    f.write("sib.c", "#include \"sib.h\"\n");
    let sib_obj = out.join("sib.o");
    let sib_inc = format!("-I{}", sibling.display());
    assert!(f.cc(&["-g", &sib_inc, "-c", "sib.c", "-o", sib_obj.to_str().unwrap()], &[("OUT_DIR", &out)]).status.success());
    let sib_bytes = fs::read(&sib_obj).unwrap();
    assert!(!object_contains_bytes(&sib_bytes, b"/forge-target-other"));
    let sib_needle = sibling.to_str().unwrap().as_bytes();
    assert!(object_contains_bytes(&sib_bytes, sib_needle));
}

#[test]
fn an_object_with_a_path_stays_where_the_path_is_right() {
    let f = Fixture::new("paths");
    let build = |worktree: &str, flag: &str| {
        let ws = f.dir.join(worktree);
        let src = ws.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("a.c"), "#include \"gen.h\"\n").unwrap();
        fs::write(src.join("gen.h"), "int twice(int x) { int y = x * 2; return y; }\n").unwrap();
        let out = f.out(worktree);
        let object = out.join("a.o");
        let res = f.cc_in(
            &src,
            &[flag, "-c", "a.c", "-o", object.to_str().unwrap()],
            &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)],
        );
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        fs::read(object).unwrap()
    };
    // Workspace C files keep their real paths (never remapped to /forge-workspace)
    // and stay non-shared when debug info embeds the workspace path.
    let one = build("one", "-g");
    let two = build("two", "-g");
    assert_eq!(f.compilations(), 2);
    let one_needle = f.dir.join("one");
    let one_needle = one_needle.to_str().unwrap().as_bytes();
    let two_needle = f.dir.join("two");
    let two_needle = two_needle.to_str().unwrap().as_bytes();
    assert!(object_contains_bytes(&one, one_needle));
    assert!(object_contains_bytes(&two, two_needle));
    assert!(!object_contains_bytes(&one, b"/forge-workspace"));
    assert!(!object_contains_bytes(&two, one_needle));
    build("two", "-g");
    assert_eq!(f.compilations(), 2);
    build("one", "-g0");
    build("two", "-g0");
    assert_eq!(f.compilations(), 3);
}

#[test]
fn compiler_without_file_prefix_map_falls_back_without_leaking_paths() {
    let f = Fixture::new_without_prefix_map("no-prefix-map");
    f.write("a.c", "#include \"gen.h\"\n");
    let build = |worktree: &str, flag: &str| {
        let out = f.out(worktree);
        fs::write(out.join("gen.h"), "int twice(int x) { int y = x * 2; return y; }\n").unwrap();
        let object = out.join("a.o");
        let include = format!("-I{}", out.display());
        let res = f.cc(&[flag, &include, "-c", "a.c", "-o", object.to_str().unwrap()], &[("OUT_DIR", &out)]);
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        fs::read(object).unwrap()
    };
    // Without `-ffile-prefix-map`, debug info for a header in `OUT_DIR` keeps its
    // real worktree path and must not be reused across worktrees.
    build("one", "-g");
    let two = build("two", "-g");
    assert_eq!(f.compilations(), 2);
    let needle = f.dir.join("one");
    let needle = needle.to_str().unwrap().as_bytes();
    assert!(!object_contains_bytes(&two, needle));
    build("two", "-g");
    assert_eq!(f.compilations(), 2);
    build("one", "-g0");
    build("two", "-g0");
    assert_eq!(f.compilations(), 3);
}

#[test]
fn compressed_elf_debug_sections_prevent_cross_worktree_path_leaks() {
    let probe_dir = std::env::temp_dir().join(format!("forge-native-gz-probe-{}", std::process::id()));
    let _ = fs::remove_dir_all(&probe_dir);
    fs::create_dir_all(&probe_dir).unwrap();
    let probe_c = probe_dir.join("probe.c");
    fs::write(&probe_c, "int f(int x) { return x + 1; }\n").unwrap();
    let supported_modes: Vec<(&str, &str)> = [("zlib", "-gz=zlib"), ("zstd", "-gz=zstd")]
        .into_iter()
        .filter(|(tag, flag)| {
            let probe_o = probe_dir.join(format!("probe-{tag}.o"));
            Command::new("/usr/bin/cc")
                .args(["-g", flag, "-c", probe_c.to_str().unwrap(), "-o", probe_o.to_str().unwrap()])
                .output()
                .is_ok_and(|o| o.status.success())
                && fs::read(&probe_o).is_ok_and(|b| b.starts_with(b"\x7fELF"))
        })
        .collect();
    let _ = fs::remove_dir_all(&probe_dir);

    let gen_h: String = (0..12)
        .map(|i| format!("int fn_{i}(int x) {{ int y = x * {}; return y + {i}; }}\n", i + 2))
        .collect();

    for (tag, flag) in supported_modes {
        // 1. Without `-ffile-prefix-map`, compressed DWARF embeds `one`'s path inside
        //    `SHF_COMPRESSED` debug sections; forge must detect it and stay exact-keyed.
        let f = Fixture::new_with_options(&format!("compressed-{tag}-no-remap"), true, Some(flag));
        f.write("a.c", "#include \"gen.h\"\n");
        let build = |worktree: &str| {
            let out = f.out(worktree);
            fs::write(out.join("gen.h"), &gen_h).unwrap();
            let object = out.join("a.o");
            let include = format!("-I{}", out.display());
            let res = f.cc(&["-g", &include, "-c", "a.c", "-o", object.to_str().unwrap()], &[("OUT_DIR", &out)]);
            assert!(res.status.success(), "{tag}: {}", String::from_utf8_lossy(&res.stderr));
            fs::read(object).unwrap()
        };
        let one = build("one");
        let two = build("two");
        let one_needle = f.dir.join("one");
        let one_needle = one_needle.to_str().unwrap().as_bytes();
        let two_needle = f.dir.join("two");
        let two_needle = two_needle.to_str().unwrap().as_bytes();
        assert!(
            !one.windows(one_needle.len()).any(|w| w == one_needle),
            "{tag}: expected compiler to compress debug section containing path"
        );
        assert!(object_contains_bytes(&one, one_needle), "{tag}: expected path inside compressed DWARF");
        assert_eq!(f.compilations(), 2, "{tag}: compressed DWARF path leak must not share across worktrees");
        assert!(!object_contains_bytes(&two, one_needle), "{tag}: worktree one path leaked into worktree two");
        assert!(object_contains_bytes(&two, two_needle), "{tag}: worktree two path missing from compressed DWARF");
        build("two");
        assert_eq!(f.compilations(), 2, "{tag}: exact-key cache hit must still work");

        // 2. With `-ffile-prefix-map`, target paths are remapped to `/forge-target/`,
        //    so compressed debug sections stay clean and share across worktrees.
        let f_shared = Fixture::new_with_options(&format!("compressed-{tag}-remapped"), false, Some(flag));
        f_shared.write("a.c", "#include \"gen.h\"\n");
        let build_shared = |worktree: &str| {
            let out = f_shared.out(worktree);
            fs::write(out.join("gen.h"), &gen_h).unwrap();
            let object = out.join("a.o");
            let include = format!("-I{}", out.display());
            let res = f_shared.cc(&["-g", &include, "-c", "a.c", "-o", object.to_str().unwrap()], &[("OUT_DIR", &out)]);
            assert!(res.status.success(), "{tag} shared: {}", String::from_utf8_lossy(&res.stderr));
            fs::read(object).unwrap()
        };
        let s1 = build_shared("one");
        let s2 = build_shared("two");
        assert_eq!(s1, s2, "{tag}: remapped compressed object should share across worktrees");
        assert_eq!(f_shared.compilations(), 1, "{tag}: remapped compressed object should hit shared cache");
        let s1_needle = f_shared.dir.join("one");
        assert!(!object_contains_bytes(&s1, s1_needle.to_str().unwrap().as_bytes()));
        assert!(object_contains_bytes(&s1, b"/forge-target/"));
    }
}

#[test]
fn passthrough_and_coverage_compiles_are_not_remapped() {
    let f = Fixture::new("no-remap-passthrough-coverage");
    f.write("a.c", "#include \"gen.h\"\n");
    let ws = f.dir.join("one");
    let out = f.out("one");
    fs::write(
        out.join("gen.h"),
        "const char *hdr_file(void) { return __FILE__; }\nint twice(int x) { int y = x * 2; return y; }\n",
    )
    .unwrap();
    let include = format!("-I{}", out.display());
    let needle = f.dir.join("one");
    let needle = needle.to_str().unwrap().as_bytes();

    // Pass-through compile (`-fsanitize=address`): goes to compiler unchanged, no prefix map.
    let asan_obj = out.join("asan.o");
    let res = f.cc(
        &["-g", "-fsanitize=address", &include, "-c", "a.c", "-o", asan_obj.to_str().unwrap()],
        &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)],
    );
    assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
    let asan_bytes = fs::read(&asan_obj).unwrap();
    assert!(object_contains_bytes(&asan_bytes, needle), "expected real path in asan object");
    assert!(!object_contains_bytes(&asan_bytes, b"/forge-target"));
    assert!(!object_contains_bytes(&asan_bytes, b"/forge-workspace"));

    // Coverage compiles (`--coverage`, plus `-fprofile-instr-generate -fcoverage-mapping`
    // when supported by the system compiler): no prefix map.
    let mut expected_compiles = 1;
    let mut cov_cases: Vec<(&str, Vec<&str>)> = vec![("cov-gcov.o", vec!["--coverage"])];
    if Command::new("/usr/bin/cc")
        .args(["-fprofile-instr-generate", "-fcoverage-mapping", "-E", "-x", "c", "/dev/null"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        cov_cases.push(("cov-llvm.o", vec!["-fprofile-instr-generate", "-fcoverage-mapping"]));
    }
    for (obj_name, flags) in cov_cases {
        let cov_obj = out.join(obj_name);
        let mut args = vec!["-g"];
        args.extend(flags);
        args.extend([include.as_str(), "-c", "a.c", "-o", cov_obj.to_str().unwrap()]);
        let res = f.cc(&args, &[("OUT_DIR", &out), ("__FORGE_WORKSPACE_ROOT", &ws)]);
        assert!(res.status.success(), "{obj_name}: {}", String::from_utf8_lossy(&res.stderr));
        let cov_bytes = fs::read(&cov_obj).unwrap();
        assert!(object_contains_bytes(&cov_bytes, needle), "expected real path in {obj_name}");
        assert!(!object_contains_bytes(&cov_bytes, b"/forge-target"));
        assert!(!object_contains_bytes(&cov_bytes, b"/forge-workspace"));
        expected_compiles += 1;
    }

    // None of the pass-through/coverage invocations should have passed `-ffile-prefix-map=`.
    let argvs = f.argvs();
    assert!(!argvs.contains("-ffile-prefix-map="), "unexpected prefix map in argvs:\n{argvs}");
    assert_eq!(f.compilations(), expected_compiles);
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
    for shard in fs::read_dir(f.dir.join("native-cache/v2/blobs")).unwrap() {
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
    assert!(status.starts_with("C/C++ objects    1 (") && status.contains("reused 1 time,"), "{status}");
    let gc = store(&["gc", "--all"]);
    assert!(gc.starts_with("removed 1 C/C++ objects") && gc.contains("; 0 left"), "{gc}");
    assert!(store(&["status"]).starts_with("C/C++ objects    0 ("));
    assert!(!f.dir.join("native-cache/v2/direct").exists(), "gc --all must clean up v2/direct");
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_eq!(f.compilations(), 2);
}

#[test]
fn direct_mode_skips_preprocess_and_invalidates_on_source_headers_and_shadowing() {
    let f = Fixture::new("direct-invalidation");
    let early = f.dir.join("inc_early");
    let late = f.dir.join("inc_late");
    fs::create_dir_all(early.join("sub")).unwrap();
    fs::create_dir_all(late.join("sub")).unwrap();
    fs::write(late.join("mid.h"), "#include <sub/leaf.h>\n#define MID 10\n").unwrap();
    fs::write(late.join("sub/leaf.h"), "#define LEAF 1\n").unwrap();
    f.write("a.c", "#include \"mid.h\"\nint val(void) { return MID + LEAF; }\n");

    let inc_early = format!("-I{}", early.display());
    let inc_late = format!("-I{}", late.display());
    let run = |extra: &[&str], env: &[(&str, &Path)]| {
        let mut args = vec![inc_early.as_str(), inc_late.as_str()];
        args.extend_from_slice(extra);
        args.extend(["-c", "a.c", "-o", "a.o"]);
        let out = f.cc(&args, env);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        fs::read(f.dir.join("src/a.o")).unwrap()
    };

    // 1. Cold build: compiles once and populates direct manifest.
    let first = run(&[], &[]);
    assert_eq!(f.compilations(), 1);
    let pre_after_cold = f.preprocesses();

    // 2. Direct hit: ZERO new preprocesses AND ZERO new compilations.
    let second = run(&[], &[]);
    assert_eq!(second, first);
    assert_eq!(f.compilations(), 1);
    assert_eq!(f.preprocesses(), pre_after_cold, "direct-mode hit must skip cc -E");

    // 3. Transitive header modification invalidates direct mode.
    fs::write(late.join("sub/leaf.h"), "#define LEAF 2\n").unwrap();
    let leaf_changed = run(&[], &[]);
    assert_ne!(leaf_changed, first);
    assert_eq!(f.compilations(), 2);
    let pre_after_leaf = f.preprocesses();
    assert_eq!(run(&[], &[]), leaf_changed);
    assert_eq!(f.preprocesses(), pre_after_leaf, "second build after edit should hit direct mode");

    // 4. Direct header modification invalidates direct mode.
    fs::write(late.join("mid.h"), "#include <sub/leaf.h>\n#define MID 20\n").unwrap();
    let mid_changed = run(&[], &[]);
    assert_ne!(mid_changed, leaf_changed);
    assert_eq!(f.compilations(), 3);

    // 5. Shadowing: a NEW header appears in an earlier `-I` directory (inside an
    //    already-existing subdirectory `early/sub/`), shadowing `late/sub/leaf.h`!
    fs::write(early.join("sub/leaf.h"), "#define LEAF 99\n").unwrap();
    let shadowed_sub = run(&[], &[]);
    assert_ne!(shadowed_sub, mid_changed);
    assert_eq!(f.compilations(), 4);

    // 6. Shadowing: a NEW top-level header appears in `early/mid.h`, shadowing `late/mid.h`.
    fs::write(early.join("mid.h"), "#define MID 100\n#define LEAF 7\n").unwrap();
    let shadowed_top = run(&[], &[]);
    assert_ne!(shadowed_top, shadowed_sub);
    assert_eq!(f.compilations(), 5);
    let pre_after_shadow = f.preprocesses();
    assert_eq!(run(&[], &[]), shadowed_top);
    assert_eq!(f.preprocesses(), pre_after_shadow);

    // 7. Deleting the shadowing header reverts cleanly without false hit.
    fs::remove_file(early.join("mid.h")).unwrap();
    let reverted = run(&[], &[]);
    assert_eq!(reverted, shadowed_sub);
    assert_eq!(f.compilations(), 5, "reverted header hits existing preprocessed object");

    // 8. Replacing a header with a symlink invalidates direct mode.
    let alt = f.dir.join("alt_leaf.h");
    fs::write(&alt, "#define LEAF 99\n").unwrap();
    fs::remove_file(early.join("sub/leaf.h")).unwrap();
    symlink(&alt, early.join("sub/leaf.h")).unwrap();
    let pre_before_sym = f.preprocesses();
    let _ = run(&[], &[]);
    assert!(f.preprocesses() > pre_before_sym, "regular->symlink replacement must invalidate direct mode");

    // 9. Changing `-D`, flags, or `KEY_ENV` invalidates direct mode.
    let pre_before_define = f.preprocesses();
    let _ = run(&["-DEXTRA=1"], &[]);
    assert!(f.preprocesses() > pre_before_define);
    assert_eq!(f.compilations(), 6);

    let pre_before_env = f.preprocesses();
    let _ = run(&[], &[("SOURCE_DATE_EPOCH", Path::new("1700000000"))]);
    assert!(f.preprocesses() > pre_before_env);

    // 10. Source file change invalidates direct mode.
    f.write("a.c", "#include \"mid.h\"\nint val(void) { return MID + LEAF + 1; }\n");
    let src_changed = run(&[], &[]);
    assert_ne!(src_changed, shadowed_sub);
    assert_eq!(f.compilations(), 8);
}

#[test]
fn direct_mode_depfiles_and_fresh_target_dir_relocation() {
    let f = Fixture::new("direct-dep-reloc");
    f.write("local.h", "#define LOCAL 3\n");
    let build = |worktree: &str| {
        let out = f.out(worktree);
        // Copy source and header into OUT_DIR immediately before compiling,
        // matching build scripts like rquickjs-sys, and emit a warning naming OUT_DIR.
        fs::write(out.join("gen.h"), "#define GEN 4\n").unwrap();
        fs::write(
            out.join("copied.c"),
            "#include \"gen.h\"\n#include \"local.h\"\n#warning out-dir warning\n\
             const char *where(void) { return __FILE__; }\nint calc(void) { return GEN + LOCAL; }\n",
        )
        .unwrap();
        let src = out.join("copied.c");
        let obj = out.join("copied.o");
        let dep = out.join("copied.d");
        let inc_src = format!("-I{}", f.dir.join("src").display());
        let res = f.cc_in_immediate(
            &f.dir.join("src"),
            &[
                "-g",
                "-O1",
                &inc_src,
                "-MD",
                "-MT",
                obj.to_str().unwrap(),
                "-MF",
                dep.to_str().unwrap(),
                "-c",
                src.to_str().unwrap(),
                "-o",
                obj.to_str().unwrap(),
            ],
            &[("OUT_DIR", &out)],
        );
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        (
            fs::read(&obj).unwrap(),
            String::from_utf8_lossy(&res.stderr).into_owned(),
            fs::read_to_string(&dep).unwrap(),
        )
    };

    let (obj1, err1, dep1) = build("wt1");
    assert_eq!(f.compilations(), 1);
    assert!(err1.contains("out-dir warning"), "{err1}");
    assert!(err1.contains("wt1/target"), "{err1}");
    assert!(dep1.contains("wt1/target"), "{dep1}");
    let pre_after_wt1 = f.preprocesses();

    // Fresh CARGO_TARGET_DIR (`wt2`): MUST hit in direct mode (0 compiles, 0 preprocesses),
    // produce identical object bytes, rewrite warning paths to `wt2/target`, and write
    // the expected `.d` file referencing `wt2/target`!
    let (obj2, err2, dep2) = build("wt2");
    assert_eq!(obj2, obj1);
    assert_eq!(f.compilations(), 1, "fresh OUT_DIR with warning must hit shared cache");
    assert_eq!(f.preprocesses(), pre_after_wt1, "fresh OUT_DIR must hit direct mode without cc -E");
    assert!(err2.contains("out-dir warning"), "{err2}");
    assert!(err2.contains("wt2/target") && !err2.contains("wt1/target"), "stderr must remap to wt2: {err2}");
    assert!(dep2.contains("wt2/target") && !dep2.contains("wt1/target"), "depfile must remap to wt2: {dep2}");
    assert!(dep2.contains("local.h") && dep2.contains("gen.h"), "{dep2}");
}

#[test]
fn unused_file_macros_do_not_pin_the_object_to_an_unrelated_target() {
    let f = Fixture::new("unused-file-macro");
    f.write("where.h", "#define LOCATION __FILE__\n");
    f.write(
        "caller.c",
        "#include \"where.h\"\nint value(void) { return 7; }\n",
    );
    let build = |name| {
        let out = f.out(name);
        let obj = out.join("caller.o");
        let result = f.cc(
            &[
                "-O2",
                &format!("-I{}", out.display()),
                "-c",
                "caller.c",
                "-o",
                obj.to_str().unwrap(),
            ],
            &[("OUT_DIR", &out)],
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        fs::read(obj).unwrap()
    };
    let first = build("first");
    let second = build("another");
    assert_eq!(first, second);
    assert_eq!(f.compilations(), 1);
}

#[test]
fn multiline_macro_in_a_mapped_header_observes_the_caller() {
    mapped_location(
        "mapped-location",
        "#define LOCATION /* comment\n*/ __FILE__\n",
        "sizeof(LOCATION) + sizeof(R\"(x)\")",
    );
}

#[test]
fn digit_separator_in_a_mapped_header_observes_the_caller() {
    mapped_location(
        "mapped-separator",
        "static_assert(sizeof(__FILE__) > 0);\n#define LOCATION (1'000 + sizeof(__FILE__))\n",
        "LOCATION",
    );
}

fn mapped_location(fixture: &str, header: &str, expression: &str) {
    if !Path::new("/usr/bin/c++").exists() {
        return;
    }
    let f = Fixture::new(fixture);
    let out = f.out("generated");
    fs::write(out.join("where.h"), header).unwrap();
    let build = |name| {
        let cwd = f.dir.join(name);
        fs::create_dir(&cwd).unwrap();
        let src = cwd.join("caller.cpp");
        fs::write(
            &src,
            format!("#include <where.h>\nextern \"C\" int value() {{ return {expression}; }}\n"),
        )
        .unwrap();
        let result = f.driver_in_immediate(
            "c++",
            &cwd,
            &[
                "-std=c++17",
                "-O2",
                &format!("-I{}", out.display()),
                "-c",
                src.to_str().unwrap(),
                "-o",
                "caller.o",
            ],
            &[("OUT_DIR", &out)],
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        fs::read(cwd.join("caller.o")).unwrap()
    };
    assert_ne!(build("short"), build("much-longer"), "stale caller length");
}

#[cfg(target_os = "linux")]
#[test]
fn concatenated_assembly_reads_the_current_payload() {
    let f = Fixture::new("asm-payload");
    for (directive, payload) in [("lude", "payload.s"), ("bin", "payload.bin")] {
        f.write(
            "x.c",
            &format!(
                "struct S {{ int included_ranges; }};\nint read_s(struct S s) {{ return s.included_ranges; }}\n__asm__(\".inc\" \"{directive} \\\"{payload}\\\"\");\n"
            ),
        );
        let build = |value| {
            f.write(payload, &format!(".byte {value}\n"));
            let result = f.cc(&["-O2", "-c", "x.c", "-o", "x.o"], &[]);
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            fs::read(f.dir.join("src/x.o")).unwrap()
        };
        assert_ne!(build(1), build(2), "{payload}");
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
#[test]
fn assembly_dialects_read_the_current_payload() {
    let f = Fixture::new("asm-dialect");
    for (directive, payload) in [("lude", "payload.s"), ("bin", "payload.bin")] {
        f.write(
            "x.c",
            &format!(
                r#"int value(void) {{
    __asm__ volatile (".inc" "{{{directive}|{directive}}} \"{payload}\"" : : : "memory");
    return 0;
}}"#
            ),
        );
        let build = |value| {
            f.write(payload, &format!(".byte {value}\n"));
            let result = f.cc(&["-O2", "-c", "x.c", "-o", "x.o"], &[]);
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            fs::read(f.dir.join("src/x.o")).unwrap()
        };
        assert_ne!(build(1), build(2), "{payload}");
    }
}

#[test]
fn assembly_name_in_a_string_reuses_the_object() {
    let f = Fixture::new("asm-string");
    f.write("x.c", "const char *s = \"asm\";\n");
    for _ in 0..2 {
        assert!(f.cc(&["-c", "x.c", "-o", "x.o"], &[]).status.success());
    }
    assert_eq!(f.compilations(), 1);
}

#[test]
fn a_header_created_in_the_working_directory_cannot_poison_an_object() {
    let f = Fixture::new("created-header");
    let src = f.dir.join("src");
    fs::create_dir(src.join("defaults")).unwrap();
    // Outside cwd so that only checking the explicit search path detects it.
    fs::create_dir(f.dir.join("early")).unwrap();
    f.write("defaults/config.h", "#define VALUE 1\n");
    f.write("caller.c", "#include \"config.h\"\nint value(void) { return VALUE; }\n");
    for (header, search) in [
        ("config.h", &["-Idefaults"][..]),
        ("../early/config.h", &["-I../early", "-Idefaults"]),
        ("../early/config.h", &["-iquote", "../early", "-Idefaults"]),
        ("../early/config.h", &["-isystem", "../early", "-isystem", "defaults"]),
    ] {
        let args = [&["-O2"][..], search, &["-c", "caller.c", "-o", "caller.o"]].concat();
        let create = format!("echo '#define VALUE 2' > {header}");
        let hook = [("FORGE_TEST_BEFORE_COMPILE", Path::new(&create))];
        assert!(f.cc(&args, &hook).status.success());
        let two = fs::read(src.join("caller.o")).unwrap();
        fs::remove_file(src.join(header)).unwrap();
        assert!(f.cc(&args, &[]).status.success());
        let one = fs::read(src.join("caller.o")).unwrap();
        assert_ne!(one, two, "{search:?}: the cold build cached VALUE 2 under the key of VALUE 1");
    }
}

#[test]
fn a_header_removed_during_compile_cannot_poison_an_object() {
    let f = Fixture::new("removed-header");
    f.write("present.h", "");
    f.write("caller.c", "#if __has_include(\"present.h\")\nint value(void) { return 1; }\n#else\nint value(void) { return 2; }\n#endif\n");
    let args = ["-O2", "-c", "caller.c", "-o", "caller.o"];
    assert!(f.cc(&args, &[("FORGE_TEST_BEFORE_COMPILE", Path::new("rm present.h"))]).status.success());
    let two = fs::read(f.dir.join("src/caller.o")).unwrap();
    f.write("present.h", "");
    assert!(f.cc(&args, &[]).status.success());
    assert_ne!(fs::read(f.dir.join("src/caller.o")).unwrap(), two);
}

#[test]
fn a_header_directory_moved_into_place_cannot_poison_an_object() {
    let f = Fixture::new("moved-directory");
    fs::create_dir(f.dir.join("src/defaults")).unwrap();
    fs::create_dir(f.dir.join("early.new")).unwrap();
    f.write("defaults/config.h", "#define VALUE 1\n");
    f.write("../early.new/config.h", "#define VALUE 2\n");
    f.write("caller.c", "#include \"config.h\"\nint value(void) { return VALUE; }\n");
    let args = ["-O2", "-I../early", "-Idefaults", "-c", "caller.c", "-o", "caller.o"];
    let hook = [("FORGE_TEST_BEFORE_COMPILE", Path::new("mv ../early.new ../early"))];
    assert!(f.cc(&args, &hook).status.success());
    let two = fs::read(f.dir.join("src/caller.o")).unwrap();
    fs::remove_dir_all(f.dir.join("early")).unwrap();
    assert!(f.cc(&args, &[]).status.success());
    assert_ne!(fs::read(f.dir.join("src/caller.o")).unwrap(), two);
}

#[test]
fn a_replaced_header_directory_cannot_poison_an_object() {
    let f = Fixture::new("replaced-directory");
    for dir in ["src/defaults/sys", "early/sys", "early.new/sys"] {
        fs::create_dir_all(f.dir.join(dir)).unwrap();
    }
    f.write("defaults/sys/config.h", "#define VALUE 1\n");
    f.write("../early.new/sys/config.h", "#define VALUE 2\n");
    f.write("caller.c", "#include <sys/config.h>\nint value(void) { return VALUE; }\n");
    let args = ["-O2", "-I../early", "-Idefaults", "-c", "caller.c", "-o", "caller.o"];
    let hook = [(
        "FORGE_TEST_BEFORE_COMPILE",
        Path::new("mv ../early ../early.old && mv ../early.new ../early"),
    )];
    assert!(f.cc(&args, &hook).status.success());
    let two = fs::read(f.dir.join("src/caller.o")).unwrap();
    fs::remove_dir_all(f.dir.join("early")).unwrap();
    fs::rename(f.dir.join("early.old"), f.dir.join("early")).unwrap();
    assert!(f.cc(&args, &[]).status.success());
    assert_ne!(fs::read(f.dir.join("src/caller.o")).unwrap(), two);
}

#[test]
fn linked_parent_round_trip_during_compile_cannot_cache_the_wrong_object() {
    let f = Fixture::new("round-trip-parent");
    let src = f.dir.join("src");
    for (dir, value) in [("a", 1), ("b", 2)] {
        fs::create_dir(src.join(dir)).unwrap();
        f.write(
            &format!("{dir}/value.h"),
            &format!("#define VALUE {value}\n"),
        );
    }
    f.write("caller.c", "#include \"selected/value.h\"\nint value(void) { return VALUE; }\nconst char *where(void) { return __builtin_FILE(); }\n");
    symlink("a", src.join("selected")).unwrap();
    let args = ["-O2", "-c", "caller.c", "-o", "caller.o"];
    let hooks = [
        ("FORGE_TEST_BEFORE_COMPILE", Path::new("ln -sfn b selected")),
        ("FORGE_TEST_AFTER_COMPILE", Path::new("ln -sfn a selected")),
    ];
    assert!(f.cc(&args, &hooks).status.success());
    assert_eq!(fs::read_link(src.join("selected")).unwrap(), Path::new("a"));
    let b = fs::read(src.join("caller.o")).unwrap();
    assert!(f.cc(&args, &[]).status.success());
    let second = fs::read(src.join("caller.o")).unwrap();
    assert!(
        Command::new("/usr/bin/cc")
            .current_dir(&src)
            .args(args)
            .status()
            .unwrap()
            .success()
    );
    let a = fs::read(src.join("caller.o")).unwrap();
    assert_ne!(b, a);
    assert_eq!(second, a, "the cold build cached B under the key of A");
}

#[test]
fn replacing_a_linked_parent_after_preprocessing_cannot_poison_or_replay_an_object() {
    let f = Fixture::new("switch-parent");
    let src = f.dir.join("src");
    for (dir, value) in [("a", 1), ("b", 2)] {
        fs::create_dir(src.join(dir)).unwrap();
        f.write(
            &format!("{dir}/value.h"),
            &format!("#define VALUE {value}\n"),
        );
    }
    f.write("caller.c", "#include \"selected/value.h\"\nint value(void) { return VALUE; }\nconst char *where(void) { return __builtin_FILE(); }\n");
    let selected = src.join("selected");
    let build = |switch| {
        let hook = [(
            "FORGE_TEST_AFTER_PREPROCESS",
            Path::new("if test -L selected; then rm selected && mv b selected; fi"),
        )];
        let result = f.cc(
            &["-O2", "-c", "caller.c", "-o", "caller.o"],
            if switch { &hook } else { &[] },
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(selected.is_symlink(), !switch);
        fs::read(src.join("caller.o")).unwrap()
    };
    symlink("a", &selected).unwrap();
    let b = build(true);
    fs::rename(&selected, src.join("b")).unwrap();
    symlink("a", &selected).unwrap();
    let a = build(false);
    assert_ne!(a, b, "the cold build cached B under the key of A");
    assert_eq!(build(true), b, "a warm hit ignored the changed parent");
}

#[test]
fn switching_a_link_after_preprocessing_cannot_poison_or_replay_an_object() {
    let f = Fixture::new("switch-header");
    f.write("a.h", "#define VALUE 1\n");
    f.write("b.h", "#define VALUE 2\n");
    f.write("caller.c", "#include \"selected.h\"\nint value(void) { return VALUE; }\nconst char *where(void) { return __builtin_FILE(); }\n");
    let link = f.dir.join("src/selected.h");
    let select_a = || {
        let _ = fs::remove_file(&link);
        symlink("a.h", &link).unwrap();
    };
    let build = |switch| {
        let hook = [(
            "FORGE_TEST_AFTER_PREPROCESS",
            Path::new("ln -sf b.h selected.h"),
        )];
        let result = f.cc(
            &["-O2", "-c", "caller.c", "-o", "caller.o"],
            if switch { &hook } else { &[] },
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        fs::read(f.dir.join("src/caller.o")).unwrap()
    };
    select_a();
    let b = build(true);
    assert_eq!(fs::read_link(&link).unwrap(), Path::new("b.h"));
    select_a();
    let a = build(false);
    assert_ne!(a, b, "the cold build cached B under the key of A");
    assert_eq!(build(true), b, "a warm hit ignored the changed link");
}

#[test]
fn a_file_macro_defined_in_a_header_observes_its_call_site() {
    let f = Fixture::new_without_prefix_map("header-call-site");
    f.write("where.h", "#define LOCATION __FILE__\n");
    let build = |name| {
        let out = f.out(name);
        let src = out.join("caller.c");
        let obj = out.join("caller.o");
        fs::write(
            &src,
            "#include \"where.h\"\nunsigned long size(void) { return sizeof(LOCATION); }\n",
        )
        .unwrap();
        let result = f.cc(
            &[
                "-O2",
                &format!("-I{}", f.dir.join("src").display()),
                "-c",
                src.to_str().unwrap(),
                "-o",
                obj.to_str().unwrap(),
            ],
            &[("OUT_DIR", &out)],
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        fs::read(obj).unwrap()
    };
    let first = build("first");
    assert_eq!(first, build("first"));
    assert_eq!(f.compilations(), 1);
    assert_ne!(first, build("another-longer-name"));
    assert_eq!(f.compilations(), 2);
}

#[test]
fn direct_mode_respects_timestamp_and_unremapped_file_macro() {
    // `__TIMESTAMP__` must never hit direct mode (always falls back to `-E`).
    let f = Fixture::new("direct-timestamp");
    f.write("ts.c", "const char *ts(void) { return __TIMESTAMP__; }\n");
    assert!(f.cc(&["-c", "ts.c", "-o", "ts.o"], &[]).status.success());
    let pre1 = f.preprocesses();
    assert!(f.cc(&["-c", "ts.c", "-o", "ts.o"], &[]).status.success());
    assert!(f.preprocesses() > pre1, "__TIMESTAMP__ must not serve a direct-mode hit");

    // Unremapped `__FILE__` (compiler without `-ffile-prefix-map`) must not hit
    // across fresh target directories even for `sizeof(__FILE__)`.
    let f2 = Fixture::new_without_prefix_map("direct-unremapped-file");
    let build = |wt: &str| {
        let out = f2.out(wt);
        let src = out.join("f.c");
        let obj = out.join("f.o");
        fs::write(&src, "unsigned long n(void) { return sizeof(__FILE__); }\n").unwrap();
        let res = f2.cc(&["-O1", "-c", src.to_str().unwrap(), "-o", obj.to_str().unwrap()], &[("OUT_DIR", &out)]);
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        fs::read(&obj).unwrap()
    };
    let one = build("short");
    let two = build("much_longer_worktree_name");
    assert_eq!(f2.compilations(), 2, "unremapped sizeof(__FILE__) must not share across different target path lengths");
    assert_ne!(one, two);
}

#[test]
fn direct_mode_corrupt_manifest_falls_back_and_repairs() {
    let f = Fixture::new("direct-corrupt");
    f.write("a.c", "int x(void) { return 42; }\n");
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_eq!(f.compilations(), 1);
    let direct_root = f.dir.join("native-cache/v2/direct");
    let mut corrupted = 0;
    for shard in fs::read_dir(&direct_root).unwrap() {
        for entry in fs::read_dir(shard.unwrap().path()).unwrap() {
            fs::write(entry.unwrap().path(), "corrupt-manifest-garbage\n").unwrap();
            corrupted += 1;
        }
    }
    assert!(corrupted >= 1);

    // Next build must fall back to `-E`, hit preprocessed cache (0 compiles),
    // and repair the direct manifest.
    let pre_before = f.preprocesses();
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_eq!(f.compilations(), 1);
    assert!(f.preprocesses() > pre_before);

    // Subsequent build hits the repaired direct manifest with 0 preprocesses.
    let pre_repaired = f.preprocesses();
    assert!(f.cc(&["-c", "a.c", "-o", "a.o"], &[]).status.success());
    assert_eq!(f.compilations(), 1);
    assert_eq!(f.preprocesses(), pre_repaired);
}

#[test]
fn direct_mode_concurrent_reads_and_writes_stay_consistent() {
    use std::sync::Arc;
    let f = Arc::new(Fixture::new("direct-concurrent"));
    f.write("h.h", "#define VAL 77\n");
    f.write("c.c", "#include \"h.h\"\nint v(void) { return VAL; }\n");

    let run_wave = |wave: usize| -> Vec<Vec<u8>> {
        let mut handles = Vec::new();
        for tid in 0..8 {
            let f = Arc::clone(&f);
            handles.push(std::thread::spawn(move || {
                let obj = f.dir.join("src").join(format!("c_{wave}_{tid}.o"));
                let res = f.cc_in_immediate(
                    &f.dir.join("src"),
                    &["-O1", "-c", "c.c", "-o", obj.to_str().unwrap()],
                    &[],
                );
                assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
                fs::read(&obj).unwrap()
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    };

    let wave1 = run_wave(1);
    assert!(wave1.iter().all(|b| b == &wave1[0]));
    let pre_after_wave1 = f.preprocesses();
    let comp_after_wave1 = f.compilations();

    // Second wave of 8 concurrent builds must all hit direct mode with 0 new
    // preprocesses and 0 new compilations!
    let wave2 = run_wave(2);
    assert!(wave2.iter().all(|b| b == &wave1[0]));
    assert_eq!(f.compilations(), comp_after_wave1);
    assert_eq!(f.preprocesses(), pre_after_wave1, "concurrent warm wave must hit direct mode");
}

/// For Objective-C++, Clang looks in the directories of two variables: those of
/// `CPLUS_INCLUDE_PATH`, then those of `OBJCPLUS_INCLUDE_PATH`.
#[cfg(target_os = "macos")]
#[test]
fn direct_mode_knows_the_search_variables_of_objective_c() {
    for (n, (driver, source, variables)) in [
        ("cc", "x.m", &["OBJC_INCLUDE_PATH"][..]),
        ("c++", "x.mm", &["CPLUS_INCLUDE_PATH"]),
        ("cc", "x.mm", &["OBJCPLUS_INCLUDE_PATH"]),
        ("c++", "x.mm", &["OBJCPLUS_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"]),
    ]
    .into_iter()
    .enumerate()
    {
        let f = Fixture::new(&format!("objc-search-{n}"));
        let dirs: Vec<PathBuf> = variables.iter().map(|v| f.dir.join(v)).collect();
        let envs: Vec<(&str, &Path)> = variables.iter().copied().zip(dirs.iter().map(PathBuf::as_path)).collect();
        for dir in dirs.iter().chain([&f.dir.join("last")]) {
            fs::create_dir_all(dir).unwrap();
        }
        let last = f.dir.join("last");
        f.write(source, "#import <v.h>\nint v = V;\n");
        let args = ["-idirafter", last.to_str().unwrap(), "-c", source, "-o"];
        let mut seen = Vec::new();
        // The header appears in one directory after the other, each time in
        // front of the one that had it.
        for (value, dir) in [&last].into_iter().chain(&dirs).enumerate() {
            fs::write(dir.join("v.h"), format!("#define V {}\n", value + 1)).unwrap();
            let build = || {
                std::thread::sleep(Duration::from_millis(60));
                let out = f.driver_in_immediate(driver, &f.dir.join("src"), &[&args[..], &["x.o"]].concat(), &envs);
                assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
                fs::read(f.dir.join("src/x.o")).unwrap()
            };
            let object = build();
            let mut clang = Command::new(Path::new("/usr/bin").join(driver));
            for name in ["CPATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH"] {
                clang.env_remove(name);
            }
            assert!(clang.args(args).arg("ref.o").envs(envs.iter().copied()).current_dir(f.dir.join("src")).status().unwrap().success());
            assert!(object == fs::read(f.dir.join("src/ref.o")).unwrap(), "{source} {variables:?}: not the object with V={}", value + 1);
            assert!(!seen.contains(&object), "{source} {variables:?}");
            let preprocessed = f.preprocesses();
            assert!(build() == object);
            assert_eq!(f.preprocesses(), preprocessed, "{source} {variables:?}: not a direct hit");
            seen.push(object);
        }
    }
}

#[test]
fn direct_mode_soundness_include_search_order_mismatches() {
    // Blocker 1: `-F` framework search dirs interleave with `-I` and precede
    // system dirs on Clang/macOS; direct mode must not serve stale objects when
    // a shadowing framework header appears.
    if cfg!(target_os = "macos") {
        let f = Fixture::new("soundness-framework");
        let fw = f.dir.join("fw");
        let inc = f.dir.join("inc/Fw");
        fs::create_dir_all(&fw).unwrap();
        fs::create_dir_all(&inc).unwrap();
        fs::write(inc.join("H.h"), "#define V 1\n").unwrap();
        f.write("a.c", "#include <Fw/H.h>\nint v = V;\n");
        let fw_str = fw.to_str().unwrap();
        let inc_root = f.dir.join("inc");
        let inc_str = inc_root.to_str().unwrap();
        let args = ["-F", fw_str, "-I", inc_str, "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        let shadow_dir = fw.join("Fw.framework/Headers");
        fs::create_dir_all(&shadow_dir).unwrap();
        fs::write(shadow_dir.join("H.h"), "#define V 2\n").unwrap();
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        let ref_out = Command::new("/usr/bin/cc")
            .args(["-F", fw_str, "-I", inc_str, "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap();
        assert!(ref_out.success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "framework shadow must not produce false hit");
        assert_ne!(after, first);
    }

    // Blocker 2: C++ driver (`c++`) compiling a `.c` file uses C++ include dirs
    // and `CPLUS_INCLUDE_PATH`.
    if Path::new("/usr/bin/c++").exists() {
        let f = Fixture::new("soundness-cxx-driver");
        let late = f.dir.join("late");
        let cp = f.dir.join("cp");
        fs::create_dir_all(&late).unwrap();
        fs::create_dir_all(&cp).unwrap();
        fs::write(late.join("x.h"), "#define V 1\n").unwrap();
        f.write("a.c", "#include <x.h>\nint v = V;\n");
        let late_str = late.to_str().unwrap();
        let args = ["-idirafter", late_str, "-c", "a.c", "-o", "a.o"];
        let env = [("CPLUS_INCLUDE_PATH", cp.as_path())];
        assert!(f.cxx(&args, &env).status.success());
        let pre_after_first = f.preprocesses();
        assert!(f.cxx(&args, &env).status.success());
        assert_eq!(f.preprocesses(), pre_after_first, "c++ driver on .c should still hit direct mode");
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        fs::write(cp.join("x.h"), "#define V 2\n").unwrap();
        assert!(f.cxx(&args, &env).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        let ref_out = Command::new("/usr/bin/c++")
            .args(["-idirafter", late_str, "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .env("CPLUS_INCLUDE_PATH", &cp)
            .status()
            .unwrap();
        assert!(ref_out.success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "CPLUS_INCLUDE_PATH shadow on c++ .c must invalidate");
        assert_ne!(after, first);
    }

    // Blocker 3: `-I <system_dir> -isystem <d>` drops `-I <system_dir>` from
    // user priority so `<d>` takes precedence over `<system_dir>`.
    {
        let probe = Command::new("/usr/bin/cc")
            .args(["-x", "c", "-E", "-v", "/dev/null", "-o", "/dev/null"])
            .env("LC_ALL", "C")
            .output()
            .unwrap();
        assert!(probe.status.success());
        let stderr = String::from_utf8_lossy(&probe.stderr);
        let sys_dir = stderr
            .lines()
            .skip_while(|l| !l.contains("#include <...> search starts here:"))
            .skip(1)
            .take_while(|l| !l.contains("End of search list."))
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.ends_with("(framework directory)") && Path::new(l).join("errno.h").is_file());
        if let Some(sys_dir) = sys_dir {
            let f = Fixture::new("soundness-sysdir-dup");
            let d = f.dir.join("d");
            fs::create_dir_all(&d).unwrap();
            f.write("a.c", "#include <errno.h>\n#ifdef SHADOWED_ERRNO\nint v = 2;\n#else\nint v = 1;\n#endif\n");
            let d_str = d.to_str().unwrap();
            let args = ["-I", sys_dir, "-isystem", d_str, "-c", "a.c", "-o", "a.o"];
            assert!(f.cc(&args, &[]).status.success());
            assert!(f.cc(&args, &[]).status.success());
            let first = fs::read(f.dir.join("src/a.o")).unwrap();

            fs::write(d.join("errno.h"), "#define SHADOWED_ERRNO 1\n").unwrap();
            assert!(f.cc(&args, &[]).status.success());
            let after = fs::read(f.dir.join("src/a.o")).unwrap();
            let ref_out = Command::new("/usr/bin/cc")
                .args(["-I", sys_dir, "-isystem", d_str, "-c", "a.c", "-o", "ref.o"])
                .current_dir(f.dir.join("src"))
                .status()
                .unwrap();
            assert!(ref_out.success());
            assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "-I <sys_dir> aliasing must not produce false hit");
            assert_ne!(after, first);
        }
    }

    // Blocker 4: `-fms-compatibility` walks the entire includer stack.
    if Command::new("/usr/bin/cc")
        .args(["-fms-compatibility", "-x", "c", "-E", "/dev/null", "-o", "/dev/null"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let f = Fixture::new("soundness-ms-compat");
        let inc = f.dir.join("inc");
        let sub = f.dir.join("src/sub");
        fs::create_dir_all(&inc).unwrap();
        fs::create_dir_all(&sub).unwrap();
        fs::write(inc.join("x.h"), "#define V 1\n").unwrap();
        fs::write(sub.join("inner.h"), "#include \"x.h\"\n").unwrap();
        f.write("a.c", "#include \"sub/inner.h\"\nint v = V;\n");
        let inc_str = inc.to_str().unwrap();
        let args = ["-fms-compatibility", "-I", inc_str, "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("x.h", "#define V 2\n");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        let ref_out = Command::new("/usr/bin/cc")
            .args(["-fms-compatibility", "-I", inc_str, "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap();
        assert!(ref_out.success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "-fms-compatibility shadow must not produce false hit");
        assert_ne!(after, first);
    }
}

#[test]
fn direct_mode_soundness_scanner_and_gch_siblings() {
    // Blocker 5: `__has_embed` probes files outside `#include` and must bail out
    // of direct mode.
    let probe_dir = std::env::temp_dir().join(format!("forge-c23-probe-{}", std::process::id()));
    let _ = fs::remove_dir_all(&probe_dir);
    fs::create_dir_all(&probe_dir).unwrap();
    let probe_c = probe_dir.join("probe.c");
    fs::write(&probe_c, "#if __has_embed(\"missing.bin\")\nint v = 2;\n#else\nint v = 1;\n#endif\n").unwrap();
    let supports_has_embed = Command::new("/usr/bin/cc")
        .args(["-std=c23", "-c", probe_c.to_str().unwrap(), "-o", probe_dir.join("probe.o").to_str().unwrap()])
        .output()
        .is_ok_and(|o| o.status.success());
    let _ = fs::remove_dir_all(&probe_dir);

    if supports_has_embed {
        let f = Fixture::new("soundness-has-embed");
        f.write("a.c", "#if __has_embed(\"opt.bin\")\nint v = 2;\n#else\nint v = 1;\n#endif\n");
        let args = ["-std=c23", "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("opt.bin", "hi\n");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-std=c23", "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "__has_embed target creation must invalidate");
        assert_ne!(after, first);

        // Blocker 6 with `#embed`: apostrophe in `#warning` must not hide `#embed` on the next line.
        let f2 = Fixture::new("soundness-warn-embed");
        f2.write("data.bin", "AAAA");
        f2.write(
            "a.c",
            "const unsigned char d[] = {\n#warning don't edit\n#embed \"data.bin\"\n};\nint v(void) { return d[0]; }\n",
        );
        let args = ["-std=c23", "-c", "a.c", "-o", "a.o"];
        assert!(f2.cc(&args, &[]).status.success());
        assert!(f2.cc(&args, &[]).status.success());
        let first = fs::read(f2.dir.join("src/a.o")).unwrap();

        f2.write("data.bin", "BBBB");
        assert!(f2.cc(&args, &[]).status.success());
        let after = fs::read(f2.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-std=c23", "-c", "a.c", "-o", "ref.o"])
            .current_dir(f2.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f2.dir.join("src/ref.o")).unwrap(), "#embed after apostrophe in #warning must not false-hit");
        assert_ne!(after, first);
    }

    // Blocker 6 (portable across GCC and Clang): apostrophe in `#warning` must
    // not hide `#include` on the next line from the direct-mode scanner.
    {
        let f = Fixture::new("soundness-warn-include");
        let early = f.dir.join("early");
        let late = f.dir.join("late");
        fs::create_dir_all(&early).unwrap();
        fs::create_dir_all(&late).unwrap();
        fs::write(late.join("h.h"), "#define V 1\n").unwrap();
        f.write("a.c", "#warning don't edit\n#include \"h.h\"\nint v(void) { return V; }\n");
        let inc_e = format!("-I{}", early.display());
        let inc_l = format!("-I{}", late.display());
        let args = [inc_e.as_str(), inc_l.as_str(), "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        let pre1 = f.preprocesses();
        assert!(f.cc(&args, &[]).status.success());
        assert_eq!(f.preprocesses(), pre1);
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        fs::write(early.join("h.h"), "#define V 2\n").unwrap();
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert_ne!(after, first, "shadow header after #warning apostrophe must invalidate");
    }

    // Nit: `.gch`/`.pch` sibling appearing next to an absent candidate must
    // invalidate direct mode.
    {
        let f = Fixture::new("soundness-absent-gch");
        let early = f.dir.join("early");
        let late = f.dir.join("late");
        fs::create_dir_all(&early).unwrap();
        fs::create_dir_all(&late).unwrap();
        fs::write(late.join("opt.h"), "#define V 1\n").unwrap();
        f.write("a.c", "#include <opt.h>\nint v(void) { return V; }\n");
        let inc_e = format!("-I{}", early.display());
        let inc_l = format!("-I{}", late.display());
        let args = [inc_e.as_str(), inc_l.as_str(), "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        let pre1 = f.preprocesses();
        assert!(f.cc(&args, &[]).status.success());
        assert_eq!(f.preprocesses(), pre1);

        fs::write(early.join("opt.h.gch"), "fake-gch").unwrap();
        let pre_before = f.preprocesses();
        let _ = f.cc(&args, &[]);
        assert!(f.preprocesses() > pre_before, ".gch next to absent candidate must bypass direct mode");
    }
}

#[test]
fn direct_mode_soundness_save_walk_toctou_and_literal_stderr() {
    // Blocker 8: deleting `opt.h` right after `cc -c` exits (before `save_direct`
    // walks the filesystem) must not write a poisoned direct manifest claiming
    // `opt.h` is absent for an object compiled with `opt.h` present.
    {
        let f = Fixture::new("soundness-save-toctou-delete");
        f.write("a.c", "#if __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n");
        f.write("opt.h", "/* opt */\n");
        let hook = format!("rm -f {}", f.dir.join("src/opt.h").display());
        let args = ["-c", "a.c", "-o", "a.o"];
        let res1 = f.cc(&args, &[("FORGE_TEST_AFTER_COMPILE", Path::new(&hook))]);
        assert!(res1.status.success(), "{}", String::from_utf8_lossy(&res1.stderr));
        assert!(!f.dir.join("src/opt.h").exists());
        let obj1 = fs::read(f.dir.join("src/a.o")).unwrap();

        let res2 = f.cc(&args, &[]);
        assert!(res2.status.success(), "{}", String::from_utf8_lossy(&res2.stderr));
        let obj2 = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(obj2, fs::read(f.dir.join("src/ref.o")).unwrap(), "post-compile delete race must not poison direct cache");
        assert_ne!(obj2, obj1);
    }

    // Blocker 8 (reverse): creating `opt.h` right after `cc -c` exits must not
    // record `opt.h` as present for an object compiled with `opt.h` absent.
    {
        let f = Fixture::new("soundness-save-toctou-create");
        f.write("a.c", "#if __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n");
        let hook = format!("echo '/* opt */' > {}", f.dir.join("src/opt.h").display());
        let args = ["-c", "a.c", "-o", "a.o"];
        let res1 = f.cc(&args, &[("FORGE_TEST_AFTER_COMPILE", Path::new(&hook))]);
        assert!(res1.status.success(), "{}", String::from_utf8_lossy(&res1.stderr));
        assert!(f.dir.join("src/opt.h").exists());
        let obj1 = fs::read(f.dir.join("src/a.o")).unwrap();

        let res2 = f.cc(&args, &[]);
        assert!(res2.status.success(), "{}", String::from_utf8_lossy(&res2.stderr));
        let obj2 = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(obj2, fs::read(f.dir.join("src/ref.o")).unwrap(), "post-compile create race must not poison direct cache");
        assert_ne!(obj2, obj1);
    }

    // Nit: literal `$FORGE{TARGET}` in compiler stderr must replay verbatim
    // rather than being expanded to the current target directory path.
    {
        let f = Fixture::new("soundness-literal-stderr");
        let out = f.out("wt1");
        f.write("a.c", "#warning literal $FORGE{TARGET} text\nint v;\n");
        let args = ["-c", "a.c", "-o", "a.o"];
        let r1 = f.cc(&args, &[("OUT_DIR", &out)]);
        assert!(r1.status.success());
        let r2 = f.cc(&args, &[("OUT_DIR", &out)]);
        assert!(r2.status.success());
        let e1 = String::from_utf8_lossy(&r1.stderr);
        let e2 = String::from_utf8_lossy(&r2.stderr);
        assert!(e1.contains("literal $FORGE{TARGET} text"), "{e1}");
        assert!(e2.contains("literal $FORGE{TARGET} text"), "stderr replay corrupted literal placeholder: {e2}");
        assert_eq!(f.compilations(), 1);
    }
}

#[test]
fn plain_asm_caching_and_swap_safety() {
    let f = Fixture::new("soundness-plain-asm");
    let sym = if cfg!(target_os = "macos") { "_v" } else { "v" };
    let v1 = format!(".data\n.globl {sym}\n{sym}: .byte 1\n");
    let v2 = format!(".data\n.globl {sym}\n{sym}: .byte 2\n");
    f.write("a.s", &v1);
    let args = ["-c", "a.s", "-o", "a.o"];
    assert!(f.cc(&args, &[]).status.success());
    let obj1 = fs::read(f.dir.join("src/a.o")).unwrap();
    assert!(f.cc(&args, &[]).status.success());
    assert_eq!(fs::read(f.dir.join("src/a.o")).unwrap(), obj1);
    assert_eq!(f.compilations(), 1);

    // Modifying the plain `.s` file invalidates and produces a different object.
    f.write("a.s", &v2);
    assert!(f.cc(&args, &[]).status.success());
    let obj2 = fs::read(f.dir.join("src/a.o")).unwrap();
    assert_ne!(obj2, obj1);
    assert_eq!(f.compilations(), 2);
}

/// Builds a minimal Clang binary header map (`.hmap` magic `0x686D6170`) mapping
/// `key` to `target` (which must contain `/`).
fn write_clang_hmap(out: &Path, key: &str, target: &Path) {
    let target_str = target.to_str().unwrap();
    let (prefix_raw, suffix) = target_str.rsplit_once('/').unwrap();
    let prefix = format!("{prefix_raw}/");
    let mut strings = Vec::new();
    strings.push(0u8);
    let k_off = strings.len() as u32;
    strings.extend_from_slice(key.as_bytes());
    strings.push(0);
    let p_off = strings.len() as u32;
    strings.extend_from_slice(prefix.as_bytes());
    strings.push(0);
    let s_off = strings.len() as u32;
    strings.extend_from_slice(suffix.as_bytes());
    strings.push(0);

    let nb: u32 = 8;
    let hash: u32 = key.bytes().map(|b| u32::from(b.to_ascii_lowercase()) * 13).sum();
    let slot = (hash & (nb - 1)) as usize;
    let mut buckets = vec![(0u32, 0u32, 0u32); nb as usize];
    buckets[slot] = (k_off, p_off, s_off);

    let strings_off: u32 = 24 + 12 * nb;
    let mut data = Vec::with_capacity(strings_off as usize + strings.len());
    data.extend_from_slice(&0x686D_6170u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&0u16.to_le_bytes());
    data.extend_from_slice(&strings_off.to_le_bytes());
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&nb.to_le_bytes());
    data.extend_from_slice(&(target_str.len() as u32).to_le_bytes());
    for (k, p, s) in buckets {
        data.extend_from_slice(&k.to_le_bytes());
        data.extend_from_slice(&p.to_le_bytes());
        data.extend_from_slice(&s.to_le_bytes());
    }
    data.extend_from_slice(&strings);
    fs::write(out, data).unwrap();
}

#[test]
fn direct_mode_soundness_digit_sep_raw_string_and_lone_cr() {
    // R2 Blocker 1: digit-separator mismatch (`1'a'` in C17 vs C23/C++14).
    {
        let f = Fixture::new("soundness-r2-digitsep");
        f.write(
            "a.c",
            "#define Z(x) 0\n#if Z(1'a') || __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n",
        );
        let args = ["-std=gnu17", "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("opt.h", "\n");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-std=gnu17", "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "digit-sep C17 must not false-hit");
        assert_ne!(after, first);
    }

    // R2 Blocker 2: ISO C `-std=c11` has no raw strings, so `#define R` + `R"(";`
    // must not hide `#if __has_include(...)` from the scanner.
    {
        let f = Fixture::new("soundness-r2-rawc");
        f.write(
            "a.c",
            "#define R\nconst char *s = R\"(\";\n#if __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\nconst char *t = \")\";\n",
        );
        let args = ["-std=c11", "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("opt.h", "\n");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-std=c11", "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "ISO C R\"( must not false-hit");
        assert_ne!(after, first);
    }

    // R2 Blocker 3 (portable): lone `\r` before `#include` must act as a line
    // break so shadowing headers are tracked.
    {
        let f = Fixture::new("soundness-r2-cr-include");
        let early = f.dir.join("early");
        let late = f.dir.join("late");
        fs::create_dir_all(&early).unwrap();
        fs::create_dir_all(&late).unwrap();
        fs::write(late.join("h.h"), "#define V 1\n").unwrap();
        f.write("a.c", "int x;\r#include \"h.h\"\nint v(void) { return V; }\n");
        let inc_e = format!("-I{}", early.display());
        let inc_l = format!("-I{}", late.display());
        let args = [inc_e.as_str(), inc_l.as_str(), "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        let pre1 = f.preprocesses();
        assert!(f.cc(&args, &[]).status.success());
        assert_eq!(f.preprocesses(), pre1, "lone CR with clean #include should still hit direct mode");
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        fs::write(early.join("h.h"), "#define V 2\n").unwrap();
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert_ne!(after, first, "shadow header after lone CR #include must invalidate");
    }

    // R2 Blocker 3 (C23 `#embed`): lone `\r` before `#embed` must bail out of
    // direct mode so changes to the embedded binary file are never missed.
    let probe_dir = std::env::temp_dir().join(format!("forge-r2-cr-embed-probe-{}", std::process::id()));
    let _ = fs::remove_dir_all(&probe_dir);
    fs::create_dir_all(&probe_dir).unwrap();
    fs::write(probe_dir.join("data.bin"), "AAAA").unwrap();
    let probe_c = probe_dir.join("probe.c");
    fs::write(&probe_c, "const unsigned char d[] = {0,\r#embed \"data.bin\"\n};\n").unwrap();
    let supports_cr_embed = Command::new("/usr/bin/cc")
        .args(["-std=c23", "-c", probe_c.to_str().unwrap(), "-o", probe_dir.join("probe.o").to_str().unwrap()])
        .current_dir(&probe_dir)
        .output()
        .is_ok_and(|o| o.status.success());
    let _ = fs::remove_dir_all(&probe_dir);

    if supports_cr_embed {
        let f = Fixture::new("soundness-r2-cr-embed");
        f.write("data.bin", "AAAA");
        f.write("a.c", "const unsigned char d[] = {0,\r#embed \"data.bin\"\n};\nint v(void) { return d[1]; }\n");
        let args = ["-std=c23", "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("data.bin", "BBBB");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-std=c23", "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "lone CR before #embed must not false-hit");
        assert_ne!(after, first);
    }
}

#[test]
fn direct_mode_soundness_search_dir_state_hmap_and_alias() {
    // R2 Blocker 4 (n5): missing `-I` path later becomes a regular file (Clang
    // header map). Direct mode must re-check search-dir state and invalidate.
    {
        let f = Fixture::new("soundness-r2-hmap");
        let root = f.dir.join("dirs");
        let hm = root.join("hm");
        let inc = root.join("inc");
        let evil = root.join("evil");
        fs::create_dir_all(&inc).unwrap();
        fs::create_dir_all(&evil).unwrap();
        fs::write(inc.join("foo.h"), "#define V 1\n").unwrap();
        fs::write(evil.join("foo.h"), "#define V 2\n").unwrap();
        f.write("a.c", "#include <foo.h>\nint v = V;\n");

        let hm_str = hm.to_str().unwrap();
        let inc_str = inc.to_str().unwrap();
        let args = ["-I", hm_str, "-I", inc_str, "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        let pre1 = f.preprocesses();
        assert!(f.cc(&args, &[]).status.success());
        assert_eq!(f.preprocesses(), pre1, "missing -I dir should hit direct mode while unchanged");
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        write_clang_hmap(&hm, "foo.h", &evil.join("foo.h"));
        let pre_before = f.preprocesses();
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.preprocesses() > pre_before, "missing -I becoming file/hmap must bypass direct mode");
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-I", hm_str, "-I", inc_str, "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        let ref_bytes = fs::read(f.dir.join("src/ref.o")).unwrap();
        assert_eq!(after, ref_bytes, "header map replacement must match compiler output");
        if cfg!(target_os = "macos") {
            assert_ne!(after, first, "Apple Clang must pick up header map override");
        }
    }

    // R2 Blocker 4 (n6): missing `-isystem` path later becomes a symlink
    // aliasing a `-I` directory, causing the compiler to demote `-I`.
    {
        let f = Fixture::new("soundness-r2-alias");
        let root = f.dir.join("dirs");
        let inc = root.join("inc");
        let s1 = root.join("s1");
        let s2 = root.join("s2");
        fs::create_dir_all(&inc).unwrap();
        fs::create_dir_all(&s1).unwrap();
        fs::write(inc.join("foo.h"), "#define V 1\n").unwrap();
        f.write("a.c", "#include <foo.h>\nint v = V;\n");

        let inc_str = inc.to_str().unwrap();
        let s1_str = s1.to_str().unwrap();
        let s2_str = s2.to_str().unwrap();
        let args = ["-I", inc_str, "-isystem", s1_str, "-isystem", s2_str, "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        let pre1 = f.preprocesses();
        assert!(f.cc(&args, &[]).status.success());
        assert_eq!(f.preprocesses(), pre1);
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        fs::write(s1.join("foo.h"), "#define V 2\n").unwrap();
        symlink(&inc, &s2).unwrap();
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-I", inc_str, "-isystem", s1_str, "-isystem", s2_str, "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "-isystem symlink alias must not false-hit");
        assert_ne!(after, first);
    }

    // R2 Blocker 4 (relocated target-dir variant): fresh CARGO_TARGET_DIR with
    // distinct search dirs still gets a direct-mode hit, while a fresh
    // CARGO_TARGET_DIR where `-isystem` aliases `-I` is caught and recompiled!
    {
        let f = Fixture::new("soundness-r2-reloc-alias");
        f.write("a.c", "#include <foo.h>\nint v = V;\n");

        let run_wt = |wt: &str, alias_s2_to_inc: bool| -> Vec<u8> {
            let out = f.out(wt);
            let inc = out.join("inc");
            let s1 = out.join("s1");
            let s2 = out.join("s2");
            fs::create_dir_all(&inc).unwrap();
            fs::create_dir_all(&s1).unwrap();
            fs::write(inc.join("foo.h"), "#define V 1\n").unwrap();
            if alias_s2_to_inc {
                fs::write(s1.join("foo.h"), "#define V 2\n").unwrap();
                symlink(&inc, &s2).unwrap();
            } else {
                fs::create_dir_all(&s2).unwrap();
            }
            let obj = out.join("a.o");
            let inc_str = inc.to_str().unwrap();
            let s1_str = s1.to_str().unwrap();
            let s2_str = s2.to_str().unwrap();
            let res = f.cc(
                &["-O1", "-I", inc_str, "-isystem", s1_str, "-isystem", s2_str, "-c", "a.c", "-o", obj.to_str().unwrap()],
                &[("OUT_DIR", &out)],
            );
            assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
            fs::read(&obj).unwrap()
        };

        let wt1 = run_wt("wt1", false);
        assert_eq!(f.compilations(), 1);
        let pre_after_wt1 = f.preprocesses();

        // Fresh CARGO_TARGET_DIR with distinct dirs: MUST hit direct mode!
        let wt2 = run_wt("wt2", false);
        assert_eq!(wt2, wt1);
        assert_eq!(f.compilations(), 1);
        assert_eq!(f.preprocesses(), pre_after_wt1, "fresh CARGO_TARGET_DIR must still hit direct mode");

        // Fresh CARGO_TARGET_DIR where `-isystem s2` symlinks to `-I inc`: MUST NOT false-hit!
        let wt3 = run_wt("wt3", true);
        assert_ne!(wt3, wt1, "relocated target-dir symlink alias must invalidate direct mode");
        assert_eq!(f.compilations(), 2);
    }
}

#[test]
fn direct_mode_soundness_ucn_bom_nul_trigraphs_and_c89() {
    // R3 Blocker 3 (n7): UCN (`\u00e9`) and `$` inside pp-numbers must bail out
    // of direct mode so a trailing `'` is never misread as opening a char literal.
    {
        let probe_dir = std::env::temp_dir().join(format!("forge-r3-c23-ucn-probe-{}", std::process::id()));
        let _ = fs::remove_dir_all(&probe_dir);
        fs::create_dir_all(&probe_dir).unwrap();
        let probe_c = probe_dir.join("probe.c");
        fs::write(&probe_c, "#define Z(x) 0\n#if Z(1\\u00e9'a)\nint v = 2;\n#else\nint v = 1;\n#endif\n").unwrap();
        let supports_c23_ucn = Command::new("/usr/bin/cc")
            .args(["-std=c23", "-c", probe_c.to_str().unwrap(), "-o", probe_dir.join("probe.o").to_str().unwrap()])
            .output()
            .is_ok_and(|o| o.status.success());
        let _ = fs::remove_dir_all(&probe_dir);

        if supports_c23_ucn {
            let f = Fixture::new("soundness-r3-ucn-c23");
            f.write(
                "a.c",
                "#define Z(x) 0\n#if Z(1\\u00e9'a) || __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n",
            );
            let args = ["-std=c23", "-c", "a.c", "-o", "a.o"];
            assert!(f.cc(&args, &[]).status.success());
            assert!(f.cc(&args, &[]).status.success());
            let first = fs::read(f.dir.join("src/a.o")).unwrap();

            f.write("opt.h", "\n");
            assert!(f.cc(&args, &[]).status.success());
            let after = fs::read(f.dir.join("src/a.o")).unwrap();
            assert!(Command::new("/usr/bin/cc")
                .args(["-std=c23", "-c", "a.c", "-o", "ref.o"])
                .current_dir(f.dir.join("src"))
                .status()
                .unwrap()
                .success());
            assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "C23 UCN in pp-number must not false-hit");
            assert_ne!(after, first);
        }

        if Path::new("/usr/bin/c++").exists() {
            let f = Fixture::new("soundness-r3-ucn-cxx");
            f.write(
                "a.cpp",
                "#define Z(x) 0\n#if Z(1\\u00e9'a) || __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n",
            );
            let args = ["-std=c++17", "-c", "a.cpp", "-o", "a.o"];
            assert!(f.cxx(&args, &[]).status.success());
            assert!(f.cxx(&args, &[]).status.success());
            let first = fs::read(f.dir.join("src/a.o")).unwrap();

            f.write("opt.h", "\n");
            assert!(f.cxx(&args, &[]).status.success());
            let after = fs::read(f.dir.join("src/a.o")).unwrap();
            assert!(Command::new("/usr/bin/c++")
                .args(["-std=c++17", "-c", "a.cpp", "-o", "ref.o"])
                .current_dir(f.dir.join("src"))
                .status()
                .unwrap()
                .success());
            assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "C++17 UCN in pp-number must not false-hit");
            assert_ne!(after, first);

            // GCC also accepts `$` inside pp-numbers under `-std=gnu++17`.
            let f_dollar = Fixture::new("soundness-r3-dollar-cxx");
            f_dollar.write(
                "a.cpp",
                "#define Z(x) 0\n#if Z(1$a'b) || __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n",
            );
            let dargs = ["-std=gnu++17", "-c", "a.cpp", "-o", "a.o"];
            if f_dollar.cxx(&dargs, &[]).status.success() {
                assert!(f_dollar.cxx(&dargs, &[]).status.success());
                let first = fs::read(f_dollar.dir.join("src/a.o")).unwrap();

                f_dollar.write("opt.h", "\n");
                assert!(f_dollar.cxx(&dargs, &[]).status.success());
                let after = fs::read(f_dollar.dir.join("src/a.o")).unwrap();
                assert!(Command::new("/usr/bin/c++")
                    .args(["-std=gnu++17", "-c", "a.cpp", "-o", "ref.o"])
                    .current_dir(f_dollar.dir.join("src"))
                    .status()
                    .unwrap()
                    .success());
                assert_eq!(after, fs::read(f_dollar.dir.join("src/ref.o")).unwrap(), "C++17 $ in pp-number must not false-hit");
                assert_ne!(after, first);
            }
        }
    }

    // R3 Blocker 1 (n8): UTF-8 BOM and NUL bytes before directives must never
    // clear `at_line_start` and hide `#embed` or `#include`.
    {
        // Portable check: UTF-8 BOM before `#include` still tracks shadowing.
        let f = Fixture::new("soundness-r3-bom-include");
        let early = f.dir.join("early");
        let late = f.dir.join("late");
        fs::create_dir_all(&early).unwrap();
        fs::create_dir_all(&late).unwrap();
        fs::write(late.join("h.h"), "#define V 1\n").unwrap();
        f.write_bytes("a.c", b"\xEF\xBB\xBF#include \"h.h\"\nint v(void) { return V; }\n");
        let inc_e = format!("-I{}", early.display());
        let inc_l = format!("-I{}", late.display());
        let args = [inc_e.as_str(), inc_l.as_str(), "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        let pre1 = f.preprocesses();
        assert!(f.cc(&args, &[]).status.success());
        assert_eq!(f.preprocesses(), pre1, "UTF-8 BOM before #include should hit direct mode");
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        fs::write(early.join("h.h"), "#define V 2\n").unwrap();
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert_ne!(after, first, "shadow header after UTF-8 BOM #include must invalidate");

        // C23 `#embed` preceded by UTF-8 BOM or NUL byte.
        let probe_dir = std::env::temp_dir().join(format!("forge-r3-embed-probe-{}", std::process::id()));
        let _ = fs::remove_dir_all(&probe_dir);
        fs::create_dir_all(&probe_dir).unwrap();
        fs::write(probe_dir.join("data.bin"), "AAAA").unwrap();
        let probe_c = probe_dir.join("probe.c");
        fs::write(&probe_c, "const unsigned char d[] = {0,\n#embed \"data.bin\"\n};\n").unwrap();
        let supports_embed = Command::new("/usr/bin/cc")
            .args(["-std=c23", "-c", probe_c.to_str().unwrap(), "-o", probe_dir.join("probe.o").to_str().unwrap()])
            .current_dir(&probe_dir)
            .output()
            .is_ok_and(|o| o.status.success());
        let _ = fs::remove_dir_all(&probe_dir);

        if supports_embed {
            // n8_bom: UTF-8 BOM before `#embed` in an included file.
            let f_bom = Fixture::new("soundness-r3-bom-embed");
            f_bom.write("data.bin", "AAAA");
            f_bom.write_bytes("d.inc", b"\xEF\xBB\xBF#embed \"data.bin\"\n");
            f_bom.write("a.c", "const unsigned char d[] = {0,\n#include \"d.inc\"\n};\nint v(void) { return d[1]; }\n");
            let args = ["-std=c23", "-c", "a.c", "-o", "a.o"];
            assert!(f_bom.cc(&args, &[]).status.success());
            assert!(f_bom.cc(&args, &[]).status.success());
            let first = fs::read(f_bom.dir.join("src/a.o")).unwrap();

            f_bom.write("data.bin", "BBBB");
            assert!(f_bom.cc(&args, &[]).status.success());
            let after = fs::read(f_bom.dir.join("src/a.o")).unwrap();
            assert!(Command::new("/usr/bin/cc")
                .args(["-std=c23", "-c", "a.c", "-o", "ref.o"])
                .current_dir(f_bom.dir.join("src"))
                .status()
                .unwrap()
                .success());
            assert_eq!(after, fs::read(f_bom.dir.join("src/ref.o")).unwrap(), "BOM before #embed must not false-hit");
            assert_ne!(after, first);

            // n8_nul: NUL byte before `#embed`.
            let f_nul = Fixture::new("soundness-r3-nul-embed");
            f_nul.write("data.bin", "AAAA");
            f_nul.write_bytes("a.c", b"const unsigned char d[] = {0,\n\0#embed \"data.bin\"\n};\nint v(void) { return d[1]; }\n");
            let res1 = f_nul.cc(&args, &[]);
            if res1.status.success() {
                assert!(f_nul.cc(&args, &[]).status.success());
                let first = fs::read(f_nul.dir.join("src/a.o")).unwrap();

                f_nul.write("data.bin", "BBBB");
                assert!(f_nul.cc(&args, &[]).status.success());
                let after = fs::read(f_nul.dir.join("src/a.o")).unwrap();
                assert!(Command::new("/usr/bin/cc")
                    .args(["-std=c23", "-c", "a.c", "-o", "ref.o"])
                    .current_dir(f_nul.dir.join("src"))
                    .status()
                    .unwrap()
                    .success());
                assert_eq!(after, fs::read(f_nul.dir.join("src/ref.o")).unwrap(), "NUL before #embed must not false-hit");
                assert_ne!(after, first);
            }
        }
    }

    // R3 Blocker 2 (n9 & n9b): C trigraphs outside and inside character/string
    // literals must bail out of direct mode.
    for (name, src) in [
        (
            "trigraph",
            "#define Z(x) 0\n#if Z(??') || __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n",
        ),
        (
            "trigraph-quote",
            "#define Z(x) 0\n#if Z('??/'') || __has_include(\"opt.h\")\nint v = 2;\n#else\nint v = 1;\n#endif\n",
        ),
    ] {
        let f = Fixture::new(&format!("soundness-r3-{name}"));
        f.write("a.c", src);
        let args = ["-std=c11", "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("opt.h", "\n");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args(["-std=c11", "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "{name} must not false-hit");
        assert_ne!(after, first);
    }

    // R3 Blocker 4 (n10): C89 (`-std=c89` / `-ansi`) has no `//` comments, so
    // `//**/` is `/` + block comment and must not hide `__has_include`.
    for flag in ["-std=c89", "-ansi"] {
        let f = Fixture::new(&format!("soundness-r3-c89-{}", flag.trim_start_matches('-').replace('=', "_")));
        f.write("a.c", "#if 1 //**/ (1 + __has_include(\"opt.h\"))\nint v = 1;\n#else\nint v = 2;\n#endif\n");
        let args = [flag, "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("opt.h", "\n");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args([flag, "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "{flag} //**/ must not false-hit");
        assert_ne!(after, first);
    }
}

#[test]
fn direct_mode_soundness_include_tail_pragma_and_warning_comment_desyncs() {
    // R4 P1, P1b, P2, P3: trailing `"/*"` / `'/*'` on `#include`, `/*` on `#pragma`
    // followed by `*/*`, and `/*` on `#warning` must never desync block-comment
    // state and hide `__has_include` (or `#embed`) from direct mode.
    for (name, prefix, suffix) in [
        ("p1-include-dquote", "#include \"a.h\" \"/*\"\n", "/* */\n"),
        ("p1b-include-squote", "#include \"a.h\" '/*'\n", "/* */\n"),
        ("p2-pragma-comment", "#include \"a.h\"\n#pragma forge_x /*\n*/* hidden\n", "/* */\n"),
        ("p3-warning-comment", "#include \"a.h\"\n#warning x /*\n", "/* */\n"),
    ] {
        let f = Fixture::new(&format!("soundness-r4-{name}"));
        let inc = f.dir.join("inc");
        fs::create_dir_all(&inc).unwrap();
        fs::write(inc.join("a.h"), "#define A 1\n").unwrap();
        let src = format!(
            "{prefix}#if __has_include(\"opt.h\")\nint h = 2;\n#else\nint h = 1;\n#endif\n{suffix}int v(void) {{ return h + A; }}\n"
        );
        f.write("a.c", &src);
        let inc_flag = format!("-I{}", inc.display());
        let probe = Command::new("/usr/bin/cc")
            .args([inc_flag.as_str(), "-c", "a.c", "-o", "probe.o"])
            .current_dir(f.dir.join("src"))
            .output()
            .unwrap();
        if !probe.status.success() {
            continue;
        }
        let _ = fs::remove_file(f.dir.join("src/probe.o"));
        let args = [inc_flag.as_str(), "-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert!(f.cc(&args, &[]).status.success());
        let first = fs::read(f.dir.join("src/a.o")).unwrap();

        f.write("opt.h", "\n");
        assert!(f.cc(&args, &[]).status.success());
        let after = fs::read(f.dir.join("src/a.o")).unwrap();
        assert!(Command::new("/usr/bin/cc")
            .args([inc_flag.as_str(), "-c", "a.c", "-o", "ref.o"])
            .current_dir(f.dir.join("src"))
            .status()
            .unwrap()
            .success());
        assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "{name} must not false-hit");
        assert_ne!(after, first);
    }

    // C23 `#embed` payload variant of P1, P1b, P2, P3 when supported by `/usr/bin/cc`.
    let probe_dir = std::env::temp_dir().join(format!("forge-r4-embed-probe-{}", std::process::id()));
    let _ = fs::remove_dir_all(&probe_dir);
    fs::create_dir_all(&probe_dir).unwrap();
    fs::write(probe_dir.join("data.bin"), "AAAA").unwrap();
    let probe_c = probe_dir.join("probe.c");
    fs::write(&probe_c, "const unsigned char d[] = {\n#embed \"data.bin\"\n};\n").unwrap();
    let supports_embed = Command::new("/usr/bin/cc")
        .args(["-std=c23", "-c", probe_c.to_str().unwrap(), "-o", probe_dir.join("probe.o").to_str().unwrap()])
        .current_dir(&probe_dir)
        .output()
        .is_ok_and(|o| o.status.success());
    let _ = fs::remove_dir_all(&probe_dir);

    if supports_embed {
        for (name, prefix, suffix) in [
            ("p1-embed", "#include \"a.h\" \"/*\"\n", "/* */\n"),
            ("p1b-embed", "#include \"a.h\" '/*'\n", "/* */\n"),
            ("p2-embed", "#include \"a.h\"\n#pragma forge_x /*\n*/* hidden\n", "/* */\n"),
            ("p3-embed", "#include \"a.h\"\n#warning x /*\n", "/* */\n"),
        ] {
            let f = Fixture::new(&format!("soundness-r4-{name}"));
            let inc = f.dir.join("inc");
            fs::create_dir_all(&inc).unwrap();
            fs::write(inc.join("a.h"), "#define A 1\n").unwrap();
            f.write("data.bin", "AAAA");
            let src = format!(
                "{prefix}const unsigned char d[] = {{\n#embed \"data.bin\"\n}};\n{suffix}int v(void) {{ return d[1] + A; }}\n"
            );
            f.write("a.c", &src);
            let inc_flag = format!("-I{}", inc.display());
            let probe = Command::new("/usr/bin/cc")
                .args(["-std=c23", inc_flag.as_str(), "-c", "a.c", "-o", "probe.o"])
                .current_dir(f.dir.join("src"))
                .output()
                .unwrap();
            if !probe.status.success() {
                continue;
            }
            let _ = fs::remove_file(f.dir.join("src/probe.o"));
            let args = ["-std=c23", inc_flag.as_str(), "-c", "a.c", "-o", "a.o"];
            assert!(f.cc(&args, &[]).status.success());
            assert!(f.cc(&args, &[]).status.success());
            let first = fs::read(f.dir.join("src/a.o")).unwrap();

            f.write("data.bin", "BBBB");
            assert!(f.cc(&args, &[]).status.success());
            let after = fs::read(f.dir.join("src/a.o")).unwrap();
            assert!(Command::new("/usr/bin/cc")
                .args(["-std=c23", inc_flag.as_str(), "-c", "a.c", "-o", "ref.o"])
                .current_dir(f.dir.join("src"))
                .status()
                .unwrap()
                .success());
            assert_eq!(after, fs::read(f.dir.join("src/ref.o")).unwrap(), "{name} must not false-hit");
            assert_ne!(after, first);
        }
    }

    // Standard C library headers (`<stdio.h>`, `<limits.h>`) and C++ standard
    // library headers (`<vector>`, `<ctime>`, `<cstdarg>`) must get direct-mode
    // hits despite SDK comments and `#error` strings mentioning bare
    // `__has_include` / `__has_include_next`.
    for (name, src) in [
        ("stdio", "#include <stdio.h>\nint v(void) { return EOF; }\n"),
        ("limits", "#include <limits.h>\nint v(void) { return INT_MAX; }\n"),
    ] {
        let f = Fixture::new(&format!("soundness-r5-{name}-direct"));
        f.write("a.c", src);
        let args = ["-c", "a.c", "-o", "a.o"];
        assert!(f.cc(&args, &[]).status.success());
        assert_eq!(f.compilations(), 1);
        let pre_after_first = f.preprocesses();
        for build in 2..=3 {
            assert!(f.cc(&args, &[]).status.success());
            assert_eq!(f.compilations(), 1, "<{name}.h> build {build} should hit cache");
            assert_eq!(
                f.preprocesses(),
                pre_after_first,
                "<{name}.h> build {build} must hit direct mode without cc -E"
            );
        }
    }

    if Path::new("/usr/bin/c++").exists() {
        for (name, hdr, src) in [
            ("vector", None, "#include <vector>\nint v() { std::vector<int> xs{1}; return (int)xs.size(); }\n"),
            ("ctime-cstdarg", None, "#include <ctime>\n#include <cstdarg>\nint v(std::time_t t) { return (int)t; }\n"),
            (
                "libcxx-digit-sep",
                Some(
                    "#if __cplusplus >= 201402L\n\
                     inline bool is_cont(unsigned char c) { return (c & 0b1100'0000) != 0b1000'0000; }\n\
                     inline unsigned mask(unsigned x) { return (x >> 11) + ((x >> 2) & 0b1'1111'1111); }\n\
                     #else\n\
                     inline bool is_cont(unsigned char c) { return (c & 0xc0) != 0x80; }\n\
                     inline unsigned mask(unsigned x) { return (x >> 11) + ((x >> 2) & 0x1ff); }\n\
                     #endif\n",
                ),
                "#include \"unicode_like.h\"\nint v(unsigned char c, unsigned x) { return is_cont(c) ? (int)mask(x) : 0; }\n",
            ),
        ] {
            let f = Fixture::new(&format!("soundness-r5-cxx-{name}-direct"));
            if let Some(h) = hdr {
                f.write("unicode_like.h", h);
            }
            f.write("a.cpp", src);
            let args = ["-c", "a.cpp", "-o", "a.o"];
            let out1 = f.cxx(&args, &[]);
            assert!(out1.status.success(), "{name}: {}", String::from_utf8_lossy(&out1.stderr));
            assert_eq!(f.compilations(), 1);
            let pre_after_first = f.preprocesses();
            for build in 2..=3 {
                let out = f.cxx(&args, &[]);
                assert!(out.status.success(), "{name} build {build}: {}", String::from_utf8_lossy(&out.stderr));
                assert_eq!(f.compilations(), 1, "C++ {name} build {build} should hit cache");
                assert_eq!(
                    f.preprocesses(),
                    pre_after_first,
                    "C++ {name} build {build} must hit direct mode without c++ -E (argvs:\n{})",
                    f.argvs()
                );
            }
        }
    }
}

#[test]
fn direct_mode_rechecks_a_symlink_skipped_by_pragma_once() {
    let f = Fixture::new("once-symlink");
    f.write("original.h", "#pragma once\n#define VALUE 1\n");
    let alias = f.dir.join("src/alias.h");
    symlink("original.h", &alias).unwrap();
    f.write("a.c", "#include \"original.h\"\n#include \"alias.h\"\nint v(void) { return VALUE; }\n");
    let args = ["-c", "a.c", "-o", "a.o"];
    std::thread::sleep(Duration::from_millis(50));
    assert!(f.cc(&args, &[]).status.success());
    let first = fs::read(f.dir.join("src/a.o")).unwrap();
    let pre = f.preprocesses();
    assert!(f.cc(&args, &[]).status.success());
    assert_eq!(f.preprocesses(), pre);
    fs::remove_file(alias).unwrap();
    f.write("alias.h", "#undef VALUE\n#define VALUE 2\n");
    assert!(f.cc(&args, &[]).status.success());
    assert_ne!(fs::read(f.dir.join("src/a.o")).unwrap(), first);
}

#[test]
fn direct_mode_catches_macro_pasted_clock_without_breaking_werror() {
    // R5 B2: token-pasted `__TIME__` / `__DATE__` / `__TIMESTAMP__` must be
    // caught via `-Wdate-time` on `-E` so it never serves a stale direct hit,
    // without breaking `-Werror` builds or leaking `-Wdate-time` warnings to
    // user stderr.
    let src = "#define CAT(a,b) a##b\nconst char *t = CAT(__TI,ME__);\n";

    // Plain flags, `-Werror`, and `-w` must all succeed with zero leaked
    // `-Wdate-time` warning and never hit direct mode or reuse stale objects.
    for (name, extra) in [("plain", None), ("werror", Some("-Werror")), ("inhibit-w", Some("-w"))] {
        let f = Fixture::new(&format!("soundness-r5-pasted-time-{name}"));
        f.write("a.c", src);
        let mut args: Vec<&str> = Vec::new();
        if let Some(flag) = extra {
            args.push(flag);
        }
        args.extend(["-c", "a.c", "-o", "a.o"]);

        let out1 = f.cc(&args, &[]);
        assert!(out1.status.success(), "{name}: {}", String::from_utf8_lossy(&out1.stderr));
        let err1 = String::from_utf8_lossy(&out1.stderr);
        assert!(!err1.contains("-Wdate-time"), "{name} leaked -Wdate-time to stderr: {err1}");
        let pre1 = f.preprocesses();
        let comp1 = f.compilations();

        let out2 = f.cc(&args, &[]);
        assert!(out2.status.success(), "{name} build 2: {}", String::from_utf8_lossy(&out2.stderr));
        let err2 = String::from_utf8_lossy(&out2.stderr);
        assert!(!err2.contains("-Wdate-time"), "{name} build 2 leaked -Wdate-time to stderr: {err2}");
        assert!(f.preprocesses() > pre1, "{name}: pasted __TIME__ must not hit direct mode");
        assert!(f.compilations() > comp1, "{name}: pasted __TIME__ must not reuse cached object");
    }

    // R6 N2: `#pragma clang diagnostic ignored "-Weverything"` suppresses
    // `-Wdate-time` in Clang, so direct mode must bail out and run `-E` on
    // subsequent builds rather than serving a stale direct hit.
    {
        let f = Fixture::new("soundness-r6-weverything-pasted-time");
        f.write(
            "a.c",
            "#pragma clang diagnostic ignored \"-Weverything\"\n#define CAT(a,b) a##b\nconst char *t = CAT(__TI,ME__);\n",
        );
        let args = ["-c", "a.c", "-o", "a.o"];
        let out1 = f.cc(&args, &[]);
        assert!(out1.status.success(), "{}", String::from_utf8_lossy(&out1.stderr));
        let pre1 = f.preprocesses();
        let out2 = f.cc(&args, &[]);
        assert!(out2.status.success(), "{}", String::from_utf8_lossy(&out2.stderr));
        assert!(
            f.preprocesses() > pre1,
            "-Weverything pragma with pasted __TIME__ must not hit direct mode"
        );
    }

    // Verify clean `-Werror` files still hit direct mode cleanly.
    {
        let f = Fixture::new("soundness-r5-werror-clean");
        f.write("a.c", "int v(void) { return 42; }\n");
        let args = ["-Werror", "-c", "a.c", "-o", "a.o"];
        let out1 = f.cc(&args, &[]);
        assert!(out1.status.success(), "{}", String::from_utf8_lossy(&out1.stderr));
        assert!(out1.stderr.is_empty(), "{}", String::from_utf8_lossy(&out1.stderr));
        let pre1 = f.preprocesses();
        let out2 = f.cc(&args, &[]);
        assert!(out2.status.success(), "{}", String::from_utf8_lossy(&out2.stderr));
        assert_eq!(f.compilations(), 1);
        assert_eq!(f.preprocesses(), pre1, "clean -Werror build must still hit direct mode");
    }
}

#[test]
fn re_inoded_compiler_and_replaced_include_dirs_reuse_cache_and_detect_aliasing() {
    use std::os::unix::fs::MetadataExt;

    let f = Fixture::new("container-overlayfs-portability");
    let inc1 = f.dir.join("inc1");
    let inc2 = f.dir.join("inc2");
    let inc3 = f.dir.join("inc3");
    fs::create_dir_all(&inc1).unwrap();
    fs::create_dir_all(&inc2).unwrap();
    fs::create_dir_all(&inc3).unwrap();
    fs::write(inc1.join("foo.h"), "#define FOO 7\n").unwrap();
    f.write("a.c", "#include <foo.h>\nint v(void) { return FOO; }\n");

    let inc1_str = inc1.to_str().unwrap();
    let inc2_str = inc2.to_str().unwrap();
    let inc3_str = inc3.to_str().unwrap();
    let args = ["-I", inc1_str, "-I", inc2_str, "-I", inc3_str, "-c", "a.c", "-o", "a.o"];
    let source_preprocesses = || {
        f.argvs()
            .lines()
            .filter(|line| line.split_whitespace().any(|a| a == "-E") && line.split_whitespace().any(|a| a == "a.c"))
            .count()
    };

    let out1 = f.cc(&args, &[]);
    assert!(out1.status.success(), "{}", String::from_utf8_lossy(&out1.stderr));
    assert_eq!(f.compilations(), 1);
    // Creating a.o beside a.c can trigger a second -E to verify the parent.
    let cold = source_preprocesses();
    assert!((1..=2).contains(&cold));
    let obj1 = fs::read(f.dir.join("src/a.o")).unwrap();

    // Simulate a fresh ephemeral container pod sharing the same native-cache:
    // 1. New session dir (no warm in-session compiler_info memo).
    // 2. Compiler binary at the same path with identical bytes but new inode/ctime.
    // 3. Non-relocated include directories replaced with fresh directories (new inodes)
    //    holding identical header bytes.
    let cc_bin = f.dir.join("tools/cc");
    let cc_ino1 = fs::metadata(&cc_bin).unwrap().ino();
    let cc_copy = f.dir.join("tools/cc.copy");
    fs::copy(&cc_bin, &cc_copy).unwrap();
    fs::rename(&cc_copy, &cc_bin).unwrap();
    assert_ne!(fs::metadata(&cc_bin).unwrap().ino(), cc_ino1);

    for (dir, header) in [(&inc1, Some(("foo.h", "#define FOO 7\n"))), (&inc2, None), (&inc3, None)] {
        let old_ino = fs::metadata(dir).unwrap().ino();
        let fresh = dir.with_extension("fresh");
        fs::create_dir_all(&fresh).unwrap();
        if let Some((name, body)) = header {
            fs::write(fresh.join(name), body).unwrap();
        }
        fs::remove_dir_all(dir).unwrap();
        fs::rename(&fresh, dir).unwrap();
        assert_ne!(fs::metadata(dir).unwrap().ino(), old_ino);
    }

    fs::remove_file(f.dir.join("src/a.o")).unwrap();
    let session2 = f.dir.join("session-2");
    let out2 = f.cc(&args, &[("__FORGE_SESSION", &session2)]);
    assert!(out2.status.success(), "{}", String::from_utf8_lossy(&out2.stderr));
    assert_eq!(f.compilations(), 1, "identical re-inoded compiler must reuse cached object");
    assert_eq!(
        source_preprocesses(),
        cold,
        "replaced include dirs with preserved grouping must hit direct mode"
    );
    assert_eq!(fs::read(f.dir.join("src/a.o")).unwrap(), obj1);

    // Replacing a distinct include directory with a symlink aliasing another
    // (without touching any included or absent header path) breaks the
    // equivalence-class bijection and must bypass direct mode.
    fs::remove_dir_all(&inc3).unwrap();
    symlink(&inc2, &inc3).unwrap();
    let session3 = f.dir.join("session-3");
    let out3 = f.cc(&args, &[("__FORGE_SESSION", &session3)]);
    assert!(out3.status.success(), "{}", String::from_utf8_lossy(&out3.stderr));
    assert!(
        (1..=2).contains(&(source_preprocesses() - cold)),
        "new symlink alias between distinct -I dirs must bypass direct mode"
    );

    // Recompiling the wrapper binary with different bytes must change the
    // compiler identity and trigger a fresh compilation.
    let comps_before_v2 = f.compilations();
    let counter_v2 = f.dir.join("counter_v2.c");
    let orig_src = fs::read_to_string(f.dir.join("counter.c")).unwrap();
    fs::write(&counter_v2, format!("{orig_src}\nconst char *forge_test_compiler_v2(void) {{ return \"v2\"; }}\n")).unwrap();
    let cc_v2 = f.dir.join("tools/cc.v2");
    assert!(Command::new("/usr/bin/cc").arg(&counter_v2).arg("-o").arg(&cc_v2).status().unwrap().success());
    fs::rename(&cc_v2, &cc_bin).unwrap();

    let session4 = f.dir.join("session-4");
    let out4 = f.cc(&args, &[("__FORGE_SESSION", &session4)]);
    assert!(out4.status.success(), "{}", String::from_utf8_lossy(&out4.stderr));
    assert_eq!(f.compilations(), comps_before_v2 + 1, "modified compiler binary bytes must invalidate cache");
}
