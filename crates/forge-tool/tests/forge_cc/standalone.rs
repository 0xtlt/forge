//! Separate compiler processes, as invoked by Make, without a Cargo session.
use super::{FORGE, Fixture, said};
use std::fs;
use std::process::{Command, Output};
use std::time::{Duration, UNIX_EPOCH};

fn command(f: &Fixture, cxx: bool) -> Command {
    let (language, var, frontend, driver) = if cxx {
        ("c++", "CXX", "FORGE_CXX_CLANG", "tools/c++")
    } else {
        ("cc", "CC", "FORGE_CC_CLANG", "tools/cc")
    };
    let path = f.dir.join(driver);
    let mut cmd = f.command(FORGE, &[]);
    cmd.env_remove("__FORGE_SESSION")
        .env(var, &path)
        .env(frontend, &path)
        .env("TEST_DRIVER_QUERIES", "1")
        .args([language, "--forge-mode=forge", "--forge-explain", "-O2"]);
    cmd
}

fn ok(out: Output) -> String {
    let text = said(&out);
    assert!(out.status.success(), "{text}");
    text
}

#[test]
fn debug_info_preserves_cpp_inline_assembly_fallbacks() {
    let Some(f) = Fixture::new("cpp-asm-debug") else {
        return;
    };
    for (source, detail) in [
        #[cfg(target_arch = "x86_64")]
        (
            r#"void f(int* p) { asm volatile("incl %0" : "+m"(*p)); }"#,
            r#""incl $0""#,
        ),
        (
            r#"asm(".pushsection \".note.x\", \"\",%progbits\n.byte 0\n.popsection");
int f() { return 1; }"#,
            "module-level inline assembly",
        ),
    ] {
        fs::write(f.src("repro.cpp"), source).unwrap();
        let compile = |flags: &[&str]| {
            let text = ok(command(&f, true)
                .args(["-std=c++20", "-c", "repro.cpp"])
                .args(flags)
                .output()
                .unwrap());
            assert_eq!(text.matches("fallback (").count(), 1, "{text}");
            assert!(
                text.contains("fallback (unsupported: inline-asm: "),
                "{text}"
            );
            assert!(text.contains(detail), "{text}");
            assert!(f.payload("repro.o").is_none());
            let [_, ir, native] = f.runs();
            assert_eq!((ir, native), (1, 1), "{text}");
            text.lines()
                .find(|line| line.contains("fallback ("))
                .unwrap()
                .to_owned()
        };
        let reason = compile(&[]);
        let before = f.stored();
        for flag in ["-g1", "-g"] {
            assert_eq!(compile(&[flag]), reason);
            assert_eq!(
                f.stored(),
                before,
                "unkeyed input must stay out of the cache"
            );
        }
        f.assert_clean();
    }
}

#[test]
fn explaining_opaque_assembly_does_not_cache_assembler_inputs() {
    let Some(f) = Fixture::new("cpp-asm-input") else {
        return;
    };
    // Only the assembler reads the payload. Concatenation hides the
    // directive from a scan of the unexpanded string literals.
    fs::write(
        f.src("embed.cpp"),
        r#"asm(".pushsection .note.test, \"\",%progbits\n.inc" "bin \"payload.bin\"\n.popsection");"#,
    )
    .unwrap();
    for payload in ["first payload", "other payload"] {
        fs::write(f.src("payload.bin"), payload).unwrap();
        let text = ok(command(&f, true)
            .args(["-std=c++20", "-g1", "-c", "embed.cpp"])
            .output()
            .unwrap());
        assert!(
            text.contains("unsupported: inline-asm: module-level inline assembly"),
            "{text}"
        );
        let bytes = fs::read(f.src("embed.o")).unwrap();
        assert!(
            bytes
                .windows(payload.len())
                .any(|s| s == payload.as_bytes())
        );
        assert!(f.stored().is_empty(), "{text}");
    }
    f.assert_clean();
}

#[test]
fn a_supported_barrier_in_a_raw_string_is_only_a_cache_rejection() {
    let Some(f) = Fixture::new("cpp-asm-barrier") else {
        return;
    };
    fs::write(
        f.src("barrier.cpp"),
        r#"void f() { asm volatile(R"()" ::: "memory"); }"#,
    )
    .unwrap();
    let text = ok(command(&f, true)
        .args(["-std=c++20", "-g", "-c", "barrier.cpp"])
        .args(["-MMD", "-MF", "out.d", "-MT", "out"])
        .output()
        .unwrap());
    assert!(
        text.contains("fallback (the object cache has no key for it)"),
        "{text}"
    );
    assert!(!text.contains("unsupported: inline-asm:"), "{text}");
    assert_eq!(
        fs::read_to_string(f.src("out.d")).unwrap().trim(),
        "out: barrier.cpp"
    );
    assert!(f.stored().is_empty(), "{text}");
    f.assert_clean();
}

const DRIVER: [&str; 4] = [
    "-v",
    "-print-prog-name=cc1",
    "-print-prog-name=cc1plus",
    "-print-prog-name=as",
];

fn queries(runs: &[String], expected: usize) {
    for name in DRIVER {
        assert_eq!(
            runs.iter().filter(|s| *s == name).count(),
            expected,
            "{runs:?}"
        );
    }
    assert_eq!(
        runs.iter().filter(|s| *s == "probe").count(),
        2 * expected,
        "{runs:?}"
    );
}

#[test]
fn parallel_processes_share_the_first_successful_driver_answers() {
    let Some(f) = Fixture::new("standalone-probes") else {
        return;
    };
    for n in 0..9 {
        fs::write(
            f.src(&format!("u{n}.cc")),
            format!("int f{n}() {{ return {n}; }}\n"),
        )
        .unwrap();
    }
    std::thread::sleep(Duration::from_millis(60));
    let compile = |n: usize| {
        let obj = format!("u{n}.o");
        let text = ok(command(&f, true)
            .args(["-std=c++17", "-c", &format!("u{n}.cc"), "-o", &obj])
            .output()
            .unwrap());
        assert!(
            text.contains("compiled by Forge") && !text.contains("fallback"),
            "{text}"
        );
        assert!(f.payload(&obj).is_some());
    };
    std::thread::scope(|s| {
        for n in 0..8 {
            let compile = &compile;
            s.spawn(move || compile(n));
        }
    });
    let cold = f.all_runs();
    queries(&cold, 1);
    assert!(
        cold.iter().filter(|s| *s == "dirs").count() <= 1,
        "{cold:?}"
    );
    compile(8);
    let hot = f.all_runs();
    queries(&hot, 0);
    assert!(!hot.iter().any(|s| s == "dirs"), "{hot:?}");
    f.assert_clean();
}

#[test]
fn driver_metadata_contents_environment_and_corrupt_answers_are_rechecked() {
    let Some(f) = Fixture::new("standalone-stamp") else {
        return;
    };
    let driver = f.dir.join("tools/cc");
    let compile = |lib: &str| {
        let text = ok(command(&f, false)
            .env("LIBRARY_PATH", lib)
            .args(["-c", "add.c", "-o", "add.o"])
            .output()
            .unwrap());
        assert!(!text.contains("fallback"), "{text}");
        assert!(f.payload("add.o").is_some());
        (f.all_runs(), text)
    };
    let check = |expected| queries(&compile("").0, expected);
    check(1);
    check(0);
    fs::File::open(&driver)
        .unwrap()
        .set_modified(UNIX_EPOCH)
        .unwrap();
    check(1);
    check(0);
    let original = fs::read(&driver).unwrap();
    for suffix in [b"tag-A", b"tag-B"] {
        let mut bytes = original.clone();
        bytes.extend_from_slice(suffix);
        fs::write(&driver, bytes).unwrap();
        fs::File::open(&driver)
            .unwrap()
            .set_modified(UNIX_EPOCH)
            .unwrap();
        let (runs, text) = compile("");
        queries(&runs, 1);
        assert!(text.contains("compiled by Forge"), "{text}");
        check(0);
    }
    let replacement = f.dir.join("replacement");
    fs::copy(&driver, &replacement).unwrap();
    fs::File::open(&replacement)
        .unwrap()
        .set_modified(UNIX_EPOCH)
        .unwrap();
    fs::rename(&replacement, &driver).unwrap();
    check(1);
    check(0);
    let file = f.dir.join("home/cache/native-driver-queries-v1");
    fs::write(&file, b"truncated\n").unwrap();
    let (runs, _) = compile("");
    assert!(
        DRIVER.iter().all(|arg| runs.iter().any(|s| s == arg)),
        "{runs:?}"
    );
    check(0);
    queries(&compile("different").0, 1);
    queries(&compile("different").0, 0);
}

#[test]
fn replacing_the_driver_during_a_probe_abandons_the_cache() {
    for kind in ["-v", "-print-prog-name=cc1", "probe", "dirs"] {
        let Some(f) = Fixture::new("probe-replacement") else {
            return;
        };
        let replacement = f.src("replacement");
        fs::copy(f.dir.join("tools/cc"), &replacement).unwrap();
        // The include-directory probe needs an input old enough for direct mode.
        std::thread::sleep(Duration::from_millis(60));
        let text = ok(command(&f, false)
            .env("TEST_DRIVER_REPLACE", kind)
            .args(["-c", "add.c", "-o", "add.o"])
            .output()
            .unwrap());
        assert!(!replacement.exists(), "{kind}: {text}");
        assert!(text.contains("fallback"), "{kind}: {text}");
        if kind != "dirs" {
            assert!(!f.dir.join("home/cache/native-compiler-probes").exists());
        }
        assert!(f.stored().is_empty(), "{kind}: {text}");
        assert!(f.payload("add.o").is_none());
    }
}

#[test]
fn a_failed_or_empty_helper_query_disables_object_caching() {
    let Some(f) = Fixture::new("helper-failure") else {
        return;
    };
    for (answer, fail) in [("", true), ("cc1\n", true), ("", false), (" \n", false)] {
        let mut cmd = command(&f, false);
        cmd.env("TEST_HELPER_ANSWER", answer)
            .args(["-c", "add.c", "-o", "add.o"]);
        if fail {
            cmd.env("TEST_HELPER_FAIL", "1");
        }
        for _ in 0..2 {
            let text = ok(cmd.output().unwrap());
            assert!(text.contains("fallback"), "{answer:?}: {text}");
            assert!(f.all_runs().iter().any(|s| s == "-print-prog-name=cc1"));
            assert!(f.stored().is_empty(), "{text}");
            assert!(f.payload("add.o").is_none());
        }
    }
    let text = ok(command(&f, false)
        .args(["-c", "add.c", "-o", "add.o"])
        .output()
        .unwrap());
    assert!(text.contains("compiled by Forge"), "{text}");
}

#[test]
fn failed_internal_queries_and_user_commands_are_never_memoized() {
    let Some(f) = Fixture::new("standalone-failed") else {
        return;
    };
    let driver = f.src("cc");
    std::os::unix::fs::symlink(f.dir.join("tools/cc"), &driver).unwrap();
    let invoke = || {
        let mut cmd = command(&f, false);
        cmd.env("CC", &driver).env("FORGE_CC_CLANG", &driver);
        cmd
    };
    let args = ["-c", "add.c", "-o", "add.o"];
    let text = ok(invoke()
        .env("TEST_DRIVER_FAIL", "1")
        .args(args)
        .output()
        .unwrap());
    assert!(
        text.contains("fallback") && f.payload("add.o").is_none(),
        "{text}"
    );
    assert!(f.all_runs().iter().any(|r| r == "-v"));
    for expected in [1, 0] {
        // Writing objects next to the executable must not flush the probes.
        fs::remove_file(f.src("add.o")).unwrap();
        let text = ok(invoke().args(args).output().unwrap());
        assert!(
            !text.contains("fallback") && f.payload("add.o").is_some(),
            "{text}"
        );
        queries(&f.all_runs(), expected);
    }
    for _ in 0..2 {
        let mut cmd = f.command(FORGE, &[]);
        let text = ok(cmd
            .env_remove("__FORGE_SESSION")
            .env("CC", &driver)
            .env("TEST_DRIVER_QUERIES", "1")
            .args(["cc", "--forge-mode=forge", "-v"])
            .output()
            .unwrap());
        assert!(text.contains("Target:"), "{text}");
        assert_eq!(f.all_runs(), ["-v"]);
    }
}

#[test]
fn standalone_diagnostics_and_timeout_keep_their_contract() {
    let Some(f) = Fixture::new("frontend-fallback") else {
        return;
    };
    fs::write(f.src("warn.c"), "#warning one-message\nint a;\n").unwrap();
    let common = ["-c", "warn.c", "-o", "warn.o"];
    let text = ok(command(&f, false).args(common).output().unwrap());
    assert_eq!(text.matches("warning: one-message").count(), 1, "{text}");
    let failed = command(&f, false)
        .arg("-Werror")
        .args(common)
        .output()
        .unwrap();
    assert!(
        !failed.status.success() && said(&failed).contains("error: one-message"),
        "{failed:?}"
    );
    let text = ok(command(&f, false)
        .env("FORGE_CC_TIMEOUT", "0")
        .args(["-c", "add.c", "-o", "add.o"])
        .output()
        .unwrap());
    assert_eq!(text.matches("fallback (timeout").count(), 1, "{text}");
    assert!(f.payload("add.o").is_none());
    f.run_with(&["add.o"], "int add(int, int);", "add(2, 3) - 5");
    f.assert_clean();
}

#[test]
fn one_frontend_honors_edits_search_order_defines_and_optional_headers() {
    let Some(f) = Fixture::new("frontend-inputs") else {
        return;
    };
    for name in ["early", "late"] {
        fs::create_dir(f.src(name)).unwrap();
    }
    fs::write(f.src("late/value.h"), "#define NUMBER 10\n").unwrap();
    fs::write(
        f.src("unit.cc"),
        r#"
#include "value.h"
#if __has_include("optional.h")
# include "optional.h"
#else
# define EXTRA 0
#endif
extern "C" int get() { return NUMBER + EXTRA + OFFSET; }
"#,
    )
    .unwrap();
    let compile = |flags: [&str; 3], value, hit| {
        std::thread::sleep(Duration::from_millis(60));
        let text = ok(command(&f, true)
            .args(flags)
            .args(["-std=c++17", "-c", "unit.cc", "-o", "unit.o"])
            .output()
            .unwrap());
        assert!(!text.contains("fallback"), "{text}");
        assert_eq!(text.contains("object from the cache"), hit, "{text}");
        if !hit {
            assert!(
                text.contains("exact frontend IR") && text.contains("compiled by Forge"),
                "{text}"
            );
        }
        let [preprocess, ir, compiler] = f.runs();
        assert_eq!((preprocess, compiler), (0, 0), "{text}");
        assert!(if hit { ir <= 1 } else { ir == 1 }, "{text}");
        assert!(f.payload("unit.o").is_some());
        f.run_with(&["unit.o"], "int get(void);", &format!("get() != {value}"));
    };
    let flags = ["-Iearly", "-Ilate", "-DOFFSET=1"];
    compile(flags, 11, false);
    compile(flags, 11, true);
    let initial = fs::metadata(f.src("late/value.h"))
        .unwrap()
        .modified()
        .unwrap();
    fs::write(f.src("late/value.h"), "#define NUMBER 20\n").unwrap();
    fs::File::open(f.src("late/value.h"))
        .unwrap()
        .set_modified(initial)
        .unwrap();
    compile(flags, 21, false);
    fs::write(f.src("early/optional.h"), "#define EXTRA 2\n").unwrap();
    compile(flags, 23, false);
    fs::write(f.src("early/value.h"), "#define NUMBER 40\n").unwrap();
    compile(flags, 43, false);
    compile(["-Ilate", "-Iearly", "-DOFFSET=1"], 23, false);
    compile(["-Iearly", "-Ilate", "-DOFFSET=7"], 49, false);
    fs::remove_file(f.src("early/optional.h")).unwrap();
    compile(flags, 41, false);
    f.assert_clean();
}

#[test]
fn a_literal_first_include_keeps_direct_hits_and_checks_earlier_candidates() {
    let Some(f) = Fixture::new("frontend-first-include") else {
        return;
    };
    for name in ["early", "late"] {
        fs::create_dir(f.src(name)).unwrap();
    }
    fs::write(
        f.src("unit.c"),
        "#include \"value.h\"\nint get(void) { return NUMBER; }\n",
    )
    .unwrap();
    for (header, value) in [("late/value.h", 10), ("early/value.h", 20), ("value.h", 30)] {
        fs::write(f.src(header), format!("#define NUMBER {value}\n")).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        for hit in [false, true] {
            let text = ok(command(&f, false)
                .args([
                    "-Iearly", "-Ilate", "-MD", "-MP", "-MF", "unit.d", "-MT", "unit.o", "-c",
                    "unit.c", "-o", "unit.o",
                ])
                .output()
                .unwrap());
            assert!(!text.contains("fallback"), "{text}");
            assert_eq!(text.contains("object from the cache"), hit, "{text}");
            assert_eq!(f.runs(), [0, usize::from(!hit), 0], "{text}");
            let dep = fs::read_to_string(f.src("unit.d")).unwrap();
            assert!(dep.split_whitespace().any(|token| token == header), "{dep}");
            fs::remove_file(f.src("unit.d")).unwrap();
            assert!(f.payload("unit.o").is_some());
            f.run_with(&["unit.o"], "int get(void);", &format!("get() != {value}"));
            fs::remove_file(f.src("unit.o")).unwrap();
        }
    }
    f.assert_clean();
}

#[test]
fn a_spliced_paste_cannot_hide_a_conditional_header_lookup() {
    let Some(f) = Fixture::new("spliced-paste") else {
        return;
    };
    for newline in ["\n", "\r\n"] {
        fs::write(
            f.src("unit.c"),
            format!(
                "#define CAT(a,b) a #\\{newline}# b\n\
                 #if CAT(__has_,include)(\"opt.h\")\n\
                 int get(void) {{ return 1; }}\n\
                 #else\n\
                 int get(void) {{ return 0; }}\n\
                 #endif\n"
            ),
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(60));
        for value in [0, 1] {
            if value == 1 {
                fs::write(f.src("opt.h"), "").unwrap();
            }
            let text = ok(command(&f, false)
                .args(["-c", "unit.c", "-o", "unit.o"])
                .output()
                .unwrap());
            assert_eq!(f.runs(), [0, 1, 0], "{text}");
            f.run_with(&["unit.o"], "int get(void);", &format!("get() != {value}"));
        }
        fs::remove_file(f.src("opt.h")).unwrap();
    }
}

#[test]
fn pragma_once_rechecks_parent_symlinks_and_hard_links() {
    let Some(f) = Fixture::new("pragma-once") else {
        return;
    };
    for dir in ["a", "b"] {
        fs::create_dir(f.src(dir)).unwrap();
        fs::write(f.src(dir).join("h.h"), "#pragma once\n+1\n").unwrap();
    }
    fs::write(
        f.src("unit.c"),
        "int get(void) { return 0\n#include \"a/h.h\"\n#include \"b/h.h\"\n; }\n",
    )
    .unwrap();
    std::thread::sleep(Duration::from_millis(60));
    let check = |value, ir| {
        let text = ok(command(&f, false)
            .args(["-c", "unit.c", "-o", "unit.o"])
            .output()
            .unwrap());
        assert_eq!(f.runs(), [0, ir, 0], "{text}");
        f.run_with(&["unit.o"], "int get(void);", &format!("get() != {value}"));
    };
    check(2, 1);
    check(2, 0);
    fs::rename(f.src("b"), f.src("original")).unwrap();
    std::os::unix::fs::symlink("original", f.src("b")).unwrap();
    check(2, 1);
    fs::remove_file(f.src("b")).unwrap();
    std::os::unix::fs::symlink("a", f.src("b")).unwrap();
    check(1, 1);
    fs::remove_file(f.src("b")).unwrap();
    fs::create_dir(f.src("b")).unwrap();
    fs::hard_link(f.src("a/h.h"), f.src("b/h.h")).unwrap();
    check(1, 1);
}

#[test]
fn an_opaque_include_graph_requires_the_current_module_even_after_a_hit() {
    let Some(f) = Fixture::new("frontend-macros") else {
        return;
    };
    fs::write(
        f.src("unit.c"),
        r#"
#define GLUE(a,b) a ## b
#define HEADER "value.h"
#include HEADER
int get(void) { return GLUE(VAL,UE); }
"#,
    )
    .unwrap();
    for (number, hit) in [(7, false), (7, true), (9, false), (7, true)] {
        fs::write(f.src("value.h"), format!("#define VALUE {number}\n")).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let text = ok(command(&f, false)
            .args(["-c", "unit.c", "-o", "unit.o"])
            .output()
            .unwrap());
        assert!(text.contains("exact frontend IR"), "{text}");
        assert_eq!(text.contains("object from the cache"), hit, "{text}");
        assert_eq!(f.runs(), [0, 1, 0]);
        f.run_with(&["unit.o"], "int get(void);", &format!("get() != {number}"));
    }
}

#[test]
fn clocks_in_headers_and_macro_pastes_are_never_frozen() {
    let Some(f) = Fixture::new("frontend-clock") else {
        return;
    };
    fs::write(
        f.src("unit.c"),
        "#include \"clock.h\"\nconst char *get(void) { return CLOCK; }\n",
    )
    .unwrap();
    for clock in [
        "__DATE__ \" \" __TIME__",
        "PASTE(__DA,TE__) \" \" PASTE(__TI,ME__)",
    ] {
        fs::write(
            f.src("clock.h"),
            format!("#define PASTE(a,b) a ## b\n#define CLOCK {clock}\n"),
        )
        .unwrap();
        for (epoch, expected) in [
            ("0", "Jan  1 1970 00:00:00"),
            ("86401", "Jan  2 1970 00:00:01"),
        ] {
            let text = ok(command(&f, false)
                .env("SOURCE_DATE_EPOCH", epoch)
                .env("TZ", "UTC")
                .args(["-Werror", "-c", "unit.c", "-o", "unit.o"])
                .output()
                .unwrap());
            assert!(
                !text.contains("object from the cache") && !text.contains("warning:"),
                "{text}"
            );
            f.run_with(
                &["unit.o"],
                "#include <string.h>\nconst char *get(void);",
                &format!("strcmp(get(), \"{expected}\")"),
            );
        }
    }
}

#[test]
fn dependency_outputs_match_the_driver_on_misses_and_hits() {
    let Some(f) = Fixture::new("frontend-deps") else {
        return;
    };
    fs::write(f.src("ops.h"), "#define N 5\n").unwrap();
    fs::write(
        f.src("dep.c"),
        "#include \"ops.h\"\nint get(void) { return N; }\n",
    )
    .unwrap();
    for (mode, target) in [("-MMD", "-MT"), ("-MD", "-MQ")] {
        let args = [
            mode, "-MP", "-MF", "unit.d", target, "unit.o", "-c", "dep.c", "-o", "unit.o",
        ];
        let native = f.dir.join("tools/cc");
        ok(f.command(&native, &[])
            .arg("-O2")
            .args(args)
            .output()
            .unwrap());
        let expected = fs::read(f.src("unit.d")).unwrap();
        f.runs();
        std::thread::sleep(Duration::from_millis(60));
        for hit in [false, true] {
            fs::remove_file(f.src("unit.d")).unwrap();
            let text = ok(command(&f, false).args(args).output().unwrap());
            assert!(!text.contains("fallback"), "{text}");
            assert_eq!(text.contains("object from the cache"), hit, "{text}");
            assert_eq!(fs::read(f.src("unit.d")).unwrap(), expected);
            let [preprocess, ir, compiler] = f.runs();
            assert_eq!((preprocess, compiler), (0, 0), "{text}");
            assert_eq!(ir, usize::from(!hit || mode == "-MMD"), "{text}");
            assert!(f.payload("unit.o").is_some());
        }
    }
    f.assert_clean();
}

#[test]
fn user_only_dependencies_do_not_hide_system_header_edits() {
    let Some(f) = Fixture::new("frontend-user-deps") else {
        return;
    };
    fs::create_dir(f.src("system")).unwrap();
    fs::write(
        f.src("use.c"),
        "#include <hidden.h>\nint get(void) { return HIDDEN; }\n",
    )
    .unwrap();
    for (number, hit) in [(7, false), (7, true), (9, false), (7, true)] {
        fs::write(
            f.src("system/hidden.h"),
            format!("#define HIDDEN {number}\n"),
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let text = ok(command(&f, false)
            .args([
                "-isystem", "system", "-MMD", "-MT", "use.o", "-MF", "use.d", "-c", "use.c", "-o",
                "use.o",
            ])
            .output()
            .unwrap());
        assert!(text.contains("exact frontend IR"), "{text}");
        assert_eq!(text.contains("object from the cache"), hit, "{text}");
        assert_eq!(
            fs::read_to_string(f.src("use.d")).unwrap(),
            "use.o: use.c\n"
        );
        assert_eq!(f.runs(), [0, 1, 0]);
        f.run_with(&["use.o"], "int get(void);", &format!("get() != {number}"));
    }
}
