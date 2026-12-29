use super::*;

const HIT: &str = "cached plain link plan";
const MISS: &str = "resolved link plan";

fn fixture(name: &str) -> Fixture {
    let f = Fixture::new(name).unwrap();
    fs::write(f.src("main.c"), "int add(int,int); int main(void){return add(19,23);}").unwrap();
    fs::write(f.src("other.c"), "int add(int x,int y){return x-y+5;}").unwrap();
    let out = f.command("/usr/bin/cc", &[]).args(["-c", "main.c", "add.c", "other.c"]).output().unwrap();
    assert!(out.status.success(), "{}", said(&out));
    f
}

fn link(f: &Fixture, lang: &str, args: &[&str], vars: &[(&str, &str)]) -> String {
    let tool = if lang == "cc" { ("CC", "/usr/bin/cc") } else { ("CXX", "/usr/bin/c++") };
    let env = [&[tool][..], vars].concat();
    let out = standalone(f, lang, &[&["--forge-explain"], args].concat(), &env);
    assert!(out.status.success(), "{args:?}: {}", said(&out));
    said(&out)
}

fn identical(f: &Fixture, driver: &str, args: &[&str], output: &str) -> Output {
    let bytes = fs::read(f.src(output)).unwrap();
    fs::remove_file(f.src(output)).unwrap();
    let out = f.command(driver, &[]).args(args).output().unwrap();
    assert!(out.status.success(), "{}", said(&out));
    assert!(bytes == fs::read(f.src(output)).unwrap(), "{args:?} changed the image");
    out
}

#[test]
fn response_files_rebind_objects_archives_outputs_and_maps() {
    let f = fixture("plan");
    for (archive, object) in [("a.a", "add.o"), ("b.a", "other.o")] {
        assert!(f.command("/usr/bin/ar", &[]).args(["rcs", archive, object]).status().unwrap().success());
    }
    fs::write(f.src("one.rsp"), "main.o a.a -o one -Wl,-map,one.map").unwrap();
    let cold = link(&f, "cc", &["@one.rsp"], &[]);
    assert!(cold.contains(MISS) && !cold.contains(HIT), "{cold}");
    assert_eq!(run(&f, "one").1, Some(42));
    fs::rename(f.src("main.o"), f.src("new main.o")).unwrap();
    fs::remove_file(f.src("one.map")).unwrap();
    fs::write(f.src("two.rsp"), "\"new main.o\" b.a -o two -Wl,-map,two.map").unwrap();
    let args = ["@two.rsp"];
    let warm = link(&f, "cc", &args, &[]);
    assert!(warm.contains(HIT), "{warm}");
    assert_eq!(run(&f, "two").1, Some(1));
    let map = fs::read_to_string(f.src("two.map")).unwrap();
    assert!(map.contains("new main.o") && map.contains("other.o") && !f.src("one.map").exists(), "{map}");
    identical(&f, "/usr/bin/cc", &args, "two");
    let args = ["new main.o", "a.a", "-o", "cpp"];
    assert!(link(&f, "c++", &args, &[]).contains(MISS));
    assert!(link(&f, "c++", &args, &[]).contains(HIT));
    identical(&f, "/usr/bin/c++", &args, "cpp");
}

#[test]
fn changed_link_inputs_requery_the_driver_and_bad_plans_are_replaced() {
    let f = fixture("plan-key");
    let base = ["main.o", "add.o", "-o", "app"];
    let check = |extra: &[&str], env: &[(&str, &str)]| {
        let args = [&base[..], extra].concat();
        let cold = link(&f, "cc", &args, env);
        assert!(cold.contains(MISS) && !cold.contains(HIT), "{args:?} {cold}");
        let warm = link(&f, "cc", &args, env);
        assert!(warm.contains(HIT), "{args:?} {warm}");
    };
    check(&[], &[]);
    let plans: Vec<_> = f.stored().into_iter().filter(|p| p.components().any(|c| c.as_os_str() == "direct")).collect();
    assert_eq!(plans.len(), 1);
    let data = fs::read_to_string(&plans[0]).unwrap();
    fs::write(&plans[0], data.replace("-lSystem", "-lmissing")).unwrap();
    check(&[], &[]);
    fs::write(&plans[0], "truncated").unwrap();
    check(&[], &[]);
    fs::create_dir(f.src("lib")).unwrap();
    for extra in [
        &["-mmacosx-version-min=14.0"][..], &["-mmacosx-version-min=15.0"],
        &["-L.", "-Llib"], &["-Llib", "-L."], &["-F.", "-Flib"], &["-Flib", "-F."], &["-lz"], &["-lm"],
        &["-framework", "Foundation"], &["-framework", "CoreFoundation"],
        &["-Wl,-rpath,@loader_path"], &["-Wl,-rpath,@executable_path"],
    ] {
        check(extra, &[]);
    }
    // Same command, but a new candidate now shadows an SDK runtime.
    fs::write(f.src("lib/libobjc.a"), b"!<arch>\n").unwrap();
    check(&["-L.", "-Llib"], &[]);
    let sdk = Command::new("/usr/bin/xcrun").arg("--show-sdk-path").output().unwrap();
    assert!(sdk.status.success());
    check(&[], &[("SDKROOT", std::str::from_utf8(&sdk.stdout).unwrap().trim())]);
    check(&[], &[("LIBRARY_PATH", ".")]);
    let exports = ["-dynamiclib", "-Wl,-exported_symbols_list,exports"];
    for symbols in ["_add\n", "_add\n_main\n"] {
        fs::write(f.src("exports"), symbols).unwrap();
        check(&exports, &[]);
        identical(&f, "/usr/bin/cc", &[&base[..], &exports].concat(), "app");
    }
}

#[test]
fn wrappers_debug_and_unknown_options_keep_the_native_invocation() {
    let f = fixture("plan-opaque");
    let base = ["main.o", "add.o", "-o", "app"];
    assert!(link(&f, "cc", &base, &[]).contains(MISS));
    let wrapped = standalone(&f, "cc", &base, &[]);
    assert!(wrapped.status.success(), "{}", said(&wrapped));
    assert_eq!(f.all_runs(), ["other"]);
    for flag in ["-g", "-Wl,-no_adhoc_codesign", "-fprofile-instr-generate", "-fsanitize=address", "-Wl,-not_a_link_option"] {
        let args = [&["--forge-explain", flag], &base[..]].concat();
        let out = standalone(&f, "cc", &args, &[("CC", "/usr/bin/cc")]);
        let log = said(&out);
        assert!(log.contains("the compiler's command") && !log.contains("link plan"), "{log}");
        if flag == "-Wl,-not_a_link_option" {
            assert!(!out.status.success() && log.contains("-not_a_link_option"), "{log}");
        }
    }
    // A changed object that now defines main twice must still get
    // Clang's failure status and diagnostic, exactly once.
    fs::copy(f.src("main.o"), f.src("add.o")).unwrap();
    let native = f.command("/usr/bin/cc", &[]).args(base).output().unwrap();
    let out = standalone(&f, "cc", &base, &[("CC", "/usr/bin/cc")]);
    assert!(!out.status.success() && out.status == native.status);
    assert_eq!(said(&out), said(&native));
}

#[test]
fn explicit_sysroot_lld_keeps_the_image_and_diagnostics() {
    let f = fixture("plan-lld");
    let rustc = |arg| Command::new("rustc").arg(arg).output().unwrap().stdout;
    let host = String::from_utf8(rustc("-vV")).unwrap();
    let host = host.lines().find_map(|s| s.strip_prefix("host: ")).unwrap();
    let sysroot = String::from_utf8(rustc("--print=sysroot")).unwrap();
    let lld = Path::new(sysroot.trim()).join(format!("lib/rustlib/{host}/bin/rust-lld"));
    if !lld.is_file() { return; }
    let alias = f.src("ld64.lld");
    symlink(lld, &alias).unwrap();
    let select = format!("--ld-path={}", alias.display());
    let args = [select.as_str(), "main.o", "add.o", "-o", "app"];
    assert!(link(&f, "cc", &args, &[]).contains(MISS));
    let warm = link(&f, "cc", &args, &[]);
    assert!(warm.contains(HIT) && warm.contains("/rust-lld"), "{warm}");
    assert_eq!(run(&f, "app").1, Some(42));
    let out = standalone(&f, "cc", &args, &[("CC", "/usr/bin/cc")]);
    assert!(out.status.success(), "{}", said(&out));
    let native = identical(&f, "/usr/bin/cc", &args, "app");
    assert_eq!(said(&out), said(&native));
}

#[test]
fn source_links_rebind_the_private_objects() {
    let f = fixture("plan-sources");
    let args = ["-O2", "-std=c17", "main.c", "add.c", "-o", "app"];
    assert!(link(&f, "cc", &args, &[]).contains(MISS));
    assert_eq!(run(&f, "app").1, Some(42));
    fs::write(f.src("add.c"), "int add(int a, int b){return a+b+1;}").unwrap();
    let warm = link(&f, "cc", &args, &[]);
    assert!(warm.contains(HIT), "{warm}");
    assert_eq!(run(&f, "app").1, Some(43));
    f.assert_clean();
}

#[test]
fn plain_cold_links_execute_the_fresh_command_and_preserve_diagnostics() {
    let f = fixture("plan-first");
    fs::rename(f.src("main.o"), f.src("new main.o")).unwrap();
    let args = ["new main.o", "add.o", "-o", "fresh app", "-Wl,-dead_strip"];
    for (lang, compiler) in [("cc", "/usr/bin/cc"), ("c++", "/usr/bin/c++")] {
        let log = link(&f, lang, &args, &[]);
        assert!(
            log.contains(MISS) && log.contains("fresh plain link plan"),
            "{log}"
        );
        assert!(
            !log.contains(HIT) && !log.contains("the compiler's command"),
            "{log}"
        );
        assert_eq!(run(&f, "fresh app").1, Some(42));
        identical(&f, compiler, &args, "fresh app");
    }
    let missing = ["new main.o", "-o", "missing"];
    let native = f
        .command("/usr/bin/cc", &[])
        .args(missing)
        .output()
        .unwrap();
    let out = standalone(&f, "cc", &missing, &[("CC", "/usr/bin/cc")]);
    assert!(!out.status.success() && out.status == native.status);
    assert_eq!(said(&out), said(&native));
}
