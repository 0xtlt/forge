use super::*;

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| s.to_string()).collect()
}

fn read(args: &[&str], darwin: bool) -> Result<Options, String> {
    Options::read(&strings(args), darwin)
}

/// An empty directory that goes with the test.
fn dir() -> crate::private_tmp::PrivateDir {
    crate::private_tmp::PrivateDir::new("lto-test").unwrap()
}

#[test]
fn commands_are_read_from_clang_and_from_gcc() {
    let clang = r#" "/usr/bin/ld" "-o" "a b" "x\"\\\$y.o" "" "-lc""#;
    assert_eq!(words(clang).unwrap(), ["/usr/bin/ld", "-o", "a b", "x\"\\$y.o", "", "-lc"]);
    let gcc = " /usr/libexec/collect2 -plugin x.so \"-plugin-opt=-pass-through=-lgcc\" -o m \"a b.o\" -lc";
    assert_eq!(words(gcc).unwrap(), ["/usr/libexec/collect2", "-plugin", "x.so", "-plugin-opt=-pass-through=-lgcc", "-o", "m", "a b.o", "-lc"]);
    assert_eq!(words(" \"never closed"), None);
}

#[test]
fn the_options_of_the_linkers_drivers_run_are_known() {
    let gcc = "-plugin /usr/lib/liblto_plugin.so -plugin-opt=/usr/lib/lto-wrapper -plugin-opt=-fresolution=/tmp/x.res \
        -plugin-opt=-pass-through=-lgcc --build-id --eh-frame-hdr --hash-style=gnu --as-needed -dynamic-linker /lib/ld-linux-aarch64.so.1 -X -EL \
        -maarch64linux --fix-cortex-a53-843419 -pie -z now -z relro -o m Scrt1.o crti.o -L. -L/usr/lib m.o -lx -lm -lgcc --push-state --as-needed \
        -lgcc_s --pop-state -lc crtn.o";
    let clang = "-z relro --hash-style=gnu --build-id --eh-frame-hdr -m elf_x86_64 -pie -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o m crt1.o -L/lib \
        a.o -rpath /x --rpath=/y -rpath-link=/z -O2 --start-group -lgcc -lc --end-group -Map=m.map --gc-sections --icf=all -znow --sysroot=/s";
    for line in [gcc, clang] {
        let args: Vec<&str> = line.split_whitespace().collect();
        let options = read(&args, false).unwrap();
        assert!(!options.exported && options.names.is_empty(), "{options:?}");
    }
    let apple = "-demangle -lto_library /x/libLTO.dylib -dynamic -arch arm64 -platform_version macos 27.2.0 27.2 -syslibroot /sdk -O2 -mllvm \
        -enable-linkonceodr-outlining -o m -L/usr/local/lib m.o -lz -rpath /a -framework CoreFoundation -dead_strip -lSystem libclang_rt.osx.a";
    let options = read(&apple.split_whitespace().collect::<Vec<_>>(), true).unwrap();
    assert_eq!((options.exported, options.names.len()), (false, 0));
}

#[test]
fn options_say_which_symbols_stay() {
    let names = |args: &[&str], darwin| read(args, darwin).unwrap().names;
    let args = ["-u", "a", "-ub", "--undefined=c", "--undefined", "d", "-e", "e", "--entry=f", "-init", "g", "-fini=h", "--require-defined=i"];
    assert_eq!(names(&args, false), strings(&["a", "b", "c", "d", "e", "f", "g", "h", "i"]));
    assert_eq!(names(&["-u", "_a", "-e", "_start_here", "-init", "_i"], true), strings(&["a", "start_here", "i"]));
    for args in [
        &["-shared"][..], &["--export-dynamic"], &["-export-dynamic"], &["-E"], &["--version-script=v"], &["--version-script", "v"], &["--dynamic-list", "l"],
        &["--export-dynamic-symbol=x"],
    ] {
        assert!(read(args, false).unwrap().exported, "{args:?}");
    }
    for args in [&["-dylib"][..], &["-bundle"], &["-export_dynamic"], &["-exported_symbols_list", "l"], &["-flat_namespace"]] {
        assert!(read(args, true).unwrap().exported, "{args:?}");
    }
    assert_eq!(read(&["--dependency-file=x.d"], false).unwrap().depfile, Some("x.d".into()));
    assert_eq!(read(&["--dependency-file", "x.d"], false).unwrap().depfile, Some("x.d".into()));
    assert_eq!(read(&["-map", "x.map"], true).unwrap().map, Some("x.map".into()));
}

/// What gives a symbol another meaning, or loads objects nothing needs, and
/// whatever is new to this step.
#[test]
fn other_options_end_the_attempt() {
    for args in [
        &["--wrap=malloc"][..], &["--wrap", "malloc"], &["-wrap", "malloc"], &["--whole-archive"], &["-r"], &["--relocatable"], &["-i"], &["-T", "x.ld"],
        &["--script=x.ld"], &["-Tx.ld"], &["--defsym=a=b"], &["-defsym", "a=b"], &["-z", "muldefs"], &["-zmuldefs"], &["--allow-multiple-definition"],
        &["--just-symbols=x"], &["--trace"], &["-t"], &["--retain-symbols-file=x"], &["--an-option-of-tomorrow"], &["--format=binary"], &["-b", "binary"],
        &["@/tmp/response"], &["-execute-only"], &["-Olimit"], &["--exclude-libs=ALL"], &["--exclude-libs", "ALL"], &["-exclude-libs", "libx.a"],
        &["--start-lib", "a.o", "--end-lib"], &["-start-lib"],
    ] {
        assert!(read(args, false).is_err(), "{args:?}");
    }
    for args in [
        &["-force_load", "libx.a"][..], &["-all_load"], &["-ObjC"], &["-r"], &["-alias", "_a", "_b"], &["-alias_list", "l"], &["-bundle_loader", "x"],
        &["-interposable"], &["-filelist", "l"], &["-hidden-lx"], &["-lazy_library", "x"], &["-lazy-lx"], &["-Olimit", "3"], &["-an_option_of_tomorrow"], &["-dependency_info", "x"],
    ] {
        assert!(read(args, true).is_err(), "{args:?}");
    }
    let why = read(&["--wrap=malloc"], false).unwrap_err();
    assert_eq!(why, "the linker's option `--wrap=malloc` is not one that link-time optimization knows");
}

/// LLVM bitcode, wherever the command has it: next to an option this step does
/// not know, or in a library the linker looks for.
#[test]
fn bitcode_is_found_in_the_files_of_a_command() {
    let dir = dir();
    let path = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
    let archive = |name: &str, member: &[u8]| {
        let header = format!("!<arch>\n{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", "m.o/", 0, 0, 0, 644, member.len());
        fs::write(path(name), [header.as_bytes(), member].concat()).unwrap();
        path(name)
    };
    let bitcode_member = [&b"BC\xc0\xde"[..], &[0; 20]].concat();
    let (llvm, native) = (archive("libllvm.a", &bitcode_member), archive("libnative.a", &forge_object("aarch64-unknown-linux-gnu")));
    fs::write(path("b.o"), &bitcode_member).unwrap();
    archive("libboth.a", &bitcode_member);
    fs::write(path("libboth.so"), "").unwrap();
    let (here, output) = (format!("-L{}", dir.path().display()), path("b.o"));
    let find = |args: &[&str]| bitcode(&[], &strings(args));
    let has = |name: &str| Some(format!("{name} has LLVM bitcode"));
    assert_eq!(find(&["--whole-archive", &native, &llvm]), has(&llvm));
    assert_eq!(bitcode(&strings(&[&native, &llvm]), &[]), has(&llvm));
    assert_eq!(find(&[&native, &output]), Some(format!("{output} is LLVM bitcode")));
    for args in [&["-lllvm"][..], &["-l", "llvm"], &["--library=llvm"], &["-l:libllvm.a"]] {
        assert_eq!(find(&[&[here.as_str()], args].concat()), has(&llvm), "{args:?}");
        assert_eq!(find(&[&["--library-path", dir.path().to_str().unwrap()], args].concat()), has(&llvm), "{args:?}");
        assert_eq!(find(args), None, "{args:?}");
    }
    // The shared library is what the linker takes, unless it is told not to.
    assert_eq!(find(&[&here, "-lboth", "-lnative", &native, "/no/such/file"]), None);
    assert_eq!(find(&["-static", &here, "-lboth"]), has(&path("libboth.a")));
    // What an earlier command left there.
    assert_eq!(find(&["-o", &output, &native]), None);
}

#[test]
fn scripts_that_name_libraries_are_no_obstacle() {
    let libc = "/* GNU ld script\n   Use the shared library */\nOUTPUT_FORMAT(elf64-littleaarch64)\nGROUP ( /lib/libc.so.6 /usr/lib/libc_nonshared.a  AS_NEEDED ( /lib/ld.so.1 ) )\n";
    for script in [libc, "INPUT(libx.so.1 -ly)", "/* never closed"] {
        assert_eq!(check_script("x", script), Ok(()), "{script}");
    }
    for script in ["SECTIONS { .text : { *(.text) } }", "INPUT(x.o) foo = 1;", "PROVIDE(a = b);", "{ global: a; local: *; };", "EXTERN(a)"] {
        assert_eq!(check_script("x.ld", script), Err("x.ld is a linker script".into()), "{script}");
    }
}

#[test]
fn files_are_known_by_what_they_hold() {
    let is = |bytes: &[u8]| match kind(bytes) {
        Kind::Object => "object",
        Kind::Archive => "archive",
        Kind::Bitcode(_) => "bitcode",
        Kind::Shared => "shared",
        Kind::Text(_) => "text",
        Kind::Other => "other",
    };
    for (bytes, expected) in [
        (&b"BC\xc0\xde\x35\x14"[..], "bitcode"), (b"\xde\xc0\x17\x0b\0\0", "bitcode"), (b"!<arch>\n", "archive"), (b"!<thin>\n", "archive"),
        (b"--- !tapi-tbd\n", "shared"), (b"{ \"main_library\": {} }", "shared"), (b"GROUP ( a )", "text"), (b"\0\x01", "other"), (b"\x7fELF", "other"),
        (b"\xca\xfe\xba\xbe\0\0\0\x02\xff", "other"),
    ] {
        assert_eq!(is(bytes), expected, "{bytes:?}");
    }
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "arm64-apple-macosx13.2.1"] {
        let object = forge_object(target);
        assert_eq!(is(&object), "object", "{target}");
        let version = macos_version(&object);
        assert_eq!(version, target.contains("macosx").then_some(13 << 16 | 2 << 8 | 1));
    }
    assert_eq!(macos_version(&forge_object("arm64-apple-ios17.0.0")), None);
}

fn forge_object(target: &str) -> Vec<u8> {
    let module = ir::parse::parse_module("func @f() -> i32 export {\nblock0:\n  v0 = iconst.i32 1\n  return v0\n}\n").unwrap();
    forge::compile_module(module, &options(target.into(), 2, ir::OptSize::None, FramePointers::MayOmit)).unwrap()
}

#[test]
fn lists_of_what_is_loaded_are_read() {
    let dir = dir();
    let file = |name: &str| {
        let path = dir.path().join(name);
        fs::write(&path, "x").unwrap();
        path.to_str().unwrap().to_string()
    };
    let (main, archive, odd) = (file("main.o"), file("libx.a"), file("lib(y).a"));
    let loaded = |path: &str, member: Option<&str>| Loaded { path: path.into(), member: member.map(str::to_string) };
    let expected = [loaded(&main, None), loaded(&archive, Some("a.o")), loaded(&odd, Some("b (1).o"))];
    let map = format!("# Path: m\n# Arch: arm64\n# Object files:\n[  0] linker synthesized\n[  1] {main}\n[  2] {archive}(a.o)\n[ 13] {odd}(b (1).o)\n# Sections:\n[ 1] x\n");
    assert_eq!(parse_map(&map).unwrap(), expected);
    assert_eq!(parse_map(&map.replace("(a.o)", "[arm64][3](a.o)")).unwrap(), expected);
    assert_eq!(parse_map(&map.replace(&format!("[  1] {main}"), "[  1] /no/such/file.o")), None);
    assert_eq!(parse_map("# Path: m\n"), None);
    // lld and gold, then GNU ld, which lists the archive as well.
    assert_eq!(parse_trace(&format!("{main}\n{archive}(a.o)\n{odd}(b (1).o)\n")).unwrap(), expected);
    let gnu = parse_trace(&format!("{main}\n{archive}\n({archive})a.o\n({odd})b (1).o\n")).unwrap();
    assert_eq!(gnu, [expected[0].clone(), loaded(&archive, None), expected[1].clone(), expected[2].clone()]);
    // mold lists the members it did not load as well.
    assert_eq!(parse_trace(&format!("trace: {main}\n")), None);
}

fn loaded_object(name: &str, constructors: bool) -> Object {
    let (path, member) = name.split_once('(').map_or((name, None), |(path, member)| (path, Some(member.trim_end_matches(')'))));
    let loaded = Loaded { path: path.into(), member: member.map(str::to_string) };
    let symbols = Symbols { constructors, strong: vec![format!("{name}:f")], ..Symbols::default() };
    Object { name: name.into(), loaded, argument: None, archive: None, bytes: Vec::new(), symbols, ours: true }
}

/// The second link has the objects of the first one, and the new one in the
/// place of those it stands for.
#[test]
fn the_second_link_loads_what_the_first_one_did() {
    let names = ["crt.o", "a.o", "libn.a(x.o)", "b.o", "libn.a(y.o)", "libf.a(f.o)"];
    let objects = |constructors: &[usize]| names.iter().enumerate().map(|(i, n)| loaded_object(n, constructors.contains(&i))).collect::<Vec<_>>();
    let list = |names: &[&str]| names.iter().map(|n| loaded_object(n, false).loaded).collect::<Vec<_>>();
    // (With an archive, as GNU ld lists it, and a shared library.)
    let before = list(&["crt.o", "a.o", "libn.a", "libn.a(x.o)", "b.o", "libn.a(y.o)", "libf.a", "libf.a(f.o)", "libc.so"]);
    let merged = [1, 3, 5];
    let check = |now: &[&str], constructors: &[usize]| check_loaded(&list(now), &before, &objects(constructors), &merged, &[("new.o".into(), merged.to_vec())]);
    let good = ["crt.o", "new.o", "libn.a", "libn.a(x.o)", "libn.a(y.o)", "libf.a", "libc.so", "libc.so"];
    assert_eq!(check(&good, &[]), Ok(()));
    let change = |from: &str, to: &[&'static str]| good.iter().flat_map(|n| if *n == from { to.to_vec() } else { vec![*n] }).collect::<Vec<_>>();
    for (now, why) in [
        (change("libn.a(y.o)", &[]), "the linker does not load libn.a(y.o) any more"),
        (change("new.o", &[]), "the linker does not load the optimized object any more"),
        (change("new.o", &["new.o", "new.o"]), "the linker loads the optimized object more than once"),
        (change("libc.so", &["b.o"]), "the linker still loads b.o"),
        (change("libc.so", &["libf.a(f.o)"]), "the linker still loads libf.a(f.o)"),
        (change("libc.so", &["libn.a(x.o)"]), "the linker still loads libn.a(x.o)"),
        (change("libc.so", &["libn.a(memcpy.o)"]), "the linker would also load libn.a(memcpy.o)"),
    ] {
        assert_eq!(check(&now, &[]), Err(why.into()));
    }
    let parts = [("one.o".into(), vec![1, 5]), ("two.o".into(), vec![3])];
    let split = |paths: &[&'static str]| check_loaded(&list(&change("new.o", paths)), &before, &objects(&[]), &merged, &parts);
    assert_eq!(split(&["one.o", "two.o"]), Ok(()));
    assert!(split(&["one.o", "one.o"]).is_err());
    assert!(split(&["two.o"]).is_err());
    assert!(split(&["one.o", "two.o", "two.o"]).is_err());
    // The constructors of the first object and those of the new one, in the
    // order of the first link or not.
    for constructors in [&[0, 1, 3][..], &[1, 2], &[1, 4], &[0, 5], &[0, 2, 4]] {
        assert_eq!(check(&good, constructors), Ok(()), "{constructors:?}");
    }
    assert_eq!(check(&good, &[2, 5]), Err("the constructors of libf.a(f.o) would run before those of libn.a(x.o)".into()));
    assert_eq!(check(&good, &[1, 2, 3]), Err("the constructors of b.o would run before those of libn.a(x.o)".into()));
    let other_order = ["crt.o", "new.o", "libn.a(y.o)", "libn.a(x.o)"];
    assert_eq!((check(&other_order, &[4]), check(&other_order, &[2, 4]).is_err()), (Ok(()), true));
    // The first weak definition of a native object counts. (That of the new one
    // is the same as theirs, or it would not be there.)
    let weak = |at: &[usize], now: &[&str]| {
        let mut objects = objects(&[]);
        at.iter().for_each(|&i| objects[i].symbols.weak.push("hook".into()));
        check_loaded(&list(now), &before, &objects, &merged, &[("new.o".into(), merged.to_vec())])
    };
    assert_eq!((weak(&[2, 4], &good), weak(&[2], &other_order), weak(&[2, 5], &good)), (Ok(()), Ok(()), Ok(())));
    assert_eq!(weak(&[2, 4], &other_order), Err("the linker would not take `hook` from libn.a(x.o) any more".into()));
}

#[test]
fn the_program_exports_what_it_did() {
    let objects = [loaded_object("a.o", false)];
    let exporting = |names: &[&str]| Dynamic { exports: strings(names), ..Dynamic::default() };
    let check = |now: &[&str], before: &[&str]| check_dynamic(&exporting(now), &exporting(before), &objects);
    assert_eq!(check(&["a.o:f", "stdout"], &["stdout", "a.o:f"]), Ok(()));
    // The copy of a variable of a shared library that nothing uses any more.
    assert_eq!(check(&["a.o:f"], &["a.o:f", "stdout", "_edata"]), Ok(()));
    assert_eq!(check(&["a.o:f", "hidden"], &["a.o:f"]), Err("the program would also export `hidden`".into()));
    assert_eq!(check(&["stdout"], &["a.o:f", "stdout"]), Err("the program would not export `a.o:f` any more".into()));

    let loading = |names: &[&str]| Dynamic { libraries: strings(names), ..Dynamic::default() };
    let check = |now: &[&str], before: &[&str]| check_dynamic(&loading(now), &loading(before), &objects);
    assert_eq!(check(&["libz.so.1", "libc.so.6"], &["libz.so.1", "libm.so.6", "libgcc_s.so.1", "libc.so.6"]), Ok(()));
    assert_eq!(check(&["/usr/lib/libSystem.B.dylib"], &["/usr/lib/libc++.1.dylib", "/usr/lib/libSystem.B.dylib"]), Ok(()));
    assert_eq!(check(&["libc.so.6"], &["libmine.so", "libc.so.6"]), Err("the program would not load libmine.so any more".into()));
}

#[test]
fn reports_round_trip() {
    let report = Report { merged: vec![0, 2], left: vec![(1, "it defines `memcpy`,\nwhich".into())], functions: 12, internalized: 9, debug: true };
    let read = Report::parse(&report.write(), 3).unwrap();
    assert_eq!(read, Report { left: vec![(1, "it defines `memcpy`, which".into())], ..report.clone() });
    for text in ["", "0 2\t12\t9", "0 x\t1\t1\t0\n", "0\t1\t1\t0\nno tab\n"] {
        assert_eq!(Report::parse(text, 3), None, "{text:?}");
    }
    assert_eq!(Report::parse(&report.write(), 2), None, "an object that is not there");
}

#[test]
fn dependency_files_keep_the_inputs_of_the_command() {
    let dir = dir();
    let file = dir.path().join("link.d");
    fs::write(&file, "out/app: \\\n  /t/forge-lto.o \\\n  libx.a\n\n/t/forge-lto.o:\n").unwrap();
    rewrite_dependencies(&file, b"/t/native: \\\n  a.o \\\n  libx.a\n\na.o:\n").unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "out/app: \\\n  a.o \\\n  libx.a\n\na.o:\n");
    assert!(rewrite_dependencies(&file, b"something else").is_err());
}

#[test]
fn keys_cover_what_the_object_depends_on() {
    let object = |target: &str, ours: bool| {
        let bytes = forge_object(target);
        let symbols = Symbols::read(&bytes).unwrap();
        Object { name: "x.o".into(), loaded: Loaded { path: "x.o".into(), member: None }, argument: Some(0), archive: None, bytes, symbols, ours }
    };
    let target = Target { triple: "aarch64-unknown-linux-gnu".into(), frames: Frames::MayOmit, unwind: true };
    let visible = |names: &[&str], exported| Visible { names: names.iter().map(|n| n.to_string()).collect(), exported, united: false };
    let with = |change: &dyn Fn(&mut Symbols)| {
        let mut object = object(&target.triple, true);
        change(&mut object.symbols);
        [object]
    };
    let one = || vec![object(&target.triple, true)];
    let key = |target: &Target, visible: &Visible, objects: &[Object]| {
        link_settings(target, visible).map(|settings| object_key(&settings, objects))
    };
    let keys = [
        key(&target, &visible(&["main"], false), &one()),
        key(&target, &visible(&["main", "f"], false), &one()),
        key(&target, &visible(&["main"], true), &one()),
        key(&Target { unwind: false, ..target.clone() }, &visible(&["main"], false), &one()),
        key(&Target { frames: Frames::Always, ..target.clone() }, &visible(&["main"], false), &one()),
        key(&target, &visible(&["main"], false), &with(&|s| s.used.push("g".into()))),
        key(&target, &visible(&["main"], false), &with(&|s| s.constructors = true)),
        key(&target, &visible(&["main"], false), &with(&|s| s.foreign = true)),
        key(&target, &visible(&["main"], false), &with(&|s| _ = s.sections.insert("set".into(), 4))),
        key(&target, &visible(&["main"], false), &with(&|s| _ = s.sections.insert("set".into(), 8))),
        key(&target, &visible(&["main"], false), &[]),
    ];
    let different: HashSet<&Option<String>> = keys.iter().collect();
    assert!(keys.iter().all(Option::is_some) && different.len() == keys.len(), "{keys:?}");
    assert_eq!(keys[0], key(&target, &visible(&["main"], false), &one()));
}

#[test]
fn hub_snapshots_isolate_products_targets_features_and_visibility() {
    use ir::body_cache::{BodyCacheOptions, FunctionCache};

    let dir = dir();
    let store = Store::new(dir.path());
    let target = Target { triple: "aarch64-unknown-linux-gnu".into(), frames: Frames::MayOmit, unwind: true };
    let host = forge_iface::Target::new(&target.triple, 64);
    let plan = HubLink {
        product: Path::new("one/app"), target: &host, exports: &BTreeSet::from(["run".into()]),
        index: None, required: false, sites: &[], bodies: &[], result: &std::cell::OnceCell::new(),
    };
    let visible = Visible { names: ["main".into(), "run".into()].into_iter().collect(), ..Visible::default() };
    let mut m = ir::parse::parse_module("func @run() -> i32 export {\nblock0:\n  v0 = iconst.i32 1\n  return v0\n}\n").unwrap();
    m.decls.whole_program = true;
    let other = m.declare_func("other", ir::Signature::default(), ir::Linkage::Import);
    let scope = |plan: &HubLink<'_>, target: &Target, visible: &Visible| {
        let settings = link_settings(target, visible).unwrap();
        BodyScope::new(&store, &settings, "stage/app", Some(*plan)).unwrap()
    };
    let path = |plan, target, visible| scope(plan, target, visible).path(&m, 2, ir::OptSize::None);
    let original = path(&plan, &target, &visible);
    // Even an untouched body that does not call the feature-specific
    // function must not restore a snapshot from another configuration.
    let lookup = |path, save| {
        let opts = BodyCacheOptions { min_funcs: 1, min_insts: 0, ..Default::default() };
        with_body_cache_opts(Some(path), opts, || {
            let cache = FunctionCache::open(&m, "bodies", || ()).unwrap();
            let id = ir::FuncId::new(0);
            let f = m.body(id).unwrap();
            let key = cache.key(id, f, &m.decls).unwrap();
            let hit = cache.restore_function(&key).is_some();
            if save {
                cache.record_function(&key, f);
                cache.publish();
            }
            hit
        })
        .0
    };
    assert!(!lookup(original.clone(), true));
    assert!(lookup(original.clone(), false));
    let mut feature = m.clone();
    feature.decls.funcs[other.index()].target_features = ir::TargetFeatures::new(vec!["crc".into()]);
    let cpu = forge_iface::Target { cpu: "neoverse-n1".into(), ..host.clone() };
    let exports = BTreeSet::from(["main".into()]);
    for changed in [
        path(&HubLink { product: Path::new("two/app"), ..plan }, &target, &visible),
        path(&HubLink { target: &cpu, ..plan }, &target, &visible),
        path(&HubLink { exports: &exports, ..plan }, &target, &visible),
        path(&HubLink { required: true, ..plan }, &target, &visible),
        path(&plan, &Target { triple: "x86_64-unknown-linux-gnu".into(), ..target.clone() }, &visible),
        path(&plan, &Target { frames: Frames::Always, ..target.clone() }, &visible),
        path(&plan, &Target { unwind: false, ..target.clone() }, &visible),
        path(&plan, &target, &Visible { names: ["main".into()].into_iter().collect(), ..Visible::default() }),
        path(&plan, &target, &Visible { names: visible.names.clone(), exported: true, united: false }),
        path(&plan, &target, &Visible { names: visible.names.clone(), exported: false, united: true }),
        scope(&plan, &target, &visible).path(&feature, 2, ir::OptSize::None),
        scope(&plan, &target, &visible).path(&m, 3, ir::OptSize::None),
        scope(&plan, &target, &visible).path(&m, 2, ir::OptSize::Size),
    ] {
        assert_ne!(original, changed);
        assert!(!lookup(changed, false));
    }
}

#[test]
fn component_hits_skip_codegen_and_repair_same_size_corruption() {
    let dir = dir();
    let store = Store::new(dir.path());
    let target = Target { triple: "aarch64-unknown-linux-gnu".into(), frames: Frames::MayOmit, unwind: false };
    let visible = Visible { exported: true, ..Visible::default() };
    let settings = link_settings(&target, &visible).unwrap();
    let cache = LinkCache { store: &store, settings: &settings, scratch: dir.path(), output: "app", plan: None };
    let unit = |name: &str, feature: bool, at| {
        let mut m = ir::parse::parse_module(&format!("func @{name}() -> i32 export {{\nblock0:\n  v0 = iconst.i32 {at}\n  return v0\n}}\n")).unwrap();
        if feature {
            m.decls.funcs[0].target_features = ir::TargetFeatures::new(vec!["crc".into()]);
        }
        let mut opts = options(target.triple.clone(), 2, ir::OptSize::None, FramePointers::MayOmit);
        opts.ir_payload = Some(c_payload::encode(&m, c_payload::SourceLang::C, 2, ir::OptSize::None).unwrap());
        let bytes = forge::compile_module_without_unwind_tables(m, &opts).unwrap();
        let symbols = Symbols::read(&bytes).unwrap();
        Object { bytes, symbols, argument: Some(at), ..loaded_object(name, false) }
    };
    let link = |feature, hits| {
        let objects = [unit("leaf", feature, 1), unit("other", false, 2)];
        let optimized = cache.partitions(&objects, &target, &visible).unwrap().unwrap();
        assert_eq!(optimized.hits, hits);
        fs::read(&optimized.replacements[0].0).unwrap()
    };
    let leaf = link(false, 0);
    assert_eq!(link(false, 2), leaf);
    // The feature changes only the payload, even when native bytes agree.
    link(true, 1);
    link(true, 2);
    let blob = store.blob_path(&crate::hash::hex_of(&leaf));
    fs::remove_file(&blob).unwrap();
    fs::write(&blob, vec![0; leaf.len()]).unwrap();
    assert_eq!(link(false, 1), leaf);
    assert_eq!(fs::read(blob).unwrap(), leaf);
    assert_eq!(link(false, 2), leaf);
}

#[test]
fn simultaneous_publications_leave_one_verified_manifest() {
    let dir = dir();
    let store = Store::new(dir.path());
    let key = crate::hash::hex_of(b"component");
    let bytes = forge_object("aarch64-unknown-linux-gnu");
    let sha = crate::hash::hex_of(&bytes);
    let record = serde_json::to_string(&(&key, &sha, [2, 0, 0, 0, 0, 0, 0])).unwrap();
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for name in ["first.o", "second.o"] {
            let path = dir.path().join(name);
            write_object(&path, &bytes).unwrap();
            let (store, key, record, barrier) = (&store, &key, &record, &barrier);
            let hashed = HashedBytes::new(bytes.clone());
            scope.spawn(move || {
                barrier.wait();
                save_hashed(store, key, &path, hashed, record, 1).unwrap();
            });
        }
    });
    let manifests: Vec<_> = store.manifests(&key).collect();
    assert_eq!(manifests.len(), 1);
    let (_, manifest) = &manifests[0];
    assert_eq!(store.read_replay(&manifest.stderr).unwrap(), record.as_bytes());
    assert_eq!(store.read_blob(&manifest.outputs[0].sha).unwrap(), bytes);
}
