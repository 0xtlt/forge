use super::*;

const BIG: &str = "_ZN6my_app3big17h0123456789abcdefE";
const SMALL: &str = "_ZN5other5small17h0123456789abcdefE";
const V0: &str = "_RNvCs1234_6my_app2v0";

/// A module with a big and a small function (legacy Rust names), one with a
/// v0 name and a read-only string.
fn module() -> forge::ir::Module {
    module_for(false)
}

fn module_for(ptr32: bool) -> forge::ir::Module {
    let mut body = String::new();
    for k in 0..40 {
        body.push_str(&format!("  m{k} = imul a{k}, b\n  a{} = iadd m{k}, b\n", k + 1));
    }
    let text = format!(
        "{}data @msg export rodata align 1 = \"hello forge size\\00\"\n\
         func @{BIG}(i64, i64) -> i64 export {{\nblock0(a0: i64, b: i64):\n{body}  return a40\n}}\n\
         func @{SMALL}(i64) -> i64 export {{\nblock0(x: i64):\n  return x\n}}\n\
         func @{V0}(i64) -> i64 export {{\nblock0(x: i64):\n  y = iadd x, x\n  return y\n}}\n",
        if ptr32 { "ptr32\n" } else { "" }
    );
    forge::ir::parse::parse_module(&text).unwrap()
}

fn object(triple: &str) -> Vec<u8> {
    let opts = forge::CompileOptions { triple: triple.into(), ..Default::default() };
    forge::compile_module(module_for(triple.starts_with("wasm32")), &opts).unwrap()
}

#[track_caller]
fn check_functions(r: &Report) {
    let names: Vec<&str> = r.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names.first(), Some(&"my_app::big"), "{names:?}\n{r:#?}");
    assert!(names.contains(&"other::small"), "{names:?}");
    assert!(names.contains(&"my_app::v0"), "{names:?}");
    let krate = |n: &str| r.crates.iter().find(|c| c.name == n).map(|c| (c.size, c.count));
    let big = r.functions.iter().find(|f| f.name == "my_app::big").unwrap().size;
    let v0 = r.functions.iter().find(|f| f.name == "my_app::v0").unwrap().size;
    assert_eq!(krate("my_app"), Some((big + v0, 2)));
    assert!(krate("other").is_some_and(|(s, _)| s > 0 && s < big));
    assert!(r.code_total() >= r.crates.iter().map(|c| c.size).sum::<u64>());
}

#[test]
fn elf64_objects() {
    for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let bin = parse(&object(triple)).unwrap();
        assert_eq!(bin.format, "ELF 64-bit LSB");
        assert_eq!(bin.arch, triple.split('-').next().unwrap());
        let r = Report::of("t.o", &bin);
        assert!(r.sections.iter().any(|s| s.name.starts_with(".text") && s.kind == "code"), "{:?}", r.sections);
        assert!(r.sections.iter().any(|s| s.name.starts_with(".rodata") && s.kind == "rodata"), "{:?}", r.sections);
        check_functions(&r);
    }
}

#[test]
fn macho_objects() {
    for (triple, arch) in [("aarch64-apple-darwin", "arm64"), ("x86_64-apple-darwin", "x86_64")] {
        let bin = parse(&object(triple)).unwrap();
        assert_eq!(bin.format, "Mach-O 64-bit object");
        assert_eq!(bin.arch, arch);
        let r = Report::of("t.o", &bin);
        assert!(r.sections.iter().any(|s| s.name.ends_with("__text") && s.kind == "code"), "{:?}", r.sections);
        check_functions(&r);
    }
}

#[test]
fn coff_objects() {
    let triple = forge::Triple::parse("x86_64-pc-windows-msvc").unwrap();
    let isa = forge_x86_64::isa(triple);
    let mut m = module();
    forge::optimize_module(&mut m, forge::OptLevel::O0);
    let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
    let obj = forge::codegen_object(&*isa, &m, &funcs);
    let bin = parse(&obj).unwrap();
    assert_eq!(bin.format, "COFF object");
    assert_eq!(bin.arch, "x86_64");
    let r = Report::of("t.obj", &bin);
    assert!(r.sections.iter().any(|s| s.name.starts_with(".text") && s.kind == "code"), "{:?}", r.sections);
    check_functions(&r);
}

#[test]
fn wasm_objects() {
    let bin = parse(&object("wasm32-unknown-unknown")).unwrap();
    assert_eq!(bin.format, "WebAssembly");
    let r = Report::of("t.o", &bin);
    assert!(r.sections.iter().any(|s| s.name == "code" && s.kind == "code"), "{:?}", r.sections);
    assert!(r.sections.iter().any(|s| s.name == "custom linking"), "{:?}", r.sections);
    // Sections and headers add up to the file.
    assert_eq!(r.section_total() + 8, r.file_size);
    check_functions(&r);
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn wasm_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    uleb(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// A linked module: one imported function, two bodies, names in a `name`
/// section, and a data segment.
#[test]
fn wasm_modules_with_a_name_section() {
    let mut m = b"\0asm\x01\0\0\0".to_vec();
    wasm_section(&mut m, 1, &[1, 0x60, 0, 0]);
    wasm_section(&mut m, 2, &[1, 3, b'e', b'n', b'v', 1, b'f', 0, 0]);
    wasm_section(&mut m, 3, &[2, 0, 0]);
    let big: Vec<u8> = [vec![0], vec![0x01; 30], vec![0x0b]].concat();
    let mut code = vec![2];
    uleb(&mut code, big.len() as u64);
    code.extend_from_slice(&big);
    code.extend_from_slice(&[2, 0, 0x0b]);
    wasm_section(&mut m, 10, &code);
    wasm_section(&mut m, 11, &[1, 0, 0x41, 0, 0x0b, 4, 1, 2, 3, 4]);
    let mut names = vec![4, b'n', b'a', b'm', b'e', 1];
    let mut sub = vec![3];
    for (i, n) in [(0u8, "env_f"), (1, BIG), (2, SMALL)] {
        sub.push(i);
        sub.push(n.len() as u8);
        sub.extend_from_slice(n.as_bytes());
    }
    uleb(&mut names, sub.len() as u64);
    names.extend_from_slice(&sub);
    wasm_section(&mut m, 0, &names);
    let bin = parse(&m).unwrap();
    let r = Report::of("t.wasm", &bin);
    let f: Vec<(&str, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect();
    assert_eq!(f, [("my_app::big", 33), ("other::small", 3)]);
    assert!(r.sections.iter().any(|s| s.name == "custom name" && s.kind == "debug"));
    assert!(r.sections.iter().any(|s| s.name == "data" && s.kind == "data"));
    assert_eq!(r.section_total() + 8, r.file_size);
}

fn put16(v: &mut [u8], o: usize, x: u16) {
    v[o..o + 2].copy_from_slice(&x.to_le_bytes());
}
fn put32(v: &mut [u8], o: usize, x: u32) {
    v[o..o + 4].copy_from_slice(&x.to_le_bytes());
}

/// A 32-bit ELF executable: `.text`, `.data`, `.bss`, a symbol table.
#[test]
fn elf32_files() {
    let shstr = b"\0.text\0.data\0.bss\0.symtab\0.strtab\0.shstrtab\0";
    let strtab = [b"\0".as_slice(), BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0counter\0"].concat();
    let text_off = 0x34;
    let text = vec![0x90u8; 0x60];
    let data_off = text_off + text.len();
    let data = vec![1u8; 0x10];
    let sym_off = data_off + data.len();
    let mut syms = vec![0u8; 16 * 4];
    let sym = |s: &mut [u8], i: usize, name: u32, value: u32, size: u32, info: u8, shndx: u16| {
        let o = i * 16;
        put32(s, o, name);
        put32(s, o + 4, value);
        put32(s, o + 8, size);
        s[o + 12] = info;
        put16(s, o + 14, shndx);
    };
    sym(&mut syms, 1, 1, 0x1000, 0x40, 0x12, 1);
    sym(&mut syms, 2, 1 + BIG.len() as u32 + 1, 0x1040, 0x20, 0x12, 1);
    sym(&mut syms, 3, (strtab.len() - 8) as u32, 0x2000, 4, 0x11, 2);
    let str_off = sym_off + syms.len();
    let shstr_off = str_off + strtab.len();
    let sh_off = (shstr_off + shstr.len() + 3) & !3;
    let mut f = vec![0u8; sh_off + 7 * 40];
    f[..4].copy_from_slice(b"\x7fELF");
    f[4] = 1;
    f[5] = 1;
    f[6] = 1;
    put16(&mut f, 16, 2);
    put16(&mut f, 18, 3);
    put32(&mut f, 0x20, sh_off as u32);
    put16(&mut f, 0x2e, 40);
    put16(&mut f, 0x30, 7);
    put16(&mut f, 0x32, 6);
    f[text_off..data_off].copy_from_slice(&text);
    f[data_off..sym_off].copy_from_slice(&data);
    f[sym_off..str_off].copy_from_slice(&syms);
    f[str_off..shstr_off].copy_from_slice(&strtab);
    f[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);
    let sh = |f: &mut [u8], i: usize, name: u32, ty: u32, flags: u32, off: usize, size: usize, link: u32, entsize: u32| {
        let o = sh_off + i * 40;
        put32(f, o, name);
        put32(f, o + 4, ty);
        put32(f, o + 8, flags);
        put32(f, o + 0x10, off as u32);
        put32(f, o + 0x14, size as u32);
        put32(f, o + 0x18, link);
        put32(f, o + 0x24, entsize);
    };
    sh(&mut f, 1, 1, 1, 6, text_off, text.len(), 0, 0);
    sh(&mut f, 2, 7, 1, 3, data_off, data.len(), 0, 0);
    sh(&mut f, 3, 13, 8, 3, 0, 0x100, 0, 0);
    sh(&mut f, 4, 18, 2, 0, sym_off, syms.len(), 5, 16);
    sh(&mut f, 5, 26, 3, 0, str_off, strtab.len(), 0, 0);
    sh(&mut f, 6, 34, 3, 0, shstr_off, shstr.len(), 0, 0);
    let bin = parse(&f).unwrap();
    assert_eq!(bin.format, "ELF 32-bit LSB");
    assert_eq!(bin.arch, "x86");
    let r = Report::of("t", &bin);
    let s: Vec<(&str, u64, &str)> = r.sections.iter().map(|s| (s.name.as_str(), s.size, s.kind.as_str())).collect();
    assert_eq!(&s[..3], [(".text", 0x60, "code"), (".data", 0x10, "data"), (".bss", 0x100, "bss")]);
    let f: Vec<(&str, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect();
    // `counter` is data: not among the functions.
    assert_eq!(f, [("my_app::big", 0x40), ("other::small", 0x20)]);
}

/// A PE32+ image with a COFF symbol table (as MinGW leaves it), and the
/// same image without (MSVC's: symbols are in the PDB).
#[test]
fn pe_images() {
    let build = |with_symbols: bool| {
        let pe = 0x80;
        let opt = 240;
        let table = pe + 24 + opt;
        let mut f = vec![0u8; 0x400];
        f[..2].copy_from_slice(b"MZ");
        put32(&mut f, 0x3c, pe as u32);
        f[pe..pe + 4].copy_from_slice(b"PE\0\0");
        put16(&mut f, pe + 4, 0x8664);
        put16(&mut f, pe + 6, 3);
        put16(&mut f, pe + 20, opt as u16);
        put16(&mut f, pe + 24, 0x20b);
        for (i, (name, vsize, raw, flags)) in
            [(".text", 0x150u32, 0x200u32, 0x6000_0020u32), (".rdata", 0x40, 0x200, 0x4000_0040), (".bss", 0x80, 0, 0xc000_0080)].iter().enumerate()
        {
            let o = table + i * 40;
            f[o..o + name.len()].copy_from_slice(name.as_bytes());
            put32(&mut f, o + 8, *vsize);
            put32(&mut f, o + 16, *raw);
            put32(&mut f, o + 36, *flags);
        }
        if with_symbols {
            let symptr = 0x300;
            put32(&mut f, pe + 4 + 8, symptr as u32);
            put32(&mut f, pe + 4 + 12, 3);
            let strtab = symptr + 3 * 18;
            let names = [BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0"].concat();
            f.resize(strtab + 4 + names.len(), 0);
            put32(&mut f, strtab, (4 + names.len()) as u32);
            f[strtab + 4..].copy_from_slice(&names);
            for (i, (name_off, value, sec)) in [(4u32, 0x0u32, 1u16), (4 + BIG.len() as u32 + 1, 0x100, 1), (0, 0x10, 2)].iter().enumerate() {
                let o = symptr + i * 18;
                if *name_off == 0 {
                    f[o..o + 4].copy_from_slice(b"data");
                } else {
                    put32(&mut f, o + 4, *name_off);
                }
                put32(&mut f, o + 8, *value);
                put16(&mut f, o + 12, *sec);
                put16(&mut f, o + 14, 0x20);
                f[o + 16] = 2;
            }
        }
        f
    };
    let bin = parse(&build(true)).unwrap();
    assert_eq!((bin.format.as_str(), bin.arch.as_str()), ("PE32+", "x86_64"));
    let r = Report::of("t.exe", &bin);
    let s: Vec<(&str, u64, &str)> = r.sections.iter().map(|s| (s.name.as_str(), s.size, s.kind.as_str())).collect();
    assert_eq!(s, [(".text", 0x150, "code"), (".rdata", 0x40, "rodata"), (".bss", 0x80, "bss")]);
    let f: Vec<(&str, u64)> = r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect();
    assert_eq!(f, [("my_app::big", 0x100), ("other::small", 0x50)]);
    let bare = parse(&build(false)).unwrap();
    assert!(bare.symbols.is_empty());
    assert!(bare.note.as_deref().is_some_and(|n| n.contains("PDB")), "{:?}", bare.note);
}

/// This test executable: a real linked program, with std in it.
#[test]
fn the_running_executable() {
    let exe = std::env::current_exe().unwrap();
    let r = analyze(&exe).unwrap();
    assert!(r.code_total() > 100_000, "{r:#?}");
    let crates: Vec<&str> = r.crates.iter().map(|c| c.name.as_str()).collect();
    for c in ["std", "core", "forge"] {
        assert!(crates.contains(&c), "{c} not in {crates:?}");
    }
    assert!(r.functions.iter().any(|f| f.name.contains("size::tests::the_running_executable")), "{:?}", &r.functions[..20]);
    let text = render(&r, &View { sections: true, crates: true, functions: true, top: 5 });
    assert!(text.contains("Section") && text.contains("Crate") && text.contains("Function"), "{text}");
}

#[test]
fn garbage_is_refused() {
    assert!(parse(b"hello world, not a binary").is_err());
    assert!(parse(b"\x7fELF\x02\x01").is_err());
    let mut wasm = b"\0asm\x01\0\0\0".to_vec();
    wasm.extend_from_slice(&[10, 50, 1]);
    assert!(parse(&wasm).is_err());
}

fn report(sections: &[(&str, u64)], funcs: &[(&str, &str, u64)]) -> Report {
    let mut r = Report {
        file: "x".into(),
        file_size: sections.iter().map(|s| s.1).sum(),
        sections: sections.iter().map(|(n, s)| Entry { name: n.to_string(), size: *s, kind: "code".into(), count: 0 }).collect(),
        functions: funcs.iter().map(|(n, c, s)| Function { name: n.to_string(), krate: c.to_string(), size: *s, count: 1 }).collect(),
        ..Report::default()
    };
    let mut crates: BTreeMap<&str, u64> = BTreeMap::new();
    for (_, c, s) in funcs {
        *crates.entry(c).or_default() += s;
    }
    r.crates = crates.into_iter().map(|(n, s)| Entry { name: n.into(), size: s, kind: String::new(), count: 1 }).collect();
    r.crates.sort_by_key(|c| std::cmp::Reverse(c.size));
    r
}

#[test]
fn diffs_and_baselines() {
    let old = report(&[(".text", 100_000), (".rodata", 50_000)], &[("a::f", "a", 60_000), ("b::g", "b", 30_000), ("a::gone", "a", 1000)]);
    let new = report(&[(".text", 112_700), (".rodata", 50_000), (".tbss", 64)], &[("a::f", "a", 72_000), ("b::g", "b", 30_700), ("c::new", "c", 10)]);
    // A saved baseline reads back as it was.
    let saved = serde_json::to_string(&old.to_json(0)).unwrap();
    let back = Report::from_json(&serde_json::from_str(&saved).unwrap()).unwrap();
    assert_eq!(back, old);
    let d = diff(&back, &new);
    let row = |l: &[Delta]| l.iter().map(|d| (d.name.clone(), d.change())).collect::<Vec<_>>();
    assert_eq!(row(&d.sections), [(".text".to_string(), 12_700), (".tbss".to_string(), 64)]);
    assert_eq!(row(&d.crates), [("a".to_string(), 11_000), ("b".to_string(), 700), ("c".to_string(), 10)]);
    assert_eq!(row(&d.functions), [("a::f".to_string(), 12_000), ("a::gone".to_string(), -1000), ("b::g".to_string(), 700), ("c::new".to_string(), 10)]);
    assert_eq!(d.file_size.change(), 12_764);
    let text = render_diff(&back, &new, &d, &View { sections: true, crates: true, functions: true, top: 3 });
    assert!(text.contains("+12.4 KiB"), "{text}");
    assert!(text.contains("+12.7%"), "{text}");
    assert!(text.contains("-1000 B") && text.contains("removed"), "{text}");
    assert!(text.contains("new"), "{text}");
    assert!(text.contains("(1 more)"), "{text}");
    let j = d.to_json(2);
    assert_eq!(j["functions"].as_array().unwrap().len(), 2);
    assert_eq!(j["sections"][0]["delta"], 12_700);
    // No change: said so.
    let same = diff(&old, &old);
    assert!(render_diff(&old, &old, &same, &View { sections: true, crates: true, functions: true, top: 3 }).contains("(no change)"));
}

#[test]
fn diff_and_baseline_through_the_command() {
    let dir = crate::store::test_dir("size-cmd");
    let a = dir.join("a.o");
    let b = dir.join("b.o");
    std::fs::write(&a, object("x86_64-unknown-linux-gnu")).unwrap();
    let mut m = module();
    let text = "func @_ZN5extra5added17h0123456789abcdefE(i64) -> i64 export {\nblock0(x: i64):\n  y = imul x, x\n  return y\n}\n";
    let extra = forge::ir::parse::parse_module(text).unwrap();
    m = forge::ir::parse::parse_module(&(forge::ir::print::module_to_string(&m) + &forge::ir::print::module_to_string(&extra))).unwrap();
    let opts = forge::CompileOptions { triple: "x86_64-unknown-linux-gnu".into(), ..Default::default() };
    std::fs::write(&b, forge::compile_module(m, &opts).unwrap()).unwrap();
    let base = dir.join("base.json");
    let s = |p: &std::path::Path| p.display().to_string();
    assert_eq!(cmd(&[s(&a), "--save-baseline".into(), s(&base), "--json".into()]), 0);
    let saved: Value = serde_json::from_slice(&std::fs::read(&base).unwrap()).unwrap();
    assert!(saved["functions"].as_array().unwrap().iter().any(|f| f["name"] == "my_app::big"));
    let old = load_baseline(&s(&base)).unwrap();
    let new = analyze(&b).unwrap();
    let d = diff(&old, &new);
    assert!(d.functions.iter().any(|f| f.name == "extra::added" && f.old == 0 && f.new > 0), "{d:?}");
    assert!(d.crates.iter().any(|c| c.name == "extra"), "{d:?}");
    // The other binary as the baseline gives the same answer.
    let d2 = diff(&load_baseline(&s(&a)).unwrap(), &new);
    assert_eq!(d2.functions, d.functions);
    assert_eq!(cmd(&[s(&b), "--diff".into(), s(&base)]), 0);
    assert_eq!(cmd(&[s(&b), "--crates".into(), "--filter".into(), "my_app".into()]), 0);
    assert_eq!(cmd(&[s(&dir.join("missing"))]), 1);
    assert_eq!(cmd(&["--bogus".into()]), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn options() {
    let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let o = parse_opts(&a("app --release --bin=x --target wasm32-unknown-unknown --crates -n 5 --filter serde --diff b.json --save-baseline n.json --json")).unwrap();
    assert_eq!(o.path.as_deref(), Some("app"));
    assert!(o.release && o.crates && o.json && !o.sections);
    assert_eq!((o.bin.as_deref(), o.target.as_deref(), o.top), (Some("x"), Some("wasm32-unknown-unknown"), 5));
    assert_eq!((o.filter.as_deref(), o.diff.as_deref(), o.save_baseline.as_deref()), (Some("serde"), Some("b.json"), Some("n.json")));
    assert_eq!(parse_opts(&a("")).unwrap().top, 20);
    assert!(parse_opts(&a("-n x")).is_err());
    assert!(parse_opts(&a("a b")).is_err());
}

#[test]
fn filters_and_sizes() {
    let r = report(&[(".text", 1000)], &[("serde::a", "serde", 300), ("my::serde_glue", "my", 200), ("x::y", "x", 100)]).filtered("serde");
    assert_eq!(r.functions.len(), 2);
    let c: Vec<(&str, u64)> = r.crates.iter().map(|c| (c.name.as_str(), c.size)).collect();
    assert_eq!(c, [("serde", 300), ("my", 200)]);
    assert_eq!(human(512), "512 B");
    assert_eq!(human(1536), "1.5 KiB");
    assert_eq!(human(3 * 1024 * 1024), "3.0 MiB");
    assert_eq!(signed_human(-49_357), "-48.2 KiB");
    assert_eq!(signed_human(0), "0 B");
    let msgs = r#"{"reason":"compiler-artifact","target":{"kind":["lib"],"name":"l"},"executable":null}
{"reason":"compiler-artifact","target":{"kind":["bin"],"name":"app"},"executable":"/t/debug/app"}
{"reason":"build-finished","success":true}"#;
    assert_eq!(built_executables(msgs), [("app".to_string(), PathBuf::from("/t/debug/app"))]);
}
