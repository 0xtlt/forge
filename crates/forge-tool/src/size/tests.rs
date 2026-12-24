use super::*;

const BIG: &str = "_ZN6my_app3big17h0123456789abcdefE";
const SMALL: &str = "_ZN5other5small17h0123456789abcdefE";
const V0: &str = "_RNvCs1234_6my_app2v0";
const IFUNC: &str = "_ZN5other5ifunc17h0123456789abcdefE";
const COMPONENT: &[u8; 8] = b"\0asm\x0d\0\x01\0";

fn put16(v: &mut [u8], o: usize, x: u16) { v[o..o + 2].copy_from_slice(&x.to_le_bytes()); }
fn put32(v: &mut [u8], o: usize, x: u32) { v[o..o + 4].copy_from_slice(&x.to_le_bytes()); }
fn put64(v: &mut [u8], o: usize, x: u64) { v[o..o + 8].copy_from_slice(&x.to_le_bytes()); }
fn get16(v: &[u8], o: usize) -> u16 { u16::from_le_bytes(v[o..o + 2].try_into().unwrap()) }
fn get32(v: &[u8], o: usize) -> u32 { u32::from_le_bytes(v[o..o + 4].try_into().unwrap()) }
fn get64(v: &[u8], o: usize) -> u64 { u64::from_le_bytes(v[o..o + 8].try_into().unwrap()) }

fn module_for(ptr32: bool) -> forge::ir::Module {
    let body: String = (0..40).map(|k| format!("  m{k} = imul a{k}, b\n  a{} = iadd m{k}, b\n", k + 1)).collect();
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
    forge::compile_module(module_for(triple.starts_with("wasm32")), &forge::CompileOptions { triple: triple.into(), ..Default::default() }).unwrap()
}

fn coff_object() -> Vec<u8> {
    let isa = forge_x86_64::isa(forge::Triple::parse("x86_64-pc-windows-msvc").unwrap());
    let mut m = module_for(false);
    forge::optimize_module(&mut m, forge::OptLevel::O0);
    let (funcs, _) = forge::compile_functions(&*isa, &m, 1).unwrap();
    forge::codegen_object(&*isa, &m, &funcs)
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        out.push(if v == 0 { b } else { b | 0x80 });
        if v == 0 { return; }
    }
}

fn wasm_with(hdr: &[u8; 8], secs: &[(u8, &[u8])]) -> Vec<u8> {
    let mut out = hdr.to_vec();
    for &(id, p) in secs { out.push(id); uleb(&mut out, p.len() as u64); out.extend_from_slice(p); }
    out
}

fn named_module() -> Vec<u8> {
    let mut code = vec![2, 32, 0]; code.extend(std::iter::repeat_n(0x01u8, 30)); code.extend_from_slice(&[0x0b, 2, 0, 0x0b]);
    let mut sub = vec![3];
    for (i, n) in [(0u8, "env_f"), (1, BIG), (2, SMALL)] { sub.extend([i, n.len() as u8]); sub.extend_from_slice(n.as_bytes()); }
    let mut names = b"\x04name\x01".to_vec(); uleb(&mut names, sub.len() as u64); names.extend_from_slice(&sub);
    wasm_with(b"\0asm\x01\0\0\0", &[(1, &[1, 0x60, 0, 0]), (2, b"\x01\x03env\x01f\x00\x00"), (3, &[2, 0, 0]), (10, &code), (11, &[1, 0, 0x41, 0, 0x0b, 4, 1, 2, 3, 4]), (0, &names)])
}

fn unnamed_module(nops: usize) -> Vec<u8> {
    let mut code = vec![1]; uleb(&mut code, (nops + 2) as u64); code.push(0); code.extend(std::iter::repeat_n(0x01u8, nops)); code.push(0x0b);
    wasm_with(b"\0asm\x01\0\0\0", &[(1, &[1, 0x60, 0, 0]), (3, &[1, 0]), (10, &code)])
}

fn component() -> Vec<u8> {
    let (named, small, large) = (named_module(), unnamed_module(4), unnamed_module(200));
    let nested = wasm_with(COMPONENT, &[(7, &[0]), (1, &named)]);
    wasm_with(COMPONENT, &[
        (7, &[1, 0x40, 0, 1, 0]), (10, &[0]), (1, &named), (1, &small), (2, &[0]), (6, &[0]), (7, &[0]),
        (4, &nested), (1, &large), (8, &[0]), (11, &[0]), (0, b"\x0ecomponent-name\x00\x01c"), (0, b"\x09producers\x00"), (42, &[1, 2, 3]),
    ])
}

#[track_caller]
fn check_functions(r: &Report) {
    let names: Vec<&str> = r.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names.first(), Some(&"my_app::big"), "{names:?}");
    assert!(names.contains(&"other::small") && names.contains(&"my_app::v0"), "{names:?}");
    let krate = |n: &str| r.crates.iter().find(|c| c.name == n).map(|c| (c.size, c.count));
    let sz = |n: &str| r.functions.iter().find(|f| f.name == n).unwrap().size;
    assert_eq!(krate("my_app"), Some((sz("my_app::big") + sz("my_app::v0"), 2)));
    assert!(krate("other").is_some_and(|(s, _)| s > 0 && s < sz("my_app::big")));
    assert!(r.code_total() >= r.crates.iter().map(|c| c.size).sum::<u64>());
}

fn report(sections: &[(&str, u64)], funcs: &[(&str, &str, u64)]) -> Report {
    let mut crates: BTreeMap<&str, u64> = BTreeMap::new();
    for (_, c, s) in funcs { let e = crates.entry(c).or_default(); *e = e.saturating_add(*s); }
    let mut crates: Vec<_> = crates.into_iter().map(|(n, s)| Entry { name: n.into(), size: s, kind: String::new(), count: 1 }).collect();
    crates.sort_by_key(|c| std::cmp::Reverse(c.size));
    Report {
        file: "x".into(),
        file_size: sum_sizes(sections.iter().map(|s| s.1)),
        sections: sections.iter().map(|(n, s)| Entry { name: (*n).into(), size: *s, kind: "code".into(), count: 0 }).collect(),
        functions: funcs.iter().map(|(n, c, s)| Function { name: (*n).into(), krate: (*c).into(), size: *s, count: 1 }).collect(),
        crates,
        ..Report::default()
    }
}

#[test]
fn compiled_objects_across_formats() {
    for (bytes, fmt, arch, code_sec) in [
        (object("x86_64-unknown-linux-gnu"), "ELF 64-bit LSB", "x86_64", ".text"),
        (object("aarch64-unknown-linux-gnu"), "ELF 64-bit LSB", "aarch64", ".text"),
        (object("aarch64-apple-darwin"), "Mach-O 64-bit object", "arm64", "__text"),
        (object("x86_64-apple-darwin"), "Mach-O 64-bit object", "x86_64", "__text"),
        (coff_object(), "COFF object", "x86_64", ".text"),
        (object("wasm32-unknown-unknown"), "WebAssembly", "wasm32", "code"),
    ] {
        let bin = parse(&bytes).unwrap();
        assert_eq!((bin.format.as_str(), bin.arch.as_str()), (fmt, arch));
        let r = Report::of("t.o", &bin);
        assert!(r.sections.iter().any(|s| s.name.contains(code_sec) && s.kind == "code"));
        if fmt == "WebAssembly" { assert!(r.sections.iter().any(|s| s.name == "custom linking") && r.section_total() + 8 == r.file_size); }
        else if fmt.starts_with("ELF") { assert!(r.sections.iter().any(|s| s.name.starts_with(".rodata") && s.kind == "rodata")); }
        check_functions(&r);
    }
}

#[test]
fn macho_header_symbol_excluded_from_text() {
    let names = b"\0__mh_execute_header\0_first\0_second\0";
    let mut f = vec![0u8; 0x220];
    for (o, v) in [(0, 0xfeed_facf), (4, 0x0100_0007), (8, 3), (12, 2), (16, 2), (20, 176), (0x20, 0x19), (0x24, 152), (0x60, 1), (0x98, 0x200), (0xa8, 0x8000_0400), (0xb8, 2), (0xbc, 24), (0xc0, 0xd0), (0xc4, 3), (0xc8, 0x100), (0xcc, names.len() as u32)] { put32(&mut f, o, v); }
    for (o, v) in [(0x38, 0x1000), (0x40, 0x100), (0x50, 0x120), (0x88, 0x1000), (0x90, 0x20)] { put64(&mut f, o, v); }
    f[0x28..0x2e].copy_from_slice(b"__TEXT"); f[0x68..0x6e].copy_from_slice(b"__text"); f[0x78..0x7e].copy_from_slice(b"__TEXT");
    for (i, (strx, val)) in [(1u32, 0u64), (21, 0x1000), (28, 0x1010)].into_iter().enumerate() {
        let o = 0xd0 + i * 16; put32(&mut f, o, strx); f[o + 4] = 0x0f; f[o + 5] = 1; put64(&mut f, o + 8, val);
    }
    f[0x100..0x100 + names.len()].copy_from_slice(names);
    assert_eq!(parse(&f).unwrap().symbols.into_iter().map(|s| (s.name, s.size)).collect::<Vec<_>>(), [("_first".into(), 0x10), ("_second".into(), 0x10)]);
}

#[test]
fn wasm_modules_and_components() {
    let (named, small, large) = (named_module(), unnamed_module(4), unnamed_module(200));
    let r = Report::of("t.wasm", &parse(&named).unwrap());
    assert_eq!(r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect::<Vec<_>>(), [("my_app::big", 32), ("other::small", 2)]);
    assert!(r.sections.iter().any(|s| s.name == "custom name" && s.kind == "debug") && r.section_total() + 8 == r.file_size);

    let data = [3, 0, 0x41, 0x0b, 0x0b, 2, 0x0b, 0x0b, 1, 1, 0x0b, 2, 0, 0x41, 0x8b, 0x16, 0x0b, 1, 0x0b];
    let dbin = parse(&wasm_with(b"\0asm\x01\0\0\0", &[(11, &data)])).unwrap();
    assert_eq!((dbin.sections.len(), dbin.sections[0].name.as_str(), dbin.sections[0].size), (1, "data", 2 + data.len() as u64));

    let c = component();
    let bin = parse(&c).unwrap();
    assert_eq!((bin.format.as_str(), bin.arch.as_str(), bin.note.as_deref()), ("WebAssembly component", "wasm32", Some("no `name` section in 2 of 4 core modules: their functions are numbered")));
    let r = Report::of("t.wasm", &bin);
    assert_eq!(r.functions.iter().map(|f| (f.name.as_str(), f.size, f.count)).collect::<Vec<_>>(), [("module[3].func[0]", 202, 1), ("my_app::big", 64, 2), ("module[1].func[0]", 6, 1), ("other::small", 4, 2)]);
    let sec = |n: &str| { let m: Vec<_> = r.sections.iter().filter(|s| s.name == n).collect(); assert_eq!(m.len(), 1, "`{n}`"); (m[0].size, m[0].kind.as_str()) };
    let of = |m: &[u8], n: &str| parse(m).unwrap().sections.iter().find(|s| s.name == n).unwrap().size;
    let wrap = |n: usize| { let mut b = Vec::new(); uleb(&mut b, n as u64); 1 + b.len() as u64 + 8 };
    let code_sz = 2 * of(&named, "code") + of(&small, "code") + of(&large, "code");
    assert_eq!((r.code_total(), r.section_total() + 8), (code_sz, r.file_size));
    for (name, expect) in [
        ("code", (code_sz, "code")), ("data", (2 * of(&named, "data"), "data")), ("custom name", (2 * of(&named, "custom name"), "debug")),
        ("component type", (13, "other")), ("component import", (3, "other")), ("component core instance", (3, "other")),
        ("component alias", (3, "other")), ("component canon", (3, "other")), ("component export", (3, "other")),
        ("component custom component-name", (20, "debug")), ("component custom producers", (13, "other")), ("component section 42", (5, "other")),
        ("core module header", (2 * wrap(named.len()) + wrap(small.len()) + wrap(large.len()), "other")),
        ("component header", (wrap(8 + 3 + 1 + 2 + named.len()), "other")),
    ] { assert_eq!(sec(name), expect, "{name}"); }
    let text = render(&r, &View { sections: true, crates: true, functions: true, top: 5 });
    assert!(text.starts_with(&format!("t.wasm: WebAssembly component wasm32, {}", human(c.len() as u64))) && text.contains("my_app::big"));
    assert_eq!(parse(&wasm_with(COMPONENT, &[(1, &named)])).unwrap().note, None);
    for empty in [wasm_with(COMPONENT, &[(7, &[0])]), COMPONENT.to_vec()] {
        let b = parse(&empty).unwrap();
        assert_eq!((b.note.as_deref(), b.sections.iter().map(|s| s.size).sum::<u64>() + 8), (Some("no core module in the component"), empty.len() as u64));
    }
}

#[test]
fn malformed_wasm_components_are_refused() {
    let whole = component();
    let (mut ends, mut at) = (vec![8], 8);
    while at < whole.len() {
        let (mut len, mut sh, mut p) = (0usize, 0, at + 1);
        loop { let b = whole[p]; p += 1; len |= ((b & 0x7f) as usize) << sh; sh += 7; if b & 0x80 == 0 { break; } }
        at = p + len; ends.push(at);
    }
    for cut in 0..whole.len() { assert_eq!(crate::fuzz::no_panic("size::binfmt::parse", &whole[..cut], || parse(&whole[..cut])).is_ok(), ends.contains(&cut), "cut {cut}"); }
    let (err, m) = (|b: &[u8]| parse(b).unwrap_err(), named_module());
    assert_eq!(err(&wasm_with(COMPONENT, &[(1, &m[..m.len() - 3])])), "wasm: truncated (core module 0 of the component)");
    for inner in [&b""[..], b"\0asm", b"\x7fELF\x02\x01\x01\0", COMPONENT] { assert_eq!(err(&wasm_with(COMPONENT, &[(1, &m), (1, inner)])), "wasm: core module 1 of the component has no module header"); }
    for inner in [&b""[..], b"\0asm\x01\0\0\0"] { assert_eq!(err(&wasm_with(COMPONENT, &[(4, inner)])), "wasm: a nested component has no component header"); }
    let nest = |levels: usize| (0..levels).fold(wasm_with(COMPONENT, &[(1, &unnamed_module(1))]), |c, _| wasm_with(COMPONENT, &[(4, &c)]));
    assert_eq!(parse(&nest(64)).unwrap().symbols.len(), 1);
    assert_eq!(err(&nest(65)), "wasm: more than 64 components nested in one another");
    assert!(crate::fuzz::no_panic("size::binfmt::parse", &nest(3000), || parse(&nest(3000))).is_err());
    let bad_cust = wasm_with(COMPONENT, &[(0, &[9, b'x'])]);
    let bad_leb = [COMPONENT.as_slice(), &[1, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]].concat();
    for (raw, expect) in [
        (&b"\0asm\x0c\0\x01\0"[..], "wasm: unsupported version 0xc of layer 1 (a component is version 0xd of layer 1)"),
        (&b"\0asm\x0d\0\x02\0"[..], "wasm: unsupported version 0xd of layer 2 (a component is version 0xd of layer 1)"),
        (&b"\0asm\x0d\0\x01"[..], "wasm: truncated header"), (&bad_cust[..], "wasm: truncated"), (&bad_leb[..], "wasm: bad LEB128"),
    ] { assert_eq!(err(raw), expect); }
}

#[test]
fn elf32_pe_and_bigobj() {
    // 32-bit ELF: unsized alias dedup, data sym excluded, STT_GNU_IFUNC included.
    let shstr = b"\0.text\0.data\0.bss\0.symtab\0.strtab\0.shstrtab\0";
    let strtab = [b"\0".as_slice(), BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0", V0.as_bytes(), b"\0", IFUNC.as_bytes(), b"\0counter\0"].concat();
    let (text_off, data_off, sym_off) = (0x34usize, 0x9c, 0xac);
    let (str_off, shstr_off) = (sym_off + 96, sym_off + 96 + strtab.len());
    let sh_off = (shstr_off + shstr.len() + 3) & !3;
    let mut f = vec![0u8; sh_off + 7 * 40];
    f[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
    for (o, v) in [(16, 2), (18, 3), (0x2e, 40), (0x30, 7), (0x32, 6)] { put16(&mut f, o, v); }
    put32(&mut f, 0x20, sh_off as u32); f[text_off..data_off].fill(0x90); f[data_off..sym_off].fill(1);
    let small = BIG.len() as u32 + 2;
    for (i, n, v, sz, info, sh) in [(1, 1u32, 0x1000u32, 0x40u32, 0x12u8, 1u16), (2, small + SMALL.len() as u32 + 1, 0x1040, 0, 0x12, 1), (3, small, 0x1040, 0x20, 0x12, 1), (4, (strtab.len() - 8) as u32, 0x2000, 4, 0x11, 2), (5, small + SMALL.len() as u32 + V0.len() as u32 + 2, 0x1060, 8, 0x1a, 1)] {
        let o = sym_off + i * 16; put32(&mut f, o, n); put32(&mut f, o + 4, v); put32(&mut f, o + 8, sz); f[o + 12] = info; put16(&mut f, o + 14, sh);
    }
    f[str_off..shstr_off].copy_from_slice(&strtab); f[shstr_off..shstr_off + shstr.len()].copy_from_slice(shstr);
    for (i, n, ty, fl, off, sz, lk, es) in [(1, 1, 1, 6, text_off, 0x68, 0, 0), (2, 7, 1, 3, data_off, 0x10, 0, 0), (3, 13, 8, 3, 0, 0x100, 0, 0), (4, 18, 2, 0, sym_off, 96, 5, 16), (5, 26, 3, 0, str_off, strtab.len(), 0, 0), (6, 34, 3, 0, shstr_off, shstr.len(), 0, 0)] {
        let o = sh_off + i * 40; put32(&mut f, o, n); put32(&mut f, o + 4, ty); put32(&mut f, o + 8, fl); put32(&mut f, o + 0x10, off as u32); put32(&mut f, o + 0x14, sz as u32); put32(&mut f, o + 0x18, lk); put32(&mut f, o + 0x24, es);
    }
    let bin = parse(&f).unwrap();
    let r = Report::of("t", &bin);
    assert_eq!((bin.format.as_str(), bin.arch.as_str()), ("ELF 32-bit LSB", "x86"));
    assert_eq!(r.sections[..3].iter().map(|s| (s.name.as_str(), s.size, s.kind.as_str())).collect::<Vec<_>>(), [(".text", 0x68, "code"), (".data", 0x10, "data"), (".bss", 0x100, "bss")]);
    assert_eq!(r.functions.iter().map(|f| (f.name.as_str(), f.size)).collect::<Vec<_>>(), [("my_app::big", 0x40), ("other::small", 0x20), ("other::ifunc", 8)]);

    // PE32+ with and without COFF symbols.
    let pe_img = |with_syms: bool| {
        let mut f = vec![0u8; 0x400];
        f[..2].copy_from_slice(b"MZ"); put32(&mut f, 0x3c, 0x80); f[0x80..0x84].copy_from_slice(b"PE\0\0");
        for (o, v) in [(0x84, 0x8664), (0x86, 3), (0x94, 240), (0x98, 0x20b)] { put16(&mut f, o, v); }
        for (i, (n, vs, raw, fl)) in [(".text", 0x150u32, 0x200u32, 0x6000_0020u32), (".rdata", 0x40, 0x200, 0x4000_0040), (".bss", 0x80, 0, 0xc000_0080)].into_iter().enumerate() {
            let o = 0x188 + i * 40; f[o..o + n.len()].copy_from_slice(n.as_bytes()); put32(&mut f, o + 8, vs); put32(&mut f, o + 16, raw); put32(&mut f, o + 36, fl);
        }
        if with_syms {
            put32(&mut f, 0x8c, 0x300); put32(&mut f, 0x90, 3);
            let names = [BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0"].concat();
            f.resize(0x33a + names.len(), 0); put32(&mut f, 0x336, (4 + names.len()) as u32); f[0x33a..].copy_from_slice(&names);
            for (i, (noff, val, sec)) in [(4u32, 0u32, 1u16), (4 + BIG.len() as u32 + 1, 0x100, 1), (0, 0x10, 2)].into_iter().enumerate() {
                let o = 0x300 + i * 18;
                if noff == 0 { f[o..o + 4].copy_from_slice(b"data"); } else { put32(&mut f, o + 4, noff); }
                put32(&mut f, o + 8, val); put16(&mut f, o + 12, sec); put16(&mut f, o + 14, 0x20); f[o + 16] = 2;
            }
        }
        f
    };
    assert_eq!(Report::of("t.exe", &parse(&pe_img(true)).unwrap()).functions.iter().map(|f| (f.name.as_str(), f.size)).collect::<Vec<_>>(), [("my_app::big", 0x100), ("other::small", 0x50)]);
    let bare = parse(&pe_img(false)).unwrap();
    assert!(bare.symbols.is_empty() && bare.note.as_deref().is_some_and(|n| n.contains("PDB")));

    // bigobj COFF + truncated symbol table rejection.
    let (symptr, names) = (136, b"a_very_long_function_name\0");
    let mut b = vec![0u8; symptr + 100];
    for (o, v) in [(2, 0xffff), (4, 2), (6, 0x8664)] { put16(&mut b, o, v); }
    b[12..28].copy_from_slice(&[0xc7, 0xa1, 0xba, 0xd1, 0xee, 0xba, 0xa9, 0x4b, 0xaf, 0x20, 0xfa, 0xf6, 0x6a, 0xa4, 0xdc, 0xb8]);
    for (o, v) in [(44, 2), (48, symptr as u32), (52, 5)] { put32(&mut b, o, v); }
    for (i, (n, raw, fl)) in [(".text", 0x40u32, 0x6050_0020u32), (".data", 0x10, 0xC030_0040)].into_iter().enumerate() {
        let o = 56 + i * 40; b[o..o + n.len()].copy_from_slice(n.as_bytes()); put32(&mut b, o + 16, raw); put32(&mut b, o + 36, fl);
    }
    b.extend_from_slice(&((4 + names.len()) as u32).to_le_bytes()); b.extend_from_slice(names);
    for (i, n, val, sec, cls, aux) in [(0, &b".text"[..], 0, 1, 3, 1), (2, &b"main"[..], 0, 1, 2, 0), (3, &b"a_very_long_function_name"[..], 0x10, 1, 2, 0), (4, &b"helper"[..], 0x20, 1, 3, 0)] {
        let o = symptr + i * 20;
        if n.len() > 8 { put32(&mut b, o + 4, 4); } else { b[o..o + n.len()].copy_from_slice(n); }
        put32(&mut b, o + 8, val); put32(&mut b, o + 12, sec); b[o + 18] = cls; b[o + 19] = aux;
    }
    assert_eq!(Report::of("t.obj", &parse(&b).unwrap()).functions.iter().map(|f| (f.name.as_str(), f.size)).collect::<Vec<_>>(), [("helper", 0x20), ("a_very_long_function_name", 0x10), ("main", 0x10)]);
    assert!(parse(&b[..symptr + 65]).is_err());
}

#[test]
#[cfg_attr(target_env = "msvc", ignore = "MSVC keeps function symbols in the PDB, which `forge size` does not read")]
fn the_running_executable() {
    let r = analyze(&std::env::current_exe().unwrap()).unwrap();
    assert!(r.code_total() > 100_000 && ["std", "core", "forge"].iter().all(|c| r.crates.iter().any(|e| e.name == *c)));
    assert!(r.functions.iter().any(|f| f.name.contains("size::tests::the_running_executable")));
    let text = render(&r, &View { sections: true, crates: true, functions: true, top: 5 });
    assert!(text.contains("Section") && text.contains("Crate") && text.contains("Function"));
}

#[test]
fn diffs_baselines_filtering_and_overflow() {
    let old = report(&[(".text", 100_000), (".rodata", 50_000)], &[("a::f", "a", 60_000), ("b::g", "b", 30_000), ("a::gone", "a", 1000)]);
    let new = report(&[(".text", 112_700), (".rodata", 50_000), (".tbss", 64)], &[("a::f", "a", 72_000), ("b::g", "b", 30_700), ("c::new", "c", 10)]);
    let back = Report::from_json(&serde_json::from_str(&serde_json::to_string(&old.to_json(0)).unwrap()).unwrap()).unwrap();
    assert_eq!(back, old);
    let d = diff(&back, &new);
    fn rows(l: &[Delta]) -> Vec<(&str, i128)> {
        l.iter().map(|d| (d.name.as_str(), d.change())).collect()
    }
    assert_eq!((rows(&d.sections), rows(&d.crates), d.file_size.change()), (vec![(".text", 12_700), (".tbss", 64)], vec![("a", 11_000), ("b", 700), ("c", 10)], 12_764));
    assert_eq!(rows(&d.functions), [("a::f", 12_000), ("a::gone", -1000), ("b::g", 700), ("c::new", 10)]);
    let view = View { sections: true, crates: true, functions: true, top: 3 };
    let text = render_diff(&back, &new, &d, &view);
    assert!(["+12.4 KiB", "+12.7%", "-1000 B", "removed", "new", "(1 more)"].iter().all(|s| text.contains(s)) && d.to_json(2)["functions"].as_array().unwrap().len() == 2);
    assert!(render_diff(&old, &old, &diff(&old, &old), &view).contains("(no change)"));

    let owned: Vec<_> = (0..50).map(|i| (format!("a::f{i}"), 100 + i)).collect();
    let refs: Vec<_> = owned.iter().map(|(n, s)| (n.as_str(), "a", *s)).collect();
    let mut big = report(&[(".text", 100_000)], &refs); sort_functions(&mut big.functions);
    let (saved, cut) = (Report::from_json(&big.to_baseline_json()).unwrap(), Report::from_json(&big.to_json(5)).unwrap());
    assert_eq!((saved.functions.len(), saved.functions_total, diff(&saved, &big).functions.is_empty()), (50, None, true));
    assert_eq!((cut.functions.len(), cut.functions_total, diff(&cut, &big).functions.is_empty()), (5, Some(50), true));
    let mut grown = big.clone(); grown.functions[0].size += 10;
    assert_eq!(rows(&diff(&cut, &grown).functions), [("a::f49", 10)]);

    let full = report(&[], &[("app::parse_big", "app", 50), ("app::parse_small", "app", 20), ("app::other", "app", 10)]);
    let base = Report::from_json(&full.to_json(1)).unwrap();
    let changes = |n: &Report, f: &str| diff(&base.clone().filtered(f, None), &n.clone().filtered(f, Some(&base)));
    for f in ["app", "parse", "other"] { assert!(changes(&full, f).crates.is_empty(), "{f}"); }
    let up = report(&[], &[("app::parse_big", "app", 53), ("app::parse_small", "app", 27), ("app::other", "app", 10)]);
    let partial = changes(&up, "parse");
    assert_eq!((changes(&up, "app").crates[0].old, changes(&up, "app").crates[0].new, partial.crates[0].old, partial.crates[0].new, partial.functions.len()), (80, 90, 50, 53, 1));

    let maxd = Delta { name: "x".into(), old: u64::MAX, new: 0 };
    assert_eq!((maxd.change(), signed_human(maxd.change()).starts_with('-')), (-i128::from(u64::MAX), true));
    assert!(Diff { file_size: maxd.clone(), sections: vec![maxd], crates: vec![], functions: vec![] }.to_json(0)["file_size"]["delta"].as_f64().unwrap() < -1e19);
    let sat = report(&[(".text", u64::MAX), (".text2", u64::MAX)], &[("a::f", "a", u64::MAX), ("a::g", "a", 1)]);
    assert_eq!((sat.section_total(), sat.code_total()), (u64::MAX, u64::MAX));
    let _ = render(&sat, &View { sections: true, crates: true, functions: true, top: 1 });
}

#[test]
fn cli_diff_and_baseline() {
    let dir = crate::store::test_dir("size-cmd");
    let (a, b, base) = (dir.join("a.o"), dir.join("b.o"), dir.join("base.json"));
    let s = |p: &Path| p.display().to_string();
    std::fs::write(&a, object("x86_64-unknown-linux-gnu")).unwrap();
    let extra = "func @_ZN5extra5added17h0123456789abcdefE(i64) -> i64 export {\nblock0(x: i64):\n  y = imul x, x\n  return y\n}\n";
    let merged = forge::ir::parse::parse_module(&(forge::ir::print::module_to_string(&module_for(false)) + extra)).unwrap();
    std::fs::write(&b, forge::compile_module(merged, &forge::CompileOptions { triple: "x86_64-unknown-linux-gnu".into(), ..Default::default() }).unwrap()).unwrap();
    assert_eq!(cmd_with_toolchain(None, &[s(&a), "--save-baseline".into(), s(&base), "--json".into()]), 0);
    let d = diff(&load_baseline(&s(&base)).unwrap(), &analyze(&b).unwrap());
    assert!(d.functions.iter().any(|f| f.name == "extra::added" && f.old == 0 && f.new > 0) && diff(&load_baseline(&s(&a)).unwrap(), &analyze(&b).unwrap()).functions == d.functions);
    assert_eq!((cmd_with_toolchain(None, &[s(&b), "--diff".into(), s(&base)]), cmd_with_toolchain(None, &[s(&b), "--crates".into(), "--filter".into(), "my_app".into()])), (0, 0));
    assert_eq!((cmd_with_toolchain(None, &[s(&dir.join("missing"))]), cmd_with_toolchain(None, &["--bogus".into()])), (1, 2));
    std::fs::write(&base, "{ not json").unwrap();
    assert_eq!(cmd_with_toolchain(None, &[s(&a), "--diff".into(), s(&base), "--save-baseline".into(), s(&base)]), 1);
    assert_eq!(std::fs::read_to_string(&base).unwrap(), "{ not json");
    std::fs::write(&base, serde_json::to_string(&Report { file: "old".into(), ..Report::default() }.to_baseline_json()).unwrap()).unwrap();
    assert_eq!(cmd_with_toolchain(None, &[s(&a), "--diff".into(), s(&base), "--save-baseline".into(), s(&base), "--json".into()]), 0);
    assert!(diff(&load_baseline(&s(&base)).unwrap(), &analyze(&a).unwrap()).functions.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn options_filters_and_formatting() {
    let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let o = parse_opts_with(None, &a("app --release --bin=x --target wasm32-unknown-unknown --crates -n 5 --filter serde --diff b.json --save-baseline n.json --json")).unwrap();
    assert_eq!((o.path.as_deref(), o.release, o.crates, o.json, o.sections, o.top, o.bin.as_deref(), o.target.as_deref(), o.filter.as_deref(), o.diff.as_deref(), o.save_baseline.as_deref()), (Some("app"), true, true, true, false, 5, Some("x"), Some("wasm32-unknown-unknown"), Some("serde"), Some("b.json"), Some("n.json")));
    assert_eq!((parse_opts_with(None, &a("")).unwrap().top, parse_opts_with(None, &a("--top 7")).unwrap().top, parse_opts_with(None, &a("--top=0")).unwrap().top), (20, 7, 0));
    for (bad, msg) in [("-n x", "-n needs a number"), ("--top x", "--top needs a number"), ("--top=x", "--top needs a number"), ("--top", "--top needs a value"), ("-n", "-n needs a value"), ("a b", "unexpected argument b")] { assert_eq!(parse_opts_with(None, &a(bad)), Err(msg.into())); }
    for flag in ["--release=false", "-r=false", "--crates=false", "--sections=false", "--json=false"] { assert!(parse_opts_with(None, &[flag.into()]).is_err()); }
    let tc = parse_opts_with(None, &a("+nightly-2026-11-13 --release -p foo")).unwrap();
    let pre = parse_opts_with(Some("+nightly-2026-11-13"), &a("app --release")).unwrap();
    assert_eq!((tc.path.as_deref(), build_args(&tc)), (None, a("+nightly-2026-11-13 build --message-format=json-render-diagnostics --release -p=foo")));
    assert_eq!((pre.path.as_deref(), build_args(&pre), cmd_with_toolchain(Some("+nightly-2026-11-13"), &a("--help"))), (Some("app"), a("+nightly-2026-11-13 build --message-format=json-render-diagnostics --release"), 0));
    let r = report(&[(".text", 1000)], &[("serde::a", "serde", 300), ("my::serde_glue", "my", 200), ("x::y", "x", 100)]).filtered("serde", None);
    assert_eq!(r.crates.iter().map(|c| (c.name.as_str(), c.size)).collect::<Vec<_>>(), [("serde", 300), ("my", 200)]);
    for (n, s) in [(512, "512 B"), (1023, "1023 B"), (1024, "1.0 KiB"), (1536, "1.5 KiB"), (1024 * 1024 - 1024, "1023.0 KiB"), (1024 * 1024 - 1, "1.0 MiB"), (3 * 1024 * 1024, "3.0 MiB"), (1024 * 1024 * 1024 - 1, "1.0 GiB")] { assert_eq!(human(n), s); }
    assert_eq!((signed_human(-49_357), signed_human(0), signed_human(-(1024 * 1024 - 1))), ("-48.2 KiB".into(), "0 B".into(), "-1.0 MiB".into()));
    let msgs = "{\"reason\":\"compiler-artifact\",\"target\":{\"kind\":[\"lib\"],\"name\":\"l\"},\"executable\":null}\n{\"reason\":\"compiler-artifact\",\"target\":{\"kind\":[\"bin\"],\"name\":\"app\"},\"executable\":\"/t/debug/app\"}";
    assert_eq!(built_executables(msgs), [("app".to_string(), PathBuf::from("/t/debug/app"))]);
}

#[test]
fn malformed_binaries_and_huge_counts() {
    use crate::fuzz::no_panic;
    let mut pe = vec![0u8; 0x40]; pe[..2].copy_from_slice(b"MZ"); put32(&mut pe, 0x3c, u32::MAX);
    for input in [
        b"hello world".to_vec(), b"\x7fELF\x02\x01".to_vec(), b"\0asm\x01\0\0\0\x0a\x32\x01".to_vec(), pe,
        [&b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0"[..], &[0xffu8; 48][..]].concat(),
        [&0xfeed_facf_u32.to_le_bytes()[..], &[0xffu8; 28][..]].concat(),
        [&0xcafe_babe_u32.to_be_bytes()[..], &[0x7fu8, 0xff, 0xff, 0xff][..]].concat(),
        [&[0x64u8, 0x86, 0xff, 0xff][..], &[0xffu8; 16][..]].concat(),
        [&b"\0asm\x01\0\0\0\x00"[..], &[0xffu8; 10][..]].concat(),
        [&b"\0asm\x0d\0\x01\0\x01"[..], &[0xffu8; 10][..]].concat(),
    ] { assert!(no_panic("size::binfmt::parse", &input, || parse(&input)).is_err()); }
    fn assert_bad(base: &[u8], f: impl FnOnce(&mut [u8])) { let mut b = base.to_vec(); f(&mut b); assert!(parse(&b).is_err()); }

    let elf = object("x86_64-unknown-linux-gnu");
    let (shoff, shent, shnum, shstr) = (get64(&elf, 0x28) as usize, get16(&elf, 0x3a) as usize, get16(&elf, 0x3c) as usize, get16(&elf, 0x3e) as usize);
    let symtab = (0..shnum).find(|&i| get32(&elf, shoff + i * shent + 4) == 2).unwrap();
    let strtab = get32(&elf, shoff + symtab * shent + 0x28) as usize;
    assert_bad(&elf, |b| put64(b, 0x28, u64::MAX - 8));
    assert_bad(&elf, |b| put16(b, 0x3a, 0));
    assert_bad(&elf, |b| put64(b, shoff + symtab * shent + 0x18, u64::MAX - 4));
    let mut cut = elf.clone(); put64(&mut cut, shoff + shstr * shent + 0x20, 1); assert!(parse(&cut).unwrap().sections.iter().all(|s| s.name.is_empty()));
    let mut cut = elf.clone(); put64(&mut cut, shoff + strtab * shent + 0x20, 0); assert!(parse(&cut).unwrap().symbols.is_empty());

    let macho = object("aarch64-apple-darwin");
    let mut off = 32; while get32(&macho, off) != 2 { off += get32(&macho, off + 4) as usize; }
    assert_bad(&macho, |b| put32(b, 36, 72));
    assert_bad(&macho, |b| put32(b, 20, 16));
    assert_bad(&macho, |b| { put32(b, off + 8, u32::MAX); put32(b, off + 12, u32::MAX); });
    let mut cut = macho.clone(); put32(&mut cut, off + 20, 0); assert!(parse(&cut).unwrap().symbols.is_empty());
    let fat = |sz: u32| [0xcafe_babe_u32, 1, 0x0100_000c, 0, 28, sz, 0].into_iter().flat_map(u32::to_be_bytes).chain(macho.iter().copied()).collect::<Vec<_>>();
    assert_eq!(parse(&fat(macho.len() as u32)).unwrap().format, "Mach-O universal (64-bit slice)");
    assert!(parse(&fat(32 + get32(&macho, 20))).is_err() && parse(&fat(macho.len() as u32 + 1)).is_err());

    let coff = coff_object();
    let (symptr, nsyms) = (get32(&coff, 8) as usize, get32(&coff, 12) as usize);
    let mut cut = coff.clone(); put32(&mut cut, symptr + nsyms * 18, 4);
    assert!(Report::of("t.obj", &parse(&cut).unwrap()).functions.iter().all(|f| !f.name.contains("my_app")));
    assert_bad(&coff, |b| put32(b, 8, u32::MAX - 4));
    assert_bad(&coff, |b| put16(b, 16, u16::MAX));
}

#[test]
fn binaries_survive_adversarial_input() {
    use crate::fuzz::{adversarial, no_panic};
    let macho = object("aarch64-apple-darwin");
    let mut fat = vec![0u8; 4096];
    for (k, x) in [0xcafe_babe_u32, 1, 0x0100_000c, 0, 4096, macho.len() as u32, 12].into_iter().enumerate() { fat[4 * k..4 * k + 4].copy_from_slice(&x.to_be_bytes()); }
    fat.extend_from_slice(&macho);
    for (k, seed) in [object("x86_64-unknown-linux-gnu"), object("aarch64-unknown-linux-gnu"), object("x86_64-apple-darwin"), fat, macho, object("wasm32-unknown-unknown"), component(), coff_object()].iter().enumerate() {
        assert!(parse(seed).is_ok(), "seed {k}");
        for input in adversarial(seed, 1500, 0xb1f + k as u64) {
            if let Ok(bin) = no_panic("size::binfmt::parse", &input, || parse(&input)) { no_panic("size::Report::of", &input, || Report::of("fuzz", &bin)); }
        }
    }
}

#[test]
fn shn_xindex_symbols_keep_their_section() {
    let build = |symtab_name: &str, shndx: Option<(u32, u64)>| {
        let (nsec, sym_off, sh) = (0x10020usize, 0x240usize, 64usize);
        let shstr = [b"\0.text\0.shstrtab\0".as_slice(), symtab_name.as_bytes(), b"\0.strtab\0", symtab_name.as_bytes(), b"_shndx\0"].concat();
        let strtab = [b"\0".as_slice(), BIG.as_bytes(), b"\0", SMALL.as_bytes(), b"\0", V0.as_bytes(), b"\0"].concat();
        let (str_off, shndx_off) = (sym_off + 96, sym_off + 96 + strtab.len());
        let shstr_off = shndx_off + 16;
        let sh_off = (shstr_off + shstr.len() + 7) & !7;
        let mut f = vec![0u8; sh_off + (nsec + 1) * sh];
        f[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        for (o, v) in [(16, 1), (18, 62), (0x34, 64), (0x3a, 64), (0x3c, 0), (0x3e, 2)] { put16(&mut f, o, v); }
        put32(&mut f, 20, 1); put64(&mut f, 0x28, sh_off as u64); f[0x40..sym_off].fill(0x90);
        for (i, n, v, sz, info) in [(1, 1u32, 0x1000u64, 0x40u64, 0x12u8), (2, BIG.len() as u32 + 2, 0x1040, 0x20, 0x12), (3, BIG.len() as u32 + SMALL.len() as u32 + 3, 0x1080, 8, 0x11)] {
            let o = sym_off + i * 24; put32(&mut f, o, n); f[o + 4] = info; put16(&mut f, o + 6, 0xffff); put64(&mut f, o + 8, v); put64(&mut f, o + 16, sz);
        }
        f[str_off..shndx_off].copy_from_slice(&strtab);
        for (i, sec) in [0u32, 1, 1, 6].into_iter().enumerate() { put32(&mut f, shndx_off + i * 4, sec); }
        f[shstr_off..shstr_off + shstr.len()].copy_from_slice(&shstr);
        let h = |f: &mut [u8], i: usize, n: u32, ty: u32, fl: u64, off: usize, sz: usize, lk: u32, es: usize| {
            let o = sh_off + i * sh;
            put32(f, o, n); put32(f, o + 4, ty); put64(f, o + 8, fl); put64(f, o + 0x18, off as u64);
            put64(f, o + 0x20, sz as u64); put32(f, o + 0x28, lk); put64(f, o + 0x30, 1); put64(f, o + 0x38, es as u64);
        };
        put64(&mut f, sh_off + 0x20, (nsec + 1) as u64); put32(&mut f, sh_off + 0x28, 2);
        let str_n = 17 + symtab_name.len() as u32 + 1;
        h(&mut f, 1, 1, 1, 6, 0x40, 0x200, 0, 0); h(&mut f, 2, 7, 3, 0, shstr_off, shstr.len(), 0, 0);
        h(&mut f, 3, 17, if symtab_name == ".symtab" { 2 } else { 11 }, 0, sym_off, 96, 4, 24);
        put32(&mut f, sh_off + 3 * sh + 0x2c, 1);
        h(&mut f, 4, str_n, 3, 0, str_off, strtab.len(), 0, 0);
        if let Some((link, size)) = shndx { h(&mut f, 5, str_n + 8, 18, 0, shndx_off, size as usize, link, 4); }
        for i in 6..=nsec { h(&mut f, i, 0, 1, if i == 6 { 3 } else { 6 }, 0x40, 0x10, 0, 0); }
        f
    };
    for (name, shndx) in [(".symtab", Some((3, 16))), (".dynsym", Some((3, 16))), (".symtab", Some((4, 16))), (".symtab", Some((3, 4))), (".symtab", None)] {
        let bin = parse(&build(name, shndx)).unwrap();
        let names: Vec<_> = bin.symbols.iter().map(|s| (s.name.as_str(), s.size)).collect();
        if shndx != Some((3, 16)) { assert!(names.is_empty(), "{name} {shndx:?}"); continue; }
        let (text, data) = (bin.sections.iter().position(|s| s.name == ".text").unwrap(), bin.sections.iter().position(|s| s.kind == SectionKind::Data).unwrap());
        assert_eq!((names, bin.symbols[0].section, bin.symbols[1].section, bin.symbols[2].section), (vec![(BIG, 0x40), (SMALL, 0x20), (V0, 8)], text, text, data));
        assert_eq!(Report::of("t.o", &bin).functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["my_app::big", "other::small"]);
    }
    let mut f = build(".symtab", Some((3, 16)));
    let shndx_off = get64(&f, get64(&f, 0x28) as usize + 5 * 64 + 0x18) as usize;
    put32(&mut f, shndx_off + 8, 0xff10);
    let bin = parse(&f).unwrap();
    let small = bin.symbols.iter().find(|s| s.name == SMALL).expect("0xff10 symbol kept");
    assert_eq!((small.section, bin.sections[small.section].kind), (0xff10 - 1, SectionKind::Code));
}
