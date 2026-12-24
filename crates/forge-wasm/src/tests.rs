use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_codegen::{CodegenContext, CodegenError, CompiledFunction, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataKind, Linkage, Module, Signature, Type, WasmFeatures};

use crate::abi::{lower_sig, varargs_layout};
use crate::cfg::{CfgPlan, analyze_cfg};
use crate::encode::{
    Reader, ValType, op, patch_sleb32_padded5, patch_uleb32_padded5, sleb32, sleb32_padded5, sleb64, uleb32,
    uleb32_padded5,
};
use crate::isa;
use crate::object;

// ------------------------------------------------------------------ shared binary parser & test helpers

#[derive(Clone, Debug, PartialEq, Eq)]
enum LinkSym {
    Func { name: Option<String>, flags: u32, idx: u32 },
    Data { name: String, flags: u32 },
    Global { flags: u32, idx: u32 },
    Tag { name: Option<String>, flags: u32, idx: u32 },
    Table { flags: u32, idx: u32 },
}

#[derive(Debug)]
struct ParsedWasm {
    section_ids: Vec<u8>,
    section_starts: Vec<usize>,
    types: Vec<(Vec<u8>, Vec<u8>)>,
    imports: Vec<(String, String, String)>,
    func_types: Vec<u32>,
    exports: Vec<(String, u8, u32)>,
    tags: Vec<u32>,
    customs: Vec<(String, Vec<u8>)>,
    linking_version: Option<u32>,
    syms: Vec<LinkSym>,
    segs: Vec<(String, u32, u32)>,
    init_funcs: Vec<(u32, String)>,
    code_relocs: Vec<(u8, u32, u32, Option<i32>)>,
    data_relocs: Vec<(u8, u32, u32, Option<i32>)>,
    features: Vec<String>,
}

impl ParsedWasm {
    fn custom_names(&self) -> Vec<&str> {
        self.customs.iter().map(|(n, _)| n.as_str()).collect()
    }
    fn custom_map(&self) -> HashMap<String, Vec<u8>> {
        self.customs.iter().cloned().collect()
    }
    fn defined_func_sigs(&self) -> Vec<(String, u32, Vec<u8>, Vec<u8>)> {
        self.syms
            .iter()
            .filter_map(|s| match s {
                LinkSym::Func { name: Some(n), flags, idx } if flags & 0x10 == 0 => {
                    let (p, r) = self.types[self.func_types[*idx as usize] as usize].clone();
                    Some((n.clone(), *flags, p, r))
                }
                _ => None,
            })
            .collect()
    }
    fn export_func_type(&self, target: &str) -> Option<(Vec<u8>, Vec<u8>)> {
        self.exports
            .iter()
            .find(|(n, k, _)| *k == 0 && n == target)
            .map(|(_, _, idx)| self.types[self.func_types[*idx as usize] as usize].clone())
    }
}

fn parse_wasm(bytes: &[u8]) -> ParsedWasm {
    assert!(bytes.len() >= 8 && &bytes[..8] == b"\0asm\x01\0\0\0", "bad wasm magic/version");
    let mut r = Reader::at(bytes, 8);
    let mut out = ParsedWasm {
        section_ids: Vec::new(),
        section_starts: Vec::new(),
        types: Vec::new(),
        imports: Vec::new(),
        func_types: Vec::new(),
        exports: Vec::new(),
        tags: Vec::new(),
        customs: Vec::new(),
        linking_version: None,
        syms: Vec::new(),
        segs: Vec::new(),
        init_funcs: Vec::new(),
        code_relocs: Vec::new(),
        data_relocs: Vec::new(),
        features: Vec::new(),
    };
    let (mut std_order, mut code_idx, mut data_idx) = (0u8, None, None);
    let limits = |c: &mut Reader<'_>| {
        let f = c.byte().unwrap();
        let min = c.u32().unwrap();
        let max = (f & 1 != 0).then(|| c.u32().unwrap());
        format!("flags {f:#04x} min {min} max {max:?}")
    };

    while !r.done() {
        let sec_idx = out.section_ids.len() as u32;
        out.section_starts.push(r.p);
        let sid = r.byte().unwrap();
        let slen = r.u32().unwrap() as usize;
        let payload = r.take(slen).unwrap();
        out.section_ids.push(sid);
        let mut c = Reader::new(payload);

        if sid != 0 {
            let ord = match sid {
                12 => 95,
                10 => 100,
                11 => 110,
                13 => 55,
                other => other * 10,
            };
            assert!(ord > std_order, "out-of-order standard section {sid}");
            std_order = ord;
            match sid {
                1 => {
                    for _ in 0..c.u32().unwrap() {
                        assert_eq!(c.byte().unwrap(), 0x60);
                        let np = c.u32().unwrap() as usize;
                        let params = c.take(np).unwrap().to_vec();
                        let nr = c.u32().unwrap() as usize;
                        let results = c.take(nr).unwrap().to_vec();
                        out.types.push((params, results));
                    }
                    assert!(c.done());
                }
                2 => {
                    for _ in 0..c.u32().unwrap() {
                        let (m, n) = (c.str().unwrap().to_string(), c.str().unwrap().to_string());
                        let what = match c.byte().unwrap() {
                            0 => {
                                let ti = c.u32().unwrap();
                                out.func_types.push(ti);
                                format!("func {ti}")
                            }
                            1 => {
                                c.byte().unwrap();
                                format!("table {}", limits(&mut c))
                            }
                            2 => format!("memory {}", limits(&mut c)),
                            3 => {
                                let (vt, mut_) = (c.byte().unwrap(), c.byte().unwrap());
                                format!("global {vt:#04x} {}", if mut_ == 1 { "mut" } else { "const" })
                            }
                            4 => format!("tag {} {}", c.byte().unwrap(), c.u32().unwrap()),
                            k => panic!("unexpected import kind {k}"),
                        };
                        out.imports.push((m, n, what));
                    }
                    assert!(c.done());
                }
                3 => {
                    for _ in 0..c.u32().unwrap() {
                        out.func_types.push(c.u32().unwrap());
                    }
                    assert!(c.done());
                }
                7 => {
                    for _ in 0..c.u32().unwrap() {
                        let n = c.str().unwrap().to_string();
                        out.exports.push((n, c.byte().unwrap(), c.u32().unwrap()));
                    }
                    assert!(c.done());
                }
                10 => code_idx = Some(sec_idx),
                11 => data_idx = Some(sec_idx),
                13 => {
                    for _ in 0..c.u32().unwrap() {
                        assert_eq!(c.byte().unwrap(), 0, "tag attribute must be 0");
                        out.tags.push(c.u32().unwrap());
                    }
                    assert!(c.done());
                }
                _ => {}
            }
        } else {
            let name = c.str().unwrap().to_string();
            let body = &payload[c.p..];
            out.customs.push((name.clone(), body.to_vec()));
            let mut b = Reader::new(body);
            match name.as_str() {
                "linking" => {
                    let ver = b.u32().unwrap();
                    assert_eq!(ver, 2, "expected linking version 2");
                    out.linking_version = Some(ver);
                    let mut raw_inits = Vec::new();
                    while !b.done() {
                        let sub = b.byte().unwrap();
                        let sublen = b.u32().unwrap() as usize;
                        let mut s = Reader::new(b.take(sublen).unwrap());
                        match sub {
                            5 => {
                                for _ in 0..s.u32().unwrap() {
                                    let n = s.str().unwrap().to_string();
                                    out.segs.push((n, s.u32().unwrap(), s.u32().unwrap()));
                                }
                            }
                            6 => {
                                for _ in 0..s.u32().unwrap() {
                                    raw_inits.push((s.u32().unwrap(), s.u32().unwrap()));
                                }
                            }
                            8 => {
                                for _ in 0..s.u32().unwrap() {
                                    let kind = s.byte().unwrap();
                                    let flags = s.u32().unwrap();
                                    let sym = match kind {
                                        0 | 2 | 4 | 5 => {
                                            let idx = s.u32().unwrap();
                                            let name = (flags & 0x10 == 0 || flags & 0x40 != 0)
                                                .then(|| s.str().unwrap().to_string());
                                            match kind {
                                                0 => LinkSym::Func { name, flags, idx },
                                                2 => LinkSym::Global { flags, idx },
                                                4 => LinkSym::Tag { name, flags, idx },
                                                _ => LinkSym::Table { flags, idx },
                                            }
                                        }
                                        1 => {
                                            let name = s.str().unwrap().to_string();
                                            if flags & 0x10 == 0 {
                                                for _ in 0..3 {
                                                    s.u32().unwrap();
                                                }
                                            }
                                            LinkSym::Data { name, flags }
                                        }
                                        k => panic!("unexpected symtab kind {k}"),
                                    };
                                    out.syms.push(sym);
                                }
                            }
                            _ => {}
                        }
                    }
                    for (prio, sym) in raw_inits {
                        let LinkSym::Func { name: Some(n), .. } = &out.syms[sym as usize] else {
                            panic!("init func is not a named function symbol");
                        };
                        out.init_funcs.push((prio, n.clone()));
                    }
                }
                "reloc.CODE" | "reloc.DATA" => {
                    let target = b.u32().unwrap();
                    assert_eq!(Some(target), if name == "reloc.CODE" { code_idx } else { data_idx });
                    let mut prev = None;
                    for _ in 0..b.u32().unwrap() {
                        let rtype = b.byte().unwrap();
                        let off = b.u32().unwrap();
                        let idx = b.u32().unwrap();
                        let addend = matches!(rtype, 3..=5 | 21).then(|| b.sleb32().unwrap());
                        if let Some(p) = prev {
                            assert!(off > p, "relocations in {name} must be strictly sorted");
                        }
                        prev = Some(off);
                        let dst = if name == "reloc.CODE" { &mut out.code_relocs } else { &mut out.data_relocs };
                        dst.push((rtype, off, idx, addend));
                    }
                    assert!(b.done(), "trailing bytes in {name}");
                }
                "target_features" => {
                    for _ in 0..b.u32().unwrap() {
                        let prefix = b.byte().unwrap() as char;
                        let fname = b.str().unwrap();
                        out.features.push(format!("{prefix}{fname}"));
                    }
                    assert!(b.done(), "trailing bytes in target_features");
                }
                _ => {}
            }
        }
    }
    out
}

fn compile_wasm_module(m: &Module) -> Vec<u8> {
    forge_ir::verify::verify_module(m).expect("IR verification failed");
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let backend = isa(triple.clone());
    assert_eq!((backend.name(), backend.pointer_bytes()), ("wasm32", 4));
    let mut ctx = CodegenContext::new();
    let compiled: Vec<_> = m
        .defined_funcs()
        .map(|(id, f)| (id, backend.compile_function(&m.decls, f, &mut ctx).expect("compile_function failed")))
        .collect();
    object::write(&triple, &m.decls, &compiled, None).expect("wasm object write failed")
}

fn compile_ir(ir: &str) -> Vec<u8> {
    let src = if ir.trim_start().starts_with("ptr32") { ir.to_string() } else { format!("ptr32\n{ir}") };
    compile_wasm_module(&forge_ir::parse::parse_module(&src).unwrap())
}

fn lowered_with(prefix: &str, ir: &str) -> Result<CompiledFunction, CodegenError> {
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{prefix}{ir}")).unwrap();
    forge_ir::verify::verify_module(&m).expect("IR verification failed");
    crate::lower::compile_function(&m.decls, m.bodies.iter().flatten().next().unwrap())
}

fn lowered(ir: &str) -> CompiledFunction {
    lowered_with("", ir).unwrap()
}

fn declared_locals(code: &[u8]) -> u32 {
    let mut r = Reader::new(code);
    (0..r.u32().unwrap())
        .map(|_| {
            let n = r.u32().unwrap();
            r.byte().unwrap();
            n
        })
        .sum()
}

fn contains(hay: &[u8], pat: &[u8]) -> bool {
    hay.windows(pat.len()).any(|w| w == pat)
}

fn features_used(cf: &CompiledFunction) -> WasmFeatures {
    let UnwindInfo::Wasm { features_used, .. } = cf.unwind else { panic!("not a wasm function") };
    WasmFeatures::from_bits(features_used).unwrap()
}

fn runtime_linker() -> Option<PathBuf> {
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    if !sysroot.status.success() || !Command::new("node").arg("--version").output().ok()?.status.success() {
        return None;
    }
    std::fs::read_dir(Path::new(String::from_utf8_lossy(&sysroot.stdout).trim()).join("lib/rustlib"))
        .ok()?
        .flatten()
        .map(|e| e.path().join("bin/rust-lld"))
        .find(|p| p.is_file())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("forge-wasm-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn link_objs(lld: &Path, dir: &Path, objs: &[&[u8]], flags: &[&str]) -> (PathBuf, String) {
    let out = dir.join("out.wasm");
    let mut cmd = Command::new(lld);
    cmd.args(["-flavor", "wasm", "--no-entry"]).args(flags);
    for (k, bytes) in objs.iter().enumerate() {
        let p = dir.join(format!("m{k}.o"));
        std::fs::write(&p, bytes).unwrap();
        cmd.arg(p);
    }
    let res = cmd.arg("-o").arg(&out).output().expect("failed to run rust-lld");
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    assert!(res.status.success(), "rust-lld failed: {stderr}");
    (out, stderr)
}

fn run_node(flags: &[&str], js: &str, args: &[&Path]) {
    let mut cmd = Command::new("node");
    cmd.args(flags).args(["-e", js]);
    for a in args {
        cmd.arg(a);
    }
    let out = cmd.output().expect("failed to run node");
    assert!(
        out.status.success(),
        "node failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn run_in_node(name: &str, ir: &str, js: &str) {
    let obj = compile_ir(ir);
    parse_wasm(&obj);
    let Some(lld) = runtime_linker() else { return };
    let tmp = TempDir::new(name);
    let (wasm, _) = link_objs(&lld, &tmp.0, &[&obj], &["--export-all", "--export-memory", "--export-table"]);
    let script = format!(
        r#"const assert = require("node:assert/strict");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        const e = new WebAssembly.Instance(mod, {{}}).exports;
        const memory = new DataView(e.memory.buffer);
        {js}"#
    );
    run_node(&[], &script, &[&wasm]);
}

// ------------------------------------------------------------------ encoding, ABI, features & rejections

#[test]
fn cached_object_leb128_and_abi_layouts() {
    // 1. complete_object framing checks
    let mut m = Module::new();
    m.decls.ptr_32 = true;
    let mut obj = compile_wasm_module(&m);
    assert!(crate::shrink::complete_object(&obj));
    for n in 0..obj.len() {
        assert!(!crate::shrink::complete_object(&obj[..n]), "accepted {n}/{}", obj.len());
    }
    obj.push(0);
    assert!(!crate::shrink::complete_object(&obj));
    obj.pop();
    let linking = obj.windows(7).position(|w| w == b"linking").unwrap();
    obj[linking + 7] = 1;
    assert!(!crate::shrink::complete_object(&obj));
    obj[linking] = b'x';
    assert!(!crate::shrink::complete_object(&obj));

    // 2. LEB128 roundtrips + padded5 patching
    for v in [0u32, 1, 127, 128, 16383, 16384, 0x0FFF_FFFF, u32::MAX] {
        let mut buf = Vec::new();
        uleb32(&mut buf, v);
        let mut r = Reader::new(&buf);
        assert_eq!((r.u32().unwrap(), r.done()), (v, true));
        buf.clear();
        uleb32_padded5(&mut buf, v);
        let mut r = Reader::new(&buf);
        assert_eq!((buf.len(), r.u32().unwrap(), r.done()), (5, v, true));
        let mut patched = [0u8; 5];
        patch_uleb32_padded5(&mut patched, 0, v);
        assert_eq!(&patched[..], &buf[..]);
    }
    for v in [0i32, 1, -1, 63, -64, 64, -65, 100_000, -100_000, i32::MAX, i32::MIN] {
        let mut buf = Vec::new();
        sleb32(&mut buf, v);
        let mut r = Reader::new(&buf);
        assert_eq!((r.sleb32().unwrap(), r.done()), (v, true));
        buf.clear();
        sleb32_padded5(&mut buf, v);
        let mut r = Reader::new(&buf);
        assert_eq!((buf.len(), r.sleb32().unwrap(), r.done()), (5, v, true));
        let mut patched = [0u8; 5];
        patch_sleb32_padded5(&mut patched, 0, v);
        assert_eq!(&patched[..], &buf[..]);
    }
    for v in [0i64, 1, -1, i64::MAX, i64::MIN, 0x1234_5678_9ABC_DEF0] {
        let mut buf = Vec::new();
        sleb64(&mut buf, v);
        let mut r = Reader::new(&buf);
        assert_eq!((r.sleb64().unwrap(), r.done()), (v, true));
    }

    // 3. ABI sret & varargs layouts
    let s1 = lower_sig(&Signature::new(&[Type::I32, Type::I64], &[Type::I32])).unwrap();
    assert!(s1.sret.is_none() && s1.wasm_type.params == [ValType::I32, ValType::I64] && s1.wasm_type.results == [ValType::I32]);
    let s128 = lower_sig(&Signature::new(&[Type::I128], &[Type::I128])).unwrap();
    let sret = s128.sret.as_ref().unwrap();
    assert_eq!((sret.size, sret.fields.as_slice()), (16, &[(0, Type::I128)][..]));
    assert_eq!((s128.wasm_type.params.as_slice(), s128.wasm_type.results.as_slice()), (&[ValType::I32, ValType::I64, ValType::I64][..], &[][..]));
    for (rty, want_fields, want_sz) in [
        (&[Type::I8, Type::I32][..], &[(0u32, Type::I8), (4, Type::I32)][..], 8u32),
        (&[Type::I8, Type::I16][..], &[(0, Type::I8), (2, Type::I16)][..], 4),
    ] {
        let sp = lower_sig(&Signature::new(rty, rty)).unwrap();
        let sr = sp.sret.as_ref().unwrap();
        assert_eq!((sr.size, sr.fields.as_slice(), sp.wasm_type.params.as_slice(), sp.wasm_type.results.as_slice()), (want_sz, want_fields, &[ValType::I32; 3][..], &[][..]));
    }
    let mut c = Signature::new(&[Type::I32, Type::I32, Type::I64], &[]);
    c.params[0] = forge_ir::AbiParam::sret_for(Type::I32);
    let c = lower_sig(&c).unwrap();
    assert!(c.sret.is_none() && c.wasm_type.params == [ValType::I32, ValType::I32, ValType::I64] && c.wasm_type.results.is_empty());
    let (sz, align, offs) = varargs_layout(&[Type::I32, Type::I64, Type::I8]).unwrap();
    assert_eq!((sz, align, offs.as_slice()), (24, 8, &[0, 8, 16][..]));
}

#[test]
fn ir_wire_host_import_verbatim_and_target_features() {
    // 1. ptr32 IR parse/print/wire roundtrip
    let ir = "ptr32\ndata @msg export rodata align 1 = \"hi\\00\"\nfunc @addr() -> i32 export {\nblock0:\n  v0 = symbol_addr @msg\n  return v0\n}\n";
    let m = forge_ir::parse::parse_module(ir).unwrap();
    let printed = m.to_string();
    assert!(printed.starts_with("ptr32\n"));
    let dec = forge_ir::sidecar::decode_wire_module(&forge_ir::sidecar::encode_wire_module(&forge_ir::parse::parse_module(&printed).unwrap()).unwrap()).unwrap();
    assert!(dec.decls.ptr_32 && dec.defined_funcs().all(|(_, f)| f.ptr_32) && dec.to_string() == printed);
    assert_eq!(parse_wasm(&compile_wasm_module(&dec)).segs.len(), 1);

    // 2. Explicit host import survives text, wire, and merge + default target_features
    let ir = "ptr32\ndecl @linked_name(i32) -> i32 import wasmimport \"host-api\" \"host_field\"\nfunc @call_host(i32) -> i32 export {\nblock0(x: i32):\n  y = call @linked_name(x)\n  return y\n}\n";
    let m = forge_ir::parse::parse_module(&forge_ir::parse::parse_module(ir).unwrap().to_string()).unwrap();
    let m = forge_ir::sidecar::decode_wire_module(&forge_ir::sidecar::encode_wire_module(&m).unwrap()).unwrap();
    let other = forge_ir::parse::parse_module("ptr32\ndecl @linked_name(i32) -> i32 import\n").unwrap();
    let m = forge_ir::try_merge_modules(vec![other, m]).unwrap();
    let f = m.decls.func_by_name("linked_name").unwrap();
    assert_eq!(m.decls.func(f).wasm_import.as_deref(), Some(&forge_ir::WasmImport { module: "host-api".into(), name: "host_field".into() }));
    let obj = compile_wasm_module(&m);
    assert!(contains(&obj, b"\x08host-api\x0ahost_field\x00") && contains(&obj, b"\x00\x50\x00\x0blinked_name"));
    const BASE: [&str; 6] = ["+bulk-memory", "+call-indirect-overlong", "+mutable-globals", "+nontrapping-fptoint", "+reference-types", "+sign-ext"];
    let mut base_unshared: Vec<String> = vec!["-shared-mem".into()];
    base_unshared.extend(BASE.iter().map(|s| s.to_string()));
    assert_eq!(parse_wasm(&obj).features, base_unshared);

    // 3. Verbatim \x01 symbols strip prefix on Wasm
    let mut vm = Module::new();
    vm.decls.ptr_32 = true;
    let imp_fn = vm.declare_func("\x01_ZN7SkPaint8setColorEj", Signature::new(&[], &[]), Linkage::Import);
    let exp_fn = vm.declare_func("\x01_ZN4Demo3runEv", Signature::new(&[], &[]), Linkage::Export);
    let exp_data = vm.declare_data("\x01_ZN4Demo5valueE", Linkage::Export, DataKind::ReadOnly);
    vm.decls.define_data(exp_data, 4, vec![1, 2, 3, 4], vec![]);
    let mut f = forge_ir::Function::new_with_ptr("\x01_ZN4Demo3runEv", Signature::new(&[], &[]), true);
    let mut ssa = forge_ir::builder::SsaState::default();
    {
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let e = b.create_block();
        b.switch_to_block(e);
        b.call(imp_fn, &[], &[]);
        b.ret(&[]);
    }
    vm.define_func(exp_fn, f);
    let bytes = compile_wasm_module(&vm);
    parse_wasm(&bytes);
    for want in [b"_ZN7SkPaint8setColorEj".as_slice(), b"_ZN4Demo3runEv", b"_ZN4Demo5valueE"] {
        assert!(contains(&bytes, want));
    }
    assert!(!contains(&bytes, b"\x01_ZN"));

    // 4. Target features are the union of what functions use
    let m = forge_ir::parse::parse_module(
        "ptr32\nfunc @scalar(i32) -> i32 export {\nblock0(x: i32):\n  return x\n}\nfunc @vector(i32) -> v128 export {\nblock0(p: i32):\n  v = load.v128 p\n  return v\n}\n"
    ).unwrap();
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let backend = isa(triple.clone());
    let mut ctx = CodegenContext::new();
    let compile = |n: &str, ctx: &mut CodegenContext| {
        let id = m.decls.func_by_name(n).unwrap();
        (id, backend.compile_function(&m.decls, m.body(id).unwrap(), ctx).unwrap())
    };
    let (scalar, vector) = (compile("scalar", &mut ctx), compile("vector", &mut ctx));
    assert_eq!((features_used(&scalar.1), features_used(&vector.1)), (WasmFeatures::empty(), WasmFeatures::SIMD128));
    let feats = |fs: &[(forge_ir::FuncId, CompiledFunction)]| parse_wasm(&object::write(&triple, &m.decls, fs, None).unwrap()).features;
    let expect = |shared: bool, extra: &[&str]| -> Vec<String> {
        let mut v: Vec<String> = if shared { vec![] } else { vec!["-shared-mem".into()] };
        v.extend(BASE.iter().chain(extra).map(|s| s.to_string()));
        v
    };
    assert_eq!(feats(std::slice::from_ref(&scalar)), expect(false, &[]));
    assert_eq!(feats(&[scalar.clone(), vector.clone()]), expect(false, &["+simd128"]));
    let with_used = |(id, cf): &(forge_ir::FuncId, CompiledFunction), bits: WasmFeatures| {
        let mut cf = cf.clone();
        let UnwindInfo::Wasm { features_used, .. } = &mut cf.unwind else { unreachable!() };
        *features_used |= bits.bits();
        (*id, cf)
    };
    for (feat, name, _) in WasmFeatures::ALL {
        let plus = format!("+{name}");
        assert_eq!(feats(&[scalar.clone(), with_used(&scalar, feat)]), expect(feat == WasmFeatures::ATOMICS, &[&plus]), "{name}");
    }
    assert_eq!(
        feats(&[
            with_used(&scalar, WasmFeatures::TAIL_CALL | WasmFeatures::EXCEPTION_HANDLING),
            with_used(&vector, WasmFeatures::RELAXED_SIMD),
            with_used(&scalar, WasmFeatures::ATOMICS),
        ]),
        expect(true, &["+simd128", "+relaxed-simd", "+tail-call", "+atomics", "+exception-handling"])
    );
    let mut bad = scalar;
    let UnwindInfo::Wasm { features_used: fu, .. } = &mut bad.1.unwind else { unreachable!() };
    *fu = 0x80;
    assert!(object::write(&triple, &m.decls, &[bad], None).unwrap_err().contains("feature bits 0x80"));
}

#[test]
fn wasm_validation_and_rejection_errors() {
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    // 1. Nonzero addend on function-pointer data reloc
    let m = forge_ir::parse::parse_module("ptr32\ndecl @target() import\ndata @ptr export rodata align 4 = \"\\00\\00\\00\\00\" reloc 0 @target+1\n").unwrap();
    let e = object::write(&triple, &m.decls, &[], None).unwrap_err();
    assert!(e.contains("function-pointer relocation") && e.contains("nonzero addend 1"), "{e}");

    // 2. Mismatched pointer widths
    let mut m = forge_ir::parse::parse_module("ptr32\nfunc @f() export {\nblock0:\n  return\n}\n").unwrap();
    let mut f = m.bodies[0].take().unwrap();
    f.ptr_32 = false;
    assert!(crate::lower::compile_function(&m.decls, &f).unwrap_err().to_string().contains("32-bit pointers"));
    f.ptr_32 = true;
    m.decls.ptr_32 = false;
    assert!(crate::lower::compile_function(&m.decls, &f).unwrap_err().to_string().contains("32-bit pointers"));

    // 3. Stack frame size & alignment checks
    let tmpl = "ptr32\nfunc @f() -> i32 export {\n  ss0 = slot SIZE align ALIGN\nblock0:\n  p = stack_addr ss0\n  return p\n}\n";
    for (sz, al, err) in [("0", "16", None), ("0", "32", Some("alignment 32")), ("4294967295", "16", Some("stack frame exceeds"))] {
        let m = forge_ir::parse::parse_module(&tmpl.replace("SIZE", sz).replace("ALIGN", al)).unwrap();
        let r = crate::lower::compile_function(&m.decls, m.bodies[0].as_ref().unwrap());
        if let Some(msg) = err {
            assert!(r.unwrap_err().to_string().contains(msg));
        } else {
            assert!(matches!(r.unwrap().unwind, UnwindInfo::Wasm { uses_stack_pointer: true, .. }));
        }
    }

    // 4. ByVal calls & f16 comparisons
    let e = lowered_with("decl @write(i32 byval 4 4) import\n", "func @f(i32) export {\nblock0(p: i32):\n  call @write(p)\n  return\n}\n").unwrap_err().to_string();
    assert!(e.contains("ByVal"), "{e}");
    for cc in ["ord", "uno"] {
        let e = lowered_with("", &format!("func @f(f16, f16) -> i8 export {{\nblock0(a: f16, b: f16):\n  r = fcmp {cc} a, b\n  return r\n}}\n")).unwrap_err().to_string();
        assert!(e.contains("fcmp") && e.contains("f16"), "{e}");
    }

    // 5. v256 and v512 unsupported
    let wide_cases = [
        ("v256", "func @f(v256) -> v256 export {\nblock0(v0: v256):\n  return v0\n}\n"),
        ("v256", "func @f(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n"),
        ("v256", "func @f(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x8 v0\n  v2 = viadd.i32x8 v1, v1\n  v3 = extractlane.i32x8 v2, 7\n  return v3\n}\n"),
        ("v256", "func @f(i32) export {\nblock0(p: i32):\n  v0 = load.v256 p\n  store v0, p\n  return\n}\n"),
        ("v512", "func @f(v512) -> v512 export {\nblock0(v0: v512):\n  return v0\n}\n"),
        ("v512", "func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vconcat v0, v0\n  v2 = vhalf.hi v1\n  return v2\n}\n"),
        ("v512", "func @f(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = splat.i32x16 v0\n  v2 = viadd.i32x16 v1, v1\n  v3 = extractlane.i32x16 v2, 15\n  return v3\n}\n"),
        ("v512", "func @f(i8) -> i64 export {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n"),
        ("v512", "func @f(i32) export {\nblock0(p: i32):\n  v0 = load.v512 p\n  store v0, p\n  return\n}\n"),
    ];
    for (tag, ir) in wide_cases {
        match lowered_with("", ir) {
            Err(CodegenError::Unsupported(why)) => {
                assert!(why.contains(tag) || (tag == "v512" && why.contains("v256")), "{tag}: {why}")
            }
            other => panic!("{tag}: {other:?}"),
        }
    }
    for sig in [Signature::new(&[Type::V256], &[]), Signature::new(&[Type::V512], &[]), Signature::new(&[], &[Type::V512])] {
        assert!(matches!(lower_sig(&sig), Err(CodegenError::Unsupported(_))));
    }
}

fn sparse_switch_chain_ir() -> String {
    let mut ir = String::from("func @switch_chain(i32) -> i32 export {\nblock0(x: i32):\n");
    for i in 0..10 {
        if i > 0 {
            writeln!(ir, "block{i}:").unwrap();
        }
        writeln!(ir, "  switch x, block{} [1000: block11, 2000: block11, 3000: block11, 4000: block11, 5000: block11, 6000: block11, 7000: block11, 8000: block11]", i + 1).unwrap();
    }
    ir.push_str("block10:\n  miss = iconst.i32 -1\n  return miss\nblock11:\n  hit = iconst.i32 1\n  return hit\n}\n");
    ir
}

#[test]
fn kitchen_sink_object_relocs_scaling_and_icf_tags() {
    // 1. Comprehensive object covering i128, floats, stack, memops, atomics, indirect calls, switches, relocs
    let obj = compile_ir(r#"
data @target_val export rodata align 4 = "\44\33\22\11"
data @ptr_table export data align 4 zero 8 reloc 0 @target_val reloc 4 @helper_fn
func @helper_fn(i32) -> i32 export {
block0(x: i32):
  k7 = iconst.i32 7
  r = iadd x, k7
  return r
}
func @kitchen_sink(i128, i128, f64, i32) -> i128 export {
  ss0 = slot 32 align 16
  sig0 = (i32) -> i32
block0(a: i128, b: i128, flt: f64, sel: i32):
  sp = stack_addr ss0
  sp2 = stack_addr ss0+16
  byte = iconst.i8 90
  len16 = iconst.i32 16
  memset sp, byte, len16
  memcpy sp2, sp, len16
  memmove sp, sp2, len16
  store a, sp2-16
  loaded = load.i128 sp
  _old = atomic_rmw.i128 add seqcst sp, b
  _cas = atomic_cas.i128 acqrel sp, loaded, a
  fence seqcst
  s1 = iadd a, b
  s2 = imul s1, b
  s3 = umulhi s2, a
  s4 = smulhi s3, b
  s5 = rotl s4, a
  s6 = bswap.i128 s5
  s7 = bitrev.i128 s6
  s8 = clz.i128 s7
  s9 = ctz.i128 s8
  s10 = popcnt.i128 s9
  ov_v, ov_f = smul_overflow s10, a
  _div = udiv a, b
  f2 = fconst.f64 0x4004000000000000
  fm = fmin flt, f2
  fr = round.f64 fm
  ord = fcmp ord fr, f2
  sat = ftos_sat.i32 fr
  tbl = symbol_addr @ptr_table+4
  fp = load.i32 tbl
  ci = call_indirect sig0, fp(sat)
  _comb = select ord, ci, sel
  cs = select ov_f, ov_v, s1
  switch sel, block4 [0: block1, 1: block2, 2: block3]
block1:
  jump block5(a)
block2:
  jump block5(b)
block3:
  jump block5(ov_v)
block4:
  jump block5(cs)
block5(res: i128):
  return res
}
"#);
    let p = parse_wasm(&obj);
    for sid in [1u8, 2, 3, 9, 12, 10, 11] {
        assert!(p.section_ids.contains(&sid), "missing section {sid}");
    }
    assert_eq!((p.linking_version, p.segs.len(), p.data_relocs.len()), (Some(2), 2, 2));
    for rtype in [0u8, 4, 6, 7, 20] {
        assert!(p.code_relocs.iter().any(|r| r.0 == rtype), "missing code reloc {rtype}");
    }
    for rtype in [2u8, 5] {
        assert!(p.data_relocs.iter().any(|r| r.0 == rtype), "missing data reloc {rtype}");
    }
    for feat in ["+bulk-memory", "+sign-ext", "+nontrapping-fptoint"] {
        assert!(p.features.iter().any(|f| f == feat), "missing {feat}");
    }

    // 2. Sparse switch chain stays linear in code size
    assert!(lowered(&sparse_switch_chain_ir()).code.len() < 2048);

    // 3. Compacts >128 simultaneously live locals cleanly
    let mut ir = String::from("ptr32\ndecl @src() -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(p: i32):\n  v0 = call @src()\n");
    for i in 1..=130 {
        writeln!(ir, "  v{i} = call @src()").unwrap();
    }
    ir.push_str("  acc0 = iadd p, v0\n  acc1 = iadd acc0, v0\n");
    for i in 1..=130 {
        writeln!(ir, "  t{i}a = iadd acc{i}, v{i}\n  t{i}b = iadd t{i}a, v{i}\n  acc{} = iadd t{i}b, v{i}", i + 1).unwrap();
    }
    ir.push_str("  z = iconst.i32 0\n  c = icmp eq acc131, z\n  brif c, block2, block1\nblock1:\n  _d = call @src()\n  jump block2\nblock2:\n  return acc131\n}\n");
    let m = forge_ir::parse::parse_module(&ir).unwrap();
    assert!(declared_locals(&crate::lower::compile_function(&m.decls, m.bodies.iter().flatten().next().unwrap()).unwrap().code) >= 131);
    parse_wasm(&compile_wasm_module(&m));

    // 4. func_type_tags distinguish different multivalue sret layouts
    let m = forge_ir::parse::parse_module(
        "ptr32\nfunc @a(i8, i8) -> i8, i8 local {\nblock0(x: i8, y: i8):\n  return x, y\n}\nfunc @b(i32, i32) -> i32, i32 local {\nblock0(x: i32, y: i32):\n  return x, y\n}\n"
    ).unwrap();
    let target = isa(Triple::parse("wasm32-unknown-unknown").unwrap());
    let mut cx = CodegenContext::default();
    let funcs: Vec<_> = m.defined_funcs().map(|(id, f)| (id, target.compile_function(&m.decls, f, &mut cx).unwrap())).collect();
    let tags = object::func_type_tags(&m.decls, &funcs).unwrap();
    assert!(tags.len() == 2 && tags[0] != tags[1]);
}

// ------------------------------------------------------------------ code shape & lowering invariants

const DEFERRED_FRAME_IR: &str = r#"
decl @fill(i32, i32) import
func @slow(i32) -> i32 export {
  ss0 = slot 64 align 8
block0(n: i32):
  zero = iconst.i32 0
  small = icmp slt n, zero
  brif small, block1, block2
block1:
  return n
block2:
  p = stack_addr ss0
  call @fill(p, n)
  r = load.i32 p+12
  return r
}
func @exit(i32) -> i32 export {
  ss0 = slot 16 align 4
block0(n: i32):
  zero = iconst.i32 0
  small = icmp slt n, zero
  brif small, block3(n), block2
block2:
  p = stack_addr ss0
  call @fill(p, n)
  r = load.i32 p+12
  jump block3(r)
block3(v: i32):
  one = iconst.i32 1
  w = iadd v, one
  return w
}
"#;

#[test]
fn code_shape_stack_locals_offsets_branches_loops_and_frames() {
    // 1. Single-use values stay on stack, two-use tees, unused dropped
    assert_eq!(lowered("func @add(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  r = iadd a, b\n  return r\n}\n").code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x0B]);
    assert_eq!(lowered("func @sq(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  x = iadd a, b\n  y = imul x, x\n  return y\n}\n").code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x6A, 0x22, 0x00, 0x20, 0x00, 0x6C, 0x0B]);
    let unused = lowered("decl @g() -> i32 import\nfunc @f() export {\nblock0:\n  r = call @g()\n  return\n}\n");
    assert_eq!((declared_locals(&unused.code), &unused.code[unused.code.len() - 2..]), (0, &[0x1A, 0x0B][..]));

    // 2. Non-overlapping live ranges share parameter locals
    let mut chain = String::from("func @chain(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  u0 = iadd a, b\n");
    for i in 0..20 {
        writeln!(chain, "  t{i} = imul u{i}, b\n  u{} = iadd t{i}, t{i}", i + 1).unwrap();
    }
    chain.push_str("  return u20\n}\n");
    assert_eq!(declared_locals(&lowered(&chain).code), 0);

    // 3. Constant offsets fold only where address cannot wrap
    let frame = lowered("func @frame(i32) -> i32 export {\n  ss0 = slot 16 align 4\nblock0(a: i32):\n  p = stack_addr ss0+4\n  store a, p+8\n  r = load.i32 p+8\n  return r\n}\n");
    assert!(contains(&frame.code, &[0x36, 0x00, 0x0C]) && contains(&frame.code, &[0x28, 0x00, 0x0C]));
    let sym = lowered("data @table export rodata align 4 = \"\\01\\00\\00\\00\\02\\00\\00\\00\\03\\00\\00\\00\"\nfunc @third() -> i32 export {\nblock0:\n  base = symbol_addr @table\n  r = load.i32 base+8\n  return r\n}\n");
    assert!(sym.relocs.len() == 1 && sym.relocs[0].addend == 8 && contains(&sym.code, &[0x28, 0x00, 0x00]) && !contains(&sym.code, &[0x6A]));
    assert_eq!(lowered("func @store(i32, i32) export {\nblock0(p: i32, x: i32):\n  store x, p+8\n  return\n}\n").code, [0x00, 0x20, 0x00, 0x41, 0x08, 0x6A, 0x20, 0x01, 0x36, 0x00, 0x00, 0x0B]);
    assert_eq!(lowered("func @store(i32, i32) export {\nblock0(p: i32, x: i32):\n  store notrap x, p+8\n  return\n}\n").code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x36, 0x00, 0x08, 0x0B]);
    assert_eq!(lowered("func @load(i32) -> i32 export {\nblock0(p: i32):\n  k = iconst.i32 16\n  q = iadd p, k\n  r = load.i32 notrap q+4\n  return r\n}\n").code, [0x00, 0x20, 0x00, 0x28, 0x00, 0x14, 0x0B]);
    for off in ["+4096", "-4"] {
        let far = lowered(&format!("func @load(i32) -> i32 export {{\nblock0(p: i32):\n  r = load.i32 notrap p{off}\n  return r\n}}\n"));
        assert!(contains(&far.code, &[0x6A, 0x28, 0x00, 0x00]), "{off}");
    }

    // 4. Dense switch br_table, block-arg local sharing, flag params, comparison branches
    let sw = lowered("func @class(i32, i32) -> i32 export {\nblock0(x: i32, y: i32):\n  switch x, block4 [0: block1, 1: block2, 3: block1]\nblock1:\n  jump block3\nblock2:\n  jump block3\nblock4:\n  jump block3\nblock3:\n  return y\n}\n").code;
    assert!(contains(&sw, &[0x0E]) && !contains(&sw, &[0x46]));
    let lp = lowered("func @sum(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\nblock1(i: i32, acc: i32):\n  done = icmp eq i, n\n  brif done, block3, block2\nblock2:\n  one = iconst.i32 1\n  i2 = iadd i, one\n  acc2 = iadd acc, i\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n").code;
    assert!(declared_locals(&lp) == 2 && !lp.windows(4).any(|w| w[0] == 0x20 && w[2] == 0x21 && w[1] != w[3]));
    assert!(!contains(&lowered("func @f(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  lt = icmp slt a, b\n  eq = icmp eq a, b\n  brif lt, block1(lt), block1(eq)\nblock1(c: i8):\n  brif c, block2, block3\nblock2:\n  return a\nblock3:\n  return b\n}\n").code, &[0x41, 0xFF, 0x01, 0x71]));
    assert_eq!(lowered("func @pick(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  c = icmp slt a, b\n  brif c, block1, block2\nblock1:\n  return a\nblock2:\n  return b\n}\n").code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x48, 0x04, 0x40, 0x20, 0x00, 0x0F, 0x0B, 0x20, 0x01, 0x0B]);
    assert_eq!(lowered("func @skip(i32, i32) -> i32 export {\nblock0(p: i32, x: i32):\n  zero = iconst.i32 0\n  neg = icmp slt x, zero\n  brif neg, block2, block1\nblock1:\n  store x, p\n  jump block2\nblock2:\n  return x\n}\n").code, [0x00, 0x02, 0x40, 0x20, 0x01, 0x41, 0x00, 0x48, 0x0D, 0x00, 0x20, 0x00, 0x20, 0x01, 0x36, 0x00, 0x00, 0x0B, 0x20, 0x01, 0x0B]);

    // 5. i64 pairs, loop back-edges, zero tests, narrow ext-loads & trunc-stores
    assert_eq!(lowered("func @f(i32) -> i32 export {\nblock0(p: i32):\n  w = load.i64 p+8\n  lo = trunc.i32 w\n  k = iconst.i64 32\n  s = ushr w, k\n  hi = trunc.i32 s\n  r = isub lo, hi\n  return r\n}\n").code, [0x00, 0x20, 0x00, 0x41, 0x08, 0x6A, 0x28, 0x00, 0x00, 0x20, 0x00, 0x41, 0x08, 0x6A, 0x28, 0x00, 0x04, 0x6B, 0x0B]);
    assert_eq!(lowered("func @f(i32, i32, i32) export {\nblock0(p: i32, a: i32, b: i32):\n  wa = uext.i64 a\n  wb = uext.i64 b\n  k = iconst.i64 32\n  sb = ishl wb, k\n  w = bor sb, wa\n  store w, p\n  return\n}\n").code, [0x00, 0x20, 0x00, 0x20, 0x01, 0x36, 0x00, 0x00, 0x20, 0x00, 0x20, 0x02, 0x36, 0x00, 0x04, 0x0B]);
    let back = lowered("func @f(i32, i32) -> i32 export {\nblock0(p: i32, n: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\nblock1(i: i32, acc: i32):\n  four = iconst.i32 4\n  off = imul i, four\n  a = iadd p, off\n  x = load.i32 a\n  one = iconst.i32 1\n  i2 = iadd i, one\n  acc2 = iadd acc, x\n  done = icmp eq i2, n\n  brif done, block2, block1(i2, acc2)\nblock2:\n  return acc2\n}\n").code;
    assert!(!back.contains(&0x0C) && contains(&back, &[0x47, 0x0D, 0x00]));
    let ztest = lowered("func @f(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  jump block1(n, zero)\nblock1(i: i32, acc: i32):\n  one = iconst.i32 1\n  i2 = isub i, one\n  acc2 = iadd acc, i\n  done = icmp eq i2, zero\n  brif done, block2, block1(i2, acc2)\nblock2:\n  return acc2\n}\n").code;
    assert!(!ztest.contains(&0x0C) && !contains(&ztest, &[0x45, 0x0D]));
    for (ir, want, absent) in [
        ("func @f(i32) -> i32 export {\nblock0(p: i32):\n  x = load.i8 p\n  y = sext.i32 x\n  return y\n}\n", [0x2C, 0x00, 0x00], 0xC0u8),
        ("func @f(i32) -> i64 export {\nblock0(p: i32):\n  x = load.i32 p\n  y = uext.i64 x\n  return y\n}\n", [0x35, 0x00, 0x00], 0xAD),
        ("func @f(i32) -> i64 export {\nblock0(p: i32):\n  x = load.i16 p\n  y = sext.i64 x\n  return y\n}\n", [0x32, 0x00, 0x00], 0xAC),
        ("func @f(i32, i64) export {\nblock0(p: i32, x: i64):\n  t = trunc.i8 x\n  store t, p\n  return\n}\n", [0x3C, 0x00, 0x00], 0xA7),
    ] {
        let c = lowered(ir).code;
        assert!(contains(&c, &want) && !c.contains(&absent), "{c:02x?}");
    }

    // 6. Multivalue operand-stack returns, zext multi-value tag, typed merges, deferred frames, zero-init locals
    let mv_obj = compile_ir("func @pair(i32) -> i32, i64 local {\nblock0(x: i32):\n  y = uext.i64 x\n  return x, y\n}\nfunc @f(i32) -> i64 export {\nblock0(x: i32):\n  a, b = call @pair(x)\n  c = uext.i64 a\n  r = iadd b, c\n  return r\n}\n");
    assert!(parse_wasm(&mv_obj).features.iter().any(|f| f == "+multivalue") && !contains(&mv_obj, b"__stack_pointer"));
    let mv_zext = "func @f(i32) -> i32 export {\nblock0(a: i32):\n  t, v = call @g(a)\n  brif t, block1, block2\nblock1:\n  return v\nblock2:\n  return a\n}\nfunc @g(i32) -> i8 zext, i32 local noinline {\nblock0(a: i32):\n  z = iconst.i32 0\n  c = icmp eq a, z\n  return c, a\n}\n";
    assert!(!contains(&lowered(mv_zext).code, &[0x41, 0xFF, 0x01, 0x71]) && contains(&lowered(&mv_zext.replace("i8 zext", "i8")).code, &[0x41, 0xFF, 0x01, 0x71]));
    let tm = lowered("func @pick(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  c = icmp slt a, b\n  brif c, block1, block2\nblock1:\n  k = iconst.i32 7\n  jump block3(k)\nblock2:\n  x = iadd a, b\n  jump block3(x)\nblock3(r: i32):\n  y = imul r, a\n  return y\n}\n").code;
    assert!(contains(&tm, &[0x02, 0x7F]) && !tm.contains(&0x21) && declared_locals(&tm) == 0);
    assert!(!contains(&lowered("func @pass(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  brif a, block1, block2\nblock1:\n  jump block3(b)\nblock2:\n  x = iadd a, b\n  store x, a\n  jump block3(b)\nblock3(r: i32):\n  return r\n}\n").code, &[0x02, 0x7F]));
    let df = lowered(DEFERRED_FRAME_IR).code;
    let mut r = Reader::new(&df);
    for _ in 0..r.u32().unwrap() {
        r.u32().unwrap();
        r.byte().unwrap();
    }
    assert!(df[r.p] != 0x23 && df.windows(2).filter(|w| w[1] == 0x24 && w[0] != 0x41).count() == 2);
    assert!(!contains(&lowered("func @sum(i32) -> i32 export {\nblock0(n: i32):\n  zero = iconst.i32 0\n  one = iconst.i32 1\n  jump block1(one, zero)\nblock1(i: i32, acc: i32):\n  done = icmp ugt i, n\n  brif done, block3, block2\nblock2:\n  i2 = iadd i, one\n  acc2 = iadd acc, i\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n").code, &[0x41, 0x00, 0x21]));

    // 7. Immutable entry param offsets rematerialize across calls, not across loop back-edges or into deeper loops
    let remat = lowered("decl @sink(i32) -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(base: i32):\n  c4 = iconst.i32 4\n  c8 = iconst.i32 8\n  c12 = iconst.i32 12\n  p1 = iadd base, c4\n  p2 = iadd base, c8\n  p3 = iadd base, c12\n  r1 = call @sink(p1)\n  r2 = call @sink(p2)\n  r3 = call @sink(p3)\n  s1 = iadd r1, r2\n  s2 = iadd s1, r3\n  return s2\n}\n").code;
    assert!(declared_locals(&remat) <= 2);
    let lp_hdr = lowered("decl @sink(i32) -> i32 import\nfunc @g(i32) -> i32 export {\nblock0(init: i32):\n  jump block1(init)\nblock1(base: i32):\n  c4 = iconst.i32 4\n  p = iadd base, c4\n  r = call @sink(p)\n  z = iconst.i32 0\n  done = icmp eq r, z\n  brif done, block2, block1(r)\nblock2:\n  return p\n}\n").code;
    assert!(declared_locals(&lp_hdr) >= 1);
    let hoisted = lowered("decl @sink(i32) -> i32 import\nfunc @h(i32, i32) -> i32 export {\nblock0(base: i32, n: i32):\n  c4 = iconst.i32 4\n  p = iadd base, c4\n  jump block1(n)\nblock1(i: i32):\n  r = call @sink(p)\n  one = iconst.i32 1\n  next = isub i, one\n  z = iconst.i32 0\n  more = icmp ne next, z\n  brif more, block1(next), block2(r)\nblock2(res: i32):\n  return res\n}\n").code;
    let lp_pos = hoisted.iter().position(|&b| b == 0x03).unwrap();
    assert!(declared_locals(&hoisted) >= 1 && !hoisted[lp_pos..].contains(&0x6A));
}

#[test]
fn no_branches_target_if_labels() {
    for bad in [
        &[0x00u8, 0x41, 0x01, 0x04, 0x40, 0x0C, 0x00, 0x0B, 0x0B][..],
        &[0x00, 0x41, 0x01, 0x04, 0x40, 0x41, 0x01, 0x0D, 0x00, 0x0B, 0x0B],
        &[0x00, 0x41, 0x01, 0x04, 0x40, 0x41, 0x00, 0x0E, 0x00, 0x00, 0x0B, 0x0B],
        &[0x00, 0x41, 0x01, 0x04, 0x40, 0x03, 0x40, 0x0C, 0x01, 0x0B, 0x0B, 0x0B],
    ] {
        assert!(crate::shrink::check_no_branch_to_if(bad).is_err());
    }
    assert!(crate::shrink::check_no_branch_to_if(&[0x00, 0x02, 0x40, 0x41, 0x00, 0x0D, 0x00, 0x03, 0x40, 0x0C, 0x01, 0x0B, 0x0B, 0x0B]).is_ok());

    let ir = r#"
func @rot_two_latches_true(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block5
block2:
  one = iconst.i32 1
  i2 = iadd i, one
  mask = band i, one
  brif mask, block3, block4
block3:
  acc3 = iadd acc, i
  jump block1(i2, acc3)
block4:
  three = iconst.i32 3
  acc4 = iadd acc, three
  jump block1(i2, acc4)
block5:
  return acc
}
func @rot_nested_single_latch(i32, i32) -> i32 export {
block0(n: i32, stop: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  hit = icmp eq i, stop
  brif hit, block3, block4
block3:
  one = iconst.i32 1
  i2 = iadd i, one
  acc2 = iadd acc, i
  jump block1(i2, acc2)
block4:
  ten = iconst.i32 10
  r = iadd acc, ten
  return r
block5:
  return acc
}
func @nested_rot_loops(i32, i32) -> i32 export {
block0(n: i32, m: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  outer_ok = icmp ult i, n
  brif outer_ok, block2, block7
block2:
  jump block3(zero, acc)
block3(j: i32, inner_acc: i32):
  inner_ok = icmp ult j, m
  brif inner_ok, block4, block6
block4:
  one = iconst.i32 1
  j2 = iadd j, one
  odd = band j, one
  brif odd, block4a, block4b
block4a:
  a1 = iadd inner_acc, j
  jump block3(j2, a1)
block4b:
  a2 = iadd inner_acc, i
  jump block3(j2, a2)
block6:
  one2 = iconst.i32 1
  i2 = iadd i, one2
  jump block1(i2, inner_acc)
block7:
  return acc
}
func @nested_if_else_guard(i32, i32, i32) -> i32 export {
block0(a: i32, b: i32, c: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  c1 = icmp eq a, zero
  brif c1, block1, block2
block1:
  x1 = iadd b, c
  c2 = icmp eq b, one
  brif c2, block5(x1), block4
block2:
  x2 = imul b, c
  c3 = icmp eq c, one
  brif c3, block5(x2), block4
block4:
  y = isub b, c
  jump block5(y)
block5(res: i32):
  return res
}
"#;
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    for f in m.bodies.iter().flatten() {
        crate::shrink::check_no_branch_to_if(&crate::lower::compile_function(&m.decls, f).unwrap().code).unwrap();
    }
    run_in_node("no-branch-to-if", ir, r#"
        const rotTwo = n => { let a = 0; for (let i = 0; i < n; i++) a += (i & 1) ? i : 3; return a; };
        for (const n of [0, 1, 2, 5, 11]) assert.equal(e.rot_two_latches_true(n), rotTwo(n));
        assert.equal(e.rot_nested_single_latch(0, 0), 0);
        assert.equal(e.rot_nested_single_latch(5, 0), 10);
        assert.equal(e.rot_nested_single_latch(1, 0), 0);
        const nested = (n, m) => { let a = 0; for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) a += (j & 1) ? j : i; return a; };
        for (const [n, m] of [[0, 0], [0, 4], [3, 0], [4, 5]]) assert.equal(e.nested_rot_loops(n, m), nested(n, m));
        assert.equal(e.nested_if_else_guard(0, 1, 7), 8);
        assert.equal(e.nested_if_else_guard(0, 5, 7), -2);
        assert.equal(e.nested_if_else_guard(1, 5, 1), 5);
        assert.equal(e.nested_if_else_guard(1, 5, 3), 2);
    "#);
}

#[test]
fn deep_reducible_chains_do_not_stack_overflow() {
    const N: usize = 4000;
    let mut brif_ir = String::from("ptr32\nfunc @f(i32) -> i32 export {\nblock0(v0: i32):\n");
    let mut merge_ir = String::from("ptr32\nfunc @f(i32) -> i32 export {\nblock0(v0: i32):\n");
    for i in 0..N {
        let next = i + 1;
        writeln!(brif_ir, "  c{i} = iconst.i32 1\n  v{next} = iadd v{i}, c{i}\n  z{i} = iconst.i32 0\n  k{i} = icmp eq v{next}, z{i}\n  brif k{i}, block{}, block{}\nblock{}:\n  trap 1\nblock{}:", 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 2).unwrap();
        writeln!(merge_ir, "  c{i} = iconst.i32 {}\n  k{i} = icmp eq v{i}, c{i}\n  brif k{i}, block{}, block{}\nblock{}:\n  o{i} = iconst.i32 1\n  tv{i} = iadd v{i}, o{i}\n  jump block{}(tv{i})\nblock{}:\n  w{i} = iconst.i32 2\n  ev{i} = iadd v{i}, w{i}\n  jump block{}(ev{i})\nblock{}(v{next}: i32):", i & 1, 3 * i + 1, 3 * i + 2, 3 * i + 1, 3 * i + 3, 3 * i + 2, 3 * i + 3, 3 * i + 3).unwrap();
    }
    for ir in [&mut brif_ir, &mut merge_ir] {
        writeln!(ir, "  return v{N}\n}}").unwrap();
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let (decls, f) = (m.decls.clone(), m.bodies[0].clone().unwrap());
        let cf = std::thread::Builder::new().stack_size(1024 * 1024).spawn(move || crate::lower::compile_function(&decls, &f).unwrap()).unwrap().join().unwrap();
        assert!(!cf.code.is_empty());
    }
}

// ------------------------------------------------------------------ runtime execution suites

#[test]
fn runtime_cfg_primitives_i8_i128_switches_snan_and_host_import() {
    let mut ir = String::from(r#"
ptr32
decl @host_symbol(i32) -> i32 import wasmimport "host" "increment"
func @irred(i32, i32) -> i32 export {
block0(c: i32, n: i32):
  z0 = iconst.i32 0
  z1 = iconst.i32 1
  brif c, block1(n, z0), block2(n, z1)
block1(k1: i32, a1: i32):
  z_a = iconst.i32 0
  d1 = icmp sle k1, z_a
  m1_a = iconst.i32 -1
  kn1 = iadd k1, m1_a
  k10 = iconst.i32 10
  an1 = iadd a1, k10
  brif d1, block3(a1), block2(kn1, an1)
block2(k2: i32, a2: i32):
  z_b = iconst.i32 0
  d2 = icmp sle k2, z_b
  m1_b = iconst.i32 -1
  kn2 = iadd k2, m1_b
  one = iconst.i32 1
  an2 = iadd a2, one
  brif d2, block3(a2), block1(kn2, an2)
block3(res: i32):
  return res
}
func @swap_loop(i32) -> i32 export {
block0(n: i32):
  c1 = iconst.i32 10
  c2 = iconst.i32 20
  jump block1(n, c1, c2)
block1(i: i32, x: i32, y: i32):
  z = iconst.i32 0
  cond = icmp sgt i, z
  brif cond, block2, block3
block2:
  m1 = iconst.i32 -1
  ni = iadd i, m1
  jump block1(ni, y, x)
block3:
  return x
}
func @fmin_nan(f64, f64) -> f64 export {
block0(a: f64, b: f64):
  r = fmin a, b
  return r
}
func @fround(f64) -> f64 export {
block0(x: f64):
  r = round.f64 x
  return r
}
func @add1(i32) -> i32 local {
block0(x: i32):
  k1 = iconst.i32 1
  r = iadd x, k1
  return r
}
func @mul3(i32) -> i32 local {
block0(x: i32):
  k3 = iconst.i32 3
  r = imul x, k3
  return r
}
func @indirect(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(sel: i32, x: i32):
  p1 = symbol_addr @add1
  p2 = symbol_addr @mul3
  fp = select sel, p1, p2
  r = call_indirect sig0, fp(x)
  return r
}
func @test_i8(i32) -> i32 export {
block0(x: i32):
  x8 = trunc.i8 x
  c1 = clz.i8 x8
  c2 = ctz.i8 x8
  c3 = popcnt.i8 x8
  k2 = iconst.i8 2
  r = rotl x8, k2
  u1 = uext.i32 c1
  u2 = uext.i32 c2
  u3 = uext.i32 c3
  u4 = uext.i32 r
  s24 = iconst.i32 24
  s16 = iconst.i32 16
  s8 = iconst.i32 8
  p1 = ishl u1, s24
  p2 = ishl u2, s16
  p3 = ishl u3, s8
  t1 = bor p1, p2
  t2 = bor t1, p3
  out = bor t2, u4
  return out
}
func @i128_smul_ovf(i64, i64, i64, i64) -> i32 export {
block0(alo: i64, ahi: i64, blo: i64, bhi: i64):
  s64 = iconst.i128 64
  al = uext.i128 alo
  ah = uext.i128 ahi
  ahs = ishl ah, s64
  a = bor al, ahs
  bl = uext.i128 blo
  bh = uext.i128 bhi
  bhs = ishl bh, s64
  bv = bor bl, bhs
  _v, ovf = smul_overflow a, bv
  r = uext.i32 ovf
  return r
}
func @stack_mem_atomic(i32) -> i32 export {
  ss0 = slot 16 align 8
block0(x: i32):
  p0 = stack_addr ss0
  p4 = stack_addr ss0+4
  z = iconst.i8 0
  n16 = iconst.i32 16
  memset p0, z, n16
  store x, p0
  n4 = iconst.i32 4
  memcpy p4, p0, n4
  c5 = iconst.i32 5
  _old = atomic_rmw.i32 add seqcst p4, c5
  expected = iadd x, c5
  c99 = iconst.i32 99
  cas_old = atomic_cas.i32 seqcst p4, expected, c99
  final_v = load.i32 p4
  sum = iadd cas_old, final_v
  return sum
}
func @wrapped_store(i32, i32) export {
block0(p: i32, x: i32):
  store x, p+8
  return
}
func @wrapped_load(i32) -> i32 export {
block0(p: i32):
  r = load.i32 p+8
  return r
}
func @wide_key(i32) -> i32 export {
block0(x: i32):
  switch x, block1 [4294967296: block2, 4294967295: block2]
block1:
  miss = iconst.i32 0
  return miss
block2:
  hit = iconst.i32 1
  return hit
}
func @dup_switch(i32) -> i32 export {
block0(x: i32):
  switch x, block3 [1: block1, 1: block2, 2: block2, 3: block1, 5: block3, 5: block1]
block1:
  a = iconst.i32 10
  return a
block2:
  b = iconst.i32 20
  return b
block3:
  c = iconst.i32 30
  return c
}
func @dup_switch_defer(i32, i64) -> i64 export {
block0(a: i32, c: i64):
  x = ushr c, c
  switch a, block1(c) [0: block2(c), 0: block3(x)]
block1(q1: i64):
  return q1
block2(q2: i64):
  return q2
block3(q3: i64):
  return q3
}
func @host_call(i32) -> i32 export {
block0(x: i32):
  r = call @host_symbol(x)
  return r
}
func @snan_vec_f32() -> i32 export {
block0:
  x = iconst.i32 2139095041
  a = bitcast.f32 x
  y = iconst.i32 2143289346
  b = bitcast.f32 y
  va = splat.f32x4 a
  vb = splat.f32x4 b
  m = vfmin.f32x4 va, vb
  lane = extractlane.f32x4 m, 0
  bits = bitcast.i32 lane
  return bits
}
func @snan_vec_f64() -> i64 export {
block0:
  x = iconst.i64 9218868437227405313
  a = bitcast.f64 x
  y = iconst.i64 9221120237041090562
  b = bitcast.f64 y
  va = splat.f64x2 a
  vb = splat.f64x2 b
  m = vfmax.f64x2 va, vb
  lane = extractlane.f64x2 m, 0
  bits = bitcast.i64 lane
  return bits
}
func @snan_sc_f32() -> i32 export {
block0:
  x = iconst.i32 2139095041
  a = bitcast.f32 x
  y = iconst.i32 2143289346
  b = bitcast.f32 y
  m = fmin a, b
  bits = bitcast.i32 m
  return bits
}
func @snan_sc_f64() -> i64 export {
block0:
  x = iconst.i64 9218868437227405313
  a = bitcast.f64 x
  y = iconst.i64 9221120237041090562
  b = bitcast.f64 y
  m = fmax a, b
  bits = bitcast.i64 m
  return bits
}
"#);
    // Sparse 64-bit switch (10 cases -> binary search tree) + sparse switch chain + SIMD minmax
    let keys: [u64; 10] = [0, 7, 100, 1000, 10_000, 1_000_000, 1u64 << 40, 1u64 << 50, 1u64 << 62, u64::MAX];
    let arms: Vec<String> = keys.iter().enumerate().map(|(i, k)| format!("{k}: block{}", i + 1)).collect();
    writeln!(ir, "func @sparse_switch(i64) -> i32 export {{\nblock0(x: i64):\n  switch x, block11 [{}]", arms.join(", ")).unwrap();
    for i in 0..10 {
        writeln!(ir, "block{}:\n  r{i} = iconst.i32 {}\n  return r{i}", i + 1, i + 1).unwrap();
    }
    ir.push_str("block11:\n  m = iconst.i32 -1\n  return m\n}\n");
    ir.push_str(&sparse_switch_chain_ir());
    for (shape, ty) in [("f32x4", "f32"), ("f64x2", "f64")] {
        for op in ["fmin", "fmax"] {
            writeln!(ir, "func @{op}_{ty}({ty}, {ty}, i8) -> {ty} export {{\nblock0(a: {ty}, b: {ty}, lane: i8):\n  va = splat.{shape} a\n  vb = splat.{shape} b\n  ma = insertlane.{shape} va, b, 1\n  mb = insertlane.{shape} vb, a, 1\n  res = v{op}.{shape} ma, mb\n  lo = extractlane.{shape} res, 0\n  hi = extractlane.{shape} res, 1\n  r = select lane, hi, lo\n  return r\n}}").unwrap();
        }
    }

    let m = forge_ir::parse::parse_module(&ir).unwrap();
    assert!(matches!(analyze_cfg(m.body(m.decls.func_by_name("irred").unwrap()).unwrap()), CfgPlan::Irreducible { .. }));
    assert!(matches!(analyze_cfg(m.body(m.decls.func_by_name("swap_loop").unwrap()).unwrap()), CfgPlan::Reducible(_)));
    let obj = compile_wasm_module(&m);
    parse_wasm(&obj);

    let Some(lld) = runtime_linker() else { return };
    let tmp = TempDir::new("core-suite");
    let (wasm, _) = link_objs(&lld, &tmp.0, &[&obj], &["--export-all", "--export-memory"]);
    run_node(&[], r#"
        const assert = require("node:assert/strict");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        assert.deepEqual(WebAssembly.Module.imports(mod), [{ module: "host", name: "increment", kind: "function" }]);
        const e = new WebAssembly.Instance(mod, { host: { increment: x => x + 1 } }).exports;
        const memory = new DataView(e.memory.buffer);
        assert.equal(e.irred(1, 4), 22); assert.equal(e.irred(0, 4), 23);
        for (const [n, w] of [[0, 10], [1, 20], [5, 20], [6, 10]]) assert.equal(e.swap_loop(n), w);
        assert.equal(e.fmin_nan(NaN, 3.5), 3.5); assert.equal(e.fmin_nan(3.5, NaN), 3.5);
        assert.equal(Object.is(e.fmin_nan(-0.0, 0.0), -0.0), true);
        for (const [x, w] of [[0.5, 1], [-0.5, -1], [2.5, 3], [-2.5, -3]]) assert.equal(e.fround(x), w);
        assert.equal(e.indirect(1, 9), 10); assert.equal(e.indirect(0, 9), 27);
        assert.equal(e.test_i8(0x12340081), 0x00000206);
        assert.equal(e.test_i8(0xFFFFFF00 | 0), 0x08080000);
        assert.equal(e.i128_smul_ovf(1n << 62n, 0n, 1n << 62n, 0n), 0);
        assert.equal(e.i128_smul_ovf(1n << 63n, 0n, 0n, 1n), 1);
        assert.equal(e.i128_smul_ovf(-1n, -1n, -1n, -1n), 0);
        for (const [k, w] of [[0n, 1], [1000n, 4], [1n << 50n, 8], [-1n, 10], [999n, -1]]) assert.equal(e.sparse_switch(k), w);
        assert.equal(e.stack_mem_atomic(10), 114);
        e.wrapped_store(-4, 17); assert.equal(memory.getInt32(4, true), 17);
        memory.setInt32(4, 42, true); assert.equal(e.wrapped_load(-4), 42);
        assert.equal(e.wide_key(0), 0); assert.equal(e.wide_key(-1), 1);
        assert.equal(e.switch_chain(0), -1); assert.equal(e.switch_chain(6000), 1);
        assert.equal([1, 2, 3, 5, 0].map(e.dup_switch).join(), "10,20,10,30,30");
        assert.equal(e.dup_switch_defer(0, 7n), 7n); assert.equal(e.dup_switch_defer(1, 7n), 7n);
        assert.equal(e.host_call(41), 42);
        for (const ty of ["f32", "f64"]) {
            const [min, max] = [e["fmin_" + ty], e["fmax_" + ty]];
            for (const lane of [0, 1]) {
                assert.equal(min(NaN, 3, lane), 3); assert.equal(max(NaN, 3, lane), 3);
                assert.equal(min(7, 3, lane), 3); assert.equal(max(7, 3, lane), 7);
                assert.equal(min(0, -0, lane), -0); assert.equal(max(0, -0, lane), 0);
                assert.ok(Number.isNaN(min(NaN, NaN, lane)) && Number.isNaN(max(NaN, NaN, lane)));
            }
        }
        assert.equal(e.snan_vec_f32() & 0x7fc00000, 0x7fc00000);
        assert.equal(e.snan_vec_f64() & 0x7ff8000000000000n, 0x7ff8000000000000n);
        assert.equal(e.snan_sc_f32() & 0x7fc00000, 0x7fc00000);
        assert.equal(e.snan_sc_f64() & 0x7ff8000000000000n, 0x7ff8000000000000n);
    "#, &[&wasm]);
}

#[test]
fn runtime_deferred_loads_branches_div_traps_br_table_and_loops() {
    let mut ir = String::from(r#"
data @table export rodata align 4 = "\01\00\00\00\02\00\00\00\03\00\00\00\04\00\00\00\05\00\00\00"
func @tri(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  one = iconst.i32 1
  i2 = iadd i, one
  acc2 = iadd acc, i
  jump block1(i2, acc2)
block3:
  return acc
}
func @swap_args(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  three = iconst.i32 3
  jump block1(a, b, three)
block1(x: i32, y: i32, k: i32):
  one = iconst.i32 1
  k2 = isub k, one
  zero = iconst.i32 0
  done = icmp eq k, zero
  brif done, block3, block2
block2:
  ten = iconst.i32 10
  y2 = imul y, ten
  jump block1(y2, x, k2)
block3:
  r = isub x, y
  return r
}
func @poke(i32) export {
block0(p: i32):
  k = iconst.i32 99
  store k, p
  return
}
func @load_then_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  old = load.i32 p
  store x, p
  return old
}
func @load_chain_then_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  old = load.i32 p
  sum = iadd old, x
  twice = iadd sum, sum
  store x, p
  return twice
}
func @load_then_call(i32) -> i32 export {
block0(p: i32):
  old = load.i32 p
  call @poke(p)
  return old
}
func @load_then_memset(i32) -> i32 export {
block0(p: i32):
  old = load.i32 p
  fill = iconst.i8 7
  len = iconst.i32 4
  memset p, fill, len
  return old
}
func @frame_def(i32, i32) -> i32 export {
  ss0 = slot 16 align 4
  ss1 = slot 8 align 8
block0(a: i32, b: i32):
  p = stack_addr ss0+4
  q = stack_addr ss1
  store a, p+8
  store b, q+4
  x = load.i32 p+8
  store b, p+8
  y = load.i32 q+4
  r = isub x, y
  return r
}
func @sym_index(i32) -> i32 export {
block0(i: i32):
  base = symbol_addr @table+4
  four = iconst.i32 4
  off = imul i, four
  p = iadd base, off
  r = load.i32 p+4
  return r
}
func @sym_fixed() -> i32 export {
block0:
  base = symbol_addr @table+4
  r = load.i32 base+12
  return r
}
func @sum_odd(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp slt i, n
  brif more, block2, block4
block2:
  one = iconst.i32 1
  bit = band i, one
  next = iadd i, one
  brif bit, block3, block1(next, acc)
block3:
  acc2 = iadd acc, i
  jump block1(next, acc2)
block4:
  return acc
}
func @narrow_cond(i32) -> i32 export {
block0(x: i32):
  c = trunc.i8 x
  brif c, block1, block2
block1:
  one = iconst.i32 1
  return one
block2:
  zero = iconst.i32 0
  return zero
}
func @narrow_not(i32, i32) -> i32 export {
block0(x: i32, y: i32):
  c = trunc.i8 x
  brif c, block1, block2(y)
block1:
  seven = iconst.i32 7
  jump block2(seven)
block2(r: i32):
  return r
}
func @inc(i32) -> i32 export {
block0(x: i32):
  one = iconst.i32 1
  r = iadd x, one
  return r
}
func @wide_id(i64) -> i64 export {
block0(x: i64):
  return x
}
func @via32(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(sel: i32, x: i32):
  a = symbol_addr @inc
  b = symbol_addr @wide_id
  f = select sel, b, a
  r = call_indirect sig0, f(x)
  return r
}
func @aligned(i32) -> i32 export {
  ss0 = slot 24 align 16
block0(n: i32):
  p = stack_addr ss0
  store n, p+16
  zero = iconst.i32 0
  stop = icmp eq n, zero
  brif stop, block1, block2
block1:
  return p
block2:
  one = iconst.i32 1
  m = isub n, one
  q = call @aligned(m)
  back = load.i32 p+16
  diff = bxor back, n
  both = bor q, p
  fifteen = iconst.i32 15
  low = band both, fifteen
  r = bor low, diff
  return r
}
func @wide_math(i64, i64, i64, i64) -> i64 export {
block0(al: i64, ah: i64, bl: i64, bh: i64):
  s = iconst.i128 64
  a0 = uext.i128 al
  a1 = uext.i128 ah
  a1s = ishl a1, s
  a = bor a0, a1s
  b0 = uext.i128 bl
  b1 = uext.i128 bh
  b1s = ishl b1, s
  b = bor b0, b1s
  sum = iadd a, b
  prod = imul sum, b
  diff = isub prod, a
  hi = ushr diff, s
  h = trunc.i64 hi
  l = trunc.i64 diff
  r = bxor h, l
  return r
}
func @arms(i32, i32, i32) -> i32 export {
block0(k: i32, x: i32, y: i32):
  switch k, block9(y) [0: block1(x), 1: block2(y), 2: block1(x), 3: block3, 4: block2(x), 5: block3, 6: block1(y)]
block1(a: i32):
  one = iconst.i32 1
  r1 = iadd a, one
  return r1
block2(b: i32):
  two = iconst.i32 2
  r2 = imul b, two
  return r2
block3:
  c = iconst.i32 77
  return c
block9(d: i32):
  m = iconst.i32 1
  r9 = isub d, m
  return r9
}
func @wide_sw(i64) -> i32 export {
block0(k: i64):
  switch k, block9 [100: block1, 101: block2, 102: block1, 103: block3, 105: block2, 106: block3]
block1:
  r1 = iconst.i32 1
  return r1
block2:
  r2 = iconst.i32 2
  return r2
block3:
  r3 = iconst.i32 3
  return r3
block9:
  r9 = iconst.i32 9
  return r9
}
func @low_sw(i64) -> i32 export {
block0(k: i64):
  switch k, block9 [0: block1, 1: block2, 2: block1, 3: block2]
block1:
  r1 = iconst.i32 1
  return r1
block2:
  r2 = iconst.i32 2
  return r2
block9:
  r9 = iconst.i32 9
  return r9
}
func @sw_count(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  three = iconst.i32 3
  r = urem i, three
  one = iconst.i32 1
  i2 = iadd i, one
  switch r, block1(i2, acc) [0: block3(i2, acc), 1: block1(i2, i2), 2: block4(i2)]
block3(j: i32, a: i32):
  ten = iconst.i32 10
  a2 = iadd a, ten
  jump block1(j, a2)
block4(j4: i32):
  jump block1(j4, acc)
block5:
  return acc
}
func @rot_sum(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  one = iconst.i32 1
  i2 = iadd i, one
  acc2 = iadd acc, i
  jump block1(i2, acc2)
block3:
  return acc
}
func @two_latches(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  one = iconst.i32 1
  i2 = iadd i, one
  two = iconst.i32 2
  r = urem i, two
  brif r, block3, block4
block3:
  acc3 = iadd acc, i
  jump block1(i2, acc3)
block4:
  ten = iconst.i32 10
  acc4 = iadd acc, ten
  jump block1(i2, acc4)
block5:
  return acc
}
func @strlen(i32) -> i32 export {
block0(p: i32):
  jump block1(p)
block1(q: i32):
  c = load.i8 q
  brif c, block2, block3
block2:
  one = iconst.i32 1
  q2 = iadd q, one
  jump block1(q2)
block3:
  r = isub q, p
  return r
}
func @tri_sums(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  jump block1(zero, zero)
block1(i: i32, total: i32):
  done = icmp eq i, n
  brif done, block5, block2
block2:
  jump block3(zero, zero)
block3(j: i32, s: i32):
  inner_done = icmp ugt j, i
  brif inner_done, block4, block6
block6:
  j2 = iadd j, one
  s2 = iadd s, j
  jump block3(j2, s2)
block4:
  i2 = iadd i, one
  t2 = iadd total, s
  jump block1(i2, t2)
block5:
  return total
}
"#);
    for (ty, bits) in [("i8", 8), ("i16", 16), ("i32", 32), ("i64", 64)] {
        for op in ["sdiv", "udiv", "srem", "urem"] {
            writeln!(ir, "func @{op}{bits}({ty}, {ty}) -> {ty} export {{\nblock0(a: {ty}, b: {ty}):\n  r = {op} a, b\n  return r\n}}").unwrap();
        }
    }
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    let rs = crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name("rot_sum").unwrap()).unwrap()).unwrap().code;
    assert!(!rs.contains(&0x0C) && contains(&rs, &[0x49, 0x0D, 0x00]));

    run_in_node("loops-branches-div", &ir, r#"
        assert.equal(e.tri(5), 10); assert.equal(e.tri(100), 4950); assert.equal(e.swap_args(1, 2), 190);
        const at = 1024 * 60;
        const set = v => memory.setInt32(at, v, true);
        set(5); assert.equal(e.load_then_store(at, 9), 5); assert.equal(memory.getInt32(at, true), 9);
        set(5); assert.equal(e.load_chain_then_store(at, 9), 28); assert.equal(memory.getInt32(at, true), 9);
        set(5); assert.equal(e.load_then_call(at), 5); assert.equal(memory.getInt32(at, true), 99);
        set(5); assert.equal(e.load_then_memset(at), 5); assert.equal(memory.getInt32(at, true), 0x07070707);
        assert.equal(e.frame_def(50, 8), 42);
        assert.equal(e.sym_index(0), 3); assert.equal(e.sym_index(2), 5); assert.equal(e.sym_index(-2), 1); assert.equal(e.sym_fixed(), 5);
        assert.equal(e.sum_odd(10), 25); assert.equal(e.sum_odd(0), 0);
        assert.equal(e.narrow_cond(1), 1); assert.equal(e.narrow_cond(256), 0);
        assert.equal(e.narrow_not(256, 3), 3); assert.equal(e.narrow_not(257, 3), 7);
        assert.equal(e.via32(0, 41), 42); assert.throws(() => e.via32(1, 41), WebAssembly.RuntimeError);
        const top = e.aligned(0);
        assert.equal(top % 16, 0); assert.equal(e.aligned(9), 0); assert.equal(e.aligned(0), top);
        const M = (1n << 128n) - 1n;
        const wide = (a, b) => { const d = ((((a + b) & M) * b) - a) & M; return BigInt.asIntN(64, (d >> 64n) ^ (d & 0xFFFFFFFFFFFFFFFFn)); };
        const half = v => [BigInt.asIntN(64, v), BigInt.asIntN(64, v >> 64n)];
        for (const [a, b] of [[1n, 1n], [M, 2n], [0xFFFFFFFFFFFFFFFFn, 0xFFFFFFFFFFFFFFFFn], [0x123456789ABCDEF0FEDCBA9876543210n, 0x0FEDCBA987654321123456789ABCDEFn], [1n << 127n, M]]) {
            assert.equal(e.wide_math(...half(a), ...half(b)), wide(a, b));
        }
        const s = (v, bits) => bits === 64 ? BigInt.asIntN(64, BigInt(v)) : (Number(v) << (32 - bits)) >> (32 - bits);
        const u = (v, bits) => bits === 64 ? BigInt.asUintN(64, BigInt(v)) : Number(BigInt.asUintN(bits, BigInt(v)));
        const arg = (v, bits) => bits === 64 ? BigInt(v) : Number(v);
        for (const bits of [8, 16, 32, 64]) {
            const [sdiv, udiv, srem, urem] = ["sdiv", "udiv", "srem", "urem"].map(n => e[n + bits]);
            const min = -(1n << BigInt(bits - 1));
            for (const f of [sdiv, udiv, srem, urem]) assert.throws(() => f(arg(7, bits), arg(0, bits)), WebAssembly.RuntimeError);
            assert.equal(s(sdiv(arg(-7, bits), arg(2, bits)), bits), s(-3, bits));
            assert.equal(s(srem(arg(-7, bits), arg(2, bits)), bits), s(-1, bits));
            assert.equal(s(sdiv(arg(min, bits), arg(1, bits)), bits), s(min, bits));
            assert.equal(u(udiv(arg(-1, bits), arg(2, bits)), bits), u((1n << BigInt(bits - 1)) - 1n, bits));
            assert.equal(u(urem(arg(-1, bits), arg(16, bits)), bits), u(15, bits));
            assert.equal(s(srem(arg(min, bits), arg(-1, bits)), bits), s(0, bits));
            if (bits >= 32) assert.throws(() => sdiv(arg(min, bits), arg(-1, bits)), WebAssembly.RuntimeError);
        }
        for (const [k, w] of [[0, 11], [1, 40], [2, 11], [3, 77], [4, 20], [5, 77], [6, 21], [7, 19], [-1, 19], [1000, 19]]) assert.equal(e.arms(k, 10, 20), w);
        for (const [k, w] of [[100n, 1], [101n, 2], [102n, 1], [103n, 3], [104n, 9], [105n, 2], [106n, 3], [99n, 9], [-1n, 9], [(1n << 32n) + 100n, 9], [-(1n << 32n) + 103n, 9]]) assert.equal(e.wide_sw(k), w);
        for (const [k, w] of [[0n, 1], [1n, 2], [2n, 1], [3n, 2], [4n, 9], [(1n << 32n), 9]]) assert.equal(e.low_sw(k), w);
        const cnt = n => { let a = 0; for (let i = 0; i < n; i++) { if (i % 3 === 0) a += 10; else if (i % 3 === 1) a = i + 1; } return a; };
        for (const n of [0, 1, 4, 7, 31]) assert.equal(e.sw_count(n), cnt(n));
        for (const n of [0, 1, 2, 10, 100]) assert.equal(e.rot_sum(n), n ? n * (n - 1) / 2 : 0);
        const two = n => { let a = 0; for (let i = 0; i < n; i++) a += i % 2 ? i : 10; return a; };
        for (const n of [0, 1, 7, 30]) assert.equal(e.two_latches(n), two(n));
        for (const str of ["", "a", "hello"]) {
            for (let k = 0; k < str.length; k++) memory.setUint8(at + k, str.charCodeAt(k));
            memory.setUint8(at + str.length, 0);
            assert.equal(e.strlen(at), str.length);
        }
        assert.equal(e.tri_sums(0), 0); assert.equal(e.tri_sums(4), 10); assert.equal(e.tri_sums(10), 165);
    "#);
}

#[test]
fn runtime_i64_pairs_extloads_defer_pack_and_packed_widening() {
    let ir = r#"
func @halves_at_use(i32) -> i32 export {
block0(p: i32):
  w = load.i64 p+8
  lo = trunc.i32 w
  k = iconst.i64 32
  s = ushr w, k
  hi = trunc.i32 s
  r = isub lo, hi
  return r
}
func @halves_before_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  w = load.i64 p
  store x, p
  store x, p+4
  lo = trunc.i32 w
  k = iconst.i64 32
  s = sshr w, k
  hi = trunc.i32 s
  r = isub lo, hi
  return r
}
func @halves_in_other_blocks(i32, i32) -> i32 export {
block0(p: i32, c: i32):
  w = load.i64 p
  store c, p
  brif c, block1, block2
block1:
  lo = trunc.i32 w
  return lo
block2:
  k = iconst.i64 32
  s = ushr w, k
  hi = trunc.i32 s
  return hi
}
func @pack_store(i32, i32, i32) export {
block0(p: i32, a: i32, b: i32):
  wa = uext.i64 a
  wb = uext.i64 b
  k = iconst.i64 32
  sb = ishl wb, k
  w = bor sb, wa
  store w, p+4
  return
}
func @pack_const_store(i32, i32) export {
block0(p: i32, a: i32):
  wa = uext.i64 a
  hi = iconst.i64 30064771072
  w = bor wa, hi
  store w, p
  return
}
func @pack_forward(i32, i32) -> i32 export {
block0(a: i32, b: i32):
  wa = uext.i64 a
  wb = uext.i64 b
  k = iconst.i64 32
  sb = ishl wb, k
  w = bor wa, sb
  lo = trunc.i32 w
  s = ushr w, k
  hi = trunc.i32 s
  r = isub lo, hi
  return r
}
func @pack_kept(i32, i32) -> i64 export {
block0(a: i32, b: i32):
  wa = uext.i64 a
  wb = uext.i64 b
  k = iconst.i64 32
  sb = ishl wb, k
  w = bor wa, sb
  lo = trunc.i32 w
  wl = uext.i64 lo
  r = iadd w, wl
  return r
}
func @multi_use_load_then_store(i32, i32) -> i32 export {
block0(p: i32, x: i32):
  old = load.i32 p
  two = iadd old, old
  store x, p
  r = iadd two, old
  return r
}
func @load_fed_multi_use(i32, i32, i32) -> i32 export {
block0(p: i32, x: i32, q: i32):
  old = load.i32 p
  one = iconst.i32 1
  t = iadd old, one
  store x, p
  store t, q
  return t
}
func @half_load_fed_multi_use(i32, i32, i32) -> i32 export {
block0(p: i32, x: i32, q: i32):
  w = load.i64 p
  lo = trunc.i32 w
  one = iconst.i32 1
  t = iadd lo, one
  store x, p
  store t, q
  return t
}
func @pack_large_offset(i32, i32, i32) export {
block0(base: i32, a: i32, b: i32):
  s = iconst.i64 32
  a64 = uext.i64 a
  b64 = uext.i64 b
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, base+2147483646
  return
}
func @pack_shifted_halves(i32, i32, i32, i32) export {
block0(p: i32, a: i32, b: i32, n: i32):
  s = iconst.i64 32
  la = ishl a, n
  lb = ishl b, n
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, p
  return
}
func @pack_stored_twice(i32, i32, i32) export {
block0(p: i32, a: i32, n: i32):
  la = ishl a, n
  lb = ushr a, n
  s = iconst.i64 32
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, p
  one = iconst.i32 1
  store one, p+16
  store w, p+8
  return
}
func @pack_stored_in_a_branch(i32, i32, i32, i32) export {
block0(p: i32, a: i32, n: i32, c: i32):
  la = ishl a, n
  lb = ushr a, n
  s = iconst.i64 32
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  brif c, block1, block2
block1:
  store w, p
  return
block2:
  store w, p+8
  return
}
func @pack_halves_read_in_a_branch(i32, i32, i32, i32) -> i32 export {
block0(p: i32, a: i32, n: i32, c: i32):
  s = iconst.i64 32
  la = ishl a, n
  lb = ushr a, n
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, p
  brif c, block1, block2
block1:
  lo = trunc.i32 w
  return lo
block2:
  t = ushr w, s
  hi = trunc.i32 t
  return hi
}
func @pack_in_a_loop(i32, i32, i32) export {
block0(p: i32, a: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  s = iconst.i64 32
  la = ishl a, i
  lb = iadd a, i
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  eight = iconst.i32 8
  off = imul i, eight
  q = iadd p, off
  store w, q
  one = iconst.i32 1
  i2 = iadd i, one
  done = icmp eq i2, n
  brif done, block2, block1(i2)
block2:
  return
}
func @pack_shifted_lanes(i32, i32, i32) export {
block0(p: i32, q: i32, n: i32):
  v = load.v128 p
  a = extractlane.i32x4 v, 0
  b = extractlane.i32x4 v, 1
  la = ishl a, n
  lb = sshr b, n
  s = iconst.i64 32
  a64 = uext.i64 la
  b64 = uext.i64 lb
  bhi = ishl b64, s
  w = bor a64, bhi
  store w, q
  return
}
func @s8(i32) -> i32 export {
block0(p: i32):
  x = load.i8 p
  y = sext.i32 x
  return y
}
func @s8cmp(i32, i32) -> i32 export {
block0(p: i32, q: i32):
  x = load.i8 p
  y = load.i8 q
  c = icmp slt x, y
  r = uext.i32 c
  return r
}
func @u16_64(i32) -> i64 export {
block0(p: i32):
  x = load.i16 p
  y = uext.i64 x
  return y
}
func @s16_64(i32) -> i64 export {
block0(p: i32):
  x = load.i16 p
  y = sext.i64 x
  return y
}
func @s32_64(i32) -> i64 export {
block0(p: i32):
  x = load.i32 p
  y = sext.i64 x
  return y
}
func @u32_64(i32) -> i64 export {
block0(p: i32):
  x = load.i32 p
  y = uext.i64 x
  return y
}
func @s8_f64(i32) -> f64 export {
block0(p: i32):
  x = load.i8 p
  y = stof.f64 x
  return y
}
func @pack_dup(i32) -> i64 export {
block0(p: i32):
  x = load.i32 p
  lo = uext.i64 x
  s = iconst.i64 32
  hi = ishl lo, s
  r = bor lo, hi
  return r
}
func @st8(i32, i64) export {
block0(p: i32, x: i64):
  t = trunc.i8 x
  store t, p
  return
}
func @st16(i32, i64) export {
block0(p: i32, x: i64):
  t = trunc.i16 x
  store t, p+2
  return
}
func @st32(i32, i64) export {
block0(p: i32, x: i64):
  t = trunc.i32 x
  store t, p+4
  return
}
func @packed_widen(i32) -> i64 export {
block0(p: i32):
  raw = load.i64 p
  packed = splat.i64x2 raw
  zero = vconst 0, 0
  wide = shuffle packed, zero, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 16, 17, 18, 19]
  squares = vimul.i64x2 wide, wide
  totals = viadd.i64x2 squares, wide
  sum = vreduce_iadd.i64x2 totals
  return sum
}
"#;
    // Volatile store of a packed i64 stays i64.store (0x37); packed_widen uses load64_splat + extmul_low.
    let vol = lowered("func @vol_pack(i32, i32, i32) export {\nblock0(p: i32, a: i32, b: i32):\n  s = iconst.i64 32\n  a64 = uext.i64 a\n  b64 = uext.i64 b\n  bhi = ishl b64, s\n  w = bor a64, bhi\n  store volatile w, p\n  return\n}\n").code;
    assert!(vol.contains(&0x37) && !vol.contains(&0x36));
    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    let pw = crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name("packed_widen").unwrap()).unwrap()).unwrap().code;
    assert!(contains(&pw, &[0xfd, 0x0a, 0, 0]) && contains(&pw, &[0xfd, 0xc9, 0x01]) && contains(&pw, &[0xfd, 0xde, 0x01]));

    run_in_node("pairs-pack-extload", ir, r#"
        const p = 1024 * 60, q = p + 16;
        memory.setInt32(p + 8, 50, true); memory.setInt32(p + 12, 8, true);
        assert.equal(e.halves_at_use(p), 42);
        memory.setInt32(p, 50, true); memory.setInt32(p + 4, -8, true);
        assert.equal(e.halves_before_store(p, 1), 58);
        assert.equal(memory.getInt32(p, true), 1); assert.equal(memory.getInt32(p + 4, true), 1);
        memory.setInt32(p, 5, true); memory.setInt32(p + 4, 6, true); assert.equal(e.halves_in_other_blocks(p, 1), 5);
        memory.setInt32(p, 5, true); memory.setInt32(p + 4, 6, true); assert.equal(e.halves_in_other_blocks(p, 0), 6);
        e.pack_store(p, 0x11223344, -2);
        assert.equal(memory.getInt32(p + 4, true), 0x11223344); assert.equal(memory.getInt32(p + 8, true), -2);
        e.pack_const_store(p, -5);
        assert.equal(memory.getInt32(p, true), -5); assert.equal(memory.getInt32(p + 4, true), 7);
        assert.equal(e.pack_forward(50, 8), 42);
        assert.equal(e.pack_kept(3, 1), (1n << 32n) + 6n);
        memory.setInt32(p, 5, true); assert.equal(e.multi_use_load_then_store(p, 9), 15); assert.equal(memory.getInt32(p, true), 9);
        memory.setInt32(p, 5, true); assert.equal(e.load_fed_multi_use(p, 9, q), 6); assert.equal(memory.getInt32(q, true), 6);
        memory.setBigInt64(p, 0x1122334400000005n, true); assert.equal(e.half_load_fed_multi_use(p, 9, q), 6); assert.equal(memory.getInt32(q, true), 6);
        const base = (p - 2147483646) | 0;
        memory.setBigInt64(p, 0n, true); e.pack_large_offset(base, 0x12345678, 0x9abcdef0 | 0);
        assert.equal(memory.getUint32(p, true), 0x12345678); assert.equal(memory.getUint32(p + 4, true), 0x9abcdef0);
        e.pack_shifted_halves(p, -2, 1, 3); assert.equal(memory.getInt32(p, true), -16); assert.equal(memory.getInt32(p + 4, true), 8);
        e.pack_stored_twice(p, -2, 3);
        for (const o of [0, 8]) { assert.equal(memory.getInt32(p + o, true), -16); assert.equal(memory.getInt32(p + o + 4, true), 0x1fffffff); }
        for (const c of [1, 0]) { const at = c ? p : p + 8; memory.setBigInt64(at, 0n, true); e.pack_stored_in_a_branch(p, -2, 3, c); assert.equal(memory.getInt32(at, true), -16); assert.equal(memory.getInt32(at + 4, true), 0x1fffffff); }
        assert.equal(e.pack_halves_read_in_a_branch(p, 0x81, 4, 1), 0x810);
        assert.equal(e.pack_halves_read_in_a_branch(p, 0x81, 4, 0), 0x8);
        e.pack_in_a_loop(p, 3, 3);
        for (let i = 0; i < 3; i++) { assert.equal(memory.getInt32(p + 8 * i, true), 3 << i); assert.equal(memory.getInt32(p + 8 * i + 4, true), 3 + i); }
        memory.setInt32(p, -2, true); memory.setInt32(p + 4, -64, true); e.pack_shifted_lanes(p, q, 3);
        assert.equal(memory.getInt32(q, true), -16); assert.equal(memory.getInt32(q + 4, true), -8);
        memory.setBigInt64(p, 0x80F1_7FFE_8000_00FFn, true);
        assert.equal(e.s8(p), -1); assert.equal(e.s8(p + 1), 0);
        assert.equal(e.s8cmp(p, p + 1), 1); assert.equal(e.s8cmp(p + 1, p), 0);
        assert.equal(e.u16_64(p + 4), 0x7FFEn); assert.equal(e.s16_64(p + 6), BigInt.asIntN(16, 0x80F1n));
        assert.equal(e.s32_64(p + 4), BigInt.asIntN(32, 0x80F1_7FFEn)); assert.equal(e.u32_64(p + 4), 0x80F1_7FFEn);
        assert.equal(e.s8_f64(p), -1); assert.equal(e.pack_dup(p + 4), BigInt.asIntN(64, 0x80F1_7FFE_80F1_7FFEn));
        memory.setBigInt64(p, 0n, true); e.st8(p, 0x1234_5678_9ABC_DEF0n); e.st16(p, -2n); e.st32(p, 0x7777_8888_9999_AAAAn);
        assert.equal(memory.getBigInt64(p, true), BigInt.asIntN(64, 0x9999_AAAA_FFFE_00F0n));
        for (const at of [memory.byteLength - 9, memory.byteLength - 8]) {
            memory.setUint32(at, 0xffffffff, true); memory.setUint32(at + 4, 0x80000001, true);
            assert.equal(e.packed_widen(at), BigInt.asIntN(64, 0xffffffffn ** 2n + 0x80000001n ** 2n + 0x17fffffffn + 1n));
        }
    "#);
}

#[test]
fn runtime_multivalue_merges_frames_folded_addr_memgrow_and_stubs() {
    let ir = format!(r#"
decl @__forge_is_constant_i32(i32) -> i32 import
decl @__forge_wasm_memory_size() -> i32 import
decl @__forge_wasm_memory_grow(i32) -> i32 import
{}
func @fill(i32, i32) export {{
block0(p: i32, n: i32):
  store n, p+12
  return
}}
func @divmod(i32, i32) -> i32, i32 local {{
block0(a: i32, b: i32):
  q = udiv a, b
  r = urem a, b
  return q, r
}}
func @wide_mv(i64, i64) -> i128, i8 local {{
block0(lo: i64, hi: i64):
  a = uext.i128 lo
  b = uext.i128 hi
  s = iconst.i128 64
  c = ishl b, s
  w = bor a, c
  k = iconst.i8 -3
  return w, k
}}
func @mix(i32, i32) -> i32 export {{
block0(a: i32, b: i32):
  q, r = call @divmod(a, b)
  t = iconst.i32 1000
  u = imul q, t
  v = iadd u, r
  return v
}}
func @wide_hi(i64, i64) -> i64 export {{
block0(lo: i64, hi: i64):
  w, k = call @wide_mv(lo, hi)
  s = iconst.i128 64
  h = ushr w, s
  t = trunc.i64 h
  x = sext.i64 k
  r = iadd t, x
  return r
}}
func @via_table(i32, i32) -> i32 export {{
  sig0 = (i32, i32) -> i32, i32
block0(a: i32, b: i32):
  f = symbol_addr @divmod
  q, r = call_indirect sig0, f(a, b)
  t = iconst.i32 1000
  u = imul q, t
  v = iadd u, r
  return v
}}
func @dist2(f64, f64, f64, f64) -> f64 export {{
block0(x0: f64, y0: f64, x1: f64, y1: f64):
  dx = fsub x1, x0
  dy = fsub y1, y0
  a = fmul dx, dx
  b = fmul dy, dy
  r = fadd a, b
  return r
}}
func @mixed(i32, i32, i32) -> i32 export {{
block0(p: i32, a: i32, b: i32):
  x = load.i32 p
  s = iadd x, a
  t = isub x, b
  u = imul s, t
  y = iadd u, x
  store y, p
  return y
}}
func @scan_loop(i32, i32) -> i32 export {{
block0(start: i32, end: i32):
  z = iconst.i32 0
  c0 = icmp ne start, end
  brif c0, block1(start, z), block4(z)
block1(ptr: i32, hits: i32):
  k12 = iconst.i32 12
  next = iadd ptr, k12
  val = load.i32 notrap next-12
  len = load.i32 notrap next-8
  k11 = iconst.i32 11
  is11 = icmp eq len, k11
  brif is11, block2, block3
block2:
  hits2 = iadd hits, val
  c2 = icmp ne next, end
  brif c2, block1(next, hits2), block4(hits2)
block3:
  c3 = icmp ne next, end
  brif c3, block1(next, hits), block4(hits)
block4(res: i32):
  return res
}}
func @multi_arm_copy(i32, i32) -> i32 export {{
block0(cur: i32, dst: i32):
  k12 = iconst.i32 12
  next = iadd cur, k12
  src = load.i32 notrap next-8
  len = load.i32 notrap next-4
  k16 = iconst.i32 16
  big = icmp ugt len, k16
  brif big, block1, block2
block1:
  memcpy dst, src, len
  jump block5(next)
block2:
  k8 = iconst.i32 8
  med = icmp uge len, k8
  brif med, block3, block4
block3:
  w = load.i64 src
  store w, dst
  jump block5(next)
block4:
  b = load.i8 src
  store b, dst
  jump block5(next)
block5(out: i32):
  return out
}}
func @tree_folded_load(i32, i32) -> i32 export {{
block0(p: i32, flag: i32):
  k12 = iconst.i32 12
  next = iadd p, k12
  x = load.i32 notrap next-8
  y = iadd x, flag
  k1 = iconst.i32 1
  cond = icmp eq y, k1
  brif cond, block1, block2
block1:
  k100 = iconst.i32 100
  r1 = iadd next, k100
  return r1
block2:
  k200 = iconst.i32 200
  r2 = iadd next, k200
  return r2
}}
func @brif_cond_folded_load(i32) -> i32 export {{
block0(p: i32):
  k12 = iconst.i32 12
  next = iadd p, k12
  tag = load.i32 notrap next-8
  brif tag, block1, block2
block1:
  k1 = iconst.i32 1
  r1 = iadd next, k1
  return r1
block2:
  k2 = iconst.i32 2
  r2 = iadd next, k2
  return r2
}}
func @frame_folded_multi_use(i32, i32) -> i32 export {{
  ss0 = slot 16 align 4
block0(val: i32, flag: i32):
  base = stack_addr ss0
  k4 = iconst.i32 4
  addr = iadd base, k4
  store notrap val, addr
  got = load.i32 notrap addr
  brif flag, block1, block2
block1:
  x = load.i32 addr
  r1 = iadd x, got
  return r1
block2:
  y = load.i32 addr
  k10 = iconst.i32 10
  r2 = iadd y, k10
  return r2
}}
func @self_store_and_misc(i32, i32) -> i32 export {{
block0(p: i32, x: i32):
  k8 = iconst.i32 8
  v = iadd p, k8
  store notrap v, v-8
  c = iadd x, k8
  _q = call @__forge_is_constant_i32(c)
  k1 = iconst.i32 1
  d = iadd x, k1
  switch d, block1(v) [0: block1(v), 1: block1(v)]
block1(out: i32):
  return out
}}
func @hidden_base(i32, i32, i32) -> i32 export {{
block0(p: i32, q: i32, c: i32):
  x = iadd p, q
  k8 = iconst.i32 8
  v = iadd x, k8
  brif c, block1(v), block2
block1(out: i32):
  return out
block2:
  l = load.i32 notrap v
  return l
}}
func @mem_size() -> i32 export {{
block0:
  n = call @__forge_wasm_memory_size()
  return n
}}
func @grow_then_size(i32) -> i32 export {{
block0(d: i32):
  old = call @__forge_wasm_memory_grow(d)
  now = call @__forge_wasm_memory_size()
  k16 = iconst.i32 16
  hi = ishl old, k16
  r = bor hi, now
  return r
}}
func @nested_tm(i32, i32) -> i32 export {{
block0(a: i32, b: i32):
  brif a, block1, block4
block1:
  brif b, block2, block3
block2:
  k = iconst.i32 10
  s = iadd a, k
  jump block5(s)
block3:
  m = imul a, b
  t = iconst.i32 3
  u = iadd m, t
  jump block5(u)
block4:
  z = iconst.i32 99
  jump block5(z)
block5(r: i32):
  q = imul r, r
  return q
}}
func @wide_tm(i32, i64) -> f64 export {{
block0(sel: i32, x: i64):
  switch sel, block4 [0: block1, 1: block2, 2: block3]
block1:
  c1 = iconst.i64 5
  y1 = iadd x, c1
  jump block5(y1)
block2:
  c2 = iconst.i64 3
  y2 = imul x, c2
  jump block5(y2)
block3:
  y3 = iconst.i64 -1
  jump block5(y3)
block4:
  y4 = iconst.i64 1000
  jump block5(y4)
block5(v: i64):
  f = stof.f64 v
  h = fconst.f64 0x3FE0000000000000
  g = fmul f, h
  return g
}}
func @lt_rhs(i32, i32) -> i32 export {{
block0(a: i32, b: i32):
  one = iconst.i32 1
  b2 = iadd b, one
  c = icmp slt a, b2
  r = uext.i32 c
  return r
}}
func @add_rhs(i32, i32, i32) -> i32 export {{
block0(a: i32, b: i32, p: i32):
  store a, p
  one = iconst.i32 1
  b2 = iadd b, one
  r = iadd a, b2
  return r
}}
func @bump(i32) -> i32 export {{
block0(p: i32):
  v = load.i32 p
  one = iconst.i32 1
  v2 = iadd v, one
  store v2, p
  return v2
}}
func @defer_into_store(i32, i32) export {{
block0(p: i32, out: i32):
  r = call @bump(p)
  store r, out
  return
}}
func @no_defer_across_load(i32) -> i32 export {{
block0(p: i32):
  r = call @bump(p)
  after = load.i32 p
  ten = iconst.i32 10
  s = imul after, ten
  ans = iadd s, r
  return ans
}}
func @stub_merge(i32, i32) -> i32 export {{
block0(a: i32, b: i32):
  c0 = iconst.i32 0
  c1 = iconst.i32 1
  c2 = iconst.i32 2
  c10 = iconst.i32 10
  c20 = iconst.i32 20
  t0 = icmp eq a, c0
  brif t0, block3(c10, c20), block1
block1:
  t1 = icmp eq a, c1
  brif t1, block3(c10, c20), block2
block2:
  t2 = icmp eq a, c2
  brif t2, block3(c10, c20), block4
block4:
  x = iadd a, b
  jump block3(x, b)
block3(p: i32, q: i32):
  s = iadd p, q
  return s
}}
func @fold_if_guard(i32, i32) -> i32 export {{
block0(a: i32, b: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  two = iconst.i32 2
  c1 = icmp eq a, zero
  brif c1, block1, block2
block1:
  c2 = icmp eq b, zero
  brif c2, block3(one), block4
block2:
  c3 = icmp eq b, one
  brif c3, block3(two), block4
block4:
  s = iadd a, b
  jump block3(s)
block3(v: i32):
  return v
}}
func @dec_u8(i8) -> i8 export {{
block0(x: i8):
  c = iconst.i8 255
  r = iadd x, c
  return r
}}
"#, DEFERRED_FRAME_IR.replace("decl @fill(i32, i32) import\n", ""));

    let m = forge_ir::parse::parse_module(&format!("ptr32\n{ir}")).unwrap();
    let code_of = |n: &str| crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name(n).unwrap()).unwrap()).unwrap().code;
    assert!(!code_of("dist2").contains(&0x21));
    assert_eq!(declared_locals(&code_of("lt_rhs")), 0);
    assert_eq!(declared_locals(&code_of("defer_into_store")), 0);
    assert!(contains(&code_of("dec_u8"), &[0x41, 0x7F, 0x6A]));
    assert_eq!(code_of("stub_merge").windows(2).filter(|w| *w == [0x41, 0x0A]).count(), 1);

    run_in_node("mv-merges-stubs", &ir, r#"
        assert.equal(e.mix(47, 5), 9002); assert.equal(e.via_table(47, 5), 9002);
        assert.equal(e.via_table(1000, 7), 142006); assert.equal(e.wide_hi(1n, 5n), 2n);
        assert.throws(() => e.mix(1, 0), WebAssembly.RuntimeError);
        assert.equal(e.dist2(1, 2, 4, 6), 25);
        const at = 1024 * 60;
        memory.setInt32(at, 7, true); assert.equal(e.mixed(at, 3, 2), 57); assert.equal(memory.getInt32(at, true), 57);
        const base = 1024 * 48;
        for (const [o, v] of [[0, 10], [4, 6], [12, 42], [16, 11], [24, 99], [28, 3]]) memory.setInt32(base + o, v, true);
        assert.equal(e.scan_loop(base, base + 36), 42);
        memory.setInt32(base + 16, 5, true); assert.equal(e.scan_loop(base, base + 36), 0);
        const rec = 1024 * 50, src = 1024 * 52, dst = 1024 * 54;
        for (let i = 0; i < 24; i++) memory.setUint8(src + i, 0x30 + i);
        memory.setInt32(rec + 4, src, true);
        for (const len of [20, 8, 3]) { memory.setInt32(rec + 8, len, true); assert.equal(e.multi_arm_copy(rec, dst), rec + 12); assert.equal(memory.getUint8(dst), 0x30); }
        const p = 1024 * 56;
        memory.setInt32(p + 4, 0, true);
        assert.equal(e.tree_folded_load(p, 1), p + 112); assert.equal(e.tree_folded_load(p, 0), p + 212);
        assert.equal(e.brif_cond_folded_load(p), p + 14);
        memory.setInt32(p + 4, 1, true); assert.equal(e.brif_cond_folded_load(p), p + 13);
        assert.equal(e.frame_folded_multi_use(7, 1), 14); assert.equal(e.frame_folded_multi_use(7, 0), 17);
        const q = 1024 * 58;
        assert.equal(e.self_store_and_misc(q, 5), q + 8); assert.equal(memory.getInt32(q, true), q + 8);
        memory.setInt32(rec + 24, 777, true);
        assert.equal(e.hidden_base(rec, 16, 1), rec + 24); assert.equal(e.hidden_base(rec, 16, 0), 777);
        assert.equal(e.nested_tm(5, 1), 225); assert.equal(e.nested_tm(5, 0), 9); assert.equal(e.nested_tm(0, 7), 9801);
        assert.equal(e.wide_tm(0, 7n), 6); assert.equal(e.wide_tm(1, 7n), 10.5); assert.equal(e.wide_tm(2, 7n), -0.5); assert.equal(e.wide_tm(9, 7n), 500);
        const sp = e.__stack_pointer.value;
        for (let i = 0; i < 2000; i++) { assert.equal(e.slow(-3), -3); assert.equal(e.slow(i), i); assert.equal(e.exit(-5), -4); assert.equal(e.exit(i), i + 1); }
        assert.equal(e.__stack_pointer.value, sp);
        assert.equal(e.lt_rhs(5, 5), 1); assert.equal(e.lt_rhs(6, 5), 0); assert.equal(e.lt_rhs(-10, -11), 0); assert.equal(e.lt_rhs(-11, -11), 1);
        assert.equal(e.add_rhs(7, 3, at), 11); assert.equal(memory.getInt32(at, true), 7);
        memory.setInt32(at, 41, true); e.defer_into_store(at, at + 4);
        assert.equal(memory.getInt32(at, true), 42); assert.equal(memory.getInt32(at + 4, true), 42);
        assert.equal(e.no_defer_across_load(at), 43 * 10 + 43);
        for (const [a, b, w] of [[0, 99, 30], [1, 99, 30], [2, 99, 30], [5, 7, 19]]) assert.equal(e.stub_merge(a, b), w);
        for (const [a, b, w] of [[0, 0, 1], [0, 5, 5], [3, 1, 2], [3, 4, 7]]) assert.equal(e.fold_if_guard(a, b), w);
        assert.equal(e.dec_u8(0) & 0xff, 255); assert.equal(e.dec_u8(42) & 0xff, 41);
        const before = e.mem_size();
        assert.ok(before > 0);
        assert.equal(e.grow_then_size(2), (before << 16) | (before + 2));
        assert.equal(e.mem_size(), before + 2);
        assert.equal(e.grow_then_size(70000), (-1 << 16) | (before + 2));
    "#);
}

#[test]
fn const_i128_shifts_avoid_branches_and_match_runtime() {
    for op_name in ["ishl", "ushr", "sshr"] {
        for amt in [0, 1, 17, 63, 64, 65, 100, 127] {
            let c = lowered(&format!("func @f(i128) -> i128 export {{\nblock0(x: i128):\n  k = iconst.i128 {amt}\n  r = {op_name} x, k\n  return r\n}}\n")).code;
            assert!(!c.contains(&0x04) && !c.contains(&0x0C), "{op_name} {amt}: {c:02x?}");
        }
    }
    let mut ir = String::new();
    for (name, op_name, hi_half, amts) in [
        ("shl_lo", "ishl", false, &[0, 17, 64, 99, 127][..]),
        ("shl_hi", "ishl", true, &[0, 17, 64, 99, 127][..]),
        ("sshr_lo", "sshr", false, &[0, 17, 64, 99, 127][..]),
        ("sshr_hi", "sshr", true, &[0, 17, 64, 99, 127][..]),
        ("ushr_lo", "ushr", false, &[17, 64, 99, 127][..]),
    ] {
        let last = amts.len();
        let arms: Vec<String> = (0..last - 1).map(|i| format!("{i}: block{}", i + 1)).collect();
        writeln!(ir, "func @{name}(i64, i64, i32) -> i64 export {{\nblock0(lo: i64, hi: i64, which: i32):\n  wlo = uext.i128 lo\n  whi = uext.i128 hi\n  c64 = iconst.i128 64\n  sh = ishl whi, c64\n  x = bor wlo, sh\n  switch which, block{last} [{}]", arms.join(", ")).unwrap();
        for (i, &amt) in amts.iter().enumerate() {
            writeln!(ir, "block{}:\n  k{i} = iconst.i128 {amt}\n  r{i} = {op_name} x, k{i}\n  jump block{}(r{i})", i + 1, last + 1).unwrap();
        }
        writeln!(ir, "block{}(v: i128):", last + 1).unwrap();
        if hi_half {
            ir.push_str("  shifted = ushr v, c64\n  out = trunc.i64 shifted\n  return out\n}\n");
        } else {
            ir.push_str("  out = trunc.i64 v\n  return out\n}\n");
        }
    }
    run_in_node("const-i128-shifts", &ir, r#"
        const mask64 = (1n << 64n) - 1n, mask128 = (1n << 128n) - 1n, toI64 = x => BigInt.asIntN(64, x);
        const cases = [[0x0123456789abcdefn, -0x0fedcba987654321n], [0x123456789abcdef1n, 0x0fedcba987654321n], [-1n, -1n], [1n, 0n]];
        const amts = [0n, 17n, 64n, 99n, 127n];
        for (const [lo, hi] of cases) {
            const u128 = ((hi & mask64) << 64n) | (lo & mask64), s128 = BigInt.asIntN(128, u128);
            for (let i = 0; i < amts.length; i++) {
                const k = amts[i], shl = (u128 << k) & mask128, sshr = (s128 >> k) & mask128;
                assert.equal(e.shl_lo(lo, hi, i), toI64(shl)); assert.equal(e.shl_hi(lo, hi, i), toI64(shl >> 64n));
                assert.equal(e.sshr_lo(lo, hi, i), toI64(sshr)); assert.equal(e.sshr_hi(lo, hi, i), toI64(sshr >> 64n));
            }
            for (let i = 0; i < 4; i++) assert.equal(e.ushr_lo(lo, hi, i), toI64(u128 >> [17n, 64n, 99n, 127n][i]));
        }
    "#);
}

// ------------------------------------------------------------------ SIMD128 & Relaxed SIMD

const RELAXED_SIMD: [(&str, u32, [u8; 3], usize); 20] = [
    ("relaxed_swizzle", op::FD_I8X16_RELAXED_SWIZZLE, [0xFD, 0x80, 0x02], 2),
    ("relaxed_trunc_f32x4_s", op::FD_I32X4_RELAXED_TRUNC_F32X4_S, [0xFD, 0x81, 0x02], 1),
    ("relaxed_trunc_f32x4_u", op::FD_I32X4_RELAXED_TRUNC_F32X4_U, [0xFD, 0x82, 0x02], 1),
    ("relaxed_trunc_f64x2_s_zero", op::FD_I32X4_RELAXED_TRUNC_F64X2_S_ZERO, [0xFD, 0x83, 0x02], 1),
    ("relaxed_trunc_f64x2_u_zero", op::FD_I32X4_RELAXED_TRUNC_F64X2_U_ZERO, [0xFD, 0x84, 0x02], 1),
    ("relaxed_madd_f32x4", op::FD_F32X4_RELAXED_MADD, [0xFD, 0x85, 0x02], 3),
    ("relaxed_nmadd_f32x4", op::FD_F32X4_RELAXED_NMADD, [0xFD, 0x86, 0x02], 3),
    ("relaxed_madd_f64x2", op::FD_F64X2_RELAXED_MADD, [0xFD, 0x87, 0x02], 3),
    ("relaxed_nmadd_f64x2", op::FD_F64X2_RELAXED_NMADD, [0xFD, 0x88, 0x02], 3),
    ("relaxed_laneselect_i8x16", op::FD_I8X16_RELAXED_LANESELECT, [0xFD, 0x89, 0x02], 3),
    ("relaxed_laneselect_i16x8", op::FD_I16X8_RELAXED_LANESELECT, [0xFD, 0x8A, 0x02], 3),
    ("relaxed_laneselect_i32x4", op::FD_I32X4_RELAXED_LANESELECT, [0xFD, 0x8B, 0x02], 3),
    ("relaxed_laneselect_i64x2", op::FD_I64X2_RELAXED_LANESELECT, [0xFD, 0x8C, 0x02], 3),
    ("relaxed_min_f32x4", op::FD_F32X4_RELAXED_MIN, [0xFD, 0x8D, 0x02], 2),
    ("relaxed_max_f32x4", op::FD_F32X4_RELAXED_MAX, [0xFD, 0x8E, 0x02], 2),
    ("relaxed_min_f64x2", op::FD_F64X2_RELAXED_MIN, [0xFD, 0x8F, 0x02], 2),
    ("relaxed_max_f64x2", op::FD_F64X2_RELAXED_MAX, [0xFD, 0x90, 0x02], 2),
    ("relaxed_q15mulr_s", op::FD_I16X8_RELAXED_Q15MULR_S, [0xFD, 0x91, 0x02], 2),
    ("relaxed_dot_i8x16_i7x16_s", op::FD_I16X8_RELAXED_DOT_I8X16_I7X16_S, [0xFD, 0x92, 0x02], 2),
    ("relaxed_dot_i8x16_i7x16_add_s", op::FD_I32X4_RELAXED_DOT_I8X16_I7X16_ADD_S, [0xFD, 0x93, 0x02], 3),
];

#[test]
fn simd128_and_relaxed_simd_imports_are_the_instructions() {
    use forge_ir::wasm_intrinsic::{WASM_INTRINSIC_PREFIX, WASM_INTRINSICS, WasmIntrinsicKind, lookup};
    let simd128: [(&str, u32, &[u8], usize, bool); 16] = [
        ("v128_any_true", op::FD_V128_ANY_TRUE, &[0xFD, 0x53], 1, true),
        ("i8x16_all_true", op::FD_I8X16_ALL_TRUE, &[0xFD, 0x63], 1, true),
        ("i8x16_avgr_u", op::FD_I8X16_AVGR_U, &[0xFD, 0x7B], 2, false),
        ("i16x8_extadd_pairwise_i8x16_s", op::FD_I16X8_EXTADD_PAIRWISE_I8X16_S, &[0xFD, 0x7C], 1, false),
        ("i16x8_extadd_pairwise_i8x16_u", op::FD_I16X8_EXTADD_PAIRWISE_I8X16_U, &[0xFD, 0x7D], 1, false),
        ("i32x4_extadd_pairwise_i16x8_s", op::FD_I32X4_EXTADD_PAIRWISE_I16X8_S, &[0xFD, 0x7E], 1, false),
        ("i32x4_extadd_pairwise_i16x8_u", op::FD_I32X4_EXTADD_PAIRWISE_I16X8_U, &[0xFD, 0x7F], 1, false),
        ("i16x8_all_true", op::FD_I16X8_ALL_TRUE, &[0xFD, 0x83, 0x01], 1, true),
        ("i16x8_avgr_u", op::FD_I16X8_AVGR_U, &[0xFD, 0x9B, 0x01], 2, false),
        ("i32x4_all_true", op::FD_I32X4_ALL_TRUE, &[0xFD, 0xA3, 0x01], 1, true),
        ("i32x4_dot_i16x8_s", op::FD_I32X4_DOT_I16X8_S, &[0xFD, 0xBA, 0x01], 2, false),
        ("i64x2_all_true", op::FD_I64X2_ALL_TRUE, &[0xFD, 0xC3, 0x01], 1, true),
        ("f32x4_min", op::FD_F32X4_MIN, &[0xFD, 0xE8, 0x01], 2, false),
        ("f32x4_max", op::FD_F32X4_MAX, &[0xFD, 0xE9, 0x01], 2, false),
        ("f64x2_min", op::FD_F64X2_MIN, &[0xFD, 0xF4, 0x01], 2, false),
        ("f64x2_max", op::FD_F64X2_MAX, &[0xFD, 0xF5, 0x01], 2, false),
    ];
    assert_eq!(WASM_INTRINSICS.iter().filter(|i| matches!(i.kind, WasmIntrinsicKind::Simd128 { .. })).count(), simd128.len());
    assert_eq!(WASM_INTRINSICS.iter().filter(|i| matches!(i.kind, WasmIntrinsicKind::RelaxedSimd { .. })).count(), RELAXED_SIMD.len());

    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let check_intr = |name: &str, bytes: &[u8], arity: usize, ret_i32: bool, relaxed: bool| {
        let sym = format!("{WASM_INTRINSIC_PREFIX}{name}");
        let ret = if ret_i32 { "i32" } else { "v128" };
        let tys = vec!["v128"; arity].join(", ");
        let params: Vec<_> = (0..arity).map(|k| format!("a{k}: v128")).collect();
        let args: Vec<_> = (0..arity).map(|k| format!("a{k}")).collect();
        let ir = format!("ptr32\ndecl @{sym}({tys}) -> {ret} import\nfunc @f({tys}) -> {ret} export {{\nblock0({}):\n  r = call @{sym}({})\n  return r\n}}\n", params.join(", "), args.join(", "));
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cf = crate::lower::compile_function(&m.decls, m.body(id).unwrap()).unwrap();
        let mut want = vec![0x00];
        for k in 0..arity {
            want.extend([0x20, k as u8]);
        }
        want.extend_from_slice(bytes);
        want.push(0x0B);
        assert_eq!((&cf.code, cf.relocs.is_empty()), (&want, true), "{name}");
        let want_f = if relaxed { WasmFeatures::SIMD128 | WasmFeatures::RELAXED_SIMD } else { WasmFeatures::SIMD128 };
        assert_eq!(features_used(&cf), want_f, "{name}");
        let obj = object::write(&triple, &m.decls, &[(id, cf)], None).unwrap();
        let parsed = parse_wasm(&obj);
        assert_eq!(parsed.features.iter().any(|f| f == "+simd128"), true, "{name}");
        assert_eq!(parsed.features.iter().any(|f| f == "+relaxed-simd"), relaxed, "{name}");
        assert!(!contains(&obj, sym.as_bytes()), "{name}");
    };
    for (name, opcode, bytes, arity, ret_i32) in simd128 {
        assert_eq!(lookup(&format!("{WASM_INTRINSIC_PREFIX}{name}")).unwrap().kind, WasmIntrinsicKind::Simd128 { opcode, arity: arity as u8, ret_i32 });
        check_intr(name, bytes, arity, ret_i32, false);
    }
    for (i, (name, opcode, bytes, arity)) in RELAXED_SIMD.into_iter().enumerate() {
        assert_eq!((opcode, lookup(&format!("{WASM_INTRINSIC_PREFIX}{name}")).unwrap().kind), (0x100 + i as u32, WasmIntrinsicKind::RelaxedSimd { opcode, arity: arity as u8 }));
        check_intr(name, &bytes, arity, false, true);
    }

    // Operand order + plain SIMD128 doesn't report relaxed-simd + bad signature errors
    let cf = lowered("decl @__forge_wasm_relaxed_madd_f32x4(v128, v128, v128) -> v128 import\nfunc @f(v128, v128, v128) -> v128 export {\nblock0(a: v128, b: v128, c: v128):\n  m = call @__forge_wasm_relaxed_madd_f32x4(c, a, b)\n  r = vbxor.i8x16 m, a\n  return r\n}\n");
    assert!(contains(&cf.code, &[0x20, 0x02, 0x20, 0x00, 0x20, 0x01, 0xFD, 0x85, 0x02]) && features_used(&cf) == WasmFeatures::SIMD128 | WasmFeatures::RELAXED_SIMD);
    assert_eq!(features_used(&lowered("func @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  r = vbxor.i8x16 a, b\n  return r\n}\n")), WasmFeatures::SIMD128);
    for decl in [
        "decl @__forge_wasm_relaxed_madd_f32x4(v128, v128) -> v128 import\nfunc @f(v128, v128) -> v128 export {\nblock0(a: v128, b: v128):\n  r = call @__forge_wasm_relaxed_madd_f32x4(a, b)\n  return r\n}\n",
        "decl @__forge_wasm_relaxed_trunc_f32x4_s(i64) -> v128 import\nfunc @f(i64) -> v128 export {\nblock0(a: i64):\n  r = call @__forge_wasm_relaxed_trunc_f32x4_s(a)\n  return r\n}\n",
        "decl @__forge_wasm_relaxed_trunc_f32x4_s(v128) -> i64 import\nfunc @f(v128) -> i64 export {\nblock0(a: v128):\n  r = call @__forge_wasm_relaxed_trunc_f32x4_s(a)\n  return r\n}\n",
        "decl @__forge_wasm_relaxed_trunc_f32x4_s(v128) import\nfunc @f(v128) export {\nblock0(a: v128):\n  call @__forge_wasm_relaxed_trunc_f32x4_s(a)\n  return\n}\n",
    ] {
        assert!(lowered_with("", decl).unwrap_err().to_string().contains("relaxed SIMD instruction 0xFD 0x10"));
    }
}

#[test]
fn runtime_relaxed_simd() {
    let mut ir = String::new();
    for (name, _, _, arity) in RELAXED_SIMD {
        let tys = vec!["v128"; arity].join(", ");
        writeln!(ir, "decl @__forge_wasm_{name}({tys}) -> v128 import\nfunc @{name}(i32) export {{\nblock0(p: i32):").unwrap();
        for k in 0..arity {
            writeln!(ir, "  a{k} = load.v128 p+{}", 16 * k).unwrap();
        }
        let args: Vec<_> = (0..arity).map(|k| format!("a{k}")).collect();
        writeln!(ir, "  r = call @__forge_wasm_{name}({})\n  store r, p+48\n  return\n}}", args.join(", ")).unwrap();
    }
    run_in_node("relaxed-simd", &ir, r#"
        const P = 1024 * 40, bytes = new Uint8Array(e.memory.buffer);
        const call = (name, ...ops) => { ops.forEach((o, k) => bytes.set(new Uint8Array(o.buffer), P + 16 * k)); e[name](P); return bytes.slice(P + 48, P + 64).buffer; };
        const check = (name, ops, exp) => assert.deepEqual(new exp.constructor(call(name, ...ops)), exp, name);
        const i8 = (...v) => Int8Array.from(v), i16 = (...v) => Int16Array.from(v), i32 = (...v) => Int32Array.from(v);
        const u32 = (...v) => Uint32Array.from(v), i64 = (...v) => BigInt64Array.from(v);
        const f32 = (...v) => Float32Array.from(v), f64 = (...v) => Float64Array.from(v);
        const a8 = i8(16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
        const s8 = i8(3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 15);
        check("relaxed_swizzle", [a8, s8], s8.map(k => a8[k]));
        check("relaxed_trunc_f32x4_s", [f32(-1.5, 2.75, -100000.5, 16777216)], i32(-1, 2, -100000, 16777216));
        check("relaxed_trunc_f32x4_u", [f32(0.5, 1.99, 3000000000, 255.5)], u32(0, 1, 3000000000, 255));
        check("relaxed_trunc_f64x2_s_zero", [f64(-123456.789, 2147483647)], i32(-123456, 2147483647, 0, 0));
        check("relaxed_trunc_f64x2_u_zero", [f64(4000000000.75, 7.9)], u32(4000000000, 7, 0, 0));
        const [fa, fb, fc] = [f32(1.5, -2, 0.25, 3), f32(4, 8, -16, 0.5), f32(0.125, 1, 2, -1)];
        check("relaxed_madd_f32x4", [fa, fb, fc], f32(6.125, -15, -2, 0.5));
        check("relaxed_nmadd_f32x4", [fa, fb, fc], f32(-5.875, 17, 6, -2.5));
        const [da, db, dc] = [f64(1.5, -3), f64(2.25, 7), f64(10, 0.5)];
        check("relaxed_madd_f64x2", [da, db, dc], f64(13.375, -20.5));
        check("relaxed_nmadd_f64x2", [da, db, dc], f64(6.625, 21.5));
        const b8 = a8.map(x => x + 100);
        check("relaxed_laneselect_i8x16", [a8, b8, i8(-1, 0, 0, -1, -1, -1, 0, 0, 0, -1, 0, -1, -1, 0, -1, 0)], i8(16, 117, 118, 19, 20, 21, 122, 123, 124, 25, 126, 27, 28, 129, 30, 131));
        check("relaxed_laneselect_i16x8", [i16(1, 2, 3, 4, 5, 6, 7, 8), i16(-1, -2, -3, -4, -5, -6, -7, -8), i16(-1, 0, 0, -1, 0, -1, -1, 0)], i16(1, -2, -3, 4, -5, 6, 7, -8));
        check("relaxed_laneselect_i32x4", [i32(10, 20, 30, 40), i32(-10, -20, -30, -40), i32(0, -1, -1, 0)], i32(-10, 20, 30, -40));
        check("relaxed_laneselect_i64x2", [i64(1n, 2n), i64(-1n, -2n), i64(0n, -1n)], i64(-1n, 2n));
        const [ma, mb] = [f32(1, -2, 3.5, -0.5), f32(2, -3, 3.25, 0.5)];
        check("relaxed_min_f32x4", [ma, mb], f32(1, -3, 3.25, -0.5));
        check("relaxed_max_f32x4", [ma, mb], f32(2, -2, 3.5, 0.5));
        check("relaxed_min_f64x2", [f64(1.5, -7), f64(-1.5, 9)], f64(-1.5, -7));
        check("relaxed_max_f64x2", [f64(1.5, -7), f64(-1.5, 9)], f64(1.5, 9));
        const [qa, qb] = [i16(16384, -16384, 32767, 1000, -32768, 12345, -1, 0), i16(16384, 8192, 32767, -2000, 32767, -23456, 1, 77)];
        check("relaxed_q15mulr_s", [qa, qb], qa.map((x, k) => (x * qb[k] + 0x4000) >> 15));
        const x8 = i8(-128, 127, -1, 5, 100, -100, 64, 3, 0, -7, 127, 127, -128, -128, 9, -9);
        const y8 = i8(127, 127, 1, 0, 99, 98, 2, 126, 55, 11, 127, 126, 127, 1, 7, 8);
        const pairs = Array.from({ length: 8 }, (_, k) => x8[2 * k] * y8[2 * k] + x8[2 * k + 1] * y8[2 * k + 1]);
        check("relaxed_dot_i8x16_i7x16_s", [x8, y8], Int16Array.from(pairs));
        const acc = i32(1000000, -1, 2147483647, -2147483648);
        check("relaxed_dot_i8x16_i7x16_add_s", [x8, y8, acc], acc.map((c, k) => pairs[2 * k] + pairs[2 * k + 1] + c));
    "#);
}

// ------------------------------------------------------------------ link_section, #[used], init_array & void main

#[test]
fn link_section_used_gc_init_array_and_rejections() {
    // 1. Custom sections, segment retention, WASM_SYM_NO_STRIP, and .init_array priorities
    let obj = compile_ir(r#"
data @wb1 local rodata align 4 = "HELLO" section "__wasm_bindgen_unstable"
data @wb2 local rodata align 4 = "XYZ" section "__wasm_bindgen_unstable"
data @zero_cs local bss align 4 zero 4 section "zero_custom"
data @empty_cs local rodata align 1 = "" section "empty_custom"
data @custom_ref local rodata align 1 = "REFD" section "custom_ref"
data @my_ro local rodata align 1 = "RODA" section ".rodata.my_ro"
data @custom_used local rodata align 1 = "\01\02\03\04" used section "custom_used"
data @plain_used local rodata align 1 = "USED" used
data @init_fn local rodata align 4 = "\00\00\00\00" reloc 0 @init_target used section ".init_array"
data @init_fn2 local rodata align 4 = "\00\00\00\00" reloc 0 @init_target2 used section ".init_array.200"
func @init_target() local {
block0:
  return
}
func @init_target2() local {
block0:
  return
}
func @read_ref() -> i32 export {
block0:
  p1 = symbol_addr @custom_ref
  a = load.i8 p1
  p2 = symbol_addr @my_ro
  b = load.i8 p2
  a32 = uext.i32 a
  b32 = uext.i32 b
  s = iadd a32, b32
  return s
}
"#);
    let p = parse_wasm(&obj);
    assert!(!p.code_relocs.is_empty() && !p.data_relocs.is_empty());
    let names = p.custom_names();
    assert!(names.iter().position(|&n| n == "__wasm_bindgen_unstable").unwrap() < names.iter().position(|&n| n == "linking").unwrap());
    assert!(!names.contains(&".init_array"));
    let cmap = p.custom_map();
    assert_eq!((cmap["__wasm_bindgen_unstable"].as_slice(), cmap["zero_custom"].as_slice(), cmap["empty_custom"].as_slice(), cmap["custom_ref"].as_slice(), cmap[".rodata.my_ro"].as_slice(), cmap["custom_used"].as_slice()), (b"HELLOXYZ".as_slice(), &[0, 0, 0, 0][..], &[][..], b"REFD".as_slice(), b"RODA".as_slice(), &[1, 2, 3, 4][..]));
    let seg_names: Vec<_> = p.segs.iter().map(|s| s.0.as_str()).collect();
    for absent in ["__wasm_bindgen_unstable", "zero_custom", "empty_custom"] {
        assert!(!seg_names.contains(&absent));
    }
    for present in ["custom_ref", ".rodata.my_ro", "custom_used", ".init_array", ".rodata.plain_used"] {
        assert!(seg_names.contains(&present));
    }
    let dflag = |want: &str| p.syms.iter().find_map(|s| match s { LinkSym::Data { name, flags } if name == want => Some(*flags), _ => None }).unwrap();
    assert_eq!((dflag("custom_used") & 0x80, dflag("plain_used") & 0x80, dflag("init_fn") & 0x80, dflag("custom_ref") & 0x80), (0x80, 0x80, 0x80, 0));
    assert_eq!(p.init_funcs, [(65535, "init_target".into()), (200, "init_target2".into())]);

    // 2. Rejections: relocs in custom section, reserved names, TLS
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    for (ir, msg) in [
        ("ptr32\ndata @target local rodata align 4 = \"\\01\\00\\00\\00\"\ndata @bad local rodata align 4 = \"\\00\\00\\00\\00\" reloc 0 @target section \"__wasm_bindgen_unstable\"\n".to_string(), "relocations"),
        ("ptr32\ndata @bad local tls align 4 = \"\\00\\00\\00\\00\" section \"custom_tls\"\n".to_string(), "thread-local"),
    ] {
        let m = forge_ir::parse::parse_module(&ir).unwrap();
        let err = object::write(&triple, &m.decls, &[], None).unwrap_err();
        assert!(err.contains("link_section") && err.contains(msg), "{err}");
    }
    for reserved in ["linking", "name", "producers", "target_features", "dylink", "dylink.0", "reloc.CODE", "reloc.DATA"] {
        let m = forge_ir::parse::parse_module(&format!("ptr32\ndata @bad local rodata align 1 = \"x\" section \"{reserved}\"\n")).unwrap();
        let err = object::write(&triple, &m.decls, &[], None).unwrap_err();
        assert!(err.contains("link_section") && err.contains(reserved), "{err}");
    }

    // 3. #[used] WASM_SEG_FLAG_RETAIN + --gc-sections + wire-merge + multi-object link + __wasm_call_ctors
    let used_obj = compile_ir("data @kept local rodata align 1 = \"USEDMARKER\" used\ndata @dropped local rodata align 1 = \"DROPMARKER\"\nfunc @entry() -> i32 export {\nblock0:\n  v = iconst.i32 0\n  return v\n}\n");
    let up = parse_wasm(&used_obj);
    assert_eq!(up.segs.iter().find(|s| s.0 == ".rodata.kept").unwrap().2, 4);
    assert_eq!(up.segs.iter().find(|s| s.0 == ".rodata.dropped").unwrap().2, 0);

    run_in_node("init-array", r#"
data @init_fn local rodata align 4 = "\00\00\00\00" reloc 0 @set_it used section ".init_array"
data @flag local data align 4 = "\00\00\00\00"
func @set_it() local {
block0:
  one = iconst.i32 7
  p = symbol_addr @flag
  store one, p
  return
}
func @flag_addr() -> i32 export {
block0:
  p = symbol_addr @flag
  return p
}
"#, r#"
        const at = e.flag_addr();
        assert.equal(memory.getInt32(at, true), 0);
        e.__wasm_call_ctors();
        assert.equal(memory.getInt32(at, true), 7);
    "#);

    let Some(lld) = runtime_linker() else { return };
    let tmp = TempDir::new("used-and-custom-gc");
    let (used_wasm, _) = link_objs(&lld, &tmp.0, &[&used_obj], &["--export=entry", "--gc-sections"]);
    let linked_used = std::fs::read(&used_wasm).unwrap();
    assert!(contains(&linked_used, b"USEDMARKER") && !contains(&linked_used, b"DROPMARKER"));

    let ma = forge_ir::parse::parse_module("ptr32\ndata @__wb_meta local rodata align 1 = \"PART_A:\" section \"__wasm_bindgen_unstable\"\ndata @ro_a local rodata align 1 = \"A\" section \".rodata.ro_a\"\nfunc @helper(i32) -> i32 export {\nblock0(x: i32):\n  p = symbol_addr @ro_a\n  c = load.i8 p\n  c32 = uext.i32 c\n  r = iadd x, c32\n  return r\n}\n").unwrap();
    let mb = forge_ir::parse::parse_module("ptr32\ndata @__wb_meta local rodata align 1 = \"PART_B\" section \"__wasm_bindgen_unstable\"\ndecl @helper(i32) -> i32 import\nfunc @entry(i32) -> i32 export {\nblock0(x: i32):\n  r = call @helper(x)\n  return r\n}\n").unwrap();
    let (oa, ob) = (compile_wasm_module(&ma), compile_wasm_module(&mb));
    let merged = forge_ir::try_merge_modules(vec![
        forge_ir::sidecar::decode_wire_module(&forge_ir::sidecar::encode_wire_module(&ma).unwrap()).unwrap(),
        forge_ir::sidecar::decode_wire_module(&forge_ir::sidecar::encode_wire_module(&mb).unwrap()).unwrap(),
    ]).unwrap();
    let olto = compile_wasm_module(&merged);
    let mut shrunk_paths = Vec::new();
    for (tag, objs) in [("sep", &[&oa[..], &ob][..]), ("lto", &[&olto[..]][..])] {
        let sub = TempDir::new(tag);
        let (w, _) = link_objs(&lld, &sub.0, objs, &["--gc-sections", "--export=entry"]);
        let linked = std::fs::read(&w).unwrap();
        let shrunk = crate::shrink::shrink_wasm(&linked).unwrap();
        crate::shrink::check_shrunk(&linked, &shrunk).unwrap();
        let dst = tmp.0.join(format!("{tag}.wasm"));
        std::fs::write(&dst, shrunk).unwrap();
        shrunk_paths.push(dst);
    }
    run_node(&[], r#"
        const fs = require("fs"), assert = require("assert");
        for (const p of process.argv.slice(1)) {
            const mod = new WebAssembly.Module(fs.readFileSync(p));
            assert.strictEqual(Buffer.from(WebAssembly.Module.customSections(mod, "__wasm_bindgen_unstable")[0]).toString("utf8"), "PART_A:PART_B");
            assert.strictEqual(Buffer.from(WebAssembly.Module.customSections(mod, ".rodata.ro_a")[0]).toString("utf8"), "A");
            assert.strictEqual(new WebAssembly.Instance(mod, {}).exports.entry(1), 66);
        }
    "#, &[&shrunk_paths[0], &shrunk_paths[1]]);
}

#[test]
fn void_main_wrapper_linking_shrinking_and_folding() {
    const I32: u8 = 0x7F;
    const I64: u8 = 0x7E;
    // 1. Linkage preservation + collision avoidance + non-matching untouched + explicit import
    for (linkage, want_flags) in [("export", 0x00u32), ("hidden", 0x04), ("local", 0x02), ("weak", 0x01)] {
        let syms = parse_wasm(&compile_ir(&format!("func @main() -> i32 {linkage} {{\nblock0:\n  v = iconst.i32 7\n  return v\n}}\n"))).defined_func_sigs();
        let orig = syms.iter().find(|s| s.0 == "__original_main").unwrap();
        let main = syms.iter().find(|s| s.0 == "main").unwrap();
        assert_eq!((orig.1, &orig.2[..], &orig.3[..]), (want_flags, &[][..], &[I32][..]));
        assert_eq!((main.1, &main.2[..], &main.3[..]), (want_flags, &[I32, I32][..], &[I32][..]));
    }
    let col = parse_wasm(&compile_ir("func @__original_main() -> i32 export {\nblock0:\n  v = iconst.i32 1\n  return v\n}\nfunc @main() -> i32 export {\nblock0:\n  v = iconst.i32 2\n  return v\n}\n")).defined_func_sigs();
    assert!(col.iter().any(|s| s.0 == "__original_main" && s.2.is_empty()) && col.iter().any(|s| s.0 == "__original_main.1" && s.2.is_empty()) && col.iter().any(|s| s.0 == "main" && s.2 == [I32, I32]));
    for (ir, name, wp, wr) in [
        ("func @main(i32, i32) -> i32 export {\nblock0(a: i32, b: i32):\n  s = iadd a, b\n  return s\n}\n", "main", vec![I32, I32], vec![I32]),
        ("func @main() export {\nblock0:\n  return\n}\n", "main", vec![], vec![]),
        ("func @main() -> i64 export {\nblock0:\n  v = iconst.i64 0\n  return v\n}\n", "main", vec![], vec![I64]),
        ("func @main() -> i8 export {\nblock0:\n  v = iconst.i8 0\n  return v\n}\n", "main", vec![], vec![I32]),
        ("func @main(i32) -> i32 export {\nblock0(x: i32):\n  return x\n}\n", "main", vec![I32], vec![I32]),
        ("func @__main_void() -> i32 export {\nblock0:\n  v = iconst.i32 0\n  return v\n}\n", "__main_void", vec![], vec![I32]),
    ] {
        let syms = parse_wasm(&compile_ir(ir)).defined_func_sigs();
        assert!(syms.iter().all(|s| s.0 != "__original_main"));
        let e = syms.iter().find(|s| s.0 == name).unwrap();
        assert_eq!((&e.2, &e.3), (&wp, &wr));
    }
    let host_obj = compile_ir("decl @main() -> i32 import wasmimport \"host\" \"main\"\nfunc @f() -> i32 export {\nblock0:\n  r = call @main()\n  return r\n}\n");
    assert!(contains(&host_obj, b"\x04host\x04main\x00") && !contains(&host_obj, b"__original_main"));

    // 2. Cross-object linking (zero warnings), direct/indirect calls, ICF folding & shrink
    let Some(lld) = runtime_linker() else { return };
    let obj_a = compile_ir("func @main() -> i32 export {\nblock0:\n  v = iconst.i32 42\n  return v\n}\n");
    let obj_b = compile_ir("decl @main() -> i32 import\nfunc @call_main() -> i32 export {\nblock0:\n  r = call @main()\n  return r\n}\n");
    assert!(contains(&obj_b, b"\x03env\x0f__original_main\x00"));
    let obj_calls = compile_ir("func @main() -> i32 export {\nblock0:\n  v = iconst.i32 42\n  return v\n}\nfunc @call_direct() -> i32 export {\nblock0:\n  r = call @main()\n  return r\n}\nfunc @call_indirect() -> i32 export {\n  sig0 = () -> i32\nblock0:\n  p = symbol_addr @main\n  r = call_indirect sig0, p()\n  return r\n}\n");
    let m_fold = forge_ir::parse::parse_module("ptr32\nfunc @helper() -> i32 export {\nblock0:\n  v = iconst.i32 99\n  return v\n}\nfunc @main() -> i32 export {\nblock0:\n  v = iconst.i32 99\n  return v\n}\n").unwrap();
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let backend = isa(triple.clone());
    let mut ctx = CodegenContext::default();
    let compiled: Vec<_> = m_fold.defined_funcs().map(|(id, f)| (id, backend.compile_function(&m_fold.decls, f, &mut ctx).unwrap())).collect();
    let obj_fold = object::write(&triple, &m_fold.decls, &compiled, Some(object::Folding { funcs: &[0, 0], datas: &[] })).unwrap();
    assert!(parse_wasm(&obj_fold).defined_func_sigs().iter().any(|s| s.0 == "main" && s.2 == [I32, I32] && s.3 == [I32]));

    let tmp = TempDir::new("void-main");
    let mut paths = Vec::new();
    for (tag, objs, flags, check_clean) in [
        ("two", &[&obj_a[..], &obj_b][..], &["--gc-sections", "--export=main", "--export=call_main"][..], true),
        ("calls", &[&obj_calls[..]][..], &["--gc-sections", "--export=main", "--export=call_direct", "--export=call_indirect"][..], false),
        ("fold", &[&obj_fold[..]][..], &["--gc-sections", "--export=main", "--export=helper"][..], false),
    ] {
        let sub = TempDir::new(&format!("vm-{tag}"));
        let (w, stderr) = link_objs(&lld, &sub.0, objs, flags);
        if check_clean {
            assert!(stderr.trim().is_empty(), "expected zero warnings: {stderr}");
        }
        let linked = std::fs::read(&w).unwrap();
        assert_eq!(parse_wasm(&linked).export_func_type("main"), Some((vec![I32, I32], vec![I32])));
        let shrunk = crate::shrink::shrink_wasm(&linked).unwrap();
        crate::shrink::check_shrunk(&linked, &shrunk).unwrap();
        assert_eq!(parse_wasm(&shrunk).export_func_type("main"), Some((vec![I32, I32], vec![I32])));
        let dst = tmp.0.join(format!("{tag}.wasm"));
        std::fs::write(&dst, shrunk).unwrap();
        paths.push(dst);
    }
    run_node(&[], r#"
        const fs = require("fs"), assert = require("assert");
        const load = p => new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(p)), {}).exports;
        const [two, calls, fold] = process.argv.slice(1).map(load);
        assert.strictEqual(two.main(0, 0), 42); assert.strictEqual(two.call_main(), 42);
        assert.strictEqual(calls.main(0, 0), 42); assert.strictEqual(calls.call_direct(), 42); assert.strictEqual(calls.call_indirect(), 42);
        assert.strictEqual(fold.main(0, 0), 99); assert.strictEqual(fold.helper(), 99);
    "#, &[&paths[0], &paths[1], &paths[2]]);
}

// ------------------------------------------------------------------ atomics, shared memory & thread-locals

const ATOMIC_FORMS: [(&str, u8, u8); 4] = [("i32", 0, 2), ("i64", 1, 3), ("i8", 2, 0), ("i16", 3, 1)];
const ORDERINGS: [&str; 5] = ["relaxed", "acquire", "release", "acqrel", "seqcst"];

const WAIT_NOTIFY_IR: &str = r#"
decl @__forge_wasm_memory_atomic_wait32(i32, i32, i64) -> i32 import
decl @__forge_wasm_memory_atomic_wait64(i32, i64, i64) -> i32 import
decl @__forge_wasm_memory_atomic_notify(i32, i32) -> i32 import
func @wait32(i32, i32, i64) -> i32 export {
block0(p: i32, e: i32, t: i64):
  r = call @__forge_wasm_memory_atomic_wait32(p, e, t)
  return r
}
func @wait64(i32, i64, i64) -> i32 export {
block0(p: i32, e: i64, t: i64):
  r = call @__forge_wasm_memory_atomic_wait64(p, e, t)
  return r
}
func @notify(i32, i32) -> i32 export {
block0(p: i32, n: i32):
  r = call @__forge_wasm_memory_atomic_notify(p, n)
  return r
}
"#;

#[test]
fn atomics_lowering_cas_loops_wait_notify_and_single_threaded_fallback() {
    let count_atomic = |code: &[u8], sub: u8, al: u8| code.windows(4).filter(|w| *w == [0xFE, sub, al, 0]).count();
    // 1. Direct threads instructions with natural alignment
    for (ty, k, al) in ATOMIC_FORMS {
        for ord in ORDERINGS {
            let l = lowered_with("wasm_atomics\n", &format!("func @f(i32) -> {ty} export {{\nblock0(p: i32):\n  v = atomic_load.{ty} {ord} p\n  return v\n}}\n")).unwrap();
            assert_eq!((l.code.as_slice(), features_used(&l)), (&[0x00, 0x20, 0x00, 0xFE, 0x10 + k, al, 0, 0x0B][..], WasmFeatures::ATOMICS));
            let s = lowered_with("wasm_atomics\n", &format!("func @f(i32, {ty}) export {{\nblock0(p: i32, x: {ty}):\n  atomic_store {ord} x, p\n  return\n}}\n")).unwrap();
            assert_eq!((s.code.as_slice(), features_used(&s)), (&[0x00, 0x20, 0x00, 0x20, 0x01, 0xFE, 0x17 + k, al, 0, 0x0B][..], WasmFeatures::ATOMICS));
            let c = lowered_with("wasm_atomics\n", &format!("func @f(i32, {ty}, {ty}) -> {ty} export {{\nblock0(p: i32, e: {ty}, r: {ty}):\n  v = atomic_cas.{ty} {ord} p, e, r\n  return v\n}}\n")).unwrap();
            assert_eq!((c.code.as_slice(), features_used(&c)), (&[0x00, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0xFE, 0x48 + k, al, 0, 0x0B][..], WasmFeatures::ATOMICS));
        }
        for (rmw, fam) in [("add", 0x1E), ("sub", 0x25), ("and", 0x2C), ("or", 0x33), ("xor", 0x3A), ("xchg", 0x41)] {
            let cf = lowered_with("wasm_atomics\n", &format!("func @f(i32, {ty}) -> {ty} export {{\nblock0(p: i32, x: {ty}):\n  v = atomic_rmw.{ty} {rmw} seqcst p, x\n  return v\n}}\n")).unwrap();
            assert_eq!((cf.code.as_slice(), features_used(&cf)), (&[0x00, 0x20, 0x00, 0x20, 0x01, 0xFE, fam + k, al, 0, 0x0B][..], WasmFeatures::ATOMICS));
        }
        for rmw in ["nand", "smin", "smax", "umin", "umax"] {
            let cf = lowered_with("wasm_atomics\n", &format!("func @f(i32, {ty}) -> {ty} export {{\nblock0(p: i32, x: {ty}):\n  v = atomic_rmw.{ty} {rmw} seqcst p, x\n  return v\n}}\n")).unwrap();
            assert_eq!((count_atomic(&cf.code, 0x10 + k, al), count_atomic(&cf.code, 0x48 + k, al), cf.code.iter().filter(|&&b| b == 0xFE).count()), (1, 1, 2));
            assert_eq!((&cf.code[cf.code.len() - 6..cf.code.len() - 3], features_used(&cf)), (&[0x0D, 0, 0x0B][..], WasmFeatures::ATOMICS));
            crate::shrink::check_no_branch_to_if(&cf.code).unwrap();
        }
    }
    for ord in ORDERINGS {
        let f = lowered_with("wasm_atomics\n", &format!("func @f() export {{\nblock0:\n  fence {ord}\n  return\n}}\n")).unwrap();
        assert_eq!((f.code.as_slice(), features_used(&f)), (&[0x00, 0xFE, 0x03, 0x00, 0x0B][..], WasmFeatures::ATOMICS));
    }

    // 2. Narrow atomic results take no mask; nested CAS loops keep label stack balanced
    for ir in [
        "func @f(i32) -> i32 export {\nblock0(p: i32):\n  v = atomic_load.i8 seqcst p\n  w = uext.i32 v\n  return w\n}\n",
        "func @f(i32, i8) -> i32 export {\nblock0(p: i32, x: i8):\n  v = atomic_rmw.i8 add seqcst p, x\n  w = uext.i32 v\n  return w\n}\n",
        "func @f(i32, i8) -> i32 export {\nblock0(p: i32, x: i8):\n  v = atomic_cas.i8 seqcst p, x, x\n  w = uext.i32 v\n  return w\n}\n",
    ] {
        assert!(!contains(&lowered_with("wasm_atomics\n", ir).unwrap().code, &[0x41, 0xFF, 0x01, 0x71]));
    }
    assert_eq!(lowered_with("wasm_atomics\n", "func @f(i32, i8) -> i32 export {\nblock0(p: i32, x: i8):\n  v = atomic_rmw.i8 umax seqcst p, x\n  w = uext.i32 v\n  return w\n}\n").unwrap().code.windows(4).filter(|w| *w == [0x41, 0xFF, 0x01, 0x71]).count(), 1);
    assert!(contains(&lowered_with("", "func @f(i32) -> i32 export {\nblock0(p: i32):\n  v = atomic_load.i8 seqcst p\n  w = uext.i32 v\n  return w\n}\n").unwrap().code, &[0x41, 0xFF, 0x01, 0x71]));
    let nested = lowered_with("wasm_atomics\n", "func @f(i32, i32, i32) -> i32 export {\nblock0(p: i32, n: i32, x: i32):\n  zero = iconst.i32 0\n  jump block1(zero, zero)\nblock1(i: i32, acc: i32):\n  done = icmp eq i, n\n  brif done, block4, block2\nblock2:\n  a = atomic_rmw.i32 nand seqcst p, x\n  odd = band a, x\n  brif odd, block3(a), block5\nblock5:\n  b = atomic_rmw.i32 smax seqcst p, i\n  jump block3(b)\nblock3(seen: i32):\n  c = atomic_rmw.i32 umin seqcst p, seen\n  one = iconst.i32 1\n  i2 = iadd i, one\n  acc2 = iadd acc, c\n  jump block1(i2, acc2)\nblock4:\n  return acc\n}\n").unwrap();
    assert_eq!(count_atomic(&nested.code, 0x48, 2), 3);
    crate::shrink::check_no_branch_to_if(&nested.code).unwrap();

    // 3. i128 atomics unsupported with wasm_atomics only; single-threaded fallback without atomics
    for ir in [
        "func @f(i32) -> i128 export {\nblock0(p: i32):\n  v = atomic_load.i128 seqcst p\n  return v\n}\n",
        "func @f(i32, i128) export {\nblock0(p: i32, x: i128):\n  atomic_store seqcst x, p\n  return\n}\n",
        "func @f(i32, i128) -> i128 export {\nblock0(p: i32, x: i128):\n  v = atomic_rmw.i128 add seqcst p, x\n  return v\n}\n",
        "func @f(i32, i128, i128) -> i128 export {\nblock0(p: i32, e: i128, r: i128):\n  v = atomic_cas.i128 seqcst p, e, r\n  return v\n}\n",
    ] {
        assert!(features_used(&lowered_with("", ir).unwrap()).is_empty());
        assert!(lowered_with("wasm_atomics\n", ir).unwrap_err().to_string().contains("max-atomic-width"));
    }
    for (ir, want) in [
        ("func @f(i32) -> i32 export {\nblock0(p: i32):\n  v = atomic_load.i32 seqcst p\n  return v\n}\n", &[0x00u8, 0x20, 0x00, 0x28, 0x02, 0x00, 0x0B][..]),
        ("func @f(i32, i8) export {\nblock0(p: i32, x: i8):\n  atomic_store seqcst x, p\n  return\n}\n", &[0x00, 0x20, 0x00, 0x20, 0x01, 0x3A, 0x00, 0x00, 0x0B]),
        ("func @f() export {\nblock0:\n  fence seqcst\n  return\n}\n", &[0x00, 0x0B]),
        ("data @t local tls align 4 = \"\\2a\\00\\00\\00\"\nfunc @f() -> i32 export {\nblock0:\n  p = tls_addr @t\n  return p\n}\n", &[0x00, 0x41, 0x80, 0x80, 0x80, 0x80, 0x00, 0x0B]),
    ] {
        let cf = lowered_with("", ir).unwrap();
        assert_eq!((cf.code.as_slice(), features_used(&cf)), (want, WasmFeatures::empty()));
    }

    // 4. wait/notify pseudo-ops
    const DECLS: &str = "decl @__forge_wasm_memory_atomic_wait32(i32, i32, i64) -> i32 import\ndecl @__forge_wasm_memory_atomic_wait64(i32, i64, i64) -> i32 import\ndecl @__forge_wasm_memory_atomic_notify(i32, i32) -> i32 import\n";
    for (ir, want) in [
        ("func @f(i32, i32, i64) -> i32 export {\nblock0(p: i32, e: i32, t: i64):\n  r = call @__forge_wasm_memory_atomic_wait32(p, e, t)\n  return r\n}\n", &[0x00u8, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0xFE, 0x01, 0x02, 0x00, 0x0B][..]),
        ("func @f(i32, i64, i64) -> i32 export {\nblock0(p: i32, e: i64, t: i64):\n  r = call @__forge_wasm_memory_atomic_wait64(p, e, t)\n  return r\n}\n", &[0x00, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0xFE, 0x02, 0x03, 0x00, 0x0B]),
        ("func @f(i32, i32) -> i32 export {\nblock0(p: i32, n: i32):\n  r = call @__forge_wasm_memory_atomic_notify(p, n)\n  return r\n}\n", &[0x00, 0x20, 0x00, 0x20, 0x01, 0xFE, 0x00, 0x02, 0x00, 0x0B]),
    ] {
        let cf = lowered_with(&format!("wasm_atomics\n{DECLS}"), ir).unwrap();
        assert_eq!((cf.code.as_slice(), cf.relocs.is_empty(), features_used(&cf)), (want, true, WasmFeatures::ATOMICS));
        assert!(lowered_with(DECLS, ir).unwrap_err().to_string().contains("`atomics`"));
    }
    assert!(matches!(lowered_with("wasm_atomics\n", "decl @__forge_wasm_memory_atomic_notify(i32, i64) -> i32 import\nfunc @f(i32, i64) -> i32 export {\nblock0(p: i32, n: i64):\n  r = call @__forge_wasm_memory_atomic_notify(p, n)\n  return r\n}\n"), Err(CodegenError::Invalid(_))));
}

#[test]
fn thread_locals_and_atomics_object_encoding() {
    const TLS_MOD: &str = r#"
data @counter export tls align 4 = "\2a\00\00\00"
data @scratch local tls align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00"
data @shared export data align 4 = "\01\00\00\00"
data @quiet local bss align 4 zero 4
data @elsewhere import tls align 4 = ""
func @counter_addr() -> i32 export {
block0:
  p = tls_addr @counter
  return p
}
func @scratch_high() -> i64 export {
block0:
  p = tls_addr @scratch
  v = load.i64 p+8
  return v
}
func @elsewhere_addr() -> i32 export {
block0:
  p = tls_addr @elsewhere
  return p
}
func @shared_addr() -> i32 export {
block0:
  p = symbol_addr @shared
  q = symbol_addr @quiet
  r = iadd p, q
  return r
}
"#;
    // 1. With atomics: __tls_base + WasmMemoryAddrTlsSleb + .tdata/.tbss + WASM_SYM_TLS
    let m = forge_ir::parse::parse_module(&format!("ptr32\nwasm_atomics\n{TLS_MOD}")).unwrap();
    let addr = crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name("counter_addr").unwrap()).unwrap()).unwrap();
    assert_eq!(addr.code, [0x00, 0x23, 0x80, 0x80, 0x80, 0x80, 0x00, 0x41, 0x80, 0x80, 0x80, 0x80, 0x00, 0x6A, 0x0B]);
    assert_eq!((addr.relocs[0].kind, addr.relocs[0].target), (RelocKind::WasmGlobalIndexLeb, RelocTarget::WasmTlsBase));
    assert_eq!((addr.relocs[1].kind, addr.relocs[1].addend), (RelocKind::WasmMemoryAddrTlsSleb, 0));

    let obj = compile_wasm_module(&m);
    let p = parse_wasm(&obj);
    assert_eq!(p.segs, [(".tdata.counter".into(), 2, 2), (".tbss.scratch".into(), 3, 2), (".data.shared".into(), 2, 0), (".bss.quiet".into(), 2, 0)]);
    let dsyms: Vec<_> = p.syms.iter().filter_map(|s| match s { LinkSym::Data { name, flags } => Some((name.as_str(), *flags)), _ => None }).collect();
    assert_eq!(dsyms, [("counter", 0x100), ("scratch", 0x102), ("shared", 0), ("quiet", 0x02), ("elsewhere", 0x110)]);
    assert!(p.imports.iter().any(|(m, n, d)| m == "env" && n == "__tls_base" && d == "global 0x7f mut"));
    assert!(p.imports.iter().all(|(_, n, _)| n != "__stack_pointer"));
    assert_eq!(p.code_relocs.iter().filter(|r| r.0 == 21).map(|r| r.3.unwrap()).collect::<Vec<_>>(), [0, 8, 0]);
    assert!(p.features.iter().any(|f| f == "+atomics") && p.features.iter().all(|f| f != "-shared-mem"));

    // 2. __tls_base follows __stack_pointer when both are needed
    let both_obj = compile_ir("wasm_atomics\ndata @t local tls align 4 = \"\\07\\00\\00\\00\"\ndecl @sink(i32) import\nfunc @f() -> i32 export {\n  ss0 = slot 16 align 4\nblock0:\n  s = stack_addr ss0\n  call @sink(s)\n  p = tls_addr @t\n  v = load.i32 p\n  return v\n}\n");
    let bp = parse_wasm(&both_obj);
    let gnames: Vec<_> = bp.imports.iter().filter(|(_, _, d)| d.starts_with("global")).map(|(_, n, _)| n.as_str()).collect();
    assert_eq!(gnames, ["__stack_pointer", "__tls_base"]);
    assert!(contains(&both_obj, &[0x23, 0x81, 0x80, 0x80, 0x80, 0x00, 0x41]));

    // 3. Without atomics: TLS is plain data; empty/plain atomics modules still declare +atomics
    let plain = parse_wasm(&compile_ir(TLS_MOD));
    assert_eq!(plain.segs, [(".data.counter".into(), 2, 0), (".data.scratch".into(), 3, 0), (".data.shared".into(), 2, 0), (".bss.quiet".into(), 2, 0)]);
    assert!(plain.imports.iter().all(|(_, n, _)| n != "__tls_base") && plain.features[0] == "-shared-mem");
    for body in ["func @id(i32) -> i32 export {\nblock0(x: i32):\n  return x\n}\n", "data @t export rodata align 4 = \"\\01\\00\\00\\00\"\n", ""] {
        let af = parse_wasm(&compile_ir(&format!("wasm_atomics\n{body}"))).features;
        assert!(af.iter().any(|f| f == "+atomics") && af.iter().all(|f| f != "-shared-mem"));
    }

    // 4. Data cannot hold the address of a thread-local with atomics
    let tls_ref = "data @t local tls align 4 = \"\\00\\00\\00\\00\"\ndata @holder export data align 4 = \"\\00\\00\\00\\00\" reloc 0 @t\n";
    let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
    let tm = forge_ir::parse::parse_module(&format!("ptr32\nwasm_atomics\n{tls_ref}")).unwrap();
    assert!(object::write(&triple, &tm.decls, &[], None).unwrap_err().contains("thread-local `t`"));
    assert_eq!(parse_wasm(&compile_ir(tls_ref)).data_relocs.len(), 1);
}

fn run_threads_in_node(name: &str, ir: &str, js: &str) {
    let obj = compile_ir(&format!("wasm_atomics\n{ir}"));
    let p = parse_wasm(&obj);
    assert!(p.features.iter().any(|f| f == "+atomics") && p.features.iter().all(|f| f != "-shared-mem"));
    let Some(lld) = runtime_linker() else { return };
    let tmp = TempDir::new(name);
    let (wasm, _) = link_objs(&lld, &tmp.0, &[&obj], &[
        "--export-all", "--shared-memory", "--import-memory", "--initial-memory=1048576", "--max-memory=2097152",
        "--export=__wasm_init_tls", "--export=__tls_size", "--export=__tls_align", "--export=__tls_base", "--export=__heap_base",
    ]);
    let script = format!(r#"
        const assert = require("node:assert/strict");
        const {{ Worker }} = require("node:worker_threads");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        assert.throws(() => new WebAssembly.Instance(mod, {{ env: {{ memory: new WebAssembly.Memory({{ initial: 16, maximum: 32 }}) }} }}), WebAssembly.LinkError);
        const memory = new WebAssembly.Memory({{ initial: 16, maximum: 32, shared: true }});
        const view = new DataView(memory.buffer);
        const e = new WebAssembly.Instance(mod, {{ env: {{ memory }} }}).exports;
        const tlsStep = (e.__tls_size.value + e.__tls_align.value + 63) & ~63;
        const tlsArea = (e.__heap_base.value + 63) & ~63;
        let threads = 0;
        const WORKER = `
            const {{ workerData, parentPort }} = require("node:worker_threads");
            const {{ mod, memory, tls, body, data }} = workerData;
            const e = new WebAssembly.Instance(mod, {{ env: {{ memory }} }}).exports;
            e.__wasm_init_tls(tls);
            parentPort.postMessage(new Function("e", "view", "memory", "data", body)(e, new DataView(memory.buffer), memory, data));
        `;
        const spawn = (body, data) => new Promise((resolve, reject) => {{
            const tls = tlsArea + tlsStep * threads++;
            const w = new Worker(WORKER, {{ eval: true, workerData: {{ mod, memory, tls, body, data }} }});
            w.once("message", resolve); w.once("error", reject);
        }});
        const cells = tlsArea + 65536;
        (async () => {{ {js} }})().then(() => process.exit(0), err => {{ console.error(err); process.exit(1); }});
    "#);
    run_node(&[], &script, &[&wasm]);
}

#[test]
fn runtime_shared_memory_atomics_and_thread_contention() {
    let mut ir = String::from(WAIT_NOTIFY_IR);
    for ty in ["i8", "i16", "i32", "i64"] {
        let (abi, narrow) = (if ty == "i64" { "i64" } else { "i32" }, matches!(ty, "i8" | "i16"));
        let arg = |raw: &str, n: &str| if narrow { format!("  {n} = trunc.{ty} {raw}\n") } else { String::new() };
        let val = |raw: &'static str, n: &'static str| if narrow { n } else { raw };
        let ret = if narrow { "  w = uext.i32 v\n  return w\n" } else { "  return v\n" };
        write!(ir, "func @load_{ty}(i32) -> {abi} export {{\nblock0(p: i32):\n  v = atomic_load.{ty} seqcst p\n{ret}}}\n").unwrap();
        write!(ir, "func @store_{ty}(i32, {abi}) export {{\nblock0(p: i32, a: {abi}):\n{}  atomic_store seqcst {}, p\n  return\n}}\n", arg("a", "x"), val("a", "x")).unwrap();
        for rmw in ["xchg", "add", "sub", "and", "nand", "or", "xor", "smin", "smax", "umin", "umax"] {
            write!(ir, "func @{rmw}_{ty}(i32, {abi}) -> {abi} export {{\nblock0(p: i32, a: {abi}):\n{}  v = atomic_rmw.{ty} {rmw} seqcst p, {}\n{ret}}}\n", arg("a", "x"), val("a", "x")).unwrap();
        }
        write!(ir, "func @cas_{ty}(i32, {abi}, {abi}) -> {abi} export {{\nblock0(p: i32, a: {abi}, b: {abi}):\n{}{}  v = atomic_cas.{ty} seqcst p, {}, {}\n{ret}}}\n", arg("a", "x"), arg("b", "y"), val("a", "x"), val("b", "y")).unwrap();
    }
    ir.push_str(r#"
func @fence() export {
block0:
  fence seqcst
  return
}
data @hits export tls align 4 = "\2a\00\00\00"
data @mine local tls align 8 = "\00\00\00\00\00\00\00\00"
data @everyone export data align 4 = "\00\00\00\00"
func @bump(i32, i32) export {
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  one = iconst.i32 1
  _old = atomic_rmw.i32 add seqcst p, one
  t = tls_addr @hits
  h = load.i32 t
  h2 = iadd h, one
  store h2, t
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}
func @bump_cas(i32, i32) export {
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block4, block2
block2:
  old = atomic_load.i32 seqcst p
  one = iconst.i32 1
  new = iadd old, one
  seen = atomic_cas.i32 seqcst p, old, new
  ok = icmp eq seen, old
  brif ok, block3, block2
block3:
  k = iconst.i32 1
  i2 = iadd i, k
  jump block1(i2)
block4:
  return
}
func @bump64(i32, i32) export {
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  both = iconst.i64 4294967297
  _old = atomic_rmw.i64 add seqcst p, both
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}
func @flip(i32, i32) export {
block0(p: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  ones = iconst.i8 -1
  _old = atomic_rmw.i8 nand seqcst p, ones
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}
func @raise(i32, i32, i32) export {
block0(p: i32, from: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  v = iadd from, i
  _old = atomic_rmw.i32 umax seqcst p, v
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}
func @lower(i32, i32, i32) export {
block0(p: i32, from: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  done = icmp eq i, n
  brif done, block3, block2
block2:
  w = isub from, i
  v = trunc.i16 w
  _old = atomic_rmw.i16 smin seqcst p, v
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2)
block3:
  return
}
func @hits_now() -> i32 export {
block0:
  t = tls_addr @hits
  h = load.i32 t
  return h
}
func @hits_addr() -> i32 export {
block0:
  t = tls_addr @hits
  return t
}
func @mine_swap(i64) -> i64 export {
block0(v: i64):
  t = tls_addr @mine
  old = load.i64 t
  store v, t
  return old
}
func @everyone_addr() -> i32 export {
block0:
  p = symbol_addr @everyone
  return p
}
"#);
    run_threads_in_node("atomics-and-threads", &ir, r#"
        const P = cells, GUARD = 0xA5C3_5A3C_96E1_1E69n;
        const model = { xchg: (o, v) => v, add: (o, v) => o + v, sub: (o, v) => o - v, and: (o, v) => o & v, nand: (o, v) => ~(o & v), or: (o, v) => o | v, xor: (o, v) => o ^ v };
        for (const bits of [8, 16, 32, 64]) {
            const ty = `i${bits}`, mask = (1n << BigInt(bits)) - 1n, sign = 1n << BigInt(bits - 1);
            const u = x => BigInt.asUintN(bits, BigInt(x)), s = x => BigInt.asIntN(bits, BigInt(x));
            const values = [0n, 1n, 2n, mask, mask - 1n, sign, sign - 1n, sign + 1n, 0x5Bn & mask, 0xC3A5_96E1_0F1E_2D3Cn & mask];
            const arg = x => bits === 64 ? s(x) : bits === 32 ? Number(s(x)) : Number(BigInt.asIntN(32, x | (0x5A5A_0000n & ~mask) | 0x8000_0000n));
            const set = o => view.setBigUint64(P, (GUARD & ~mask) | o, true);
            const check = (what, got, want, cell) => { assert.equal(u(got), want, what); assert.equal(view.getBigUint64(P, true), (GUARD & ~mask) | cell, what); };
            for (const o of values) {
                set(o); check(`load_${ty}`, e[`load_${ty}`](P), o, o);
                for (const v of values) {
                    set(o); e[`store_${ty}`](P, arg(v)); assert.equal(view.getBigUint64(P, true), (GUARD & ~mask) | v);
                    for (const [op, f] of Object.entries(model)) { set(o); check(`${op}_${ty}`, e[`${op}_${ty}`](P, arg(v)), o, u(f(o, v))); }
                    for (const [op, w] of Object.entries({ smin: s(o) < s(v) ? o : v, smax: s(o) > s(v) ? o : v, umin: o < v ? o : v, umax: o > v ? o : v })) {
                        set(o); check(`${op}_${ty}`, e[`${op}_${ty}`](P, arg(v)), o, w);
                    }
                    for (const r of [0n, mask, 0x77n & mask]) { set(o); check(`cas_${ty}`, e[`cas_${ty}`](P, arg(v), arg(r)), o, o === v ? r : o); }
                }
            }
        }
        e.fence();
        assert.throws(() => e.load_i32(P + 1), WebAssembly.RuntimeError);
        assert.throws(() => e.add_i64(P + 4, 1n), WebAssembly.RuntimeError);
        assert.throws(() => e.cas_i16(P + 1, 0, 0), WebAssembly.RuntimeError);
        e.load_i8(P + 3);

        // Single-thread wait/notify timeout + 4-thread contention + TLS isolation + cross-thread wake
        assert.deepEqual(await spawn(`
            const P = data; view.setBigUint64(P, 0n, true);
            const out = [e.notify(P, 1), e.wait32(P, 1, -1n), e.wait64(P, 1n, -1n)];
            const t0 = Date.now();
            out.push(e.wait32(P, 0, 30_000_000n), e.wait64(P, 0n, 30_000_000n), Date.now() - t0 >= 50);
            return out;
        `, P + 64), [0, 1, 1, 2, 2, true]);

        assert.equal(e.__tls_size.value, 16); assert.equal(e.__tls_align.value, 8);
        const THREADS = 4, N = 100_000;
        const [A, B, C, D, E, F, W] = [0, 8, 16, 24, 32, 40, 48].map(o => P + 128 + o);
        view.setInt16(F, 0x7FFF, true);
        const results = await Promise.all(Array.from({ length: THREADS }, (_, t) => spawn(`
            const { t, N, A, B, C, D, E, F } = data;
            const out = { t, before: e.hits_now(), at: e.hits_addr(), first: e.mine_swap(BigInt(t) + 1000n) };
            e.bump(A, N); e.bump_cas(B, N); e.bump64(C, N); e.flip(D, N); e.raise(E, 1000 * t, N); e.lower(F, -100 * t, 1000);
            out.after = e.hits_now(); out.mine = e.mine_swap(0n); out.shared = e.everyone_addr();
            return out;
        `, { t, N, A, B, C, D, E, F })));
        assert.equal(view.getUint32(A, true), THREADS * N);
        assert.equal(view.getUint32(B, true), THREADS * N);
        assert.equal(view.getBigUint64(C, true), BigInt(THREADS * N) * 4294967297n);
        assert.equal(view.getUint8(D), 0);
        assert.equal(view.getUint32(E, true), 1000 * (THREADS - 1) + N - 1);
        assert.equal(view.getInt16(F, true), -100 * (THREADS - 1) - 999);
        for (const r of results) { assert.equal(r.before, 42); assert.equal(r.after, 42 + N); assert.equal(r.first, 0n); assert.equal(r.mine, BigInt(r.t) + 1000n); }
        assert.equal(new Set(results.map(r => r.at)).size, THREADS);
        assert.equal(new Set(results.map(r => r.shared)).size, 1);

        const sleepers = Array.from({ length: 3 }, () => spawn(`return e.wait32(data, 0, -1n);`, W));
        let woken = 0;
        while (woken < 3) { woken += e.notify(W, 3); await new Promise(r => setTimeout(r, 5)); }
        assert.deepEqual(await Promise.all(sleepers), [0, 0, 0]);
        assert.equal(woken, 3); assert.equal(e.notify(W, 3), 0);
    "#);
}

// ------------------------------------------------------------------ tail calls

#[test]
fn tail_calls_abi_musttail_errors_features_and_invoke() {
    let call_ops = |cf: &CompiledFunction| {
        let mut n = (0usize, 0usize, 0usize, 0usize);
        for r in &cf.relocs {
            match (r.kind, cf.code[r.offset as usize - 1]) {
                (RelocKind::WasmFunctionIndexLeb, 0x10) => n.0 += 1,
                (RelocKind::WasmFunctionIndexLeb, 0x12) => n.1 += 1,
                (RelocKind::WasmTypeIndexLeb, 0x11) => n.2 += 1,
                (RelocKind::WasmTypeIndexLeb, 0x13) => n.3 += 1,
                _ => {}
            }
        }
        n
    };
    let uses_sp = |cf: &CompiledFunction| matches!(cf.unwind, UnwindInfo::Wasm { uses_stack_pointer: true, .. });
    let tail_compiled = |ir: &str, name: &str, tail: bool| {
        let m = forge_ir::parse::parse_module(&format!("ptr32\n{}{ir}", if tail { "wasm_tail_call\n" } else { "" })).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        crate::lower::compile_function(&m.decls, m.body(m.decls.func_by_name(name).unwrap()).unwrap())
    };

    // 1. Opportunistic tail-call ABI table
    const TAIL_IR: &str = r#"
decl @g(i32) -> i32 import
decl @g8(i32) -> i8 import
decl @g64(i64) -> i64 import
decl @sink(i32) import
decl @wide(i64) -> i128 import
decl @ext_pair(i32) -> i32, i64 import
decl @printf(i32, ...) -> i32 import
decl @host(i32) -> i32 import wasmimport "env" "host"
decl @__forge_wasm_memory_grow(i32) -> i32 import
func @pair(i32) -> i32, i64 local {
block0(x: i32):
  y = uext.i64 x
  return x, y
}
func @direct(i32) -> i32 export {
block0(x: i32):
  r = call @g(x)
  return r
}
func @void(i32) export {
block0(x: i32):
  call @sink(x)
  return
}
func @sret(i64) -> i128 export {
block0(x: i64):
  r = call @wide(x)
  return r
}
func @multi(i32) -> i32, i64 local {
block0(x: i32):
  a, b = call @pair(x)
  return a, b
}
func @sret_to_multi(i32) -> i32, i64 export {
block0(x: i32):
  a, b = call @pair(x)
  return a, b
}
func @multi_to_sret(i32) -> i32, i64 local {
block0(x: i32):
  a, b = call @ext_pair(x)
  return a, b
}
func @variadic(i32) -> i32 export {
block0(x: i32):
  r = call @printf(x)
  return r
}
func @swapped(i32) -> i64, i32 local {
block0(x: i32):
  a, b = call @pair(x)
  return b, a
}
func @not_returned(i32) -> i32 export {
block0(x: i32):
  _r = call @g(x)
  return x
}
func @used_after(i32) -> i32 export {
block0(x: i32):
  r = call @g(x)
  one = iconst.i32 1
  s = iadd r, one
  return s
}
func @narrow(i32) -> i8 sext export {
block0(x: i32):
  r = call @g8(x)
  return r
}
func @import_by_name(i32) -> i32 export {
block0(x: i32):
  r = call @host(x)
  return r
}
func @pseudo_op(i32) -> i32 export {
block0(x: i32):
  r = call @__forge_wasm_memory_grow(x)
  return r
}
func @through_table(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(f: i32, x: i32):
  r = call_indirect sig0, f(x)
  return r
}
func @through_join(i32) -> i32 export {
block0(x: i32):
  brif x, block1, block2
block1:
  a = call @g(x)
  jump block3(a)
block2:
  b = call @direct(x)
  jump block3(b)
block3(r: i32):
  return r
}
func @framed(i32) -> i32 export {
  ss0 = slot 16 align 4
block0(x: i32):
  p = stack_addr ss0
  store x, p
  r = call @g(p)
  return r
}
func @framed_wide(i64) -> i64 export {
block0(x: i64):
  w = call @wide(x)
  lo = trunc.i64 w
  r = call @g64(lo)
  return r
}
"#;
    for (name, want) in [
        ("direct", (0, 1, 0, 0)), ("void", (0, 1, 0, 0)), ("sret", (0, 1, 0, 0)), ("multi", (0, 1, 0, 0)),
        ("sret_to_multi", (0, 0, 0, 1)), ("multi_to_sret", (1, 0, 0, 0)), ("variadic", (1, 0, 0, 0)),
        ("swapped", (1, 0, 0, 0)), ("not_returned", (1, 0, 0, 0)), ("used_after", (1, 0, 0, 0)),
        ("narrow", (1, 0, 0, 0)), ("import_by_name", (1, 0, 0, 0)), ("pseudo_op", (0, 0, 0, 0)),
        ("through_table", (0, 0, 0, 1)), ("through_join", (0, 2, 0, 0)), ("framed", (1, 0, 0, 0)), ("framed_wide", (2, 0, 0, 0)),
    ] {
        let cf = tail_compiled(TAIL_IR, name, true).unwrap();
        let plain = tail_compiled(TAIL_IR, name, false).unwrap();
        let (n, p) = (call_ops(&cf), call_ops(&plain));
        assert_eq!((n, features_used(&cf).contains(WasmFeatures::TAIL_CALL)), (want, want.1 + want.3 != 0), "{name}");
        assert_eq!((p.1, p.3, features_used(&plain).contains(WasmFeatures::TAIL_CALL)), (0, 0, false), "{name}");
        if name == "sret" {
            assert!(!uses_sp(&cf) && uses_sp(&plain) && contains(&cf.code, &[0x20, 0x00, 0x20, 0x01, 0x12]));
        }
        if name == "sret_to_multi" {
            assert!(cf.relocs.iter().any(|r| r.kind == RelocKind::WasmTableIndexSleb));
        }
    }

    // 2. Guaranteed `__forge_wasm_musttail` calls + error cases + feature emission + invoking call
    const MUSTTAIL_IR: &str = r#"
decl @__forge_wasm_musttail(i32) -> i32 import nounwind
decl @g(i32) -> i32 import
decl @wide(i64) -> i128 import
decl @host(i32) -> i32 import wasmimport "env" "host"
func @pair(i32) -> i32, i64 local {
block0(x: i32):
  y = uext.i64 x
  return x, y
}
func @direct(i32) -> i32 export {
  sig0 = (i32) -> i32
block0(x: i32):
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x)
  return r
}
func @framed(i32) -> i32 export {
  sig0 = (i32) -> i32
  ss0 = slot 64 align 8
block0(x: i32):
  s = stack_addr ss0
  store x, s
  y = call @g(s)
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(y)
  return r
}
func @sret(i64) -> i128 export {
  sig0 = (i64) -> i128
block0(x: i64):
  a = symbol_addr @wide
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x)
  return r
}
func @sret_to_multi(i32) -> i32, i64 export {
  sig0 = (i32) -> i32, i64
block0(x: i32):
  a = symbol_addr @pair
  p = call @__forge_wasm_musttail(a)
  u, v = call_indirect sig0, p(x)
  return u, v
}
func @loaded(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(t: i32, x: i32):
  f = load.i32 t
  p = call @__forge_wasm_musttail(f)
  store x, t
  r = call_indirect sig0, p(x)
  return r
}
func @other_sig(i32) -> i32 export {
  sig0 = (i32, i32) -> i32
block0(x: i32):
  a = symbol_addr @g
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x, x)
  return r
}
func @import_by_name(i32) -> i32 export {
  sig0 = (i32) -> i32
block0(x: i32):
  a = symbol_addr @host
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(x)
  return r
}
func @unread(i32) -> i32 export {
block0(x: i32):
  a = symbol_addr @g
  _p = call @__forge_wasm_musttail(a)
  r = call @g(x)
  return r
}
"#;
    for tail in [false, true] {
        let framed = tail_compiled(MUSTTAIL_IR, "framed", tail).unwrap();
        let at = framed.code.iter().position(|&b| b == 0x12).unwrap();
        assert!(call_ops(&framed) == (1, 1, 0, 0) && framed.code[at - 6] == 0x24);
        assert_eq!(call_ops(&tail_compiled(MUSTTAIL_IR, "direct", tail).unwrap()), (0, 1, 0, 0));
        assert!(!uses_sp(&tail_compiled(MUSTTAIL_IR, "sret", tail).unwrap()));
        assert_eq!(call_ops(&tail_compiled(MUSTTAIL_IR, "sret_to_multi", tail).unwrap()), (0, 0, 0, 1));
        assert_eq!(call_ops(&tail_compiled(MUSTTAIL_IR, "other_sig", tail).unwrap()), (0, 0, 0, 1));
        assert_eq!(call_ops(&tail_compiled(MUSTTAIL_IR, "import_by_name", tail).unwrap()), (0, 1, 0, 0));
        assert_eq!(call_ops(&tail_compiled(MUSTTAIL_IR, "unread", tail).unwrap()), if tail { (0, 1, 0, 0) } else { (1, 0, 0, 0) });
        let loaded = tail_compiled(MUSTTAIL_IR, "loaded", tail).unwrap();
        assert!(loaded.code.iter().position(|&b| b == 0x28).unwrap() < loaded.code.iter().position(|&b| b == 0x36).unwrap());
    }

    const REF_HDR: &str = "decl @__forge_wasm_musttail(i32) -> i32 import nounwind\ndecl @g(i32) -> i32 import\ndecl @ext_pair(i32) -> i32, i64 import\ndecl @printf(i32, ...) -> i32 import\ndecl @__forge_wasm_memory_grow(i32) -> i32 import\n";
    let marked = "  a = symbol_addr @g\n  p = call @__forge_wasm_musttail(a)\n";
    for (decl, body, why) in [
        ("(i32) -> i32 export", format!("  sig0 = (i32) -> i32\nblock0(x: i32):\n{marked}  r = call_indirect sig0, p(x)\n  one = iconst.i32 1\n  s = iadd r, one\n  return s\n"), "not followed by the return"),
        ("(i32) -> i32 export", format!("  sig0 = (i32) -> i32\nblock0(x: i32):\n{marked}  r = call @g(p)\n  return r\n"), "read by more than its call"),
        ("(i32) -> i32, i64 local", "  sig0 = (i32) -> i32, i64\nblock0(x: i32):\n  a = symbol_addr @ext_pair\n  p = call @__forge_wasm_musttail(a)\n  u, v = call_indirect sig0, p(x)\n  return u, v\n".into(), "through a hidden pointer"),
        ("(i32) -> i32 export", "  sig0 = (i32, ...) -> i32\nblock0(x: i32):\n  a = symbol_addr @printf\n  p = call @__forge_wasm_musttail(a)\n  r = call_indirect sig0, p(x, x)\n  return r\n".into(), "C-variadic"),
        ("(i32, ...) -> i32 export", format!("  sig0 = (i32) -> i32\nblock0(x: i32):\n{marked}  r = call_indirect sig0, p(x)\n  return r\n"), "C-variadic"),
        ("(i32) -> i8 sext export", format!("  sig0 = (i32) -> i8\nblock0(x: i32):\n{marked}  r = call_indirect sig0, p(x)\n  return r\n"), "does not return what the caller returns"),
        ("(i32) -> i32 export", "  sig0 = (i32) -> i32\nblock0(x: i32):\n  a = symbol_addr @__forge_wasm_memory_grow\n  p = call @__forge_wasm_musttail(a)\n  r = call_indirect sig0, p(x)\n  return r\n".into(), "pseudo-op"),
    ] {
        let ir = format!("{REF_HDR}func @f{decl} {{\n{body}}}\n");
        for tail in [false, true] {
            let err = tail_compiled(&ir, "f", tail).unwrap_err().to_string();
            assert!(err.contains("guaranteed tail call could not be honored:") && err.contains(why), "{err}");
        }
    }
    assert!(matches!(tail_compiled("decl @__forge_wasm_musttail() import nounwind\nfunc @f() export {\nblock0:\n  call @__forge_wasm_musttail()\n  return\n}\n", "f", true), Err(CodegenError::Invalid(_))));

    // Target feature emission & invoke is never a tail call
    let plain = "decl @g(i32) -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(x: i32):\n  r = call @g(x)\n  return r\n}\n";
    let no_tail = "decl @g(i32) -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(x: i32):\n  _r = call @g(x)\n  return x\n}\n";
    let has_tc = |ir: &str| parse_wasm(&compile_ir(ir)).features.iter().any(|f| f == "+tail-call");
    assert!(!has_tc(plain) && has_tc(&format!("wasm_tail_call\n{plain}")) && !has_tc(&format!("wasm_tail_call\n{no_tail}")));
    let marked_obj = compile_ir("decl @__forge_wasm_musttail(i32) -> i32 import nounwind\ndecl @g(i32) -> i32 import\nfunc @f(i32) -> i32 export {\n  sig0 = (i32) -> i32\nblock0(x: i32):\n  a = symbol_addr @g\n  p = call @__forge_wasm_musttail(a)\n  r = call_indirect sig0, p(x)\n  return r\n}\n");
    assert!(parse_wasm(&marked_obj).features.iter().any(|f| f == "+tail-call") && !contains(&marked_obj, b"__forge_wasm_musttail"));
    let inv = tail_compiled("decl @g(i32) -> i32 import\nfunc @f(i32) -> i32 export {\nblock0(x: i32):\n  r = call @g(x)\n  invoke block1(r), unwind block2\nblock1(v: i32):\n  return v\nblock2:\n  _e = landingpad\n  trap 1\n}\n", "f", true).unwrap();
    assert!(call_ops(&inv) == (1, 0, 0, 0) && !features_used(&inv).contains(WasmFeatures::TAIL_CALL));
}

#[test]
fn runtime_tail_calls_keep_the_stack_flat() {
    run_in_node("tail-calls", r#"
wasm_tail_call
decl @__forge_wasm_musttail(i32) -> i32 import nounwind
func @even(i32) -> i32 export {
  sig0 = (i32) -> i32
block0(n: i32):
  brif n, block1, block2
block1:
  one = iconst.i32 1
  m = isub n, one
  a = symbol_addr @odd
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(m)
  return r
block2:
  t = iconst.i32 1
  return t
}
func @odd(i32) -> i32 local {
  sig0 = (i32) -> i32
  ss0 = slot 64 align 8
block0(n: i32):
  brif n, block1, block2
block1:
  s = stack_addr ss0
  store n, s+60
  k = call @touch(s)
  one = iconst.i32 1
  m = isub k, one
  a = symbol_addr @even
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(m)
  return r
block2:
  f = iconst.i32 0
  return f
}
func @touch(i32) -> i32 local noinline {
block0(s: i32):
  n = load.i32 s+60
  return n
}
func @count(i32, i64) -> i64 export {
block0(n: i32, acc: i64):
  brif n, block1, block2
block1:
  one = iconst.i32 1
  m = isub n, one
  w = uext.i64 n
  sum = iadd acc, w
  r = call @count(m, sum)
  return r
block2:
  return acc
}
func @pair(i32, i64) -> i64, i64 local {
block0(n: i32, acc: i64):
  brif n, block1, block2
block1:
  one = iconst.i32 1
  m = isub n, one
  w = uext.i64 n
  sum = iadd acc, w
  a, b = call @pair(m, sum)
  return a, b
block2:
  z = iconst.i64 7
  return acc, z
}
func @pair_sum(i32) -> i64, i64 export {
block0(n: i32):
  z = iconst.i64 0
  a, b = call @pair(n, z)
  return a, b
}
func @via_slot(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
block0(f: i32, n: i32):
  p = call @__forge_wasm_musttail(f)
  r = call_indirect sig0, p(n)
  return r
}
func @even_addr() -> i32 export {
block0:
  a = symbol_addr @even
  return a
}
"#, r#"
        const sp = e.__stack_pointer.value;
        assert.equal(e.even(10000000), 1); assert.equal(e.even(10000001), 0); assert.equal(e.__stack_pointer.value, sp);
        assert.equal(e.count(10000001, 0n), 50000015000001n);
        const out = sp - 64;
        e.pair_sum(out, 3000000);
        assert.equal(memory.getBigInt64(out, true), 4500001500000n); assert.equal(memory.getBigInt64(out + 8, true), 7n);
        assert.equal(e.via_slot(e.even_addr(), 9000001), 0); assert.equal(e.__stack_pointer.value, sp);
    "#);
}

// ------------------------------------------------------------------ unwinding & tag assembly

fn unwinding_object(ir: &str) -> Vec<u8> {
    let obj = compile_ir(&format!("unwind\nwasm_exception_handling\n{ir}"));
    parse_wasm(&obj);
    obj
}

fn node_exnref_flags() -> Option<&'static [&'static str]> {
    const PROBE: &str = "process.exit(WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,4,1,96,0,0,3,2,1,0,10,13,1,11,0,2,64,31,64,1,2,0,11,11,11]))?0:1)";
    static FOUND: std::sync::OnceLock<Option<&'static [&'static str]>> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| {
        [&[][..], &["--experimental-wasm-exnref"][..]]
            .into_iter()
            .find(|flags| Command::new("node").args(*flags).args(["-e", PROBE]).output().is_ok_and(|r| r.status.success()))
    })
}

fn run_unwinding_in_node(name: &str, ir: &str, js: &str) {
    let obj = unwinding_object(ir);
    let Some(lld) = runtime_linker() else { return };
    let Some(node_flags) = node_exnref_flags() else { return };
    let tmp = TempDir::new(name);
    let (wasm, _) = link_objs(&lld, &tmp.0, &[&obj], &["--export-all", "--export-memory", "--export-table", "--allow-undefined", "--export=__stack_pointer"]);
    let script = format!(r#"
        const assert = require("node:assert/strict");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        const tag = new WebAssembly.Tag({{ parameters: ["i32"] }});
        const host = {{}};
        const e = new WebAssembly.Instance(mod, {{ env: new Proxy({{ __cpp_exception: tag }}, {{
            get: (env, name) => env[name] ?? ((...args) => host[name](...args)),
        }}) }}).exports;
        const memory = new DataView(e.memory.buffer);
        const sp = () => e.__stack_pointer.value;
        {js}
    "#);
    run_node(node_flags, &script, &[&wasm]);
}

#[test]
fn unwinding_objects_features_refusals_and_atomics_interop() {
    const TAG_INDEX_LEB: u8 = 10;
    let catcher = "decl @may_throw(i32) import\nfunc @catcher(i32) -> i32 export {\nblock0(x: i32):\n  call @may_throw(x)\n  invoke block1, unwind block2\nblock1:\n  return x\nblock2:\n  e = landingpad\n  return e\n}\n";
    let obj = unwinding_object(catcher);
    let p = parse_wasm(&obj);
    assert!(p.features.iter().any(|f| f == "+exception-handling"));
    assert!(p.imports.iter().any(|(m, n, d)| m == "env" && n == "__cpp_exception" && d.starts_with("tag 0 ")));
    assert!(p.types.contains(&(vec![0x7F], vec![])));
    let tags: Vec<_> = p.code_relocs.iter().filter(|r| r.0 == TAG_INDEX_LEB).collect();
    assert_eq!(tags.len(), 1);
    let code_start = p.section_starts[p.section_ids.iter().position(|&s| s == 10).unwrap()];
    let mut r = Reader::at(&obj, code_start + 1);
    r.u32().unwrap();
    let site = r.p + tags[0].1 as usize;
    assert_eq!((&obj[site - 4..site], &obj[site..site + 5]), (&[0x1F, 0x40, 0x01, 0x00][..], &[0x80, 0x80, 0x80, 0x80, 0x00][..]));
    assert!(matches!(p.syms.last(), Some(LinkSym::Tag { flags: 0x10, idx: 0, .. })));

    // Opaque pad -> catch_all, no tag; without unwind -> no try_table/feature
    let opaque = unwinding_object(&catcher.replace("return e", "return x"));
    let op_p = parse_wasm(&opaque);
    assert!(!contains(&opaque, b"__cpp_exception") && op_p.code_relocs.iter().all(|r| r.0 != TAG_INDEX_LEB) && contains(&opaque, &[0x1F, 0x40, 0x01, 0x02, 0x00]));
    let plain = compile_ir(catcher);
    assert!(!plain.contains(&0x1F) && parse_wasm(&plain).features.iter().all(|f| f != "+exception-handling"));

    // Refused without feature; throw works with feature
    assert!(lowered_with("unwind\n", catcher).unwrap_err().to_string().contains("exception-handling"));
    let throw = "decl @__forge_wasm_throw(i32, i32) import\nfunc @f(i32) export {\nblock0(x: i32):\n  z = iconst.i32 0\n  call @__forge_wasm_throw(z, x)\n  trap 1\n}\n";
    assert!(lowered_with("", throw).unwrap_err().to_string().contains("exception-handling"));
    let tcf = lowered_with("wasm_exception_handling\n", throw).unwrap();
    assert!(features_used(&tcf) == WasmFeatures::EXCEPTION_HANDLING && contains(&tcf.code, &[0x08, 0x80, 0x80, 0x80, 0x80, 0x00]));

    // Interop with atomics
    let both = unwinding_object("wasm_atomics\ndecl @may_throw(i32) import\ndecl @_Unwind_Resume(i32) import\ndata @count export bss align 4 zero 4\nfunc @counts(i32) -> i32 export {\nblock0(x: i32):\n  call @may_throw(x)\n  invoke block1, unwind block2\nblock1:\n  return x\nblock2:\n  e = landingpad\n  p = symbol_addr @count\n  one = iconst.i32 1\n  _old = atomic_rmw.i32 add seqcst p, one\n  call @_Unwind_Resume(e)\n  trap 1\n}\n");
    let bp = parse_wasm(&both);
    assert!(bp.features.iter().any(|f| f == "+atomics") && bp.features.iter().any(|f| f == "+exception-handling"));
    assert!(contains(&both, &[0x1F, 0x40, 0x01, 0x03, 0x00]) && contains(&both, &[0xFE, 0x1E]) && both.contains(&0x0A));
}

#[test]
fn runtime_unwinding_cleanups_sp_foreign_catch_loops_and_tail_calls() {
    run_unwinding_in_node("unwind-all", r#"
wasm_tail_call
decl @__forge_wasm_musttail(i32) -> i32 import nounwind
decl @__forge_wasm_throw(i32, i32) import
decl @__forge_wasm_catch(i32) -> i32 import
decl @_Unwind_Resume(i32) import
decl @host(i32) import
data @log export bss align 4 zero 4
func @thrower(i32) export {
block0(x: i32):
  brif x, block1, block2
block1:
  z = iconst.i32 0
  call @__forge_wasm_throw(z, x)
  trap 1
block2:
  return
}
func @note(i32) local {
block0(x: i32):
  p = symbol_addr @log
  old = load.i32 p
  ten = iconst.i32 10
  shifted = imul old, ten
  new = iadd shifted, x
  store new, p
  return
}
func @throws(i32, i32) local {
block0(x: i32, foreign: i32):
  brif foreign, block1, block2
block1:
  call @host(x)
  return
block2:
  call @thrower(x)
  return
}
func @cleanup_basic(i32) -> i32 export {
block0(x: i32):
  call @thrower(x)
  invoke block1, unwind block2
block1:
  one = iconst.i32 1
  return one
block2:
  e = landingpad
  two = iconst.i32 2
  call @note(two)
  call @_Unwind_Resume(e)
  trap 1
}
func @catcher_basic(i32) -> i32 export {
block0(x: i32):
  r = call @cleanup_basic(x)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}
func @deep(i32, i32) -> i32 export {
  ss0 = slot 256 align 16
block0(x: i32, depth: i32):
  s = stack_addr ss0
  store depth, s
  brif depth, block1, block2
block1:
  m = iconst.i32 -1
  d = iadd depth, m
  r = call @deep(x, d)
  v = load.i32 s
  r2 = iadd r, v
  return r2
block2:
  call @thrower(x)
  z = iconst.i32 0
  return z
}
func @frameless(i32, i32) -> i32 export {
block0(x: i32, depth: i32):
  r = call @deep(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}
func @framed(i32, i32) -> i32 export {
  ss0 = slot 64 align 8
block0(x: i32, depth: i32):
  s = stack_addr ss0
  store x, s
  r = call @deep(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  s2 = stack_addr ss0
  kept = load.i32 s2
  both = iadd e, kept
  return both
}
func @cleans(i32, i32) -> i32 export {
  ss0 = slot 48 align 8
block0(x: i32, depth: i32):
  s = stack_addr ss0
  store depth, s
  r = call @deep(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  s2 = stack_addr ss0
  kept = load.i32 s2
  call @note(kept)
  call @_Unwind_Resume(e)
  trap 1
}
func @outer(i32, i32) -> i32 export {
block0(x: i32, depth: i32):
  r = call @cleans(x, depth)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}
func @f_cleanup(i32) -> i32 export {
block0(x: i32):
  call @host(x)
  invoke block1, unwind block2
block1:
  one = iconst.i32 1
  return one
block2:
  e = landingpad
  seven = iconst.i32 7
  call @note(seven)
  call @_Unwind_Resume(e)
  trap 1
}
func @f_catches(i32) -> i32 export {
block0(x: i32):
  r = call @f_cleanup(x)
  invoke block1(r), unwind block2
block1(v: i32):
  return v
block2:
  e = landingpad
  return e
}
func @f_opaque(i32) -> i32 export {
block0(x: i32):
  call @host(x)
  invoke block1, unwind block2
block1:
  one = iconst.i32 1
  return one
block2:
  _e = landingpad
  two = iconst.i32 2
  return two
}
func @f_either(i32, i32) -> i32 export {
block0(x: i32, foreign: i32):
  brif foreign, block1, block2
block1:
  call @host(x)
  invoke block3, unwind block4
block2:
  call @thrower(x)
  invoke block3, unwind block5
block3:
  z = iconst.i32 0
  return z
block4:
  e1 = landingpad
  jump block6(e1)
block5:
  e2 = landingpad
  jump block6(e2)
block6(e: i32):
  five = iconst.i32 5
  same = icmp eq e, five
  brif same, block7, block8
block7:
  return e
block8:
  three = iconst.i32 3
  call @note(three)
  call @_Unwind_Resume(e)
  trap 1
}
func @resumes_into_catch(i32) -> i32 export {
block0(x: i32):
  call @thrower(x)
  invoke block1, unwind block2
block1:
  z = iconst.i32 0
  return z
block2:
  e = landingpad
  nine = iconst.i32 9
  call @note(nine)
  call @_Unwind_Resume(e)
  invoke block3, unwind block4
block3:
  trap 1
block4:
  caught = landingpad
  return caught
}
func @wcatch(i32, i32) -> i32 export {
block0(x: i32, foreign: i32):
  call @throws(x, foreign)
  invoke block1, catch block2
block1:
  z = iconst.i32 0
  return z
block2:
  e = landingpad
  a = call @__forge_wasm_catch(e)
  return a
}
func @wcatch_under_cleanup(i32, i32) -> i32 export {
block0(x: i32, foreign: i32):
  call @throws(x, foreign)
  invoke block1, catch block2
block1:
  z = iconst.i32 0
  return z
block2:
  e = landingpad
  a = call @__forge_wasm_catch(e)
  invoke block3, unwind block4
block3:
  return a
block4:
  outer = landingpad
  four = iconst.i32 4
  call @note(four)
  call @_Unwind_Resume(outer)
  trap 1
}
func @cleanup_then_wcatch(i32, i32) -> i32 export {
block0(x: i32, foreign: i32):
  call @throws(x, foreign)
  invoke block1, catch block2
block1:
  z = iconst.i32 0
  return z
block2:
  inner = landingpad
  six = iconst.i32 6
  call @note(six)
  call @_Unwind_Resume(inner)
  invoke block3, catch block4
block3:
  trap 1
block4:
  e = landingpad
  a = call @__forge_wasm_catch(e)
  return a
}
func @chained_wcatch(i32, i32) -> i32 export {
block0(x: i32, foreign: i32):
  brif foreign, block1, block2
block1:
  call @host(x)
  invoke block3, catch block4
block2:
  call @thrower(x)
  invoke block3, catch block5
block3:
  z = iconst.i32 0
  return z
block4:
  e1 = landingpad
  two = iconst.i32 2
  call @note(two)
  jump block6(e1)
block5:
  e2 = landingpad
  jump block6(e2)
block6(e: i32):
  a = call @__forge_wasm_catch(e)
  return a
}
func @looped(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  jump block1(z, z)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block6
block2:
  one = iconst.i32 1
  odd = band i, one
  payload = imul odd, i
  call @thrower(payload)
  invoke block3, unwind block4
block3:
  one2 = iconst.i32 1
  acc2 = iadd acc, one2
  jump block5(acc2)
block4:
  e = landingpad
  hundred = iconst.i32 100
  scaled = imul e, hundred
  acc3 = iadd acc, scaled
  jump block5(acc3)
block5(next: i32):
  one3 = iconst.i32 1
  i2 = iadd i, one3
  jump block1(i2, next)
block6:
  return acc
}
func @throw3(i32) local {
block0(a: i32):
  three = iconst.i32 3
  is3 = icmp eq a, three
  brif is3, block1, block2
block1:
  z = iconst.i32 0
  call @__forge_wasm_throw(z, a)
  trap 1
block2:
  return
}
func @irred_unwind(i32, i32) -> i32 export {
block0(x: i32, k: i32):
  brif x, block1(k), block2(k)
block1(a: i32):
  call @throw3(a)
  invoke block3, unwind block5
block3:
  brif a, block4, block6(a)
block4:
  m = iconst.i32 -1
  b = iadd a, m
  jump block2(b)
block2(b0: i32):
  brif b0, block7, block6(b0)
block7:
  m2 = iconst.i32 -1
  a2 = iadd b0, m2
  jump block1(a2)
block5:
  e = landingpad
  thousand = iconst.i32 1000
  r = iadd e, thousand
  r2 = iadd r, a
  return r2
block6(v: i32):
  return v
}
func @tcount(i32) -> i32 local {
  sig0 = (i32) -> i32
block0(n: i32):
  brif n, block1, block2
block1:
  m = iconst.i32 -1
  d = iadd n, m
  a = symbol_addr @tcount
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(d)
  return r
block2:
  forty = iconst.i32 40
  return forty
}
func @catch_then_tail(i32, i32) -> i32 export {
  sig0 = (i32) -> i32
  ss0 = slot 32 align 8
block0(x: i32, n: i32):
  s = stack_addr ss0
  store n, s
  call @thrower(x)
  invoke block1, unwind block2
block1:
  kept = load.i32 s
  a = symbol_addr @tcount
  p = call @__forge_wasm_musttail(a)
  r = call_indirect sig0, p(kept)
  return r
block2:
  e = landingpad
  a2 = symbol_addr @tcount
  p2 = call @__forge_wasm_musttail(a2)
  r2 = call_indirect sig0, p2(e)
  return r2
}
"#, r#"
        const log = () => memory.getInt32(e.log.value, true);
        const reset = () => memory.setInt32(e.log.value, 0, true);
        const base = sp();

        // 1. Basic cleanup & catch
        assert.equal(e.catcher_basic(0), 1); assert.equal(log(), 0);
        assert.equal(e.catcher_basic(77), 77); assert.equal(log(), 2); assert.equal(sp(), base);
        assert.throws(() => e.cleanup_basic(5), err => err instanceof WebAssembly.Exception && err.is(tag) && err.getArg(tag, 0) === 5);
        assert.equal(log(), 22);

        // 2. SP restoration across deep frames (frameless, framed, cleanup)
        reset();
        assert.equal(e.frameless(0, 10), 55); assert.equal(e.framed(0, 10), 55);
        for (let i = 0; i < 1000; i++) {
            assert.equal(e.frameless(7, 100), 7); assert.equal(sp(), base);
            assert.equal(e.framed(9, 100), 18); assert.equal(sp(), base);
        }
        assert.equal(e.outer(3, 4), 3); assert.equal(log(), 4); assert.equal(e.outer(0, 4), 10); assert.equal(sp(), base);

        // 3. Foreign exceptions & __forge_wasm_catch
        reset();
        const thrown = new Error("embedder");
        const other = new WebAssembly.Exception(new WebAssembly.Tag({ parameters: ["i32"] }), [5]);
        let next = thrown;
        host.host = x => { if (x) throw next; };
        assert.equal(e.f_cleanup(0), 1);
        assert.throws(() => e.f_cleanup(1), err => err === thrown); assert.equal(log(), 7);
        assert.throws(() => e.f_catches(1), err => err === thrown); assert.equal(log(), 77);
        assert.equal(e.f_opaque(1), 2); assert.equal(e.f_opaque(0), 1);
        assert.equal(e.f_either(0, 0), 0); assert.equal(e.f_either(5, 0), 5);
        assert.throws(() => e.f_either(6, 0), err => err instanceof WebAssembly.Exception && err.is(tag) && err.getArg(tag, 0) === 6);
        assert.equal(log(), 773);
        assert.throws(() => e.f_either(1, 1), err => err === thrown);
        assert.equal(e.resumes_into_catch(0), 0); assert.equal(e.resumes_into_catch(8), 8); assert.equal(log(), 7739);
        reset();
        for (const f of [e.wcatch, e.wcatch_under_cleanup, e.cleanup_then_wcatch, e.chained_wcatch]) {
            assert.equal(f(0, 0), 0); assert.equal(f(0, 1), 0); assert.equal(f(9, 0), 9);
        }
        assert.equal(log(), 6);
        for (next of [thrown, other]) {
            reset();
            assert.throws(() => e.wcatch(1, 1), err => err === next); assert.equal(log(), 0);
            assert.throws(() => e.wcatch_under_cleanup(1, 1), err => err === next); assert.equal(log(), 4);
            assert.throws(() => e.cleanup_then_wcatch(1, 1), err => err === next); assert.equal(log(), 46);
            assert.throws(() => e.chained_wcatch(1, 1), err => err === next); assert.equal(log(), 462);
        }

        // 4. Invokes in reducible & irreducible loops + tail calls leaving landing pads
        assert.equal(e.looped(0), 0); assert.equal(e.looped(6), 903); assert.equal(e.looped(1001), 501 + 100 * 500 * 500);
        assert.equal(e.irred_unwind(1, 10), 0); assert.equal(e.irred_unwind(1, 3), 1006);
        assert.equal(e.irred_unwind(0, 4), 1006); assert.equal(e.irred_unwind(0, 1000), 1006);
        assert.equal(e.catch_then_tail(0, 3000000), 40); assert.equal(e.catch_then_tail(3000000, 1), 40);
        assert.equal(sp(), base);
    "#);
}

#[test]
fn tag_assembly_llvm_parity_flags_types_layout_and_linking() {
    const CPP_ASM: &str = ".globl __cpp_exception\n.tagtype __cpp_exception i32\n__cpp_exception:\n";
    let tag_obj = |text: &str| {
        let obj = crate::tag_asm::assemble(text).unwrap_or_else(|| panic!("not tag asm: {text:?}"));
        let p = parse_wasm(&obj);
        assert_eq!((p.section_ids.as_slice(), p.custom_names(), p.features.as_slice()), (&[1, 2, 13, 0, 0][..], vec!["linking", "target_features"], &["+exception-handling".to_string()][..]));
        assert_eq!(p.imports, [("env".into(), "__linear_memory".into(), "memory flags 0x00 min 0 max None".into())]);
        let syms: Vec<_> = p.syms.into_iter().map(|s| match s { LinkSym::Tag { name: Some(n), flags, idx } => (flags, idx, n), o => panic!("{o:?}") }).collect();
        let types: Vec<_> = p.types.into_iter().map(|(pr, rs)| { assert!(rs.is_empty()); pr }).collect();
        assert_eq!(p.tags.len(), syms.len());
        (types, p.tags, syms)
    };

    // 1. Exact LLVM byte parity (unpadded sizes + target_features)
    let llvm: &[u8] = b"\0asm\x01\0\0\0\x01\x85\x80\x80\x80\0\x01\x60\x01\x7f\0\x02\x98\x80\x80\x80\0\x01\x03env\x0f__linear_memory\x02\0\0\x0d\x83\x80\x80\x80\0\x01\0\0\0\xa3\x80\x80\x80\0\x07linking\x02\x08\x94\x80\x80\x80\0\x01\x04\0\0\x0f__cpp_exception";
    let mut want = llvm[..8].to_vec();
    let mut r = Reader::at(llvm, 8);
    while !r.done() {
        let id = r.byte().unwrap();
        let sz = r.u32().unwrap() as usize;
        let mut payload = r.take(sz).unwrap().to_vec();
        if id == 0 && payload.starts_with(b"\x07linking") {
            let mut s = Reader::at(&payload, 9);
            let mut rebuilt = payload[..9].to_vec();
            while !s.done() {
                rebuilt.push(s.byte().unwrap());
                let sub = s.u32().unwrap() as usize;
                uleb32(&mut rebuilt, sub as u32);
                rebuilt.extend_from_slice(s.take(sub).unwrap());
            }
            payload = rebuilt;
        }
        want.push(id);
        uleb32(&mut want, payload.len() as u32);
        want.extend_from_slice(&payload);
    }
    want.extend_from_slice(b"\0\x25\x0ftarget_features\x01+\x12exception-handling");
    let obj = crate::tag_asm::assemble(CPP_ASM).unwrap();
    assert_eq!((&obj, crate::tag_asm::assemble(&format!("{CPP_ASM}\n\n")).unwrap()), (&want, obj.clone()));
    assert_eq!(tag_obj(CPP_ASM), (vec![vec![0x7F]], vec![0], vec![(0, 0, "__cpp_exception".into())]));

    // 2. Symbol flags, multiple tags/types, ordering, ref types, comments/layout, and rejections
    for (dir, fl) in [(".globl t", 0u32), (".global t", 0), ("", 2), (".weak t", 1), (".globl t\n.weak t", 1), (".globl t\n.hidden t", 4), (".hidden t", 6), (".weak t\n.hidden t", 5)] {
        let a = tag_obj(&format!("{dir}\n.tagtype t i32\nt:\n"));
        assert_eq!((&a.2, tag_obj(&format!("t:\n.tagtype t i32\n{dir}\n"))), (&vec![(fl, 0, "t".into())], a.clone()));
    }
    assert_eq!(
        tag_obj(".globl a\n.tagtype a i32, i64\na:\n.globl b\n.tagtype b f32,f64,v128\nb:\n.tagtype c i32, i64\nc:\n.tagtype d\nd:\n"),
        (vec![vec![0x7F, 0x7E], vec![0x7D, 0x7C, 0x7B], vec![]], vec![0, 1, 0, 2], vec![(0, 0, "a".into()), (0, 1, "b".into()), (2, 2, "c".into()), (2, 3, "d".into())])
    );
    assert_eq!(tag_obj(".tagtype b i64\n.tagtype a i32\na:\nb:\n").2, [(2, 0, "a".into()), (2, 1, "b".into())]);
    assert_eq!(tag_obj(".globl b, a\n.tagtype a i32\na:\n.tagtype b i32\nb:\n").2, [(0, 0, "b".into()), (0, 1, "a".into())]);
    assert_eq!(tag_obj(".tagtype r externref, funcref, exnref\nr:\n").0, [vec![0x6F, 0x70, 0x69]]);
    assert_eq!(tag_obj(".tagtype a i32\n.tagtype a i64\na:\n").0, [vec![0x7E]]);

    let canon = crate::tag_asm::assemble(".globl a\n.tagtype a i32, i64\na:\n").unwrap();
    for text in [
        "# c\n  .globl a # x\n// y\n\n.tagtype a i32, i64 // z\na: # w\n",
        "\t.globl\ta\r\n\t.tagtype\ta\ti32 ,\ti64\r\na :\r\n",
        ".globl a; .tagtype a i32,i64; a:",
        ".tagtype a i32,i64\na: .globl a\n",
        ".text\n.globl a\n.tagtype a i32, i64\na:\n",
        ".section .text.a,\"\",@\n.globl a\n.tagtype a i32, i64\na:\n",
    ] {
        assert_eq!(crate::tag_asm::assemble(text).as_ref(), Some(&canon), "{text:?}");
    }
    for non_tag in [
        "", "# nothing\n", ".globl f\n.type f,@function\nf:\n.functype f () -> ()\nend_function\n",
        ".globl a\n.tagtype a i32\na:\nnop\n", ".globl a\n.tagtype a i32\na:\n.int32 0\n",
        ".globl a\n.tagtype a i32\na:\n.globl d\nd:\n", ".globl a\n.tagtype a i32\na:\n.size a, 4\n",
        ".section .data.a,\"\",@\n.globl a\n.tagtype a i32\na:\n", ".section .text.a,\"G\",@,a,comdat\n.globl a\n.tagtype a i32\na:\n",
        ".globl a\n.tagtype a i32\n", ".globl a\n.tagtype a i32\na:\n.globl b\n", ".globl a\n.tagtype a i32\na:\na:\n",
        ".globl a\n.tagtype a i31\na:\n", ".globl a\n.tagtype a i32 i64\na:\n", ".globl a\n.tagtype a i32,\na:\n",
        ".globl a /* b */\n.tagtype a i32\na:\n", ".globl .La\n.tagtype .La i32\n.La:\n", ".GLOBL a\n.tagtype a i32\na:\n",
    ] {
        assert!(crate::tag_asm::assemble(non_tag).is_none(), "{non_tag:?}");
    }

    // 3. Link-time resolution between Forge object and tag_asm object without --allow-undefined
    let Some(lld) = runtime_linker() else { return };
    let Some(node_flags) = node_exnref_flags() else { return };
    let module = unwinding_object("decl @__forge_wasm_throw(i32, i32) import\nfunc @thrower(i32) export {\nblock0(x: i32):\n  z = iconst.i32 0\n  call @__forge_wasm_throw(z, x)\n  trap 1\n}\nfunc @catcher(i32) -> i32 export {\nblock0(x: i32):\n  call @thrower(x)\n  invoke block1, unwind block2\nblock1:\n  return x\nblock2:\n  e = landingpad\n  return e\n}\n");
    let tmp = TempDir::new("tag-asm-link");
    let (wasm, _) = link_objs(&lld, &tmp.0, &[&module, &obj], &["--export=thrower", "--export=catcher", "--export=__cpp_exception"]);
    run_node(node_flags, r#"
        const assert = require("node:assert/strict");
        const mod = new WebAssembly.Module(require("node:fs").readFileSync(process.argv[1]));
        assert.deepEqual(WebAssembly.Module.imports(mod), []);
        const e = new WebAssembly.Instance(mod, {}).exports;
        const tag = e.__cpp_exception;
        assert.ok(tag instanceof WebAssembly.Tag);
        assert.equal(e.catcher(41), 41);
        assert.throws(() => e.thrower(7), err => err instanceof WebAssembly.Exception && err.is(tag) && err.getArg(tag, 0) === 7);
    "#, &[&wasm]);
}
