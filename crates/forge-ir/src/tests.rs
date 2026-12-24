use crate::builder::*;
use crate::parse::parse_module;
use crate::print::module_to_string;
use crate::sidecar::{decode_wire_module, encode_wire_module};
use crate::verify::verify_module;
use crate::*;

const SAMPLE: &str = r#"
decl @ext(i64, i32 sext) -> i64 import
data @tbl local rodata align 8 = "\00\00\00\00\00\00\00\00abc" reloc 0 @ext+4
func @sum(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = iadd v4, v3
  v7 = iconst.i64 1
  v8 = iadd v3, v7
  store aligned v6, v1+8
  v9 = load.i64 notrap aligned v1-8
  jump block1(v8, v6)
block3:
  v10 = stack_addr ss0+8
  v11 = symbol_addr @tbl
  v12 = trunc.i32 v4
  v13 = call @ext(v4, v12)
  v14, v15 = uadd_overflow v13, v4
  switch v15, block4 [0: block5, 1: block4]
block4:
  return v14
block5: cold
  trap 3
}
"#;

fn roundtrip(m: &Module) -> Module {
    verify_module(m).unwrap();
    let text = module_to_string(m);
    let reparsed = parse_module(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    verify_module(&reparsed).unwrap();
    assert_eq!(module_to_string(&reparsed), text);
    let wire = decode_wire_module(&encode_wire_module(m).unwrap()).unwrap();
    verify_module(&wire).unwrap();
    assert_eq!(module_to_string(&wire), text);
    wire
}

fn digest(m: &Module) -> [u8; 32] {
    crate::body_cache::module_digest(m, "k").unwrap()
}

/// The example at the top of [`crate::print`] must parse, verify, and print identically.
#[test]
fn the_documented_text_example_is_valid_ir() {
    let mut example = String::new();
    let mut inside = false;
    for line in include_str!("print.rs").lines() {
        let Some(doc) = line.strip_prefix("//!") else { continue };
        if doc.trim_start().starts_with("```") {
            if inside { break; }
            inside = true;
            continue;
        }
        if inside {
            example.push_str(doc.strip_prefix(' ').unwrap_or(doc));
            example.push('\n');
        }
    }
    let m = parse_module(&example).unwrap_or_else(|e| panic!("{e}\n{example}"));
    verify_module(&m).unwrap();
    assert_eq!(module_to_string(&m), example);
}

#[test]
fn parse_print_wire_errors_and_signatures() {
    let sample = parse_module(SAMPLE).unwrap();
    roundtrip(&sample);

    // vbitrev requires i8x16 and v128 operand/result.
    roundtrip(&parse_module("func @ok(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vbitrev.i8x16 v0\n  return v1\n}\n").unwrap());
    for (ty, sh) in [("v128", "i16x8"), ("v128", "f32x4"), ("v256", "i8x32"), ("v256", "i8x16")] {
        let src = format!("func @f({ty}) -> v128 export {{\nblock0(v0: {ty}):\n  v1 = vbitrev.{sh} v0\n  return v1\n}}\n");
        assert!(verify_module(&parse_module(&src).unwrap()).is_err(), "{ty}/{sh}");
    }

    // Parse error line tracking, forward refs, sparse value names, variadic & composite signatures, win64cc.
    let bad = format!(";{}\nfunc @f() export {{\nblock0:\n  trap 0 42\n}}\n", "x".repeat(2 << 20));
    let err = parse_module(&bad).unwrap_err();
    assert_eq!((err.line, err.msg.as_str()), (4, "trailing tokens after trap: Some(Int(42))"));
    assert_eq!(parse_module("func @f() export {\nblock0:\n  trap 0\n").unwrap_err().line, 0);
    let q = "data @s local rodata align 1 = \"first\nsecond";
    assert_eq!(parse_module(q).unwrap_err().line, 2);
    assert_eq!(parse_module(&format!("{q}\"\nunknown")).unwrap_err().line, 3);

    let fwd = parse_module("func @f(i32) -> i32 export {\nblock0(v0: i32):\n  jump block2\nblock1:\n  v5 = iadd v9, v9\n  v6 = select v0, v9, v5\n  return v6\nblock2:\n  v9 = iconst.i32 -1\n  jump block1\n}\n").unwrap();
    verify_module(&fwd).unwrap();
    assert!(fwd.defined_funcs().next().unwrap().1.insts.iter().any(|i| matches!(i, InstData::Iconst { ty: Type::I32, imm: 0xffff_ffff })));

    let sparse = "func @f(i64, i64) -> i64 export {\nblock0(v1: i64, v01: i64):\n  v999999999999999999999 = isub v1, v01\n  return v999999999999999999999\n}\n";
    assert!(parse_module(sparse).unwrap().to_string().contains("isub v0, v1"));
    assert!(parse_module(&sparse.replace("v01: i64", "v1: i64")).unwrap_err().msg.contains("defined twice"));

    for text in ["(...)", "(f64, i32, ...)", "(f32 aggregate 3 4, f32, f32, i64 aggregate 2 8, i64)", "(f16 aggregate 2 2, f16)"] {
        let m = parse_module(&format!("decl @c{text} import\n")).unwrap();
        assert_eq!(crate::print::sig_to_string(&m.decls.funcs[0].sig), text);
    }
    assert!(parse_module("decl @c(f16 aggregate 2 3) import\n").is_err());

    let mut sig = Signature::new(&[Type::I64], &[Type::I32]);
    sig.call_conv = CallConv::Win64;
    assert!(crate::print::sig_to_string(&sig).contains("win64cc"));
    let mut bs = Vec::new();
    crate::wire::write_signature(&mut crate::wire::Writer::new(&mut bs), &sig);
    assert_eq!(crate::wire::read_signature(&mut crate::wire::Reader::new(&bs)).unwrap(), sig);

    // heap_promoted and lifetime markers roundtrip.
    let mut decls = ModuleDecls::default();
    decls.declare_func("f", Signature::new(&[], &[]), Linkage::Local);
    for (pre_opt, heap_promoted) in [(false, 0u32), (false, 7), (true, 9)] {
        let mut f = Function::new("f", Signature::new(&[], &[]));
        f.pre_opt = pre_opt;
        f.heap_promoted = heap_promoted;
        let b = f.append_block();
        let t = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(b, t);
        let back = crate::parse::parse_function(&crate::print::function_to_string(&f, Some(&decls)), &decls).unwrap();
        assert_eq!((back.pre_opt, back.heap_promoted), (pre_opt, heap_promoted));
    }

    let lt = "\nfunc @scoped(i64) -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\nblock0(v0: i64):\n  v1 = stack_addr ss0\n  lifetime_start ss0\n  store v0, v1\n  v2 = load.i64 v1\n  lifetime_end ss0\n  lifetime_start ss1\n  lifetime_end ss1\n  return v2\n}\n";
    roundtrip(&parse_module(lt).unwrap());
    let bad_lt = parse_module(&lt.replace("lifetime_start ss1", "lifetime_start ss2"));
    assert!(bad_lt.is_err() || verify_module(&bad_lt.unwrap()).is_err());
}

#[test]
fn ssa_builder_aliases_and_analysis() {
    // Loop SSA construction.
    let mut f = Function::new("loop", Signature::new(&[Type::I64], &[Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let [entry, header, body, exit] = std::array::from_fn(|_| b.create_block());
    let n = b.append_block_param(entry, Type::I64);
    let (sum, i) = (b.declare_var(Type::I64), b.declare_var(Type::I64));
    b.switch_to_block(entry); b.seal_block(entry);
    let z = b.iconst(Type::I64, 0); b.def_var(sum, z); b.def_var(i, z); b.jump(header, &[]);
    b.switch_to_block(header);
    let iv = b.use_var(i);
    let c = b.icmp(IntCC::Ult, iv, n); b.brif(c, body, &[], exit, &[]);
    b.switch_to_block(body); b.seal_block(body);
    let (s, iv) = (b.use_var(sum), b.use_var(i));
    let s2 = b.iadd(s, iv); let one = b.iconst(Type::I64, 1); let i2 = b.iadd(iv, one);
    b.def_var(sum, s2); b.def_var(i, i2); b.jump(header, &[]); b.seal_block(header);
    b.switch_to_block(exit); b.seal_block(exit);
    let out = b.use_var(sum); b.ret(&[out]); b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
    assert_eq!(f.block_params(header).len(), 2);

    // Repeated switch edges keep independent SSA args.
    let mut f = Function::new("sw", Signature::new(&[Type::I64], &[Type::I64]));
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let [entry, sw, other, join, single] = std::array::from_fn(|_| b.create_block());
    let inp = b.append_block_param(entry, Type::I64);
    let (common, varying) = (b.declare_var(Type::I64), b.declare_var(Type::I64));
    b.switch_to_block(entry); b.def_var(common, inp); b.brif(inp, sw, &[], other, &[]);
    b.switch_to_block(sw); b.seal_block(sw);
    let first = b.iconst(Type::I64, 7); b.def_var(varying, first);
    let cases: Vec<_> = (0..128).map(|k| (k, if k % 2 == 0 { join } else { single })).collect();
    b.switch(inp, &cases, join);
    b.switch_to_block(other); b.seal_block(other);
    let second = b.iconst(Type::I64, 11); b.def_var(varying, second); b.jump(join, &[]);
    b.switch_to_block(single); b.seal_block(single); b.ret(&[first]);
    b.switch_to_block(join);
    let (x, y) = (b.use_var(common), b.use_var(varying));
    let res = b.iadd(x, y); b.ret(&[res]); b.finalize();
    assert_eq!(f.block_params(join), &[y]);
    crate::verify::verify_function(&f, None).unwrap();

    // Unreachable two-block cycle and self-loop terminate and verify.
    for self_loop in [false, true] {
        let mut f = Function::new("cyc", Signature::new(&[], &[Type::I64]));
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let [entry, a, c, read, exit] = std::array::from_fn(|_| b.create_block());
        let v = b.declare_var(Type::I64);
        b.switch_to_block(entry); let init = b.iconst(Type::I64, 5); b.def_var(v, init); b.jump(exit, &[]);
        if self_loop {
            b.switch_to_block(a); let x = b.use_var(v); let y = b.imul(x, x); b.def_var(v, y); b.jump(a, &[]);
        } else {
            b.switch_to_block(a); b.jump(c, &[]);
            b.switch_to_block(c); let cond = b.iconst(Type::I32, 1); b.brif(cond, a, &[], read, &[]);
            b.switch_to_block(read); let _ = b.use_var(v); b.jump(exit, &[]);
        }
        b.switch_to_block(exit); let r = b.use_var(v); b.ret(&[r]); b.finalize();
        crate::verify::verify_function(&f, None).unwrap();
    }

    // Long alias chain resolution.
    let mut f = Function::default();
    let chain: Vec<_> = (0..4096).map(|k| {
        let inst = f.make_inst(InstData::Iconst { ty: Type::I64, imm: k }, &[Type::I64]);
        f.first_result(inst)
    }).collect();
    for pair in chain.windows(2) { f.replace_uses(pair[0], pair[1]); }
    let args = f.make_list(&[chain[1], chain[0]]);
    let call = f.make_inst(InstData::CallIndirect { sig: SigRef(0), callee: chain[0], args }, &[]);
    let dest = BlockCall { block: Block(0), args };
    let br = f.make_inst(InstData::Brif { cond: chain[2], then_dest: dest, else_dest: dest }, &[]);
    f.resolve_all_aliases();
    let root = *chain.last().unwrap();
    assert_eq!((f.inst_args(call).as_slice(), f.inst_args(br).as_slice()), (&[root; 3][..], &[root; 5][..]));

    // Dominators & loops on SAMPLE.
    let m = parse_module(SAMPLE).unwrap();
    let sf = m.defined_funcs().next().unwrap().1;
    let cfg = analysis::Cfg::compute(sf);
    let dt = analysis::DomTree::compute(sf, &cfg);
    let li = analysis::LoopInfo::compute(sf, &cfg, &dt);
    assert_eq!((li.loops.len(), li.loops[0].blocks.len()), (1, 2));
    assert!(dt.dominates(sf.layout[0], sf.layout[3]) && dt.dominates(sf.layout[1], sf.layout[2]) && !dt.dominates(sf.layout[2], sf.layout[3]));
}

#[test]
fn merge_modules_linking_linkages_attrs_and_clashing_sigs() {
    // Linker semantics: local renaming, mangled local deduplication, import resolution.
    let a = parse_module("decl @g(i64) -> i64 import\ndata @k local rodata align 1 = \"a\"\nfunc @h(i64) -> i64 local {\nblock0(v0: i64):\n  return v0\n}\nfunc @_Rdup(i64) -> i64 local {\nblock0(v0: i64):\n  return v0\n}\nfunc @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @g(v0)\n  v2 = call @h(v1)\n  v3 = call @_Rdup(v2)\n  v4 = symbol_addr @k\n  return v3\n}\n").unwrap();
    let b = parse_module("data @k local rodata align 1 = \"b\"\nfunc @h(i64) -> i64 local {\nblock0(v0: i64):\n  v1 = iconst.i64 1\n  v2 = iadd v0, v1\n  return v2\n}\nfunc @_Rdup(i64) -> i64 local {\nblock0(v0: i64):\n  return v0\n}\nfunc @g(i64) -> i64 hidden {\nblock0(v0: i64):\n  v1 = call @h(v0)\n  v2 = call @_Rdup(v1)\n  v3 = symbol_addr @k\n  return v2\n}\n").unwrap();
    let m = merge_modules(vec![a, b]);
    verify_module(&m).unwrap();
    let names: Vec<&str> = m.defined_funcs().map(|(id, _)| m.decls.func(id).name.as_str()).collect();
    assert_eq!((names.iter().filter(|n| **n == "g").count(), names.iter().filter(|n| n.starts_with("h")).count(), names.iter().filter(|n| n.starts_with("_Rdup")).count()), (1, 2, 1));
    assert!(m.to_string()[m.to_string().find("func @g").unwrap()..].contains("call @h.m1"));

    // Weak/import/export resolution is order-independent.
    use Linkage::{Export, Import, Weak, WeakImport};
    let mk = |l: Linkage, val: u8| {
        let mut m = Module::new();
        let f = m.declare_func("f", Signature::new(&[], &[Type::I64]), l);
        let d = m.declare_data("d", l, DataKind::ReadOnly);
        if l.is_definition() {
            let mut body = Function::new("f", m.decls.func(f).sig.clone());
            let mut ssa = SsaState::default();
            let mut fb = FunctionBuilder::new(&mut body, &mut ssa);
            let e = fb.create_block(); fb.switch_to_block(e); fb.seal_block(e);
            let v = fb.iconst(Type::I64, val.into()); fb.ret(&[v]); fb.finalize();
            m.define_func(f, body);
            m.decls.define_data(d, 1, vec![val], vec![]);
        }
        m
    };
    for (lo, hi) in [(WeakImport, Import), (WeakImport, Weak), (WeakImport, Export), (Import, Weak), (Weak, Export)] {
        for rev in [false, true] {
            let mut v = vec![mk(lo, 1), mk(hi, 2)];
            if rev { v.reverse(); }
            let m = merge_modules(v);
            let f = m.decls.func_by_name("f").unwrap();
            let d = m.decls.data(m.decls.data_by_name("d").unwrap());
            assert_eq!((m.decls.func(f).linkage, d.linkage), (hi, hi));
            assert_eq!(m.body(f).is_some(), hi.is_definition());
        }
    }

    // Staying bodies keep their declaration fields across linkages and mangled locals.
    for first in ["export", "weak", "hidden"] {
        for second in ["export", "weak", "hidden"] {
            let decl = parse_module(&format!("decl @f() -> i64 {first}\n")).unwrap();
            let body = parse_module(&format!("func @f() -> i64 {second} target_features \"avx2\" align 64 {{\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}}\n")).unwrap();
            for mods in [vec![decl.clone(), body.clone()], vec![body, decl]] {
                let m = merge_modules(mods);
                let id = m.decls.func_by_name("f").unwrap();
                assert!(m.body(id).is_some() && m.decls.func(id).target_features() == ["avx2"] && m.decls.func(id).align == 64);
                verify_module(&m).unwrap();
            }
        }
    }
    let ldecl = || parse_module("decl @_Rfoo() -> i64 local\nfunc @caller() -> i64 export {\nblock0:\n  v0 = call @_Rfoo()\n  return v0\n}\n").unwrap();
    let lbody = || parse_module("func @_Rfoo() -> i64 local {\nblock0:\n  v0 = iconst.i64 7\n  return v0\n}\n").unwrap();
    for mods in [vec![ldecl(), lbody()], vec![lbody(), ldecl()]] {
        let m = merge_modules(mods);
        let id = m.decls.func_by_name("_Rfoo").unwrap();
        assert!(m.body(id).is_some() && m.decls.func_by_name("_Rfoo.m1").is_none());
        verify_module(&m).unwrap();
    }
    assert_eq!(merge_modules(vec![lbody(), lbody()]).decls.home[0], HOME_SHARED);

    // nounwind and noreturn merging: strong bodies decide; otherwise all copies must agree.
    let merged_unwind = |copies: &[&str]| -> bool {
        let mods = copies.iter().map(|c| {
            let src = match c.split_once(" body") {
                Some((l, a)) => format!("unwind\nfunc @f() {l}{a} {{\nblock0:\n  return\n}}\n"),
                None => format!("unwind\ndecl @f() {c}\n"),
            };
            parse_module(&src).unwrap()
        }).collect();
        let m = try_merge_modules(mods).unwrap();
        m.decls.may_unwind(m.decls.func_by_name("f").unwrap())
    };
    for (copies, want) in [
        (&["import nounwind", "import"][..], true),
        (&["import nounwind", "import nounwind"], false),
        (&["weak_import", "import nounwind"], true),
        (&["export body nounwind", "import"], false),
        (&["export body", "import nounwind"], true),
        (&["weak body nounwind", "import"], true),
        (&["export nounwind", "weak body"], true),
        (&["import", "weak body", "export body nounwind"], false),
    ] {
        assert_eq!(merged_unwind(copies), want, "{copies:?}");
    }
    // Non-unwinding module unset nounwind does not erase unwinding module's nounwind.
    let imp = |h: &str, a: &str| parse_module(&format!("{h}decl @logf(f32) -> f32 import{a}\n")).unwrap();
    assert!(try_merge_modules(vec![imp("", ""), imp("unwind\n", " nounwind")]).unwrap().decls.funcs[0].nounwind);
    assert!(!try_merge_modules(vec![imp("unwind\n", ""), imp("", " nounwind")]).unwrap().decls.funcs[0].nounwind);

    // noreturn merges conservatively unless a strong body defines it.
    let nr = |a: &str, b: &str| {
        let part = |c: &str| parse_module(&match c.split_once(" body") {
            Some((l, at)) => format!("func @f() {l}{at} {{\nblock0:\n  return\n}}\n"),
            None => format!("decl @f() {c}\n"),
        }).unwrap();
        try_merge_modules(vec![part(a), part(b)]).unwrap().decls.funcs[0].noreturn
    };
    assert!(!nr("import noreturn", "import") && nr("import noreturn", "import noreturn") && !nr("import noreturn", "export body") && nr("import", "export body noreturn") && !nr("import", "weak body noreturn"));

    // Clashing extern signatures (including across invoke and superseded imports) become indirect calls.
    let m1 = parse_module("unwind\ndecl @lookup(i32, i32) -> i32 import\nfunc @c2(i32, i32) -> i32 export {\nblock0(v0: i32, v1: i32):\n  v2 = call @lookup(v0, v1)\n  invoke block1, unwind block2\nblock1:\n  return v2\nblock2: cold\n  v3 = landingpad\n  trap 1\n}\n").unwrap();
    let m2 = parse_module("unwind\ndecl @lookup(i64) -> i32 import\nfunc @c1(i64) -> i32 export {\nblock0(v0: i64):\n  v1 = call @lookup(v0)\n  invoke block1, unwind block2\nblock1:\n  return v1\nblock2: cold\n  v2 = landingpad\n  trap 1\n}\n").unwrap();
    let has_ind = |m: &Module, n: &str| m.body(m.decls.func_by_name(n).unwrap()).unwrap().layout_insts().any(|(_, i)| matches!(m.body(m.decls.func_by_name(n).unwrap()).unwrap().inst(i), InstData::CallIndirect { .. }));
    let merged = try_merge_modules(vec![m1.clone(), m2.clone()]).unwrap();
    verify_module(&merged).unwrap();
    assert!(!has_ind(&merged, "c2") && has_ind(&merged, "c1"));
    let rev = try_merge_modules(vec![m2, m1]).unwrap();
    verify_module(&rev).unwrap();
    assert!(has_ind(&rev, "c2") && !has_ind(&rev, "c1"));

    let i0 = parse_module("decl @s(i32) -> i32 import\nfunc @fi(i32) -> i32 export {\nblock0(v0: i32):\n  v1 = call @s(v0)\n  return v1\n}\n").unwrap();
    let i1 = parse_module("func @s(i32, i32) -> i32 export {\nblock0(v0: i32, v1: i32):\n  v2 = iadd v0, v1\n  return v2\n}\nfunc @fd(i32, i32) -> i32 export {\nblock0(v0: i32, v1: i32):\n  v2 = call @s(v0, v1)\n  return v2\n}\n").unwrap();
    let sup = try_merge_modules(vec![i0, i1]).unwrap();
    verify_module(&sup).unwrap();
    assert!(has_ind(&sup, "fi") && !has_ind(&sup, "fd"));
}

#[test]
fn merge_identical_consts_roots_and_statics() {
    let unit = |f: &str, other: &str| parse_module(&format!(
        "data @__forge_alloc.0 local rodata align 4 = \"abcd\"\n\
         data @__forge_alloc.1 local rodata align 4 = \"{other}\"\n\
         data @__forge_alloc.2 local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\\01\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @__forge_alloc.0 reloc 16 @__forge_alloc.1+2\n\
         data @__forge_alloc.3 local data align 4 = \"abcd\"\n\
         data @named.{f} local rodata align 4 = \"abcd\"\n\
         func @{f}(i64) -> i64 export {{\nblock0(v0: i64):\n  v1 = symbol_addr @__forge_alloc.2\n  v2 = symbol_addr @__forge_alloc.3\n  v3 = symbol_addr @named.{f}\n  v4 = symbol_addr @__forge_alloc.1\n  return v1\n}}\n"
    )).unwrap();
    let mut m = merge_modules(vec![unit("f", "wxyz"), unit("g", "wxyz"), unit("h", "wxyZ")]);
    assert_eq!(merge_identical_consts(&mut m), 4);
    verify_module(&m).unwrap();
    assert_eq!((m.decls.datas.len(), merge_identical_consts(&mut m)), (11, 0));
    let d = &m.decls.datas[m.decls.data_by_name("__forge_alloc.2.m2").unwrap().index()];
    assert_eq!(d.relocs[0].target, Symbol::Data(m.decls.data_by_name("__forge_alloc.0").unwrap()));
    assert_eq!((d.relocs[1].target, d.relocs[1].addend), (Symbol::Data(m.decls.data_by_name("__forge_alloc.1.m2").unwrap()), 2));

    let mut used = parse_module("data @__forge_alloc.0 local rodata align 4 = \"abcd\"\ndata @__forge_alloc.1 local rodata align 4 = \"abcd\" used\ndata @__forge_alloc.2 local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @__forge_alloc.0\ndata @__forge_alloc.3 local rodata align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" reloc 0 @__forge_alloc.1 used\n").unwrap();
    assert_eq!(merge_identical_consts(&mut used), 2);
    assert!(used.decls.datas.len() == 2 && used.decls.datas.iter().all(|d| d.used && d.is_root()));

    let stat_src = "data @__forge_alloc.0 local rodata align 8 = \"\\2a\\00\\00\\00\\00\\00\\00\\00\"\ndata @__forge_alloc.1 local rodata align 8 = \"\\2a\\00\\00\\00\\00\\00\\00\\00\"\ndata @FOO hidden rodata align 8 = \"\\2a\\00\\00\\00\\00\\00\\00\\00\"\ndata @PUB export rodata align 8 = \"\\63\\00\\00\\00\\00\\00\\00\\00\"\ndata @__forge_alloc.2 local rodata align 8 = \"\\63\\00\\00\\00\\00\\00\\00\\00\"\nfunc @f() -> i64 export {\nblock0:\n  v0 = symbol_addr @__forge_alloc.0\n  v1 = symbol_addr @__forge_alloc.1\n  v2 = symbol_addr @__forge_alloc.2\n  return v0\n}\n";
    let mut with_stat = parse_module(stat_src).unwrap();
    assert_eq!(merge_identical_consts_with_statics(&mut with_stat), 2);
    verify_module(&with_stat).unwrap();
    assert!(with_stat.decls.data_by_name("__forge_alloc.0").is_none() && with_stat.decls.data_by_name("__forge_alloc.2").is_some());
}

#[test]
fn debug_info_locs_vars_levels_and_merge() {
    let unit = |dir: &str, f: &str, files: &[&str], file: u32| {
        let dfiles: String = files.iter().map(|n| format!("dfile \"{n}\"\n")).collect();
        format!(
            "debug \"forge\" \"{f}\" \"{dir}\"\n{dfiles}dfunc @{f} \"m::{f}\" {file} 6\ndfunc @dead_{f} \"m::dead\" 0 1\n\
             decl @dead_{f}(i64) -> i64 import\n\n\
             func @{f}(i64) -> i64 export {{\nblock0(v0: i64):\n  loc {file} 7 5\n  v1 = iconst.i64 1\n  v2 = iadd v0, v1\n  loc {file} 9 0\n  return v2\n}}\n"
        )
    };
    let ta = unit("/a", "f", &["unused.rs", "src/lib.rs"], 1);
    let a = parse_module(&ta).unwrap();
    assert_eq!(module_to_string(&a), ta);
    let (dir, abs) = if cfg!(windows) { ("C:/work/b", "D:/src/x.rs") } else { ("/b", "/abs/x.rs") };
    let m = merge_modules(vec![a, parse_module(&unit(dir, "g", &["src/lib.rs", abs], 1)).unwrap(), parse_module(&unit("/a", "h", &["src/lib.rs"], 0)).unwrap()]);
    let d = m.decls.debug.as_ref().unwrap();
    assert_eq!((d.files.as_slice(), d.funcs.len()), (&["src/lib.rs".to_string(), abs.to_string()][..], 3));
    for bad in ["loc 12345", "loc 4294967296", "loc 268435456 1 1", "loc 1 16777216 1", "loc 1 1 4096", "loc 1 1"] {
        assert!(parse_module(&ta.replacen("loc 1 7 5", bad, 1)).is_err(), "{bad}");
    }

    // Weak debug entry is superseded only when the stronger module brings a body.
    let weak = parse_module("debug \"forge\" \"u\" \"/a\"\ndfile \"a.rs\"\ndfunc @f \"m::f\" 0 6\nfunc @f() -> i64 weak {\nblock0:\n  v0 = iconst.i64 1\n  return v0\n}\n").unwrap();
    let strong_decl = parse_module("decl @f() -> i64 export\n").unwrap();
    let m1 = merge_modules(vec![weak.clone(), strong_decl]);
    assert_eq!(m1.decls.debug.as_ref().unwrap().funcs[0].line, 6);
    let strong_body = parse_module("debug \"forge\" \"u\" \"/b\"\ndfile \"b.rs\"\ndfunc @f \"m::f\" 0 9\nfunc @f() -> i64 export {\nblock0:\n  v0 = iconst.i64 2\n  return v0\n}\n").unwrap();
    let m2 = merge_modules(vec![weak, strong_body]);
    assert_eq!(m2.decls.debug.as_ref().unwrap().funcs.len(), 1);
    assert_eq!(m2.decls.debug.as_ref().unwrap().funcs[0].line, 9);

    // DebugLevel text/wire/merge widening.
    for (tag, want) in [("", DebugLevel::Full), (" full", DebugLevel::Full), (" limited", DebugLevel::Limited), (" line_tables_only", DebugLevel::LineTablesOnly)] {
        let src = format!("debug \"forge\" \"u\" \"/src\"{tag}\ndfile \"a.rs\"\ndfunc @f \"u::f\" 0 1\nfunc @f() export {{\nblock0:\n  return\n}}\n");
        let m = parse_module(&src).unwrap();
        assert_eq!(roundtrip(&m).decls.debug.as_ref().unwrap().level, want);
    }
    let mk_lvl = |s: &str, l: &str| parse_module(&format!("debug \"forge\" \"u\" \"/src\" {l}\ndfile \"a.rs\"\ndfunc @{s} \"u::{s}\" 0 1\nfunc @{s}() export {{\nblock0:\n  return\n}}\n")).unwrap();
    assert_eq!(try_merge_modules(vec![mk_lvl("a", "line_tables_only"), mk_lvl("b", "line_tables_only")]).unwrap().decls.debug.as_ref().unwrap().level, DebugLevel::LineTablesOnly);
    assert_eq!(try_merge_modules(vec![mk_lvl("a", "line_tables_only"), mk_lvl("b", "limited")]).unwrap().decls.debug.as_ref().unwrap().level, DebugLevel::Limited);
    assert_eq!(try_merge_modules(vec![mk_lvl("a", "limited"), mk_lvl("b", "full")]).unwrap().decls.debug.as_ref().unwrap().level, DebugLevel::Full);

    // DebugVar i64 offsets, bounds checks, sorting invariant past 32 entries, and merge remapping.
    let mut src = String::new();
    for i in 0..40 { src.push_str(&format!("func @f{i}() export {{\nblock0:\n  return\n}}\n")); }
    let mut vm = parse_module(&src).unwrap();
    let fids: Vec<FuncId> = (0..40).map(|i| vm.decls.func_by_name(&format!("f{i}")).unwrap()).collect();
    let offsets = [0i64, -1, 1i64 << 33, -(1i64 << 40), i64::MIN, i64::MAX];
    let vars: Vec<DebugVar> = fids.iter().enumerate().rev().map(|(i, &func)| DebugVar {
        func, name: format!("v{i}"), type_name: "i64".into(), type_size: 8, type_kind: DebugTypeKind::Signed,
        file: 0, line: (i + 1) as u32, arg: i % 2 == 0, slot: (i != 6).then_some(i as u32), offset: offsets[i % offsets.len()],
    }).collect();
    vm.decls.debug = Some(Box::new(DebugInfo {
        producer: "forge".into(), name: "u".into(), comp_dir: "/src".into(), files: vec!["a.rs".into()],
        funcs: fids.iter().enumerate().map(|(i, &func)| DebugFunc { func, name: format!("f{i}"), linkage_name: format!("f{i}"), file: 0, line: 1 }).collect(),
        vars, ..Default::default()
    }));
    // Unsorted vars fail verify, but wire decode & merge sort them cleanly.
    assert!(verify_module(&vm).is_err());
    let dec = decode_wire_module(&encode_wire_module(&vm).unwrap()).unwrap();
    verify_module(&dec).unwrap();
    let ddbg = dec.decls.debug.as_ref().unwrap();
    assert!(ddbg.vars.is_sorted_by_key(|v| v.func));
    assert!(fids.iter().all(|&fid| ddbg.has_vars_for(fid)));
    assert_eq!(ddbg.vars[0].offset, offsets[0]);
    assert!(try_merge_modules(vec![vm]).unwrap().decls.debug.as_ref().unwrap().vars.is_sorted_by_key(|v| v.func));

    let mut bad = dec;
    bad.decls.debug.as_mut().unwrap().vars[0].func = FuncId(999);
    assert!(verify_module(&bad).is_err() && try_merge_modules(vec![bad.clone()]).is_err());
    let mut bad_bs = Vec::new();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut bad_bs), &bad.decls);
    assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&bad_bs)).is_err());
}

#[test]
fn module_metadata_wire_merge_and_cache() {
    // Mixed pointer widths rejected on merge and wire decode.
    let base = "func @f() export {\nblock0:\n  return\n}\n";
    let narrow = parse_module(&format!("ptr32\n{base}")).unwrap();
    let wide = parse_module(base).unwrap();
    assert!(try_merge_modules(vec![narrow.clone(), wide]).unwrap_err().contains("pointer widths"));
    let mut broken = narrow;
    broken.bodies[0].as_mut().unwrap().ptr_32 = false;
    assert!(try_merge_modules(vec![broken.clone()]).unwrap_err().contains("pointer widths"));
    assert!(decode_wire_module(&encode_wire_module(&broken).unwrap()).is_err());

    // Section, used, compiler_used, data_aliases, home, whole_program, func align, stack_protector, block hints.
    let meta_src = concat!(
        "whole_program\nhome 0 2 4294967294\n",
        "data @a export data align 8 = \"\\00\\00\\00\\00\\00\\00\\00\\00\" used section \"my_sec\"\n",
        "data @b local rodata align 1 = \"k\" compiler_used\n",
        "data_alias @al weak @a\n",
        "decl @ext() import align 64\n",
        "func @f() -> i64 export align 4096 {\n  stack_protector strong\n  ss0 = slot 16 align 1\nblock0:\n  jump block1\nblock1: cold aside\n  v0 = iconst.i64 7\n  return v0\n}\n",
    );
    let m = parse_module(meta_src).unwrap();
    let back = roundtrip(&m);
    assert_eq!((back.decls.whole_program, back.decls.home.as_slice()), (true, &[0, 2, HOME_SHARED][..]));
    let da = back.decls.data(back.decls.data_by_name("a").unwrap());
    assert_eq!((da.section.as_deref(), da.used, da.is_root()), (Some("my_sec"), true, true));
    assert!(back.decls.data(back.decls.data_by_name("b").unwrap()).compiler_used);
    assert_eq!((back.decls.data_aliases.len(), back.decls.func(back.decls.func_by_name("f").unwrap()).align), (1, 4096));
    assert_eq!(back.body(back.decls.func_by_name("f").unwrap()).unwrap().stack_protector, StackProtector::Strong);
    assert!(back.body(back.decls.func_by_name("f").unwrap()).unwrap().blocks[1].cold && back.body(back.decls.func_by_name("f").unwrap()).unwrap().blocks[1].aside);
    // Strong alias supersedes weak alias on merge.
    let strong_al = parse_module("data @t local rodata align 8 = \"\\09\\00\\00\\00\\00\\00\\00\\00\"\ndata_alias @al export @t\n").unwrap();
    let merged_al = try_merge_modules(vec![m.clone(), strong_al]).unwrap();
    assert_eq!((merged_al.decls.data_aliases.len(), merged_al.decls.data_aliases[0].linkage), (1, Linkage::Export));
    // Invalid func align and stack_protector rejected.
    let mut bad_al = m;
    bad_al.decls.funcs[1].align = 3;
    assert!(verify_module(&bad_al).is_err());
    assert!(parse_module("func @f() export {\n  stack_protector bad\nblock0:\n  return\n}\n").is_err());

    // Function and data sharing one name disambiguate reloc target kinds in text.
    let mut same_name = Module::new();
    let f = same_name.declare_func("x", Signature::new(&[Type::I64], &[]), Linkage::Local);
    let d = same_name.declare_data("x", Linkage::Local, DataKind::ReadOnly);
    same_name.decls.define_data(d, 8, vec![0; 16], vec![
        DataReloc { offset: 0, target: Symbol::Data(d), addend: 3 },
        DataReloc { offset: 8, target: Symbol::Func(f), addend: -4 },
    ]);
    let t = module_to_string(&same_name);
    assert!(t.contains("reloc 0 data @x+3") && t.contains("reloc 8 func @x-4"));
    assert_eq!(parse_module(&t).unwrap().decls.datas[0].relocs, same_name.decls.datas[0].relocs);

    // Wasm features: all 32 combinations roundtrip, merge (OR), distinct digests, and malformed wire rejected.
    let scalar = parse_module(&format!("ptr32\n{base}")).unwrap();
    let mut digests = std::collections::HashSet::new();
    for bits in 0..=0x1Fu8 {
        let feats = WasmFeatures::from_bits(bits).unwrap();
        let kws: String = feats.keywords().map(|k| format!("{k}\n")).collect();
        let m = parse_module(&format!("ptr32\n{kws}{base}")).unwrap();
        assert_eq!(roundtrip(&m).decls.wasm_features, feats);
        assert_eq!(try_merge_modules(vec![scalar.clone(), m.clone()]).unwrap().decls.wasm_features, feats);
        assert!(digests.insert(digest(&m)));
    }
    assert!(parse_module(&format!("ptr32\nwasm_gc\n{base}")).is_err());
    let mut wf_bytes = Vec::new();
    let wf_m = parse_module("ptr32\nwasm_tail_call\nfunc @f() export {\nblock0:\n  return\n}\n").unwrap();
    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut wf_bytes), &wf_m.decls);
    let at = wf_bytes.len() - 2;
    for bad_feat in [0u8, WasmFeatures::TAIL_CALL.bits() | WasmFeatures::SIMD128.bits(), 0x20] {
        let mut b = wf_bytes.clone(); b[at] = bad_feat;
        assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&b)).is_err());
    }
    for bad_f2 in [0x08u8, 0x10] {
        let mut b = wf_bytes.clone(); b[at - 1] |= bad_f2;
        assert!(crate::wire::read_module_decls(&mut crate::wire::Reader::new(&b)).is_err());
    }
    let mut fd_bs = Vec::new();
    crate::wire::write_func_decl(&mut crate::wire::Writer::new(&mut fd_bs), &parse_module("decl @f() import\n").unwrap().decls.funcs[0]);
    *fd_bs.last_mut().unwrap() |= 0x40;
    assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&fd_bs)).is_err());

    // Float flags (commute_float_nans, unordered_float_zeros): roundtrip, conservative AND merge, distinct digests.
    for kw in ["commute_float_nans", "unordered_float_zeros"] {
        let on = parse_module(&format!("{kw}\n{base}")).unwrap();
        let off = parse_module(base).unwrap();
        let on2 = parse_module(&format!("{kw}\nfunc @g() export {{\nblock0:\n  return\n}}\n")).unwrap();
        roundtrip(&on);
        assert_ne!(digest(&on), digest(&off));
        let get = |m: &Module| if kw == "commute_float_nans" { m.decls.commute_float_nans } else { m.decls.unordered_float_zeros };
        assert!(get(&try_merge_modules(vec![on.clone(), on2.clone()]).unwrap()));
        assert!(!get(&try_merge_modules(vec![on, off.clone()]).unwrap()));
        assert!(!get(&try_merge_modules(vec![off, on2]).unwrap()));
    }
}

#[test]
fn target_features_roundtrip_wire_merge_and_implications() {
    let tf = |fs: &[&str]| TargetFeatures::new(fs.iter().map(|s| (*s).to_string()).collect()).unwrap();
    assert_eq!(tf(&["avx2", "aes", "aes"]).as_slice(), &["aes", "avx2"]);
    assert!(TargetFeatures::new(vec![]).is_none() && TargetFeatures::new(vec![String::new()]).is_none());

    // Transitive implications & soundness for x86-64 and aarch64.
    for (sub, sup, arch, want) in [
        ("sse2", "avx2", None, true), ("avx2", "avx512f", None, true), ("fma", "avx512f", None, true),
        ("avx512f", "avx512vbmi", None, true), ("aes", "vaes", None, true), ("pclmulqdq", "vpclmulqdq", None, true),
        ("sse2", "aes", Some(TargetArch::X86_64), true), ("sse2", "aes", Some(TargetArch::AArch64), false),
        ("avx2", "sm4", Some(TargetArch::X86_64), true), ("avx2", "sm4", None, false),
        ("avx2", "avx", None, false), ("fma", "avx2", None, false), ("bmi2", "avx2", None, false),
        ("neon", "dotprod", None, true), ("neon", "sve2", None, true), ("sha2", "sha3", None, true),
        ("fp16", "fhm", None, true), ("rcpc", "rcpc2", None, true),
        ("neon", "aes", Some(TargetArch::AArch64), true), ("neon", "aes", Some(TargetArch::X86_64), false),
        ("neon", "bf16", Some(TargetArch::AArch64), false), ("neon", "i8mm", Some(TargetArch::AArch64), false),
        ("sha3", "sha2", None, false), ("sve2", "sve", None, false),
    ] {
        assert_eq!(tf(&[sub]).is_subset_of_arch(&tf(&[sup]), arch), want, "{sub} <= {sup} ({arch:?})");
    }
    assert!(!tf(&["avx"]).is_subset_of(&tf(&["-avx", "avx2"])));

    let src = "decl @ext(i64) -> i64 import target_features \"vaes,aes,aes\"\nfunc @h(i64) -> i64 local alwaysinline target_features \"avx2, aes\" explicit_target_features {\nblock0(v0: i64):\n  return v0\n}\nfunc @p(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = call @h(v0)\n  return v1\n}\n";
    let m = parse_module(src).unwrap();
    let back = roundtrip(&m);
    assert_eq!(back.decls.func(back.decls.func_by_name("ext").unwrap()).target_features(), &["aes", "vaes"]);
    let h = back.decls.func(back.decls.func_by_name("h").unwrap());
    let p = back.decls.func(back.decls.func_by_name("p").unwrap());
    assert!(h.explicit_target_features && !h.target_features_compatible_with(p) && p.target_features_compatible_with(h));
    for bad in ["decl @b() import target_features \"\"\n", "decl @b() import target_features \"bad feat\"\n", "decl @b() import explicit_target_features\n"] {
        assert!(parse_module(bad).is_err());
    }
    // Wire rejects dangling explicit_target_features and malformed lists.
    let mut pb = Vec::new();
    crate::wire::write_func_decl(&mut crate::wire::Writer::new(&mut pb), p);
    let mut dang = pb.clone(); let lp = dang.len() - 2; dang[lp] |= 0x40;
    assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&dang)).is_err());
    for bad_list in [&[][..], &["avx2", "aes"], &["aes", "aes"], &[""]] {
        let mut bs = pb.clone(); *bs.last_mut().unwrap() |= 0x40;
        let mut w = crate::wire::Writer::new(&mut bs); w.len(bad_list.len());
        for s in bad_list { w.str(s); }
        assert!(crate::wire::read_func_decl(&mut crate::wire::Reader::new(&bs)).is_err());
    }
    // Merge preserves target_features across Import + Export in either order; digest distinguishes them.
    let c0 = parse_module("decl @af() import\n").unwrap();
    let c1 = parse_module("func @af() export target_features \"aes\" explicit_target_features {\nblock0:\n  return\n}\n").unwrap();
    for pair in [vec![c0.clone(), c1.clone()], vec![c1, c0]] {
        let mg = try_merge_modules(pair).unwrap();
        let f = mg.decls.func(mg.decls.func_by_name("af").unwrap());
        assert!(f.target_features() == ["aes"] && f.explicit_target_features);
    }
    assert_ne!(digest(&m), digest(&parse_module(&src.replace(" explicit_target_features", "")).unwrap()));
}

#[test]
fn wide_vectors_v256_and_v512_roundtrip_verify_and_builder() {
    const { assert!(Type::COUNT == 11 && std::mem::size_of::<InstData>() <= 32) };
    assert_eq!((Type::V128.double_vector(), Type::V256.double_vector(), Type::V512.double_vector()), (Some(Type::V256), Some(Type::V512), None));
    assert_eq!((Type::V512.half_vector(), Type::V256.half_vector(), Type::V128.half_vector()), (Some(Type::V256), Some(Type::V128), None));
    assert_eq!((VecShape::ALL.len(), VecShape::WIRE.len()), (6, 18));
    for s in VecShape::WIRE {
        assert_eq!(VecShape::from_name(s.name()), Some(*s));
        assert_eq!(s.lanes() * s.lane_bits(), s.bits());
        assert_eq!(s.bitmask_ty(), if *s == VecShape::I8x64 { Type::I64 } else { Type::I32 });
        assert_eq!(VecShape::with_lane(s.lane_ty(), s.bits()), Some(*s));
    }

    // Full v256 and v512 roundtrip (text + wire) + vector_widths checks.
    let wide_ir = concat!(
        "func @v256_all(v256, v128, i64) -> v256 export {\n  ss0 = slot 32 align 32\nblock0(v0: v256, v1: v128, v2: i64):\n",
        "  v3 = vconcat v1, v1\n  v4 = vhalf.lo v0\n  v5 = vhalf.hi v0\n  v6 = vconcat v4, v5\n",
        "  v7 = iconst.i8 7\n  v8 = splat.i8x32 v7\n  v9 = viadd.i8x32 v3, v8\n  v10 = vbitmask.i8x32 v9\n",
        "  v11 = insertlane.i32x8 v9, v10, 7\n  v12 = extractlane.i32x8 v11, 7\n  v13 = splat.i64x4 v2\n",
        "  v14 = vicmp.i64x4 eq v11, v13\n  v15 = vselect v14, v6, v13\n  v16 = vstof.f32x8 v11\n  v17 = vftos_sat.i32x8 v16\n",
        "  v18 = vreduce_iadd.i32x8 v17\n  v19 = iadd v12, v18\n  v20 = insertlane.i32x8 v15, v19, 0\n",
        "  v21 = stack_addr ss0\n  store v20, v21\n  v22 = load.v256 v21\n  return v22\n}\n",
        "func @v512_all(v512, v256, i64) -> v512, i64 export {\n  ss0 = slot 64 align 64\nblock0(v0: v512, v1: v256, v2: i64):\n",
        "  v3 = vconcat v1, v1\n  v4 = vhalf.lo v0\n  v5 = vhalf.hi v0\n  v6 = vconcat v4, v5\n",
        "  v7 = iconst.i8 7\n  v8 = splat.i8x64 v7\n  v9 = viadd.i8x64 v3, v8\n  v10 = vbitmask.i8x64 v9\n",
        "  v11 = insertlane.i64x8 v9, v10, 7\n  v12 = extractlane.i32x16 v11, 15\n  v13 = splat.i64x8 v2\n",
        "  v14 = vicmp.i64x8 eq v11, v13\n  v15 = vselect v14, v6, v13\n  v16 = vstof.f32x16 v11\n  v17 = vftos_sat.i32x16 v16\n",
        "  v18 = vreduce_iadd.i32x16 v17\n  v19 = iadd v12, v18\n  v20 = insertlane.i32x16 v15, v19, 0\n",
        "  v21 = stack_addr ss0\n  store v20, v21\n  v22 = load.v512 v21\n  return v22, v10\n}\n",
    );
    let m = parse_module(wide_ir).unwrap();
    roundtrip(&m);
    assert_eq!(m.body(m.decls.func_by_name("v256_all").unwrap()).unwrap().vector_widths(), (true, false));
    assert_eq!(m.body(m.decls.func_by_name("v512_all").unwrap()).unwrap().vector_widths(), (true, true));
    let widths = |s: &str| parse_module(s).unwrap().defined_funcs().next().unwrap().1.vector_widths();
    assert_eq!(widths("func @f(v128) -> v128 export {\nblock0(v0: v128):\n  return v0\n}\n"), (false, false));
    assert_eq!(widths("func @f(i8) -> i64 export {\nblock0(v0: i8):\n  v1 = splat.i8x64 v0\n  v2 = vbitmask.i8x64 v1\n  return v2\n}\n"), (false, true));

    // Invalid wide-vector IR rejected by verifier and parser.
    for (src, needle) in [
        ("func @f(v512) -> v512 export {\nblock0(v0: v512):\n  v1 = vconcat v0, v0\n  return v1\n}\n", "vconcat"),
        ("func @f(v256, v128) -> v256 export {\nblock0(v0: v256, v1: v128):\n  v2 = vconcat v0, v1\n  return v2\n}\n", "vconcat"),
        ("func @f(v128) -> v128 export {\nblock0(v0: v128):\n  v1 = vhalf.lo v0\n  return v1\n}\n", "vhalf"),
        ("func @f(v512) -> v128 export {\nblock0(v0: v512):\n  v1 = vhalf.lo v0\n  return v1\n}\n", "v128"),
        ("func @f(v128) -> v256 export {\nblock0(v0: v128):\n  v1 = viadd.i32x8 v0, v0\n  return v1\n}\n", "v256"),
        ("func @f(v256) -> v512 export {\nblock0(v0: v256):\n  v1 = viadd.i32x16 v0, v0\n  return v1\n}\n", "v512"),
        ("func @f(v512) -> i32 export {\nblock0(v0: v512):\n  v1 = vbitmask.i8x64 v0\n  return v1\n}\n", "return"),
        ("func @f(v512, v256) -> v512 export {\nblock0(v0: v512, v1: v256):\n  v2 = vselect v0, v1, v0\n  return v2\n}\n", "vselect"),
        ("func @f(v256) -> v128 export {\nblock0(v0: v256):\n  v1 = shuffle v0, v0, [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]\n  return v1\n}\n", "shuffle"),
        ("func @f(v256) -> v256 export {\nblock0(v0: v256):\n  v1 = vpopcnt.i8x32 v0\n  return v1\n}\n", "invalid"),
        ("func @f(v512) -> v512 export {\nblock0(v0: v512):\n  v1 = vswizzle.i8x64 v0, v0\n  return v1\n}\n", "invalid"),
        ("func @f(v512) -> i128 export {\nblock0(v0: v512):\n  v1 = bitcast.i128 v0\n  return v1\n}\n", "bitcast"),
        ("func @f(i8, v256) -> v256 export {\nblock0(v0: i8, v1: v256):\n  v2 = select v0, v1, v1\n  return v2\n}\n", "select"),
        ("func @f(i64) -> v256 export {\nblock0(v0: i64):\n  v1 = atomic_load.v256 acquire v0\n  return v1\n}\n", "atomic_load"),
        ("func @f(i64, v512) export {\nblock0(v0: i64, v1: v512):\n  atomic_store release v1, v0\n  return\n}\n", "atomic_store"),
        ("func @f(i64, v128) -> v128 export {\nblock0(v0: i64, v1: v128):\n  v2 = atomic_cas.v128 seqcst v0, v1, v1\n  return v2\n}\n", "atomic_cas"),
    ] {
        let err = verify_module(&parse_module(src).unwrap()).expect_err(src);
        assert!(err.msg.contains(needle), "{needle} not in {}", err.msg);
    }
    assert!(parse_module("func @f(v256) -> i8 export {\nblock0(v0: v256):\n  v1 = extractlane.i8x32 v0, 32\n  return v1\n}\n").is_err());
    assert!(parse_module("func @f(v512) -> i8 export {\nblock0(v0: v512):\n  v1 = extractlane.i8x64 v0, 64\n  return v1\n}\n").is_err());

    // Builder uninitialized zero materialization and width helpers.
    for ty in [Type::V256, Type::V512] {
        let mut f = Function::new("z", Signature::new(&[], &[ty]));
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let e = b.create_block(); b.switch_to_block(e); b.seal_block(e);
        let var = b.declare_var(ty); let v = b.use_var(var); b.ret(&[v]); b.finalize();
        crate::verify::verify_function(&f, None).unwrap();
    }
    let mut f = Function::new("b", Signature::new(&[Type::V256], &[Type::V256, Type::I64]));
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let e = b.create_block(); let p = b.append_block_param(e, Type::V256);
    b.switch_to_block(e); b.seal_block(e);
    let wide = b.vconcat(p, p); let mask = b.vbitmask(VecShape::I8x64, wide); let hi = b.vhalf(true, wide);
    b.ret(&[hi, mask]); b.finalize();
    crate::verify::verify_function(&f, None).unwrap();
    assert_eq!((f.value_type(wide), f.value_type(mask), f.value_type(hi)), (Type::V512, Type::I64, Type::V256));
}
