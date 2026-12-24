//! End-to-end tests that compile Rust sources with the built backend plugin.
//! Skipped until the plugin exists (`FORGE_BACKEND`, sibling of test binary, or `target-plugin/release`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::test_support::{
    ScratchDir, clean_rustc, compile_compare_llvm, disasm, disasm_funcs_lower, disasm_intel, extract_ir_func,
    extract_rlib_objs, find_objdump, forge_rustc, has_target_core, has_target_std, host_triple, plugin,
    rosetta_target, run_ok, run_stdout, rustc, workspace_root, x86_run_target,
};

fn gnu_as_before_2_41() -> bool {
    let Ok(out) = Command::new("as").arg("--version").output() else { return false };
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().next().filter(|l| l.starts_with("GNU assembler")) else { return false };
    let num = |p: &str| p.chars().take_while(char::is_ascii_digit).collect::<String>().parse::<u32>().ok();
    let mut parts = line.split_whitespace().last().unwrap_or("").split('.').map(num);
    matches!((parts.next().flatten(), parts.next().flatten()), (Some(2), Some(m)) if m < 41)
}

fn native_object(dir: &Path, text: &str) -> String {
    let (source, object) = (dir.join("native.c"), dir.join("native.o"));
    std::fs::write(&source, text).unwrap();
    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    run_ok(Command::new(cc).args(["-O1", "-fexceptions", "-c", "-o"]).arg(&object).arg(&source), "native.c");
    format!("-Clink-arg={}", object.display())
}

fn whole_program_rustc(plugin: &Path, dir: &Path, source: &str, program: bool, args: &[&str]) -> Command {
    let mut cmd = forge_rustc(plugin);
    cmd.args(["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1"])
        .args(if program { ["--crate-type=bin", "-Clto=fat"] } else { ["--crate-type=rlib", "-Clinker-plugin-lto"] })
        .arg("-L")
        .arg(dir)
        .arg("--out-dir")
        .arg(dir)
        .args(args)
        .arg(dir.join(format!("{source}.rs")))
        .env("FORGE_LTO", "1")
        .env("FORGE_TIME", "1");
    cmd
}

fn build_whole_program(plugin: &Path, dir: &Path, source: &str, program: bool, args: &[&str]) -> String {
    let out = run_ok(&mut whole_program_rustc(plugin, dir, source, program, args), &format!("{source} {args:?}"));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Niche-producing unsafe constructor promises nonzero via MIR assume; checked constructor retains its zero branch.
#[test]
fn niche_constructor_assume_elides_only_redundant_switch() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("niche-assume");
    let src = dir.write(
        "probe.rs",
        r#"
use std::num::NonZeroU32;
#[inline(always)] unsafe fn nth(first: NonZeroU32, index: u32) -> NonZeroU32 {
    unsafe { NonZeroU32::new_unchecked(first.get().wrapping_add((index & 4095) * 2)) }
}
#[inline(always)] unsafe fn lookup(first: Option<NonZeroU32>, slot: u32) -> Option<NonZeroU32> { Some(unsafe { nth(first?, slot) }) }
#[unsafe(no_mangle)] pub unsafe extern "C" fn niche_unchecked(base: *const NonZeroU32, slot: u32, arena: *const u32) -> u32 {
    let first = unsafe { base.add((slot >> 12) as usize).read() };
    let Some(h) = (unsafe { lookup(Some(first), slot) }) else { return 0 };
    unsafe { arena.add(h.get() as usize * 2 + 2).read() }
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn niche_checked(base: *const NonZeroU32, slot: u32, arena: *const u32) -> u32 {
    let first = unsafe { base.add((slot >> 12) as usize).read() };
    let Some(h) = NonZeroU32::new(first.get().wrapping_add((slot & 4095) * 2)) else { return 0 };
    unsafe { arena.add(h.get() as usize * 2 + 2).read() }
}
"#,
    );
    let out = run_ok(
        forge_rustc(&plugin)
            .env("FORGE_NO_LLVM_FALLBACK", "1")
            .env("FORGE_DUMP_IR", "1")
            .env("FORGE_DUMP_FILTER", "niche_")
            .args(["--edition=2024", "--crate-type=lib", "-Copt-level=3", "-Cpanic=abort", "--emit=obj", "-o"])
            .arg(dir.join("probe.o"))
            .arg(&src),
        "niche-assume",
    );
    let ir = String::from_utf8_lossy(&out.stderr);
    let unchecked = extract_ir_func(&ir, "niche_unchecked");
    let checked = extract_ir_func(&ir, "niche_checked");
    assert!(!unchecked.contains("switch ") && !unchecked.contains("brif "), "{unchecked}");
    assert!(checked.contains("switch ") || checked.contains("brif "), "{checked}");
}

/// Exercises rustc target-cpu and function-feature propagation for BMI1/BMI2/LZCNT.
#[test]
fn scalar_bmi_codegen_and_native_fallback() {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return;
    }
    let Some(plugin) = plugin() else { return };
    run_ok(
        Command::new("sh").arg(workspace_root().join("tests/run_scalar_bmi.sh")).env("PLUGIN", plugin),
        "run_scalar_bmi.sh",
    );
}

#[test]
fn emit_llvm_ir_writes_forge_ir() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("emit-ir");
    let src = dir.write(
        "clashing_statics.rs",
        r#"
pub mod before {
    #[unsafe(no_mangle)] pub static GLOBAL1: [u8; 1] = [1];
    unsafe extern "C" { pub static GLOBAL3: [u8; 1]; }
    pub unsafe fn first() -> u8 { unsafe { GLOBAL3[0] } }
}
pub mod inner {
    unsafe extern "C" { pub static GLOBAL1: u8; pub static GLOBAL2: u8; pub static GLOBAL3: u8; }
    pub fn call() -> u8 { unsafe { GLOBAL1 + GLOBAL2 + GLOBAL3 } }
}
pub mod after { #[unsafe(no_mangle)] pub static GLOBAL2: [u8; 1] = [2]; }
"#,
    );
    let ll = dir.join("clashing.ll");
    for emit in ["llvm-ir", "llvm-ir,obj", "llvm-ir,link"] {
        let _ = std::fs::remove_file(&ll);
        let out = run_ok(
            forge_rustc(&plugin)
                .args(["--edition=2021", "--crate-type=rlib", "--crate-name=clashing", "-Cno-prepopulate-passes"])
                .arg(format!("--emit={emit}"))
                .arg("--out-dir")
                .arg(dir.path())
                .arg(&src),
            emit,
        );
        assert!(out.stderr.is_empty(), "--emit={emit}: {}", String::from_utf8_lossy(&out.stderr));
        let text = std::fs::read_to_string(&ll).unwrap();
        assert!(text.starts_with("; Forge IR of codegen unit clashing."), "--emit={emit}: {text}");
        for sym in ["@GLOBAL1", "@GLOBAL2", "@GLOBAL3"] {
            assert!(text.contains(sym), "--emit={emit}: missing {sym}");
        }
    }
    assert!(dir.join("clashing.o").is_file() && dir.join("libclashing.rlib").is_file());
}

/// `black_box` reloads small/unused/large aggregates via volatile loads and avoids `v128` on default wasm32.
#[test]
fn black_box_ir_reloads_and_wasm32_no_v128() {
    use forge_ir::{InstData, MemFlags, MemOpKind, Type};

    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("black-box-ir");
    let src = dir.write(
        "probe.rs",
        r#"
#[unsafe(no_mangle)] pub fn used() -> u64 { let a = std::hint::black_box([11u64, 31]); a[0] + a[1] }
#[unsafe(no_mangle)] pub fn unused(x: u8) { std::hint::black_box([x; 15]); }
#[unsafe(no_mangle)] pub fn large() -> u8 { std::hint::black_box([11u8; 65536])[1234] }
#[unsafe(no_mangle)] pub fn large_equal(x: u8) -> bool { std::hint::black_box([x; 65536])[1234] == x }
#[unsafe(no_mangle)] pub fn large_unused(x: u8) { std::hint::black_box([x; 65536]); }
"#,
    );
    run_ok(
        forge_rustc(&plugin)
            .args(["--edition=2024", "--crate-type=lib", "-O", "-Cpanic=abort", "--emit=llvm-ir", "--out-dir"])
            .arg(dir.path())
            .arg(&src),
        "black_box host",
    );
    let mut m = forge_ir::parse::parse_module(&std::fs::read_to_string(dir.join("probe.ll")).unwrap()).unwrap();
    forge::optimize_module(&mut m, forge::OptLevel::O3);
    for (name, size) in [("used", 16), ("unused", 15)] {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let mut bytes = 0;
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::Load { ty, flags, .. } if flags.contains(MemFlags::VOLATILE) => {
                    assert!(ty.is_int() && ty.bits() <= 64);
                    bytes += ty.bits() / 8;
                }
                InstData::Store { flags, .. } => assert!(!flags.contains(MemFlags::VOLATILE)),
                InstData::Return { args } if name == "used" => {
                    assert!(f.iconst_value(f.list(args)[0]).is_none(), "folded through black_box");
                }
                _ => {}
            }
        }
        assert_eq!(bytes, size, "{name}");
    }
    for name in ["large", "large_equal", "large_unused"] {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let (mut init, mut reload) = (false, false);
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::MemOp { kind: MemOpKind::Set, .. } => init = true,
                InstData::MemOp { kind: MemOpKind::Move, args: [_, src, _] } => {
                    reload = matches!(f.value_inst_data(src), Some(InstData::Load { flags, .. }) if flags.contains(MemFlags::VOLATILE));
                }
                InstData::Return { args } if name != "large_unused" => {
                    assert!(f.iconst_value(f.list(args)[0]).is_none(), "folded through black_box:\n{f}");
                }
                _ => {}
            }
        }
        assert!(init && reload, "{name}:\n{f}");
    }

    let target = "wasm32-unknown-unknown";
    if !has_target_std(target) {
        return;
    }
    let wsrc = dir.write(
        "wasm.rs",
        r#"
use std::hint::black_box;
#[repr(C)] #[derive(Clone, Copy)] pub struct Vec4 { pub x: f32, pub y: f32, pub z: f32, pub w: f32 }
#[unsafe(no_mangle)] pub fn vec4_struct(x: f32) -> f32 { let v = black_box(Vec4 { x, y: 2.0, z: 3.0, w: 4.0 }); v.x + v.w }
#[unsafe(no_mangle)] pub fn vec4_array(a: [f32; 4]) -> f32 { let v = black_box(a); v[0] + v[3] }
#[unsafe(no_mangle)] pub fn f64_pair(a: [f64; 2]) -> f64 { let v = black_box(a); v[0] + v[1] }
#[unsafe(no_mangle)] pub fn vec3_array(a: [f32; 3]) -> f32 { let v = black_box(a); v[0] + v[1] + v[2] }
"#,
    );
    run_ok(
        forge_rustc(&plugin)
            .args(["--edition=2024", "--crate-type=lib", "-Copt-level=3", "-Cpanic=abort", "--target", target, "--emit=llvm-ir,obj", "--out-dir"])
            .arg(dir.path())
            .arg(&wsrc),
        "black_box wasm32",
    );
    let ir = std::fs::read_to_string(dir.join("wasm.ll")).unwrap();
    assert!(!ir.contains("v128"), "default wasm32 IR must not contain v128:\n{ir}");
    let mut m = forge_ir::parse::parse_module(&ir).unwrap();
    forge::optimize_module(&mut m, forge::OptLevel::O3);
    for (name, size) in [("vec4_struct", 16), ("vec4_array", 16), ("f64_pair", 16), ("vec3_array", 12)] {
        let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
        let mut bytes = 0;
        for (_, i) in f.layout_insts() {
            for r in f.inst_results(i) {
                assert_ne!(f.value_type(r), Type::V128, "{name}:\n{f}");
            }
            if let InstData::Load { ty, flags, .. } = *f.inst(i)
                && flags.contains(MemFlags::VOLATILE)
            {
                assert!(ty.is_int() && ty.bits() <= 64, "{name}: {ty}");
                bytes += ty.bits() / 8;
            }
        }
        assert_eq!(bytes, size, "{name}");
    }
    if let Some(tool) = find_objdump()
        && tool.file_name().is_some_and(|n| n.to_string_lossy().contains("llvm-objdump"))
        && let Some(asm) = disasm(&dir.join("wasm.o"), &[])
    {
        assert!(!asm.to_ascii_lowercase().contains("v128"), "wasm32 obj has v128:\n{asm}");
    }
}

/// On x86-64 (SSE2 & znver4), `black_box` of 16B float aggregates uses volatile `v128`, keeps distinct barrier slots,
/// preserves vertical `vaddps` vectorization for Mat4, hoists gathers, and avoids GPR<->XMM rebuilds.
#[test]
fn black_box_x86_64_v128_slots_and_vectorization() {
    use forge_ir::{InstData, MemFlags, Type};

    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !has_target_std(target) {
        return;
    }
    let dir = ScratchDir::new("black-box-x86");
    let src = dir.write(
        "probe.rs",
        r#"
use std::hint::black_box;
#[repr(C)] #[derive(Clone, Copy)] pub struct Vec4 { pub x: f32, pub y: f32, pub z: f32, pub w: f32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct Vec3 { pub x: f32, pub y: f32, pub z: f32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct Matrix4 { pub x: Vec4, pub y: Vec4, pub z: Vec4, pub t: Vec4 }
#[derive(Clone, Copy)] pub struct Mat4 { x: [f32; 4], y: [f32; 4], z: [f32; 4], t: [f32; 4] }

#[inline] fn vec4_transform(v: &Vec4, m: &Matrix4) -> Vec4 {
    Vec4 {
        x: m.x.x * v.x + m.y.x * v.y + m.z.x * v.z + m.t.x * v.w,
        y: m.x.y * v.x + m.y.y * v.y + m.z.y * v.z + m.t.y * v.w,
        z: m.x.z * v.x + m.y.z * v.y + m.z.z * v.z + m.t.z * v.w,
        w: m.x.w * v.x + m.y.w * v.y + m.z.w * v.z + m.t.w * v.w,
    }
}
#[inline(always)] fn transform(v: [f32; 4], m: &Mat4) -> [f32; 4] {
    let mut o = [0.0f32; 4];
    for i in 0..4 { o[i] = v[0] * m.x[i] + v[1] * m.y[i] + v[2] * m.z[i] + v[3] * m.t[i]; }
    o
}
#[inline(always)] fn mat_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut o = [[0.0f32; 4]; 4];
    for i in 0..4 { for j in 0..4 { o[i][j] = a[i][0]*b[0][j] + a[i][1]*b[1][j] + a[i][2]*b[2][j] + a[i][3]*b[3][j]; } }
    o
}

#[unsafe(no_mangle)] pub fn transform_single(v: &Vec4, m: &Matrix4) -> f32 {
    let mut acc = 0.0f32; for _ in 0..1000 { acc += black_box(vec4_transform(black_box(v), black_box(m))).x; } acc
}
#[unsafe(no_mangle)] pub fn transform_nested(v: &Vec4, m: &Matrix4) -> f32 {
    let mut acc = 0.0f32; for _ in 0..1000 { acc += black_box(black_box(vec4_transform(black_box(v), black_box(m)))).x; } acc
}
#[unsafe(no_mangle)] pub fn transform_array_single(v: &[f32; 4], m: &[[f32; 4]; 4]) -> f32 {
    let mut acc = 0.0f32;
    for _ in 0..1001 {
        let (v, m) = (black_box(v), black_box(m));
        acc += black_box([
            m[0][0]*v[0] + m[1][0]*v[1] + m[2][0]*v[2] + m[3][0]*v[3],
            m[0][1]*v[0] + m[1][1]*v[1] + m[2][1]*v[2] + m[3][1]*v[3],
            m[0][2]*v[0] + m[1][2]*v[1] + m[2][2]*v[2] + m[3][2]*v[3],
            m[0][3]*v[0] + m[1][3]*v[1] + m[2][3]*v[2] + m[3][3]*v[3],
        ])[0];
    }
    acc
}
#[unsafe(no_mangle)] pub fn from_vec3_nested(v: &Vec3) -> f32 {
    let mut acc = 0.0f32; for _ in 0..1000 { let u = black_box(v); acc += black_box(black_box(Vec4 { x: u.x, y: u.y, z: u.z, w: 1.0 })).x; } acc
}
#[unsafe(no_mangle)] pub fn const_vec4() -> f32 { let a = black_box([1.0f32, 2.0, 3.0, 4.0]); a[0] + a[3] }
#[unsafe(no_mangle)] pub fn unused_vec4(x: f32) { black_box([x; 4]); }
#[unsafe(no_mangle)] pub fn black_box_vec3(v: [f32; 3]) -> f32 { let a = black_box(v); a[0] + a[1] + a[2] }

#[unsafe(no_mangle)] #[inline(never)] pub fn sb_transform_single(v: [f32; 4], m: &Mat4, n: u64) -> f32 {
    let mut acc = 0.0f32; for _ in 0..n { acc += black_box(transform(black_box(v), black_box(m)))[0]; } acc
}
#[unsafe(no_mangle)] #[inline(never)] pub fn sb_from_vec3_single(v: [f32; 3], n: u64) -> f32 {
    let mut acc = 0.0f32; for _ in 0..n { let u = black_box(v); acc += black_box([u[0], u[1], u[2], 1.0])[0]; } acc
}
#[unsafe(no_mangle)] #[inline(never)] pub fn sb_f64x2_single(a: [f64; 2], b: [f64; 2], n: u64) -> f64 {
    let mut acc = 0.0f64;
    for _ in 0..n { let (x, y) = (black_box(a), black_box(b)); acc += black_box([x[0]*y[0]-x[1]*y[1], x[0]*y[1]+x[1]*y[0]])[0]; }
    acc
}
#[unsafe(no_mangle)] #[inline(never)] pub fn sb_mat4_single(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4], n: u64) -> f32 {
    let mut acc = 0.0f32; for _ in 0..n { acc += black_box(mat_mul(&black_box(*a), &black_box(*b)))[0][0]; } acc
}
#[unsafe(no_mangle)] #[inline(never)] pub fn dr_sum4(r: &[f32; 4], n: u64) -> f32 {
    let mut s = 0.0f32; for _ in 0..n { let v = black_box(*r); s += (v[0] + v[1]) + (v[2] + v[3]); } s
}
#[unsafe(no_mangle)] #[inline(never)] pub fn dr_mat4(r: &[[f32; 4]; 4], n: u64) -> f32 {
    let mut s = 0.0f32; for _ in 0..n { s += black_box(*r)[1][2]; } s
}
#[unsafe(no_mangle)] #[inline(never)] pub fn tp_xyzw(x: f32, y: f32, z: f32, w: f32, n: u64) -> f32 {
    let v = [x, y, z, w]; let mut acc = 0.0f32; for _ in 0..n { acc += black_box(v)[0]; } acc
}
"#,
    );

    for (tag, cpu) in [("base", None), ("znver4", Some("-Ctarget-cpu=znver4"))] {
        let out_dir = dir.join(tag);
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut cmd = forge_rustc(&plugin);
        cmd.args(["--edition=2024", "--crate-type=lib", "-Copt-level=3", "-Cpanic=abort", "--target", target, "--emit=llvm-ir,obj", "--out-dir"])
            .arg(&out_dir)
            .args(cpu)
            .arg(&src);
        run_ok(&mut cmd, tag);

        if tag == "base" {
            let mut m = forge_ir::parse::parse_module(&std::fs::read_to_string(out_dir.join("probe.ll")).unwrap()).unwrap();
            forge::optimize_module(&mut m, forge::OptLevel::O3);
            for (name, min_v128) in [
                ("transform_single", 1), ("transform_nested", 2), ("transform_array_single", 1),
                ("from_vec3_nested", 2), ("const_vec4", 1), ("unused_vec4", 1),
            ] {
                let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
                let mut v128 = 0;
                for (_, i) in f.layout_insts() {
                    match *f.inst(i) {
                        InstData::Load { ty: Type::V128, flags, .. } if flags.contains(MemFlags::VOLATILE) => v128 += 1,
                        InstData::Store { flags, .. } => assert!(!flags.contains(MemFlags::VOLATILE), "{name}"),
                        InstData::Return { args } if name == "const_vec4" => {
                            assert!(!matches!(f.value_inst_data(f.list(args)[0]), Some(InstData::Fconst { .. })), "const_vec4 folded");
                        }
                        _ => {}
                    }
                }
                assert!(v128 >= min_v128, "{name}: {v128} < {min_v128}");
            }
            let f = m.body(m.decls.func_by_name("black_box_vec3").unwrap()).unwrap();
            let bytes: u32 = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
                InstData::Load { ty, flags, .. } if flags.contains(MemFlags::VOLATILE) => {
                    assert!(ty.is_int() && ty.bits() <= 64);
                    Some(ty.bits() / 8)
                }
                _ => None,
            }).sum();
            assert_eq!(bytes, 12, "black_box_vec3");
        }

        let Some(asm) = disasm_intel(&out_dir.join("probe.o"), &[]) else { continue };
        let funcs = disasm_funcs_lower(&asm);
        let body = |n: &str| funcs.get(n).unwrap_or_else(|| panic!("{tag}: missing {n}")).as_str();
        let no_gpr = |n: &str, bad: &[&str]| {
            let b = body(n);
            for pat in bad {
                assert!(!b.contains(pat), "{tag} {n}: unexpected `{pat}`:\n{b}");
            }
        };

        if tag == "base" {
            for n in ["transform_single", "transform_nested", "transform_array_single", "from_vec3_nested"] {
                let b = body(n);
                assert!(b.contains("movups") || b.contains("movaps"), "{tag} {n}:\n{b}");
                no_gpr(n, &["\tmovd\t", "\tmovq\t", "\tpinsrq\t", "\tpunpcklqdq\t"]);
            }
        }
        for n in ["sb_transform_single", "sb_f64x2_single"] {
            no_gpr(n, &["\tmovq\t", "\tvmovq\t", "\tpinsrq\t", "\tvpinsrq\t", "\tmovd\t", "\tvmovd\t"]);
            let slots: BTreeSet<&str> = body(n).lines().filter_map(|l| {
                let i = l.find("[rbp - ")?;
                Some(&l[i..=i + l[i..].find(']')?])
            }).collect();
            assert!(slots.len() >= 3, "{tag} {n}: {slots:?}\n{}", body(n));
        }
        {
            let (mut vec_slots, mut int_slots) = (BTreeSet::new(), BTreeSet::new());
            for l in body("sb_from_vec3_single").lines() {
                if let Some(i) = l.find("[rbp - ") && let Some(e) = l[i..].find(']') {
                    let s = &l[i..=i + e];
                    if l.contains("movups") || l.contains("movaps") { vec_slots.insert(s); }
                    else if l.contains("\tmov\t") { int_slots.insert(s); }
                }
            }
            assert!(!vec_slots.is_empty() && !int_slots.is_empty() && vec_slots.is_disjoint(&int_slots),
                "{tag} sb_from_vec3_single: vec={vec_slots:?} int={int_slots:?}");
        }
        {
            let b = body("sb_mat4_single");
            assert_eq!(b.lines().filter(|l| l.contains("\taddps\t") || l.contains("\tvaddps\t")).count(), 12, "{tag} sb_mat4_single:\n{b}");
            assert!(b.lines().filter(|l| l.contains("\taddss\t") || l.contains("\tvaddss\t")).count() <= 1, "{tag} sb_mat4_single:\n{b}");
            assert_eq!(b.lines().filter(|l| l.contains("\tinsertps\t") || l.contains("\tvinsertps\t")).count(), 0, "{tag} sb_mat4_single:\n{b}");
            no_gpr("sb_mat4_single", &["\tmovq\t", "\tvmovq\t", "\tpinsrq\t", "\tvpinsrq\t"]);
        }
        for n in ["dr_sum4", "dr_mat4"] {
            let b = body(n);
            assert!(b.contains("movups") || b.contains("movaps"), "{tag} {n}:\n{b}");
            no_gpr(n, &["\tmovq\t", "\tvmovq\t", "\tpinsrq\t", "\tvpinsrq\t"]);
        }
        let tp = body("tp_xyzw");
        let after = tp.split("\tjbe\t").nth(1).or_else(|| tp.split("\tje\t").nth(1)).unwrap_or_else(|| panic!("{tag} tp_xyzw:\n{tp}"));
        assert!(!after.contains("insertps"), "{tag} tp_xyzw:\n{tp}");
    }
}

#[cfg(unix)]
#[test]
fn macho_executable_linker_flags() {
    let Some(plugin) = plugin() else { return };
    let Some(target) = ["aarch64-apple-darwin", "x86_64-apple-darwin"].into_iter().find(|t| has_target_std(t)) else { return };
    let dir = ScratchDir::new("macho-linker");
    let src = dir.write("main.rs", "fn main() {}");
    let drivers = ["gcc-15", "clang-21", "aarch64-apple-darwin-clang", "x86_64-apple-darwin-gcc-15"];
    let other = ["zigcc-aarch64-apple-darwin-aeba.sh", "zig-cc", "cargo-zigbuild", "ld64.lld", "rust-lld"];
    for linker in ["cc"].into_iter().chain(drivers).chain(other) {
        std::os::unix::fs::symlink("/usr/bin/true", dir.join(linker)).unwrap();
    }
    let flags = |linker: &str, extra: &[&str], export: &str, keep: &str| {
        let out = run_ok(
            forge_rustc(&plugin)
                .args(["--target", target, "--print", "link-args"])
                .arg(format!("-Clinker={}", dir.join(linker).display()))
                .args(extra)
                .env("SDKROOT", dir.path())
                .env("FORGE_EXPORT_RUST_SYMBOLS", export)
                .env("FORGE_KEEP_LOCAL_LABELS", keep)
                .arg(&src)
                .arg("-o")
                .arg(dir.join("app")),
            linker,
        );
        let args = String::from_utf8_lossy(&out.stdout);
        assert!(args.contains("-dead_strip"), "{args}");
        (args.contains("-unexported_symbol"), args.contains("-non_global_symbols_strip_list"))
    };
    let native = cfg!(target_os = "macos");
    for (export, keep, exp) in [("0", "0", (native, native)), ("1", "0", (false, native)), ("0", "1", (native, false)), ("1", "1", (false, false))] {
        assert_eq!(flags("cc", &[], export, keep), exp);
    }
    for d in drivers { assert_eq!(flags(d, &[], "0", "0"), (native, native), "{d}"); }
    for l in other { assert_eq!(flags(l, &[], "0", "0"), (false, false), "{l}"); }
    for (l, flag) in [
        ("clang-21", "-Clink-arg=-fuse-ld=/opt/ld64.lld"),
        ("cc", "-Clink-arg=-fuse-ld=lld"),
        ("cc", "-Clinker-flavor=ld64.lld"),
    ] {
        assert_eq!(flags(l, &[flag], "0", "0"), (false, false));
    }
}

#[test]
fn x86_64_inline_tls_asm_survives_o3_loop_unrolling() {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget};
    let Some(plugin) = plugin() else { return };
    let target = "x86_64-unknown-linux-gnu";
    if !has_target_core(target) { return; }
    let dir = ScratchDir::new("x86-inline-tls");
    dir.write("scan.rs", r#"
#![no_std] #![feature(thread_local)]
#[thread_local] #[unsafe(no_mangle)] pub static mut COUNTER: u64 = 0;
#[inline(always)] fn bump() { unsafe { core::arch::asm!("inc qword ptr fs:[{}@tpoff]", sym COUNTER) } }
#[unsafe(no_mangle)] pub fn scan(v: &[u8; 4], w: &[u8; 4]) {
    for i in 0..4 { if v[i] != 0 { bump(); if w[i] != 0 { bump(); return; } } }
}
"#);
    run_ok(
        forge_rustc(&plugin)
            .current_dir(dir.path())
            .args(["--target", target, "--edition=2024", "-Copt-level=3", "-Cpanic=abort", "--crate-type=lib", "--emit=obj", "scan.rs"]),
        "x86-inline-tls",
    );
    let bytes = std::fs::read(dir.join("scan.o")).unwrap();
    let obj = object::File::parse(&*bytes).unwrap();
    let text = obj.section_by_name(".text.scan").unwrap();
    let mut bumps = 0;
    for (_, r) in text.relocations() {
        assert_eq!(r.flags(), RelocationFlags::Elf { r_type: object::elf::R_X86_64_TPOFF32 });
        let RelocationTarget::Symbol(idx) = r.target() else { panic!("missing TLS symbol") };
        assert_eq!(obj.symbol_by_index(idx).unwrap().name().unwrap(), "COUNTER");
        assert_eq!(r.addend(), 0);
        bumps += 1;
    }
    assert!(bumps >= 2);
}

#[cfg(unix)]
#[test]
fn darwin_global_asm_and_cc_wrapper() {
    use std::os::unix::fs::PermissionsExt;
    let Some(plugin) = plugin() else { return };
    if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
        return;
    }
    let dir = ScratchDir::new("darwin-asm");
    let src = dir.write(
        "lib.rs",
        r#"
#![feature(no_core, rustc_attrs)] #![allow(internal_features)] #![no_core]
#[rustc_builtin_macro] macro_rules! global_asm { () => {} }
global_asm!("nop");
"#,
    );
    let base = || {
        let mut cmd = forge_rustc(&plugin);
        cmd.args(["--edition=2024", "--target=aarch64-apple-darwin", "--crate-type=lib", "--out-dir"])
            .arg(dir.path())
            .arg(&src)
            .env("MACOSX_DEPLOYMENT_TARGET", "13.0")
            .env_remove("CC_aarch64-apple-darwin")
            .env_remove("CFLAGS_aarch64-apple-darwin")
            .env("TARGET_CC", "missing-cc")
            .env("CC", "missing-cc");
        cmd
    };
    for (tcc, cc) in [("clang", "missing-cc"), ("", "clang -v")] {
        run_ok(base().env("CC_aarch64_apple_darwin", tcc).env("CC", cc).env_remove("TARGET_CC"), "target cc");
    }
    let mk_script = |p: &Path, body: &str| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let compiler = dir.join("My Tools/clang");
    mk_script(&compiler, r#"exec clang "$@""#);
    run_ok(base().env("CC_aarch64_apple_darwin", &compiler), "spaced compiler path");

    mk_script(&dir.join("ccache"), "echo \"$@\" >> \"$CC_LOG\"\nexec \"$@\"");
    let log = dir.join("cc.log");
    let mut wrapped = base();
    wrapped
        .env("PATH", format!("{}:{}", dir.display(), std::env::var("PATH").unwrap()))
        .env("CC_LOG", &log)
        .env("CC_aarch64_apple_darwin", format!("ccache \"{}\"", compiler.display()))
        .env("CFLAGS_aarch64_apple_darwin", "--target=arm64-apple-macosx14.0.0")
        .env("CFLAGS_arm64-apple-macosx13.0.0", "--target=invalid");
    if cfg!(target_os = "macos") { wrapped.arg("--emit=obj"); }
    run_ok(&mut wrapped, "wrapped cc");
    let calls = std::fs::read_to_string(&log).unwrap();
    assert!(calls.contains("-target arm64-apple-macosx14.0.0 -c "), "{calls}");
    if cfg!(target_os = "macos") {
        assert!(calls.contains("-target arm64-apple-macosx14.0.0 -nostdlib -Wl,-r,") && dir.join("lib.o").is_file(), "{calls}");
        let naked = dir.write("naked.rs", r#"
pub mod first { #[unsafe(naked)] #[unsafe(no_mangle)] pub extern "C" fn entry() { core::arch::naked_asm!("ret"); } }
pub mod second { #[unsafe(no_mangle)] pub fn value() -> u32 { 42 } }
"#);
        let arch = std::env::consts::ARCH;
        let out = run_ok(
            forge_rustc(&plugin)
                .args(["--edition=2024", "--crate-type=lib", "-O", "-Ccodegen-units=2", "--out-dir"])
                .arg(dir.path())
                .arg(&naked)
                .env("FORGE_TIME", "1")
                .env_remove(format!("CC_{arch}-apple-darwin"))
                .env(format!("CC_{arch}_apple_darwin"), "clang")
                .env("CC", "missing-cc"),
            "darwin merged cgus",
        );
        assert!(String::from_utf8_lossy(&out.stderr).contains("linked 2 CGUs"));
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn global_asm_locals_across_cgus_and_crates() {
    let Some(plugin) = plugin() else { return };
    let plugin = plugin.canonicalize().unwrap();
    let dir = ScratchDir::new("global-asm-locals");
    let p = if cfg!(target_vendor = "apple") { "_" } else { "" };
    let (abi, jump, add) = if cfg!(target_arch = "x86_64") {
        ("sysv64", "jmp", "lea rax, [rdi + {k}]")
    } else {
        ("C", "b", "add x0, x0, #{k}")
    };
    let local = |k| format!(r#"
core::arch::global_asm!(".text", "{p}rep_enter:", ".cfi_startproc", "{jump} 1f", "1:", "{jump} .Ladd", ".Ladd:", "{add}", "ret", ".cfi_endproc",
    ".data", ".p2align 3", "{p}ptr:", ".quad {p}rep_enter", ".text", k = const {k});
unsafe extern "{abi}" {{ fn rep_enter(x: u64) -> u64; static ptr: unsafe extern "{abi}" fn(u64) -> u64; }}
#[inline(never)] pub fn call(x: u64) -> u64 {{ unsafe {{ let y = rep_enter(x); assert_eq!(y, ptr(x)); y }} }}
"#);
    dir.write("aux.rs", &format!("pub mod first {{ {} core::arch::global_asm!(\".globl {p}published\", \"{p}published:\", \"{jump} {p}rep_enter\"); }}\npub mod second {{ {} }}\n", local(7), local(13)));
    dir.write("main.rs", &format!("mod a {{ {} core::arch::global_asm!(\"{p}published:\", \"{jump} {p}rep_enter\"); }}\nunsafe extern \"{abi}\" {{ fn published(x: u64) -> u64; }}\nfn main() {{ assert_eq!(aux::first::call(1), 8); assert_eq!(aux::second::call(1), 14); assert_eq!(unsafe {{ published(1) }}, 8); assert_eq!(a::call(1), 12); }}\n", local(11)));
    for opt in ["0", "2"] {
        for args in [&["--crate-type=rlib", "aux.rs"][..], &["--extern", "aux=libaux.rlib", "main.rs"]] {
            run_ok(
                forge_rustc(&plugin)
                    .current_dir(dir.path())
                    .args(["--edition=2021", "-Ccodegen-units=16", &format!("-Copt-level={opt}")])
                    .args(args),
                &format!("O{opt} {args:?}"),
            );
        }
        run_ok(&mut Command::new(dir.exe("main")), &format!("run O{opt}"));
    }
}

#[test]
fn aarch64_asm_is_assembled_with_its_target_features() {
    if !cfg!(target_arch = "aarch64") || (cfg!(target_os = "linux") && gnu_as_before_2_41()) {
        return;
    }
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("aarch64-feature-asm");
    let src = workspace_root().join("tests/rust/aarch64_feature_asm.rs");
    for opt in ["0", "2"] {
        let (llvm, forge) = compile_compare_llvm(&plugin, &dir, &format!("asm-O{opt}"), &src, &["--edition=2021", &format!("-Copt-level={opt}")], &[]);
        assert!(!llvm.is_empty() && forge == llvm, "-O{opt}");
    }
    let naked = dir.write("naked.rs", r#"
#![feature(naked_functions_target_feature)]
#[target_feature(enable = "i8mm")] #[unsafe(naked)]
pub unsafe extern "C" fn usmmla(acc: *mut u32, a: *const u8, b: *const u8) {
    core::arch::naked_asm!("ldr q0, [x0]", "ldr q1, [x1]", "ldr q2, [x2]", "usmmla v0.4s, v1.16b, v2.16b", "str q0, [x0]", "ret")
}
"#);
    let cli = dir.write("cli.rs", r#"
core::arch::global_asm!(".text", "cli_features_ummla:", "ummla v0.4s, v1.16b, v2.16b", "ret");
pub fn plain(mut acc: core::arch::aarch64::uint32x4_t, a: core::arch::aarch64::uint8x16_t) -> core::arch::aarch64::uint32x4_t {
    unsafe { core::arch::asm!("ummla {r:v}.4s, {a:v}.16b, {a:v}.16b", r = inout(vreg) acc, a = in(vreg) a, options(pure, nomem, nostack)) }; acc
}
"#);
    for (file, flag) in [(naked, None), (cli, Some("-Ctarget-feature=+i8mm"))] {
        run_ok(
            forge_rustc(&plugin).args(["--edition=2021", "--crate-type=lib", "--emit=obj"]).args(flag).arg(&file).arg("-o").arg(file.with_extension("o")),
            "aarch64 asm extra",
        );
    }
}

#[test]
fn aarch64_inline_always_asm_is_assembled_with_its_callers_target_features() {
    let Some(plugin) = plugin() else { return };
    let target = "aarch64-unknown-linux-gnu";
    if !has_target_core(target) || (cfg!(target_os = "linux") && gnu_as_before_2_41()) { return; }
    let dir = ScratchDir::new("aarch64-inline-asm");
    let lib = dir.write("lib.rs", r#"
#![no_std]
use core::arch::{aarch64::{uint32x4_t, uint64x2_t}, asm};
#[inline(always)] unsafe fn sha256h(mut a: uint32x4_t, b: uint32x4_t, c: uint32x4_t) -> uint32x4_t {
    asm!("SHA256H {:q}, {:q}, {:v}.4S", inout(vreg) a, in(vreg) b, in(vreg) c, options(pure, nomem, nostack, preserves_flags)); a
}
#[inline(always)] unsafe fn sha512h(mut a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
    asm!("SHA512H {:q}, {:q}, {:v}.2D", inout(vreg) a, in(vreg) b, in(vreg) c, options(pure, nomem, nostack, preserves_flags)); a
}
#[target_feature(enable = "sha2")] pub unsafe fn sha256_round(a: uint32x4_t, b: uint32x4_t, c: uint32x4_t) -> uint32x4_t { sha256h(a, b, c) }
#[target_feature(enable = "sha3")] pub unsafe fn sha512_round(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t { sha512h(a, b, c) }
"#);
    let obj = dir.join("lib.o");
    for flags in [&["-Copt-level=0"][..], &["-Copt-level=2"], &["-Copt-level=0", "-Ctarget-cpu=neoverse-n1"], &["-Copt-level=2", "-Ctarget-cpu=neoverse-n1"]] {
        run_ok(
            forge_rustc(&plugin).args(["--edition=2021", "--crate-type=lib", "--emit=obj", "--target", target]).args(flags).arg(&lib).arg("-o").arg(&obj),
            &format!("{flags:?}"),
        );
    }
}

/// `cfg(target_feature)` matches LLVM across x86-64 levels and AArch64 targets/CPUs, and Forge's AArch64 CPU table is a subset of LLVM's.
#[test]
fn target_features_match_llvm_x86_and_aarch64() {
    let Some(plugin) = plugin() else { return };
    let cfg_feats = |backend: Option<&Path>, target: &str, cpu: Option<&str>, flags: &str| {
        let mut cmd = match backend { Some(p) => forge_rustc(p), None => clean_rustc() };
        cmd.args(["--print=cfg", &format!("--target={target}")]).env("RUSTC_BOOTSTRAP", "1");
        if let Some(c) = cpu { cmd.arg(format!("-Ctarget-cpu={c}")); }
        if !flags.is_empty() { cmd.arg(format!("-Ctarget-feature={flags}")); }
        let out = run_ok(&mut cmd, &format!("{target} {cpu:?} {flags}"));
        let mut f: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.strip_prefix("target_feature=\"")?.strip_suffix('"').map(str::to_owned))
            .collect();
        f.sort();
        f
    };

    for (cpu, flags) in [
        ("x86-64", ""), ("x86-64-v2", ""), ("x86-64-v3", ""), ("x86-64-v4", ""),
        ("x86-64", "+cmpxchg16b,+movbe,+f16c,+xsave"), ("x86-64-v3", "-f16c,-movbe,-cmpxchg16b,-xsave"), ("x86-64-v3", "-avx"),
    ] {
        let mut llvm = cfg_feats(None, "x86_64-unknown-linux-gnu", Some(cpu), flags);
        llvm.retain(|f| !f.starts_with("avx512") || crate::X86_CFG_FEATURES.contains(&f.as_str()));
        assert_eq!(cfg_feats(Some(&plugin), "x86_64-unknown-linux-gnu", Some(cpu), flags), llvm, "{cpu} {flags}");
    }

    let a64_reported = [
        "aes", "bti", "crc", "crt-static", "dit", "dpb", "dpb2", "flagm", "flagm2", "fp16", "jsconv", "lor", "lse",
        "lse2", "neon", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs", "vh",
    ];
    for (target, cpu, flags) in [
        ("aarch64-apple-darwin", None, ""), ("aarch64-apple-darwin", Some("apple-m1"), ""),
        ("aarch64-apple-darwin", Some("apple-m2"), ""), ("aarch64-apple-darwin", Some("apple-m4"), ""),
        ("aarch64-apple-darwin", Some("generic"), ""), ("aarch64-apple-darwin", None, "+jsconv"),
        ("aarch64-apple-darwin", None, "-jsconv"), ("aarch64-apple-darwin", None, "-sha2"),
        ("aarch64-apple-darwin", None, "-rcpc"), ("aarch64-unknown-linux-gnu", None, ""),
        ("aarch64-unknown-linux-gnu", Some("neoverse-n1"), ""), ("aarch64-unknown-linux-gnu", Some("neoverse-n2"), ""),
        ("aarch64-unknown-linux-gnu", Some("apple-m1"), ""), ("aarch64-unknown-linux-gnu", None, "+crc,+jsconv"),
        ("aarch64-unknown-linux-musl", None, ""), ("aarch64-unknown-linux-musl", Some("neoverse-n1"), ""),
    ] {
        let mut llvm = cfg_feats(None, target, cpu, flags);
        llvm.retain(|f| a64_reported.contains(&f.as_str()));
        assert_eq!(cfg_feats(Some(&plugin), target, cpu, flags), llvm, "{target} {cpu:?} {flags}");
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let mut llvm = cfg_feats(None, "aarch64-apple-darwin", Some("native"), "");
        llvm.retain(|f| a64_reported.contains(&f.as_str()));
        let forge = cfg_feats(Some(&plugin), "aarch64-apple-darwin", Some("native"), "");
        let target = rustc_target::spec::Target::expect_builtin(&rustc_target::spec::TargetTuple::from_tuple("aarch64-apple-darwin"));
        let rf = target.rust_target_features();
        let implied = |f: &str| rf.iter().find(|&&(n, ..)| n == f).map_or(&[][..], |&(_, _, i)| i);
        let mut expected: Vec<String> = crate::aarch64_target_config_features("native", &target.features, "", &crate::host_aarch64_native_features(), &implied)
            .into_iter().filter(|&f| f != "fp-armv8").map(str::to_owned).collect();
        expected.sort();
        assert!(forge.len() > 1 && forge.iter().any(|f| f == "neon") && forge.iter().all(|f| crate::AARCH64_CFG_FEATURES.contains(&f.as_str())));
        assert_eq!(forge, expected);
        assert!(llvm.iter().all(|f| forge.contains(f)), "forge={forge:?} llvm={llvm:?}");
        if llvm.as_slice() != ["neon"] { assert_eq!(forge, llvm); }
    }

    let list = run_ok(rustc().args(["--print=target-cpus", "--target=aarch64-unknown-linux-gnu"]).env("RUSTC_BOOTSTRAP", "1"), "target-cpus");
    let mut cpus: Vec<String> = String::from_utf8_lossy(&list.stdout)
        .lines().filter(|l| l.starts_with("    ")).filter_map(|l| l.split_whitespace().next())
        .filter(|&c| c != "native").map(str::to_owned).collect();
    for alias in ["apple-a8", "apple-a9", "apple-m1", "apple-m2", "apple-m3", "cyclone"] {
        if !cpus.iter().any(|c| c == alias) { cpus.push(alias.to_owned()); }
    }
    let target = rustc_target::spec::Target::expect_builtin(&rustc_target::spec::TargetTuple::from_tuple("aarch64-unknown-linux-gnu"));
    let rf = target.rust_target_features();
    let implied = |f: &str| rf.iter().find(|&&(n, ..)| n == f).map_or(&[][..], |&(_, _, i)| i);
    for cpu in &cpus {
        let llvm = cfg_feats(None, "aarch64-unknown-linux-gnu", Some(cpu), "");
        for f in crate::aarch64_target_config_features(cpu, &target.features, "", &[], &implied).into_iter().filter(|&f| f != "fp-armv8") {
            assert!(llvm.iter().any(|x| x == f), "cpu={cpu}: `{f}` not in LLVM {llvm:?}");
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_fjcvtzs_o0_to_o3() {
    let Some(plugin) = plugin() else { return };
    if !std::arch::is_aarch64_feature_detected!("jsconv") { return; }
    let dir = ScratchDir::new("aarch64-fjcvtzs");
    let src = workspace_root().join("tests/rust/aarch64_fjcvtzs.rs");
    for opt in ["0", "1", "2", "3"] {
        let bin = dir.exe(&format!("fjcvtzs_O{opt}"));
        run_ok(
            forge_rustc(&plugin).args([&format!("-Copt-level={opt}"), "-Ctarget-feature=+jsconv"]).arg(&src).arg("-o").arg(&bin).env("RUSTC_BOOTSTRAP", "1"),
            opt,
        );
        run_ok(&mut Command::new(&bin), opt);
    }
}

#[test]
fn x86_64_cmpxchg16b_links_and_is_atomic() {
    let Some(plugin) = plugin() else { return };
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    let supported = std::is_x86_feature_detected!("cmpxchg16b");
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    let supported = false;
    if !supported { return; }
    let dir = ScratchDir::new("cmpxchg16b");
    let src = dir.write("cmpxchg16b.rs", r#"
use core::arch::x86_64::cmpxchg16b;
use core::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, SeqCst};
#[repr(align(16))] struct Pair(core::cell::UnsafeCell<u128>);
unsafe impl Sync for Pair {}
static COUNTER: Pair = Pair(core::cell::UnsafeCell::new(0));
fn main() {
    let slot = Pair(core::cell::UnsafeCell::new(7));
    let hit = unsafe { cmpxchg16b(slot.0.get(), 7, u128::MAX - 1, SeqCst, SeqCst) };
    let miss = unsafe { cmpxchg16b(slot.0.get(), 7, 3, AcqRel, Acquire) };
    let ts: Vec<_> = (0..4).map(|_| std::thread::spawn(|| for _ in 0..20_000 {
        let mut old = 0;
        loop { let s = unsafe { cmpxchg16b(COUNTER.0.get(), old, old + (1 << 64) + 1, SeqCst, Relaxed) }; if s == old { break; } old = s; }
    })).collect();
    for t in ts { t.join().unwrap(); }
    let counter = unsafe { cmpxchg16b(COUNTER.0.get(), 0, 0, SeqCst, SeqCst) };
    println!("{hit:x} {miss:x} {:x} {counter:x} {}", unsafe { *slot.0.get() }, cfg!(target_feature = "cmpxchg16b"));
}
"#);
    let (max, counter) = (u128::MAX - 1, (80_000u128 << 64) + 80_000);
    for (cpu, cfg) in [("x86-64", false), ("x86-64-v3", true)] {
        let bin = dir.exe(&format!("cmpxchg16b-{cpu}"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "-O", &format!("-Ctarget-cpu={cpu}"), "-o"]).arg(&bin).arg(&src), cpu);
        assert_eq!(run_stdout(&bin, &[], &[]).trim(), format!("7 {max:x} {max:x} {counter:x} {cfg}"), "{cpu}");
    }
}

#[test]
fn typed_swap_matches_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("typed-swap");
    let src = dir.write("typed_swap.rs", r#"
#![feature(core_intrinsics, portable_simd)] #![allow(internal_features)]
use std::{fmt::Debug, hint::black_box, intrinsics::typed_swap_nonoverlapping, mem::{MaybeUninit, swap}, num::NonZeroU32, simd::u32x4};
#[derive(Debug, Clone, Copy, PartialEq)] struct Zst;
#[derive(Debug, Clone, Copy, PartialEq)] struct Pair { a: u8, b: u32 }
#[repr(C, packed)] #[derive(Clone, Copy)] struct Packed { a: u8, b: u32, c: u16 }
#[repr(C, packed)] #[derive(Clone, Copy)] struct PackedU64(u64);
#[repr(align(32))] #[derive(Debug, Clone, Copy, PartialEq)] struct Aligned([u64; 3]);
#[derive(Debug, Clone, Copy, PartialEq)] enum Shape { Dot, Line(u16), Box(u64, u8) }

#[inline(never)] fn check<T: Copy + Debug + PartialEq>(name: &str, a: T, b: T, self_swap: bool) {
    let (mut x, mut y) = black_box((a, b));
    swap(&mut x, &mut y);
    assert!(x == b && y == a, "{name}");
    println!("{name}: {x:?} {y:?}");
    unsafe { typed_swap_nonoverlapping(&raw mut x, &raw mut y) };
    assert!(x == a && y == b, "{name}");
    if self_swap { let p = black_box(&raw mut x); unsafe { typed_swap_nonoverlapping(p, p) }; assert!(x == a, "{name}"); }
}
const MEM_SELF: bool = !cfg!(debug_checks);

fn main() {
    check("zst", Zst, Zst, true); check("unit", (), (), true); check("bool", true, false, true);
    check("u8", 1u8, 0xfe, true); check("u16", 0x1234u16, 0xfedc, true);
    check("u32", 0x1234_5678u32, 0x9abc_def0, true);
    check("u64", 0x0123_4567_89ab_cdefu64, !0x0123_4567_89ab_cdef, true);
    check("u128", 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128, u128::MAX - 7, true);
    check("i128", i128::MIN + 3, -42i128, true); check("f32", 1.5f32, -0.0, true);
    check("f64", std::f64::consts::PI, f64::NEG_INFINITY, true); check("char", 'é', '\u{10ffff}', true);
    check("nonzero", NonZeroU32::new(7), None, true); check("str", "left", "right side", true);
    check("pair", Pair { a: 1, b: 0xdead_beef }, Pair { a: 0xff, b: 2 }, true);
    check("tuple", (1u64, 2u64), (u64::MAX, 0), true);
    check("simd", u32x4::from_array([1, 2, 3, 4]), u32x4::splat(9), true);
    check("enum", Shape::Line(7), Shape::Box(u64::MAX, 3), MEM_SELF);
    check("enum-dot", Shape::Dot, Shape::Box(5, 6), MEM_SELF);
    check("u8x3", [1u8, 2, 3], [7, 8, 9], MEM_SELF);
    check("u8x24", std::array::from_fn::<u8, 24, _>(|i| i as u8), [0xa5; 24], MEM_SELF);
    check("u64x16", std::array::from_fn::<u64, 16, _>(|i| i as u64 * 0x0101_0101), [!0; 16], MEM_SELF);
    check("u8x200", [3u8; 200], [250u8; 200], MEM_SELF);
    check("aligned", Aligned([1, 2, 3]), Aligned([4, 5, 6]), MEM_SELF);
    let (mut s, mut t) = black_box((String::from("first"), String::from("second")));
    swap(&mut s, &mut t);
    let (mut v, mut w) = black_box((vec![1u64, 2, 3], Box::new([9u16; 5])));
    let (mut v2, mut w2) = (vec![7u64], Box::new([1u16; 5]));
    swap(&mut v, &mut v2); swap(&mut w, &mut w2);
    println!("owned: {s} {t} {v:?} {v2:?} {w:?} {w2:?}");
    let mut buf = [0u8; 48];
    let base = buf.as_mut_ptr();
    unsafe {
        let (p, q) = (base.add(1).cast::<Packed>(), base.add(9).cast::<Packed>());
        p.write(Packed { a: 0x11, b: 0x2233_4455, c: 0x6677 }); q.write(Packed { a: 0x88, b: 0x99aa_bbcc, c: 0xddee });
        swap(&mut *black_box(p), &mut *black_box(q));
        let (r, u) = (base.add(19).cast::<PackedU64>(), base.add(29).cast::<PackedU64>());
        r.write(PackedU64(0x0102_0304_0506_0708)); u.write(PackedU64(0xf0e0_d0c0_b0a0_9080));
        swap(&mut *black_box(r), &mut *black_box(u));
        if MEM_SELF { typed_swap_nonoverlapping(black_box(r), black_box(r)); }
        let x = p.read(); let (a, b, c) = (x.a, x.b, x.c);
        println!("packed: {a:x} {b:x} {c:x} {:x} {buf:?}", { r.read().0 });
    }
    let (mut a, mut b) = (MaybeUninit::new(0x1122_3344_5566_7788u64), MaybeUninit::<u64>::uninit());
    swap(black_box(&mut a), black_box(&mut b));
    let (mut c, mut d) = (MaybeUninit::<[u8; 24]>::uninit(), MaybeUninit::new([0x33u8; 24]));
    unsafe { c.as_mut_ptr().cast::<u8>().write_bytes(0x5a, 10) };
    swap(black_box(&mut c), black_box(&mut d));
    let (mut e, mut f) = (MaybeUninit::new(Pair { a: 3, b: 4 }), MaybeUninit::new(Pair { a: 5, b: 6 }));
    swap(black_box(&mut e), black_box(&mut f));
    unsafe { println!("mu: {:x} {:?} {:?} {:?} {:?}", b.assume_init(), std::slice::from_raw_parts(d.as_ptr().cast::<u8>(), 10), c.assume_init(), e.assume_init(), f.assume_init()); }
}
"#);
    for (name, flags) in [
        ("O0", &["--edition=2024", "-Copt-level=0"][..]),
        ("O1", &["--edition=2024", "-Copt-level=1"]),
        ("O2", &["--edition=2024", "-Copt-level=2"]),
        ("O3", &["--edition=2024", "-Copt-level=3"]),
        ("O2-dbg", &["--edition=2024", "-Copt-level=2", "-Cdebug-assertions=on", "--cfg=debug_checks"]),
    ] {
        let (llvm, forge) = compile_compare_llvm(&plugin, &dir, name, &src, flags, &[]);
        assert!(llvm.contains("mu: ") && forge == llvm, "{name}");
    }

    let overlap = dir.write("overlap.rs", r#"
#![feature(core_intrinsics)] #![allow(internal_features)]
fn main() {
    let mut a = std::hint::black_box([1u8, 2, 3]);
    let p = std::hint::black_box(&raw mut a);
    unsafe { std::intrinsics::typed_swap_nonoverlapping(p, p) };
    println!("{a:?}");
}
"#);
    for (opt, checked) in [("0", false), ("2", true)] {
        for forge in [false, true] {
            let exe = dir.exe(&format!("ov-{forge}-{opt}"));
            let mut cmd = if forge { forge_rustc(&plugin) } else { clean_rustc() };
            run_ok(cmd.args(["--edition=2024", &format!("-Copt-level={opt}"), "-Cdebug-assertions=on"]).arg(&overlap).arg("-o").arg(&exe), "overlap");
            let out = Command::new(&exe).output().unwrap();
            if checked {
                assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("ptr::swap_nonoverlapping requires"));
            } else {
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout) == "[1, 2, 3]\n");
            }
        }
    }
    run_ok(
        forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=0", "-Ccodegen-units=1", "--emit=llvm-ir", "--crate-name=typed_swap", "--out-dir"]).arg(dir.path()).arg(&src),
        "typed_swap ir",
    );
    let ir = std::fs::read_to_string(dir.join("typed_swap.ll")).unwrap();
    assert!(ir.contains("4core3mem4swap"));
    assert!(ir.lines().filter(|l| l.contains("typed_swap_nonoverlapping") && !l.starts_with("func @")).count() == 0);
}

#[test]
fn over_aligned_locals_match_llvm_and_promote() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("over-aligned");
    let src = dir.write("over_aligned.rs", r#"
use std::hint::black_box;
#[repr(C, align(32))] #[derive(Copy, Clone)] struct A32 { lo: [u64; 2], hi: [u64; 2] }
#[repr(C, align(64))] #[derive(Copy, Clone)] struct A64 { a: [u64; 4], b: [u64; 4] }
#[inline(never)] fn promoted32(seed: u64) -> u64 {
    let mut s = A32 { lo: [seed, seed.wrapping_mul(3)], hi: [seed ^ 7, seed.wrapping_add(1)] };
    let p = &mut s; p.lo[0] = p.hi[1].wrapping_add(7); p.hi[1] ^= p.lo[1];
    s.lo[0] ^ s.lo[1] ^ s.hi[0] ^ s.hi[1]
}
#[inline(never)] extern "C" fn touch32(p: *mut A32) -> u64 {
    assert_eq!(p as usize % 32, 0);
    unsafe { (*p).lo[0] = (*p).lo[0].wrapping_add((*p).hi[1]); (*p).lo[1] ^= (*p).hi[0]; (*p).hi[1] }
}
#[inline(never)] fn local32(seed: u64) -> u64 {
    let mut s = A32 { lo: [seed, seed.wrapping_mul(5)], hi: [seed ^ 11, seed.wrapping_add(3)] };
    touch32(&mut s) ^ s.lo[0] ^ s.lo[1] ^ s.hi[0] ^ s.hi[1]
}
#[inline(never)] fn escaped64(seed: u64) -> usize {
    let mut s = A64 { a: [seed; 4], b: [seed.wrapping_mul(3); 4] };
    s.a[0] = s.b[1].wrapping_add(7); let p = &mut s; p.a[1] ^= p.b[2]; black_box(p) as *mut A64 as usize
}
fn main() {
    let x = black_box(0x1234_5678_9abc_def0u64);
    let p = escaped64(x); assert_eq!(p % 64, 0);
    println!("{} {} {}", promoted32(x), local32(x), p % 64);
}
"#);
    for opt in ["0", "2"] {
        let (llvm, forge) = compile_compare_llvm(&plugin, &dir, &format!("O{opt}"), &src, &["--edition=2021", &format!("-Copt-level={opt}")], &[]);
        assert_eq!(forge, llvm, "-O{opt}");
    }
    if cfg!(target_arch = "aarch64") {
        let obj = dir.join("over_aligned.o");
        run_ok(forge_rustc(&plugin).args(["--edition=2021", "-Copt-level=2", "--emit=obj"]).arg(&src).arg("-o").arg(&obj), "obj");
        if let Some(asm) = disasm(&obj, &["--no-show-raw-insn"]) {
            let funcs = disasm_funcs_lower(&asm);
            let find = |pat: &str| funcs.iter().find(|(k, _)| k.contains(pat)).map(|(_, v)| v.as_str()).unwrap();
            let promoted = find("promoted32");
            assert!(!promoted.split(|c: char| !c.is_ascii_alphanumeric()).any(|t| t == "sp" || t == "and"), "{promoted}");
            for n in ["local32", "escaped64"] {
                let b = find(n).split_whitespace().collect::<Vec<_>>().join(" ");
                assert!(b.contains("and sp,") && !b.contains("and x"), "{n}: {b}");
            }
        }
    }
}

#[test]
fn str_split_iterators_are_promoted_and_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("split-promoted");
    let src = dir.write("split.rs", r#"
#[inline(never)] fn split_parse(t: &str) -> i64 { t.split(',').map(|s| s.parse::<i64>().unwrap()).sum() }
#[inline(never)] fn split_count(t: &str) -> usize { t.split(',').count() }
#[inline(never)] fn lines_len(t: &str) -> usize { t.lines().map(|l| l.len()).sum() }
fn main() {
    let nums = (0..200i64).map(|i| (i * i * 7919 - 100_000).to_string()).collect::<Vec<_>>().join(",");
    println!("{}", split_parse(&nums));
    for t in ["", ",", "a", ",a,,b,", "no comma in sixteen or more bytes", &nums, "\u{e9},\u{20ac},\u{1f600}"] { println!("{}", split_count(t)); }
    for t in ["", "\n", "a\r\nb\n\nc", "one\ntwo\r\n", &nums.replace(',', "\n")] { println!("{}", lines_len(t)); }
}
"#);
    let flags = ["--edition=2021", "-Copt-level=3", "-Ccodegen-units=1", "-Cpanic=abort"];
    let (llvm, forge) = compile_compare_llvm(&plugin, &dir, "split", &src, &flags, &[]);
    assert_eq!(forge, llvm);
    if cfg!(target_arch = "aarch64") {
        let obj = dir.join("split.o");
        run_ok(forge_rustc(&plugin).args(flags).arg("--emit=obj").arg(&src).arg("-o").arg(&obj), "split obj");
        if let Some(asm) = disasm(&obj, &["--no-show-raw-insn"]) {
            let funcs = disasm_funcs_lower(&asm);
            for n in ["split_parse", "split_count", "lines_len"] {
                let body = funcs.iter().find(|(k, _)| k.contains(n)).map(|(_, v)| v.as_str()).unwrap();
                let refs = body.lines().filter(|l| l.contains("[sp") || l.contains("[x29")).count();
                assert!(refs <= 16, "{n}: {refs} stack accesses:\n{body}");
            }
        }
    }
}

#[test]
fn float_clamp_and_min_max_selects_match_llvm() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("float-clamp");
    let src = dir.write("float_clamp.rs", r#"
use std::hint::black_box;
#[inline(never)] fn clamp32(x: f32, lo: f32, hi: f32) -> f32 { x.clamp(lo, hi) }
#[inline(never)] fn clamp64(x: f64, lo: f64, hi: f64) -> f64 { x.clamp(lo, hi) }
#[inline(never)] fn cutoff(x: f32) -> f32 { x.clamp(20.0, 48_000.0 * 0.45) }
#[inline(never)] fn unit(x: f64) -> f64 { x.clamp(0.0, 1.0) }
#[inline(never)] fn zeros(x: f32) -> f32 { x.clamp(-0.0, 0.0) }
macro_rules! sels {
    ($($n:ident, $ty:ty, $op:tt, xy;)*) => { $(#[inline(never)] fn $n(x: $ty, y: $ty) -> $ty { if x $op y { x } else { y } })* };
    ($($n:ident, $ty:ty, $op:tt, yx;)*) => { $(#[inline(never)] fn $n(x: $ty, y: $ty) -> $ty { if x $op y { y } else { x } })* };
}
sels! { lt_xy32, f32, <, xy; gt_xy32, f32, >, xy; le_xy32, f32, <=, xy; lt_xy64, f64, <, xy; gt_xy64, f64, >, xy; le_xy64, f64, <=, xy; }
sels! { lt_yx32, f32, <, yx; gt_yx32, f32, >, yx; ge_yx32, f32, >=, yx; lt_yx64, f64, <, yx; gt_yx64, f64, >, yx; ge_yx64, f64, >=, yx; }
const SR: f32 = 48_000.0;
pub struct Voice { phase: [f32; 2], ic1: [f32; 2], ic2: [f32; 2], env: f32 }
fn blep(t: f32, dt: f32) -> f32 {
    if t < dt { let t = t / dt; t + t - t * t - 1.0 }
    else if t > 1.0 - dt { let t = (t - 1.0) / dt; t * t + t + t + 1.0 }
    else { 0.0 }
}
#[inline(never)] pub fn voice(v: &mut Voice, freqs: [f32; 2], cutoff: f32, k: f32, out: &mut [f32]) {
    for o in out.iter_mut() {
        v.env -= v.env * 1e-4; let env = v.env; let mut s = [0.0f32; 2];
        for ((p, f), (x, (ic1, ic2))) in v.phase.iter_mut().zip(freqs).zip(s.iter_mut().zip(v.ic1.iter_mut().zip(v.ic2.iter_mut()))) {
            let dt = f / SR; let saw = 2.0 * *p - 1.0 - blep(*p, dt); *p = (*p + dt).fract();
            let g = (std::f32::consts::PI * (cutoff * (1.0 + env * 4.0)).clamp(20.0, SR * 0.45) / SR).tan();
            let a1 = 1.0 / (1.0 + g * (g + k)); let (a2, a3) = (g * a1, g * g * a1);
            let v3 = saw - *ic2; let v1 = a1 * *ic1 + a2 * v3; let v2 = *ic2 + a2 * *ic1 + a3 * v3;
            *ic1 = 2.0 * v1 - *ic1; *ic2 = 2.0 * v2 - *ic2; *x = v2;
        }
        *o += s[0] * 0.7 + s[1] * 0.3;
    }
}
fn panics(f: impl FnOnce() + std::panic::UnwindSafe) -> String {
    match std::panic::catch_unwind(f) {
        Ok(()) => "no panic".into(),
        Err(e) => e.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| e.downcast_ref::<String>().cloned()).unwrap_or_default(),
    }
}
fn main() {
    let g32: Vec<f32> = [0.0f32, -0.0, 1.0, -1.0, 0.5, 20.0, 19.999998, 21600.0, 21600.002, 3.4e38, -2.5, 1e-45, -1e-45, f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter().chain([0x7fc0_0000u32, 0xffc0_0000, 0x7fc0_1234, 0x7f80_0001, 0xff80_0042].map(f32::from_bits)).collect();
    let g64: Vec<f64> = [0.0f64, -0.0, 1.0, -1.0, 0.5, 20.0, 1e300, -2.5, 5e-324, -5e-324, f64::MIN_POSITIVE, f64::INFINITY, f64::NEG_INFINITY]
        .into_iter().chain([0x7ff8_0000_0000_0000u64, 0xfff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x7ff0_0000_0000_0001].map(f64::from_bits)).collect();
    for &x in &g32 {
        let mut s = format!("{:08x}:", x.to_bits());
        for (lo, hi) in [(20.0, 21600.0), (0.0, 1.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (1.0, 1.0), (f32::NEG_INFINITY, f32::INFINITY), (-1.0, 0.0)] {
            s += &format!(" {:08x}", clamp32(black_box(x), black_box(lo), black_box(hi)).to_bits());
        }
        s += &format!(" | {:08x} {:08x}", cutoff(black_box(x)).to_bits(), zeros(black_box(x)).to_bits());
        for &y in &g32 { let (x, y) = (black_box(x), black_box(y)); s += &format!(" {:x},{:x},{:x},{:x},{:x},{:x}", lt_xy32(x, y).to_bits(), lt_yx32(x, y).to_bits(), gt_xy32(x, y).to_bits(), gt_yx32(x, y).to_bits(), le_xy32(x, y).to_bits(), ge_yx32(x, y).to_bits()); }
        println!("{s}");
    }
    for &x in &g64 {
        let mut s = format!("{:016x}:", x.to_bits());
        for (lo, hi) in [(20.0, 21600.0), (0.0, 1.0), (-0.0, 0.0), (0.0, -0.0), (1.0, 1.0), (f64::NEG_INFINITY, f64::INFINITY)] {
            s += &format!(" {:016x}", clamp64(black_box(x), black_box(lo), black_box(hi)).to_bits());
        }
        s += &format!(" | {:016x}", unit(black_box(x)).to_bits());
        for &y in &g64 { let (x, y) = (black_box(x), black_box(y)); s += &format!(" {:x},{:x},{:x},{:x},{:x},{:x}", lt_xy64(x, y).to_bits(), lt_yx64(x, y).to_bits(), gt_xy64(x, y).to_bits(), gt_yx64(x, y).to_bits(), le_xy64(x, y).to_bits(), ge_yx64(x, y).to_bits()); }
        println!("{s}");
    }
    std::panic::set_hook(Box::new(|_| {}));
    for (lo, hi) in [(1.0f32, 0.0), (f32::NAN, 1.0), (0.0, f32::NAN), (0.0, -1.0)] { println!("c32: {}", panics(move || { black_box(clamp32(black_box(0.5), black_box(lo), black_box(hi))); })); }
    for (lo, hi) in [(1.0f64, 0.0), (f64::NAN, 1.0), (0.0, f64::NAN)] { println!("c64: {}", panics(move || { black_box(clamp64(black_box(0.5), black_box(lo), black_box(hi))); })); }
    let mut v = Voice { phase: [0.1, 0.7], ic1: [0.0; 2], ic2: [0.0; 2], env: 1.0 };
    let mut out = vec![0.0f32; 512];
    for _ in 0..4 { voice(black_box(&mut v), black_box([220.0, 330.5]), black_box(1200.0), black_box(0.5), black_box(&mut out)); }
    let sum: u64 = out.iter().map(|x| u64::from(x.to_bits())).fold(0, |a, b| a.wrapping_mul(31).wrapping_add(b));
    println!("voice: {sum:x} {:x} {:x}", v.ic1[0].to_bits(), v.ic2[1].to_bits());
}
"#);
    let mut targets = vec![host_triple()];
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        targets.push("x86_64-apple-darwin".into());
    }
    for target in &targets {
        for opt in ["0", "1", "2", "3"] {
            let (llvm, forge) = compile_compare_llvm(
                &plugin, &dir, &format!("{target}-O{opt}"), &src,
                &["--edition=2021", &format!("-Copt-level={opt}"), "--target", target], &[],
            );
            assert!(llvm.contains("min > max, or either was NaN") && llvm.contains("voice: "));
            assert_eq!(forge, llvm, "{target} -O{opt}");
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_sha3_xar_matches_llvm() {
    use object::{Object, ObjectSection};
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("aarch64-sha3-xar");
    let src = dir.write("main.rs", r#"
use core::arch::aarch64::{uint64x2_t, vbcaxq_u64, veor3q_u64, vld1q_u64, vrax1q_u64, vst1q_u64, vxarq_u64};
use std::hint::black_box;
#[inline(never)] #[target_feature(enable = "sha3")]
unsafe fn xar_all(a: [u64; 2], b: [u64; 2], c: [u64; 2]) -> [[u64; 2]; 8] {
    let (va, vb, vc): (uint64x2_t, _, _) = unsafe { (vld1q_u64(a.as_ptr()), vld1q_u64(b.as_ptr()), vld1q_u64(c.as_ptr())) };
    let res = [vxarq_u64::<0>(va, vb), vxarq_u64::<1>(va, vb), vxarq_u64::<7>(va, vb), vxarq_u64::<32>(va, vb), vxarq_u64::<63>(va, vb), veor3q_u64(va, vb, vc), vrax1q_u64(va, vb), vbcaxq_u64(va, vb, vc)];
    let mut out = [[0u64; 2]; 8];
    for i in 0..8 { unsafe { vst1q_u64(out[i].as_mut_ptr(), res[i]) }; }
    out
}
fn main() {
    for (a, b, c) in [
        ([0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210], [0x5555_5555_5555_5555, 0xaaaa_aaaa_aaaa_aaaa], [0x0f0f_0f0f_f0f0_f0f0, 0x1357_9bdf_2468_ace0]),
        ([0x8000_0000_0000_0001, 0], [1, 0x8000_0000_0000_0000], [!0, 0xdead_beef_cafe_babe]),
        ([0xdead_beef_cafe_babe, 0x9e37_79b9_7f4a_7c15], [0xdead_beef_cafe_babe, 0x9e37_79b9_7f4a_7c15], [0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321]),
    ] {
        for row in unsafe { xar_all(black_box(a), black_box(b), black_box(c)) } { println!("{:016x} {:016x}", row[0], row[1]); }
    }
}
"#);
    for opt in ["0", "2"] {
        let obj = dir.join(format!("forge-{opt}.o"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", &format!("-Copt-level={opt}"), "--emit=obj"]).arg(&src).arg("-o").arg(&obj), opt);
        let bytes = std::fs::read(&obj).unwrap();
        let file = object::File::parse(bytes.as_slice()).unwrap();
        let words: Vec<u32> = file.sections().filter(|s| s.kind() == object::SectionKind::Text)
            .flat_map(|s| s.data().unwrap().as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect::<Vec<_>>())
            .collect();
        for imm in [0u32, 1, 7, 32, 63] {
            let expected = 0xCE80_0000 | (imm << 10);
            assert!(words.iter().any(|&w| (w & 0xFFE0_FC00) == expected), "-O{opt}: missing xar #{imm}");
        }
        if std::arch::is_aarch64_feature_detected!("sha3") {
            let (llvm, forge) = compile_compare_llvm(&plugin, &dir, &format!("xar-O{opt}"), &src, &["--edition=2024", &format!("-Copt-level={opt}")], &[]);
            assert_eq!(forge, llvm, "-O{opt}");
        }
    }
}

#[test]
fn x86_avx2_permps_is_one_vpermps_and_matches_llvm() {
    let Some(plugin) = plugin() else { return };
    let Some(target) = x86_run_target() else { return };
    let dir = ScratchDir::new("x86-permps");
    let src = dir.write("permps.rs", r#"
use std::{arch::x86_64::*, hint::black_box};
#[unsafe(no_mangle)] #[inline(never)] #[target_feature(enable = "avx2")]
pub unsafe fn permute_lanes(src: &[u32; 8], idx: &[i32; 8]) -> [u32; 8] {
    unsafe { std::mem::transmute(_mm256_permutevar8x32_ps(_mm256_loadu_ps(src.as_ptr().cast()), _mm256_loadu_si256(idx.as_ptr().cast()))) }
}
#[unsafe(no_mangle)] #[inline(never)] #[target_feature(enable = "avx2")]
pub unsafe fn deinterleave(src: &[u32; 8]) -> [u32; 8] {
    unsafe { std::mem::transmute(_mm256_permutevar8x32_ps(_mm256_loadu_ps(src.as_ptr().cast()), _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7))) }
}
fn main() {
    if !is_x86_feature_detected!("avx2") { println!("no avx2"); return; }
    let srcs: [[u32; 8]; 3] = [
        [0x7fc0_1234, 0xff80_0042, 0x8000_0000, 1, 0x3fc0_0000, 0xff80_0000, 0x7f80_0001, 0],
        [0xffc0_0000, 0x7fff_ffff, 0x8000_0001, 0x7f80_0000, 0xbf80_0000, 0x807f_ffff, 0xffbf_ffff, 0x0080_0000],
        [0x9e37_79b9, 0x3c6e_f372, 0xdaa6_6d2b, 0x78dd_e6e4, 0x1715_609d, 0xb54c_da56, 0x5384_540f, 0xf1bb_cdc8],
    ];
    let idxs: [[i32; 8]; 5] = [
        [0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0],
        [8, -1, 0x7fff_fff9, i32::MIN | 2, 0x13, -4, 0x1d, -2],
        [2, 10, -6, 0x0100_0002, 0x7fff_fffa, i32::MIN | 0x12, 0x22, 0x4000_0002], [5, 0, 7, 7, 1, 3, 6, 2],
    ];
    for s in &srcs {
        for i in &idxs {
            let got = unsafe { permute_lanes(black_box(s), black_box(i)) };
            assert_eq!(got, std::array::from_fn(|k| s[(i[k] & 7) as usize]));
            println!("{got:08x?}");
        }
        let got = unsafe { deinterleave(black_box(s)) };
        assert_eq!(got, [0, 2, 4, 6, 1, 3, 5, 7].map(|k| s[k]));
        println!("{got:08x?}");
    }
}
"#);
    for opt in ["0", "1", "2", "3"] {
        let base = ["--edition=2024", &format!("-Copt-level={opt}"), "-Ccodegen-units=1", "--target", &target];
        let ir = dir.join(format!("p-{opt}.ll"));
        run_ok(forge_rustc(&plugin).args(base).arg("--emit=llvm-ir").arg(&src).arg("-o").arg(&ir), opt);
        assert!(std::fs::read_to_string(&ir).unwrap().contains("call @__forge_x86_vpermps_256("));

        let obj = dir.join(format!("p-{opt}.o"));
        run_ok(forge_rustc(&plugin).args(base).arg("--emit=obj").arg(&src).arg("-o").arg(&obj), opt);
        if let Some(asm) = disasm_intel(&obj, &[]) {
            let funcs = disasm_funcs_lower(&asm);
            let perm: Vec<_> = funcs.iter().filter(|(n, _)| *n == "permute_lanes" || *n == "deinterleave" || n.contains("permutevar8x32_ps")).collect();
            assert!(!perm.is_empty(), "-O{opt}");
            for (name, body) in &perm {
                for bad in ["vmovss", "vinsertps", "vextractps", "vpermd"] {
                    assert!(!body.split_whitespace().any(|w| w == bad), "-O{opt}: `{bad}` in {name}:\n{body}");
                }
            }
            for target_fn in ["permute_lanes", "deinterleave"] {
                let count: usize = perm.iter().filter(|(n, _)| opt == "0" || *n == target_fn)
                    .map(|(_, b)| b.split_whitespace().filter(|w| *w == "vpermps").count()).sum();
                assert!(count >= 1, "-O{opt}: no vpermps for {target_fn}");
            }
        }

        let (llvm, forge) = (
            { let e = dir.exe(&format!("llvm-{opt}")); run_ok(clean_rustc().args(base).arg(&src).arg("-o").arg(&e), opt); run_stdout(&e, &[], &[("ROSETTA_ADVERTISE_AVX", "1")]) },
            { let e = dir.exe(&format!("forge-{opt}")); run_ok(forge_rustc(&plugin).args(base).arg(&src).arg("-o").arg(&e), opt); run_stdout(&e, &[], &[("ROSETTA_ADVERTISE_AVX", "1")]) },
        );
        assert_eq!(forge, llvm, "-O{opt}");
        assert!(llvm.trim() == "no avx2" || llvm.lines().count() == 18);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn x86_avx2_gather_dd_is_native_and_preserves_masked_lanes() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("x86-avx2-gather-dd");
    let src = workspace_root().join("tests/interop/avx2_gather_dd.rs");
    for native in [true, false] {
        let ir = dir.join("gather.ll");
        let exe = dir.exe(&format!("gather{native}"));
        for (emit, out) in [("llvm-ir", &ir), ("link", &exe)] {
            run_ok(
                forge_rustc(&plugin)
                    .env("FORGE_NO_V256", if native { "0" } else { "1" })
                    .args(["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1", &format!("--emit={emit}")])
                    .arg(&src)
                    .arg("-o")
                    .arg(out),
                emit,
            );
        }
        let text = std::fs::read_to_string(&ir).unwrap();
        for shift in 0..4 {
            assert_eq!(text.contains(&format!("call @__forge_x86_vpgatherdd_256_{shift}(")), native);
        }
        let stdout = run_stdout(&exe, &[], &[]);
        assert!(stdout.trim() == "no avx2" || stdout.trim() == "gather checks passed", "{stdout}");
    }
}

/// F16C conversions emit single `vcvtph2ps`/`vcvtps2ph` instructions with folded loads, preserve fallback without F16C,
/// match LLVM across all 65,536 half floats, and validate constant/runtime rounding modes.
#[test]
fn x86_f16c_inline_and_matches_llvm() {
    use object::{Object as _, ObjectSymbol as _};
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("x86-f16c");

    // 1. Disassembly check (cross-compiles to x86_64-unknown-linux-gnu if sysroot & objdump available).
    let linux_target = "x86_64-unknown-linux-gnu";
    if has_target_std(linux_target) && find_objdump().is_some() {
        let src = dir.write("f16c.rs", r#"
#![feature(core_intrinsics, repr_simd, f16)] #![allow(internal_features)] #![no_std]
use core::{arch::x86_64::*, intrinsics::simd::{simd_cast, simd_shuffle}};
#[repr(simd)] #[derive(Copy, Clone)] pub struct H<const N: usize>([f16; N]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct F<const N: usize>([f32; N]);
#[repr(simd)] struct Idx<const N: usize>([u32; N]);
macro_rules! f16c { ($(fn $n:ident($($a:ident: $t:ty),*) $(-> $r:ty)? $b:block)*) => { $(
    #[unsafe(no_mangle)] #[inline(never)] #[target_feature(enable = "f16c")]
    pub unsafe fn $n($($a: $t),*) $(-> $r)? { unsafe { $b } }
)* }; }
f16c! {
    fn decode4(src: u64, out: &mut [f32; 4]) { _mm_storeu_ps(out.as_mut_ptr(), _mm_cvtph_ps(_mm_cvtsi64_si128(src as i64))) }
    fn decode4_mem(src: &[u16; 4], out: &mut [f32; 4]) { _mm_storeu_ps(out.as_mut_ptr(), _mm_cvtph_ps(_mm_loadl_epi64(src.as_ptr().cast()))) }
    fn decode8(src: &[u16; 8], out: &mut [f32; 8]) { _mm256_storeu_ps(out.as_mut_ptr(), _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().cast()))) }
    fn encode4(src: &[f32; 4]) -> u64 { _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_loadu_ps(src.as_ptr()))) as u64 }
    fn encode4_down(src: &[f32; 4]) -> u64 { _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_NEG_INF>(_mm_loadu_ps(src.as_ptr()))) as u64 }
    fn encode4_up(src: &[f32; 4]) -> u64 { _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_POS_INF>(_mm_loadu_ps(src.as_ptr()))) as u64 }
    fn encode4_zero(src: &[f32; 4]) -> u64 { _mm_cvtsi128_si64(_mm_cvtps_ph::<_MM_FROUND_TO_ZERO>(_mm_loadu_ps(src.as_ptr()))) as u64 }
    fn encode8(src: &[f32; 8], out: &mut [u16; 8]) { _mm_storeu_si128(out.as_mut_ptr().cast(), _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(src.as_ptr()))) }
    fn encode8_zero(src: &[f32; 8], out: &mut [u16; 8]) { _mm_storeu_si128(out.as_mut_ptr().cast(), _mm256_cvtps_ph::<_MM_FROUND_TO_ZERO>(_mm256_loadu_ps(src.as_ptr()))) }
    fn cast_up4(src: &H<4>, out: &mut F<4>) { *out = simd_cast(*src) }
    fn cast_up8(src: &H<8>, out: &mut F<8>) { *out = simd_cast(*src) }
    fn cast_down4(src: &F<4>, out: &mut H<4>) { *out = simd_cast(*src) }
    fn cast_down8(src: &F<8>, out: &mut H<8>) { *out = simd_cast(*src) }
    fn low_half(src: &H<8>, out: &mut F<4>) { let lo: H<4> = simd_shuffle(*src, *src, const { Idx([0, 1, 2, 3]) }); *out = simd_cast(lo) }
    fn high_half(src: &H<8>, out: &mut F<4>) { let hi: H<4> = simd_shuffle(*src, *src, const { Idx([4, 5, 6, 7]) }); *out = simd_cast(hi) }
}
#[unsafe(no_mangle)] #[inline(never)] pub fn plain_up4(src: &H<4>, out: &mut F<4>) { *out = unsafe { simd_cast(*src) } }
#[unsafe(no_mangle)] #[inline(never)] pub fn plain_up8(src: &H<8>, out: &mut F<8>) { *out = unsafe { simd_cast(*src) } }
"#);
        let dis = |tag: &str, opt: &str, cpu: Option<&str>| {
            let obj = dir.join(format!("f16c-{tag}-{opt}.o"));
            run_ok(
                forge_rustc(&plugin)
                    .env("FORGE_VERIFY_EACH_PASS", "1")
                    .args(["--edition=2024", "--crate-type=lib", "-Cpanic=abort", "-Ccodegen-units=1", "--emit=obj", "--target", linux_target, &format!("-Copt-level={opt}")])
                    .args(cpu.map(|c| format!("-Ctarget-cpu={c}")))
                    .arg(&src)
                    .arg("-o")
                    .arg(&obj),
                &format!("{tag}-O{opt}"),
            );
            let mut funcs = disasm_funcs_lower(&disasm_intel(&obj, &["-r", "--no-show-raw-insn"]).unwrap());
            let data = std::fs::read(&obj).unwrap();
            let file = object::File::parse(&*data).unwrap();
            let syms: Vec<_> = file.symbols().filter(|s| s.kind() == object::SymbolKind::Text)
                .map(|s| ((s.section_index(), s.address()), s.name().unwrap().to_ascii_lowercase())).collect();
            for (at, name) in &syms {
                if !funcs.contains_key(name)
                    && let Some(body) = syms.iter().filter(|(a, _)| a == at).find_map(|(_, n)| funcs.get(n)).cloned()
                {
                    funcs.insert(name.clone(), body);
                }
            }
            funcs
        };
        let specs = [
            ("decode4", "vcvtph2ps", "xmm", None), ("decode4_mem", "vcvtph2ps", "xmm", None), ("decode8", "vcvtph2ps", "ymm", None),
            ("encode4", "vcvtps2ph", "xmm", Some(0)), ("encode4_down", "vcvtps2ph", "xmm", Some(1)),
            ("encode4_up", "vcvtps2ph", "xmm", Some(2)), ("encode4_zero", "vcvtps2ph", "xmm", Some(3)),
            ("encode8", "vcvtps2ph", "ymm", Some(0)), ("encode8_zero", "vcvtps2ph", "ymm", Some(3)),
            ("cast_up4", "vcvtph2ps", "xmm", None), ("cast_up8", "vcvtph2ps", "ymm", None),
            ("cast_down4", "vcvtps2ph", "xmm", Some(0)), ("cast_down8", "vcvtps2ph", "ymm", Some(0)),
            ("low_half", "vcvtph2ps", "xmm", None), ("high_half", "vcvtph2ps", "xmm", None),
        ];
        for (tag, cpu) in [("feature", None), ("v3", Some("x86-64-v3")), ("znver4", Some("znver4"))] {
            let funcs = dis(tag, "3", cpu);
            for (name, insn, width, round) in specs {
                let asm = &funcs[name];
                let lines: Vec<_> = asm.lines().filter(|l| l.contains(insn)).collect();
                assert_eq!(lines.len(), 1, "{tag} {name}:\n{asm}");
                assert!(lines[0].contains(width), "{tag} {name}:\n{asm}");
                if let Some(round) = round {
                    let imm = lines[0].rsplit(',').next().unwrap().trim();
                    let val = imm.strip_prefix("0x").map_or_else(|| imm.parse(), |h| u8::from_str_radix(h, 16));
                    assert_eq!(val, Ok(round), "{tag} {name}:\n{asm}");
                }
                for bad in ["call", "__forge_f16_", "memset", "vpextrw", "vpinsrw", "vmovddup", "rsp"] {
                    assert!(!asm.contains(bad), "{tag} {name}: `{bad}` in\n{asm}");
                }
            }
            for name in ["decode4_mem", "decode8", "cast_up4", "cast_up8", "low_half"] {
                assert!(funcs[name].lines().any(|l| l.contains("vcvtph2ps") && l.contains("ptr [")), "{tag} {name}");
            }
            for (name, width) in [("plain_up4", "xmm"), ("plain_up8", "ymm")] {
                let asm = &funcs[name];
                if cpu.is_some() {
                    assert!(asm.lines().any(|l| l.contains("vcvtph2ps") && l.contains(width)) && !asm.contains("call"), "{tag} {name}");
                } else {
                    assert!(asm.contains("call") && asm.contains("__forge_f16_extend_") && !asm.contains("vcvtph2ps"), "{tag} {name}");
                }
            }
        }
        for opt in ["0", "1", "2", "s"] {
            let funcs = dis("v3", opt, Some("x86-64-v3"));
            assert!(funcs.values().all(|a| !a.contains("__forge_f16_") && !a.contains("vpextrw")));
            assert!(funcs.values().any(|a| a.contains("vcvtph2ps")) && funcs.values().any(|a| a.contains("vcvtps2ph")));
        }
    }

    // 2. Runtime differential + rounding-mode validation on x86-64 hosts / Rosetta.
    let Some(target) = x86_run_target() else { return };
    let (abi, feat) = if cfg!(forge_rustc_1_100) { ("llvm-intrinsic", "") } else { ("unadjusted", ", abi_unadjusted") };
    let hdr = format!(r#"
#![feature(link_llvm_intrinsics, simd_ffi{feat})] #![allow(internal_features)]
use std::arch::x86_64::*;
unsafe extern "{abi}" {{
    #[link_name = "llvm.x86.vcvtps2ph.128"] fn cvt4(a: __m128, mode: i32) -> __m128i;
    #[link_name = "llvm.x86.vcvtps2ph.256"] fn cvt8(a: __m256, mode: i32) -> __m128i;
}}
"#);
    for (mode, valid) in [(-1, false), (0, true), (255, true), (256, false)] {
        let s = dir.write("const.rs", &format!("{hdr}#[target_feature(enable = \"f16c\")] pub unsafe fn c(a: __m128, b: __m256) -> [__m128i; 2] {{ unsafe {{ [cvt4(a, {mode}), cvt8(b, {mode})] }} }}"));
        let out = forge_rustc(&plugin).args(["--edition=2021", "--crate-type=lib", "--emit=obj", "-Copt-level=3", "--target", &target]).arg(&s).arg("-o").arg(dir.join("const.o")).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), valid, "mode {mode}:\n{err}");
        assert!(valid || err.contains("F16C rounding mode must be an immediate byte"), "mode {mode}:\n{err}");
    }
    let rt_src = dir.write("mode.rs", &(hdr + r#"
use std::{hint::black_box, mem::transmute};
#[inline(never)] #[target_feature(enable = "f16c")] unsafe fn any4(a: __m128, m: i32) -> __m128i { unsafe { cvt4(a, m) } }
#[inline(never)] #[target_feature(enable = "f16c")] unsafe fn any8(a: __m256, m: i32) -> __m128i { unsafe { cvt8(a, m) } }
#[target_feature(enable = "f16c")] unsafe fn c4(a: __m128, m: i32) -> __m128i { match m & 7 { 0 => _mm_cvtps_ph::<0>(a), 1 => _mm_cvtps_ph::<1>(a), 2 => _mm_cvtps_ph::<2>(a), 3 => _mm_cvtps_ph::<3>(a), _ => _mm_cvtps_ph::<4>(a) } }
#[target_feature(enable = "f16c")] unsafe fn c8(a: __m256, m: i32) -> __m128i { match m & 7 { 0 => _mm256_cvtps_ph::<0>(a), 1 => _mm256_cvtps_ph::<1>(a), 2 => _mm256_cvtps_ph::<2>(a), 3 => _mm256_cvtps_ph::<3>(a), _ => _mm256_cvtps_ph::<4>(a) } }
fn main() {
    let x: [u32; 8] = [0x3f80_1000, 0xbf80_1000, 0x3f80_1800, 0x477f_f000, 1, 0x7f80_0001, 0xff80_0000, 0xb300_0001];
    for m in 0..256 { unsafe {
        let (a, b): (__m128, __m256) = (transmute([x[0], x[1], x[2], x[3]]), transmute(x));
        let got: [[u16; 8]; 2] = [transmute(any4(a, black_box(m))), transmute(any8(b, black_box(m)))];
        let want: [[u16; 8]; 2] = [transmute(c4(a, m)), transmute(c8(b, m))];
        assert_eq!(got, want, "mode {m}");
    } }
}
"#));
    let diff = workspace_root().join("tests/rust/simd_f16_x86.rs");
    for opt in ["0", "3"] {
        let build = |src: &Path, forge: bool| {
            let exe = dir.exe(&format!("{}-{forge}-{opt}", src.file_stem().unwrap().to_str().unwrap()));
            let mut cmd = if forge { forge_rustc(&plugin) } else { clean_rustc() };
            if forge { cmd.env("FORGE_VERIFY_EACH_PASS", "1"); }
            run_ok(cmd.args(["--edition=2021", &format!("-Copt-level={opt}"), "--target", &target]).arg(src).arg("-o").arg(&exe), opt);
            exe
        };
        let (llvm, forge) = (build(&diff, false), build(&diff, true));
        assert_eq!(run_stdout(&forge, &[], &[("ROSETTA_ADVERTISE_AVX", "1")]), run_stdout(&llvm, &[], &[("ROSETTA_ADVERTISE_AVX", "1")]));
        if run_stdout(&llvm, &["features"], &[("ROSETTA_ADVERTISE_AVX", "1")]).trim() == "true" {
            assert_eq!(run_stdout(&forge, &["native"], &[("ROSETTA_ADVERTISE_AVX", "1")]), run_stdout(&llvm, &["native"], &[("ROSETTA_ADVERTISE_AVX", "1")]));
            run_stdout(&build(&rt_src, true), &[], &[("ROSETTA_ADVERTISE_AVX", "1")]);
        }
    }
}

/// DWARF debuginfo: uninhabited args, bare names, compact `line-tables-only`, `dwarfdump --verify`, `lldb`, and `RUST_BACKTRACE=1`.
#[test]
fn debuginfo_bare_names_line_tables_and_backtrace() {
    use object::{Object as _, ObjectSection as _};
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("debuginfo");
    let vars = dir.write("vars.rs", r#"
use std::hint::black_box;
pub enum Void {}
#[unsafe(no_mangle)] #[inline(never)] pub fn absurd(a: u64, v: Void) -> u64 { let _ = v; a }
#[inline(never)] fn small_leaf(a: i64, b: i64) -> i64 { let x = a + b; x * 2 }
fn main() { assert_eq!(small_leaf(black_box(5), black_box(9)), 28); }
"#);
    let has_dwarfdump = Command::new("dwarfdump").arg("--version").output().is_ok_and(|o| o.status.success());
    let dwarf_sec = |path: &Path, name: &str| -> Vec<u8> {
        let bytes = std::fs::read(path).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let mach = format!("__{}", name.trim_start_matches('.'));
        obj.sections().find(|s| s.name().is_ok_and(|n| n == name || n == mach)).unwrap().data().unwrap().to_vec()
    };

    let exe_o0 = dir.exe("vars-o0");
    run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=0", "-Cdebuginfo=2", "-Csplit-debuginfo=unpacked"]).arg(&vars).arg("-o").arg(&exe_o0), "vars-o0");
    let obj_o0 = dir.join("vars-o0-obj.o");
    run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=0", "-Cdebuginfo=2", "-Ccodegen-units=1", "--emit=obj"]).arg(&vars).arg("-o").arg(&obj_o0), "vars-o0-obj");
    let str_o0 = dwarf_sec(&obj_o0, ".debug_str");
    assert!(str_o0.windows(b"small_leaf\0".len()).any(|w| w == b"small_leaf\0"));
    assert!(!str_o0.windows(b"vars::small_leaf\0".len()).any(|w| w == b"vars::small_leaf\0"));
    if has_dwarfdump { run_ok(Command::new("dwarfdump").arg("--verify").arg(&obj_o0), "dwarfdump o0"); }

    for (label, flags, is_lt) in [
        ("g1-o0", &["-Copt-level=0", "-Cdebuginfo=1"][..], false),
        ("lt-o0", &["-Copt-level=0", "-Cdebuginfo=line-tables-only"], true),
        ("g2-o2", &["-Copt-level=2", "-Cdebuginfo=2"], false),
    ] {
        let obj = dir.join(format!("vars-{label}.o"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Ccodegen-units=1", "--emit=obj"]).args(flags).arg(&vars).arg("-o").arg(&obj), label);
        let abbrev = dwarf_sec(&obj, ".debug_abbrev");
        let strtab = dwarf_sec(&obj, ".debug_str");
        assert!(!abbrev.windows(3).any(|w| w == [4, 0x05, 0] || w == [5, 0x34, 0]), "{label}: var DIEs");
        assert!(!strtab.windows(b"vars::small_leaf\0".len()).any(|w| w == b"vars::small_leaf\0"), "{label}");
        assert_eq!(abbrev.windows(2).any(|w| w == [0x6e, 0x0e]), !is_lt, "{label}: DW_AT_linkage_name");
        if is_lt {
            assert!(!abbrev.windows(2).any(|w| w == [0x3a, 0x0f] || w == [0x3b, 0x0f]), "{label}: decl_file/line");
        }
        if has_dwarfdump { run_ok(Command::new("dwarfdump").arg("--verify").arg(&obj), label); }
    }
    if cfg!(target_os = "macos") && Command::new("lldb").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let out = run_ok(Command::new("lldb").args(["-b", "-o", "b small_leaf", "-o", "run", "-o", "frame variable", "-o", "continue"]).arg(&exe_o0), "lldb");
        let txt = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(txt.contains("a = 5") && txt.contains("b = 9"), "{txt}");
    }

    // Line-tables-only compactness and RUST_BACKTRACE=1.
    let bt = dir.write(
        "bt.rs",
        "#[inline(never)]\nfn inner_boom(x: u64) -> u64 {\n    if x == 7 {\n        panic!(\"boom {x}\");\n    }\n    x + 1\n}\n#[inline(never)]\nfn outer_step(x: u64) -> u64 {\n    let r = inner_boom(std::hint::black_box(x));\n    std::hint::black_box(r + 1)\n}\nfn main() { let _ = outer_step(std::hint::black_box(7)); }\n",
    );
    let (obj_lt, obj_lim) = (dir.join("bt-lt.o"), dir.join("bt-lim.o"));
    for (flag, p) in [("-Cdebuginfo=line-tables-only", &obj_lt), ("-Cdebuginfo=1", &obj_lim)] {
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Ccodegen-units=1", "--emit=obj", flag]).arg(&bt).arg("-o").arg(p), flag);
    }
    assert!(dwarf_sec(&obj_lt, ".debug_info").len() + dwarf_sec(&obj_lt, ".debug_str").len()
        < dwarf_sec(&obj_lim, ".debug_info").len() + dwarf_sec(&obj_lim, ".debug_str").len());
    let exe = dir.exe("bt-exe");
    let mut link = forge_rustc(&plugin);
    link.args(["--edition=2024", "-Copt-level=2", "-Cdebuginfo=line-tables-only"]).arg(&bt).arg("-o").arg(&exe);
    if cfg!(target_os = "macos") { link.arg("-Csplit-debuginfo=packed"); }
    run_ok(&mut link, "bt-exe");
    if cfg!(target_os = "macos") && has_dwarfdump {
        run_ok(Command::new("dwarfdump").arg("--verify").arg(dir.join("bt-exe.dSYM")), "dSYM");
    }
    let run = Command::new(&exe).env("RUST_BACKTRACE", "1").output().unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(!run.status.success());
    for needle in ["inner_boom", "outer_step", "bt.rs:4", "bt.rs:10"] {
        assert!(stderr.contains(needle), "missing {needle}:\n{stderr}");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_dotprod_and_inline_smmla_match_llvm() {
    use object::{Object, ObjectSymbol};
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("aarch64-dotprod-smmla");
    let src = workspace_root().join("tests/rust/aarch64_dotprod_smmla.rs");
    for opt in ["0", "2"] {
        let (llvm, forge) = compile_compare_llvm(&plugin, &dir, &format!("dp-O{opt}"), &src, &["--edition=2021", &format!("-Copt-level={opt}")], &[("RUSTC_BOOTSTRAP", "1")]);
        assert!(!llvm.is_empty() && forge == llvm, "-O{opt}");
    }
    let obj = dir.join("smmla.o");
    run_ok(forge_rustc(&plugin).env("RUSTC_BOOTSTRAP", "1").args(["--edition=2021", "-Copt-level=2", "-Ccodegen-units=1", "--emit=obj"]).arg(&src).arg("-o").arg(&obj), "obj");
    let bytes = std::fs::read(&obj).unwrap();
    for sym in object::File::parse(&*bytes).unwrap().symbols() {
        assert!(!sym.name().is_ok_and(|n| n.contains("__forge_asm_")));
    }

    let i8mm = dir.write("i8mm.rs", r#"
#![feature(stdarch_neon_i8mm)]
use core::arch::aarch64::*;
#[target_feature(enable = "i8mm")] unsafe fn run() {
    let ua = vld1q_u8([255, 254, 128, 1, 0, 255, 200, 100, 255, 255, 255, 255, 10, 20, 30, 40].as_ptr());
    let ub = vld1q_u8([255, 1, 2, 3, 255, 254, 253, 252, 5, 6, 7, 8, 255, 0, 255, 128].as_ptr());
    let sa = vld1q_s8([-128, 127, -1, 1, -128, 127, -64, 63, -128, -128, -128, -128, 127, 127, 127, 127].as_ptr());
    let sb = vld1q_s8([-128, -1, 127, 2, 127, -128, 3, -5, 1, -1, 2, -2, -128, 127, -128, 127].as_ptr());
    let (ua8, sb8) = (vld1_u8([255, 254, 128, 1, 0, 255, 200, 100].as_ptr()), vld1_s8([-128, -1, 127, 2, 127, -128, 3, -5].as_ptr()));
    let (sacc, sacc2, uacc) = (vld1q_s32([i32::MAX - 10, i32::MIN + 10, -1, 42].as_ptr()), vld1_s32([i32::MAX - 5, i32::MIN + 5].as_ptr()), vld1q_u32([u32::MAX - 50, 0, 1234, u32::MAX].as_ptr()));
    let (mut o4, mut o2, mut u4) = ([0i32; 4], [0i32; 2], [0u32; 4]);
    vst1q_s32(o4.as_mut_ptr(), vusdotq_s32(sacc, ua, sb)); println!("{o4:?}");
    vst1_s32(o2.as_mut_ptr(), vusdot_s32(sacc2, ua8, sb8)); println!("{o2:?}");
    vst1q_s32(o4.as_mut_ptr(), vusdotq_laneq_s32::<3>(sacc, ua, sb)); println!("{o4:?}");
    vst1q_s32(o4.as_mut_ptr(), vsudotq_laneq_s32::<2>(sacc, sb, ua)); println!("{o4:?}");
    vst1q_s32(o4.as_mut_ptr(), vmmlaq_s32(sacc, sa, sb)); println!("{o4:?}");
    vst1q_u32(u4.as_mut_ptr(), vmmlaq_u32(uacc, ua, ub)); println!("{u4:?}");
    vst1q_s32(o4.as_mut_ptr(), vusmmlaq_s32(sacc, ua, sb)); println!("{o4:?}");
}
fn main() { if std::arch::is_aarch64_feature_detected!("i8mm") { unsafe { run() }; } else { println!("no i8mm"); } }
"#);
    let (llvm, forge) = compile_compare_llvm(&plugin, &dir, "i8mm", &i8mm, &["--edition=2021", "-Copt-level=2"], &[("RUSTC_BOOTSTRAP", "1")]);
    assert_eq!(forge, llvm);

    if !(cfg!(target_os = "linux") && gnu_as_before_2_41()) {
        let ool = dir.write("ool.rs", r#"
use core::arch::{aarch64::*, asm};
#[inline(always)] unsafe fn smmla_ool(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { asm!("smmla v0.4s, v1.16b, v2.16b", inout("v0") acc, in("v1") a, in("v2") b, options(pure, nomem, nostack)) }; acc
}
#[target_feature(enable = "i8mm")] pub unsafe fn caller(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t { unsafe { smmla_ool(acc, a, b) } }
"#);
        run_ok(forge_rustc(&plugin).args(["--edition=2021", "--crate-type=lib", "--emit=obj"]).arg(&ool).arg("-o").arg(dir.join("ool.o")), "ool");
    }
}

#[test]
fn clashing_extern_call_signatures_across_cgus() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("clashing-extern");
    let src = dir.write("clashing_extern.rs", r#"
#![allow(clashing_extern_declarations)]
pub mod m1 {
    extern "C" { #[link_name = "shared_ext_lookup"] fn lookup(a: u32, b: u32, c: *const u8, d: *mut u32) -> u32; }
    pub unsafe fn call_four(a: u32, b: u32, c: *const u8, d: *mut u32) -> u32 { unsafe { lookup(a, b, c, d) } }
}
pub mod m2 {
    extern "C" { #[link_name = "shared_ext_lookup"] fn lookup(a: *const u8, b: usize, c: u32, d: *const u8, e: *mut u32) -> u32; }
    pub unsafe fn call_five(a: *const u8, b: usize, c: u32, d: *const u8, e: *mut u32) -> u32 { unsafe { lookup(a, b, c, d, e) } }
}
"#);
    for opt in ["0", "2"] {
        for cgus in ["1", "4"] {
            run_ok(
                forge_rustc(&plugin)
                    .env("FORGE_VERIFY_EACH_PASS", "1")
                    .args(["--edition=2021", "--crate-type=rlib", "--crate-name=clashing_extern", &format!("-Copt-level={opt}"), &format!("-Ccodegen-units={cgus}"), "--out-dir"])
                    .arg(dir.path())
                    .arg(&src),
                &format!("O{opt}-cgu{cgus}"),
            );
        }
    }
}

#[test]
fn wide_simd_shuffle_three_and_four_chunks_run_correctly() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("wide-simd-shuffle");
    let src = dir.write("wide_shuffle.rs", r#"
#![allow(internal_features)] #![feature(core_intrinsics, repr_simd)]
use core::intrinsics::simd::simd_shuffle;
use std::hint::black_box;
#[repr(simd)] #[derive(Copy, Clone)] struct U8x64([u8; 64]);
#[repr(simd)] #[derive(Copy, Clone)] struct U8x16([u8; 16]);
#[repr(simd)] struct U32x16([u32; 16]);

#[inline(never)] fn deinterleave4(a: U8x64, b: U8x64) -> ([u8; 16], [u8; 16], [u8; 16], [u8; 16]) {
    unsafe {
        const I0: U32x16 = U32x16([0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]);
        const I1: U32x16 = U32x16([1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61]);
        const I2: U32x16 = U32x16([2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62]);
        const I3: U32x16 = U32x16([3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]);
        (core::mem::transmute(simd_shuffle::<_, _, U8x16>(a, b, I0)), core::mem::transmute(simd_shuffle::<_, _, U8x16>(a, b, I1)),
         core::mem::transmute(simd_shuffle::<_, _, U8x16>(a, b, I2)), core::mem::transmute(simd_shuffle::<_, _, U8x16>(a, b, I3)))
    }
}
#[inline(never)] fn shuffle3(a: U8x64, b: U8x64) -> [u8; 16] {
    unsafe { const IDX: U32x16 = U32x16([0, 33, 82, 3, 36, 85, 6, 39, 88, 9, 42, 91, 12, 45, 94, 15]); core::mem::transmute(simd_shuffle::<_, _, U8x16>(a, b, IDX)) }
}
fn main() {
    let a = black_box(U8x64(core::array::from_fn(|i| (i as u8).wrapping_mul(3).wrapping_add(1))));
    let b = black_box(U8x64(core::array::from_fn(|i| ((i + 64) as u8).wrapping_mul(3).wrapping_add(1))));
    let (r0, r1, r2, r3) = deinterleave4(a, b);
    let (av, bv): ([u8; 64], [u8; 64]) = unsafe { (core::mem::transmute(a), core::mem::transmute(b)) };
    for i in 0..16 { assert_eq!((r0[i], r1[i], r2[i], r3[i]), (av[i*4], av[i*4+1], av[i*4+2], av[i*4+3])); }
    let idx = [0usize, 33, 82, 3, 36, 85, 6, 39, 88, 9, 42, 91, 12, 45, 94, 15];
    let got = shuffle3(a, b);
    for (k, &s) in idx.iter().enumerate() { assert_eq!(got[k], if s < 64 { av[s] } else { bv[s - 64] }); }
}
"#);
    for opt in ["0", "2"] {
        let bin = dir.exe(&format!("ws_O{opt}"));
        run_ok(forge_rustc(&plugin).args(["--edition=2021", &format!("-Copt-level={opt}"), "--emit=link,llvm-ir", "-o"]).arg(&bin).arg(&src), opt);
        if opt == "0" { assert!(std::fs::read_to_string(dir.join("ws_O0.ll")).unwrap().contains("shuffle")); }
        run_ok(&mut Command::new(&bin), opt);
    }
}

#[test]
fn panic_immediate_abort_emits_trap_without_panic_calls() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("panic-imm-abort");
    let src = dir.write("imm.rs", "#![no_std]\n#[unsafe(no_mangle)] pub fn idx(s: &[u8], i: usize) -> u8 { s[i] }\n#[unsafe(no_mangle)] pub fn div(a: u32, b: u32) -> u32 { a / b }\n");
    run_ok(
        forge_rustc(&plugin).args(["--edition=2021", "--crate-type=lib", "--crate-name=imm", "-Zunstable-options", "-Cpanic=immediate-abort", "-Copt-level=2", "--emit=llvm-ir,obj", "--out-dir"]).arg(dir.path()).arg(&src),
        "immediate-abort",
    );
    let ir = std::fs::read_to_string(dir.join("imm.ll")).unwrap();
    assert!(ir.contains("trap") && !ir.contains("panicking") && dir.join("imm.o").is_file(), "{ir}");
}

#[test]
fn x86_64_avx512_exact_intrinsics_compile_and_evaluate() {
    let Some(plugin) = plugin() else { return };
    if !has_target_core("x86_64-unknown-linux-gnu") { return; }
    let dir = ScratchDir::new("x86-avx512-exact");
    let src = dir.write("avx512_exact.rs", r#"
#![no_std] #![crate_type = "lib"]
#[cfg(not(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512dq", target_feature = "avx512vl")))]
compile_error!("expected x86-64-v4 AVX-512 cfg features");
use core::arch::x86_64::*;

#[unsafe(no_mangle)] pub unsafe extern "C" fn test_compress_store(dst: *mut i32, k: u16) {
    _mm512_mask_compressstoreu_epi32(dst, k, _mm512_setr_epi32(10,20,30,40,50,60,70,80,90,100,110,120,130,140,150,160));
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn test_expand_load(src: *const i32, k: u8, out: *mut i32) {
    _mm_storeu_si128(out as *mut __m128i, _mm_mask_expandloadu_epi32(_mm_setr_epi32(-1, -2, -3, -4), k, src));
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn test_pmov_mem(dst_s: *mut i8, dst_us: *mut u8, k: u8) {
    let v = _mm_setr_epi32(-200, 12, 300, -5);
    _mm_mask_cvtsepi32_storeu_epi8(dst_s, k, v);
    _mm_mask_cvtusepi32_storeu_epi8(dst_us as *mut i8, k, v);
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn test_fpclass_ps(a0: f32, a1: f32, a2: f32, a3: f32) -> u32 {
    let v = _mm_setr_ps(a0, a1, a2, a3);
    (_mm_fpclass_ps_mask::<0x01>(v) as u32) | ((_mm_fpclass_ps_mask::<0x02>(v) as u32) << 4)
        | ((_mm_fpclass_ps_mask::<0x04>(v) as u32) << 8) | ((_mm_fpclass_ps_mask::<0x18>(v) as u32) << 12)
        | ((_mm_fpclass_ps_mask::<0x40>(v) as u32) << 16) | ((_mm_fpclass_ps_mask::<0x20>(v) as u32) << 20)
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn test_fpclass_sd_scalar(x: f64, k: u8) -> u32 {
    _mm_mask_fpclass_sd_mask::<0x44>(k, _mm_set_sd(x)) as u32
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn test_scalar_cmp_and_minmax(a: f32, b: f32, k: u8) -> u32 {
    let (va, vb, src) = (_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(99.0));
    let lt = _mm_mask_cmp_ss_mask::<_CMP_LT_OQ>(k, va, vb) as u32;
    let comi = _mm_comi_round_ss::<_CMP_GT_OQ, _MM_FROUND_CUR_DIRECTION>(va, vb) as u32;
    let mx = _mm_cvtss_f32(_mm_mask_max_ss(src, k, va, vb));
    let mn = _mm_cvtss_f32(_mm_mask_min_ss(src, k, va, vb));
    lt | (comi << 8) | (if mx == 99.0 { 1 << 16 } else { 0 }) | (if mn == a { 1 << 17 } else { 0 })
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn test_scalar_cvt(x: f64, n: i64) -> i64 {
    let (vd, vf) = (_mm_set_sd(x), _mm_set_ss(x as f32));
    _mm_cvt_roundsd_i64::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(vd)
        + _mm_cvtt_roundss_i32::<_MM_FROUND_NO_EXC>(vf) as i64
        + _mm_cvtsd_f64(_mm_cvti64_sd(_mm_setzero_pd(), n)) as i64
        + _mm_cvtsd_f64(_mm_mask_cvtss_sd(_mm_set_sd(0.0), 1, _mm_set_sd(0.0), vf)) as i64
        + _mm_cvtss_f32(_mm_mask_cvtsd_ss(_mm_set_ss(0.0), 1, _mm_set_ss(0.0), vd)) as i64
}
#[unsafe(no_mangle)] pub unsafe extern "C" fn test_dbpsadbw(out: *mut u16) {
    let a = _mm_setr_epi8(1, 2, 3, 4, 10, 20, 30, 40, 5, 6, 7, 8, 9, 10, 11, 12);
    let b = _mm_setr_epi8(1, 3, 5, 7, 2, 4, 6, 8, 10, 10, 10, 10, 0, 0, 0, 0);
    _mm_storeu_si128(out as *mut __m128i, _mm_dbsad_epu8::<0xE4>(a, b));
}
"#);
    for (cpu, opt) in [("x86-64-v4", "0"), ("x86-64-v4", "2"), ("znver4", "2")] {
        let obj = dir.join(format!("a_{cpu}_O{opt}.o"));
        let ir = dir.join(format!("a_{cpu}_O{opt}.ll"));
        run_ok(
            forge_rustc(&plugin)
                .args(["--edition=2024", "--target=x86_64-unknown-linux-gnu", &format!("-Ctarget-cpu={cpu}"), &format!("-Copt-level={opt}"), "--emit=obj,llvm-ir", "-o"])
                .arg(&obj)
                .arg(&src)
                .env("FORGE_NO_V512", if cpu == "x86-64-v4" && opt == "0" { "1" } else { "0" }),
            &format!("{cpu}-O{opt}"),
        );
        if cpu == "x86-64-v4" && opt == "0" {
            use forge_interp::Val;
            let module = forge_ir::parse::parse_module(&std::fs::read_to_string(&ir).unwrap()).unwrap();
            forge_ir::verify::verify_module(&module).unwrap();
            let mut interp = forge_interp::Interpreter::new(&module);

            interp.call("test_compress_store", &[Val::i64(0), Val::i16(0)]).unwrap();
            let dst = interp.mem.malloc(64).unwrap();
            interp.call("test_compress_store", &[Val::i64(dst as i64), Val::i16(0b10110)]).unwrap();
            assert_eq!([0u64, 4, 8].map(|o| i32::from_le_bytes(interp.mem.slice(dst + o, 4).unwrap().try_into().unwrap())), [20, 30, 50]);

            let (ein, eout) = (interp.mem.malloc(8).unwrap(), interp.mem.malloc(16).unwrap());
            interp.mem.slice_mut(ein, 4).unwrap().copy_from_slice(&100i32.to_le_bytes());
            interp.mem.slice_mut(ein + 4, 4).unwrap().copy_from_slice(&200i32.to_le_bytes());
            interp.call("test_expand_load", &[Val::i64(ein as i64), Val::i8(0b1010), Val::i64(eout as i64)]).unwrap();
            assert_eq!([0u64, 4, 8, 12].map(|o| i32::from_le_bytes(interp.mem.slice(eout + o, 4).unwrap().try_into().unwrap())), [-1, 100, -3, 200]);
            interp.call("test_expand_load", &[Val::i64(0), Val::i8(0), Val::i64(eout as i64)]).unwrap();
            assert_eq!([0u64, 4, 8, 12].map(|o| i32::from_le_bytes(interp.mem.slice(eout + o, 4).unwrap().try_into().unwrap())), [-1, -2, -3, -4]);

            let (ds, dus) = (interp.mem.malloc(4).unwrap(), interp.mem.malloc(4).unwrap());
            interp.mem.slice_mut(ds, 4).unwrap().copy_from_slice(&[77; 4]);
            interp.mem.slice_mut(dus, 4).unwrap().copy_from_slice(&[88; 4]);
            interp.call("test_pmov_mem", &[Val::i64(ds as i64), Val::i64(dus as i64), Val::i8(0b1101)]).unwrap();
            assert_eq!(interp.mem.slice(ds, 4).unwrap().iter().map(|&b| b as i8).collect::<Vec<_>>(), [-128, 77, 127, -5]);
            assert_eq!(interp.mem.slice(dus, 4).unwrap(), &[255, 88, 255, 255]);

            let fp = interp.call("test_fpclass_ps", &[Val::f32(0.0), Val::f32(-0.0), Val::f32(f32::from_bits(0x8000_0001)), Val::f32(f32::INFINITY)]).unwrap()[0].as_u64() as u32;
            assert_eq!((fp & 0xF, (fp >> 4) & 0xF, (fp >> 8) & 0xF, (fp >> 12) & 0xF, (fp >> 16) & 0xF, (fp >> 20) & 0xF), (0, 1, 2, 8, 4, 4));
            assert_eq!(
                (interp.call("test_fpclass_sd_scalar", &[Val::f64(-0.0), Val::i8(1)]).unwrap()[0].as_u64(),
                 interp.call("test_fpclass_sd_scalar", &[Val::f64(-0.0), Val::i8(0)]).unwrap()[0].as_u64()),
                (1, 0)
            );
            let cmp = interp.call("test_scalar_cmp_and_minmax", &[Val::f32(1.5), Val::f32(3.5), Val::i8(1)]).unwrap()[0].as_u64() as u32;
            assert_eq!((cmp & 0xFF, (cmp >> 8) & 0xFF, (cmp >> 16) & 1, (cmp >> 17) & 1), (1, 0, 0, 1));
            assert_eq!(interp.call("test_scalar_cvt", &[Val::f64(-2.25), Val::i64(7)]).unwrap()[0].as_u64() as i64, -2);

            let sad = interp.mem.malloc(16).unwrap();
            interp.call("test_dbpsadbw", &[Val::i64(sad as i64)]).unwrap();
            let got: [u16; 8] = core::array::from_fn(|i| u16::from_le_bytes(interp.mem.slice(sad + i as u64 * 2, 2).unwrap().try_into().unwrap()));
            assert_eq!(got, [6, 11, 82, 81, 14, 20, 24, 34]);
        }
    }
}

#[test]
fn x86_64_unimplemented_avx512_intrinsic_triggers_clean_llvm_fallback() {
    let Some(plugin) = plugin() else { return };
    if !has_target_core("x86_64-unknown-linux-gnu") { return; }
    let dir = ScratchDir::new("x86-avx512-fallback");
    let src = dir.write("u.rs", "#![no_std] #![crate_type = \"lib\"]\nuse core::arch::x86_64::*;\n#[unsafe(no_mangle)] pub unsafe extern \"C\" fn use_getexp(v: __m512) -> __m512 { _mm512_getexp_ps(v) }\n");
    let run = |env: &[(&str, &str)]| {
        let mut cmd = forge_rustc(&plugin);
        cmd.args(["--edition=2024", "--target=x86_64-unknown-linux-gnu", "-Ctarget-cpu=x86-64-v4", "--emit=obj", "-o"]).arg(dir.join("out.o")).arg(&src);
        for &(k, v) in env { cmd.env(k, v); }
        cmd.output().unwrap()
    };
    let out = run(&[]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("rustc_codegen_forge") && err.contains("avx512.mask.getexp.ps.512"), "{err}");
    let masked = run(&[("FORGE_X86_EXPOSE", "avx,avx2,fma,ext")]);
    assert!(!masked.status.success() && String::from_utf8_lossy(&masked.stderr).contains("rustc_codegen_forge"));
    assert!(run(&[("__FORGE_LLVM_CODEGEN", "1")]).status.success());
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn incremental_target_features_do_not_query_asm() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("incr-features");
    for rev in [1, 2] {
        let src = dir.write("lib.rs", &format!(r#"
static INIT: std::sync::Once = std::sync::Once::new();
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
pub unsafe fn run() -> u32 {{ INIT.call_once(|| std::hint::black_box(())); {rev} }}
"#));
        let out = run_ok(
            forge_rustc(&plugin)
                .args(["--crate-type=lib", "-Ccodegen-units=1", "-Zincremental-verify-ich", "-Zincremental-info", &format!("-Cincremental={}", dir.join("incr").display()), "--out-dir"])
                .arg(dir.path())
                .arg(&src),
            &format!("rev {rev}"),
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("codegen_fn_attrs") && !stderr.contains("asm_target_features"), "{stderr}");
    }
}

#[test]
fn incremental_cgu_reuse_survives_item_adding_edit() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("incr-cgu-reuse");
    let (incr, out_dir) = (dir.join("incr"), dir.join("out"));
    std::fs::create_dir_all(&out_dir).unwrap();
    let make_src = |extra: bool| -> String {
        (0..16).map(|i| {
            let ex = if extra && i == 0 { "    #[inline(never)] pub fn extra_item(x: u64) -> u64 { x.wrapping_add(99) }\n" } else { "" };
            format!("pub mod m{i} {{ #[inline(never)] pub fn f(x: u64) -> u64 {{ x.wrapping_mul({}).wrapping_add({}) }}\n{ex}}}\n", i + 3, i + 1)
        }).collect()
    };
    let count = |extra: bool| {
        let src = dir.write("lib.rs", &make_src(extra));
        let out = run_ok(
            forge_rustc(&plugin)
                .args(["--edition=2021", "--crate-type=lib", "--crate-name=incr_cgu", "-Cpanic=abort", &format!("-Cincremental={}", incr.display()), "--out-dir"])
                .arg(&out_dir)
                .arg(&src)
                .env("FORGE_TIME", "1"),
            "incr",
        );
        String::from_utf8_lossy(&out.stderr).lines().filter(|l| l.contains("cgu ") && l.contains(": MIR->IR")).count()
    };
    assert!(count(false) >= 16);
    assert!((1..=2).contains(&count(true)));
    assert!((1..=2).contains(&count(false)));
}

#[test]
fn per_cgu_parallel_codegen_is_deterministic_across_thread_counts() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("per-cgu-det");
    let mut source = String::new();
    for (m, name) in ["a", "b"].into_iter().enumerate() {
        source.push_str(&format!("pub mod {name} {{\n"));
        for i in 0..48u64 {
            let k1 = (m as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(i * 2 + 1);
            let k2 = (m as u64 + 3).wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(i * 4 + 3);
            let k3 = (m as u64 + 5).wrapping_mul(0x94d0_49bb_1331_11eb).wrapping_add(i * 6 + 5);
            source.push_str(&format!(r#"
#[inline(never)] pub fn f_{i}(mut x: u64, mut y: u64, s: &[u64; 8]) -> u64 {{
    let (mut acc, mut idx) = (x.wrapping_mul({k1}) ^ y.wrapping_add({k2}), 0usize);
    while idx < 8 {{
        let v = s[idx];
        if (acc ^ v) & 1 != 0 {{ x = x.rotate_left(((idx as u32) + 7) & 31).wrapping_add(v.wrapping_mul({k3})); acc = acc.wrapping_mul({k1}).wrapping_add(x ^ (y >> 3)); }}
        else {{ y = y.rotate_right(((idx as u32) + 11) & 31).wrapping_sub(v ^ {k2}); acc = (acc ^ y).wrapping_add(x.wrapping_mul({k3})); }}
        acc = match acc & 6 {{ 2 => acc ^ x.wrapping_add(y).rotate_left(13), 4 => acc.wrapping_sub(x ^ y.rotate_right(9)), _ => acc.wrapping_add((x & y).wrapping_mul({k1})) }};
        idx += 1;
    }}
    acc ^ x.rotate_left(17) ^ y.rotate_right(19)
}}
"#));
        }
        source.push_str("}\n");
    }
    let src = dir.write("lib.rs", &source);

    let run = |opt: &str, incr: bool, threads: &str| {
        let out_dir = dir.join(format!("out-{opt}-{incr}-{threads}"));
        let incr_dir = dir.join(format!("incr-{opt}-{incr}-{threads}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut cmd = forge_rustc(&plugin);
        cmd.args(["--edition=2021", "--crate-type=rlib", "--crate-name=per_cgu_det", "-Ccodegen-units=2", "-Cpanic=abort", "--emit=link,llvm-ir", &format!("-Copt-level={opt}"), "--out-dir"])
            .arg(&out_dir).arg(&src)
            .env_remove("CARGO_MAKEFLAGS").env_remove("MAKEFLAGS").env_remove("MFLAGS")
            .env("FORGE_TIME", "1").env("FORGE_CODEGEN_THREADS", threads);
        if incr { cmd.arg(format!("-Cincremental={}", incr_dir.display())); }
        let out = run_ok(&mut cmd, &format!("O{opt}-t{threads}"));
        let rlib = std::fs::read(out_dir.join("libper_cgu_det.rlib")).unwrap();
        let irs: Vec<String> = std::fs::read_dir(&out_dir).unwrap().filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|x| x == "ll"))
            .map(|e| std::fs::read_to_string(e.path()).unwrap()).collect();
        (extract_rlib_objs(&rlib, incr), rlib, irs, String::from_utf8_lossy(&out.stderr).into_owned())
    };

    for (opt, level, incr) in [("0", forge::OptLevel::O0, true), ("1", forge::OptLevel::O1, true), ("0", forge::OptLevel::O0, false)] {
        let (objs1, rlib1, irs1, err1) = run(opt, incr, "1");
        let (objs8, rlib8, _, _) = run(opt, incr, "8");
        let min = if incr { 2 } else { 1 };
        assert!(err1.lines().filter(|l| l.contains("cgu ") && l.contains("backend ")).count() >= min);
        assert!(objs1.len() >= min && objs1 == objs8);
        if !incr { assert_eq!(rlib1, rlib8); }
        let max_insts = irs1.iter().map(|ir| {
            let mut m = forge_ir::parse::parse_module(ir).unwrap();
            forge::optimize_module(&mut m, level);
            m.defined_funcs().map(|(_, f)| f.num_live_insts()).sum::<usize>()
        }).max().unwrap_or(0);
        assert!(max_insts > 2000, "O{opt} incr={incr}: max_insts={max_insts}");
    }
}

/// Multi-CGU `FORGE_CGU_CACHE={1,verify}` populates `.early/.bodies/.codegen`, reuses unchanged functions across
/// 1-function edits with byte parity against fresh compiles, and isolates opt-level, debuginfo, target-feature, and `FORGE_OPT`.
#[test]
fn per_cgu_body_cache_reuse_verify_and_isolation() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("cgu-body-cache");
    let cache = dir.join("lto-cache");
    std::fs::create_dir_all(&cache).unwrap();

    let write_src = |bias: u64| {
        let mut s = String::from("#![allow(dead_code)]\n");
        for (mod_name, edited) in [("alpha", false), ("beta", true)] {
            s.push_str(&format!("pub mod {mod_name} {{\n"));
            for idx in 0..18usize {
                let b = if edited && idx == 17 { bias } else { (idx as u64).wrapping_mul(31).wrapping_add(if edited { 7 } else { 3 }) };
                s.push_str(&format!(r#"
#[inline(never)] pub fn calc_{idx}(mut a: u64, mut b: u64, n: usize) -> u64 {{
    let mut acc = {b}u64;
    for i in 0..n {{
        a = a.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(b ^ (i as u64 + {idx}));
        b = b.rotate_left(((i + {idx}) & 31) as u32).wrapping_add(a);
        acc = if (a ^ b) & 1 != 0 {{ acc.wrapping_add(a ^ b.rotate_right(5)) }} else {{ acc.wrapping_sub(b ^ a.rotate_left(9)) }};
        acc ^= acc >> 13;
    }}
    acc ^ a.rotate_left(11) ^ b.rotate_right(17)
}}
"#));
            }
            s.push_str("}\n");
        }
        dir.write("lib.rs", &s)
    };
    let parse_stats = |stderr: &str| -> Vec<[(usize, usize); 3]> {
        stderr.lines().filter_map(|l| l.split("cgu-cache ").nth(1)).map(|rest| {
            let mut it = rest.split_whitespace();
            ["early", "bodies", "codegen"].map(|lbl| {
                assert_eq!(it.next(), Some(lbl));
                let (h, t) = it.next().unwrap().split_once('/').unwrap();
                (h.parse().unwrap(), t.parse().unwrap())
            })
        }).collect()
    };
    let compile = |tag: &str, src: &Path, opt: &str, dbg: Option<&str>, tf: Option<&str>, incr: &Path, mode: &str, fopt: Option<&str>| {
        let out_dir = dir.join(format!("out-{tag}"));
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut cmd = forge_rustc(&plugin);
        cmd.args(["--edition=2021", "--crate-type=rlib", "--crate-name=cgu_cache", "-Ccodegen-units=4", "-Cpanic=abort", &format!("-Copt-level={opt}"), &format!("-Cincremental={}", incr.display()), "--out-dir"])
            .arg(&out_dir).arg(src)
            .env("FORGE_TIME", "1").env("__FORGE_LTO_CACHE", &cache).env("__FORGE_LTO_CACHE_ID", "cgu-cache-v1").env("FORGE_CGU_CACHE", mode);
        if let Some(d) = dbg { cmd.arg(format!("-Cdebuginfo={d}")); }
        if let Some(f) = tf { cmd.arg(format!("-Ctarget-feature={f}")); }
        if let Some(o) = fopt { cmd.env("FORGE_OPT", o); }
        let out = run_ok(&mut cmd, tag);
        let objs = extract_rlib_objs(&std::fs::read(out_dir.join("libcgu_cache.rlib")).unwrap(), true);
        assert!(objs.len() >= 2, "{tag}");
        (objs, String::from_utf8_lossy(&out.stderr).into_owned())
    };

    let src = write_src(100);
    for opt in ["1", "2"] {
        let incr = dir.join(format!("incr-o{opt}"));
        let (_, cold) = compile(&format!("o{opt}-cold"), &src, opt, None, None, &incr, "1", None);
        let st = parse_stats(&cold);
        assert!(st.len() >= 2 && st.iter().all(|c| c.iter().all(|&(h, t)| h == 0 && t >= 16)), "O{opt} cold: {st:?}");
        if opt == "1" {
            let cgu_dir = cache.join("cgu");
            for ext in ["early", "bodies", "codegen"] {
                assert!(std::fs::read_dir(&cgu_dir).unwrap().flatten().any(|e| e.path().extension().is_some_and(|x| x == ext)));
            }
        }
        let src2 = write_src(200);
        let (warm_objs, warm) = compile(&format!("o{opt}-warm"), &src2, opt, None, None, &incr, "1", None);
        let wst = parse_stats(&warm);
        assert!(wst.iter().any(|c| c.iter().all(|&(h, t)| h >= 15 && h < t)), "O{opt} warm: {wst:?}");
        let (fresh_objs, fresh) = compile(&format!("o{opt}-fresh"), &src2, opt, None, None, &dir.join(format!("incr-o{opt}-f")), "0", None);
        assert!(parse_stats(&fresh).is_empty() && warm_objs == fresh_objs);

        let src3 = write_src(300);
        let (v_objs, ver) = compile(&format!("o{opt}-ver"), &src3, opt, None, None, &incr, "verify", None);
        assert!(!ver.contains("FORGE_CGU_CACHE=verify mismatch"));
        assert!(parse_stats(&ver).iter().any(|c| c.iter().all(|&(h, _)| h >= 15)));
        let (vf_objs, _) = compile(&format!("o{opt}-vf"), &src3, opt, None, None, &dir.join(format!("incr-o{opt}-vf")), "0", None);
        assert_eq!(v_objs, vf_objs);
    }

    // -O0 skips cache; FORGE_OPT disables cache_root.
    assert!(parse_stats(&compile("o0", &src, "0", None, None, &dir.join("incr-o0"), "1", None).1).is_empty());
    assert!(parse_stats(&compile("fopt", &src, "2", None, None, &dir.join("incr-fopt"), "verify", Some("1")).1).is_empty());

    // Target-feature isolation.
    let tf = if cfg!(target_arch = "aarch64") { "+crc" } else if cfg!(target_arch = "x86_64") { "+popcnt" } else { "" };
    if !tf.is_empty() {
        let (tf_objs, tf_err) = compile("tf", &src, "2", None, Some(tf), &dir.join("incr-tf"), "verify", None);
        let st = parse_stats(&tf_err);
        assert!(st.len() >= 2 && st.iter().all(|c| c.iter().all(|&(h, _)| h == 0)), "{st:?}");
        assert_eq!(tf_objs, compile("tf-f", &src, "2", None, Some(tf), &dir.join("incr-tf-f"), "0", None).0);
    }

    // Debuginfo isolation + warm verify after 1-fn edit.
    let incr_dbg = dir.join("incr-dbg");
    let (_, dbg_cold) = compile("dbg-cold", &src, "1", Some("2"), None, &incr_dbg, "1", None);
    let st = parse_stats(&dbg_cold);
    assert!(st.len() >= 2 && st.iter().all(|c| c.iter().all(|&(h, t)| h == 0 && t >= 16)), "{st:?}");
    let src4 = write_src(404);
    let (_, dbg_warm) = compile("dbg-warm", &src4, "1", Some("2"), None, &incr_dbg, "verify", None);
    assert!(parse_stats(&dbg_warm).iter().any(|c| c.iter().all(|&(h, t)| h >= 15 && h < t)));
}

#[test]
fn core_prefetch_intrinsics_lowering_and_execution() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("core-prefetch");

    // 1. x86-64 IR & disassembly lowering.
    if let Some(target) = ["x86_64-apple-darwin", "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"].into_iter().find(|t| has_target_core(t)) {
        let src = dir.write("probe.rs", r#"
#![no_std] #![feature(core_intrinsics, hint_prefetch)] #![allow(internal_features)]
use core::{hint::{self, Locality}, intrinsics};
#[unsafe(no_mangle)] pub extern "C" fn read_l0(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 0>(p); 1 }
#[unsafe(no_mangle)] pub extern "C" fn read_l1(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 1>(p); 2 }
#[unsafe(no_mangle)] pub extern "C" fn read_l2(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 2>(p); 3 }
#[unsafe(no_mangle)] pub extern "C" fn read_l3(p: *const u8) -> u32 { intrinsics::prefetch_read_data::<u8, 3>(p); 4 }
#[unsafe(no_mangle)] pub extern "C" fn write_l0(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 0>(p); 5 }
#[unsafe(no_mangle)] pub extern "C" fn write_l1(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 1>(p); 6 }
#[unsafe(no_mangle)] pub extern "C" fn write_l2(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 2>(p); 7 }
#[unsafe(no_mangle)] pub extern "C" fn write_l3(p: *const u64) -> u32 { intrinsics::prefetch_write_data::<u64, 3>(p); 8 }
#[unsafe(no_mangle)] pub extern "C" fn icache_read(p: *const ()) -> u32 { intrinsics::prefetch_read_instruction::<(), 3>(p); 9 }
#[unsafe(no_mangle)] pub extern "C" fn icache_write(p: *const ()) -> u32 { intrinsics::prefetch_write_instruction::<(), 2>(p); 10 }
#[unsafe(no_mangle)] pub extern "C" fn invalid_locality(p: *const u8) -> u32 {
    intrinsics::prefetch_read_data::<u8, -1>(p); intrinsics::prefetch_read_data::<u8, 4>(p);
    intrinsics::prefetch_write_data::<u8, 99>(p); intrinsics::prefetch_read_instruction::<u8, -5>(p); intrinsics::prefetch_write_instruction::<u8, 7>(p); 11
}
#[unsafe(no_mangle)] pub extern "C" fn hint_read_l1(p: *const u8) -> u32 { hint::prefetch_read(p, Locality::L1); 12 }
#[unsafe(no_mangle)] pub extern "C" fn hint_read_l2(p: *const u8) -> u32 { hint::prefetch_read(p, Locality::L2); 13 }
#[unsafe(no_mangle)] pub extern "C" fn hint_read_l3(p: *const u8) -> u32 { hint::prefetch_read(p, Locality::L3); 14 }
#[unsafe(no_mangle)] pub extern "C" fn hint_read_nta(p: *const u8) -> u32 { hint::prefetch_read_non_temporal(p, Locality::L1); 15 }
#[unsafe(no_mangle)] pub extern "C" fn hint_write_l1(p: *mut u8) -> u32 { hint::prefetch_write(p, Locality::L1); 16 }
#[unsafe(no_mangle)] pub extern "C" fn hint_write_nta(p: *const u8) -> u32 { hint::prefetch_write_non_temporal(p, Locality::L2); 17 }
#[unsafe(no_mangle)] pub extern "C" fn hint_icache(p: *const u8) -> u32 { hint::prefetch_read_instruction(p, Locality::L1); 18 }
"#);
        run_ok(
            forge_rustc(&plugin).env("RUSTC_BOOTSTRAP", "1")
                .args(["--edition=2021", "--crate-type=lib", "--crate-name=probe", "--target", target, "-Copt-level=2", "-Ccodegen-units=1", "--emit=llvm-ir,obj", "--out-dir"])
                .arg(dir.path()).arg(&src),
            "prefetch x86",
        );
        let ir = std::fs::read_to_string(dir.join("probe.ll")).unwrap();
        let mut ir_funcs: HashMap<String, String> = HashMap::new();
        let mut cur = None;
        for l in ir.lines() {
            if let Some(r) = l.strip_prefix("func @") { cur = Some(r.split('(').next().unwrap().trim_start_matches('_').to_owned()); }
            else if l == "}" { cur = None; }
            else if let Some(ref n) = cur { ir_funcs.entry(n.clone()).or_default().push_str(l); }
        }
        for n in ["read_l0","read_l1","read_l2","read_l3","write_l0","write_l1","write_l2","write_l3","icache_read","icache_write","hint_read_l1","hint_read_l2","hint_read_l3","hint_read_nta","hint_write_l1","hint_write_nta","hint_icache"] {
            assert!(ir_funcs[n].contains("@__forge_x86_prefetch("), "{n}");
        }
        assert!(!ir_funcs["invalid_locality"].contains("@__forge_x86_prefetch("));
        if let Some(asm) = disasm_intel(&dir.join("probe.o"), &[]) {
            let funcs = disasm_funcs_lower(&asm);
            for (n, op) in [
                ("read_l0", "prefetchnta"), ("read_l1", "prefetcht2"), ("read_l2", "prefetcht1"), ("read_l3", "prefetcht0"),
                ("write_l0", "prefetchnta"), ("write_l1", "prefetcht2"), ("write_l2", "prefetcht1"), ("write_l3", "prefetcht0"),
                ("hint_read_l1", "prefetcht0"), ("hint_read_l2", "prefetcht1"), ("hint_read_l3", "prefetcht2"),
                ("hint_read_nta", "prefetchnta"), ("hint_write_l1", "prefetcht0"), ("hint_write_nta", "prefetchnta"),
            ] {
                assert!(funcs[n].contains(op) && !funcs[n].contains("\tcall"), "{n}: {}", funcs[n]);
            }
            for n in ["icache_read", "icache_write", "hint_icache", "invalid_locality"] {
                assert!(!funcs[n].contains("prefetch") && !funcs[n].contains("\tcall"), "{n}");
            }
        }
    }

    // 2. Runtime execution: null/invalid pointers must not fault, side effects preserved.
    let run_src = dir.write("run.rs", r#"
#![feature(core_intrinsics, hint_prefetch)] #![allow(internal_features)]
use std::{hint::{self, Locality, black_box}, intrinsics};
#[inline(never)] fn track(calls: &mut usize, p: *const u8) -> *const u8 { *calls += 1; black_box(p) }
fn main() {
    let data = [19u8; 128]; let mut calls = 0usize;
    let ptrs = [std::ptr::null(), 1usize as *const u8, usize::MAX as *const u8, data.as_ptr(), unsafe { data.as_ptr().add(63) }];
    for p in ptrs {
        intrinsics::prefetch_read_data::<u8, 0>(track(&mut calls, p)); intrinsics::prefetch_read_data::<u8, 1>(track(&mut calls, p));
        intrinsics::prefetch_read_data::<u8, 2>(track(&mut calls, p)); intrinsics::prefetch_read_data::<u8, 3>(track(&mut calls, p));
        intrinsics::prefetch_write_data::<u8, 0>(track(&mut calls, p)); intrinsics::prefetch_write_data::<u8, 1>(track(&mut calls, p));
        intrinsics::prefetch_write_data::<u8, 2>(track(&mut calls, p)); intrinsics::prefetch_write_data::<u8, 3>(track(&mut calls, p));
        intrinsics::prefetch_read_instruction::<u8, 0>(track(&mut calls, p)); intrinsics::prefetch_read_instruction::<u8, 3>(track(&mut calls, p));
        intrinsics::prefetch_write_instruction::<u8, 0>(track(&mut calls, p)); intrinsics::prefetch_write_instruction::<u8, 3>(track(&mut calls, p));
        intrinsics::prefetch_read_data::<u8, -1>(track(&mut calls, p)); intrinsics::prefetch_write_data::<u8, 4>(track(&mut calls, p));
        hint::prefetch_read(track(&mut calls, p), Locality::L1); hint::prefetch_read(track(&mut calls, p), Locality::L2);
        hint::prefetch_read(track(&mut calls, p), Locality::L3); hint::prefetch_read_non_temporal(track(&mut calls, p), Locality::L1);
        hint::prefetch_write(track(&mut calls, p).cast_mut(), Locality::L1); hint::prefetch_write_non_temporal(track(&mut calls, p), Locality::L2);
        hint::prefetch_read_instruction(track(&mut calls, p), Locality::L3);
    }
    assert_eq!(calls, ptrs.len() * 21);
    assert_eq!(data.iter().copied().map(u64::from).sum::<u64>(), 19 * 128);
}
"#);
    let mut targets = vec![host_triple()];
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && rosetta_target() {
        targets.push("x86_64-apple-darwin".into());
    }
    for target in targets {
        for opt in ["0", "2"] {
            let bin = dir.exe(&format!("run-{target}-O{opt}"));
            run_ok(forge_rustc(&plugin).env("RUSTC_BOOTSTRAP", "1").args(["--edition=2021", "--target", &target, &format!("-Copt-level={opt}")]).arg(&run_src).arg("-o").arg(&bin), opt);
            run_ok(&mut Command::new(&bin), opt);
        }
    }
}

#[test]
fn mixed_profile_lto_preserves_hot_o3_dep_under_oz_root() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("mixed-profile-lto");
    let lib = dir.write("hot_dep.rs", r#"
#[inline(never)] #[unsafe(no_mangle)] pub extern "C" fn mixed_lto_hot_kernel(xs: *const u32, n: usize, d: u64) -> u64 {
    let (mut sum, mut i) = (0u32, 0);
    while i < n { sum = sum.wrapping_add(unsafe { *xs.add(i) }.wrapping_mul(3).wrapping_add(1)); i += 1; }
    (sum as u64).wrapping_add(d / 7)
}
#[inline(never)] #[unsafe(no_mangle)] pub extern "C" fn mixed_lto_hot_unroll(mut x: u64) -> u64 {
    for i in 0u64..8 { x = x.wrapping_mul(6364136223846793005).wrapping_add(i ^ 1); } x
}
"#);
    let bin = dir.write("main.rs", r#"
#[inline(never)] #[unsafe(no_mangle)] pub extern "C" fn mixed_lto_root_cold(xs: *const u32, n: usize, d: u64) -> u64 {
    let (mut sum, mut i) = (0u32, 0);
    while i < n { sum = sum.wrapping_add(unsafe { *xs.add(i) }.wrapping_mul(3).wrapping_add(1)); i += 1; }
    (sum as u64).wrapping_add(d / 7)
}
fn main() {
    let data: Vec<u32> = (0u32..64).collect(); let d = std::hint::black_box(1_000_003u64);
    let hot = hot_dep::mixed_lto_hot_kernel(std::hint::black_box(data.as_ptr()), std::hint::black_box(data.len()), d);
    let cold = mixed_lto_root_cold(std::hint::black_box(data.as_ptr()), std::hint::black_box(data.len()), d);
    assert_eq!(hot, cold);
    println!("{hot} {}", hot_dep::mixed_lto_hot_unroll(std::hint::black_box(42)));
}
"#);
    let build_run = |tag: &str, dep_opt: &str, root_opt: &str| {
        let out = dir.join(tag);
        std::fs::create_dir_all(&out).unwrap();
        run_ok(
            forge_rustc(&plugin)
                .args(["--edition=2024", "--crate-type=rlib", "--crate-name=hot_dep", "-Ccodegen-units=1", "-Clinker-plugin-lto", &format!("-Copt-level={dep_opt}"), "--out-dir"])
                .arg(&out).arg(&lib).env("FORGE_LTO", "1"),
            tag,
        );
        assert!(out.join("libhot_dep.forge-lto").is_file());
        let exe = out.join(if cfg!(windows) { "app.exe" } else { "app" });
        let res = run_ok(
            forge_rustc(&plugin)
                .args(["--edition=2024", "--crate-type=bin", "--crate-name=app", "-Ccodegen-units=1", "-Clto=fat", &format!("-Copt-level={root_opt}")])
                .arg("--extern").arg(format!("hot_dep={}", out.join("libhot_dep.rlib").display()))
                .arg("-L").arg(format!("dependency={}", out.display()))
                .arg("-o").arg(&exe).arg(&bin)
                .env("FORGE_LTO", "1").env("FORGE_TIME", "1").env("FORGE_PRINT_AFTER", "layout").env("FORGE_PRINT_FUNC", "mixed_lto_"),
            tag,
        );
        let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
        assert!(stderr.contains("whole program of 2 crates"), "{stderr}");
        (stderr, run_stdout(&exe, &[], &[]).trim().to_string())
    };

    let (mixed_err, mixed_out) = build_run("mixed", "3", "z");
    let (hk, hu, rc) = (extract_ir_func(&mixed_err, "mixed_lto_hot_kernel"), extract_ir_func(&mixed_err, "mixed_lto_hot_unroll"), extract_ir_func(&mixed_err, "mixed_lto_root_cold"));
    assert!(!hk.contains("opt_size") && !hk.contains("opt_cap") && hk.contains("v128") && !hk.contains("udiv"), "{hk}");
    assert!(!hu.contains("opt_size") && !hu.contains("opt_cap") && !hu.contains("brif "), "{hu}");
    assert!(rc.contains("opt_size z") && rc.contains("opt_cap 2") && rc.contains("udiv") && !rc.contains("v128"), "{rc}");

    let (pure_err, pure_out) = build_run("pure", "z", "z");
    assert_eq!(mixed_out, pure_out);
    assert!(!extract_ir_func(&pure_err, "mixed_lto_hot_kernel").contains("v128"));
    assert!(extract_ir_func(&pure_err, "mixed_lto_hot_unroll").contains("brif "));
    let prc = extract_ir_func(&pure_err, "mixed_lto_root_cold");
    assert!(!prc.contains("v128") && !prc.contains("opt_cap"));
}

#[test]
fn whole_program_cache_verify_compiles_over_the_stored_object() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("wp-verify");
    let store = dir.join("store");
    std::fs::create_dir_all(&store).unwrap();
    dir.write("dep.rs", "#[inline(never)] pub fn seed(x: u64) -> u64 { x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (x >> 7) }\n");
    let mut app = String::new();
    for i in 0..600u32 {
        app += &format!(
            "#[inline(never)] fn f{i}(x: u64) -> u64 {{ let mut y = x ^ {i}; for k in 0..(x & 7) {{ y = y.rotate_left(k as u32 + {}).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y >> {}); if y & {} != 0 {{ y = y.wrapping_add({i}) }} else {{ y ^= x << 3 }} }} y.wrapping_sub(x.count_ones() as u64) }}\n",
            i % 13, i % 29 + 1, 1u64 << (i % 17),
        );
    }
    let table: Vec<String> = (0..600).map(|i| format!("f{i}")).collect();
    app += &format!("static TABLE: [fn(u64) -> u64; 600] = [{}];\nfn main() {{ let mut acc = dep::seed(std::hint::black_box(3)); for f in std::hint::black_box(&TABLE) {{ acc = f(acc); }} println!(\"whole-program-verify {{acc}}\"); }}\n", table.join(", "));
    dir.write("app.rs", &app);
    build_whole_program(&plugin, dir.path(), "dep", false, &[]);

    let build = |mode: Option<&str>| {
        let mut cmd = whole_program_rustc(&plugin, dir.path(), "app", true, &["--extern", "dep"]);
        cmd.env("__FORGE_LTO_CACHE", &store).env("__FORGE_LTO_CACHE_ID", "wp-verify-v1");
        if let Some(m) = mode { cmd.env("FORGE_CGU_CACHE", m); }
        let _ = std::fs::remove_file(dir.exe("app"));
        let out = cmd.output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned(), std::fs::read(dir.exe("app")).unwrap_or_default())
    };
    let files = |ext: &str| {
        let (mut found, mut dirs) = (Vec::new(), vec![store.clone()]);
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() { dirs.push(p); } else if p.extension().is_some_and(|x| x == ext) { found.push(p); }
            }
        }
        found
    };

    let (ok, cold, exe) = build(None);
    assert!(ok && !cold.contains("from the store"), "{cold}");
    let expected = run_stdout(&dir.exe("app"), &[], &[]);
    assert!(expected.starts_with("whole-program-verify "));
    let objects = files("o");
    assert_eq!(objects.len(), 1);
    let object = &objects[0];
    let snapshots: Vec<PathBuf> = ["early", "bodies", "codegen"].iter().flat_map(|e| files(e)).collect();
    assert_eq!(snapshots.len(), 3);
    assert!(build(None).1.contains("whole program from the store"));

    let (ok, ver, ver_exe) = build(Some("verify"));
    assert!(ok && !ver.contains("from the store") && ver.contains("whole-program cache early ") && ver_exe == exe && object.exists());

    // Corrupt stored object with valid blake3 checksum -> verify fails and purges object + snapshots.
    let mut bytes = std::fs::read(object).unwrap();
    bytes.truncate(bytes.len() - 32);
    let at = bytes.windows(21).position(|w| w == b"whole-program-verify ").unwrap();
    bytes[at] = b'W';
    bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
    std::fs::write(object, &bytes).unwrap();
    let (ok, mismatch, _) = build(Some("verify"));
    assert!(!ok && mismatch.contains("FORGE_CGU_CACHE=verify mismatch") && !object.exists() && snapshots.iter().all(|p| !p.exists()));

    let (ok, _, rebuilt_exe) = build(Some("verify"));
    assert!(ok && rebuilt_exe == exe && run_stdout(&dir.exe("app"), &[], &[]) == expected && object.exists());
    let (ok, warm, warm_exe) = build(None);
    assert!(ok && warm.contains("whole program from the store") && warm_exe == exe);
}

/// Whole-program merging of clashing `extern "C"` vs `extern "C-unwind"` and `-> !` vs returning declarations.
#[test]
fn clashing_c_unwind_and_noreturn_declarations() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("clashing-decl");
    let native = native_object(dir.path(), r#"
#include <stdlib.h>
void native_call(void (*cb)(void *), void *arg) { cb(arg); __asm__ volatile(""); }
void add_or_exit(int *p, int code) { if (code) exit(code); *p += 41; }
"#);

    // 1. C vs C-unwind keeps landing pads and runs Drop.
    dir.write("quiet.rs", r#"
unsafe extern "C" { fn native_call(cb: extern "C" fn(*mut u8), arg: *mut u8); fn rust_call(fail: bool); }
extern "C" fn bump(p: *mut u8) { unsafe { *p += 1 } }
#[inline(never)] pub fn quiet(mut n: u8) -> u8 { unsafe { native_call(bump, &mut n); rust_call(n == 0); } n }
"#);
    dir.write("loud.rs", r#"
use std::sync::atomic::{AtomicU32, Ordering};
pub static DROPS: AtomicU32 = AtomicU32::new(0);
struct Guard;
impl Drop for Guard { fn drop(&mut self) { DROPS.fetch_add(1, Ordering::Relaxed); } }
unsafe extern "C-unwind" { fn native_call(cb: extern "C-unwind" fn(*mut u8), arg: *mut u8); }
extern "C-unwind" fn throw(p: *mut u8) { rust_call(unsafe { *p } != 0) }
#[unsafe(no_mangle)] #[inline(never)] pub extern "C-unwind" fn rust_call(fail: bool) { if fail { std::panic::resume_unwind(Box::new(7u32)) } }
#[inline(never)] pub fn through_native(mut f: u8) -> bool { std::panic::catch_unwind(move || { let _g = Guard; unsafe { native_call(throw, &mut f) } }).is_err() }
#[inline(never)] pub fn through_rust(f: bool) -> bool { std::panic::catch_unwind(move || { let _g = Guard; rust_call(f) }).is_err() }
"#);
    let main_u = r#"
fn main() {
    use std::hint::black_box;
    let q = quiet::quiet(black_box(4));
    let c = match std::env::args().nth(1).as_deref() {
        Some("native") => (loud::through_native(black_box(0)), loud::through_native(black_box(1))),
        _ => (loud::through_rust(black_box(false)), loud::through_rust(black_box(true))),
    };
    println!("{q} {c:?} {:?}", loud::DROPS);
}
"#;
    for (prog, dep) in [("quiet", Some("loud")), ("loud", Some("quiet")), ("both", None)] {
        let mods: String = ["loud", "quiet"].iter().filter(|&&m| dep != Some(m)).map(|m| format!("mod {m};\n")).collect();
        let exe = format!("u_{prog}");
        dir.write(&format!("{exe}.rs"), &(mods + main_u));
        let mut args = vec!["-Cpanic=unwind", native.as_str()];
        if let Some(d) = dep { build_whole_program(&plugin, dir.path(), d, false, &["-Cpanic=unwind"]); args.extend(["--extern", d]); }
        let err = build_whole_program(&plugin, dir.path(), &exe, true, &args);
        assert!(dep.is_none() || err.contains("whole program of 2 crates"), "{err}");
        for through in ["native", "rust"] {
            assert_eq!(run_stdout(&dir.exe(&exe), &[through], &[]).trim(), "5 (false, true) 2", "{prog} {through}");
        }
    }

    // 2. Clashing `-> !` vs returning keeps side effects of returning calls.
    dir.write("stops.rs", r#"
unsafe extern "C" { fn add_or_exit(p: *mut i32, code: i32) -> !; }
#[inline(never)] pub fn stop(code: i32) -> ! { let mut u = 0; unsafe { add_or_exit(&mut u, code) } }
"#);
    dir.write("adds.rs", r#"
unsafe extern "C" { fn add_or_exit(p: *mut i32, code: i32); }
#[inline(never)] fn relay(p: &mut i32) { unsafe { add_or_exit(p, std::hint::black_box(0)) } }
#[inline(never)] pub fn add(n: i32) -> i32 { let mut s = n; relay(&mut s); s }
"#);
    let main_n = "fn main() { println!(\"{}\", adds::add(std::hint::black_box(1))); stops::stop(std::hint::black_box(3)) }\n";
    for (prog, dep) in [("adds", Some("stops")), ("stops", Some("adds")), ("both", None)] {
        let mods: String = ["stops", "adds"].iter().filter(|&&m| dep != Some(m)).map(|m| format!("mod {m};\n")).collect();
        let exe = format!("n_{prog}");
        dir.write(&format!("{exe}.rs"), &(mods + main_n));
        let mut args = vec!["-Cpanic=abort", native.as_str()];
        if let Some(d) = dep { build_whole_program(&plugin, dir.path(), d, false, &["-Cpanic=abort"]); args.extend(["--extern", d]); }
        build_whole_program(&plugin, dir.path(), &exe, true, &args);
        let run = Command::new(dir.exe(&exe)).output().unwrap();
        assert_eq!((String::from_utf8_lossy(&run.stdout).trim(), run.status.code()), ("42", Some(3)), "{prog}");
    }
}

#[test]
fn identical_functions_keep_their_names_in_backtraces_at_opt_level_1() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("identical-fns");
    dir.write("dep.rs", "#[inline(never)] pub fn sum(n: u64) -> u64 { (0..std::hint::black_box(n)).fold(0, |s, i| s.wrapping_mul(31).wrapping_add(i)) }\n");
    let prog = "use std::{backtrace::Backtrace, hint::black_box};\n#[inline(never)]\nfn first() {\n    let t = Backtrace::force_capture();\n    println!(\"{t}\"); black_box(&t);\n}\n#[inline(never)]\nfn second() {\n    let t = Backtrace::force_capture();\n    println!(\"{t}\"); black_box(&t);\n}\nfn main() {\n    first(); second(); black_box(());\n";
    dir.write("single.rs", &format!("{prog}    println!(\"same: {{}}\", black_box(first as fn()) == black_box(second as fn()));\n}}\n"));
    dir.write("linked.rs", &format!("{prog}    black_box(dep::sum(9));\n}}\n"));

    let mut debug = vec!["-Cdebuginfo=line-tables-only"];
    if cfg!(target_os = "macos") { debug.push("-Csplit-debuginfo=packed"); }
    let frames = |exe: &Path| {
        let out = run_stdout(exe, &[], &[]);
        let lines: Vec<&str> = out.lines().collect();
        let found: Vec<_> = lines.windows(2).filter_map(|w| {
            let n = w[0].rsplit([':', ' ']).next().filter(|n| ["first", "second"].contains(n))?;
            Some((n.to_owned(), w[1].rsplit(".rs:").next()?.split(':').next()?.to_owned()))
        }).collect();
        (found, out)
    };
    let mk = |v: [(&str, &str); 2]| v.map(|(a, b)| (a.to_owned(), b.to_owned())).to_vec();
    let (distinct, folded) = (mk([("first", "4"), ("second", "9")]), mk([("first", "4"), ("first", "4")]));

    for (lvl, folds) in [("0", false), ("1", false), ("2", true), ("3", true), ("s", true), ("z", true)] {
        let exe = dir.exe(&format!("s-{lvl}"));
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "--crate-name=single", &format!("-Copt-level={lvl}")]).args(&debug).arg(dir.join("single.rs")).arg("-o").arg(&exe), lvl);
        let (found, out) = frames(&exe);
        assert_eq!(&found, if folds { &folded } else { &distinct }, "O{lvl}:\n{out}");
        assert!(out.contains(&format!("same: {folds}")), "O{lvl}:\n{out}");
    }
    for (root, dep, folds) in [("1", "1", false), ("1", "3", false), ("2", "3", true), ("3", "3", true)] {
        build_whole_program(&plugin, dir.path(), "dep", false, &[&format!("-Copt-level={dep}")]);
        let lvl = format!("-Copt-level={root}");
        let mut args = vec![lvl.as_str(), "--extern", "dep"];
        args.extend(&debug);
        assert!(build_whole_program(&plugin, dir.path(), "linked", true, &args).contains("whole program of "));
        let (found, out) = frames(&dir.exe("linked"));
        assert_eq!(&found, if folds { &folded } else { &distinct }, "LTO {root}/{dep}:\n{out}");
    }
}

#[cfg(unix)]
#[test]
fn pgo_cold_fragments_belong_to_one_live_function() {
    use forge_ir::cold_fragment_name;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("pgo-cold-frags");
    dir.write("fragdep.rs", r#"
use std::hint::black_box;
pub struct Guard(pub u64);
impl Drop for Guard { #[inline(never)] fn drop(&mut self) { black_box(self.0); } }
macro_rules! cold_code { ($x:expr, $k:expr) => {{
    let x: u64 = $x;
    let mut v = x.wrapping_mul(0x9e37_79b9).wrapping_add(17);
    v ^= v >> 7; v = v.wrapping_mul(0xbf58_476d) ^ (v >> 13);
    v = v.wrapping_add(x.rotate_left(9)).wrapping_mul(0x94d0_49bb) ^ (v >> 11);
    v = v.wrapping_add(black_box(v));
    if v & 4 == 0 { panic!("cold {v}"); }
    v.wrapping_add($k)
}}; }
#[inline(never)] pub fn generic<T: Copy + Into<u64>>(t: T, fail: bool) -> u64 { let x = t.into(); if fail { return cold_code!(x, 3); } black_box(x).wrapping_mul(31) }
#[inline(never)] pub fn lone<T: Copy + Into<u64>>(t: T, fail: bool) -> u64 { let x = t.into(); let _g = Guard(x); if fail { return cold_code!(x, 12345) ^ 5; } black_box(x).rotate_left(5) }
#[inline(never)] pub fn single<T: Copy + Into<u64>>(t: T, fail: bool) -> u64 { let x = t.into(); if fail { return cold_code!(x, 21).rotate_left(3); } black_box(x).wrapping_add(8) }
#[inline(always)] pub fn inlined(x: u64, fail: bool) -> u64 { if fail { return cold_code!(x ^ 77, 7) | 1; } black_box(x).wrapping_sub(3) }
"#);
    dir.write("fragmain.rs", r#"
use fragdep::{generic, inlined, lone, single};
use std::hint::black_box;
#[inline(never)] fn outer_a(x: u64, f: bool) -> u64 { inlined(x, f) + 1 }
#[inline(never)] fn outer_b(x: u64, f: bool) -> u64 { inlined(x, f) ^ 0x55 }
fn main() {
    let fail = std::env::args().len() > 1;
    std::panic::set_hook(Box::new(|_| {}));
    let (mut sum, mut panics) = (0u64, 0);
    let calls: [fn(u64, bool) -> u64; 7] = [|x, f| generic(x as u16, f), |x, f| generic(x as u32, f), generic::<u64>, lone::<u64>, single::<u64>, outer_a, outer_b];
    for i in 0..400u64 { for c in calls { match std::panic::catch_unwind(|| black_box(c)(black_box(i), black_box(fail))) {
        Ok(v) => sum = sum.wrapping_mul(3).wrapping_add(v), Err(_) => panics += 1,
    } } }
    println!("{sum} {panics}");
}
"#);
    let profile = dir.join("profile");
    let build = |tag: &str, lto: bool, env: &str| {
        let out = dir.join(tag);
        std::fs::create_dir_all(&out).unwrap();
        for (src, prog) in [("fragdep", false), ("fragmain", true)] {
            let mut cmd = forge_rustc(&plugin);
            cmd.args(["--edition=2024", "-Copt-level=3", "-Ccodegen-units=1", "-Csave-temps", if prog { "--crate-type=bin" } else { "--crate-type=rlib" }])
                .arg("-L").arg(&out).arg("--out-dir").arg(&out).arg(dir.join(format!("{src}.rs")))
                .env("FORGE_LTO", if lto { "1" } else { "0" }).env("FORGE_TIME", "1").env(env, &profile);
            if prog { cmd.arg("--extern").arg(format!("fragdep={}", out.join("libfragdep.rlib").display())); }
            if lto { cmd.arg(if prog { "-Clto=fat" } else { "-Clinker-plugin-lto" }); }
            let built = run_ok(&mut cmd, &format!("{src}-{tag}"));
            assert!(!lto || !prog || String::from_utf8_lossy(&built.stderr).contains("whole program of 2 crates"));
        }
        out
    };
    let canon = |n: &str| crate::canonical_symbol_name_for_target(n, cfg!(target_os = "macos")).to_string();

    for lto in [true, false] {
        let _ = std::fs::remove_dir_all(&profile);
        let gen_dir = build(&format!("gen-{lto}"), lto, "FORGE_PGO_GEN");
        let hot = run_stdout(&gen_dir.join("fragmain"), &[], &[]).trim().to_string();
        assert!(hot.ends_with(" 0"), "{hot}");
        let used = build(&format!("use-{lto}"), lto, "FORGE_PGO_USE");
        assert_eq!(run_stdout(&used.join("fragmain"), &[], &[]).trim(), hot);
        let cold = run_stdout(&gen_dir.join("fragmain"), &["fail"], &[]).trim().to_string();
        assert!(!cold.ends_with(" 0") && run_stdout(&used.join("fragmain"), &["fail"], &[]).trim() == cold);

        let nm = run_ok(Command::new("nm").arg("-P").arg(used.join("fragmain")), "nm");
        let linked: Vec<String> = String::from_utf8_lossy(&nm.stdout).lines().filter_map(|l| l.split_whitespace().next()).map(canon).collect();
        let frags: Vec<_> = linked.iter().filter_map(|n| cold_fragment_name(n).map(|(p, _)| (n, p))).collect();
        assert!(frags.iter().all(|(_, p)| linked.iter().any(|n| n == p)), "lto={lto}: orphan cold frag");
        for own in if lto { &["6single", "4lone"][..] } else { &["6single"] } {
            assert!(frags.iter().any(|(n, _)| n.contains(own)), "lto={lto}: missing {own}");
        }
        for shared in ["7generic", "7outer_"] {
            assert!(linked.iter().any(|n| n.contains(shared) && n.contains(".forge_cold.")), "lto={lto}: {shared}");
        }
        for p in std::fs::read_dir(&used).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "o")) {
            let bytes = std::fs::read(&p).unwrap();
            let Ok(obj) = object::File::parse(&*bytes) else { continue };
            let fns: Vec<_> = obj.symbols()
                .filter(|s| !matches!(s.kind(), object::SymbolKind::Section | object::SymbolKind::File))
                .filter_map(|s| {
                    let sec = obj.section_by_index(s.section_index()?).ok()?;
                    sec.name().ok()?.contains("text").then(|| (canon(s.name().unwrap()), sec.index(), s.address()))
                }).collect();
            for from in obj.sections().filter(|s| s.name().is_ok_and(|n| n.contains("text"))) {
                for (at, r) in from.relocations() {
                    let object::RelocationTarget::Symbol(t) = r.target() else { continue };
                    let tname = canon(obj.symbol_by_index(t).unwrap().name().unwrap_or(""));
                    let Some((parent, _)) = cold_fragment_name(&tname) else { continue };
                    let src = fns.iter().filter(|f| f.1 == from.index() && f.2 <= at + from.address()).max_by_key(|f| f.2).unwrap();
                    assert_eq!(src.0, parent, "lto={lto}: {tname} entered from {}", src.0);
                }
            }
        }
    }
}

#[test]
fn fractional_power_of_two_remainder_vectorizes_and_matches_fmod() {
    use object::{Object, ObjectSymbol};
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("frac-pow2-rem");

    let check_vec = |target: Option<&str>, feat: Option<&str>, ty: &str, rhs: &str, want_lib: bool, needle: &str, llvm_only: bool| {
        let src = dir.write("phase.rs", &format!("#![no_std]\n#[unsafe(no_mangle)] pub unsafe extern \"C\" fn phase(s: *const {ty}, d: *mut {ty}, n: usize, _div: {ty}) {{ for i in 0..n {{ unsafe {{ d.add(i).write(s.add(i).read() % {rhs}); }} }} }}\n"));
        let obj = dir.join("phase.o");
        let mut cmd = forge_rustc(&plugin);
        cmd.args(["--edition=2024", "--crate-type=lib", "--emit=obj", "-Copt-level=3", "-Cpanic=abort"]).env("FORGE_NO_LLVM_FALLBACK", "1");
        if let Some(t) = target { cmd.args(["--target", t]); }
        if let Some(f) = feat { cmd.arg(format!("-Ctarget-feature={f}")); }
        run_ok(cmd.arg(&src).arg("-o").arg(&obj), &format!("{ty}%{rhs}"));
        let bytes = std::fs::read(&obj).unwrap();
        let has_lib = object::File::parse(bytes.as_slice()).unwrap().symbols()
            .any(|s| s.is_undefined() && s.name().is_ok_and(|n| matches!(n, "fmodf" | "fmod" | "_fmodf" | "_fmod")));
        assert_eq!(has_lib, want_lib, "{target:?} {feat:?} {ty} % {rhs}");
        if !want_lib
            && let Some(tool) = find_objdump()
            && (!llvm_only || tool.file_name().is_some_and(|n| n.to_string_lossy().starts_with("llvm-objdump")))
            && let Some(asm) = disasm(&obj, &[])
        {
            assert!(asm.lines().any(|l| needle.split('|').all(|p| l.contains(p))), "expected {needle}:\n{asm}");
        }
    };

    if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        for (feat, ty, rhs, lib) in [
            ("+avx2", "f32", "0.25", false), ("+avx2", "f64", "-0.000030517578125", false),
            ("-avx2", "f32", "0.25", true), ("+avx2", "f32", "0.3", true),
            ("+avx2", "f32", "0.0000152587890625", true), ("+avx2", "f32", "_div", true),
        ] {
            check_vec(None, Some(feat), ty, rhs, lib, if ty == "f32" { "vroundps" } else { "vroundpd" }, false);
        }
    }
    let a64 = if cfg!(target_os = "macos") { "aarch64-apple-darwin" } else { "aarch64-unknown-linux-gnu" };
    if has_target_core(a64) {
        for (ty, rhs, lib) in [("f32", "0.25", false), ("f64", "-0.000030517578125", false), ("f32", "0.3", true), ("f32", "0.0000152587890625", true), ("f32", "_div", true)] {
            check_vec(Some(a64), None, ty, rhs, lib, if ty == "f32" { "frintz|.4s" } else { "frintz|.2d" }, true);
        }
    }
    if cfg!(target_arch = "aarch64") {
        let src = dir.write("rem.rs", r#"
use std::hint::black_box;
unsafe extern "C" { fn fmodf(x: f32, y: f32) -> f32; fn fmod(x: f64, y: f64) -> f64; }
macro_rules! mk_rem { ($n:ident, $ty:ty, $d:expr) => { #[inline(never)] fn $n(s: &[$ty], o: &mut [$ty]) { for (a, &b) in o.iter_mut().zip(s) { *a = b % $d; } } }; }
mk_rem!(r32a, f32, 0.25f32); mk_rem!(r32b, f32, -0.000030517578125f32);
mk_rem!(r64a, f64, 0.25f64); mk_rem!(r64b, f64, -0.000030517578125f64);
macro_rules! check { ($ty:ty, $fmod:ident, $qnan_bit:expr, $bnd:expr, $sub:expr, $sub_max:expr, $nans:expr, $d:expr, $f:ident) => {{
    let d: $ty = $d; let da = d.abs(); let b: $ty = $bnd;
    let mut xs = vec![0.0, -0.0, <$ty>::from_bits(1), -<$ty>::from_bits(1), <$ty>::from_bits($sub), -<$ty>::from_bits($sub),
        <$ty>::from_bits($sub_max), -<$ty>::from_bits($sub_max), da*0.5, -da*0.5, da.next_down(), -da.next_down(), da, -da,
        da.next_up(), -da.next_up(), 1.375, -1.375, b.next_down(), -b.next_down(), b, -b, b.next_up(), -b.next_up(),
        <$ty>::MAX, -<$ty>::MAX, <$ty>::INFINITY, <$ty>::NEG_INFINITY];
    xs.extend($nans.map(<$ty>::from_bits));
    let mut out = vec![0.0 as $ty; xs.len()];
    black_box($f as fn(&[$ty], &mut [$ty]))(black_box(&xs), black_box(&mut out));
    let verify = |x: $ty, got: $ty| {
        let want = unsafe { $fmod(black_box(x), black_box(d)) };
        if want.is_nan() { assert!(got.is_nan() && got.to_bits() & $qnan_bit != 0); } else { assert_eq!(got.to_bits(), want.to_bits()); }
    };
    for (&x, &g) in xs.iter().zip(&out) { verify(x, g); }
    for &x in &xs { let mut o = [0.0 as $ty; 1]; black_box($f as fn(&[$ty], &mut [$ty]))(black_box(&[x]), black_box(&mut o)); verify(x, o[0]); }
}}; }
fn main() {
    check!(f32, fmodf, 0x0040_0000u32, f32::from_bits((127+21)<<23), 0x0040_0000, 0x007f_ffff, [0x7fc0_0001, 0xffc0_0042, 0x7f80_0001], 0.25, r32a);
    check!(f32, fmodf, 0x0040_0000u32, f32::from_bits((127+8)<<23), 0x0040_0000, 0x007f_ffff, [0x7fc0_0001, 0xffc0_0042, 0x7f80_0001], -0.000030517578125, r32b);
    check!(f64, fmod, 0x0008_0000_0000_0000u64, f64::from_bits((1023+50)<<52), 0x0008_0000_0000_0000, 0x000f_ffff_ffff_ffff, [0x7ff8_0000_0000_0001, 0xfff8_0000_0000_0042, 0x7ff0_0000_0000_0001], 0.25, r64a);
    check!(f64, fmod, 0x0008_0000_0000_0000u64, f64::from_bits((1023+37)<<52), 0x0008_0000_0000_0000, 0x000f_ffff_ffff_ffff, [0x7ff8_0000_0000_0001, 0xfff8_0000_0000_0042, 0x7ff0_0000_0000_0001], -0.000030517578125, r64b);
}
"#);
        let bin = dir.exe("rem");
        run_ok(forge_rustc(&plugin).args(["--edition=2024", "--crate-type=bin", "-Copt-level=3"]).env("FORGE_NO_LLVM_FALLBACK", "1").arg(&src).arg("-o").arg(&bin), "rem");
        run_ok(&mut Command::new(&bin), "run rem");
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn x86_avx512_compress_store_uses_native_dword_op() {
    let Some(plugin) = plugin() else { return };
    if find_objdump().is_none() { return; }
    let src = workspace_root().join("tests/interop/avx512_compress_store.rs");
    let dir = ScratchDir::new("x86-avx512-compress-store");
    for fallback in [false, true] {
        let bin = dir.exe(if fallback { "fallback" } else { "native" });
        run_ok(
            forge_rustc(&plugin)
                .args(["--edition=2024", "-Copt-level=3", "-Cpanic=abort", "-Ctarget-feature=+popcnt"])
                .arg(&src).arg("-o").arg(&bin)
                .env("FORGE_NO_LLVM_FALLBACK", "1").env("FORGE_NO_V512", if fallback { "1" } else { "0" }),
            "compress_store",
        );
        let asm = disasm(&bin, &[]).unwrap();
        let body = asm.split_once("<compress_block>:").unwrap().1.split("\n\n").next().unwrap();
        assert_eq!(body.contains("vpcompressd"), !fallback, "{body}");
        if !fallback {
            let pos = asm.split_once("<compress_positive>:").unwrap().1.split("\n\n").next().unwrap();
            assert!(pos.contains("vpcompressd") && pos.contains("popcnt") && pos.matches("kmovw").count() == 1 && !pos.contains("movzx"), "{pos}");
        }
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("popcnt") {
            run_ok(&mut Command::new(&bin), "run compress_store");
        }
    }
}

#[test]
fn nonzero_guarded_read_and_option_equality() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("nonzero-opt");
    let guarded = dir.write("guarded.rs", r#"
use std::{hint::black_box as bb, num::NonZeroU32};
#[derive(Clone, Copy, PartialEq)] struct Handle(NonZeroU32);
#[inline(never)] fn looped(opts: &[Option<Handle>; 4], raw: &u32) -> u32 {
    let mut n = 0u32;
    for &opt in opts {
        if let Some(o) = opt {
            let p = unsafe { *(raw as *const u32 as *const Handle) };
            if o == p { n = n.wrapping_mul(3).wrapping_add(1); continue; }
        }
        n = n.wrapping_mul(5).wrapping_add(2);
    }
    n
}
fn main() {
    let h = |x| NonZeroU32::new(x).map(Handle);
    println!("{}\n{}", looped(bb(&[None; 4]), bb(&0)), looped(bb(&[None, h(4), None, h(9)]), bb(&4)));
}
"#);
    for level in ["0", "1", "2", "3"] {
        let exe = dir.exe(&format!("g-{level}"));
        run_ok(forge_rustc(&plugin).env("FORGE_NO_LLVM_FALLBACK", "1").args(["--edition=2024", &format!("-Copt-level={level}"), "-o"]).arg(&exe).arg(&guarded), level);
        assert_eq!(run_stdout(&exe, &[], &[]).lines().collect::<Vec<_>>(), ["312", "187"], "O{level}");
    }

    let opt_eq = dir.write("eq.rs", r#"
use std::num::NonZeroU32;
#[derive(Clone, Copy, PartialEq)] pub struct Handle(NonZeroU32);
#[unsafe(no_mangle)] pub fn option_equality(opt: Option<Handle>, p: Handle, f: fn(u32) -> u32) -> u32 { if opt == Some(p) { f(1) } else { f(2) } }
"#);
    for level in ["2", "3"] {
        let out = run_ok(
            forge_rustc(&plugin)
                .env("FORGE_NO_LLVM_FALLBACK", "1").env("FORGE_PRINT_AFTER", "layout").env("FORGE_PRINT_FUNC", "option_equality")
                .args(["--edition=2024", "--crate-type=lib", &format!("-Copt-level={level}"), "--emit=obj", "-o"])
                .arg(dir.join("eq.o")).arg(&opt_eq),
            level,
        );
        let ir = extract_ir_func(&String::from_utf8_lossy(&out.stderr), "option_equality");
        assert_eq!((ir.matches("brif ").count(), ir.matches("icmp ").count()), (1, 1), "O{level}: {ir}");
    }
}

#[test]
fn a_copy_between_cells_does_not_inherit_noalias_from_a_merge() {
    let Some(plugin) = plugin() else { return };
    let dir = ScratchDir::new("merged-copy");
    let src = dir.write("probe.rs", r#"
#![forbid(unsafe_code)]
use std::{cell::Cell, hint::black_box as bb};
#[cold] fn copy_a_mut(dst: &mut [u64; 2], src: &mut [u64; 2]) { dst[0] = src[0]; dst[1] = src[1]; }
#[cold] fn copy_b_ref(dst: &[Cell<u64>; 2], src: &[Cell<u64>; 2]) { dst[0].set(src[0].get()); dst[1].set(src[1].get()); }
fn main() {
    let (mut a, mut b) = ([0u64; 2], [5u64, 6]); copy_a_mut(bb(&mut a), bb(&mut b));
    let m = [Cell::new(1u64), Cell::new(2), Cell::new(3)];
    copy_b_ref(bb(m[1..].try_into().unwrap()), bb(m[..2].try_into().unwrap()));
    println!("{a:?} {:?}", m.map(Cell::into_inner));
}
"#);
    for level in ["0", "1", "2", "3", "s"] {
        let exe = dir.exe(&format!("mc-{level}"));
        run_ok(forge_rustc(&plugin).env("FORGE_NO_LLVM_FALLBACK", "1").args(["--edition=2024", &format!("-Copt-level={level}"), "-o"]).arg(&exe).arg(&src), level);
        assert_eq!(run_stdout(&exe, &[], &[]).trim_end(), "[5, 6] [1, 1, 1]", "O{level}");
    }
}
