//! Rust CGUs for a native Hub link. Only the producer sees rustc's LLVM IR.
//! Keep rustc's object for native links. The companion fingerprints the
//! object, IR and regenerated code. Composition binds each companion to
//! the final, ordered staticlib members.
use super::{Result, cache::write};
use crate::{hash::hex_of, native_objects::forge_cc};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use forge::ir::{self, Linkage, OptSize, c_payload};
use forge_llvm_ir::{Census, ast::Attr, lower::FramePointerPolicy};
use forge_lto::{
    program::{self, Symbols},
    symbols::{canonical_name, globals, used_names},
};
use object::{Object, ObjectSection, ObjectSymbol, read::archive::ArchiveFile};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Constraints {
    triple: String,
    cpu: String,
    features: String,
    frames: String,
    relocation: String,
    code_model: String,
    unwind_tables: bool,
    personality: Option<String>,
}

impl Constraints {
    fn baseline(triple: &str) -> Self {
        Self {
            triple: triple.into(),
            cpu: super::build::RUST_CPU.into(),
            features: if cfg!(target_os = "linux") {
                "+v8a,+outline-atomics"
            } else {
                ""
            }
            .into(),
            frames: "non-leaf".into(),
            relocation: "pic".into(),
            code_model: "small".into(),
            unwind_tables: true,
            personality: None,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Unit {
    member: String,
    object: String,
    fingerprint: String,
    constraints: Constraints,
    ir: String,
}

#[derive(Serialize, Deserialize)]
struct Index {
    archive: PathBuf,
    digest: String,
    entries: BTreeMap<usize, Unit>,
    opaque: Vec<String>,
}

/// Explicit provenance from composition. A file next to some other library
/// cannot give that library a module, even with an identical basename.
#[derive(Serialize)]
pub(crate) struct Artifact {
    pub(crate) archive: PathBuf,
    path: PathBuf,
    pub(crate) digest: String,
}

fn lower(text: &str) -> Result<(Constraints, ir::Module)> {
    let source = forge_llvm_ir::parse_module(text)?;
    if !source.module_asm.is_empty() || Census::analyze(&source).fallback_constructs.contains_key("inline_asm") {
        return Err("inline assembly".into());
    }
    if !source.comdats.is_empty() || !source.aliases.is_empty() || !source.linker_options.is_empty() {
        return Err("COMDAT, alias or linker option".into());
    }
    let triple = source.target_triple.ok_or("missing Rust target")?;
    let baseline = Constraints::baseline(triple);
    let host = if cfg!(target_os = "macos") {
        triple.starts_with("arm64-apple-macosx")
    } else {
        triple == crate::wrapper::HOST_TARGET
    };
    if !host {
        return Err(format!("incompatible Rust target {triple}").into());
    }
    let flag = |name| source.module_flag(name).and_then(|f| f.int_value());
    if flag("PIC Level") != Some(2) || flag("Code Model") != Some(1) || flag("uwtable") != Some(2) {
        return Err("incompatible Rust relocation, code model or unwind tables".into());
    }
    for f in source.functions.iter().filter(|f| !f.is_declaration) {
        if f.personality.is_some() || f.section.is_some() || f.comdat.is_some() {
            return Err("Rust personality, section or COMDAT".into());
        }
        let groups = f.attr_groups.iter().filter_map(|i| source.attr_groups.get(i)).flatten();
        let attr = |key| {
            f.fn_attrs.iter().chain(groups.clone()).find_map(|a| match a {
                Attr::KeyValue(k, v) if *k == key => Some(*v),
                _ => None,
            })
        };
        if attr("target-cpu") != Some(&baseline.cpu) || attr("target-features").unwrap_or("") != baseline.features {
            return Err("incompatible Rust CPU or target features".into());
        }
        if attr("frame-pointer") != Some(&baseline.frames) {
            return Err("incompatible Rust frame-pointer policy".into());
        }
    }
    let lowered = forge_llvm_ir::lower_module(&source, &Default::default())?;
    if lowered.frame_pointers != FramePointerPolicy::NonLeaf || !lowered.unwind_tables || lowered.triple != triple {
        return Err("incompatible Rust frame-pointer policy, unwind tables or target".into());
    }
    Ok((baseline, lowered.module))
}

// A rustc ELF object names its CGU in STT_FILE. Permit exactly that
// marker, never additional source files from a partially linked object.
fn validate_member(module: &ir::Module, bytes: &[u8], member: &str) -> Result<()> {
    let file = validate(module, bytes)?;
    if file.format() == object::BinaryFormat::Elf {
        let mut files = file.symbols().filter(|s| s.kind() == object::SymbolKind::File);
        if let Some(source) = files.next() {
            let name = source.name()?;
            if !name.starts_with("fh1_module_")
                || !member.ends_with(&format!(".{name}.rcgu.o"))
                || files.next().is_some()
            {
                return Err("unexpected Rust source file in archive member".into());
            }
        }
    }
    Ok(())
}

// Restrict the initial path to strong definitions with ordinary visibility.
// Recheck the native symbol table, including undefined references in both
// directions. In particular a deferred object cannot satisfy this check.
fn validate<'a>(module: &ir::Module, bytes: &'a [u8]) -> Result<object::File<'a>> {
    ir::verify::verify_module(module)?;
    let d = &module.decls;
    if d.personality.is_some()
        || d.unwind
        || !d.undefined.is_empty()
        || !d.data_aliases.is_empty()
        || !d.func_aliases.is_empty()
        || d.funcs
            .iter()
            .any(|f| f.group().is_some() || !f.target_features().is_empty())
        || d.datas.iter().any(|v| {
            v.group().is_some()
                || v.section.is_some()
                || v.kind.is_macho_initializer()
                || v.kind == ir::DataKind::ThreadLocal
        })
    {
        return Err("unrepresented Rust section, feature, group, alias or exception handling".into());
    }
    let file = object::File::parse(bytes)?;
    let darwin = cfg!(target_os = "macos");
    let format = if darwin {
        object::BinaryFormat::MachO
    } else {
        object::BinaryFormat::Elf
    };
    if file.kind() != object::ObjectKind::Relocatable
        || file.format() != format
        || file.architecture() != object::Architecture::Aarch64
        || !d.aarch64
        || !file
            .sections()
            .any(|s| s.kind() == object::SectionKind::Text && s.size() != 0 && s.data().is_ok_and(|b| !b.is_empty()))
        || file.comdats().next().is_some()
    {
        return Err("not a real, compatible Rust object".into());
    }
    let symbols = Symbols::read(bytes).ok_or("invalid Rust symbols")?;
    if symbols.constructors || !symbols.sections.is_empty() || !symbols.weak.is_empty() {
        return Err("unrepresented Rust sections or weak symbols".into());
    }
    let mut defs = BTreeSet::new();
    for (name, linkage) in globals(module) {
        if linkage != Linkage::Export
            || program::is_runtime(name)
            || name.starts_with(forge::DEFERRED_SYMBOL_PREFIX)
            || name.starts_with("__rust_")
            || name.starts_with("fa_")
            || name.starts_with("forge_alloc")
            || name.starts_with("__forge_")
            || name.starts_with("rust_")
            || name.starts_with("__rg_")
            || name.starts_with("__rdl_")
            || ir::is_rust_mangled(name) && !name.contains("fh1_module_")
        {
            return Err(format!("runtime or unsupported Rust definition {name}").into());
        }
        defs.insert(name);
    }
    if !d
        .funcs
        .iter()
        .any(|f| f.linkage == Linkage::Export && f.name.starts_with("fh1_"))
        || defs != symbols.strong.iter().map(String::as_str).collect()
    {
        return Err("Rust module and object definitions differ".into());
    }
    let imports = used_names(module, Linkage::Import).collect::<BTreeSet<_>>();
    if imports != symbols.used.iter().map(String::as_str).collect()
        || used_names(module, Linkage::WeakImport).next().is_some()
    {
        return Err("Rust module and object references differ".into());
    }
    for s in file.symbols().filter(|s| s.is_global()) {
        let name = canonical_name(s.name()?, darwin);
        if s.is_weak()
            || (!s.is_undefined() && (s.scope() != object::SymbolScope::Dynamic || !defs.contains(name.as_str())))
        {
            return Err(format!("incompatible Rust visibility for {name}").into());
        }
    }
    Ok(file)
}

// rustc and Forge need not emit identical instructions. Bind the exact
// native member, serialized IR and reproducible Forge output together.
fn fingerprint(object: &str, payload: &[u8], generated: &[u8]) -> String {
    let mut hash = crate::hash::Hasher::derive_key("forge hub rust reproduction v1");
    hash.field(object);
    hash.field(payload);
    hash.field(generated);
    hash.hex()
}

fn compile(member: String, text: &str, native: &[u8]) -> Result<Unit> {
    let (constraints, module) = lower(text)?;
    validate_member(&module, native, &member)?;
    let payload = c_payload::encode_with(
        &module,
        c_payload::SourceLang::Rust,
        3,
        OptSize::None,
        c_payload::Frames::NonLeaf,
        |_| (),
    )?;
    let generated = emit(&constraints, &payload)?;
    validate(&module, &generated)?;
    let object = hex_of(native);
    Ok(Unit {
        member,
        fingerprint: fingerprint(&object, &payload, &generated),
        object,
        constraints,
        ir: STANDARD.encode(payload),
    })
}

fn emit(constraints: &Constraints, payload: &[u8]) -> Result<Vec<u8>> {
    let opts = forge_cc::options(
        constraints.triple.clone(),
        3,
        OptSize::None,
        forge::FramePointers::NonLeaf,
    );
    Ok(forge::compile_module(decode(payload)?, &opts)?)
}

fn decode(payload: &[u8]) -> Result<ir::Module> {
    let parts = c_payload::sidecars(payload)?;
    let [(c_payload::SourceLang::Rust, sidecar)] = &parts[..] else {
        return Err("expected one Rust module".into());
    };
    let (mut module, level, size) = c_payload::read_module_at_level(sidecar)?;
    if level != 3 || size != OptSize::None || c_payload::frames(payload)? != c_payload::Frames::NonLeaf {
        return Err("incompatible Rust codegen options".into());
    }
    // The target is a codegen option, outside wire formats 7 and 9.
    module.decls.aarch64 = true;
    for body in module.bodies.iter_mut().flatten() {
        body.opt_cap = if body.opt_cap == 0 {
            level
        } else {
            body.opt_cap.min(level)
        };
    }
    Ok(module)
}

/// Return false only when the worker failed and the native rlib must
/// stand alone for this build. I/O errors still fail the action.
pub(super) fn capture(rlib: &Path, llvm: &Path, label: &str, required: bool) -> Result<bool> {
    let bytes = fs::read(rlib)?;
    let archive = ArchiveFile::parse(&*bytes)?;
    let members = archive.members().collect::<std::result::Result<Vec<_>, _>>()?;
    let mut objects = members.iter().filter(|m| m.name().ends_with(b".o"));
    let member = objects.next().ok_or("no native Rust CGU")?;
    let name = std::str::from_utf8(member.name())?.to_owned();
    // Only a completed admission check can publish an opaque unit.
    let result = if objects.next().is_some()
        || !name.ends_with(".rcgu.o")
        || Path::new(&name).file_name() != Some(name.as_ref())
    {
        Err("expected one Rust CGU".to_owned())
    } else {
        let text = fs::read_to_string(llvm)?;
        let native = member.data(&*bytes)?.to_vec();
        match forge_cc::hub_codegen(move || compile(name, &text, &native).map_err(|e| e.to_string())) {
            Ok(admission) => admission,
            Err(error) if required => return Err(format!("{label}: required Rust IR capture failed: {error}").into()),
            Err(error) => {
                super::jobs::note(format_args!("hub: {label} stays native: Rust IR capture failed: {error}"));
                return Ok(false);
            }
        }
    };
    fs::write(rlib.with_added_extension("hub-ir"), serde_json::to_vec(&result)?)?;
    Ok(true)
}

pub(super) fn compose(path: &Path, inputs: &[PathBuf]) -> Result<Artifact> {
    let bytes = fs::read(path)?;
    let archive = path.canonicalize()?;
    let mut index = Index {
        archive: archive.clone(),
        digest: hex_of(&bytes),
        entries: BTreeMap::new(),
        opaque: vec![],
    };
    let mut candidates = BTreeMap::new();
    for input in inputs {
        match serde_json::from_slice::<std::result::Result<Unit, String>>(&fs::read(input)?)? {
            Ok(unit) => {
                if candidates.insert(unit.member.clone(), unit).is_some() {
                    return Err("duplicate Rust CGU".into());
                }
            }
            Err(reason) => index.opaque.push(format!("{}: {reason}", input.display())),
        }
    }
    for (position, member) in ArchiveFile::parse(&*bytes)?.members().enumerate() {
        let member = member?;
        let name = std::str::from_utf8(member.name())?;
        if let Some(unit) = candidates.remove(name) {
            if hex_of(member.data(&*bytes)?) != unit.object {
                return Err(format!("Rust CGU changed during composition: {name}").into());
            }
            index.entries.insert(position, unit);
        }
    }
    if !candidates.is_empty() {
        return Err("missing Rust CGU in composed archive".into());
    }
    let path = path.with_added_extension("hub-ir");
    let data = serde_json::to_vec(&index)?;
    write(&path, &data)?;
    Ok(Artifact {
        archive,
        path,
        digest: hex_of(&data),
    })
}

impl Artifact {
    pub(crate) fn load(&self, required: bool) -> Result<BTreeMap<String, Admitted>> {
        let data = fs::read(&self.path)?;
        if hex_of(&data) != self.digest {
            return Err("Rust companion index changed".into());
        }
        let mut index: Index = serde_json::from_slice(&data)?;
        let bytes = fs::read(&self.archive)?;
        if index.archive != self.archive || index.digest != hex_of(&bytes) {
            return Err("stale Rust companion archive identity".into());
        }
        for reason in index.opaque {
            if required {
                return Err(reason.into());
            }
            eprintln!("hub: Rust member stays native: {reason}");
        }
        let mut admitted = BTreeMap::new();
        let mut names = BTreeSet::new();
        for (position, member) in ArchiveFile::parse(&*bytes)?.members().enumerate() {
            let member = member?;
            let name = std::str::from_utf8(member.name())?;
            if !names.insert(name) && (admitted.contains_key(name) || index.entries.contains_key(&position)) {
                return Err(format!("ambiguous Rust member {name}").into());
            }
            let Some(unit) = index.entries.remove(&position) else {
                continue;
            };
            let native = member.data(&*bytes)?;
            if unit.member != name || hex_of(native) != unit.object {
                return Err(format!("stale Rust member {name} at {position}").into());
            }
            if unit.constraints != Constraints::baseline(&unit.constraints.triple) {
                return Err(format!("incompatible Rust options for {name}").into());
            }
            let payload = STANDARD.decode(unit.ir)?;
            let module = decode(&payload)?;
            validate_member(&module, native, name)?;
            // Recompute the fingerprint even on a warm fusion hit.
            let triple = unit.constraints.triple.clone();
            let object = unit.object.clone();
            let actual = forge_cc::hub_codegen(move || {
                emit(&unit.constraints, &payload)
                    .map(|generated| fingerprint(&object, &payload, &generated))
                    .map_err(|e| e.to_string())
            })??;
            if actual != unit.fingerprint {
                return Err(format!("Rust IR does not reproduce {name}").into());
            }
            admitted.insert(
                unit.member,
                Admitted {
                    object: unit.object,
                    triple,
                    module,
                },
            );
        }
        if !index.entries.is_empty() {
            return Err("missing indexed Rust member".into());
        }
        Ok(admitted)
    }
}

pub(crate) struct Admitted {
    pub object: String,
    pub triple: String,
    pub module: ir::Module,
}

#[cfg(all(test, target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::*;
    use crate::private_tmp::PrivateDir;
    use std::process::Command;

    fn unit(value: u32) -> (Unit, Vec<u8>) {
        let triple = if cfg!(target_os = "macos") {
            "arm64-apple-macosx14.0.0"
        } else {
            "aarch64-unknown-linux-gnu"
        };
        let constraints = Constraints::baseline(triple);
        let source =
            format!("func @fh1_score() -> i32 export {{\nblock0:\n  v0 = iconst.i32 {value}\n  return v0\n}}\n");
        let m = ir::parse::parse_module(&source).unwrap();
        let payload = c_payload::encode_with(
            &m,
            c_payload::SourceLang::Rust,
            3,
            OptSize::None,
            c_payload::Frames::NonLeaf,
            |_| (),
        )
        .unwrap();
        let object = emit(&constraints, &payload).unwrap();
        let digest = hex_of(&object);
        (
            Unit {
                member: "libfh1_module_core.rcgu.o".into(),
                fingerprint: fingerprint(&digest, &payload, &object),
                object: digest,
                constraints,
                ir: STANDARD.encode(payload),
            },
            object,
        )
    }

    fn artifact(dir: &Path) -> Artifact {
        fs::create_dir(dir).unwrap();
        let (unit, bytes) = unit(3);
        let member = dir.join(&unit.member);
        let archive = dir.join("same.a");
        fs::write(&member, bytes).unwrap();
        assert!(
            Command::new("ar")
                .arg("rcs")
                .arg(&archive)
                .arg(member)
                .status()
                .unwrap()
                .success()
        );
        let source = dir.join("input");
        fs::write(&source, serde_json::to_vec(&Ok::<_, String>(unit)).unwrap()).unwrap();
        compose(&archive, &[source]).unwrap()
    }

    #[test]
    fn identical_archive_and_member_names_are_scoped_by_path() {
        let dir = PrivateDir::new("rust-index").unwrap();
        let mut a = artifact(&dir.path().join("a"));
        let b = artifact(&dir.path().join("b"));
        assert_eq!(a.load(true).unwrap().len(), 1);
        assert_eq!(b.load(true).unwrap().len(), 1);
        assert_ne!(a.digest, b.digest);
        // Even a byte-identical archive at another path must not inherit IR.
        fs::copy(&a.archive, &b.archive).unwrap();
        a.archive = b.archive;
        assert!(a.load(true).err().unwrap().to_string().contains("archive identity"));
    }

    #[test]
    fn stale_bytes_and_replaced_companions_are_rejected_before_fusion() {
        let dir = PrivateDir::new("rust-index").unwrap();
        let mut a = artifact(&dir.path().join("a"));
        let mut data = fs::read(&a.archive).unwrap();
        let mut index: Index = serde_json::from_slice(&fs::read(&a.path).unwrap()).unwrap();
        let member = ArchiveFile::parse(&*data).unwrap().members().next().unwrap().unwrap();
        let offset = member.file_range().0 as usize;
        data[offset] ^= 1;
        fs::write(&a.archive, &data).unwrap();
        assert!(a.load(false).is_err());
        index.digest = hex_of(&data);
        let publish = |index: &Index| {
            let bytes = serde_json::to_vec(index).unwrap();
            fs::write(&a.path, &bytes).unwrap();
            hex_of(&bytes)
        };
        let digest = publish(&index);
        assert!(a.load(false).err().unwrap().to_string().contains("index changed"));
        a.digest = digest;
        assert!(a.load(false).err().unwrap().to_string().contains("stale Rust member"));
        data[offset] ^= 1;
        fs::write(&a.archive, &data).unwrap();
        index.digest = hex_of(&data);
        let (position, mut entry) = index.entries.pop_first().unwrap();
        index.entries.insert(position + 1, entry);
        a.digest = publish(&index);
        assert!(a.load(false).is_err());
        entry = index.entries.pop_first().unwrap().1;
        let other = unit(4).0;
        entry.ir = other.ir;
        index.entries.insert(position, entry);
        a.digest = publish(&index);
        assert!(a.load(false).err().unwrap().to_string().contains("does not reproduce"));
        // Even swapping in the matching fingerprint from the other build
        // must fail against this archive's original native member.
        index.entries.get_mut(&position).unwrap().fingerprint = other.fingerprint;
        a.digest = publish(&index);
        assert!(a.load(false).err().unwrap().to_string().contains("does not reproduce"));
    }

    #[test]
    fn missing_ir_is_an_io_error_without_a_companion() {
        let dir = PrivateDir::new("rust-capture").unwrap();
        let a = artifact(&dir.path().join("a"));
        fs::remove_file(&a.path).unwrap();
        let error = capture(&a.archive, &dir.path().join("missing.ll"), "core", false).unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::NotFound
        );
        assert!(!a.path.exists());
    }

    #[test]
    fn no_stubs_empty_objects_or_changed_roots() {
        let (unit, bytes) = unit(7);
        let mut m = decode(&STANDARD.decode(unit.ir).unwrap()).unwrap();
        let isa = forge::lookup_isa(&unit.constraints.triple).unwrap();
        let stub = forge::stub_object(&*isa, "__forge_deferred_native_code_core").unwrap();
        assert!(validate(&m, &stub).is_err());
        assert!(validate(&m, &[]).is_err());
        assert!(validate(&m, &bytes).is_ok());
        m.decls.funcs[0].linkage = Linkage::Hidden;
        assert!(validate(&m, &bytes).is_err());
        m.decls.funcs[0].linkage = Linkage::Export;
        m.decls.funcs[0].comdat = Some("group".into());
        assert!(validate(&m, &bytes).is_err());
        m.decls.funcs[0].comdat = None;
        m.decls.personality = Some(ir::FuncId::new(0));
        assert!(validate(&m, &bytes).is_err());
    }
}
