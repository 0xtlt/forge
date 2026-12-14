//! Private, single-rustc handoff to forge-tool. A requested backend is not a
//! witness: both codegen and the successful link must run in this plugin.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use rustc_middle::middle::dependency_format::Linkage;

use crate::{CompiledModules, CrateInfo, CrateType, OutputFilenames, Session, TyCtxt};

static UNIT: OnceLock<PathBuf> = OnceLock::new();
static EXTERNAL_ASSEMBLY: AtomicBool = AtomicBool::new(false);

// Both inline templates and global assembly can read files via .include,
// .incbin or assembler macros. Inline bytes can end up in a regular object.
// Remember every attempt across CGUs, even if the assembler rejects it.
pub(crate) fn external_assembly() {
    EXTERNAL_ASSEMBLY.store(true, Ordering::Relaxed);
}

pub(crate) fn codegen(tcx: TyCtxt<'_>, deferred: bool) {
    if let Some(dir) = std::env::var_os("__FORGE_RECEIPT_UNIT")
        && cfg!(feature = "backend")
        && std::env::var("__FORGE_NO_LLVM_FALLBACK").as_deref() == Ok("1")
        && std::env::var("__FORGE_NO_STORE").as_deref() == Ok("1")
        && std::env::var("FORGE_LTO").as_deref() == Ok("0")
        && std::env::var("FORGE_LAZY_LIBS").as_deref() == Ok("0")
        && std::env::var_os("__FORGE_LAZY_LIB").is_none()
        && std::env::var_os("__FORGE_LTO_CACHE").is_none()
        && !tcx.sess.opts.cg.linker_plugin_lto.enabled() && !crate::lto::cli_requested(tcx.sess)
        && tcx.sess.target.llvm_target == "x86_64-unknown-linux-gnu"
        && matches!(crate::pgo_mode(), Ok(crate::backend::PgoMode::Off))
        && tcx.sess.opts.incremental.is_none()
        && !deferred && matches!(crate::driver::lto_role(tcx), crate::lto::Role::None)
    {
        let _ = UNIT.set(dir.into());
    }
}

pub(crate) struct Witness {
    output: PathBuf,
    rows: String,
}

impl Witness {
    fn record(&mut self, kind: &str, path: &Path) -> Option<()> {
        let name = path.to_str()?;
        if !path.is_absolute() || name.contains(['\t', '\n', '\r']) {
            return None;
        }
        let digest = blake3::hash(&std::fs::read(path).ok()?);
        self.rows.push_str(&format!("{kind}\t{digest}\t{name}\n"));
        Some(())
    }

    pub(crate) fn finish(mut self) {
        let output = self.output.clone();
        if self.record("output", &output).is_none() {
            return;
        }
        let path = UNIT.get().unwrap().join("backend");
        if let Err(e) = std::fs::File::create_new(path).and_then(|mut f| f.write_all(self.rows.as_bytes())) {
            eprintln!("forge: backend receipt unavailable: {e}");
        }
    }
}

pub(crate) fn before_link(sess: &Session, info: &CrateInfo, modules: &CompiledModules, outputs: &OutputFilenames) -> Option<Witness> {
    let request = UNIT.get()?.parent()?.file_name()?.to_str()?;
    // All codegen workers have joined before the link hook runs.
    if EXTERNAL_ASSEMBLY.load(Ordering::Relaxed) {
        eprintln!("forge: backend receipt unavailable: external assembly inputs are untracked");
        return None;
    }
    let &[kind] = &info.crate_types[..] else { return None };
    if !matches!(kind, CrateType::Executable | CrateType::Rlib) {
        return None;
    }
    let rustc_session::config::OutFileName::Real(output) =
        rustc_session::output::out_filename(sess, kind, outputs, info.local_crate_name) else { return None };
    // rustc wrote dep-info during expansion. Bind that exact record before
    // rustc enters the linker, not an arbitrary .d found after Cargo exits.
    let deps = blake3::hash(&std::fs::read(outputs.with_extension("d")).ok()?);
    let mut args = blake3::Hasher::new();
    for arg in std::env::args_os().skip(1) {
        args.update(arg.as_encoded_bytes()).update(&[0]);
    }
    let lto = match sess.lto() {
        rustc_session::config::Lto::ThinLocal => "local",
        rustc_session::config::Lto::No => "none",
        _ => return None,
    };
    let mut witness = Witness { output, rows: format!(
        "forge-direct-v3\t{}\nrequest\t{request}\ndepinfo\t{deps}\nargv\t{}\nstrict-native-no-pgo\t{lto}\nno-external-assembler\n", info.local_crate_name, args.finalize()
    ) };
    let regular = modules.modules.iter().map(|m| ("object", m));
    let allocator = modules.allocator_module.iter().map(|m| ("allocator", m));
    for (role, module) in regular.chain(allocator) {
        if module.dwarf_object.is_some() || module.global_asm_object.is_some() { return None }
        if let Some(path) = &module.object {
            witness.record(role, path)?;
        }
    }
    if kind == CrateType::Executable {
        let formats = info.dependency_formats.get(&kind)?;
        for &c in &info.used_crates {
            match formats.get(c) {
                Some(Linkage::Static) => witness.record("static", info.used_crate_source.get(&c)?.rlib.as_deref()?)?,
                Some(Linkage::NotLinked) => (),
                _ => return None,
            }
        }
    }
    Some(witness)
}
