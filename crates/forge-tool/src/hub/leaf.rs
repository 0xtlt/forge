//! Admission for the Clang dialects with runtime-owned state. Check both
//! the embedded unit and the actual object, including frontend cache hits.
use forge::ir::{self, c_payload::SourceLang};
use forge_iface::Interface;
use forge_lto::program::{self, Symbols};
use std::path::Path;
use std::process::Command;

pub(super) struct Leaf<'a> {
    pub frontend: &'a mut Command,
    pub lang: &'a str,
    pub interface: &'a Interface,
    pub required: bool,
}

pub(super) struct Rejection {
    pub reason: String,
    pub cacheable: bool,
}

impl Leaf<'_> {
    /// Check the private output before publication. Forward diagnostics
    /// only if this is the last compiler invocation for the unit.
    pub(super) fn attempt(self, label: &str, native: &Command, output: &Path) -> super::Result<Option<Rejection>> {
        let attempt = self.frontend.args(native.get_args()).output()?;
        let admission = if attempt.status.success() {
            check(&std::fs::read(output)?, self.lang, self.interface)
        } else {
            Err(format!("compiler rejected module ({})", attempt.status))
        };
        if admission.is_ok() || self.required {
            super::jobs::forward(&attempt)?;
        }
        match admission {
            Ok(()) => Ok(None),
            Err(why) if self.required => Err(format!("required native LTO: {label}: {why}").into()),
            Err(reason) => Ok(Some(Rejection { reason, cacheable: attempt.status.code().is_some() })),
        }
    }
}

fn check(bytes: &[u8], lang: &str, interface: &Interface) -> Result<(), String> {
    let payload = forge::read_ir_payload(bytes).ok_or("no embedded Forge IR")?;
    let units = ir::c_payload::sidecars(payload).map_err(|e| e.to_string())?;
    let [(tag, sidecar)] = units.as_slice() else { return Err("expected one translation unit".into()) };
    let objc = matches!(lang, "objc" | "objcpp");
    if !matches!((lang, tag), ("objc", SourceLang::C) | ("cpp" | "objcpp", SourceLang::Cxx)) {
        return Err("incorrect embedded language".into());
    }
    let m = forge_lto::symbols::read_unit(sidecar)?;
    let symbols = Symbols::read(bytes).ok_or("unreadable object")?;
    program::check_unit(&m, &symbols)?;
    let d = &m.decls;
    if symbols.constructors
        || !symbols.weak.is_empty()
        || d.personality.is_some()
        || !d.data_aliases.is_empty()
        || !d.func_aliases.is_empty()
        || d.datas.iter().any(|v| v.group().is_some() || v.kind.is_macho_initializer() || v.kind == ir::DataKind::ThreadLocal)
        || d.funcs.iter().any(|f| f.group().is_some())
    {
        return Err("native constructor, weak definition, group, TLS, alias or personality".into());
    }
    // A generated catch-all can be present in the input even for x + 1.
    // No user landing pad is eligible. A live C++ fence or throw also
    // leaves a runtime reference in the independently compiled object.
    for (id, body) in m.defined_funcs() {
        if interface.lowered.values().any(|l| l.symbol == d.func(id).name) {
            let expected = if lang == "objc" { ir::Personality::ObjC } else { ir::Personality::Cxx };
            if body.eh.as_ref().is_some_and(|eh| eh.personality != expected) {
                return Err("unexpected exception personality".into());
            }
        } else if body.eh.is_some() || !forge_lto::import::scalar_implementation(&m, body) {
            return Err("native exception handling or non-scalar operation".into());
        }
    }
    if symbols.sections.keys().any(|s| !objc || !matches!(s.as_str(), "__DATA,__objc_imageinfo" | "__DATA,__cfstring")) {
        return Err("native registration or special section".into());
    }
    // The only runtime effects permitted for an Objective-C provider are
    // those of the generated fence. Its metadata owner stays in the link.
    if symbols.used.iter().any(|s| {
        !objc
            || !matches!(
                s.as_str(),
                "__CFConstantStringClassReference"
                    | "__objc_personality_v0"
                    | "__gxx_personality_v0"
                    | "objc_autoreleasePoolPush"
                    | "objc_autoreleasePoolPop"
                    | "objc_begin_catch"
                    | "abort"
            )
    }) || d.datas.iter().any(|v| v.linkage.is_definition() && (!objc || v.linkage != ir::Linkage::Local))
    {
        return Err("native state, exception or runtime dependency".into());
    }
    Ok(())
}
