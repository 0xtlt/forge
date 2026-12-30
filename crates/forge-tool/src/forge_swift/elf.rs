//! ELF properties used by the Swift runtime but absent from Forge's
//! portable IR. Keep these local to the Swift compilation, including
//! cross-compilation, and check every definition before publication.

use std::collections::BTreeSet;

use forge_llvm_ir::ast::{Constant, GlobalRef, Linkage, Module, Type, Visibility};
use object::read::elf::ElfFile64;
use object::{LittleEndian, Object as _, ObjectSection as _, ObjectSymbol as _, RelocationKind, elf};

const AUTOLINK: &str = ".swift1_autolink_entries";

#[derive(Default)]
pub(crate) struct Exports<'a> {
    protected: BTreeSet<&'a str>,
    references: BTreeSet<&'a str>,
    retained: BTreeSet<&'a str>,
    read_only: BTreeSet<&'a str>,
    autolink: bool,
}

impl<'a> Exports<'a> {
    /// A protected definition is visible outside its defining shared
    /// object. Lower it as an export, then set the non-preemptible ELF
    /// visibility before the object reaches the linker. Leave unsupported
    /// linkages to the ordinary refusal path. In a partitioned WMO build,
    /// the other objects also need STV_PROTECTED on their references.
    pub(crate) fn take(module: &mut Module<'a>) -> Self {
        let mut result = Self::default();
        if !module.target_triple.is_some_and(super::linux_target) || module.module_flag("Swift Version").is_none() {
            return result;
        }
        let export = |result: &mut Self, name, linkage, visibility: &mut Visibility, declaration: bool| {
            if *visibility == Visibility::Protected
                && linkage == Linkage::External
                && let GlobalRef::Named(name) = name
                && !name.contains('\\')
            {
                if declaration {
                    result.references.insert(name);
                } else {
                    result.protected.insert(name);
                }
                *visibility = Visibility::Default;
            }
        };
        for f in &mut module.functions {
            export(&mut result, f.name, f.linkage, &mut f.visibility, f.is_declaration);
        }
        let functions = result.protected.clone();
        for a in &mut module.aliases {
            export(&mut result, a.name, a.linkage, &mut a.visibility, false);
        }
        let mut writable = BTreeSet::new();
        for g in &mut module.globals {
            // The IR keeps strong exports alive. Transfer their additional
            // linker retention requirement to the ELF section. Leave other
            // functions in llvm.used for the lowerer to reject as usual.
            if g.name.as_name() == Some("llvm.used")
                && let Some(Constant::Array(entries)) = &mut g.initializer
                && let Type::Array(count, _) = &mut g.ty
            {
                entries.retain(|(_, e)| {
                    if let Constant::Global(GlobalRef::Named(name)) = e
                        && functions.contains(name)
                    {
                        result.retained.insert(name);
                        return false;
                    }
                    true
                });
                *count = entries.len() as u64;
            }
            if g.initializer.is_some() {
                result.autolink |= g.section == Some(AUTOLINK);
                if let Some(name) = g.section.filter(|name| name.starts_with("swift5_")) {
                    if g.is_constant {
                        result.read_only.insert(name);
                    } else {
                        writable.insert(name);
                    }
                }
            }
            export(&mut result, g.name, g.linkage, &mut g.visibility, g.initializer.is_none());
        }
        result.read_only.retain(|name| !writable.contains(name));
        result
    }

    /// The portable payload cannot express these ELF visibility and section flags.
    pub(crate) fn can_embed(&self) -> bool {
        self.protected.is_empty() && self.references.is_empty() && !self.autolink && self.read_only.is_empty()
    }

    pub(crate) fn finish(mut self, bytes: &mut [u8]) -> Result<(), String> {
        if self.can_embed() {
            return Ok(());
        }
        let file = ElfFile64::<LittleEndian>::parse(&*bytes).map_err(|e| format!("Swift ELF: {e}"))?;
        let mut symbols = Vec::new();
        let mut sections = Vec::new();
        // object borrows the symbol and section headers from this slice.
        let base = bytes.as_ptr() as usize;
        for symbol in file.symbols() {
            if let Ok(name) = symbol.name()
                && (self.protected.contains(name) || self.references.contains(name))
            {
                let sym = symbol.elf_symbol();
                if symbol.is_undefined() != self.references.contains(name) || !symbol.is_global() || symbol.is_weak() || sym.st_other & 3 != elf::STV_DEFAULT {
                    return Err(format!("unexpected Swift ELF symbol for {name}"));
                }
                if self.retained.contains(name) {
                    let index = symbol.section_index().ok_or("Swift ELF function without a section")?;
                    let section = file.section_by_index(index).map_err(|e| format!("Swift ELF: {e}"))?;
                    let flags = &section.elf_section_header().sh_flags;
                    let value = flags.get(LittleEndian) | u64::from(elf::SHF_GNU_RETAIN);
                    sections.push((std::ptr::from_ref(flags) as usize - base, value));
                }
                self.protected.remove(name);
                symbols.push(std::ptr::addr_of!(sym.st_other) as usize - base);
            }
        }
        // An optimizer may have eliminated every use of a declaration.
        // Every protected definition must still be present.
        if let Some(name) = self.protected.first() {
            return Err(format!("missing protected Swift ELF definition of {name}"));
        }
        if self.autolink {
            // swift-autolink-extract reads this section from .o files.
            // Its contents do not belong in the loaded image.
            let section = file.section_by_name(AUTOLINK).ok_or("missing Swift ELF autolink section")?;
            let at = std::ptr::addr_of!(section.elf_section_header().sh_flags) as usize - base;
            let flags = u64::from(elf::SHF_EXCLUDE | elf::SHF_GNU_RETAIN);
            sections.push((at, flags));
        }
        let gnu = !sections.is_empty();
        // Generic ELF data with relocations may need a loader fixup. Swift
        // reflection records use link-time relative offsets instead. Check
        // each input section, including separate COMDAT groups of one name.
        for section in file.sections() {
            if let Ok(name) = section.name()
                && self.read_only.contains(name)
                && section.relocations().all(|(_, r)| r.kind() == RelocationKind::Relative && r.size() == 32)
            {
                let flags = &section.elf_section_header().sh_flags;
                let value = flags.get(LittleEndian) & !u64::from(elf::SHF_WRITE);
                sections.push((std::ptr::from_ref(flags) as usize - base, value));
            }
        }
        if gnu {
            bytes[std::mem::offset_of!(elf::Ident, os_abi)] = elf::ELFOSABI_GNU;
        }
        for (at, flags) in sections {
            bytes[at..at + 8].copy_from_slice(&flags.to_le_bytes());
        }
        for at in symbols {
            bytes[at] |= elf::STV_PROTECTED;
        }
        Ok(())
    }
}
