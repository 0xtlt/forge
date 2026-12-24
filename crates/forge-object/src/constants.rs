//! The constants that the code of a module reads
//! ([`CompiledFunction::constants`]), shared by the ELF, Mach-O and AMD64
//! COFF writers. They go to read-only data, as with LLVM: a function's
//! symbol, unwind range and section hold instructions only, which is what
//! disassemblers and post-link optimizers (BOLT) expect.

use forge_codegen::CompiledFunction;
use forge_ir::FuncId;
use rustc_hash::FxHashMap;

/// One distinct constant of the module.
pub(crate) struct Entry<'a> {
    pub(crate) bytes: &'a [u8],
    /// The strictest alignment any of its readers needs.
    pub(crate) align: u32,
    /// Index of the first function that reads it.
    pub(crate) owner: usize,
}

impl Entry<'_> {
    /// The size of a constant that a linker can merge by content: a power of
    /// two from 4 to 64 bytes. Such a constant is aligned to its size.
    pub(crate) fn literal_size(&self) -> Option<u64> {
        let size = self.bytes.len() as u64;
        (matches!(size, 4 | 8 | 16 | 32 | 64) && u64::from(self.align) <= size).then_some(size)
    }
}

/// The constants of the functions an object contains.
pub(crate) struct Constants<'a> {
    /// In the order of first use.
    pub(crate) entries: Vec<Entry<'a>>,
    /// `(function index, offset of the rel32 in its code, entry index)`.
    pub(crate) refs: Vec<(usize, u32, usize)>,
}

/// Collects the constants of the functions of `funcs` that are emitted, not
/// folded into another (`fcanon`), and shares equal ones.
pub(crate) fn collect<'a>(funcs: &'a [(FuncId, CompiledFunction)], fcanon: &[u32]) -> Constants<'a> {
    let mut entries: Vec<Entry<'a>> = Vec::new();
    let mut refs = Vec::new();
    let mut seen: FxHashMap<&[u8], usize> = FxHashMap::default();
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        for c in &cf.constants {
            let e = *seen.entry(&c.bytes).or_insert_with(|| {
                entries.push(Entry { bytes: &c.bytes, align: c.align, owner: k });
                entries.len() - 1
            });
            entries[e].align = entries[e].align.max(c.align);
            refs.extend(c.refs.iter().map(|&at| (k, at, e)));
        }
    }
    Constants { entries, refs }
}

#[cfg(test)]
mod tests {
    use crate::test_util::write_obj;
    use crate::ObjectOptions;
    use forge_codegen::{CompiledFunction, Constant};
    use forge_ir::{FuncId, ModuleDecls};
    use object::read::coff::CoffFile;
    use object::read::elf::{ElfFile64, SectionHeader as _};
    use object::read::macho::MachOFile64;
    use object::{Endianness, Object, ObjectComdat, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, elf, macho, pe};

    const F64: [u8; 8] = 0.4f64.to_le_bytes();
    const F32: [u8; 4] = 1.5f32.to_le_bytes();
    const CODE: [u8; 17] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3];

    fn pattern(n: usize) -> Vec<u8> { (0..n).map(|i| (n + i) as u8 | 0x80).collect() }
    fn constant(bytes: &[u8], align: u32, refs: &[u32]) -> Constant { Constant { bytes: bytes.to_vec(), align, refs: refs.to_vec() } }
    fn func(constants: Vec<Constant>) -> CompiledFunction { CompiledFunction { code: CODE.to_vec(), align: 16, constants, ..Default::default() } }
    fn opts() -> ObjectOptions { ObjectOptions { fold_identical: true, ..Default::default() } }

    fn module(funcs: &[(&str, CompiledFunction)]) -> (ModuleDecls, Vec<(FuncId, CompiledFunction)>) {
        let mut decls = ModuleDecls::default();
        let funcs = funcs.iter().map(|(n, cf)| (decls.declare_func(n, Default::default(), forge_ir::Linkage::Export), cf.clone())).collect();
        (decls, funcs)
    }

    fn sample() -> (ModuleDecls, Vec<(FuncId, CompiledFunction)>) {
        let cold = CompiledFunction { cold: true, ..func(vec![constant(&pattern(32), 32, &[0]), constant(&pattern(64), 64, &[4])]) };
        module(&[
            ("f", func(vec![constant(&F64, 8, &[0, 8]), constant(&pattern(16), 16, &[4])])),
            ("g", func(vec![constant(&F32, 4, &[0]), constant(&F64, 8, &[4])])),
            ("cold", cold),
            ("t", func(vec![constant(&pattern(12), 2, &[0]), constant(&pattern(40), 8, &[4])])),
        ])
    }

    fn check<'a>(obj: &impl Object<'a>, prefix: &str, funcs: &[(FuncId, CompiledFunction)], decls: &ModuleDecls, addend: impl Fn(&object::Relocation, &[u8]) -> i64) {
        for (id, cf) in funcs {
            let sym = obj.symbol_by_name(&format!("{prefix}{}", decls.func(*id).name)).unwrap();
            let text = obj.section_by_index(sym.section_index().unwrap()).unwrap();
            let at = sym.address() - text.address();
            let code = &text.data().unwrap()[at as usize..];
            let next = obj.symbols().filter(|s| s.section_index() == sym.section_index() && s.address() > sym.address()).map(|s| s.address() - sym.address()).min();
            let code = &code[..next.unwrap_or(code.len() as u64) as usize];
            assert!(code[16] == 0xC3 && code[17..].iter().all(|&b| b == 0xCC), "{code:02x?}");
            let mut left: Vec<_> = cf.constants.iter().flat_map(|c| c.refs.iter().map(move |&r| (at + u64::from(r), c))).collect();
            for (off, r) in text.relocations() {
                let Some(i) = left.iter().position(|l| l.0 == off) else { continue };
                let (_, c) = left.swap_remove(i);
                let RelocationTarget::Symbol(target) = r.target() else { panic!("{r:?}") };
                let target = obj.symbol_by_index(target).unwrap();
                let sec = obj.section_by_index(target.section_index().unwrap()).unwrap();
                assert_eq!(sec.kind(), object::SectionKind::ReadOnlyData, "{:?}", sec.name());
                let from = (target.address() - sec.address()) as i64 + addend(&r, &text.data().unwrap()[off as usize..]);
                assert!(sec.align() >= u64::from(c.align) && (from as u64).is_multiple_of(u64::from(c.align)));
                assert_eq!(&sec.data().unwrap()[from as usize..][..c.bytes.len()], c.bytes);
            }
            assert!(left.is_empty(), "references without a relocation: {left:?}");
        }
        for sec in obj.sections().filter(|s| s.kind() == object::SectionKind::Text) {
            let data = sec.data().unwrap();
            assert!(!funcs.iter().flat_map(|f| &f.1.constants).any(|c| data.windows(c.bytes.len()).any(|w| w == c.bytes)));
        }
    }

    fn field(bytes: &[u8]) -> i64 { i32::from_le_bytes(bytes[..4].try_into().unwrap()).into() }

    #[test]
    fn elf_macho_and_coff_constants_are_outside_functions() {
        let m = sample();
        // ELF
        for (function_sections, no_unique_section_names) in [(true, false), (true, true), (false, false)] {
            let bytes = write_obj("x86_64-unknown-linux-gnu", &m.0, &m.1, &ObjectOptions { function_sections, no_unique_section_names, ..opts() }).unwrap();
            let obj = ElfFile64::<Endianness>::parse(&*bytes).unwrap();
            check(&obj, "", &m.1, &m.0, |r, _| { assert_eq!(r.flags(), RelocationFlags::Elf { r_type: elf::R_X86_64_PC32 }); r.addend() + 4 });
            let e = Endianness::Little;
            for size in [4u64, 8, 16, 32, 64] {
                let sec = obj.section_by_name(&format!(".rodata.cst{size}")).unwrap();
                let hdr = sec.elf_section_header();
                assert_eq!((hdr.sh_flags(e), hdr.sh_entsize(e), hdr.sh_addralign(e), hdr.sh_size(e)), (u64::from(elf::SHF_ALLOC | elf::SHF_MERGE), size, size, size));
                let sym = obj.symbols().find(|s| s.section_index() == Some(sec.index()) && s.kind() != object::SymbolKind::Section).unwrap();
                assert!(sym.name().unwrap().starts_with(".LCPI") && sym.is_local() && sym.address() == 0);
            }
            assert_eq!(obj.sections().filter(|s| s.name().is_ok_and(|n| n.starts_with(".rodata.cst"))).count(), 5);
            let tables = obj.section_by_name(if function_sections && !no_unique_section_names { ".rodata.t" } else { ".rodata" }).unwrap();
            assert_eq!((tables.elf_section_header().sh_flags(e), tables.size()), (u64::from(elf::SHF_ALLOC), if function_sections { 12 } else { 56 }));
        }
        // Mach-O
        let bytes = write_obj("x86_64-apple-darwin", &m.0, &m.1, &opts()).unwrap();
        let obj = MachOFile64::<Endianness>::parse(&*bytes).unwrap();
        check(&obj, "_", &m.1, &m.0, |r, f| {
            assert_eq!(r.flags(), RelocationFlags::MachO { r_type: macho::X86_64_RELOC_SIGNED, r_pcrel: true, r_length: 2 });
            field(f)
        });
        for (name, ty, size) in [("__literal4", macho::S_4BYTE_LITERALS, 4), ("__literal8", macho::S_8BYTE_LITERALS, 8), ("__literal16", macho::S_16BYTE_LITERALS, 16)] {
            let sec = obj.section_by_name(name).unwrap();
            assert_eq!((sec.segment_name(), sec.flags(), sec.size(), sec.align()), (Ok(Some("__TEXT")), object::SectionFlags::MachO { flags: ty }, size, size));
        }
        let mut aligns: Vec<_> = obj.sections().filter(|s| s.name() == Ok("__const")).map(|s| (s.align(), s.size())).collect();
        aligns.sort_unstable();
        assert_eq!(aligns, [(2, 12), (8, 40), (32, 32), (64, 64)]);
        assert_eq!(obj.symbols().filter(|s| s.name().is_ok_and(|n| n.starts_with("lCPI")) && s.is_local()).count(), 7);
        // COFF (MSVC and GNU)
        let rel32 = |r: &object::Relocation, f: &[u8]| { assert_eq!(r.flags(), RelocationFlags::Coff { typ: pe::IMAGE_REL_AMD64_REL32 }); field(f) };
        let hex = |bytes: &[u8]| bytes.iter().rev().map(|b| format!("{b:02x}")).collect::<String>();
        let shared = [
            "__real@3fc00000".into(), "__real@3fd999999999999a".into(),
            format!("__xmm@{}", hex(&pattern(16))), format!("__ymm@{}", hex(&pattern(32))), format!("__zmm@{}", hex(&pattern(64))),
        ];
        for (msvc, triple) in [(true, "x86_64-pc-windows-msvc"), (false, "x86_64-pc-windows-gnu")] {
            let bytes = write_obj(triple, &m.0, &m.1, &opts()).unwrap();
            let obj = CoffFile::<&[u8]>::parse(&*bytes).unwrap();
            check(&obj, "", &m.1, &m.0, rel32);
            let comdats: Vec<_> = obj.comdats().filter(|c| c.sections().any(|s| obj.section_by_index(s).unwrap().name() == Ok(".rdata"))).collect();
            assert_eq!(comdats.len(), 7, "{triple}");
            for name in &shared {
                let found = comdats.iter().find(|c| c.name() == Ok(name.as_str()));
                assert_eq!(found.is_some(), msvc, "{triple}: {name}");
                if let Some(c) = found {
                    assert!(c.kind() == object::ComdatKind::Any && obj.symbol_by_index(c.symbol()).unwrap().is_global());
                }
            }
            let private = comdats.iter().filter(|c| c.kind() == object::ComdatKind::NoDuplicates);
            assert!(private.clone().all(|c| obj.symbol_by_index(c.symbol()).unwrap().is_local()));
            assert_eq!(private.count(), if msvc { 2 } else { 7 });
            let bytes = write_obj(triple, &m.0, &m.1, &ObjectOptions { function_sections: false, ..opts() }).unwrap();
            let obj = CoffFile::<&[u8]>::parse(&*bytes).unwrap();
            check(&obj, "", &m.1, &m.0, rel32);
            assert_eq!(obj.sections().filter(|s| s.name() == Ok(".rdata")).count(), 1, "{triple}");
        }
    }

    #[test]
    fn identical_code_folds_only_with_equal_constants_and_malformed_refused() {
        let reads = |v: f64, at| func(vec![constant(&v.to_le_bytes(), 8, &[at])]);
        let m = module(&[("a", reads(1.0, 0)), ("b", reads(2.0, 0)), ("same", reads(1.0, 0)), ("moved", reads(1.0, 4)), ("none", func(Vec::new()))]);
        assert_eq!(crate::fold::fold_identical(&m.0, &m.1, true).0, [0, 1, 0, 3, 4]);
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let bytes = write_obj(triple, &m.0, &m.1, &opts()).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let refs: usize = obj.sections().filter(|s| s.kind() == object::SectionKind::Text).map(|s| s.relocations().count()).sum();
            assert_eq!(refs, 3, "{triple}");
        }
        let check_bad = |triple: &str, c: Constant| {
            let (decls, funcs) = module(&[("f", func(vec![c]))]);
            write_obj(triple, &decls, &funcs, &opts()).map(|_| ()).map_err(|e| e.0)
        };
        let linux = "x86_64-unknown-linux-gnu";
        assert_eq!(check_bad(linux, constant(&F64, 8, &[13])), Ok(()));
        for (t, c, want) in [
            (linux, constant(&F64, 8, &[14]), "outside the function"),
            (linux, constant(&F64, 3, &[0]), "aligned to 3"),
            (linux, constant(&[], 1, &[0]), "constant of 0 bytes"),
            ("aarch64-unknown-linux-gnu", constant(&F64, 8, &[0]), "require x86-64"),
        ] {
            assert!(check_bad(t, c).unwrap_err().contains(want), "{want}");
        }
    }
}
