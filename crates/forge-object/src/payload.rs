//! The IR payload: bytes an object carries for the tools that build the
//! program (such as its module in a serialized form, for link-time
//! optimization) and that no linked image contains.
//!
//! | Format | Section | Why the linker drops it |
//! |---|---|---|
//! | ELF | `.forge.ir` | `SHF_EXCLUDE` |
//! | Mach-O | `__DWARF,__forge_ir` | `S_ATTR_DEBUG`: debug sections stay in the objects |
//! | COFF | `.forgeir` | `IMAGE_SCN_LNK_REMOVE` |
//!
//! Nothing loads the section, refers to it or names it with a symbol.

use object::read::{Object as _, ObjectSection as _};
use object::write::Object;
use object::{BinaryFormat, SectionFlags, SectionKind, elf, macho, pe};

const ELF_SECTION: &str = ".forge.ir";
const MACHO_SEGMENT: &str = "__DWARF";
const MACHO_SECTION: &str = "__forge_ir";
const COFF_SECTION: &str = ".forgeir";

/// Adds `payload` to the object being written.
pub(crate) fn add<'a>(obj: &mut Object<'a>, payload: &'a [u8]) {
    let (segment, name, flags) = match obj.format() {
        BinaryFormat::Elf => ("", ELF_SECTION, SectionFlags::Elf { sh_flags: u64::from(elf::SHF_EXCLUDE) }),
        BinaryFormat::MachO => (MACHO_SEGMENT, MACHO_SECTION, SectionFlags::MachO { flags: macho::S_REGULAR | macho::S_ATTR_DEBUG }),
        BinaryFormat::Coff => {
            let characteristics = pe::IMAGE_SCN_LNK_REMOVE | pe::IMAGE_SCN_LNK_INFO | pe::IMAGE_SCN_ALIGN_1BYTES;
            ("", COFF_SECTION, SectionFlags::Coff { characteristics })
        }
        format => unreachable!("{format:?} objects have their own writer"),
    };
    let sec = obj.add_section(segment.as_bytes().to_vec(), name.as_bytes().to_vec(), SectionKind::Other);
    obj.section_mut(sec).flags = flags;
    obj.set_section_data(sec, payload, 1);
}

/// The IR payload of an ELF, Mach-O or COFF object, exactly as
/// [`ObjectOptions::ir_payload`](crate::ObjectOptions::ir_payload) gave it.
/// `None` for an object without one, and for bytes that are no such object.
pub fn read_ir_payload(object: &[u8]) -> Option<&[u8]> {
    let file = object::File::parse(object).ok()?;
    let (segment, name) = match file.format() {
        BinaryFormat::Elf => (None, ELF_SECTION),
        BinaryFormat::MachO => (Some(MACHO_SEGMENT), MACHO_SECTION),
        BinaryFormat::Coff => (None, COFF_SECTION),
        _ => return None,
    };
    let section = file.sections().find(|s| s.name() == Ok(name) && (segment.is_none() || s.segment_name() == Ok(segment)))?;
    section.data().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ObjectOptions, write_object, write_object_to};
    use forge_codegen::{CompiledFunction, Triple};
    use forge_ir::FuncId;
    use object::read::elf::SectionHeader as _;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const TARGETS: [&str; 7] = [
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-gnu",
        "aarch64-pc-windows-msvc",
    ];

    /// `@main` (and `@_start`) returning 0, with a writable word.
    fn module() -> forge_ir::Module {
        let body = "{\nblock0:\n  v0 = iconst.i32 0\n  return v0\n}\n";
        let src = format!("data @word export data align 8 = \"\\01\\02\\03\\04\\05\\06\\07\\08\"\nfunc @main() -> i32 export {body}func @_start() -> i32 export {body}");
        forge_ir::parse::parse_module(&src).unwrap()
    }

    fn object(target: &str, payload: Option<&[u8]>) -> Vec<u8> {
        let triple = Triple::parse(target).unwrap();
        let m = module();
        let code = match triple.arch {
            forge_codegen::Arch::X86_64 => vec![0x31, 0xC0, 0xC3],                        // xor eax, eax; ret
            _ => [0x5280_0000u32, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect(), // mov w0, #0; ret
        };
        let unwind = if target.contains("windows") { forge_codegen::UnwindInfo::None } else { forge_codegen::UnwindInfo::default() };
        let funcs: Vec<(FuncId, CompiledFunction)> = m
            .defined_funcs()
            .map(|(id, _)| (id, CompiledFunction { code: code.clone(), align: 16, unwind: unwind.clone(), ..Default::default() }))
            .collect();
        let opts = ObjectOptions { ir_payload: payload.map(<[u8]>::to_vec), ..Default::default() };
        let bytes = write_object(&triple, &m.decls, &funcs, &opts).unwrap_or_else(|e| panic!("{target}: {e}"));
        let mut streamed = Vec::new();
        write_object_to(&triple, &m.decls, &funcs, &opts, &mut streamed).unwrap();
        assert!(streamed == bytes, "{target}: the streamed object differs");
        bytes
    }

    #[test]
    fn payload_roundtrips_in_every_format() {
        let every_byte: Vec<u8> = (0..=255).cycle().take(5001).collect();
        for target in TARGETS {
            for payload in [&b"test-payload"[..], &b""[..], &every_byte] {
                assert_eq!(read_ir_payload(&object(target, Some(payload))), Some(payload), "{target}");
            }
            let without = object(target, None);
            assert_eq!(read_ir_payload(&without), None, "{target}");
            assert!(!without.windows(6).any(|w| w == b"forge_" || w == b"forge." || w == b"forgei"), "{target}");
        }
    }

    #[test]
    fn payload_section_flags() {
        for target in TARGETS {
            let bytes = object(target, Some(b"test-payload"));
            let file = object::File::parse(&*bytes).unwrap();
            let section = file.sections().find(|s| s.data() == Ok(b"test-payload")).unwrap();
            assert_eq!(section.align(), 1, "{target}");
            assert_eq!(section.relocations().count(), 0, "{target}");
            match section.flags() {
                SectionFlags::Elf { sh_flags } => {
                    // Excluded from the image, and no `SHF_ALLOC`: never loaded.
                    assert_eq!((section.name(), sh_flags), (Ok(".forge.ir"), u64::from(elf::SHF_EXCLUDE)), "{target}");
                    let object::File::Elf64(elf_file) = &file else { panic!("{target}") };
                    let header = elf_file.elf_section_table().section(section.index()).unwrap();
                    assert_eq!(header.sh_type(object::Endianness::Little), elf::SHT_PROGBITS, "{target}");
                }
                SectionFlags::MachO { flags } => {
                    assert_eq!((section.segment_name(), section.name()), (Ok(Some("__DWARF")), Ok("__forge_ir")), "{target}");
                    assert_eq!(flags, macho::S_ATTR_DEBUG | macho::S_REGULAR, "{target}");
                }
                SectionFlags::Coff { characteristics } => {
                    assert_eq!(section.name(), Ok(".forgeir"), "{target}");
                    assert_eq!(characteristics, pe::IMAGE_SCN_LNK_REMOVE | pe::IMAGE_SCN_LNK_INFO | pe::IMAGE_SCN_ALIGN_1BYTES, "{target}");
                }
                other => panic!("{target}: {other:?}"),
            }
        }
    }

    /// Damaged input gives no payload, or a part of the file: never a panic.
    #[test]
    fn reading_never_panics() {
        assert_eq!(read_ir_payload(b""), None);
        assert_eq!(read_ir_payload(b"!<arch>\n"), None);
        assert_eq!(read_ir_payload(b"#!/bin/sh\n"), None);
        for target in TARGETS {
            let bytes = object(target, Some(b"test-payload"));
            for len in 0..bytes.len() {
                let _ = read_ir_payload(&bytes[..len]);
            }
            let mut damaged = bytes.clone();
            for at in 0..bytes.len() {
                for x in [0xFF, 0x80, 0x01] {
                    damaged[at] ^= x;
                    let _ = read_ir_payload(&damaged);
                    damaged[at] = bytes[at];
                }
            }
        }
    }

    #[test]
    fn wasm_objects_refuse_a_payload() {
        let m = forge_ir::parse::parse_module("ptr32\n").unwrap();
        let triple = Triple::parse("wasm32-unknown-unknown").unwrap();
        let opts = ObjectOptions { ir_payload: Some(Vec::new()), ..Default::default() };
        assert!(write_object(&triple, &m.decls, &[], &opts).is_err());
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("forge-ir-payload-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const MARK: &[u8] = b"test-payload: bytes that must not reach the linked image";

    /// The linked image holds neither the section nor its contents.
    fn assert_stripped(what: &str, image: &Path) {
        let bytes = std::fs::read(image).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let names: Vec<String> = file.sections().map(|s| s.name().unwrap().to_string()).collect();
        assert!(!names.is_empty(), "{what}");
        assert!(!names.iter().any(|n| n.contains("forge")), "{what}: {names:?}");
        assert!(!bytes.windows(MARK.len()).any(|w| w == MARK), "{what}: the payload is in the image");
        assert_eq!(read_ir_payload(&bytes), None, "{what}");
        // The rest of the object was linked.
        assert!(bytes.windows(8).any(|w| w == [1, 2, 3, 4, 5, 6, 7, 8]), "{what}");
    }

    /// The system linker, through `cc`, drops the section from the programs
    /// and dynamic libraries it makes of real objects.
    #[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[test]
    fn native_linker_strips_the_payload() {
        if !Command::new("cc").arg("--version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("skipping: `cc` not found in PATH");
            return;
        }
        let dir = TempDir::new("native");
        let (arch, macos) = (std::env::consts::ARCH, cfg!(target_os = "macos"));
        let target = format!("{arch}-{}", if macos { "apple-darwin" } else { "unknown-linux-gnu" });
        let obj = dir.0.join("main.o");
        // `_start` is the C runtime's on Linux.
        let bytes = object(&target, Some(MARK));
        let bytes = if macos { bytes } else { rename_start(bytes) };
        std::fs::write(&obj, &bytes).unwrap();
        assert_eq!(read_ir_payload(&std::fs::read(&obj).unwrap()), Some(MARK));
        for (name, flags) in [("main", &[][..]), ("main-debug", &["-g"][..]), ("main.dylib", &["-shared"][..])] {
            let image = dir.0.join(name);
            let out = Command::new("cc").args(flags).arg(&obj).arg("-o").arg(&image).output().unwrap();
            assert!(out.status.success(), "{name}: {}", String::from_utf8_lossy(&out.stderr));
            assert!(out.stderr.is_empty(), "{name}: {}", String::from_utf8_lossy(&out.stderr));
            assert_stripped(name, &image);
            if !name.ends_with(".dylib") {
                assert!(Command::new(&image).status().unwrap().success(), "{name}");
            }
        }
    }

    /// `_start` as `_begin` in the string table of an ELF object.
    #[cfg(unix)]
    fn rename_start(mut bytes: Vec<u8>) -> Vec<u8> {
        while let Some(at) = bytes.windows(6).position(|w| w == b"_start") {
            bytes[at..at + 6].copy_from_slice(b"_begin");
        }
        bytes
    }

    /// LLD drops it too, from ELF, Mach-O and COFF images.
    #[test]
    fn lld_strips_the_payload() {
        let Some(bin) = rust_tools() else { return };
        let dir = TempDir::new("lld");
        let cases: [(&str, &str, &[&str]); 4] = [
            ("aarch64-unknown-linux-gnu", "ld.lld", &["-e", "_start", "-o"]),
            ("x86_64-unknown-linux-gnu", "ld.lld", &["-shared", "-o"]),
            ("x86_64-pc-windows-msvc", "lld-link", &["/entry:main", "/subsystem:console", "/nodefaultlib", "/opt:noref"]),
            ("aarch64-apple-darwin", "ld64.lld", &["-arch", "arm64", "-platform_version", "macos", "11.0", "11.0", "-dylib", "-o"]),
        ];
        for (target, tool, flags) in cases {
            let lld = bin.join("gcc-ld").join(tool);
            if !lld.is_file() {
                continue;
            }
            let (obj, image) = (dir.0.join(format!("{target}.o")), dir.0.join(format!("{target}.out")));
            std::fs::write(&obj, object(target, Some(MARK))).unwrap();
            let mut cmd = Command::new(&lld);
            cmd.args(flags);
            if tool == "lld-link" { cmd.arg(format!("/out:{}", image.display())) } else { cmd.arg(&image) };
            let out = cmd.arg(&obj).output().unwrap();
            assert!(out.status.success(), "{target}: {}", String::from_utf8_lossy(&out.stderr));
            assert_stripped(target, &image);
        }
    }

    /// The `bin` directory of the Rust toolchain's own LLVM tools.
    fn rust_tools() -> Option<PathBuf> {
        let out = Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
        let lib = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib").join("rustlib");
        std::fs::read_dir(lib).ok()?.flatten().map(|e| e.path().join("bin")).find(|b| b.join("gcc-ld").is_dir())
    }
}
