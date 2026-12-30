//! The IR payload of an object `forge cc`, `forge c++` or `forge zig`
//! compiled: the module of its translation unit before optimization, for
//! cross-language link-time optimization.
//!
//! The payload is what a `.forge-lto` sidecar holds (`forge-lto 7`, or 9 when
//! the module needs it, no private names, no assembly symbols), in a frame:
//!
//! ```text
//! magic (8 bytes) | length of the sidecar (u64, little endian) | sidecar
//! ```
//!
//! That is the frame of a C module. Any other one has a byte between another
//! magic and the length: its language ([`SourceLang`]) in the low four bits,
//! and which functions keep a frame pointer ([`Frames`]) in the others. A C
//! module with frame pointers is one of those.
//!
//! A sidecar runs to the end of its file, but a section does not always come
//! from one object: `ld -r` joins the sections of its inputs, with or without
//! padding between them. The length says where each one ends, so that a
//! section gives back every module it holds, or an error: never a module made
//! of parts of two.

use std::io;

use crate::function::OptSize;
use crate::module::Module;
use crate::sidecar;

/// What each payload starts with, whatever its language. Not valid UTF-8, and
/// not a byte string any sidecar starts with.
pub const MAGIC_PREFIX: [u8; 6] = *b"\xffFCCIR";
/// The start of the frame of a C module.
pub const MAGIC: [u8; 8] = *b"\xffFCCIR1\n";
/// The start of a frame with a language.
pub const MAGIC_LANG: [u8; 8] = *b"\xffFCCIR2\n";
/// The wire formats of `rustc_codegen_forge`'s sidecars (`lto.rs`).
const SIDECARS: [&str; 2] = ["forge-lto 7 0 0", "forge-lto 9 0 0"];

/// The language a module was compiled from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SourceLang {
    Rust = 0,
    C = 1,
    Cxx = 2,
    Zig = 3,
    Blood = 4,
}

impl SourceLang {
    pub fn name(self) -> &'static str {
        match self {
            Self::Rust => "Rust",
            Self::C => "C",
            Self::Cxx => "C++",
            Self::Zig => "Zig",
            Self::Blood => "Blood",
        }
    }
    fn from_u8(tag: u8) -> Option<Self> {
        [Self::Rust, Self::C, Self::Cxx, Self::Zig, Self::Blood]
            .into_iter()
            .find(|&l| l as u8 == tag)
    }
}

/// The functions of a translation unit that keep a frame pointer. Its module
/// does not say it: it is an option of the code generator, which what compiles
/// the module again needs to know. From the fewest to the most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Frames {
    /// None has to, or the target always has them.
    #[default]
    MayOmit = 0,
    /// Those that call.
    NonLeaf = 1,
    Always = 2,
}

impl Frames {
    fn from_u8(tag: u8) -> Option<Self> {
        [Self::MayOmit, Self::NonLeaf, Self::Always].into_iter().find(|&f| f as u8 == tag)
    }
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("Forge C payload: {what}"))
}

/// The framed payload of a module: `lang` is its language, `level` (1 to 3)
/// and `size` the optimization level its translation unit asked for.
pub fn encode(module: &Module, lang: SourceLang, level: u8, size: OptSize) -> io::Result<Vec<u8>> {
    encode_with(module, lang, level, size, Frames::MayOmit, |_| ())
}

/// [`encode`], for a unit with `frames`. `see` gets the module as it was
/// before it was compressed.
pub fn encode_with(
    module: &Module,
    lang: SourceLang,
    level: u8,
    size: OptSize,
    frames: Frames,
    see: impl FnOnce(&[u8]),
) -> io::Result<Vec<u8>> {
    let wire = sidecar::encode_wire_module(module)?;
    see(&wire);
    let level = match (size, level) {
        (OptSize::Size, _) => "s",
        (OptSize::MinSize, _) => "z",
        (OptSize::None, 1) => "1",
        (OptSize::None, 2) => "2",
        (OptSize::None, 3) => "3",
        _ => return Err(invalid("no such optimization level")),
    };
    let mut out = Vec::with_capacity(64 + wire.len() / 2);
    if (lang, frames) == (SourceLang::C, Frames::MayOmit) {
        out.extend_from_slice(&MAGIC);
    } else {
        out.extend_from_slice(&MAGIC_LANG);
        out.push(lang as u8 | (frames as u8) << 4);
    }
    out.extend_from_slice(&[0; 8]);
    let start = out.len();
    let format = SIDECARS[usize::from(module.decls.needs_wire_9())];
    out.extend_from_slice(format!("{format} {level}\n").as_bytes());
    sidecar::append_binary_body(&mut out, &wire)?;
    let len = (out.len() - start) as u64;
    out[start - 8..start].copy_from_slice(&len.to_le_bytes());
    Ok(out)
}

/// The sidecars in a payload section, in order, with their languages: one for
/// an object `forge cc` wrote, several after `ld -r`. An error if anything
/// else is in there.
pub fn sidecars(section: &[u8]) -> io::Result<Vec<(SourceLang, &[u8])>> {
    Ok(split(section)?.into_iter().map(|(lang, _, sidecar)| (lang, sidecar)).collect())
}

/// The frame pointers the units of a payload section ask for, together.
pub fn frames(section: &[u8]) -> io::Result<Frames> {
    Ok(split(section)?.into_iter().map(|(_, frames, _)| frames).max().unwrap_or_default())
}

fn split(mut section: &[u8]) -> io::Result<Vec<(SourceLang, Frames, &[u8])>> {
    let mut found = Vec::new();
    loop {
        // Padding a linker put between two inputs.
        let padding = section.iter().take_while(|&&b| b == 0).count();
        section = &section[padding..];
        if section.is_empty() {
            return Ok(found);
        }
        let (lang, frames, rest) = match section.strip_prefix(&MAGIC) {
            Some(rest) => (SourceLang::C, Frames::MayOmit, rest),
            None => {
                let rest = section.strip_prefix(&MAGIC_LANG).ok_or_else(|| invalid("not a frame"))?;
                let (&tag, rest) = rest.split_first().ok_or_else(|| invalid("cut short"))?;
                let lang = SourceLang::from_u8(tag & 0xf).ok_or_else(|| invalid("an unknown language"))?;
                (lang, Frames::from_u8(tag >> 4).ok_or_else(|| invalid("unknown frame pointers"))?, rest)
            }
        };
        let (len, rest) = rest.split_first_chunk::<8>().ok_or_else(|| invalid("cut short"))?;
        let len = usize::try_from(u64::from_le_bytes(*len)).map_err(|_| invalid("too long"))?;
        let (sidecar, rest) = rest.split_at_checked(len).ok_or_else(|| invalid("cut short"))?;
        found.push((lang, frames, sidecar));
        section = rest;
    }
}

/// The module of one of the [`sidecars`].
pub fn read_module(sidecar: &[u8]) -> io::Result<Module> {
    read_module_at_level(sidecar).map(|(module, ..)| module)
}

/// [`read_module`], with the optimization level its translation unit asked
/// for: 1 to 3, and the size it favors (`-Os` and `-Oz` are level 2).
pub fn read_module_at_level(sidecar: &[u8]) -> io::Result<(Module, u8, OptSize)> {
    let decoded = sidecar::decode(sidecar.to_vec())?;
    let line = decoded.iter().position(|&b| b == b'\n').ok_or_else(|| invalid("no header"))?;
    let level = SIDECARS.iter().find_map(|s| decoded[..line].strip_prefix(s.as_bytes())).ok_or_else(|| invalid("another format"))?;
    let (level, size) = match level {
        b" 1" => (1, OptSize::None),
        b" 2" => (2, OptSize::None),
        b" 3" => (3, OptSize::None),
        b" s" => (2, OptSize::Size),
        b" z" => (2, OptSize::MinSize),
        _ => return Err(invalid("no such optimization level")),
    };
    let (index, bodies) = sidecar::decode_wire_index_in(&decoded, line + 1)?;
    Ok((sidecar::decode_wire_indexed_module(index, bodies, None, true)?, level, size))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(name: &str, funcs: usize) -> Module {
        let mut text = String::new();
        for i in 0..funcs {
            text += &format!("func @{name}{i}(i32) -> i32 export {{\nblock0(v0: i32):\n  v1 = iconst.i32 {i}\n  v2 = iadd v0, v1\n  return v2\n}}\n");
        }
        crate::parse::parse_module(&text).unwrap()
    }

    fn payload(m: &Module, level: u8, size: OptSize) -> Vec<u8> {
        encode(m, SourceLang::C, level, size).unwrap()
    }

    fn text(m: &Module) -> String {
        crate::print::module_to_string(m)
    }

    #[test]
    fn payloads_round_trip_alone_and_joined() {
        // Small enough to be stored as it is, and large enough to be compressed.
        for funcs in [1, 400] {
            let (a, b) = (module("a", funcs), module("b", funcs));
            let (pa, pb) = (payload(&a, 2, OptSize::None), payload(&b, 2, OptSize::MinSize));
            let one = sidecars(&pa).unwrap();
            assert_eq!(one.len(), 1);
            assert_eq!(text(&read_module(one[0].1).unwrap()), text(&a));
            for padding in [0, 1, 7, 64] {
                let joined = [&pa[..], &vec![0; padding], &pb, &vec![0; padding]].concat();
                let two = sidecars(&joined).unwrap();
                assert_eq!(two.len(), 2, "{padding}");
                assert_eq!(text(&read_module(two[0].1).unwrap()), text(&a));
                assert_eq!(text(&read_module(two[1].1).unwrap()), text(&b));
            }
        }
        assert!(sidecars(b"").unwrap().is_empty());
    }

    #[test]
    fn headers_are_those_of_sidecars() {
        let m = module("f", 1);
        for (level, size, header) in [
            (1, OptSize::None, "forge-lto 7 0 0 1\n"),
            (2, OptSize::None, "forge-lto 7 0 0 2\n"),
            (3, OptSize::None, "forge-lto 7 0 0 3\n"),
            (2, OptSize::Size, "forge-lto 7 0 0 s\n"),
            (2, OptSize::MinSize, "forge-lto 7 0 0 z\n"),
        ] {
            let p = payload(&m, level, size);
            let sidecar = sidecars(&p).unwrap()[0].1.to_vec();
            assert!(sidecar.starts_with(header.as_bytes()));
            assert!(read_module(&sidecar).is_ok());
            let (_, read_level, read_size) = read_module_at_level(&sidecar).unwrap();
            let expected = if size == OptSize::None { level } else { 2 };
            assert_eq!((read_level, read_size), (expected, size), "{header}");
        }
        assert!(encode(&m, SourceLang::C, 0, OptSize::None).is_err());
    }

    #[test]
    fn payloads_say_their_language_and_c_ones_do_not_change() {
        let m = module("f", 3);
        let c = payload(&m, 2, OptSize::None);
        assert!(c.starts_with(&MAGIC) && c.starts_with(&MAGIC_PREFIX));
        let cxx = encode(&m, SourceLang::Cxx, 2, OptSize::None).unwrap();
        assert!(cxx.starts_with(&MAGIC_LANG) && cxx.starts_with(&MAGIC_PREFIX));
        assert_eq!(cxx[9..], c[8..], "the language byte is the only difference");
        let joined = [&c[..], &[0; 3], &cxx, &c].concat();
        let langs: Vec<_> = sidecars(&joined).unwrap().into_iter().map(|(lang, _)| lang).collect();
        assert_eq!(langs, [SourceLang::C, SourceLang::Cxx, SourceLang::C]);
        let mut unknown = cxx.clone();
        unknown[8] = 77;
        assert!(sidecars(&unknown).is_err());
    }

    #[test]
    fn payloads_say_which_functions_keep_a_frame_pointer() {
        let m = module("f", 3);
        let with = |lang, frames| encode_with(&m, lang, 2, OptSize::None, frames, |_| ()).unwrap();
        assert_eq!(with(SourceLang::C, Frames::MayOmit), payload(&m, 2, OptSize::None));
        for lang in [SourceLang::C, SourceLang::Cxx, SourceLang::Blood] {
            for kept in [Frames::MayOmit, Frames::NonLeaf, Frames::Always] {
                let p = with(lang, kept);
                assert_eq!((frames(&p).unwrap(), sidecars(&p).unwrap()[0].0), (kept, lang));
            }
        }
        let joined = [with(SourceLang::C, Frames::NonLeaf), with(SourceLang::Cxx, Frames::Always), with(SourceLang::C, Frames::MayOmit)].concat();
        assert_eq!((frames(&joined).unwrap(), sidecars(&joined).unwrap().len()), (Frames::Always, 3));
        assert_eq!(frames(b"").unwrap(), Frames::MayOmit);
        let mut unknown = with(SourceLang::Cxx, Frames::Always);
        unknown[8] = 0x32;
        assert!(frames(&unknown).is_err() && sidecars(&unknown).is_err());
    }

    #[test]
    fn only_modules_that_need_it_are_written_as_format_9() {
        let odr = crate::parse::parse_module("func @f() once_odr_hidden {\nblock0:\n  return\n}\n").unwrap();
        for (m, header) in [(module("f", 1), "forge-lto 7 0 0 2\n"), (odr, "forge-lto 9 0 0 2\n")] {
            let p = encode(&m, SourceLang::Cxx, 2, OptSize::None).unwrap();
            let sidecar = sidecars(&p).unwrap()[0].1;
            assert!(sidecar.starts_with(header.as_bytes()));
            assert_eq!(text(&read_module(sidecar).unwrap()), text(&m));
        }
    }

    /// What only `forge-lto 9` can say is refused under the header of 7: its
    /// linkages, and the parts its flags announce.
    #[test]
    fn format_9_contents_need_its_header() {
        for source in [
            "func @f() once_odr_hidden {\nblock0:\n  return\n}\n",
            "func @f() export {\nblock0:\n  return\n}\nfunc_alias @g export @f\n",
            "func @f() weak comdat @k {\nblock0:\n  return\n}\n",
            "undefined @x\nfunc @f() export {\nblock0:\n  return\n}\n",
        ] {
            let m = crate::parse::parse_module(source).unwrap();
            let p = encode(&m, SourceLang::Cxx, 2, OptSize::None).unwrap();
            let sidecar = sidecars(&p).unwrap()[0].1;
            assert!(sidecar.starts_with(b"forge-lto 9 0 0 2\n"), "{source}");
            assert_eq!(text(&read_module(sidecar).unwrap()), text(&m));
            let mut seven = sidecar.to_vec();
            seven[10] = b'7';
            assert!(read_module(&seven).is_err(), "{source}");
        }
    }

    #[test]
    fn damaged_sections_are_refused() {
        let m = module("f", 40);
        let p = payload(&m, 3, OptSize::None);
        for p in [&p, &encode(&m, SourceLang::Cxx, 3, OptSize::None).unwrap()] {
            for len in 1..p.len() {
                assert!(sidecars(&p[..len]).is_err(), "{len}");
            }
        }
        // Something that is not a frame after one.
        assert!(sidecars(&[&p[..], b"x"].concat()).is_err());
        assert!(sidecars(&[&p[..], &p[1..]].concat()).is_err());
        let mut long = p.clone();
        long[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(sidecars(&long).is_err());
        assert!(read_module(b"").is_err());
        assert!(read_module(b"forge-lto 7 1 0 2\nname\n\xffRAW").is_err());
        assert!(read_module(b"forge-lto 7 0 0 0\n\xffRAW").is_err());
    }
}
