//! GNU `as` for PE-COFF (MinGW binutils) as the assembler of
//! `x86_64-pc-windows-msvc`. Without it, clang or the rustc this backend
//! runs in assembles that target's assembly: LLVM.
//!
//! * Where: `FORGE_AS`, else `x86_64-w64-mingw32-as` on `PATH`; on a
//!   Windows host also `as.exe` on `PATH`, then MSYS2's
//!   `C:\msys64\mingw64\bin\as.exe`.
//! * Dialect ([`dialect`]): LLVM names a section's COMDAT in its
//!   `.section` directive (`.section .text$f,"xr",discard,f`), GNU as takes
//!   `.linkonce discard` after the directive instead; GNU as has no
//!   `.pushsection` for PE-COFF, and no `@IMGREL` on local labels.
//! * Unwind tables ([`associate_unwind_sections`]): GNU as gives the
//!   `.pdata$f` and `.xdata$f` of a `.text$f` COMDAT COMDATs of their own
//!   without a symbol, which link.exe refuses (LNK1143) and lld-link drops.
//!   They become associative to `.text$f`, as LLVM writes them.
//! * In-place `asm!` (`asm_x86_inline`): GNU as rounds the size of a COFF
//!   section up to its alignment. The template's end is a label
//!   ([`END_LABEL`]), not the end of its section.
//! * With `--no-llvm-fallback` (`__FORGE_NO_LLVM_FALLBACK`, or
//!   `FORGE_NO_LLVM_FALLBACK` for rustc run by hand), a missing GNU as fails
//!   the assembly ([`MISSING`]) instead of handing it to LLVM.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) const MSVC: &str = "x86_64-pc-windows-msvc";

/// The label that ends an in-place template assembled for [`MSVC`].
pub(crate) const END_LABEL: &str = "__forge_x86_asm_template_end";

/// Why there is no assembler for [`MSVC`] under `--no-llvm-fallback`.
pub(crate) const MISSING: &str = "no GNU assembler for PE-COFF (set FORGE_AS, or put x86_64-w64-mingw32-as from MinGW \
     binutils on PATH): the assembler left is LLVM's (clang, or rustc's `global_asm!`), and --no-llvm-fallback forbids LLVM";

/// GNU `as` for PE-COFF; see the [module docs](self).
pub(crate) fn find(var: impl Fn(&str) -> Option<OsString>, windows: bool, is_file: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    if let Some(path) = var("FORGE_AS").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path));
    }
    let exe = if windows { ".exe" } else { "" };
    let dirs: Vec<PathBuf> = var("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    let on_path = |name: &str| dirs.iter().map(|d| d.join(format!("{name}{exe}"))).find(|p| is_file(p));
    if let Some(found) = on_path("x86_64-w64-mingw32-as") {
        return Some(found);
    }
    if windows {
        let msys2 = PathBuf::from(r"C:\msys64\mingw64\bin\as.exe");
        return on_path("as").or_else(|| is_file(&msys2).then_some(msys2));
    }
    None
}

/// [`find`] on this host, once.
pub(crate) fn installed() -> Option<&'static Path> {
    static AS: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    AS.get_or_init(|| find(|v| std::env::var_os(v), cfg!(windows), |p| p.is_file())).as_deref()
}

/// Does this build forbid LLVM (`--no-llvm-fallback`)?
pub(crate) fn no_llvm() -> bool {
    crate::env_flag("__FORGE_NO_LLVM_FALLBACK") || crate::env_flag("FORGE_NO_LLVM_FALLBACK")
}

/// Who assembles for a target.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Assembler<'a> {
    /// GNU as for PE-COFF, at this path.
    Gnu(&'a Path),
    /// None: for [`MSVC`] without GNU as, what is left is LLVM's (clang, under
    /// whatever name `CC` gives it, or rustc's `global_asm!`; gcc takes no
    /// `-target` and cl.exe no `.s`), and `--no-llvm-fallback` forbids it.
    Refused,
    /// The C compiler or rustc, as for any other target.
    Usual,
}

/// The assembler for `triple`, given GNU as for PE-COFF (`gnu_as`) and
/// whether the build forbids LLVM.
pub(crate) fn choose<'a>(triple: &str, gnu_as: Option<&'a Path>, no_llvm: bool) -> Assembler<'a> {
    match gnu_as {
        _ if triple != MSVC => Assembler::Usual,
        Some(path) => Assembler::Gnu(path),
        None if no_llvm => Assembler::Refused,
        None => Assembler::Usual,
    }
}

/// The command that assembles for [`MSVC`] with GNU as at `path`
/// (`-o <object> <source>` follow). `--no-pad-sections`: what pads a
/// section to its alignment is zeros, not instructions.
pub(crate) fn command(path: &Path) -> Command {
    let mut cmd = Command::new(path);
    cmd.args(["--64", "--no-pad-sections"]);
    cmd
}

/// The selections that GNU as's `.linkonce` takes.
const LINKONCE: [&str; 4] = ["discard", "one_only", "same_size", "same_contents"];

/// `text` in the spelling GNU as for PE-COFF takes, where LLVM's differs:
///
/// * COMDAT sections: `.section <name>,"<flags>",<selection>,<symbol>` is
///   `.section <name>,"<flags>"` and `.linkonce <selection>`. GNU as makes
///   the first symbol the section defines its COMDAT symbol, which is
///   `<symbol>` in what Forge writes. A selection `.linkonce` has no word for
///   (`associative`, `largest`, `newest`) stays as it is, and GNU as refuses
///   it.
/// * `.pushsection` / `.popsection`, which GNU as only has for ELF (std's
///   `panic_unwind` on MSVC writes its throw info so): `.section` into the
///   pushed section, then `.section` back into the one it left (`.text` at
///   the start; `.text`, `.data`, `.bss` and `.section` change it).
/// * `.long <e>@IMGREL` (32-bit image-relative, std's `panic_unwind`): GNU
///   as takes `@IMGREL` on symbols but not on local labels (`3f@IMGREL`);
///   `.rva <e>` is the same relocation (`IMAGE_REL_AMD64_ADDR32NB`) for both.
///
/// What it cannot say stays as it is, and GNU as refuses it.
pub(crate) fn dialect(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    // A directive that enters the section GNU as assembles into, and those
    // `.pushsection` left.
    let mut current = String::from(".text");
    let mut saved: Vec<String> = Vec::new();
    for line in text.split_inclusive('\n') {
        let body = line.strip_suffix('\n').unwrap_or(line);
        let body = body.strip_suffix('\r').unwrap_or(body);
        let eol = &line[body.len()..];
        let rest = body.trim_start();
        let indent = &body[..body.len() - rest.len()];
        let (word, args) = rest.split_once([' ', '\t']).map_or((rest, ""), |(w, a)| (w, a.trim()));
        match word {
            ".section" if !args.is_empty() => current = section(&mut out, line, args, eol),
            ".pushsection" if !args.is_empty() => {
                let entered = section(&mut out, &format!("{indent}.section {args}{eol}"), args, eol);
                saved.push(std::mem::replace(&mut current, entered));
            }
            ".popsection" if args.is_empty() && !saved.is_empty() => {
                current = saved.pop().unwrap_or_default();
                out.push_str(&format!("{indent}{current}{eol}"));
            }
            ".text" | ".data" | ".bss" if args.is_empty() => {
                current = word.to_owned();
                out.push_str(line);
            }
            ".long" => match image_relative(args) {
                Some(values) => out.push_str(&format!("{indent}.rva {}{eol}", values.join(", "))),
                None => out.push_str(line),
            },
            _ => out.push_str(line),
        }
    }
    out
}

/// Writes `.section <args>` (`line`) to `out`, a COMDAT one in GNU as's
/// spelling, and returns the directive that enters that section again.
fn section(out: &mut String, line: &str, args: &str, eol: &str) -> String {
    let body = line.strip_suffix(eol).unwrap_or(line);
    match linkonce(body) {
        Some((indent, section, selection)) => {
            out.push_str(&format!("{indent}.section {section}\n{indent}.linkonce {selection}{eol}"));
            format!(".section {section}")
        }
        None => {
            out.push_str(line);
            format!(".section {args}")
        }
    }
}

/// The expressions of `.long <e>@IMGREL, ...` when each value is one.
fn image_relative(args: &str) -> Option<Vec<&str>> {
    args.split(',')
        .map(|v| {
            let v = v.trim();
            let e = v.get(..v.len().checked_sub(7)?).filter(|_| v[v.len() - 7..].eq_ignore_ascii_case("@IMGREL"))?;
            (!e.is_empty() && !e.contains([' ', '\t', '"', '#', ';', '@'])).then_some(e)
        })
        .collect()
}

/// `(indent, <name>,"<flags>", selection)` of an LLVM COMDAT `.section`
/// line that `.linkonce` can say.
fn linkonce(line: &str) -> Option<(&str, &str, &str)> {
    let rest = line.trim_start();
    let indent = &line[..line.len() - rest.len()];
    let args = rest.strip_prefix(".section")?;
    if !args.starts_with([' ', '\t']) {
        return None;
    }
    let args = args.trim();
    // Commas outside quotes: name, "flags", selection, symbol.
    let mut fields = Vec::new();
    let (mut start, mut quoted) = (0, false);
    for (i, c) in args.char_indices() {
        match c {
            '"' => quoted = !quoted,
            ',' if !quoted => {
                fields.push((start, i));
                start = i + 1;
            }
            _ => {}
        }
    }
    fields.push((start, args.len()));
    let [name, flags, selection, symbol] = fields[..] else { return None };
    let field = |(a, b): (usize, usize)| args[a..b].trim();
    let ok = !field(name).is_empty()
        && field(flags).len() >= 2
        && field(flags).starts_with('"')
        && field(flags).ends_with('"')
        && LINKONCE.contains(&field(selection))
        && !field(symbol).is_empty()
        && !field(symbol).contains([' ', '\t', '"', '#', ';']);
    ok.then(|| (indent, args[..flags.1].trim_end(), field(selection)))
}

/// COFF `IMAGE_SCN_LNK_COMDAT`.
const LNK_COMDAT: u32 = 0x1000;
/// COFF `IMAGE_COMDAT_SELECT_ASSOCIATIVE`.
const SELECT_ASSOCIATIVE: u8 = 5;

/// Makes each `.pdata$S` and `.xdata$S` COMDAT of a COFF object associative
/// to the `.text$S` COMDAT, as LLVM writes the unwind tables of a COMDAT
/// function. GNU as gives them a selection of their own and no symbol:
/// link.exe takes a COMDAT without a symbol for a corrupt object (LNK1143),
/// and lld-link keeps them only while something refers to them, which
/// nothing does. Returns how many sections changed; a big object
/// (`-mbig-obj`) is left as it is.
pub(crate) fn associate_unwind_sections(obj: &mut [u8]) -> Result<usize, &'static str> {
    const BAD: &str = "unreadable COFF object from GNU as";
    let u16_at = |b: &[u8], at: usize| b.get(at..at + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or(BAD);
    let u32_at = |b: &[u8], at: usize| b.get(at..at + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or(BAD);
    if u16_at(obj, 0)? == 0 && u16_at(obj, 2)? == 0xFFFF {
        return Ok(0);
    }
    let sections = usize::from(u16_at(obj, 2)?);
    let symtab = u32_at(obj, 8)? as usize;
    let symbols = u32_at(obj, 12)? as usize;
    let headers = 20 + usize::from(u16_at(obj, 16)?);
    let strtab = symtab.checked_add(symbols.checked_mul(18).ok_or(BAD)?).ok_or(BAD)?;
    // A NUL-terminated name in 8 bytes, or at an offset in the string table.
    let short = |r: &[u8]| String::from_utf8_lossy(&r[..r.iter().position(|&c| c == 0).unwrap_or(r.len())]).into_owned();
    let long = |b: &[u8], off: usize| -> Result<String, &'static str> {
        let s = b.get(strtab.checked_add(off).ok_or(BAD)?..).ok_or(BAD)?;
        Ok(String::from_utf8_lossy(&s[..s.iter().position(|&c| c == 0).ok_or(BAD)?]).into_owned())
    };
    let mut names = Vec::with_capacity(sections);
    let mut comdat = Vec::with_capacity(sections);
    for k in 0..sections {
        let at = headers + 40 * k;
        let raw = obj.get(at..at + 8).ok_or(BAD)?;
        names.push(match raw {
            // `/<decimal offset>`
            [b'/', digits @ ..] => long(obj, short(digits).parse().map_err(|_| BAD)?)?,
            _ => short(raw),
        });
        comdat.push(u32_at(obj, at + 36)? & LNK_COMDAT != 0);
    }
    // The section definition (auxiliary record) of each section, by number:
    // after the static symbol that has the section's name.
    let mut aux = vec![None; sections + 1];
    let mut i = 0;
    while i < symbols {
        let at = symtab + 18 * i;
        let rec = obj.get(at..at + 18).ok_or(BAD)?;
        let section = i16::from_le_bytes([rec[12], rec[13]]);
        let (class, count) = (rec[16], usize::from(rec[17]));
        if class == 3 && count >= 1 && section > 0 && (section as usize) <= sections {
            let sym = if rec[..4] == [0; 4] { long(obj, u32_at(rec, 4)? as usize)? } else { short(&rec[..8]) };
            if sym == names[section as usize - 1] && obj.len() >= at + 36 {
                aux[section as usize] = Some(at + 18);
            }
        }
        i += 1 + count;
    }
    let mut changed = 0;
    for k in 0..sections {
        let Some(suffix) = names[k].strip_prefix(".pdata$").or_else(|| names[k].strip_prefix(".xdata$")) else { continue };
        let Some(def) = aux[k + 1].filter(|_| comdat[k]) else { continue };
        let Some(text) = (0..sections).find(|&j| comdat[j] && names[j].strip_prefix(".text$") == Some(suffix)) else { continue };
        if obj[def + 14] == SELECT_ASSOCIATIVE {
            continue;
        }
        let number = u16::try_from(text + 1).map_err(|_| BAD)?;
        obj[def + 12..def + 14].copy_from_slice(&number.to_le_bytes());
        obj[def + 14] = SELECT_ASSOCIATIVE;
        changed += 1;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn found_in_order() {
        let files = [
            "/forge-as/as",
            "/mingw/bin/x86_64-w64-mingw32-as",
            r"C:\mingw\x86_64-w64-mingw32-as.exe",
            r"C:\tools\as.exe",
            r"C:\msys64\mingw64\bin\as.exe",
        ];
        let is_file = |p: &Path| files.iter().any(|f| Path::new(f) == p);
        let env = |set: &'static [(&'static str, &'static str)]| {
            move |name: &str| set.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v))
        };
        // `FORGE_AS` first, whether or not the file is there (running it says why not).
        assert_eq!(find(env(&[("FORGE_AS", "/elsewhere/as"), ("PATH", "/mingw/bin")]), false, is_file), Some("/elsewhere/as".into()));
        // An empty `FORGE_AS` is no choice.
        assert_eq!(find(env(&[("FORGE_AS", ""), ("PATH", "/usr/bin:/mingw/bin")]), false, is_file), Some("/mingw/bin/x86_64-w64-mingw32-as".into()));
        // Elsewhere than Windows only the MinGW name counts: `as` is the host's (ELF or Mach-O).
        assert_eq!(find(env(&[("PATH", "/forge-as")]), false, is_file), None);
        assert_eq!(find(env(&[]), false, is_file), None);
        if cfg!(windows) {
            // `split_paths` takes `;` there.
            assert_eq!(find(env(&[("PATH", r"C:\tools;C:\mingw")]), true, is_file), Some(r"C:\mingw\x86_64-w64-mingw32-as.exe".into()));
            assert_eq!(find(env(&[("PATH", r"C:\tools")]), true, is_file), Some(r"C:\tools\as.exe".into()));
        }
        assert_eq!(find(env(&[]), true, is_file), Some(r"C:\msys64\mingw64\bin\as.exe".into()));
        assert_eq!(find(env(&[]), true, |_| false), None);
    }

    #[test]
    fn no_llvm_refuses_whatever_cc_is() {
        let gas = Path::new("/mingw/bin/x86_64-w64-mingw32-as");
        assert_eq!(choose(MSVC, Some(gas), true), Assembler::Gnu(gas));
        assert_eq!(choose(MSVC, Some(gas), false), Assembler::Gnu(gas));
        // `CC` plays no part: a clang named `cc` is LLVM all the same.
        assert_eq!(choose(MSVC, None, true), Assembler::Refused);
        assert_eq!(choose(MSVC, None, false), Assembler::Usual);
        for other in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-gnu", "aarch64-apple-darwin"] {
            assert_eq!(choose(other, Some(gas), true), Assembler::Usual, "{other}");
            assert_eq!(choose(other, None, true), Assembler::Usual, "{other}");
        }
    }

    #[test]
    fn comdat_sections_in_gnu_as_spelling() {
        assert_eq!(
            dialect("\t.section .text$f,\"xr\",discard,f\n\t.globl f\n"),
            "\t.section .text$f,\"xr\"\n\t.linkonce discard\n\t.globl f\n"
        );
        assert_eq!(dialect(".section .text$g, \"xr\", one_only, g"), ".section .text$g, \"xr\"\n.linkonce one_only");
        assert_eq!(dialect("  .section .rdata$c,\"dr\",same_contents,c\r\n"), "  .section .rdata$c,\"dr\"\n  .linkonce same_contents\r\n");
        assert_eq!(dialect(".section .data$s,\"dw\",same_size,s\n"), ".section .data$s,\"dw\"\n.linkonce same_size\n");
        // A comma in the flags' quotes is no field separator.
        assert_eq!(dialect(".section .x$a,\"x,r\",discard,a\n"), ".section .x$a,\"x,r\"\n.linkonce discard\n");
        // What GNU as already takes, or `.linkonce` cannot say, stays.
        for same in [
            "\t.section .text$f,\"xr\"\n\t.linkonce discard\n",
            "\t.section .text,\"xr\"\n",
            "\t.section .pdata$f,\"dr\",associative,.text$f\n",
            "\t.section .text$f,\"xr\",largest,f\n",
            "\t.section .text$f,\"xr\",discard\n",
            "\t.sectionx .text$f,\"xr\",discard,f\n",
            "\t.section .text$f,xr,discard,f\n",
            "\tmov rax, rbx\n",
            "\t.ascii \".section .text$f,\\\"xr\\\",discard,f\"\n",
        ] {
            assert_eq!(dialect(same), same);
        }
    }

    #[test]
    fn section_stack_and_image_relative_values() {
        // `.popsection` enters again the section `.pushsection` left, a COMDAT one by name.
        assert_eq!(
            dialect("\t.section .text$f,\"xr\",discard,f\nlea r10, [rip + 2f]\n.pushsection .rdata,\"dr\"\n2:\n.long 3f@IMGREL\n3:\n.popsection\n\tret\n"),
            "\t.section .text$f,\"xr\"\n\t.linkonce discard\nlea r10, [rip + 2f]\n.section .rdata,\"dr\"\n2:\n.rva 3f\n3:\n.section .text$f,\"xr\"\n\tret\n"
        );
        // Nested; `.text` at the start, `.data` and a plain `.section` change it.
        assert_eq!(
            dialect(".pushsection .rdata,\"dr\"\n.pushsection .data$x,\"dw\",discard,x\n.popsection\n.popsection\n.data\n.pushsection .bss\n.popsection\n"),
            ".section .rdata,\"dr\"\n.section .data$x,\"dw\"\n.linkonce discard\n.section .rdata,\"dr\"\n.text\n.data\n.section .bss\n.data\n"
        );
        assert_eq!(dialect(".section .y,\"dr\"\n.pushsection .z\n.popsection\r\n"), ".section .y,\"dr\"\n.section .z\n.section .y,\"dr\"\r\n");
        assert_eq!(dialect("  .long f@IMGREL, 4f@imgrel\n"), "  .rva f, 4f\n");
        // What it cannot say stays, and GNU as refuses it.
        for same in [".popsection\n", ".long f@IMGREL+4\n", ".long f@IMGREL, 0\n", ".long @IMGREL\n", ".long 5\n", ".quad f@IMGREL\n"] {
            assert_eq!(dialect(same), same);
        }
    }

    /// std's `panic_unwind` on MSVC: its throw info in `.rdata` from inside a
    /// COMDAT helper, with image-relative values against symbols and local labels.
    #[test]
    fn panic_unwind_throw_info_assembles_with_gnu_as() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, RelocationTarget};
        let Some(gas) = installed() else {
            eprintln!("skipping: no GNU as for PE-COFF (FORGE_AS, x86_64-w64-mingw32-as)");
            return;
        };
        let text = "\t.section .text$h,\"xr\",discard,h\n\t.globl h\nh:\n\t.intel_syntax noprefix\nlea r10, [rip + 2f]\n\
                    .pushsection .rdata,\"dr\"\n.p2align 2\n2:\n.long 0\n.long cleanup@IMGREL\n.long 3f@IMGREL\n3:\n.long 1\n.popsection\n\
                    \tmov rax, r10\n\tret\n";
        let dir = std::env::temp_dir().join(format!("forge-gnu-as-throw-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, obj) = (dir.join("t.s"), dir.join("t.o"));
        std::fs::write(&src, dialect(text)).unwrap();
        let out = command(gas).arg("-o").arg(&obj).arg(&src).output().unwrap();
        let bytes = std::fs::read(&obj);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let bytes = bytes.unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let rdata = file.section_by_name(".rdata").unwrap();
        let mut relocs = Vec::new();
        for (offset, r) in rdata.relocations() {
            let RelocationFlags::Coff { typ } = r.flags() else { panic!() };
            let RelocationTarget::Symbol(i) = r.target() else { panic!() };
            relocs.push((offset, typ, file.symbol_by_index(i).unwrap().name().unwrap().to_string()));
        }
        // `IMAGE_REL_AMD64_ADDR32NB`, as LLVM's `@IMGREL`: the symbol, and `3f` against `.rdata` (+12 in place).
        let nb = object::pe::IMAGE_REL_AMD64_ADDR32NB;
        assert_eq!(relocs, [(4, nb, "cleanup".to_string()), (8, nb, ".rdata".to_string())]);
        assert_eq!(rdata.data().unwrap()[8..12], 12u32.to_le_bytes());
        // The code after `.popsection` is back in the COMDAT function (zeros pad it to 16 bytes).
        let h = file.section_by_name(".text$h").unwrap().data().unwrap().to_vec();
        assert_eq!(h.iter().rposition(|&b| b != 0).map(|i| h[i]), Some(0xC3), "{h:02x?}");
    }

    /// A COFF object in GNU as's shape: `.text$f` (COMDAT, any), `.xdata$f`
    /// and `.pdata$f` (COMDATs of their own, without symbols), `.text`, and
    /// the symbols with their section definitions; long names in the string
    /// table.
    fn gas_object(pdata_select: u8) -> Vec<u8> {
        let sections = [(".text", 0x6050_0020u32), (".text$f", 0x6050_1020), (".xdata$f", 0x4030_1040), (".pdata$f", 0x4030_1040)];
        let mut strtab = vec![0u8; 4];
        let mut header_names = Vec::new();
        let long = |n: &str, strtab: &mut Vec<u8>| -> [u8; 8] {
            let mut raw = [0u8; 8];
            if n.len() <= 8 {
                raw[..n.len()].copy_from_slice(n.as_bytes());
            } else {
                let s = format!("/{}", strtab.len());
                raw[..s.len()].copy_from_slice(s.as_bytes());
                strtab.extend(n.as_bytes());
                strtab.push(0);
            }
            raw
        };
        for (n, _) in sections {
            let raw = long(n, &mut strtab);
            header_names.push(raw);
        }
        let mut symbols: Vec<[u8; 18]> = Vec::new();
        let sym_name = |n: &str, strtab: &mut Vec<u8>| -> [u8; 8] {
            let mut raw = [0u8; 8];
            if n.len() <= 8 {
                raw[..n.len()].copy_from_slice(n.as_bytes());
            } else {
                raw[4..].copy_from_slice(&(strtab.len() as u32).to_le_bytes());
                strtab.extend(n.as_bytes());
                strtab.push(0);
            }
            raw
        };
        let mut file = [0u8; 18];
        file[..5].copy_from_slice(b".file");
        file[12..14].copy_from_slice(&(-2i16).to_le_bytes());
        file[16] = 0x67;
        file[17] = 1;
        symbols.push(file);
        symbols.push(*b"fake\0\0\0\0\0\0\0\0\0\0\0\0\0\0");
        for (k, (n, _)) in sections.iter().enumerate() {
            let mut s = [0u8; 18];
            s[..8].copy_from_slice(&sym_name(n, &mut strtab));
            s[12..14].copy_from_slice(&(k as i16 + 1).to_le_bytes());
            s[16] = 3;
            s[17] = 1;
            symbols.push(s);
            let mut a = [0u8; 18];
            a[14] = match k {
                1 | 2 => 2,
                3 => pdata_select,
                _ => 0,
            };
            symbols.push(a);
        }
        let mut f = [0u8; 18];
        f[..1].copy_from_slice(b"f");
        f[12..14].copy_from_slice(&2i16.to_le_bytes());
        f[16] = 2;
        symbols.push(f);
        let len = strtab.len() as u32;
        strtab[..4].copy_from_slice(&len.to_le_bytes());
        let symtab = 20 + 40 * sections.len();
        let mut obj = Vec::new();
        obj.extend(0x8664u16.to_le_bytes());
        obj.extend((sections.len() as u16).to_le_bytes());
        obj.extend(0u32.to_le_bytes());
        obj.extend((symtab as u32).to_le_bytes());
        obj.extend((symbols.len() as u32).to_le_bytes());
        obj.extend(0u16.to_le_bytes());
        obj.extend(0u16.to_le_bytes());
        for (k, (_, ch)) in sections.iter().enumerate() {
            let mut h = [0u8; 40];
            h[..8].copy_from_slice(&header_names[k]);
            h[36..].copy_from_slice(&ch.to_le_bytes());
            obj.extend(h);
        }
        for s in &symbols {
            obj.extend(s);
        }
        obj.extend(&strtab);
        obj
    }

    #[test]
    fn unwind_tables_follow_their_function() {
        use object::{Object as _, ObjectSection as _, SectionIndex};
        use object::read::coff::{CoffFile, ImageSymbol as _};
        let mut obj = gas_object(2);
        assert_eq!(associate_unwind_sections(&mut obj), Ok(2));
        let file: CoffFile<'_> = CoffFile::parse(&*obj).unwrap();
        let table = file.coff_symbol_table();
        let mut seen = Vec::new();
        for (index, sym) in table.iter() {
            if !sym.has_aux_section() {
                continue;
            }
            let def = table.aux_section(index).unwrap();
            let section = file.section_by_index(SectionIndex(sym.section_number() as usize)).unwrap();
            seen.push((section.name().unwrap().to_string(), def.selection, def.number.get(object::LittleEndian)));
        }
        assert_eq!(seen, [(".text".into(), 0, 0), (".text$f".into(), 2, 0), (".xdata$f".into(), 5, 2), (".pdata$f".into(), 5, 2)]);
        // Once is enough; a big object is left alone.
        assert_eq!(associate_unwind_sections(&mut obj), Ok(0));
        let mut big = obj.clone();
        big[..4].copy_from_slice(&[0, 0, 0xFF, 0xFF]);
        assert_eq!(associate_unwind_sections(&mut big), Ok(0));
        // A truncated object is an error, not a panic.
        let mut cut = gas_object(2);
        cut.truncate(cut.len() - 30);
        assert!(associate_unwind_sections(&mut cut).is_err());
    }
}
