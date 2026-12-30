//! Apple ARC links read a large Foundation text stub. Many of its symbols
//! are $ld$previous$ directives, applicable only to older deployment targets.
//! For a plain link with a closed set of native objects, also skip runs of
//! Swift exports only when no input can name them. Keep active directives,
//! reexports, Objective-C names, ordinals and install names untouched.
//! There is no persistent copy. Reopen the real SDK on every invocation.
use crate::private_tmp::PrivateDir;
use crate::store::{self, FileIdentity};
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

type Version = (u16, u8, u8);

fn version(s: &str) -> Option<Version> {
    if !s.bytes().all(|c| c.is_ascii_digit() || c == b'.') {
        return None;
    }
    let mut parts = s.split('.');
    let result = (
        parts.next()?.parse().ok()?,
        parts.next().unwrap_or("0").parse().ok()?,
        parts.next().unwrap_or("0").parse().ok()?,
    );
    parts.next().is_none().then_some(result)
}

// ld64's $ld$previous$<install>$<compat>$<platform>$<start>$<end>$<symbol>$
// applies on [start, end). No need to interpret a platform number when
// the range has ended even for the requested platform.
fn expiry(line: &str) -> Option<Version> {
    let text = line
        .trim_ascii()
        .strip_prefix("'$ld$previous$")?
        .strip_suffix("$',")?;
    let mut fields = text.splitn(6, '$');
    let library = fields.next()?;
    let compatibility = fields.next()?;
    if !compatibility.is_empty() {
        version(compatibility)?;
    }
    fields.next()?.parse::<u32>().ok()?;
    let start = version(fields.next()?)?;
    let end = version(fields.next()?)?;
    let symbol = fields.next()?;
    (start < end
        && !library.is_empty()
        && !symbol.is_empty()
        && !text
            .bytes()
            .any(|c| matches!(c, b'\'' | b',' | b'[' | b']' | b'\\')))
    .then_some(end)
}

fn swift_exports(line: &str) -> bool {
    let line = line.trim_ascii();
    let Some(list) = line.strip_suffix(',') else {
        return false;
    };
    list.split(',').all(|field| {
        let Some(name) = field
            .trim_ascii()
            .strip_prefix("'_$s")
            .and_then(|s| s.strip_suffix('\''))
        else {
            return false;
        };
        !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    })
}

fn prune(data: &str) -> Option<(Vec<u8>, Version)> {
    if !data.starts_with("--- !tapi-tbd\ntbd-version:     4\n") || !data.ends_with("...\n") {
        return None;
    }
    if data.contains("\n---") {
        return None;
    }
    let mut in_exports = false;
    let mut in_symbols = false;
    let mut bytes = Vec::new();
    let mut previous = 0;
    let mut minimum = (0, 0, 0);
    let mut offset = 0;
    for line in data.split_inclusive('\n') {
        let pos = offset;
        offset += line.len();
        if line.trim_ascii_end() == "exports:" {
            in_exports = true;
        } else if !line.starts_with(' ') {
            in_exports = false;
        }
        if !in_exports {
            in_symbols = false;
        } else if line.starts_with("    symbols:") {
            in_symbols = line.trim_ascii_end().ends_with(',') && line.contains('[');
        } else if in_symbols {
            if !line.starts_with("                       ") || !line.trim_ascii_end().ends_with(',')
            {
                in_symbols = false;
            } else {
                if let Some(end) = expiry(line) {
                    minimum = minimum.max(end);
                } else if !swift_exports(line) {
                    continue;
                }
                bytes.extend_from_slice(&data.as_bytes()[previous..pos]);
                previous = offset;
            }
        }
    }
    if previous == 0 {
        return None;
    }
    bytes.extend_from_slice(&data.as_bytes()[previous..]);
    Some((bytes, minimum))
}

pub(super) struct View {
    minimum: Version,
    stub: PathBuf,
    source: PathBuf,
    source_id: FileIdentity,
    inputs: Vec<(PathBuf, FileIdentity)>,
    _stage: PrivateDir,
}

impl View {
    pub fn unchanged(&self) -> bool {
        FileIdentity::from_path(&self.source) == Some(self.source_id)
            && self
                .source
                .with_file_name("Foundation")
                .try_exists()
                .is_ok_and(|yes| !yes)
            && self
                .inputs
                .iter()
                .all(|(path, id)| FileIdentity::from_path(path) == Some(*id))
    }
}

// Read the whole string table, including indirect aliases. Reject LTO,
// auto-link options, Swift metadata and unfamiliar Mach-O load commands:
// none may introduce symbols after examining the explicit inputs.
fn native_object(bytes: &[u8]) -> Option<()> {
    use object::macho::{LC_BUILD_VERSION, LC_DYSYMTAB, LC_SEGMENT_64, LC_SYMTAB};
    use object::read::macho::MachOFile64;
    use object::{Object, ObjectKind, ObjectSection};
    let obj = MachOFile64::<object::LittleEndian>::parse(bytes).ok()?;
    if obj.kind() != ObjectKind::Relocatable {
        return None;
    }
    for section in obj.sections() {
        if section.segment_name().ok()? == Some("__LLVM")
            || section.name_bytes().ok()?.starts_with(b"__swift")
        {
            return None;
        }
    }
    let mut cmds = obj.macho_load_commands().ok()?;
    while let Some(c) = cmds.next().ok()? {
        if !matches!(
            c.cmd(),
            LC_SEGMENT_64 | LC_SYMTAB | LC_DYSYMTAB | LC_BUILD_VERSION
        ) {
            return None;
        }
    }
    Some(())
}

fn inspect(path: &Path, runtime: bool) -> Option<FileIdentity> {
    let file = store::open_regular(path).ok()?;
    let md = file.metadata().ok()?;
    if md.len() > 16 << 20 || runtime && (md.uid() != 0 || md.mode() & 0o022 != 0) {
        return None;
    }
    let mut bytes = Vec::with_capacity(md.len() as usize);
    file.take(md.len() + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 != md.len() || memchr::memmem::find(&bytes, b"_$s").is_some() {
        return None;
    }
    if !runtime {
        native_object(&bytes)?;
    }
    FileIdentity::from_metadata(&md)
}

fn eligible(args: &[String]) -> Option<Vec<&Path>> {
    let mut objects = Vec::new();
    let mut iter = args.iter().map(String::as_str);
    let mut arc = false;
    let mut foundation = false;
    while let Some(a) = iter.next() {
        match a {
            "-fobjc-arc" => arc = true,
            "-o" => {
                iter.next()?;
            }
            "-framework" if !foundation && iter.next()? == "Foundation" => foundation = true,
            "-O" | "-O0" | "-O1" | "-O2" | "-O3" | "-Os" | "-Oz" => {}
            _ if a.starts_with("-std=") => {}
            _ if !a.starts_with('-') && a.ends_with(".o") => objects.push(Path::new(a)),
            _ => return None,
        }
    }
    (arc && foundation && !objects.is_empty()).then_some(objects)
}

const FRAMEWORK: &str = "System/Library/Frameworks/Foundation.framework";

// Prepare a candidate while the driver resolves the link. Reconcile
// the actual deployment target and sysroot before using any of it.
pub(super) fn project(args: &[String], bin: &Path) -> Option<View> {
    let objects = eligible(args)?;
    if [
        "SDKROOT",
        "DYLD_FRAMEWORK_PATH",
        "DYLD_FALLBACK_FRAMEWORK_PATH",
        "FRAMEWORK_SEARCH_PATHS",
        "LIBRARY_PATH",
        "LIBRARY_SEARCH_PATHS",
        "LD_LIBRARY_PATH",
        "LD_CLASSIC",
    ]
    .iter()
    .any(|k| std::env::var_os(k).is_some())
    {
        return None;
    }
    let mut inputs = Vec::with_capacity(objects.len() + 1);
    for path in objects {
        inputs.push((path.to_owned(), inspect(path, false)?));
    }
    let root = super::default_sdk(bin)?;
    let dir = root.join(FRAMEWORK);
    if !root.ends_with("MacOSX.sdk") || dir.join("Foundation").try_exists().ok()? {
        return None;
    }
    let source = dir.join("Foundation.tbd");
    let resolved = source.canonicalize().ok()?;
    if !resolved.starts_with(dir.canonicalize().ok()?) {
        return None;
    }
    let file = store::open_regular(&resolved).ok()?;
    let md = file.metadata().ok()?;
    if md.uid() != 0 || md.mode() & 0o022 != 0 || !(1 << 20..=32 << 20).contains(&md.len()) {
        return None;
    }
    let id = FileIdentity::from_metadata(&md)?;
    let mut data = String::with_capacity(md.len() as usize);
    file.take(md.len() + 1).read_to_string(&mut data).ok()?;
    if data.len() as u64 != md.len()
        || FileIdentity::from_path(&source)? != id
        || !data.contains(
            "\ninstall-name:    '/System/Library/Frameworks/Foundation.framework/Versions/",
        )
    {
        return None;
    }
    let (bytes, minimum) = prune(&data)?;
    let stage = PrivateDir::new("tapi").ok()?;
    let dir = stage.path().join("Foundation.framework");
    store::create_private_dir_all(&dir).ok()?;
    let stub = dir.join("Foundation.tbd");
    store::create_private_file(&stub)
        .ok()?
        .write_all(&bytes)
        .ok()?;
    Some(View {
        minimum,
        stub,
        source,
        source_id: id,
        inputs,
        _stage: stage,
    })
}

impl View {
    pub fn bind(&mut self, argv: &[String]) -> Option<Vec<String>> {
        let at = argv.iter().position(|a| a == "-platform_version")?;
        let root = Path::new(argv.get(argv.iter().position(|a| a == "-syslibroot")? + 1)?);
        if argv.get(at + 1)? != "macos"
            || version(argv.get(at + 2)?)? < self.minimum
            || root.join(FRAMEWORK).join("Foundation.tbd") != self.source
        {
            return None;
        }
        let mut new = Vec::with_capacity(argv.len());
        new.push(argv.first()?.clone());
        let mut rest = argv[1..].iter();
        let mut objects = self.inputs.iter();
        let mut runtime = None;
        while let Some(arg) = rest.next() {
            let count = match arg.as_str() {
                "-framework" => {
                    if rest.next()? != "Foundation" {
                        return None;
                    }
                    new.push(self.stub.to_str()?.to_owned());
                    continue;
                }
                "-L/usr/local/lib" if !Path::new("/usr/local/lib").try_exists().ok()? => 0,
                "-dynamic" | "-demangle" | "-lobjc" | "-lc++" | "-lSystem" | "-O0" | "-O1"
                | "-O2" | "-O3" | "-Os" | "-Oz" => 0,
                "-mllvm" if rest.clone().next()? == "-enable-linkonceodr-outlining" => 1,
                "-lto_library" | "-arch" | "-o" | "-syslibroot" => 1,
                "-platform_version" => 3,
                _ if arg.ends_with(".o") && Path::new(arg) == objects.next()?.0 => 0,
                _ if arg.ends_with("/libclang_rt.osx.a") && runtime.is_none() => {
                    let path = PathBuf::from(arg);
                    runtime = Some((path.clone(), inspect(&path, true)?));
                    0
                }
                _ => return None,
            };
            new.push(arg.clone());
            for _ in 0..count {
                new.push(rest.next()?.clone());
            }
        }
        if objects.next().is_some() {
            return None;
        }
        self.inputs.push(runtime?);
        if !self.unchanged() {
            return None;
        }
        (new.len() < argv.len()).then_some(new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complete_expired_continuation_lines_are_omitted() {
        let header = "--- !tapi-tbd\ntbd-version:     4\nexports:\n  - targets:         [ arm64-macos ]\n    symbols:         [ _a,\n";
        let old = "                       '$ld$previous$/A$1.0$1$10.9$13.2$_$sFoo$', \n";
        let recent = "                       '$ld$previous$/A$$1$12.3$13.2.1$_x$', \n";
        let other =
            "                       '$ld$hide$os10.13$_z',\n                       _last ]\n...\n";
        let input = format!("{header}{old}{recent}{other}");
        let (projected, minimum) = prune(&input).unwrap();
        assert_eq!(minimum, (13, 2, 1));
        assert_eq!(projected, format!("{header}{other}").as_bytes());
        assert_eq!(expiry(old), Some((13, 2, 0)));
        for malformed in [
            old.replace("13.2", "13.2.0.0"),
            old.replace("13.2", "13.-1"),
            old.replace("13.2", "10.8"),
            old.replace("$_$sFoo$", "$$"),
            old.replace("$_$sFoo$", "$_a$', '_b$"),
            old.replace("$',", "$' ]"),
        ] {
            assert_eq!(prune(&format!("{header}{malformed}{other}")), None);
        }
        assert_eq!(prune(&input.replace("symbols:", "objc-classes:")), None);
        assert_eq!(prune(&format!("{input}{input}")), None);
        assert_eq!(prune(&input.replace("exports:", "reexports:")), None);
        assert_eq!(
            prune(&input.replace("version:     4", "version:     5")),
            None
        );
    }

    #[test]
    fn only_whole_swift_export_lines_can_be_skipped() {
        assert!(swift_exports("    '_$s10FoundationE', '_$s7Foo_bar',  "));
        for mixed in [
            "'_$sX', _export,",
            "'_$sX', '_$sMore' ]",
            "'_$sX', '$ld$hide$_foo',",
            "'_$sX', '_$c',",
            "'_$s',",
        ] {
            assert!(!swift_exports(mixed), "{mixed}");
        }
    }

    #[test]
    fn custom_search_paths_and_non_arc_links_use_the_original_command() {
        let ok = [
            "-fobjc-arc",
            "-O2",
            "a.o",
            "-framework",
            "Foundation",
            "-o",
            "app",
        ]
        .map(String::from);
        assert!(eligible(&ok).is_some());
        assert!(eligible(&ok[1..]).is_none());
        assert!(eligible(&ok[..3]).is_none());
        assert!(eligible(&[&ok[..], &ok[3..5]].concat()).is_none());
        for extra in [
            "-Fproject",
            "-Llocal",
            "-isysroot",
            "-weak_framework",
            "-Wl,-map,log",
            "--ld-path=ld64.lld",
            "input.a",
        ] {
            let mut custom = ok.to_vec();
            custom.push(extra.to_owned());
            assert!(eligible(&custom).is_none());
        }
    }
}
