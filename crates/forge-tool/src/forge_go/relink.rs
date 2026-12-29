//! Incremental internal PIE links. Go's main archive embeds its action ID
//! twice, even if a source edit did not change any code or debug info.
//! Reuse an identical layout, optionally replacing verified non-relocated
//! MOVZ or MOVK immediates or a same-sized string literal through a live
//! relocation, including verified inline uses of its final byte.
//! All dependencies and all other object bytes must match.
//! cmd/go still assigns the final content ID and signs the executable.
//! See Go 1.27 cmd/link/internal/ld and cmd/go/internal/work/buildid.go.
mod goobj;
mod immediate;
mod literal;

use super::{MARK_ENV, NEXT_TOOLEXEC_ENV, SCOPE_ENV, STAGE_DIR, STORE_ENV, VERSION_ENV, env_var, exit_code, note};
use crate::arm64_link::Immediates;
use crate::hash::Hasher;
use crate::ir_front_end::program_digest;
use crate::sha256::Sha256;
use crate::store::{self, FileIdentity};
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime};

const MAX: u64 = 16 << 20;
const ID: usize = 83;
const ALLOW: &str = "__FORGE_GO_RELINK";

// Only versions with verified linker, archive and signing layouts. Each
// selected toolchain still has a separate cache identity.
pub(super) fn supported(version: &str) -> bool {
    matches!(version, "go1.27.4" | "go1.27.5")
}

/// Only add a tool wrapper to an ordinary cache-mode build for a
/// directly installed local driver with the supported linker.
pub(super) fn stock(args: &[String], flags: &str) -> bool {
    eligible(args, flags) && super::probes::stock_root().is_some()
}

/// Keep cache mode on the original compiler. As in the native
/// driver, adjust only its GC policy, never the application's environment.
pub(super) fn stock_heap(cmd: &mut Command, args: &[String]) {
    if env_var(ALLOW).as_deref() != Some("stock")
        || env_var(NEXT_TOOLEXEC_ENV).is_some()
        || env_var("GOGC").is_some()
        || env_var("GOMEMLIMIT").is_some()
        || env_var("GODEBUG").is_some()
        || env_var("GOOS").as_deref() != Some("darwin")
        || env_var("GOARCH").as_deref() != Some("arm64")
        || env_var("GOTOOLDIR").is_none_or(|dir| Path::new(&dir).join("compile") != cmd.get_program())
        || super::goversion(args) != Some("go1.27.5")
        || !args.iter().any(|a| a == "-std")
    {
        return;
    }
    let runtime = args.windows(2).any(|p| p[0] == "-p" && p[1] == "runtime");
    cmd.env("GOGC", "off").env("GOMEMLIMIT", if runtime { "768MiB" } else { "240MiB" });
}

pub(super) fn configure(cmd: &mut Command, args: &[String], flags: &str, enabled: bool, stock: bool) {
    cmd.env_remove(ALLOW).env_remove(super::overlay::driver::LINK_ID);
    if enabled && eligible(args, flags) && !env::vars_os().any(|(k, _)| k.as_encoded_bytes().starts_with(b"DYLD_")) {
        cmd.env(ALLOW, if stock { "stock" } else { "forge" });
        if stock {
            super::overlay::register_local_driver();
        }
        super::overlay::driver::configure(cmd, stock);
    }
}

fn eligible(args: &[String], flags: &str) -> bool {
    // In particular, never serve an explicit -a rebuild, a custom tool
    // chain, -work, -race, PGO, coverage or linker flags.
    if args.first().is_none_or(|a| a != "build") || !flags.split_whitespace().all(|s| s.starts_with("-p=")) {
        return false;
    }
    let mut args = args[1..].iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "-trimpath" | "-buildvcs=false" | "-mod=readonly" => (),
            "-p" if args.next().is_some_and(|n| n.parse::<u32>().is_ok_and(|j| j > 0)) => (),
            "-o" if args.next().is_some() => (),
            // A cmd/go timing trace observes this action but adds no linker inputs.
            _ if a.starts_with("-debug-trace=") || !a.starts_with('-') => (),
            _ => return false,
        }
    }
    true
}

fn valid_id(id: &str) -> bool {
    id.len() == ID
        && id.split('/').all(|field| field.len() == 20 && field.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_')))
        && id.as_bytes()[..20] == id.as_bytes()[63..]
}

// Only the first field of the two Go object headers may differ. Never
// substitute in arbitrary data (including string literals and go:embed).
fn archive(bytes: &mut [u8], id: &str, version: &str) -> Option<[usize; 2]> {
    bytes.strip_prefix(b"!<arch>\n")?;
    let header_prefix = format!("go object darwin arm64 {version} ");
    let total = bytes.len();
    let mut ids = [0; 2];
    let mut left = &mut bytes[8..];
    for (name, at) in ["__.PKGDEF", "_go_.o"].into_iter().zip(&mut ids) {
        let start = total - left.len() + 60;
        let (header, rest) = left.split_at_mut_checked(60)?;
        if std::str::from_utf8(&header[..16]).ok()?.trim_end() != name || &header[58..] != b"`\n" {
            return None;
        }
        let size: usize = std::str::from_utf8(&header[48..58]).ok()?.trim().parse().ok()?;
        let (body, next) = rest.split_at_mut_checked(size)?;
        let newline = memchr::memchr(b'\n', body)?;
        if !body[..newline].starts_with(header_prefix.as_bytes()) {
            return None;
        }
        let line = body.get_mut(newline + 1..)?;
        line.strip_prefix(b"build id \"")?;
        let line = &mut line[10..];
        if line.get(..41)? != &id.as_bytes()[21..62] || line.get(41..43)? != b"\"\n" {
            return None;
        }
        *at = start + newline + 11;
        line[..20].fill(0);
        left = next.get_mut(size % 2..)?;
    }
    left.is_empty().then_some(ids)
}

fn sha(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finish()
}

fn uuid(id: &str) -> [u8; 16] {
    // cmd/internal/hash.Sum32 and ld.uuidFromHash.
    let mut value: [u8; 16] = sha(id.as_bytes())[..16].try_into().unwrap();
    value[0] ^= 255;
    value[6] = (value[6] & 15) | 0x30;
    value[8] = (value[8] & 63) | 0x80;
    value
}

fn le(b: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?) as usize)
}
fn be(b: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_be_bytes(b.get(i..i + 4)?.try_into().ok()?) as usize)
}

// A Go internal link has the UUID on the first page, the build ID
// at the start of __text, and one ad-hoc SHA-256 CodeDirectory.
// Re-emit these two pages and any edited code pages exactly as cmd/link.
fn rebind(data: &mut [u8], old: &str, new: &str, edits: &[(usize, u8)]) -> Option<()> {
    if !valid_id(old)
        || !valid_id(new)
        || le(data, 0)? != 0xfeedfacf
        || le(data, 4)? != 0x0100000c
        || le(data, 12)? != 2
        || data.get(4096..4112)? != b"\xff Go build ID: \""
        || data.get(4112..4112 + ID)? != old.as_bytes()
        || data.get(4112 + ID..4116 + ID)? != b"\"\n \xff"
    {
        return None;
    }
    let (mut offset, mut u, mut sig) = (32, None, None);
    for _ in 0..le(data, 16)? {
        let size = le(data, offset + 4)?;
        if size < 8 || offset + size > 4096 {
            return None;
        }
        match le(data, offset)? {
            0x1b if size == 24 && u.is_none() => u = Some(offset + 8),
            0x1d if size == 16 && sig.is_none() => sig = Some((le(data, offset + 8)?, le(data, offset + 12)?)),
            0x1b | 0x1d => return None,
            _ => (),
        }
        offset += size;
    }
    let u = u?;
    let (end, len) = sig?;
    if data.get(u..u + 16)? != uuid(old) || end < 8192 || end + len != data.len() {
        return None;
    }
    let (image, signature) = data.split_at_mut(end);
    if be(signature, 0)? != 0xfade0cc0 || be(signature, 4)? != len || be(signature, 8)? != 1 || be(signature, 12)? != 0 || be(signature, 16)? != 20 {
        return None;
    }
    let directory = signature.get_mut(20..)?;
    let pages = end.div_ceil(4096);
    if be(directory, 0)? != 0xfade0c02
        || be(directory, 4)? != directory.len()
        || be(directory, 8)? != 0x20400
        || be(directory, 12)? != 0x20002
        || be(directory, 16)? != 94
        || be(directory, 20)? != 88
        || be(directory, 24)? != 0
        || be(directory, 28)? != pages
        || be(directory, 32)? != end
        || directory.get(36..40)? != [32, 2, 0, 12]
        || directory.get(88..94)? != b"a.out\0"
        || directory.len() != 94 + 32 * pages
    {
        return None;
    }
    if edits.is_empty() != (old.as_bytes()[42..62] == new.as_bytes()[42..62]) || edits.iter().any(|&(at, _)| at < 4116 + ID || at >= end) {
        return None;
    }
    let mut changed = vec![0, 1];
    changed.extend(edits.iter().map(|(at, _)| at / 4096));
    changed.sort_unstable();
    changed.dedup();
    let slot = |page: usize| 94 + page * 32..94 + (page + 1) * 32;
    let range = |page: usize| page * 4096..end.min((page + 1) * 4096);
    for &page in &changed {
        if directory.get(slot(page))? != sha(image.get(range(page))?) {
            return None;
        }
    }
    image[u..u + 16].copy_from_slice(&uuid(new));
    image[4112..4112 + ID].copy_from_slice(new.as_bytes());
    for &(at, byte) in edits {
        image[at] = byte;
    }
    for page in changed {
        directory[slot(page)].copy_from_slice(&sha(&image[range(page)]));
    }
    Some(())
}

fn small(path: &Path, limit: u64) -> Option<Vec<u8>> {
    let file = fs::File::options().read(true).custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW).open(path).ok()?;
    let md = file.metadata().ok()?;
    if !md.is_file() || md.len() > limit {
        return None;
    }
    let mut data = Vec::with_capacity(md.len() as usize);
    file.take(limit + 1).read_to_end(&mut data).ok()?;
    (data.len() as u64 == md.len()).then_some(data)
}

fn defaults(args: &[String]) -> Option<(&str, &[String])> {
    let [first, rest @ ..] = args else { return Some(("", args)) };
    if !first.starts_with("-X") {
        return Some(("", args));
    }
    // cmd/go supplies the compatibility defaults for the module's
    // language version. They affect the image and belong in its key.
    let values = first.strip_prefix("-X=runtime.godebugDefault=")?;
    if values.is_empty() || values.len() > 4096 || !values.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'=' | b',' | b'-')) {
        return None;
    }
    Some((first, rest))
}

/// A link with any fresh archive always runs the real linker. Capture all
/// source identities before starting it; only the later cache record uses
/// the identities of the byte-identical copies in the staging directory.
type Fresh = std::collections::BTreeMap<PathBuf, FileIdentity>;
type Staged = std::collections::BTreeMap<PathBuf, (PathBuf, FileIdentity)>;

fn stamp(path: &Path, now: SystemTime) -> Option<FileIdentity> {
    let md = fs::symlink_metadata(path).ok()?;
    let id = FileIdentity::from_metadata(&md)?;
    (md.is_file() && id.settled(now)).then_some(id)
}

fn staged_copy(stage: &Path, original: &Path, size: u64) -> Option<(PathBuf, FileIdentity)> {
    let bytes = small(original, size.min(64 << 20))?;
    let id = crate::sha256::hex_of(&bytes);
    let path = stage.join(&id[..2]).join(&id);
    let mut copy = store::open_regular(&path).ok()?;
    let file = FileIdentity::from_metadata(&copy.metadata().ok()?)?;
    if file.len != size {
        return None;
    }
    let mut buf = [0; 32 << 10];
    for part in bytes.chunks(buf.len()) {
        copy.read_exact(&mut buf[..part.len()]).ok()?;
        if *part != buf[..part.len()] {
            return None;
        }
    }
    Some((path, file))
}

fn verify_copies(stage: &Path, fresh: &Fresh) -> Option<Staged> {
    let mut verified = Staged::new();
    for (path, id) in fresh {
        let (copy, file) = staged_copy(stage, path, id.len)?;
        let now = SystemTime::now();
        if stamp(&copy, now)? != file || stamp(path, now)? != *id {
            return None;
        }
        verified.insert(path.clone(), (copy, file));
    }
    Some(verified)
}

struct Link<'a> {
    linker: PathBuf,
    output: &'a Path,
    id: &'a str,
    slot: PathBuf,
    inputs: String,
    key: String,
    layout: String,
    version: String,
    main: Vec<u8>,
    deps: Vec<PathBuf>,
    stage: PathBuf,
    fresh: Fresh,
    words: Option<Immediates>,
}

impl<'a> Link<'a> {
    fn parse(tool: &Path, args: &'a [String], verified: Option<&Staged>) -> Option<Self> {
        let [o, output, import, cfg, tail @ ..] = args else { return None };
        let (godebug, tail) = defaults(tail)?;
        let [mode, build, ext, main] = tail else { return None };
        let version = env_var("GOVERSION")?;
        if !supported(&version) {
            return None;
        }
        let tag = match env_var(ALLOW)?.as_str() {
            "forge" if env_var(VERSION_ENV)? == version => env_var(MARK_ENV)?,
            "stock" if env_var(MARK_ENV).is_none() && env_var(VERSION_ENV).is_none() => "stock".into(),
            _ => return None,
        };
        if o != "-o"
            || import != "-importcfg"
            || mode != "-buildmode=pie"
            || !matches!(ext.as_str(), "-extld=cc" | "-extld=clang")
            || env_var(NEXT_TOOLEXEC_ENV).is_some()
            || env_var("GOOS")? != "darwin"
            || env_var("GOARCH")? != "arm64"
            || !matches!(env_var("CGO_ENABLED")?.as_str(), "0" | "1")
            || env_var("GO_EXTLINK_ENABLED").is_some_and(|s| s != "0")
            || env_var("GOFIPS140")? != "off"
            || env_var("GOEXPERIMENT").is_some()
            || tool != Path::new(&env_var("GOTOOLDIR")?).join("link")
        {
            return None;
        }
        // Without -trimpath, cmd/link embeds GOROOT and also looks for
        // installed libraries there. Bind the former below and bypass
        // reuse if the latter could contribute extra dependencies.
        if let Some(root) = env_var("GOROOT") {
            let root = Path::new(&root);
            if !root.is_absolute() || root.join("pkg/tool/darwin_arm64/link") != tool || root.join("pkg/darwin_arm64").try_exists().ok()? {
                return None;
            }
        }
        let id = build.strip_prefix("-buildid=")?;
        if !valid_id(id) {
            return None;
        }
        let output = Path::new(output);
        let work = Path::new(cfg).parent()?;
        if !work.is_absolute() || work.join("exe/a.out") != output || work.join("importcfg.link") != Path::new(cfg) {
            return None;
        }
        let stage = PathBuf::from(env::var_os("GOCACHE")?).join(STAGE_DIR);
        if !stage.is_absolute() {
            return None;
        }
        // Reject large or unrecognized main archives before digesting the
        // linker or inspecting the package graph.
        let mut bytes = small(Path::new(main), MAX)?;
        let mut main_bytes = if bytes.len() <= 1 << 20 { bytes.clone() } else { Vec::new() };
        let ids = archive(&mut bytes, id, &version)?;
        let words = if let Some((code, protected)) = immediate::entry(&bytes, ids, id) {
            // Keep the verified archive for literal edits independently
            // of whether main also contains a MOVZ or MOVK.
            let words = Immediates::mask_with_movk(&mut bytes[code], &protected);
            if words.is_some() {
                for at in ids {
                    bytes[at..at + 41].fill(0);
                }
            }
            words
        } else {
            main_bytes.clear();
            None
        };
        let mut h = Hasher::derive_key("forge go darwin internal pie layout v5");
        h.field([u8::from(words.is_some())]);
        h.field(&tag);
        h.field(ext);
        h.field(godebug);
        h.field(env_var(STORE_ENV)?);
        h.field(env_var(SCOPE_ENV).unwrap_or_default());
        h.field(tool.as_os_str().as_encoded_bytes());
        let linker = if tag != "stock" { super::overlay::driver::linker() } else { None }.unwrap_or_else(|| tool.to_owned());
        h.field(program_digest(&linker)?);
        let mut settings: Vec<_> =
            env::vars_os().filter(|(k, _)| k.as_encoded_bytes().starts_with(b"GO") || k.as_encoded_bytes().starts_with(b"CGO")).collect();
        settings.sort_unstable();
        for (k, v) in settings {
            h.field(k.as_encoded_bytes());
            h.field(v.as_encoded_bytes());
        }
        h.field([]);
        let layout = crate::hash::hex_of(&bytes);
        let cfg = String::from_utf8(small(Path::new(cfg), 1 << 20)?).ok()?;
        let (first, deps) = cfg.split_once('\n')?;
        let (pkg, path) = first.strip_prefix("packagefile ")?.split_once('=')?;
        if path != main || pkg.is_empty() || !deps.contains("modinfo ") {
            return None;
        }
        h.field(pkg);
        let header = h.hex();
        let fingerprint = || {
            let mut h = Hasher::derive_key("forge go darwin internal pie dependencies v1");
            h.field(&header);
            h
        };
        // Compare real linker inputs across the call even on a cold link.
        // The reusable key substitutes only proven cache copies.
        let (mut original, mut cached) = (fingerprint(), fingerprint());
        let now = SystemTime::now();
        let mut packages = Vec::new();
        let mut fresh = Fresh::new();
        let mut budget = 512u64 << 20;
        for line in deps.lines() {
            if line.starts_with("modinfo ") {
                original.field(line);
                cached.field(line);
                continue;
            }
            let (package, path) = line.strip_prefix("packagefile ")?.split_once('=')?;
            if package == "runtime/cgo" {
                return None;
            }
            let path = Path::new(path);
            let name = path.file_name()?.to_str()?;
            let id = stamp(path, now)?;
            original.field(package);
            original.field(path.as_os_str().as_encoded_bytes());
            original.field(id.stamp_string());
            let (path, file) = if store::valid_blob_id(name) && stage.join(&name[..2]).join(name) == path {
                (path.to_owned(), id)
            } else {
                let parent = path.parent()?;
                let number = parent.file_name()?.to_str()?.strip_prefix('b')?;
                if name != "_pkg_.a" || parent.parent()? != work.parent()? || number.is_empty() || !number.bytes().all(|n| n.is_ascii_digit()) {
                    return None;
                }
                budget = budget.checked_sub(id.len)?;
                fresh.insert(path.to_owned(), id);
                if let Some(known) = verified {
                    let (copy, copy_id) = known.get(path)?;
                    if stamp(copy, now)? != *copy_id {
                        return None;
                    }
                    (copy.clone(), *copy_id)
                } else {
                    (path.to_owned(), id)
                }
            };
            cached.field(package);
            cached.field(path.as_os_str().as_encoded_bytes());
            cached.field(file.stamp_string());
            packages.push(path);
        }
        let mut slot = Hasher::derive_key("forge go recent link");
        slot.field(env::current_dir().ok()?.as_os_str().as_encoded_bytes());
        slot.field(pkg);
        slot.field([u8::from(tag == "stock")]);
        slot.field(env_var(SCOPE_ENV).unwrap_or_default());
        let slot = stage.join("tmp").join(format!("link-{}", slot.hex()));
        Some(Self {
            linker,
            output,
            id,
            slot,
            inputs: original.hex(),
            key: cached.hex(),
            layout,
            version,
            main: main_bytes,
            deps: packages,
            stage,
            fresh,
            words,
        })
    }

    fn immediates(&self, image: &[u8]) -> Option<Vec<(usize, u8)>> {
        let mut edits = Vec::new();
        if let Some(words) = &self.words {
            for (at, word) in words.changes(image, b"_main.main")? {
                edits.extend((at..).zip(word.to_le_bytes()));
            }
        }
        Some(edits)
    }

    fn emit(&self) -> Option<()> {
        let mut bytes = small(&self.slot, MAX + (1 << 20) + 256)?;
        let (digest, body) = bytes.split_at_mut_checked(32)?;
        if blake3::hash(body).as_bytes() != digest {
            return None;
        }
        let (key, body) = body.split_at_mut_checked(64)?;
        if key != self.key.as_bytes() {
            return None;
        }
        let (layout, body) = body.split_at_mut_checked(64)?;
        let (old, body) = body.split_at_mut_checked(ID)?;
        let old = std::str::from_utf8(old).ok()?;
        let size = le(body, 0)?;
        if !valid_id(old) || size > 1 << 20 {
            return None;
        }
        let (prev, image) = body.get_mut(4..)?.split_at_mut_checked(size)?;
        let edits = if layout == self.layout.as_bytes() {
            self.immediates(image)?
        } else {
            literal::changes(prev, &self.main, old, self.id, &self.version, image, &self.deps)?
        };
        rebind(image, old, self.id, &edits)?;
        let mut f = fs::File::options().write(true).create_new(true).mode(0o775).open(self.output).ok()?;
        if f.write_all(image).is_err() {
            drop(f);
            let _ = fs::remove_file(self.output);
            return None;
        }
        Some(())
    }

    // A single sealed entry per directory, package and scope. The helper
    // removes old files under stage/tmp on its existing daily pass.
    fn save(&self) -> Option<()> {
        let mut image = small(self.output, MAX)?;
        let edits = self.immediates(&image)?;
        rebind(&mut image, self.id, self.id, &edits)?;
        let length = u32::try_from(self.main.len()).ok()?.to_le_bytes();
        let fields = [self.key.as_bytes(), self.layout.as_bytes(), self.id.as_bytes(), &length, &self.main, &image];
        let mut h = blake3::Hasher::new();
        for field in fields {
            h.update(field);
        }
        let tmp = store::temp_sibling(&self.slot);
        let mut f = store::with_private_parent(&tmp, || store::create_private_file(&tmp)).ok()?;
        let result = (|| -> io::Result<()> {
            f.write_all(h.finalize().as_bytes())?;
            for field in fields {
                f.write_all(field)?;
            }
            fs::rename(&tmp, &self.slot)
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result.ok()
    }
}

pub(super) fn link(tool: &Path, args: &[String], stats: Option<&Path>) -> Option<i32> {
    let started = Instant::now();
    let link = Link::parse(tool, args, None)?;
    if link.fresh.is_empty() && link.emit().is_some() {
        if let Some(stats) = stats {
            note(stats, "actions.log", &format!("relink\t{}\n", started.elapsed().as_millis()));
        }
        return Some(0);
    }
    // Reading the large archives is needed only for a future cache hit.
    // Overlap it with the real link. Loss of a proof just skips the save.
    let run = || crate::child::output(Command::new(&link.linker).args(args)).ok();
    let (out, verified) = if link.fresh.is_empty() {
        (run(), Some(Staged::new()))
    } else {
        std::thread::scope(|s| {
            let proof = std::thread::Builder::new().spawn_scoped(s, || verify_copies(&link.stage, &link.fresh));
            (run(), proof.ok().and_then(|task| task.join().ok().flatten()))
        })
    };
    let out = out?;
    if out.status.success()
        && out.stderr.is_empty()
        && out.stdout.is_empty()
        && let Some(verified) = verified
        && let Some(after) = Link::parse(tool, args, Some(&verified))
        && after.fresh == link.fresh
        && after.inputs == link.inputs
        && after.layout == link.layout
        && after.words == link.words
        && after.main == link.main
    {
        after.save();
    }
    let _ = io::stderr().write_all(&out.stderr);
    let _ = io::stdout().write_all(&out.stdout);
    let code = exit_code(out.status);
    if let Some(stats) = stats {
        note(stats, "actions.log", &format!("link\t{}\n", started.elapsed().as_millis()));
    }
    Some(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn build_id(action: char) -> String {
        let field = action.to_string().repeat(20);
        format!("{field}/{field}/{}/{field}", "z".repeat(20))
    }

    fn package(id: &str, data: &str) -> Vec<u8> {
        let mut bytes = b"!<arch>\n".to_vec();
        for name in ["__.PKGDEF", "_go_.o"] {
            let body = format!("go object darwin arm64 go1.27.4 GOARM64=v8.0\nbuild id \"{}\"\n{data}", &id[21..62]);
            write!(bytes, "{name:<48}{:<10}`\n{body}", body.len()).unwrap();
            if !body.len().is_multiple_of(2) {
                bytes.push(0)
            }
        }
        bytes
    }

    #[test]
    fn only_an_identical_staged_archive_can_stand_for_a_work_file() {
        let root = crate::private_tmp::PrivateDir::new("go-staged-archive").unwrap();
        let original = root.path().join("_pkg_.a");
        let body = vec![b'a'; 128 * 1024 + 1];
        let size = body.len() as u64;
        fs::write(&original, &body).unwrap();
        let name = crate::sha256::hex_of(&body);
        let stage = root.path().join("stage");
        let path = stage.join(&name[..2]).join(&name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let check = || staged_copy(&stage, &original, size);
        assert!(check().is_none());
        fs::write(&path, &body).unwrap();
        assert_eq!(check().unwrap().0, path);
        fs::write(&path, &body[1..]).unwrap();
        assert!(check().is_none());
        let mut other = body;
        other[size as usize - 1] = b'b';
        fs::write(&path, other).unwrap();
        assert!(check().is_none());
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&original, &path).unwrap();
        assert!(check().is_none());
    }

    #[test]
    fn a_replaced_archive_aborts_the_link_receipt_even_with_identical_bytes() {
        let work = crate::private_tmp::PrivateDir::new("go-fresh-archive").unwrap();
        let original = work.path().join("_pkg_.a");
        let body = b"example archive";
        let name = crate::sha256::hex_of(body);
        let stage = work.path().join("stage");
        let copy = stage.join(&name[..2]).join(&name);
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::write(&original, body).unwrap();
        fs::write(&copy, body).unwrap();
        let before = FileIdentity::from_path(&original).unwrap();
        let inputs = Fresh::from([(original.clone(), before)]);
        let verified = verify_copies(&stage, &inputs).unwrap();
        let replacement = work.path().join("replacement");
        fs::write(&replacement, body).unwrap();
        fs::rename(&replacement, &copy).unwrap();
        assert_ne!(stamp(&copy, SystemTime::now()), Some(verified[&original].1));
        fs::write(&replacement, body).unwrap();
        fs::rename(&replacement, &original).unwrap();
        assert!(verify_copies(&stage, &inputs).is_none());
    }

    #[test]
    fn only_the_main_action_in_the_two_headers_is_variable() {
        let a = build_id('a');
        let b = build_id('b');
        let mut first = package(&a, &a);
        let mut second = package(&b, &a);
        assert_ne!(first, second);
        assert!(archive(&mut first.clone(), &a, "go1.27.5").is_none());
        assert!(!supported("go1.27.50") && !supported("go1.28rc1"));
        assert!(archive(&mut first.clone(), &b, "go1.27.4").is_none());
        for n in 0..first.len() {
            assert!(archive(&mut first[..n].to_vec(), &a, "go1.27.4").is_none());
        }
        archive(&mut first, &a, "go1.27.4").unwrap();
        archive(&mut second, &b, "go1.27.4").unwrap();
        assert_eq!(first, second);
        let mut changed = package(&b, &b);
        archive(&mut changed, &b, "go1.27.4").unwrap();
        assert_ne!(first, changed);
        let mut extra = package(&b, "more");
        extra.push(0);
        assert!(archive(&mut extra, &b, "go1.27.4").is_none());
        assert!(!valid_id(&b.replace('/', "x")));
        assert!(rebind(&mut [0; 5000], &a, &b, &[]).is_none());
    }

    #[test]
    fn only_a_generated_godebug_default_precedes_the_pie_options() {
        let options = |first: &str| {
            let a = [first, "-buildmode=pie", "-buildid=x", "-extld=cc", "main.a"].map(String::from);
            defaults(&a).map(|(key, rest)| (key.to_owned(), rest.len()))
        };
        let generated = "-X=runtime.godebugDefault=panicnil=1,randseednop=0";
        assert_eq!(options(generated), Some((generated.into(), 4)));
        assert_eq!(options("-X=main.Version=1"), None);
        assert_eq!(options("-X=runtime.godebugDefault=123 -work"), None);
        assert_eq!(options("-X=runtime.godebugDefault="), None);
        assert_eq!(defaults(&[]), Some(("", &[][..])));
    }

    #[test]
    fn forced_rebuilds_and_external_tool_options_use_the_regular_linker() {
        let enabled = |arg: &str, flags: &str| eligible(&["build".into(), "-trimpath".into(), arg.into(), ".".into()], flags);
        assert!(enabled("-buildvcs=false", "-p=1"));
        assert!(enabled("-mod=readonly", ""));
        assert!(eligible(&["build".into(), "-p".into(), "2".into(), ".".into()], ""));
        assert!(!eligible(&["build".into(), "-p".into(), "-work".into(), ".".into()], ""));
        assert!(eligible(&["build".into(), "-o".into(), "app".into(), "main.go".into()], ""));
        for arg in ["-a", "-work", "-ldflags=-w", "-toolexec=other", "-race", "-overlay=x", "-cover"] {
            assert!(!enabled(arg, ""));
            assert!(!enabled("-buildvcs=false", arg));
        }
    }
}
