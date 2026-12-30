//! A single large leading include can dominate the cost of editing a small
//! C++ source. Let Clang serialize just that prefix. No header list, file
//! timestamp or preamble is ever enough to restore an object: the current
//! invocation must emit exactly the same LLVM module.
//!
//! Replay the prefix with the real driver on every lookup, including defines,
//! include directives and system dependencies. At creation, close the virtual
//! filesystem over private copies of those bytes. The closed replay must
//! reproduce both streams before Clang may build a PCH from that snapshot.
//! This also excludes an include that appears only during PCH construction.

use super::{
    Compile, CompilerInfo, Emitted, Job, Key, Lang, Miss, Store, explain, flags, listed_files,
};
use crate::hash::Hasher;
use crate::native_objects as native;
use crate::private_tmp::PrivateDir;
use crate::store::{self, FileIdentity};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime};

// Keep small compiles, custom drivers, requests for dependency files and
// inputs with additional implicit headers on the ordinary path.
const LARGE_HEADER: u64 = 1 << 20;
const MAX_INPUT: u64 = 128 << 20;
const MAX_PCH: u64 = 256 << 20;

fn plain(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
}

fn prefix<'a>(c: &Compile, source: &'a str) -> Option<&'a str> {
    // A stdin prefix and a bare source have the same quote search directory.
    // The line control directive also preserves __BASE_FILE__ in headers.
    if !plain(&c.source)
        || c.source.starts_with('-')
        || c.debug
        || c.dep.is_some()
        || !c.pch.is_empty()
    {
        return None;
    }
    let (line, _) = source.split_once('\n')?;
    let name = line.trim().strip_prefix("#include \"")?.strip_suffix('"')?;
    if !plain(name) || matches!(name, "." | "..") {
        return None;
    }
    if !flags(&c.options).all(|(flag, value)| match flag {
        "-O1" | "-O2" | "-O3" | "-Os" | "-Oz" | "-fPIC" | "-fpic" | "-pthread" | "-DNDEBUG" => true,
        "-I" => value.is_some(),
        _ => {
            flag.starts_with("-I") || flag.starts_with("-std=c++") || flag.starts_with("-std=gnu++")
        }
    }) {
        return None;
    }
    let large = std::iter::once(PathBuf::from(name))
        .chain(c.include_dirs.iter().map(|dir| Path::new(dir).join(name)))
        .find_map(|path| fs::metadata(path).ok())?;
    (large.is_file() && large.len() >= LARGE_HEADER).then(|| &source[..line.len() + 1])
}

fn read(path: &Path, max: u64) -> Option<Vec<u8>> {
    let mut file = store::open_regular(path).ok()?;
    let size = file.metadata().ok()?.len();
    if size > max {
        return None;
    }
    let mut bytes = Vec::with_capacity(size as usize);
    Read::by_ref(&mut file)
        .take(max + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() as u64 == size).then_some(bytes)
}

struct Input {
    path: PathBuf,
    id: FileIdentity,
    modified: SystemTime,
    bytes: Vec<u8>,
}

struct Prefix<'a> {
    job: &'a Job,
    c: &'a Compile,
    stage: &'a PrivateDir,
    cwd: &'a Path,
}

impl Prefix<'_> {
    fn command(&self, frozen: bool, deps: &str) -> Option<Command> {
        let mut cmd = super::compiler_command(&self.job.clang);
        let dir = self.stage.path();
        cmd.env_remove("PWD")
            .args(&self.c.options)
            .args([
                "-x",
                "c++-header",
                "-Wdate-time",
                "-MD",
                "-MT",
                super::DEPS_TARGET,
                "-MF",
            ])
            .arg(dir.join(deps))
            .stdin(fs::File::open(dir.join("prefix")).ok()?);
        if frozen {
            cmd.arg("-ivfsoverlay").arg(dir.join("files.json"));
        }
        Some(cmd)
    }

    fn replay(&self, frozen: bool) -> Option<(Vec<u8>, Vec<PathBuf>)> {
        // Only look for clock expansions in this probe, including those
        // in system headers. Building and using the PCH still check normal
        // diagnostics without exposing unrelated system header warnings.
        let out = crate::child::output(self.command(frozen, "deps")?.args([
            "-Wno-everything",
            "-Wsystem-headers",
            "-Wdate-time",
            "-E",
            "-dD",
            "-dI",
            "-",
        ]))
        .ok()?;
        if !out.status.success() || !out.stderr.is_empty() {
            return None;
        }
        let deps = listed_files(&fs::read(self.stage.path().join("deps")).ok()?)?;
        (!deps.is_empty() && deps.len() <= native::MAX_DIRECT_INCLUDED)
            .then_some((out.stdout, deps))
    }

    fn snapshot(&self, paths: &[PathBuf], h: &mut Hasher) -> Option<Vec<Input>> {
        let mut remaining = MAX_INPUT;
        let mut files = Vec::with_capacity(paths.len());
        for path in paths {
            let path = self.cwd.join(path);
            let mut file = store::open_nonblocking(&path, false).ok()?;
            let md = file.metadata().ok()?;
            let id = FileIdentity::from_metadata(&md)?;
            remaining = remaining.checked_sub(id.len)?;
            let mut bytes = Vec::with_capacity(id.len as usize);
            Read::by_ref(&mut file)
                .take(id.len + 1)
                .read_to_end(&mut bytes)
                .ok()?;
            if bytes.len() as u64 != id.len
                || FileIdentity::from_file(&file)? != id
                || native::names_the_clock(&bytes)
                || memchr::memmem::find(&bytes, b"__TIMESTAMP__").is_some()
            {
                return None;
            }
            h.field(path.as_os_str().as_encoded_bytes());
            h.field(id.stamp_string());
            h.field(&bytes);
            files.push(Input {
                path,
                id,
                modified: md.modified().ok()?,
                bytes,
            });
        }
        Some(files)
    }

    fn build(
        &self,
        inputs: &[Input],
        observed: &(Vec<u8>, Vec<PathBuf>),
        pch: &Path,
    ) -> Option<()> {
        let dir = self.stage.path();
        let mut copies = HashMap::new();
        let mut roots = Vec::with_capacity(inputs.len());
        for input in inputs {
            // Aliases must still designate one file for #pragma once.
            let name = format!("h{}", copies.len());
            let copy = match copies.entry((input.id.dev, input.id.ino)) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let mut file = self.stage.create_file(&name).ok()?;
                    file.write_all(&input.bytes).ok()?;
                    file.set_modified(input.modified).ok()?;
                    e.insert(dir.join(name))
                }
            };
            roots.push(serde_json::json!({
                "type": "file", "name": input.path.to_str()?, "external-contents": copy.to_str()?
            }));
        }
        let vfs = serde_json::json!({
            "version": 0, "fallthrough": false, "use-external-names": false, "roots": roots
        });
        fs::write(dir.join("files.json"), serde_json::to_vec(&vfs).ok()?).ok()?;
        // Start the longer job first. If another Make token becomes
        // available, the closed replay can finish beside serialization.
        // Publish only after both agree with the live dependency walk.
        let deps = dir.join("build.d");
        let (out, replayed) = forge::ir::threads::join(
            || {
                crate::child::output(self.command(true, "build.d")?.arg("-o").arg(pch).arg("-"))
                    .ok()
            },
            || self.replay(true),
        );
        let out = out?;
        if replayed?.ne(observed)
            || !out.status.success()
            || !out.stderr.is_empty()
            || !out.stdout.is_empty()
            || listed_files(&fs::read(deps).ok()?)? != observed.1
        {
            return None;
        }
        Some(())
    }
}

fn fingerprint(digest: &str, bytes: &[u8]) -> String {
    let mut h = Hasher::derive_key("forge cc verified C++ preamble v1");
    h.field(digest);
    h.field(bytes);
    h.hex()
}

fn cached(dir: &Path, digest: &str, pch: &Path) -> Option<()> {
    let record = read(&dir.join("record"), 160)?;
    let (closure, expected) = std::str::from_utf8(&record).ok()?.split_once(' ')?;
    if closure != digest {
        return None;
    }
    let bytes = read(&dir.join("header.pch"), MAX_PCH)?;
    if fingerprint(digest, &bytes) != expected {
        return None;
    }
    // Never ask Clang to reopen a shared path that can be replaced after
    // we checked the digest. A private copy is also safe across concurrent
    // writers publishing another version of this prefix.
    fs::write(pch, bytes).ok()
}

impl Job {
    /// None means the ordinary pipeline still owns the original invocation.
    /// Once the backend has run, preserve its normal fallback semantics.
    pub(in crate::native_objects) fn precompiled(
        &self,
        store: &Store,
        root: &Path,
        c: &Compile,
        info: &CompilerInfo,
        driver: &str,
        cwd: &Path,
    ) -> Option<Result<u8, &'static str>> {
        if self.lang != Lang::Cxx
            || self.beside_gcc
            || self.level == 0
            || !matches!(
                Path::new(&c.source).extension()?.to_str()?,
                "cc" | "cpp" | "cxx" | "C"
            )
            || ["__FORGE_SESSION", "OUT_DIR", super::FRONTEND, super::LTO]
                .iter()
                .chain(native::DIRECT_INCLUDE_ENV)
                .chain(native::OPAQUE_ENV)
                .any(|s| std::env::var_os(s).is_some())
        {
            return None;
        }
        let clock = Instant::now();
        let source = read(Path::new(&c.source), 512 << 10)?;
        let first = prefix(c, std::str::from_utf8(&source).ok()?)?;
        if native::names_the_clock(&source)
            || memchr::memmem::find(&source, b"__TIMESTAMP__").is_some()
        {
            return None;
        }
        let mut h = Hasher::derive_key("forge cc local C++ preamble v1");
        h.field(&info.identity);
        h.field(driver);
        h.field(cwd.as_os_str().as_encoded_bytes());
        h.field(&c.source);
        h.field(first);
        for option in &c.options {
            h.field(option);
        }
        let group = h.hex();
        let dir = root.join("pch").join(&group);
        store::create_private_dir_all(&dir).ok()?;
        let args: Vec<_> = c.options.iter().chain([&c.source]).collect();
        let command = || self.ir_command(&[], &args, Path::new("-"));
        let plan = crate::child::output(command().arg("-###")).ok()?;
        let text = std::str::from_utf8(&plan.stderr).ok()?;
        if !plan.status.success()
            || !plan.stdout.is_empty()
            || text.contains("Configuration file:")
            || super::parse_version(text)?.clang? < super::OLDEST_CLANG
            || super::driver::frontends(text)?.len() != 1
        {
            return None;
        }
        let stage = PrivateDir::new_in(&dir, "preamble").ok()?;
        let temp = stage.path();
        let pch = temp.join("header.pch");
        fs::write(
            temp.join("prefix"),
            format!("#line 1 \"{}\"\n{first}", c.source),
        )
        .ok()?;
        let prefix = Prefix {
            job: self,
            c,
            stage: &stage,
            cwd,
        };
        #[cfg(target_os = "macos")]
        let observed = {
            let (replay, ready) =
                forge::ir::threads::join(|| prefix.replay(false), || self.identify());
            ready?;
            replay?
        };
        #[cfg(not(target_os = "macos"))]
        let observed = prefix.replay(false)?;
        let mut h = Hasher::derive_key("forge cc C++ preamble contents v1");
        h.field(&group);
        h.field(self.salted(&info.identity));
        h.field(text);
        for var in native::KEY_ENV {
            h.field(std::env::var_os(var).unwrap_or_default().as_encoded_bytes());
        }
        h.field(&observed.0);
        let inputs = prefix.snapshot(&observed.1, &mut h)?;
        if !inputs.iter().any(|f| f.id.len >= LARGE_HEADER) {
            return None;
        }
        let digest = h.hex();
        let reuse = cached(&dir, &digest, &pch).is_some();
        if !reuse {
            prefix.build(&inputs, &observed, &pch)?;
        }
        // The byte offset is valid only for the exact source we read above.
        // Clang must not skip the start of an editor's replacement file.
        let main = temp.join("source");
        fs::write(&main, &source).ok()?;
        fs::File::open(&main)
            .ok()?
            .set_modified(fs::metadata(&c.source).ok()?.modified().ok()?)
            .ok()?;
        let remap = format!("{};{}", c.source, main.to_str()?);
        let out = crate::child::output(
            command()
                .arg("-include-pch")
                .arg(&pch)
                .args([
                    "-Xclang",
                    &format!("-preamble-bytes={},1", first.len()),
                    "-Xclang",
                    "-remap-file",
                    "-Xclang",
                    &remap,
                ])
                .args(["-Wdate-time", "-MD", "-MT", super::DEPS_TARGET, "-MF"])
                .arg(temp.join("current.d")),
        )
        .ok()?;
        if !out.status.success()
            || !out.stderr.is_empty()
            || out.stdout.is_empty()
            || inputs
                .iter()
                .any(|f| FileIdentity::from_path(&f.path) != Some(f.id))
            || read(Path::new(&c.source), 512 << 10)? != source
        {
            return None;
        }
        let mut files: BTreeSet<_> = listed_files(&fs::read(temp.join("current.d")).ok()?)?
            .into_iter()
            .map(|path| cwd.join(path))
            .collect();
        files.insert(cwd.join(&c.source));
        files.extend(inputs.into_iter().map(|f| f.path));
        if !reuse {
            let sha = fingerprint(&digest, &read(&pch, MAX_PCH)?);
            if fs::rename(&pch, dir.join("header.pch")).is_ok() {
                let _ = crate::wrapper::write_artifact_record(
                    &dir.join("record"),
                    &format!("{digest} {sha}"),
                );
            }
        }
        let action = if reuse { "reused" } else { "built" };
        explain(&format!("{}: {action} verified C++ preamble", c.source));
        let mut h = Hasher::derive_key("forge cc preamble exact frontend module v1");
        h.field(digest);
        h.field(source);
        h.field(&out.stdout);
        let exact = h.hex();
        let key = Key {
            exact_only: true,
            direct_exact_only: true,
            shared: exact.clone(),
            exact,
            files,
            file_records: Vec::new(),
            preprocess_sha: String::new(),
            moved: Default::default(),
            pch: Vec::new(),
        };
        let ir = Emitted {
            ir: out.stdout,
            status: out.status,
            stderr: out.stderr,
            took: clock.elapsed(),
        };
        drop(stage);
        let output = &cwd.join(&c.output);
        if let Some(stderr) = native::restore(store, &key.exact, false, output, None, || {
            native::inputs_unchanged(&self.clang, &[], c, &key, self.started)
        }) {
            native::log("cc-hit", &c.source, self.started, "frontend");
            let _ = std::io::stderr().write_all(&stderr);
            return Some(Ok(0));
        }
        let miss = Miss {
            store,
            c,
            key: &key,
            direct: None,
            info,
            driver,
            remap_flags: &[],
            prefixes: &[],
            output,
            search_dirs: native::SearchDirSnapshot { cwd, before: None },
        };
        Some(
            self.miss_with_draft(&miss, Some(ir), None, forge::ir::threads::surrender)
                .ok_or("compiler fallback"),
        )
    }
}
