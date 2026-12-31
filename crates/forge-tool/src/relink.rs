//! Checkout-local dev edit loop. Never publish a retained SVH (or a unit
//! compiled against one) as the result of a clean build.

mod metadata;

use crate::front::{CargoArgs, Kind};
use crate::hash::{self, Hasher};
use crate::wrapper::{self, Ctx, Invocation};
use crate::{inputs, store};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

pub(crate) const ENV: &str = "FORGE_EXPERIMENTAL_RELINK";
pub(crate) const ACTIVE: &str = "__FORGE_RELINK";
pub(crate) const PROOF: &str = "__FORGE_RELINK_PROOF";
const VERIFY: &str = "__FORGE_RELINK_VERIFY";

pub(crate) fn strip(cmd: &mut Command) {
    cmd.env_remove(ACTIVE)
        .env_remove(VERIFY)
        .env_remove(PROOF)
        .env_remove(ENV);
}

pub(crate) fn configure(cmd: &mut Command, parsed: &CargoArgs, kind: Kind, dev_dylib: bool) {
    strip(cmd);
    if cfg!(any(target_os = "macos", target_os = "linux"))
        && !dev_dylib
        && !parsed.llvm
        && matches!(kind, Kind::Codegen | Kind::Tests)
        && matches!(parsed.profile.as_str(), "dev" | "test")
        && let Ok(mode) = env::var(ENV)
        && matches!(mode.as_str(), "1" | "verify")
    {
        cmd.env(ACTIVE, "1");
        if mode == "verify" {
            cmd.env(VERIFY, "1");
        }
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    config: String,
    inputs: String,
    depinfo: String,
    stderr: String,
    // The interface of the *retained* rmeta, never the last proposed one.
    interface: Option<String>,
    metadata: String,
    generated: String,
    meta_stamp: String,
    lib_stamp: String,
    saved_meta: String,
    saved_lib: String,
}

fn stamp(path: &Path) -> Option<String> {
    Some(store::FileIdentity::from_path(path)?.stamp_string())
}

// Cargo clears out/ *before* starting the wrapper, including on an edit.
// Its per-unit parent survives; never mix classic shared deps/ directories.
fn directory(out: &Path) -> Option<PathBuf> {
    (out.file_name()? == "out" && out.parent()?.join("fingerprint").is_dir())
        .then(|| out.with_file_name(".forge-relink"))
}

impl State {
    fn load(dir: &Path) -> Option<Self> {
        let text = fs::read_to_string(dir.join("state")).ok()?;
        let (digest, body) = text.split_once('\n')?;
        if !hash::matches(body.as_bytes(), digest) {
            return None;
        }
        serde_json::from_str(body).ok()
    }

    fn dependency(meta: &Path) -> Option<Self> {
        let state = Self::load(&directory(meta.parent()?)?)?;
        (stamp(meta)? == state.meta_stamp
            && stamp(&meta.with_extension("rlib"))? == state.lib_stamp)
            .then_some(state)
    }

    fn save(&mut self, dir: &Path, meta: &Path, fresh: bool) -> Option<()> {
        let lib = meta.with_extension("rlib");
        self.meta_stamp = stamp(meta)?;
        self.lib_stamp = stamp(&lib)?;
        if fresh {
            self.saved_meta = snapshot(meta, &dir.join("meta"))?;
            self.saved_lib = snapshot(&lib, &dir.join("lib"))?;
        }
        let body = serde_json::to_string(self).ok()?;
        let text = format!("{}\n{body}", hash::hex_of(body.as_bytes()));
        wrapper::write_artifact_record(&dir.join("state"), &text).ok()
    }
}

fn configuration(
    ctx: &Ctx,
    inv: &Invocation<'_>,
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
) -> Option<String> {
    let mut h = Hasher::derive_key("forge relink invocation v1");
    h.field(env::current_dir().ok()?.to_str()?);
    h.field(&ctx.rustc_id);
    h.field(&ctx.backend_id);
    h.field(env::var(inv.config_scope(ctx).env()).ok()?);
    h.field(sdkroot.unwrap_or_default());
    for arg in compiler.iter().chain(args).chain(extra) {
        h.field(arg);
    }
    let mut vars = env::vars_os()
        .filter(|(k, _)| k.to_str().is_some_and(wrapper::tracks_env))
        .collect::<Vec<_>>();
    vars.sort();
    for (k, v) in vars {
        h.field(k.as_encoded_bytes());
        h.field(v.as_encoded_bytes());
    }
    if let Some(dir) = env::var_os("OUT_DIR") {
        // A script that ran again can have done more than change its stdout.
        h.field(stamp(&inputs::transcript(Path::new(&dir))?.0)?);
    }
    for dependency in &inv.externs {
        let path = Path::new(dependency.path?);
        if matches!(path.extension()?.to_str()?, "rlib" | "rmeta")
            && let Some(state) = State::dependency(&path.with_extension("rmeta"))
        {
            // Propagate even a changed proc macro re-exported through an
            // otherwise identical library. A relink changes no Rust SVH.
            h.field("interface");
            h.field(state.config);
            h.field(state.metadata);
        } else {
            h.field("opaque");
            h.field(stamp(path)?);
        }
    }
    Some(h.hex())
}

fn source_key(depinfo: &str, at: SystemTime) -> Option<String> {
    let (files, vars) = wrapper::parse_depinfo(depinfo);
    let mut h = Hasher::derive_key("forge relink source v1");
    if files.is_empty() {
        return None;
    }
    for path in files {
        let file = Path::new(path.as_ref());
        h.field(path.as_bytes());
        h.field(inputs::digest(file)?.as_bytes());
        if !store::settled(&fs::metadata(file).ok()?, at) {
            return None;
        }
    }
    for (k, value) in vars {
        if k.is_empty() || k.contains('\0') || env::var_os(&k) != value.map(Into::into) {
            return None;
        }
    }
    Some(h.hex())
}

fn object_hashes(archive: &[u8]) -> Option<Vec<String>> {
    let mut objects = Vec::new();
    for member in object::read::archive::ArchiveFile::parse(archive)
        .ok()?
        .members()
    {
        let member = member.ok()?;
        // lib.rmeta-link lists the per-build names of the Rust objects.
        if !matches!(member.name(), b"lib.rmeta" | b"lib.rmeta-link") {
            objects.push(hash::hex_of(member.data(archive).ok()?));
        }
    }
    objects.sort_unstable();
    Some(objects)
}

pub(crate) struct Unit<'a> {
    ctx: &'a Ctx,
    pub(crate) proof: PathBuf,
    name: String,
    meta: PathBuf,
    dep: PathBuf,
    dir: PathBuf,
    config: String,
    previous: Option<(State, Vec<u8>)>,
    unchanged: bool,
}

impl Drop for Unit<'_> {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.proof);
    }
}

impl<'a> Unit<'a> {
    pub(crate) fn begin(
        ctx: &'a Ctx,
        inv: &Invocation<'_>,
        compiler: &[String],
        args: &[String],
        extra: &[String],
        sdkroot: Option<&str>,
    ) -> Option<Self> {
        env::var_os(ACTIVE)?;
        if !matches!(inv.uncacheable, None | Some("incremental"))
            || inv.has_explicit_lto()
            || env::var("FORGE_LTO").is_ok_and(|v| !matches!(v.as_str(), "0" | ""))
            || !matches!(inv.crate_types.as_slice(), ["lib" | "rlib"])
            || inv.is_test
            || !["metadata", "link", "dep-info"]
                .iter()
                .all(|e| inv.emit.contains(e))
            || inv.emit.len() != 3
        {
            return None;
        }
        let config = configuration(ctx, inv, compiler, args, extra, sdkroot)?;
        let stem = inv.output_stem();
        let meta = inv.out_dir.join(format!("lib{stem}.rmeta"));
        let dep = inv.out_dir.join(format!("{stem}.d"));
        let dir = directory(inv.out_dir)?;
        fs::create_dir_all(&dir).ok()?;
        let previous = State::load(&dir).and_then(|old| {
            if old.config != config
                || stamp(&dir.join("meta"))? != old.saved_meta
                || stamp(&dir.join("lib"))? != old.saved_lib
            {
                return None;
            }
            let bytes = fs::read(dir.join("meta")).ok()?;
            hash::matches(&bytes, &old.metadata).then_some((old, bytes))
        });
        let unchanged = previous.as_ref().is_some_and(|(old, _)| {
            source_key(&old.depinfo, inputs::now()).as_ref() == Some(&old.inputs)
        });
        if let Err(error) = fs::remove_file(dir.join("state"))
            && error.kind() != io::ErrorKind::NotFound
        {
            return None;
        }
        Some(Self {
            ctx,
            proof: store::temp_sibling(&meta),
            name: inv.crate_name.into(),
            meta,
            dep,
            dir,
            config,
            previous,
            unchanged,
        })
    }

    // Restore everything before announcing *any* artifact. The ordinary
    // wrapper epilogue adds the current configuration dependencies to .d.
    pub(crate) fn reuse(&mut self) -> bool {
        if !self.unchanged || env::var_os(VERIFY).is_some() {
            return false;
        }
        let Some((old, _)) = &mut self.previous else {
            return false;
        };
        let lib = self.meta.with_extension("rlib");
        let restored = restore(&self.dir.join("meta"), &self.meta)
            .and_then(|()| restore(&self.dir.join("lib"), &lib))
            .and_then(|()| wrapper::write_artifact_record(&self.dep, &old.depinfo));
        if restored.is_err() {
            self.unchanged = false;
            return false;
        }
        old.save(&self.dir, &self.meta, false);
        wrapper::session_line(self.ctx, "relink: reused", &self.name, 0, 0, "");
        let _ = io::stderr().write_all(old.stderr.as_bytes());
        true
    }

    pub(crate) fn finish(
        &self,
        stderr: &[u8],
        stdout: &[u8],
        started: SystemTime,
    ) -> io::Result<()> {
        let lib = self.meta.with_extension("rlib");
        let capture = || {
            let meta = fs::read(&self.meta).ok()?;
            let depinfo = fs::read_to_string(&self.dep).ok()?;
            let inputs = source_key(&depinfo, started)?;
            let interface = fs::read(&self.proof)
                .ok()
                .and_then(|proof| metadata::interface(&meta, &proof));
            let stub = metadata::stub(&fs::File::open(&lib).ok()?, &meta)?;
            let generated = hash::hex_of(&meta);
            let stderr = std::str::from_utf8(stderr).ok()?.to_owned();
            let state = State {
                config: self.config.clone(),
                inputs,
                depinfo,
                stderr,
                interface,
                metadata: generated.clone(),
                generated,
                meta_stamp: String::new(),
                lib_stamp: String::new(),
                saved_meta: String::new(),
                saved_lib: String::new(),
            };
            Some((state, stub))
        };
        let Some((mut state, stub)) = capture() else {
            if self.unchanged {
                return Err(io::Error::other("cannot verify previous outputs"));
            }
            return Ok(());
        };
        if let Some((old, kept)) = &self.previous {
            if self.unchanged {
                let objects = object_hashes(&fs::read(&lib)?);
                let previous = object_hashes(&fs::read(self.dir.join("lib"))?);
                for (differs, what) in [
                    (objects.is_none() || previous != objects, "object contents"),
                    (old.generated != state.generated, "metadata"),
                    (old.depinfo != state.depinfo, "dep-info"),
                    (
                        old.stderr != state.stderr || !stdout.is_empty(),
                        "diagnostics",
                    ),
                ] {
                    if differs {
                        return Err(io::Error::other(format!(
                            "verification failed: {what} differ"
                        )));
                    }
                }
                wrapper::session_line(self.ctx, "relink: verified", &self.name, 0, 0, "");
            }
            if old.interface.is_some()
                && old.interface == state.interface
                && old.metadata != state.metadata
            {
                // The archive was just produced by rustc in an empty out/.
                // Never edit the metadata in place: rustc hardlinks it to
                // its incremental work product. Cargo hasn't seen it yet.
                let mut file = fs::File::options().write(true).open(&lib)?;
                file.seek(SeekFrom::Start(stub))?;
                file.write_all(&kept[metadata::SVH])?;
                restore(&self.dir.join("meta"), &self.meta)?;
                state.metadata.clone_from(&old.metadata);
                wrapper::session_line(self.ctx, "relink: retained", &self.name, 0, 0, "metadata");
            }
        }
        if stdout.is_empty() {
            state.save(&self.dir, &self.meta, true);
        }
        Ok(())
    }
}

fn snapshot(src: &Path, dest: &Path) -> Option<String> {
    restore(src, dest).ok()?;
    stamp(dest)
}

fn restore(src: &Path, dest: &Path) -> io::Result<()> {
    let tmp = store::temp_sibling(dest);
    #[cfg(unix)]
    let copy = store::clone_or_copy(src, &tmp);
    #[cfg(not(unix))]
    let copy = store::copy_new(src, &tmp);
    let result = copy
        .and_then(|_| fs::File::open(&tmp)?.set_modified(SystemTime::now()))
        .and_then(|()| fs::rename(&tmp, dest));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}
