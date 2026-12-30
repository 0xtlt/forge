//! A standalone compiler owns a single translation unit. Have the same
//! frontend emit both the module and its dependency list. A freshly emitted
//! module is a proof of every preprocessing choice, including failed include
//! lookups, even when a direct manifest cannot describe the include graph.

use super::{CompilerInfo, DirectKeys, Emitted, Job, Key, Miss, Store, explain, listed_files};
use crate::hash::Hasher;
use crate::native_objects as native;
use crate::private_tmp::PrivateDir;
use std::collections::BTreeSet;
use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(in crate::native_objects) struct Frontend<'a> {
    pub job: &'a Job,
    pub c: &'a native::Compile,
    pub store: &'a Store,
    pub info: &'a CompilerInfo,
    pub driver: &'a str,
    pub direct: &'a DirectKeys,
    pub cwd: &'a Path,
    pub output: &'a Path,
}

impl Frontend<'_> {
    // Keep the user's actual -MD/-MMD, -MT/-MQ and -MP output, including
    // wrapping and escaping. For the input list, parse only the first rule.
    // Unusual targets and ambiguous escaping stay on the ordinary path.
    fn inputs(&self, deps: &[u8]) -> Option<Vec<PathBuf>> {
        let Some(dep) = &self.c.dep else {
            return listed_files(deps);
        };
        let [(_, target)] = dep.targets.as_slice() else {
            return None;
        };
        let text = std::str::from_utf8(deps)
            .ok()?
            .strip_prefix(target)?
            .strip_prefix(':')?;
        let text = text.replace("\\\n", " ");
        let first = text.lines().next()?;
        listed_files(format!("{}:{first}", super::DEPS_TARGET).as_bytes())
    }

    // Module keys are strictly local. Include the salted direct key (driver,
    // command, environment, cwd and source), the complete module, and the
    // resolved input bytes. A dependency list alone never supplies a hit.
    fn key(&self, inputs: &[PathBuf], ir: &[u8]) -> Option<Key> {
        let files = inputs
            .iter()
            .map(|p| self.cwd.join(p))
            .collect::<BTreeSet<_>>();
        let source = self.cwd.join(&self.c.source);
        if !files.contains(&source) || files.len() > native::MAX_DIRECT_INCLUDED {
            return None;
        }
        let mut h = Hasher::derive_key("forge cc exact frontend module v1");
        h.field(&self.direct.exact);
        h.field(ir);
        let mut records = Vec::new();
        let cpp = native::cpp_raw_strings(self.c, self.driver);
        // Inspect project files first. Stop scanning as soon as the direct
        // include proof fails, but keep hashing every input for exact reuse.
        // -MMD omits system files, so only a new compilation can prove a hit.
        let mut direct = !self.c.dep.as_ref().is_some_and(|d| d.user_only)
            && self
                .c
                .options
                .iter()
                .all(|arg| arg != "-w" && !pastes(&native::splice_continuations(arg.as_bytes())));
        let local = files.iter().filter(|p| p.starts_with(self.cwd));
        let external = files.iter().filter(|p| !p.starts_with(self.cwd));
        for path in local.chain(external) {
            h.field(path.as_os_str().as_encoded_bytes());
            let (sha, data) = if direct {
                let (record, data) = native::read_file_record(path, Some(cpp))?;
                let sha = record.sha.clone();
                direct = record.scan.is_some()
                    && !record.is_symlink
                    && record.path == record.resolved
                    && record.id?.settled(self.job.started);
                if direct {
                    records.push(record);
                } else {
                    records.clear();
                }
                (sha, data)
            } else {
                // No include walk to prove: avoid resolving every component
                // of every system header. The complete IR is part of the key.
                let mut data = Vec::new();
                crate::store::open_nonblocking(path, false)
                    .ok()?
                    .read_to_end(&mut data)
                    .ok()?;
                (crate::hash::hex_of(&data), data)
            };
            // Translation phase 2 can join two separate '#' bytes into a
            // paste operator. Inspect the same logical lines as the scanner.
            let spliced = native::splice_continuations(&data);
            if direct && pastes(&spliced) {
                direct = false;
                records.clear();
            }
            if has_clock(&spliced) || path == &source && sha != self.direct.source_sha {
                return None;
            }
            h.field(&sha);
        }
        let exact = h.hex();
        Some(Key {
            exact_only: true,
            direct_exact_only: true,
            shared: exact.clone(),
            exact,
            files,
            file_records: records,
            preprocess_sha: String::new(),
            moved: Default::default(),
            pch: Vec::new(),
        })
    }

    /// None leaves the ordinary pipeline in charge of all diagnostics and
    /// user-requested outputs. Never retry a backend failure as another IR
    /// compilation under the key of the first one.
    pub(in crate::native_objects) fn run(self) -> Option<Result<u8, &'static str>> {
        let job = self.job;
        let c = self.c;
        if job.beside_gcc
            || job.level == 0
            || !self.info.date_time_warning
            || c.debug
            || c.dep
                .as_ref()
                .is_some_and(|d| d.file == Path::new("-") || d.file == c.output)
            || !c.pch.is_empty()
            || ["__FORGE_SESSION", "OUT_DIR", super::FRONTEND, super::LTO]
                .iter()
                .any(|name| std::env::var_os(name).is_some())
        {
            return None;
        }
        let driver_id = crate::store::FileIdentity::from_path(&job.clang)?;
        let clock = Instant::now();
        let scratch = PrivateDir::new("frontend").ok()?;
        let deps = scratch.path().join("inputs.d");
        let mut cmd = job.ir_command(&[], &c.preprocess[2..], Path::new("-"));
        cmd.arg("-Wdate-time");
        if c.dep.is_none() {
            cmd.args(["-MD", "-MT", super::DEPS_TARGET]);
        }
        cmd.arg("-MF").arg(&deps);
        let out = crate::child::output(&mut cmd).ok()?;
        if !out.status.success()
            || !out.stderr.is_empty()
            || out.stdout.is_empty()
            || native::reads_untracked_input(&out.stdout, true)
            || native::assembler_input(&out.stdout)
        {
            return None;
        }
        let ir = Emitted {
            ir: out.stdout,
            status: out.status,
            stderr: out.stderr,
            took: clock.elapsed(),
        };
        let bytes = fs::read(&deps).ok()?;
        let inputs = self.inputs(&bytes)?;
        let mut key = self.key(&inputs, &ir.ir)?;
        drop(scratch);
        if let Some(dep) = &c.dep {
            native::write_dep_file(&self.cwd.join(&dep.file), &bytes)?;
        }
        // Prove direct reuse before writing the object (possibly in a
        // search directory). A partial or unsettled walk is never published.
        let first_absent = super::lookup::missing(self.cwd, c, &key, &inputs);
        let draft = native::prepare_direct_after_lookup(
            &job.clang,
            self.info,
            self.driver,
            &[],
            c,
            self.output,
            &key,
            self.direct,
            &key.exact,
            false,
            &[],
            self.cwd,
            job.started,
            first_absent.as_deref(),
        );
        // A failed search-path query normally just disables direct mode.
        // A different driver also invalidates the exact module key.
        if crate::store::FileIdentity::from_path(&job.clang) != Some(driver_id) {
            return Some(Err(native::UNKNOWN_COMPILER));
        }
        if draft.is_none() {
            key.file_records.clear();
        }
        explain(&format!("{}: exact frontend IR", c.source));
        if let Some(stderr) =
            native::restore(self.store, &key.exact, false, self.output, None, || {
                native::inputs_unchanged(&job.clang, &[], c, &key, job.started)
            })
        {
            if let Some(draft) = draft {
                let _ = native::publish_direct(self.store, draft);
            }
            native::log("cc-hit", &c.source, job.started, "frontend");
            let _ = std::io::stderr().write_all(&stderr);
            return Some(Ok(0));
        }
        let miss = Miss {
            store: self.store,
            c,
            key: &key,
            direct: None,
            info: self.info,
            driver: self.driver,
            remap_flags: &[],
            prefixes: &[],
            output: self.output,
            search_dirs: native::SearchDirSnapshot {
                cwd: self.cwd,
                before: None,
            },
        };
        Some(
            job.miss_with_draft(&miss, Some(ir), draft, super::restart)
                .ok_or("compiler fallback"),
        )
    }
}

fn has_clock(data: &[u8]) -> bool {
    native::names_the_clock(data) || memchr::memmem::find(data, b"__TIMESTAMP__").is_some()
}

// A paste can construct a clock macro or a conditional header lookup.
fn pastes(data: &[u8]) -> bool {
    [&b"##"[..], b"%:%:"]
        .iter()
        .any(|token| memchr::memmem::find(data, token).is_some())
}

#[test]
fn logical_lines_expose_pastes_and_clock_macros() {
    for data in [b"#\\\n#".as_slice(), b"%:\\\r\n%:"] {
        assert!(pastes(&native::splice_continuations(data)));
    }
    assert!(has_clock(&native::splice_continuations(b"__TI\\\nME__")));
}
