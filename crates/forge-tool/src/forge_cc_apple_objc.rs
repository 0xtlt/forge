//! The Apple Objective-C frontend always emits the current module before
//! looking up a compiled object. This includes all SDK headers, successful
//! and failed include searches and the targets of framework symlinks.
use super::super::{Ahead, listed_files};
use super::{CompilerInfo, Hasher, Key, Miss, Store, explain, native};
use std::fs;
use std::io::Write;
use std::path::Path;

pub(super) struct Environment<'a> {
    pub store: &'a Store,
    pub bin: &'a Path,
    pub settings: &'a Path,
    pub info: &'a CompilerInfo,
    pub driver: &'a str,
}

// Always run Clang before an object cache lookup. In particular never
// publish a direct manifest based on just the project headers: framework
// symlinks, new search candidates and SDK edits all affect the live IR.
pub(super) fn compile(
    early: &Ahead<'_>,
    env: &Environment<'_>,
    keys: native::DirectKeys,
    output: &Path,
) -> Option<Result<u8, ()>> {
    let c = early.c;
    let job = early.job;
    let ir = super::frontend(early, env.bin, env.info, env.store, env.settings, false)?;
    job.identify()?;
    let mut files = std::collections::BTreeSet::new();
    let mut observed = Vec::new();
    for file in listed_files(&fs::read(&early.deps).ok()?)? {
        let file = early.cwd.join(file);
        let id = super::super::settled_input(&file, early.started)?;
        observed.push((file.clone(), id));
        files.insert(file);
    }
    if files.len() > native::MAX_DIRECT_INCLUDED || !files.contains(&early.cwd.join(&c.source)) {
        return None;
    }
    let mut h = Hasher::derive_key("forge cc Apple Objective-C frontend module v1");
    h.field(job.salted(&keys.exact));
    h.field(&ir.ir);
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
    if let Some(stderr) = native::restore(env.store, &key.exact, false, output, None, || {
        observed
            .iter()
            .all(|(p, id)| super::super::settled_input(p, early.started) == Some(*id))
    }) {
        native::log("cc-hit", &c.source, early.started, "frontend");
        let _ = std::io::stderr().write_all(&stderr);
        return Some(Ok(0));
    }
    explain(&format!(
        "{}: Apple Clang in process, exact frontend IR",
        c.source
    ));
    let miss = Miss {
        store: env.store,
        c,
        key: &key,
        direct: None,
        info: env.info,
        driver: env.driver,
        remap_flags: &[],
        prefixes: &[],
        output,
        search_dirs: native::SearchDirSnapshot {
            cwd: early.cwd,
            before: None,
        },
    };
    Some(
        job.miss_with_draft(&miss, Some(ir), None, forge::ir::threads::surrender)
            .ok_or(()),
    )
}
