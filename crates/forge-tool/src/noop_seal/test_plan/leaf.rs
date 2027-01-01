//! Rebuild a single leaf from Cargo's resolved compiler command. A new
//! dependency, compiler message, build-script output, or racy edit sends
//! the request back through Cargo before anything is installed.

use super::*;
mod append;
mod edit;
mod session;
use crate::{private_tmp::PrivateDir, wrapper};
use std::process::Command;

pub(super) struct Leaf {
    seed: Option<session::Seed>,
    proof: Option<append::Proof>,
    rustc: PathBuf,
    command: CommandLine,
    files: BTreeSet<PathBuf>,
    script: Option<(PathBuf, PathBuf)>,
}

impl Leaf {
    pub(super) fn write(&self) -> Option<Vec<u8>> {
        serde_json::to_vec(&(&self.rustc, &self.command, &self.files, &self.script, self.proof, &self.seed)).ok()
    }

    pub(super) fn read(bytes: &[u8]) -> Option<Self> {
        let (rustc, command, files, script, proof, seed) = serde_json::from_slice(bytes).ok()?;
        Some(Self { rustc, command, files, script, proof, seed })
    }

    /// Intersect rustc's input set with the files *only* this unit reads.
    /// A shared module may also be compiled into a library or build script.
    /// Also tells if a sibling checkout can run the build script of this one.
    pub(super) fn capture(ctx: &SealContext<'_>, test: &CapturedArtifact, session: &Path) -> Option<(Self, bool)> {
        let bytes = read_capped(&session.with_extension("test"), MAX_SEAL_FILE_BYTES).ok()?;
        let command = serde_json::from_slice::<CommandLine>(&bytes).ok()?;
        if !command.0.iter().any(|a| a == "--test")
            || !command.0.contains(&format!("-Zcodegen-backend={}", ctx.plugin_path?.display()))
            || command.0.iter().any(|a| a.starts_with('@') || a == "--" || a == "-o")
        {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            let inv = wrapper::Invocation::parse(command.0.iter().map(String::as_str))?;
            if wrapper::codegen_options(inv.hashed.into_iter())
                .any(|(name, value)| name == "split-debuginfo" && matches!(value, Some("packed" | "unpacked")))
            {
                noop_trace("skip direct test edits: split-debuginfo requested");
                return None;
            }
        }
        let root = ctx.ws_root?;
        let target = ctx.build_dir?;
        let fp = FingerprintIndex::scan(&[target.join(ctx.profile_dir_name)]);
        let mut files = BTreeSet::new();
        let mut shared = BTreeSet::new();
        let mut build_exe = None;
        for art in &ctx.capture.artifacts {
            if !art.manifest_path.starts_with(root) {
                continue;
            }
            let units = fp.match_artifact(art);
            let [unit] = units.as_slice() else { return None };
            let dep = unit.fp_dir.join(format!("dep-{}", unit.stem));
            let bytes = read_capped(&dep, MAX_SEAL_FILE_BYTES).ok()?;
            let parsed = parse_cargo_dep_info(&bytes, art.manifest_path.parent()?, target, Some(root))?;
            for path in parsed.files {
                let path = crate::normalized_path(&path);
                if let Ok(rel) = path.strip_prefix(root) {
                    if std::ptr::eq(art, test) {
                        if rel.extension() == Some(OsStr::new("rs")) && rel.file_name() != Some(OsStr::new("build.rs"))
                        {
                            files.insert(rel.to_path_buf());
                        }
                    } else {
                        shared.insert(rel.to_path_buf());
                    }
                }
            }
            if art.target_kinds.iter().any(|kind| kind == "custom-build") {
                if art.package_id != test.package_id || build_exe.is_some() {
                    return None;
                }
                build_exe = Some((art.filenames.first()?.clone(), parsed.env_vars));
            }
        }
        files.retain(|file| !shared.contains(file));
        if files.is_empty() {
            return None;
        }
        let mut script = None;
        let mut movable = true;
        if let Some((exe, env)) = build_exe {
            let build = ctx.capture.build_scripts.iter().find(|script| script.package_id == test.package_id)?;
            let output = resolve_build_script_paths(&build.out_dir)?.output;
            if fs::read_dir(&build.out_dir).ok()?.next().is_some()
                || !env_only(&read_capped(&output, MAX_PTR_FILE_BYTES).ok()?)
            {
                return None;
            }
            // On Linux even ordinary build scripts can contain /proc/self/exe
            // via libstd's backtrace support. Keep them in their own checkout.
            movable = if cfg!(target_os = "macos") {
                let data = read_capped(&exe, 64 << 20).ok()?;
                !env.iter().any(|name| depends_on_checkout(name))
                    && !names_checkout(&data, root, target)
                    && memchr::memmem::find(&data, b"_NSGetExecutablePath").is_none()
            } else {
                false
            };
            script = Some((exe, output));
        }
        let seed = session::save(session, test.executable.as_ref()?.parent()?.parent()?);
        if seed.is_some() {
            noop_trace("saved private test session");
        }
        let mut leaf = Self { rustc: ctx.rustc_path.to_owned(), command, files, script, proof: None, seed };
        leaf.proof = append::prepare(&leaf, &test.source);
        if leaf.proof.is_none() {
            noop_trace("could not capture test expansion");
        }
        Some((leaf, movable))
    }

    /// What the package's build script printed when Cargo last ran it.
    fn script_output(&self) -> Option<Vec<u8>> {
        match &self.script {
            Some((_, output)) => read_capped(output, MAX_PTR_FILE_BYTES).ok(),
            None => Some(Vec::new()),
        }
    }

    /// Scripts which only supply environment values can be checked again
    /// before an edit. Never reuse generated files from a previous run.
    /// `env` is the environment without the values of the script itself.
    fn check_script(&self, env: &BTreeMap<String, String>, expected: &[u8], tmp: &Path) -> Option<()> {
        let Some((exe, _)) = &self.script else { return Some(()) };
        let out = PrivateDir::new_in(tmp, "out").ok()?;
        let mut cmd = Command::new(exe);
        cmd.current_dir(env.get("CARGO_MANIFEST_DIR")?)
            .envs(env)
            .env("OUT_DIR", out.path())
            .env("RUSTC", &self.rustc)
            .env("HOST", env.get("__FORGE_HOST")?)
            .env("TARGET", env.get("__FORGE_HOST")?)
            .env("PROFILE", "debug")
            .env("CARGO_CFG_TARGET_OS", std::env::consts::OS)
            .env("CARGO_CFG_TARGET_ARCH", std::env::consts::ARCH)
            .env(
                "CARGO_CFG_TARGET_ENV",
                if cfg!(target_env = "gnu") {
                    "gnu"
                } else if cfg!(target_env = "musl") {
                    "musl"
                } else {
                    ""
                },
            );
        crate::s3::strip_child_env(&mut cmd);
        let result = cmd.output().ok()?;
        if !result.status.success()
            || !result.stderr.is_empty()
            || result.stdout != expected
            || fs::read_dir(out.path()).ok()?.next().is_some()
        {
            noop_trace("test build script output changed");
            return None;
        }
        Some(())
    }

    /// The compiler's arguments and environment for this checkout.
    fn command_for(&self, plan: &Plan, inv: &EligibleInvocation) -> Option<CommandLine> {
        let (mut args, mut env) = self.command.clone();
        let old = plan.seal.cwd.to_str()?;
        let new = inv.cwd.to_str()?;
        if old != new {
            for arg in &mut args {
                if arg.starts_with("--remap-path-prefix=") || arg.starts_with("-Zremap-cwd-prefix=") {
                    *arg = arg.replace(old, new);
                }
            }
            for key in ["CARGO_MANIFEST_DIR", "CARGO_MANIFEST_PATH"] {
                if let Some(path) = env.get_mut(key) {
                    *path = path.strip_prefix(old).map(|p| format!("{new}{p}"))?;
                }
            }
        }
        Some((args, env))
    }

    /// The result of `work`, if the build script still prints the values that
    /// the plan's executable contains. It runs beside `work`.
    pub(super) fn confirmed<T: Send>(
        &self,
        plan: &Plan,
        inv: &EligibleInvocation,
        dest: &Path,
        work: impl FnOnce() -> Option<T>,
    ) -> Option<T> {
        if self.script.is_none() {
            return work();
        }
        let (_, env) = self.command_for(plan, inv)?;
        let expected = self.script_output()?;
        let tmp = PrivateDir::new_in(dest.parent()?.parent()?, "script").ok()?;
        std::thread::scope(|s| {
            let script = s.spawn(|| self.check_script(&env, &expected, tmp.path()));
            let done = work();
            script.join().ok().flatten().and(done)
        })
    }

    /// `Some(false)` when the edit leaves the plan's own executable valid.
    pub(super) fn compile(
        &self,
        plan: &Plan,
        inv: &EligibleInvocation,
        target: &Path,
        changed: &Changes,
        dest: &Path,
        key: &str,
    ) -> Option<bool> {
        if changed.iter().any(|(i, _)| !self.files.contains(&plan.inputs[*i].path)) {
            noop_trace("edit affects a dependency of the test");
            return None;
        }
        let tmp = PrivateDir::new_in(dest.parent()?.parent()?, "test").ok()?;
        let (args, base) = self.command_for(plan, inv)?;
        let expected = self.script_output()?;
        let mut env = base.clone();
        add_script_env(&mut env, &expected)?;
        let check_script = || self.check_script(&base, &expected, tmp.path());
        if let Some(edit) = edit::find(plan, key, dest) {
            check_script()?;
            if edit.restore(plan, target, dest).is_some() {
                return Some(true);
            }
        }
        // The compiler gets the values that the script printed last time.
        // Run the script again beside it: nothing leaves the private
        // directory before the script has confirmed them.
        let built = std::thread::scope(|s| {
            let script = s.spawn(check_script);
            let built = self.build(plan, inv, target, changed, dest, (args, env), tmp.path());
            script.join().ok().flatten().and(built)
        })?;
        let Some((binary, edit)) = built else { return Some(false) };
        if let Some(edit) = edit {
            let _ = edit.record(plan, key);
        }
        invalidate(target, &plan.fingerprint)?;
        fs::rename(binary, dest).ok()?;
        let _ = objects::retire(dest);
        let _ = objects::keep(tmp, dest);
        noop_trace("recompiled test leaf");
        Some(true)
    }

    /// Compile and link in `tmp`, then read every input again. Without an
    /// executable, the edit was proven to have no effect on the plan's.
    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        plan: &Plan,
        inv: &EligibleInvocation,
        target: &Path,
        changed: &Changes,
        dest: &Path,
        (mut args, env): CommandLine,
        tmp: &Path,
    ) -> Option<Option<(PathBuf, Option<edit::Edit>)>> {
        let dir = args.iter().position(|a| a == "--out-dir")? + 1;
        if Path::new(args.get(dir)?) != plan.target.join(&plan.binary.rel).parent()? {
            return None;
        }
        args[dir] = tmp.to_str()?.into();
        if target != plan.target {
            for arg in &mut args {
                if arg.starts_with("-Clink-arg=-Wl,-oso_prefix,") {
                    if target.as_os_str().as_bytes().contains(&b',') {
                        return None;
                    }
                    *arg = format!("-Clink-arg=-Wl,-oso_prefix,{}/", target.display());
                }
                if let Some(incr) = arg.strip_prefix("incremental=") {
                    let rel = Path::new(incr).strip_prefix(&plan.target).ok()?;
                    if rel != Path::new("debug/incremental") {
                        return None;
                    }
                    *arg = format!("incremental={}", target.join(rel).display());
                }
            }
        }
        let unchanged = || changes(plan, SystemTime::now()).as_ref() == Some(changed);
        if let [(i, _)] = changed[..]
            && append::check(self, plan, &args, &env, tmp, &plan.inputs[i], &inv.cwd).is_some()
            && unchanged()
        {
            noop_trace("verified private test additions");
            return Some(None);
        }
        if let Some(seed) = &self.seed {
            let unit = plan.target.join(&plan.binary.rel);
            let _ = session::restore(seed, unit.parent()?.parent()?, &target.join("debug/incremental"));
        }
        let mut cmd = Command::new(&self.rustc);
        cmd.args(&args).envs(&env).env_remove(wrapper::LLVM_CODEGEN_ENV);
        crate::s3::strip_child_env(&mut cmd);
        let result = cmd.output().ok()?;
        if !result.status.success() || !result.stdout.is_empty() || !clean_diagnostics(&result.stderr) {
            noop_trace("test compiler emitted diagnostics");
            return None;
        }
        let binary = tmp.join(dest.file_name()?);
        if !fs::symlink_metadata(&binary).ok()?.is_file() {
            return None;
        }
        let dep = binary.with_extension("d");
        let prior = plan.target.join(&plan.binary.rel).with_extension("d");
        // Blobs are named by their contents. They can go to the store while
        // the inputs are checked: only the caller's record refers to them.
        let (same, edit) = std::thread::scope(|s| {
            let edit = s.spawn(|| edit::ingest(plan, inv, target, &binary));
            let same = same_dependencies(&prior, &dep) && unchanged();
            (same, edit.join().ok().flatten())
        });
        if !same {
            noop_trace("test input set changed during compilation");
            return None;
        }
        Some(Some((binary, edit)))
    }
}

fn add_script_env(env: &mut BTreeMap<String, String>, expected: &[u8]) -> Option<()> {
    for line in std::str::from_utf8(expected).ok()?.lines() {
        let (name, value) = line.split_once("rustc-env=")?.1.split_once('=')?;
        env.insert(name.into(), value.into());
    }
    Some(())
}

fn env_only(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && std::str::from_utf8(bytes).is_ok_and(|text| {
            text.lines().all(|line| {
                line.strip_prefix("cargo:rustc-env=")
                    .or_else(|| line.strip_prefix("cargo::rustc-env="))
                    .and_then(|kv| kv.split_once('='))
                    .is_some_and(|(key, _)| {
                        !key.is_empty()
                            && key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                            && !key.starts_with("CARGO_")
                            && !key.starts_with("RUST")
                            && !key.contains("FORGE")
                            && !key.starts_with("DYLD_")
                            && !key.starts_with("LD_")
                            && !matches!(key, "PATH" | "HOME" | "OUT_DIR" | "SDKROOT")
                    })
            })
        })
}

fn clean_diagnostics(stderr: &[u8]) -> bool {
    std::str::from_utf8(stderr).is_ok_and(|text| {
        text.lines().all(|line| {
            let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else { return false };
            matches!(value.get("$message_type").and_then(|v| v.as_str()), Some("artifact" | "unused_extern"))
        })
    })
}

fn same_dependencies(before: &Path, after: &Path) -> bool {
    let inputs = |path| {
        let bytes = read_capped(path, MAX_SEAL_FILE_BYTES).ok()?;
        let (files, env) = wrapper::parse_depinfo(std::str::from_utf8(&bytes).ok()?);
        let files = files.into_iter().map(|f| f.into_owned()).collect::<BTreeSet<_>>();
        let env = env.into_iter().collect::<BTreeMap<_, _>>();
        (!files.is_empty()).then_some((files, env))
    };
    let (Some((files, env)), Some((new_files, new_env))) = (inputs(before), inputs(after)) else { return false };
    files == new_files && new_env.iter().all(|(k, v)| env.get(k) == Some(v))
}
