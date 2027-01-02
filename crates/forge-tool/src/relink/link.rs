//! Replay a native cc link. The linker must open today's rlibs, not copies
//! or extracted members from a previous invocation. Only the executable's
//! own objects and rustc's symbols.o live in our private directory.

use super::{stamp, strip};
use crate::{hash::Hasher, inputs};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Serialize, Deserialize)]
pub(super) struct Plan {
    cc: PathBuf,
    set: Vec<(String, String)>,
    unset: Vec<String>,
    args: Vec<String>,
    objects: Vec<(PathBuf, String)>,
}

pub(super) fn prepare(dir: &Path, extra: &mut Vec<String>) -> Option<()> {
    let objects = dir.join("objects");
    if objects.exists() {
        fs::remove_dir_all(&objects).ok()?;
    }
    fs::create_dir(&objects).ok()?;
    let plan = dir.join("args");
    extra.push("-Csave-temps".into());
    extra.push(format!("-Ztemps-dir={}", objects.to_str()?));
    extra.push(format!("--print=link-args={}", plan.to_str()?));
    Some(())
}

// `--print=link-args` is Debug for Command, *not* shell syntax. Only
// accept the literal, unescaped subset. Never run a printed command line.
fn quoted<'a>(text: &mut &'a str) -> Option<&'a str> {
    let (word, rest) = text.strip_prefix('"')?.split_once('"')?;
    if word.contains('\\') || word.chars().any(char::is_control) {
        return None;
    }
    *text = if rest.is_empty() {
        rest
    } else {
        rest.strip_prefix(' ')?
    };
    Some(word)
}

impl Plan {
    pub(super) fn capture(dir: &Path, bin: &Path) -> Option<Self> {
        let printed = fs::read_to_string(dir.join("args")).ok()?;
        let out = bin.parent()?;
        let mut text = printed.trim_end();
        let mut unset = Vec::new();
        let mut set = Vec::new();
        if let Some(rest) = text.strip_prefix("env ") {
            text = rest;
            while let Some(rest) = text.strip_prefix("-u ") {
                let (name, rest) = rest.split_once(' ')?;
                unset.push(name.into());
                text = rest;
            }
        }
        while !text.starts_with('"') {
            let (key, rest) = text.split_once('=')?;
            if !matches!(
                key,
                "LC_ALL"
                    | "PATH"
                    | "SDKROOT"
                    | "VSLANG"
                    | "ZERO_AR_DATE"
                    | "MACOSX_DEPLOYMENT_TARGET"
            ) {
                return None;
            }
            text = rest;
            set.push((key.into(), quoted(&mut text)?.into()));
        }
        let cc = PathBuf::from(quoted(&mut text)?);
        if cc != Path::new("cc") && !(cc.is_absolute() && cc.file_name()? == "cc") {
            return None;
        }
        let mut objects = Vec::new();
        let mut args = Vec::new();
        let mut output = false;
        while !text.is_empty() {
            let arg = quoted(&mut text)?;
            let path = Path::new(arg);
            if arg == "-o" {
                if output || Path::new(quoted(&mut text)?) != bin {
                    return None;
                }
                output = true;
                args.extend(["-o".into(), bin.to_str()?.into()]);
            } else if path.extension().is_some_and(|ext| ext == "o") {
                let obj = if path.parent()? == dir.join("objects") {
                    path.to_owned()
                } else if path.starts_with(out) && path.file_name()? == "symbols.o" {
                    let dest = dir.join("objects/symbols.o");
                    fs::rename(path, &dest).ok()?;
                    dest
                } else {
                    return None;
                };
                args.push(obj.to_str()?.into());
                objects.push((obj.clone(), stamp(&obj)?));
            } else if arg.starts_with('@') || arg.contains(out.to_str()?) {
                return None;
            } else {
                args.push(arg.into());
            }
        }
        (output && !objects.is_empty() && bin.is_file()).then_some(Self {
            cc,
            set,
            unset,
            args,
            objects,
        })
    }

    pub(super) fn intact(&self) -> bool {
        self.objects
            .iter()
            .all(|(path, id)| stamp(path).as_ref() == Some(id))
    }

    /// The linker was told to leave out what `--strip-debug` removes.
    pub(super) fn strips_debug(&self) -> bool {
        self.args.iter().any(|arg| arg == "-Wl,-S")
    }

    pub(super) fn run(&self, bin: &Path) -> bool {
        let mut cmd = Command::new(&self.cc);
        strip(&mut cmd);
        crate::s3::strip_child_env(&mut cmd);
        for name in &self.unset {
            cmd.env_remove(name);
        }
        cmd.envs(self.set.iter().map(|(k, v)| (k, v)))
            .args(&self.args);
        // Like rustc, suppress the native linker's own chatter on success.
        // On failure fall through to rustc for its full linker diagnostics.
        cmd.output()
            .is_ok_and(|r| r.status.success() && bin.is_file())
    }

    // Verification reads objects only, never the (potentially huge) binary.
    pub(super) fn digest(&self) -> Option<String> {
        let mut h = Hasher::derive_key("forge relink command v1");
        h.field(serde_json::to_vec(&(&self.cc, &self.set, &self.unset)).ok()?);
        let mut objects = Vec::new();
        for arg in &self.args {
            if arg.ends_with(".o") {
                objects.push(*inputs::digest(Path::new(arg))?.as_bytes());
                h.field("object");
            } else {
                h.field(arg);
            }
        }
        objects.sort_unstable();
        h.field(objects.as_flattened());
        Some(h.hex())
    }
}
