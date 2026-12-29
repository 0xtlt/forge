//! Relink a standalone build after eviction of its database and output.
//! Save only the order of the already verified link inputs and the identity
//! of the result. No binary, response file, user options or command line is
//! stored. Other link recipes stay with the frontend.
use super::super::{Members, Product, State, attest, valid_blob_id, write};
use super::{Inputs, Job, absent, linker, regular};
use crate::hash::{Hasher, hex_of};
use crate::ir_front_end::{Objects, output};
use crate::private_tmp::PrivateDir;
use crate::store::Store;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::Command;

const INDEX: Objects = Objects {
    crate_name: "blood-link-inputs",
    output: "blood-link-inputs",
    made_by: "BLOOD_LINK_BY",
    compiler: "unknown",
    bad: "forge-blood-link-bad",
};
const LIMIT: usize = 1024 * 1024;

#[derive(Serialize, Deserialize)]
enum Input {
    Object(String),
    // Only the original was compiled independently. Never attest the
    // link-specific copy for reuse after an edit of another module.
    Optimized { original: String, linked: String },
    Archive { name: String, digest: String },
}

#[derive(Serialize, Deserialize)]
struct Set {
    key: String,
    thread_libs: bool,
    inputs: Vec<Input>,
    product: Product,
}

// Only reproduce the default, stripped ELF link. Even a corrupt cache
// entry cannot supply an executable, an option or a path to the linker.
fn options(thread_libs: bool) -> Option<Vec<String>> {
    let path = linker()?;
    let name = path.file_name()?.to_str()?.strip_prefix("ld.")?;
    let mut args = vec![
        "--target=x86_64-unknown-linux-gnu".to_owned(),
        format!("-fuse-ld={name}"),
    ];
    args.extend(
        [
            "-Wl,--no-dependent-libraries",
            "-Wl,--gc-sections",
            "-Wl,--build-id=none",
            "-Wl,-z,relro,-z,now",
            "-Wl,--push-state",
            "-Wl,--as-needed",
            "-lm",
        ]
        .map(str::to_owned),
    );
    // Blood 0.0.25 includes the threading and dynamic loading libraries
    // under --as-needed. Keep both supported link recipes closed.
    if thread_libs {
        args.extend(["-ldl", "-lpthread"].map(str::to_owned));
    }
    args.extend(
        [
            "-Wl,--pop-state",
            "-Wl,--icf=safe",
            "-Wl,-z,pack-relative-relocs",
            "-Wl,-s",
        ]
        .map(str::to_owned),
    );
    Some(args)
}

// Blood inserts its inputs between the driver's search paths and
// the link options. Startup files stay with the native driver. This
// selection only affects the optional index, never object verification.
fn direct_inputs<'a>(args: &'a [String], flags: &[String]) -> Option<&'a [String]> {
    let end = args.iter().position(|a| a == "--no-dependent-libraries")?;
    let mut actual = args[end..].iter();
    for flag in flags {
        for token in flag.strip_prefix("-Wl,").unwrap_or(flag).split(',') {
            if actual.next()? != token {
                return None;
            }
        }
    }
    let start = args[..end]
        .iter()
        .rposition(|a| !a.ends_with(".o") && !a.ends_with(".a"))?;
    Some(&args[start + 1..end])
}

// The layout pass and the optional index must recognize the same recipe.
// Driver probes, explicit link options, symbolized and custom links do
// not participate.
pub(in crate::forge_blood) fn recipe<'a>(
    paths: Option<&'a [String]>,
    flags: &'a [String],
) -> Option<(bool, &'a [String])> {
    let thread_libs = flags.iter().any(|a| a == "-lpthread");
    let options = options(thread_libs)?;
    let paths = match paths {
        Some(paths) if flags == options => paths,
        Some(_) => return None,
        None => direct_inputs(flags, &options[2..])?,
    };
    (!paths.is_empty() && paths.len() <= 1024).then_some((thread_libs, paths))
}

const SEPARATE_CODE: &str = "-Wl,-z,separate-code";

// Only touch the linker's private staging file. A missed optimization
// must leave a usable native link. The frontend hashes the final bytes
// before publication and a restored link must match them exactly.
pub(in crate::forge_blood) fn layout(path: &Path) -> Option<()> {
    use crate::store::FileIdentity;
    let md = regular(path)?;
    if md.mode() & 0o7100 != 0o100 || md.nlink() != 1 || md.len() > 16 * 1024 * 1024 {
        return None;
    }
    let before = FileIdentity::from_metadata(&md)?;
    let bytes = forge::coalesce_elf_relro(&fs::read(path).ok()?)?;
    let dir = PrivateDir::new_in(path.parent()?, "blood-layout").ok()?;
    let file = dir.path().join("product");
    fs::write(&file, bytes).ok()?;
    fs::set_permissions(&file, md.permissions()).ok()?;
    if FileIdentity::from_metadata(&regular(path)?)? != before {
        return None;
    }
    fs::rename(file, path).ok()
}

pub(in crate::forge_blood) fn separate_code(cmd: &mut Command, direct: bool) {
    if direct {
        cmd.args(["-z", "separate-code"]);
    } else {
        cmd.arg(SEPARATE_CODE);
    }
}

// Save the link inputs before the native response file disappears.
// The parent publishes the index only after a second source check.
pub(in crate::forge_blood) fn record(
    dir: &Path,
    thread_libs: bool,
    paths: &[String],
    replacements: &BTreeMap<String, String>,
) -> Option<()> {
    let mut inputs = Vec::with_capacity(paths.len());
    for name in paths {
        let path = Path::new(name);
        let extension = path.extension()?.to_str()?;
        if !matches!(extension, "o" | "a") || regular(path)?.len() > 128 * 1024 * 1024 {
            return None;
        }
        let bytes = fs::read(path).ok()?;
        // Blood emits its data-only ELF anchor itself, outside every CC
        // job. Preserve the exact object, including its GNU property note.
        // Application and other compiler jobs must already be in the store.
        let digest = if name.ends_with(".rosetta.o") {
            Store::open(&Store::default_root())
                .ok()?
                .ingest_bytes(&bytes)
                .ok()?
        } else {
            hex_of(&bytes)
        };
        inputs.push(if let Some(copy) = replacements.get(name) {
            let linked = Store::open(&Store::default_root())
                .ok()?
                .ingest_bytes(&fs::read(copy).ok()?)
                .ok()?;
            Input::Optimized {
                original: digest,
                linked,
            }
        } else if extension == "o" {
            Input::Object(digest)
        } else {
            Input::Archive {
                name: path.file_name()?.to_str()?.to_owned(),
                digest,
            }
        });
    }
    write(
        &dir.join("link-inputs"),
        &serde_json::to_vec(&(thread_libs, inputs)).ok()?,
    )
    .ok()
}

impl Inputs {
    fn object_key(&self, state: &State) -> String {
        let mut h = Hasher::derive_key("forge blood standalone object set v1");
        h.field(&self.digest);
        h.field(&self.message);
        // Includes the drivers, flags, directory, mode and exact command.
        h.field(state.build().as_os_str().as_encoded_bytes());
        h.hex()
    }

    pub(super) fn index_objects(&self, state: &State, dir: &Path) -> Option<()> {
        let bytes = fs::read(dir.join("link-inputs")).ok()?;
        let (thread_libs, inputs): (bool, Vec<Input>) = serde_json::from_slice(&bytes).ok()?;
        let store = Store::open(&Store::default_root()).ok()?;
        if inputs.iter().any(|f| match f {
            Input::Object(id) => !store.has_blob(id, None),
            Input::Optimized { original, linked } => {
                !store.has_blob(original, None) || !store.has_blob(linked, None)
            }
            Input::Archive { .. } => false,
        }) {
            return None;
        }
        let key = self.object_key(state);
        let set = Set {
            key,
            thread_libs,
            inputs,
            product: state.product()?,
        };
        let bytes = serde_json::to_vec(&set).ok()?;
        if bytes.len() <= LIMIT {
            INDEX.put(&store, &set.key, &bytes, "Forge", &[]).ok()?;
        }
        Some(())
    }

    fn set(&self, state: &State, store: &Store) -> Option<Set> {
        let key = self.object_key(state);
        let (path, manifest) = store.manifests(&key).max_by_key(|(_, m)| m.created)?;
        let [file] = manifest.outputs.as_slice() else {
            return None;
        };
        if file.rel != INDEX.output || file.size > LIMIT as u64 {
            return None;
        }
        let bytes = store.read_blob(&file.sha).ok()?;
        if bytes.len() as u64 != file.size {
            return None;
        }
        let set: Set = serde_json::from_slice(&bytes).ok()?;
        if set.key != key
            || set.inputs.is_empty()
            || set.inputs.len() > 1024
            || set.product.path != std::env::current_dir().ok()?.join(&self.output)
            || set.product.objects.is_empty()
            || set.inputs.iter().any(|f| match f {
                Input::Optimized { original, linked } => {
                    !valid_blob_id(linked)
                        || original == linked
                        || !set.product.objects.iter().any(|(_, id, _)| id == original)
                }
                _ => false,
            })
            || set.product.objects.iter().any(|(name, hash, by)| {
                name.is_empty()
                    || by != "Forge"
                    || !valid_blob_id(hash)
                    || !set
                        .inputs
                        .iter()
                        .any(|f| matches!(f, Input::Object(id) | Input::Optimized { original: id, .. } if id == hash))
            })
        {
            return None;
        }
        store.touch(&path);
        Some(set)
    }

    // A restored product has a separate proof. It can never put a native
    // receipt in the database, including on an interactive build.
    fn proof(&self, state: &State, product: &Product) -> Option<String> {
        let mut h = Hasher::derive_key("forge blood restored object link v1");
        h.field(self.object_key(state));
        h.field(serde_json::to_vec(product).ok()?);
        Some(h.hex())
    }

    pub(super) fn relinked(&self, state: &State, product: &Product) -> bool {
        absent(&state.dir().join("db"))
            && self.proof(state, product).is_some_and(|proof| {
                fs::read_to_string(state.dir().join("cache/relinked"))
                    .is_ok_and(|saved| saved == proof)
            })
    }

    fn remember(&self, state: &State, product: &Product) -> Option<()> {
        for (_, hash, by) in &product.objects {
            attest(state.dir(), hash, by).ok()?;
        }
        write(
            &state.build().join("product"),
            &serde_json::to_vec(product).ok()?,
        )
        .ok()?;
        write(
            &state.dir().join("cache/relinked"),
            self.proof(state, product)?.as_bytes(),
        )
        .ok()
    }

    pub(in crate::forge_blood) fn restore_objects(
        &self,
        state: &State,
        job: &Job<'_>,
    ) -> Option<Members> {
        if self.workspace() || !absent(Path::new(&self.output)) {
            return None;
        }
        let store = Store::open(&Store::default_root()).ok()?;
        let Set {
            inputs,
            thread_libs,
            product,
            ..
        } = self.set(state, &store)?;
        let scratch = PrivateDir::new("blood-link").ok()?;
        let dir = scratch.path().canonicalize().ok()?;
        let mut clang = Command::new(&job.clang);
        for (i, input) in inputs.iter().enumerate() {
            let (bytes, extension) = match input {
                Input::Object(id) => (store.read_blob(id).ok()?, "o"),
                Input::Optimized { original, linked } => {
                    // Verify the source blob as well as the derived code.
                    store.read_blob(original).ok()?;
                    (store.read_blob(linked).ok()?, "o")
                }
                Input::Archive { name, digest } => {
                    let path = self
                        .archives
                        .iter()
                        .find(|p| p.file_name().is_some_and(|s| s == name.as_str()))?;
                    let bytes = fs::read(path).ok()?;
                    if hex_of(&bytes) != *digest {
                        return None;
                    }
                    (bytes, "a")
                }
            };
            let path = dir.join(format!("{i}.{extension}"));
            fs::write(&path, bytes).ok()?;
            clang.arg(path);
        }
        let result = dir.join("product");
        clang
            .arg("-o")
            .arg(&result)
            .args(options(thread_libs)?)
            .arg(SEPARATE_CODE)
            .env("TMPDIR", &dir);
        let out = output(&mut clang).ok()?;
        if out.status.success() {
            let _ = layout(&result);
        }
        if !out.status.success()
            || !out.stderr.is_empty()
            || !out.stdout.is_empty()
            || regular(&result)?.mode() != product.mode
            || product.mode & 0o7100 != 0o100
            || hex_of(&fs::read(&result).ok()?) != product.digest
            || Self::read(job)?.digest != self.digest
        {
            return None;
        }
        // Never overwrite a file that arrived while the link ran. The
        // scratch device can differ from the destination's.
        let stage = PrivateDir::new_in(product.path.parent()?, "blood-publish").ok()?;
        let file = stage.path().join("product");
        fs::copy(&result, &file).ok()?;
        if regular(&file)?.mode() != product.mode
            || hex_of(&fs::read(&file).ok()?) != product.digest
        {
            return None;
        }
        fs::hard_link(file, &product.path).ok()?;
        let _ = self.remember(state, &product);
        Some(product.objects)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_application_inputs_go_into_a_direct_link_index() {
        let flags = [
            "-Wl,--no-dependent-libraries",
            "-Wl,--gc-sections",
            "-Wl,-z,relro,-z,now",
            "-lm",
        ]
        .map(str::to_owned);
        let mut args = [
            "crt1.o",
            "--threads=1",
            "-L/lib",
            "unit.o",
            "support.o",
            "std.a",
            "--no-dependent-libraries",
            "--gc-sections",
            "-z",
            "relro",
            "-z",
            "now",
            "-lm",
            "-lc",
            "crtn.o",
        ]
        .map(str::to_owned);
        assert_eq!(direct_inputs(&args, &flags), Some(&args[3..6]));
        args[11] = "lazy".into();
        assert_eq!(direct_inputs(&args, &flags), None);
        assert_eq!(direct_inputs(&args[..6], &flags), None);
    }
}
