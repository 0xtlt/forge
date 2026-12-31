//! Resolve local Blood packages before printing a plan or writing generated files.
//! Only the checkout root can authorize fetched dependencies.
use super::{LocalDep, PackageManifest, Result, package, parse_manifest, valid_relative_src};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::ErrorKind;
use std::ops::Range;
use std::path::{Path, PathBuf};

pub struct Packages {
    pub(super) members: Vec<Member>,
    pub(super) lock: Option<PathBuf>,
    pub(super) grants: Vec<String>,
}

pub(super) struct Member {
    pub dir: PathBuf,
    pub dest: String,
    pub text: String,
    pub parsed: PackageManifest,
    pub edits: Vec<(Range<usize>, String)>,
    pub files: Vec<PathBuf>,
}

fn metadata(path: &Path) -> Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_symlink() => {
            Err(format!("Blood input is a symbolic link: {}", path.display()).into())
        }
        Ok(meta) => Ok(Some(meta)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display()).into()),
    }
}

fn file(path: &Path) -> Result<bool> {
    match metadata(path)? {
        None => Ok(false),
        Some(meta) if meta.is_file() => Ok(true),
        Some(_) => Err(format!("expected a regular Blood input file: {}", path.display()).into()),
    }
}

// Inspect each component before canonicalizing. A link in the middle of
// ../shared/src must be reported just like one at the end of the path.
fn directory(path: &Path) -> Result<PathBuf> {
    let mut prefix = PathBuf::new();
    for component in path.components() {
        prefix.push(component);
        if !metadata(&prefix)?.is_some_and(|m| m.is_dir()) {
            return Err(format!("missing Blood directory {}", prefix.display()).into());
        }
    }
    Ok(path.canonicalize()?)
}

fn manifest(dir: &Path) -> Result<String> {
    let path = dir.join("package.blood");
    if !file(&path)? {
        return Err(format!("missing Blood package {}", path.display()).into());
    }
    fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()).into())
}

fn info(dir: &Path) -> Result<(String, Vec<String>)> {
    package::package_info(&manifest(dir)?).map_err(|e| format!("{}: {e}", dir.display()).into())
}

fn ignored(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | ".blood"
            | ".cache"
            | ".forge"
            | "target"
            | "build"
            | "dist"
            | "node_modules"
            | ".zig-cache"
            | "zig-out"
    )
}

/// Visit each input without following links. The visitor chooses which
/// directories to descend into, including where to stop at a package boundary.
fn walk(root: &Path, mut visit: impl FnMut(&Path, &fs::Metadata) -> Result<bool>) -> Result<()> {
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(meta) = metadata(&path)? else {
                continue;
            };
            if !ignored(&entry.file_name().to_string_lossy())
                && visit(&path, &meta)?
                && meta.is_dir()
            {
                pending.push(path);
            }
        }
    }
    Ok(())
}

struct Workspace {
    root: PathBuf,
    dirs: BTreeSet<PathBuf>,
    grants: Vec<String>,
}

impl Workspace {
    fn find(dir: &Path) -> Result<Self> {
        for root in dir.ancestors() {
            let path = root.join("workspace.blood");
            if !file(&path)? {
                continue;
            }
            let (members, mut grants) = package::workspace(&fs::read_to_string(&path)?)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let mut dirs = BTreeSet::new();
            for member in members {
                let rel = valid_relative_src(&member)
                    .map_err(|_| format!("{}: invalid Blood member {member:?}", path.display()))?;
                if rel.ends_with("*") || rel.ends_with("**") {
                    let parent = directory(&root.join(rel.parent().unwrap()))?;
                    walk(&parent, |path, meta| {
                        if !meta.is_dir()
                            || path.file_name().unwrap().to_string_lossy().starts_with('.')
                        {
                            return Ok(false);
                        }
                        if file(&path.join("package.blood"))? {
                            dirs.insert(path.to_owned());
                        }
                        Ok(rel.ends_with("**"))
                    })?;
                } else {
                    dirs.insert(directory(&root.join(rel))?);
                }
            }
            if root != dir && !dirs.contains(dir) {
                continue;
            }
            // Blood merges grants from both root manifests, even when "."
            // is not listed as a member. Never promote a dependency's grants.
            if root != dir && file(&root.join("package.blood"))? {
                grants.extend(info(root)?.1);
            }
            return Ok(Self {
                root: root.to_owned(),
                dirs,
                grants,
            });
        }
        Ok(Self {
            root: dir.to_owned(),
            dirs: BTreeSet::new(),
            grants: Vec::new(),
        })
    }

    fn named(&self) -> Result<BTreeMap<String, PathBuf>> {
        let mut names = BTreeMap::new();
        for dir in &self.dirs {
            let name = info(dir)?.0;
            if names.insert(name.clone(), dir.clone()).is_some() {
                return Err(format!("duplicate Blood workspace package {name:?}").into());
            }
        }
        Ok(names)
    }
}

/// Native includes can be relative to a C source and are not restricted to
/// `src`. Preserve the package layout and binary contents for those inputs.
fn collect(dir: &Path, src: &Path, native: bool) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    walk(if native { dir } else { src }, |path, meta| {
        if meta.is_dir() {
            return Ok(!file(&path.join("package.blood"))?);
        }
        let name = path.file_name().and_then(|n| n.to_str());
        let manifest = matches!(
            name,
            Some("package.blood" | "workspace.blood" | "package.lock")
        );
        let input = if path.extension().is_some_and(|e| e == "blood") {
            path.starts_with(src)
        } else {
            native
        };
        if meta.is_file() && !manifest && input {
            files.push(path.to_owned());
        }
        Ok(false)
    })?;
    files.sort_unstable();
    Ok(files)
}

impl Packages {
    pub fn read(path: &Path) -> Result<Self> {
        let user = directory(path.parent().unwrap())?;
        let mut workspace = Workspace::find(&user)?;
        let lock = workspace.root.join("package.lock");
        let lock = file(&lock)?.then_some(lock);
        let mut named = None;
        let mut dirs = vec![user.clone()];
        let mut destinations = BTreeMap::from([(user, "user".to_owned())]);
        let mut names = BTreeSet::new();
        let mut members = Vec::new();
        // Assign one stable sibling directory per distinct package. Reuse it
        // for diamonds and back edges, leaving cycle diagnostics to Blood.
        while members.len() < dirs.len() {
            let dir = dirs[members.len()].clone();
            let text = manifest(&dir)?;
            let mut parsed = parse_manifest(&text)
                .map_err(|e| format!("{}: {e}", dir.join("package.blood").display()))?;
            if parsed.name == "hub_bridge" || parsed.name.starts_with("hub.") {
                return Err(format!(
                    "{}: Blood package name {:?} conflicts with reserved Hub package names",
                    dir.display(),
                    parsed.name
                )
                .into());
            }
            if !names.insert(parsed.name.clone()) {
                return Err(format!(
                    "{}: duplicate Blood package {:?}",
                    dir.display(),
                    parsed.name
                )
                .into());
            }
            if dir != workspace.root && !parsed.grants.is_empty() {
                return Err(format!(
                    "{}: Blood grants must be declared at the workspace root {}",
                    dir.display(),
                    workspace.root.display()
                )
                .into());
            }
            if members.is_empty() {
                workspace.grants.append(&mut parsed.grants);
            }
            let mut edits = Vec::new();
            for dep in &parsed.local {
                let target = match dep {
                    LocalDep::Path { path, .. } => {
                        if path.is_empty() || Path::new(path).is_absolute() || path.contains('\\') {
                            return Err(format!(
                                "{}: expected a relative Blood .Path dependency, got {path:?}",
                                dir.display()
                            )
                            .into());
                        }
                        directory(&dir.join(path))
                            .map_err(|e| format!("{}: Blood .Path {path:?}: {e}", dir.display()))?
                    }
                    LocalDep::Workspace(name) => {
                        let names = match &named {
                            Some(names) => names,
                            None => named.insert(workspace.named()?),
                        };
                        names.get(name).cloned().ok_or_else(|| {
                            format!("{}: missing Blood workspace member {name:?}, declare it in workspace.blood or use .Path", dir.display())
                        })?
                    }
                };
                let dest = destinations.entry(target.clone()).or_insert_with(|| {
                    let dest = format!("local_{}", dirs.len());
                    dirs.push(target);
                    dest
                });
                if let LocalDep::Path { span, .. } = dep {
                    edits.push((span.clone(), format!("\"../{dest}\"")));
                }
            }
            let src = directory(&dir.join(&parsed.src))?;
            let native = !parsed.c_sources.is_empty() || !parsed.include_dirs.is_empty();
            let files = collect(&dir, &src, native)?;
            for source in &parsed.c_sources {
                let path = dir.join(source);
                if files.binary_search(&path).is_err() {
                    return Err(
                        format!("missing or excluded Blood C source {}", path.display()).into(),
                    );
                }
            }
            for include in &parsed.include_dirs {
                directory(&dir.join(include))?;
            }
            members.push(Member {
                dest: destinations[&dir].clone(),
                dir,
                text,
                parsed,
                edits,
                files,
            });
        }
        Ok(Self {
            members,
            lock,
            grants: workspace.grants,
        })
    }
}
