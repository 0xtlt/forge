//! Optional native cmd/go for a verified toolchain. The Go driver still
//! owns action IDs, build constraints, cache keys, scheduling and linking.
//! Only known source files are overlaid, never the active installation.
use super::GoEnv;
use crate::forge_go::{COMPILE_ENV, VERSION_ENV, env_var, probes};
use crate::hash::Hasher;
use crate::store::FileIdentity;
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

pub(super) const NAME: &str = "forge-go";
pub(super) const ASM: &str = "forge-go-asm";
pub(super) const LINK: &str = "forge-go-link";
pub(in crate::forge_go) const LINK_ID: &str = "__FORGE_GO_LINKER_ID";
const ADDITIONS: &[(&str, &str)] = &[
    ("go/internal/work/forge_driver.go", include_str!("driver.go")),
    ("go/internal/work/forge_asm.go", include_str!("driver_asm.go")),
    ("go/internal/work/forge_compile.go", include_str!("driver_compile.go")),
    ("go/internal/cache/forge_put.go", include_str!("driver_cache.go")),
    ("asm/forge_worker.go", include_str!("asm_worker.go")),
];
const VERSION: &str = "go1.27.5";

struct Edit {
    path: &'static str,
    sha: &'static str,
    changes: &'static [(&'static str, &'static str)],
}

const EDITS: &[Edit] = &[
    // The service and ordinary assembler use the same entry point.
    // Close the root lexer explicitly: a reused assembler cannot rely on
    // process exit to close input files between requests.
    Edit {
        path: "asm/main.go",
        sha: "56d2064cd7fd262cf66f396ba3de81c3a458c9dfee2e9002a0bb5b2f1d5a8645",
        changes: &[
            ("func main() {", "func forgeAssemble() {"),
            ("\tcounter.Open()\n", ""),
            ("\t\tif !ok {\n\t\t\tfailedFile", "\t\tlexer.Close()\n\t\tif !ok {\n\t\t\tfailedFile"),
        ],
    },
    Edit {
        path: "asm/internal/lex/input.go",
        sha: "2e9c95601e13798cd1ffe2b2a27277c40552a8703724c28708b0b6afbe301db7",
        changes: &[("func (in *Input) Close() {\n}", "func (in *Input) Close() {\n\tfor _, r := range in.tr { r.Close() }\n\tin.tr = nil\n}")],
    },
    Edit { path: "asm/internal/flags/flags.go", sha: "bf9d2b28d3e33a8d005e5b34aaf446f3b7793fbc5893667d69f44e70c45ca330", changes: &[] },
    // Frame and line records contain many repeated byte sequences.
    // Use a larger window there, preserving all DWARF data and leaving
    // relocation, section layout, build IDs and signing to cmd/link.
    Edit {
        path: "link/internal/ld/data.go",
        sha: "2f51cea9197f1fc3dc4ccb62738f807400817a9759b960c5fbcf4403d7f5f08d",
        changes: &[(
            "z, err := zlib.NewWriterLevel(&buf, zlib.BestSpeed)",
            "level := zlib.BestSpeed\n\tif ctxt.IsDarwin() && len(syms) != 0 {\n\
             \t\tswitch ldr.SymSect(syms[0]).Name {\n\
             \t\tcase \".debug_frame\": level = 4\n\
             \t\tcase \".debug_line\": level = 2\n\
             \t\t}\n\t}\n\tz, err := zlib.NewWriterLevel(&buf, level)",
        )],
    },
    Edit {
        path: "go/internal/work/shell.go",
        sha: "ffc69d476c2cde44a64c26693b2c9aeb42830ac2777f9f538ef268c86d57be2f",
        changes: &[(
            "\tif cfg.BuildN || cfg.BuildX {\n\t\tvar envcmdline string",
            "\tif out, err, ok := sh.forgeDispatch(dir, env, cmdline); ok { return out, err }\n\tif cfg.BuildN || cfg.BuildX {\n\t\tvar envcmdline string",
        )],
    },
    Edit {
        path: "go/internal/work/action.go",
        sha: "7e264948cdf181f50560cbb21c95b2c526611923ea2e11d859a60f0962e786ec",
        changes: &[("type Builder struct {\n", "type Builder struct {\n\tforgePuts sync.WaitGroup\n")],
    },
    Edit {
        path: "go/internal/work/buildid.go",
        sha: "6de8324513d2a5f9f629e8ae7ede623d1e87ef7b826fd1441265fc845a256555",
        changes: &[
            (
                "\t\t\toutputID, _, err := c.Put(a.actionID, r)",
                "\t\t\tif b.forgePut(c, a.actionID, r) { return nil }\n\t\t\toutputID, _, err := c.Put(a.actionID, r)",
            ),
            (
                "\t\tcmdline := str.StringList(cfg.BuildToolexec, path, \"-V=full\")",
                "\t\tif id := forgeToolID(name, path); id != \"\" { return id }\n\t\tcmdline := str.StringList(cfg.BuildToolexec, path, \"-V=full\")",
            ),
        ],
    },
    Edit {
        path: "go/internal/work/exec.go",
        sha: "2fb323edc6a7643afd74aa757b01e528f6da4857de5984e8e1e66c461b29b534",
        changes: &[
            (
                "\tfor _, file := range inputFiles {\n\t\tfmt.Fprintf(h, \"file %s %s\\n\", file, b.fileHash(filepath.Join(p.Dir, file)))\n\t}\n",
                "\tif p.Standard && len(inputFiles) >= 16 && forgeWrapper() {\n\t\tb.forgeHashFiles(h, p.Dir, inputFiles)\n\t} else {\n\
                 \t\tfor _, file := range inputFiles {\n\t\t\tfmt.Fprintf(h, \"file %s %s\\n\", file, b.fileHash(filepath.Join(p.Dir, file)))\n\t\t}\n\t}\n",
            ),
            ("\t\t\tif err := c.Close(); err != nil {", "\t\t\tb.forgePuts.Wait()\n\t\t\tif err := c.Close(); err != nil {"),
            ("\t\ta.priority = i\n\t}\n", "\t\ta.priority = i\n\t}\n\tb.forgePrepare(all)\n"),
            ("\t\t\ta.json.TimeDone = time.Now()\n\t\t}\n", "\t\t\ta.json.TimeDone = time.Now()\n\t\t}\n\t\tforgeDone(a)\n"),
        ],
    },
    Edit {
        path: "go/internal/cache/prog.go",
        sha: "a7daa1491a65421200f2106ff702aa274d03caab86464f205ec2cb7b774c0fc4",
        changes: &[
            ("bufio.NewWriter(in)", "bufio.NewWriterSize(in, 256 << 10)"),
            ("type ProgCache struct {\n", "type ProgCache struct {\n\tforgePuts sync.WaitGroup\n"),
            ("func (c *ProgCache) Close() error {\n", "func (c *ProgCache) Close() error {\n\tc.forgePuts.Wait()\n"),
        ],
    },
    Edit {
        path: "go/internal/cache/cache.go",
        sha: "22da4896758772a443d90dd148719866d20e811bfefd3668597eae083b6f39b2",
        changes: &[(
            "func PutBytes(c Cache, id ActionID, data []byte) error {\n",
            "func PutBytes(c Cache, id ActionID, data []byte) error {\n\tif p, ok := c.(*ProgCache); ok && p.forgePutBytes(id, data) {\n\t\treturn nil\n\t}\n",
        )],
    },
];

fn sources(go: &GoEnv) -> Option<Vec<(&'static str, String)>> {
    if go.version != VERSION || go.hostos != "darwin" || go.hostarch != "arm64" || go.goos != go.hostos || go.goarch != go.hostarch {
        return None;
    }
    let dir = go.goroot.join("src/cmd");
    let mut files = Vec::new();
    for &(path, text) in ADDITIONS {
        if dir.join(path).try_exists().ok()? {
            return None;
        }
        files.push((path, text.to_owned()));
    }
    for edit in EDITS {
        let mut text = fs::read_to_string(dir.join(edit.path)).ok()?;
        if !crate::sha256::matches(text.as_bytes(), edit.sha) {
            return None;
        }
        for &(from, to) in edit.changes {
            if text.matches(from).count() != 1 {
                return None;
            }
            text = text.replace(from, to);
        }
        files.push((edit.path, text));
    }
    Some(files)
}

pub(super) fn recipe(go: &GoEnv) -> Option<String> {
    let mut h = Hasher::derive_key("forge packaged Go driver v1");
    h.field(VERSION);
    for (name, text) in sources(go)? {
        h.field(name);
        h.field(text);
    }
    Some(h.hex())
}

// Build the tools and compiler in a single cmd/go action graph. They
// share the private cache only for the lifetime of this bootstrap.
pub(super) fn prepare(go: &GoEnv, out: &Path, replace: &mut serde_json::Map<String, serde_json::Value>) -> Result<bool, String> {
    let Some(files) = sources(go) else { return Ok(false) };
    // Only the canonical release identities can be answered in-process.
    // The package binds their exact binaries to their SHA-256 digests.
    for name in ["asm", "compile", "link"] {
        let tool = go.goroot.join("pkg/tool/darwin_arm64").join(name);
        let Ok(out) = Command::new(tool).env_clear().arg("-V=full").output() else { return Ok(false) };
        if !out.status.success() || !out.stderr.is_empty() || out.stdout != format!("{name} version {VERSION}\n").as_bytes() {
            return Ok(false);
        }
    }
    let src = go.goroot.join("src/cmd");
    for (name, text) in files {
        let path = out.join("src").join(format!("driver_{}", name.replace('/', "_")));
        fs::write(&path, text).map_err(|e| e.to_string())?;
        replace.insert(src.join(name).to_string_lossy().into_owned(), path.to_string_lossy().into_owned().into());
    }
    Ok(true)
}

pub(super) fn collect(out: &Path) -> Result<(), String> {
    let tools = out.join("tools");
    for (from, to) in [("compile", "compile"), ("go", NAME), ("link", LINK), ("asm", ASM)] {
        fs::rename(tools.join(from), out.join(to)).map_err(|e| e.to_string())?;
    }
    fs::remove_dir(tools).map_err(|e| e.to_string())
}

// The launcher runs one Go command per process. Restrict the verified
// driver to the same selection and installation, even if discovery occurs
// more than once. A missing or replaced driver leaves cmd/go on PATH.
struct Verified {
    root: PathBuf,
    compiler: PathBuf,
    tools: Tools,
}

pub(super) struct Tools {
    pub(super) compiler: FileIdentity,
    pub(super) driver: FileIdentity,
    pub(super) linker: FileIdentity,
    pub(super) assembler: FileIdentity,
}
static VERIFIED: OnceLock<Verified> = OnceLock::new();

pub(super) fn register(go: &GoEnv, compiler: &Path, tools: Tools) {
    let _ = VERIFIED.set(Verified { root: go.goroot.clone(), compiler: compiler.into(), tools });
}

pub(in crate::forge_go) fn configure(cmd: &mut Command, stock: bool) {
    let Some(verified) = VERIFIED.get() else { return };
    let driver = verified.compiler.with_file_name(NAME);
    let assembler = verified.compiler.with_file_name(ASM);
    let field = |key: &str| cmd.get_envs().find_map(|(k, v)| (k == key).then_some(v).flatten());
    let compiler = (!stock).then_some(verified.compiler.as_os_str());
    let version = (!stock).then_some(OsStr::new(VERSION));
    if cmd.get_program() != "go"
        || cmd.get_current_dir().is_some()
        || field(COMPILE_ENV) != compiler
        || field(VERSION_ENV) != version
        || env_var("CGO_ENABLED").is_some_and(|v| !matches!(v.as_str(), "0" | "1"))
        || ["GOEXPERIMENT", "GOTOOLDIR", "GODEBUG", "GOFIPS140"].iter().any(|key| env_var(key).is_some())
        || probes::stock_root().as_ref() != Some(&verified.root)
        || FileIdentity::from_path(&verified.compiler) != Some(verified.tools.compiler)
        || FileIdentity::from_path(&driver) != Some(verified.tools.driver)
        || FileIdentity::from_path(&assembler) != Some(verified.tools.assembler)
        || FileIdentity::from_path(&verified.compiler.with_file_name(LINK)) != Some(verified.tools.linker)
    {
        return;
    }
    let Ok(forge) = env::current_exe() else { return };
    let mut next = Command::new(driver);
    next.args(cmd.get_args());
    for (k, v) in cmd.get_envs() {
        if let Some(v) = v {
            next.env(k, v);
        } else {
            next.env_remove(k);
        }
    }
    next.env("GOROOT", &verified.root).env("__FORGE_GO_DRIVER", forge);
    // In cache mode only the dispatcher changes. All tools, including
    // compilation and assembly of the standard library, stay stock.
    if !stock {
        next.env(LINK_ID, verified.tools.linker.stamp_string()).env("__FORGE_GO_ASM", assembler);
    }
    *cmd = next;
}

/// Recheck the file verified by the parent before each ordinary PIE link.
/// No executable path is taken from the link receipt.
pub(in crate::forge_go) fn linker() -> Option<PathBuf> {
    let identity = env_var(LINK_ID)?;
    let link = Path::new(&env_var(COMPILE_ENV)?).with_file_name(LINK);
    (link.is_absolute() && FileIdentity::from_path(&link)?.stamp_string() == identity).then_some(link)
}
