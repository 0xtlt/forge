//! A host-only cmd/compile. The standard compiler builds exactly the same
//! arm64 lowering rules, but need not compile the other ten backends.
//! The installed Go distribution and the application's flags stay intact.

use super::GoEnv;
use std::fs;

pub(super) const MAIN: &str = "../main.go";
pub(super) const STANDBY: &str = "ssagen/forge_standby.go";
const MAIN_SHA: &str = "e729f903c8380e4abeb06a0191bd74638d290356b2b8a69a6170e8b5730d746b";
const CONFIG_SHA: &str = "064c69f9217f704adf726980edb6cb7fd1fda99a9204f573db54a620ba891746";

/// Only generated rules for architectures removed from NewConfig. Keep all
/// generic rules, opcode definitions, and the complete arm64 implementation.
pub(super) const OMIT: &[&str] = &[
    "386",
    "386splitload",
    "AMD64",
    "AMD64latelower",
    "AMD64splitload",
    "ARM",
    "LOONG64",
    "LOONG64latelower",
    "MIPS",
    "MIPS64",
    "MIPS64latelower",
    "PPC64",
    "PPC64latelower",
    "RISCV64",
    "RISCV64latelower",
    "S390X",
    "Wasm",
];

/// Unknown releases, local changes to either dispatch table and cross
/// builds all keep the portable compiler and its own cache key.
pub(super) fn select(env: &GoEnv, sources: &[(&str, String)]) -> Option<String> {
    if !matches!(env.version.as_str(), "go1.27.4" | "go1.27.5")
        || env.hostos != "darwin"
        || env.goos != env.hostos
        || env.hostarch != "arm64"
        || env.goarch != env.hostarch
    {
        return None;
    }
    let config = &sources.iter().find(|(file, _)| *file == "ssa/config.go")?.1;
    let main = fs::read_to_string(env.goroot.join("src/cmd/compile/main.go")).ok()?;
    (crate::sha256::matches(config.as_bytes(), CONFIG_SHA) && crate::sha256::matches(main.as_bytes(), MAIN_SHA)).then_some(main)
}

pub(super) fn specialize(sources: &mut [(&str, String)]) -> Result<(), String> {
    let source = |file: &str| sources.iter().position(|(name, _)| *name == file).ok_or("missing architecture dispatch");
    let (main, config) = (source(MAIN)?, source("ssa/config.go")?);
    let text = &sources[main].1;
    // Keep Go's explicit refusal in main when GOARCH is not supported.
    let mut out = String::new();
    for line in text.split_inclusive('\n') {
        if let Some(name) = line.trim().strip_prefix("\"cmd/compile/internal/").and_then(|s| s.strip_suffix('"'))
            && !matches!(name, "arm64" | "base" | "gc" | "ssagen")
        {
            continue;
        }
        if line.ends_with(".Init,\n") && !line.ends_with("arm64.Init,\n") {
            continue;
        }
        out.push_str(line);
    }
    let text = &sources[config].1;
    let at = |s: &str, part: &str| s.find(part).ok_or("unrecognized SSA architecture dispatch");
    let start = at(text, "\tswitch arch {\n")? + "\tswitch arch {\n".len();
    let cases = &text[start..];
    let arm = at(cases, "\tcase \"arm64\":")?;
    let end = arm + 1 + at(&cases[arm + 1..], "\tcase ")?;
    let default = at(cases, "\tdefault:\n")?;
    if end > default || !cases[arm..end].contains("rewriteValueARM64") || !out.contains("arm64.Init,") {
        return Err("unrecognized arm64 backend".into());
    }
    sources[config].1 = format!("{}{}{}", &text[..start], &cases[arm..end], &cases[default..]);
    sources[main].1 = out;
    Ok(())
}

#[test]
fn keep_the_native_rules_and_the_unknown_architecture_errors() {
    let main = "\t\"cmd/compile/internal/arm\"\n\t\"cmd/compile/internal/arm64\"\n\t\"cmd/compile/internal/gc\"\n\t\"arm\": arm.Init,\n\t\"arm64\": arm64.Init,\nrefuse\n";
    let config = "prefix\n\tswitch arch {\n\tcase \"arm\": rewriteARM\n\tcase \"arm64\": rewriteValueARM64\n\tcase \"wasm\": rewriteWasm\n\tdefault:\nrefuse\n";
    let mut sources = [(MAIN, main.into()), ("ssa/config.go", config.into())];
    specialize(&mut sources).unwrap();
    assert_eq!(sources[0].1, "\t\"cmd/compile/internal/arm64\"\n\t\"cmd/compile/internal/gc\"\n\t\"arm64\": arm64.Init,\nrefuse\n");
    assert_eq!(sources[1].1, "prefix\n\tswitch arch {\n\tcase \"arm64\": rewriteValueARM64\n\tdefault:\nrefuse\n");
    assert!(specialize(&mut sources).is_err());
    assert!(OMIT.iter().all(|s| !s.starts_with("ARM64")));
}

/// Walk's non-empty interface layout and type-switch clause invariants
/// depend on this source revision. An unknown layout keeps stock lowering.
pub(super) fn interfaces(go: &GoEnv) -> Option<[(&'static str, String); 3]> {
    if go.version != "go1.27.5" {
        return None;
    }
    let dir = go.goroot.join("src/cmd/compile/internal/walk");
    if dir.join("forge_interfaces.go").try_exists().ok()? {
        return None;
    }
    let edit = |name: &str, digest: &str, anchor: &str, patch: &str| {
        let file = fs::read_to_string(dir.join(name)).ok()?;
        (crate::sha256::matches(file.as_bytes(), digest) && file.matches(anchor).count() == 1).then(|| file.replace(anchor, patch))
    };
    let switch = edit(
        "switch.go",
        "590c8427daa18c219bf719d3364fa05de25138bcfe014636d87f21e8188c0d48",
        "func (s *typeSwitch) flush(cc []typeClause, compiled *ir.Nodes) {\n",
        "func (s *typeSwitch) flush(cc []typeClause, compiled *ir.Nodes) {\n\tif forgeShortSwitch(cc, compiled) { return }\n",
    )?;
    let compare = edit(
        "compare.go",
        "8a2013176ccf274d5bea76121c8103d9c0c11677c8469093c2d4c8205f4a0994",
        "\teqtab, eqdata := compare.EqInterface(n.X, n.Y)\n",
        "\teqtab, call := compare.EqInterface(n.X, n.Y)\n\tvar eqdata ir.Node = call\n\
         \tif !swap && !n.X.Type().IsEmptyInterface() && forgeOptimizeInterfaces() {\n\
         \t\teqdata = forgeDirectCompare(eqtab.X, call)\n\t}\n",
    )?;
    Some([("walk/switch.go", switch), ("walk/compare.go", compare), ("walk/forge_interfaces.go", include_str!("walk_forge.go").to_string())])
}

/// Let the verified driver start this compiler ahead of its package.
pub(super) fn standby(go: &GoEnv, sources: &mut Vec<(&'static str, String)>) {
    let Some((_, main)) = sources.iter_mut().find(|(name, _)| *name == MAIN) else { return };
    let (start, end) = ("func main() {\n", "\tgc.Main(archInit)\n");
    if go.version != "go1.27.5" || [start, end].iter().any(|line| main.matches(line).count() != 1) || go.goroot.join("src/cmd/compile/internal").join(STANDBY).exists() {
        return;
    }
    *main = main.replace(start, &format!("{start}\tssagen.ForgeStandby()\n")).replace(end, &format!("{end}\tssagen.ForgeFinished()\n"));
    sources.push((STANDBY, include_str!("ssagen_standby.go").into()));
}

/// The leaf hook must be paired with the original pass list and the exact
/// block and debug-position bookkeeping that forgeLeaf replaces.
pub(super) fn direct(go: &GoEnv, sources: &mut [(&str, String)]) -> bool {
    if go.version != "go1.27.5" {
        return false;
    }
    let known = |path, sha| sources.iter().any(|(name, text)| *name == path && crate::sha256::matches(text.as_bytes(), sha));
    if !known("ssa/compile.go", "54b63658b9e2823e61c7dffbca82a28ee6690640a7aa976b0359ce753f5bb342")
        || !known("ssagen/ssa.go", "c4049961202dbfdf8b281b857a55e62ddbab04e109c1722aecbbf0a794983f81")
    {
        return false;
    }
    let Some((_, text)) = sources.iter_mut().find(|(name, _)| *name == "ssagen/ssa.go") else { return false };
    let anchor = "\t// Emit basic blocks\n\tfor i, b := range f.Blocks {\n";
    if text.matches(anchor).count() != 1 {
        return false;
    }
    *text = text.replace(anchor, &format!("{anchor}\t\tif i == 0 && forgeLeaf(&s, f, valueToProgAfter) {{ break }}\n"));
    true
}
