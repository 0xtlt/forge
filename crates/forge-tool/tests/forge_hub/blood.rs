//! Forge Hub Blood manifest validation and live Blood v0.0.28 integration tests.
use super::*;
use std::path::Path;

const SUPPORTED_HOST: bool = cfg!(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
));

pub(super) fn blood_compiler() -> Option<PathBuf> {
    if !SUPPORTED_HOST {
        return None;
    }
    let explicit = std::env::var_os("FORGE_BLOOD_BIN").filter(|v| !v.is_empty());
    let path = PathBuf::from(explicit.clone().unwrap_or_else(|| "blood".into()));
    let out = match Command::new(&path).arg("--version").output() {
        Ok(o) if o.status.success() => o,
        other => {
            assert!(
                explicit.is_none(),
                "expected Blood v0.0.28 at {}: {other:?}",
                path.display()
            );
            eprintln!("skipping Blood Hub test because blood is unavailable");
            return None;
        }
    };
    let version = [out.stdout, out.stderr].concat();
    if !version.starts_with(b"blood 0.0.28 ") {
        assert!(
            explicit.is_none(),
            "expected Blood v0.0.28 at {}, found {}",
            path.display(),
            String::from_utf8_lossy(&version).trim()
        );
        eprintln!("skipping Blood Hub test because blood 0.0.28 is unavailable");
        return None;
    }
    Some(path.canonicalize().unwrap_or(path))
}

fn blood_cmd(p: &Project, blood: &Path) -> Command {
    let mut cmd = p.command();
    cmd.env("FORGE_BLOOD_BIN", blood);
    cmd
}

fn blood_ok(p: &Project, blood: &Path, args: &[&str]) -> Output {
    let o = blood_cmd(p, blood).args(args).output().unwrap();
    assert!(o.status.success(), "{args:?}: {}", text(&o.stderr));
    o
}

pub(super) fn put_blood_pkg(p: &Project, dir: &str, name: &str, entry: Option<&str>, file: &str, src: &str) {
    fs::create_dir_all(p.0.join(dir)).unwrap();
    let entry_line = entry.map_or(String::new(), |e| format!("    entry: {e:?}\n"));
    p.put(
        &format!("{dir}/package.blood"),
        &format!("Package {{\n    name: {name:?}\n    src: \".\"\n{entry_line}}}\n"),
    );
    p.put(&format!("{dir}/{file}"), src);
}

// ============================================================================
// 1. Always-run manifest & plan validation tests (no `blood` binary required)
// ============================================================================

#[test]
fn blood_rejects_rt_prefix_and_namespace_on_non_blood_and_standalone_bin() {
    let p = Project::new();
    p.put("app.c", "int main(void) { return 0; }\n");
    p.put("app.rs", "fn main() {}\n");
    put_blood_pkg(
        &p,
        "solo",
        "solo",
        Some("solo.main"),
        "main.blood",
        "namespace solo\npub fn main() {}\n",
    );

    // Non-Blood modules reject rt_prefix and namespace.
    for (lang, spec, field) in [
        ("c", "sources=['app.c']", "rt_prefix='custom_rt'"),
        ("rust", "root='app.rs'", "namespace='my.ns'"),
    ] {
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='app'
[modules.app]
lang='{lang}'
{spec}
{field}
[targets.app]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(
            &["build", "--plan"],
            "rt_prefix and namespace require lang = 'blood'",
        );
    }

    // Standalone Blood bin rejects rt_prefix and namespace.
    for field in ["rt_prefix='custom_rt'", "namespace='solo'"] {
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='solo'
[modules.app]
lang='blood'
root='solo/package.blood'
{field}
[targets.solo]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(
            &["build", "--plan"],
            "standalone Blood bin does not support rt_prefix or namespace",
        );
    }
    assert!(!p.0.join("target").exists());
}

#[test]
fn blood_rejects_invalid_and_duplicate_rt_prefix() {
    if !SUPPORTED_HOST {
        return;
    }
    let p = Project::new();
    p.put("app.c", "int main(void) { return 0; }\n");
    put_blood_pkg(&p, "b1", "b1", None, "lib.blood", "namespace b1\n");
    put_blood_pkg(&p, "b2", "b2", None, "lib.blood", "namespace b2\n");

    let too_long = "a".repeat(33);
    for bad in [
        "blood",
        "",
        "trailing_",
        "_leading",
        "1digit",
        "bad-char",
        too_long.as_str(),
    ] {
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.b1]
lang='blood'
root='b1/package.blood'
rt_prefix='{bad}'
exports=['fn f(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['b1']
[targets.player]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(&["build", "--plan"], "invalid Blood rt_prefix");
    }

    // Exactly 32 ASCII chars is accepted.
    let max_len = "a".repeat(32);
    p.put(
        "forge.toml",
        &format!(
            r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.b1]
lang='blood'
root='b1/package.blood'
rt_prefix='{max_len}'
exports=['fn f(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['b1']
[targets.player]
kind='bin'
entry='app'
"#
        ),
    );
    p.ok(&["build", "--plan"]);

    // Duplicate rt_prefix across two Blood modules is rejected.
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.b1]
lang='blood'
root='b1/package.blood'
rt_prefix='same_rt'
exports=['fn f(x:u32)->u32']
[modules.b2]
lang='blood'
root='b2/package.blood'
rt_prefix='same_rt'
exports=['fn g(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['b1','b2']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.fail(&["build", "--plan"], "duplicate Blood rt_prefix");
    assert!(!p.0.join("target").exists());
}

#[test]
fn blood_rejects_invalid_namespace() {
    if !SUPPORTED_HOST {
        return;
    }
    let p = Project::new();
    p.put("app.c", "int main(void) { return 0; }\n");
    put_blood_pkg(&p, "dsp", "dsp", None, "lib.blood", "namespace dsp\n");

    for bad in ["", ".leading", "trailing.", "a..b", "1bad", "bad-ns"] {
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
namespace='{bad}'
exports=['fn f(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(&["build", "--plan"], "invalid Blood namespace");
    }

    // Valid dotted namespace passes --plan.
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
namespace='dsp.sub_ns'
exports=['fn f(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.ok(&["build", "--plan"]);
    assert!(!p.0.join("target").exists());
}

#[test]
fn blood_rejects_unsupported_module_fields() {
    let p = Project::new();
    p.put("app.c", "int main(void) { return 0; }\n");
    p.put("lib.h", "uint32_t f(uint32_t);\n");
    p.put("go.mod", "module example.org/bad\n\ngo 1.24\n");
    put_blood_pkg(&p, "dsp", "dsp", None, "lib.blood", "namespace dsp\n");

    for (extra, why) in [
        (
            "root='dsp/package.blood'\nsources=['dsp/lib.blood']",
            "no sources, header or frameworks",
        ),
        (
            "root='dsp/package.blood'\nheader='lib.h'",
            "no sources, header or frameworks",
        ),
        (
            "root='dsp/lib.blood'",
            "Blood requires root = 'path/package.blood'",
        ),
        (
            "root='dsp/package.blood'\ngo_mod='go.mod'",
            "go_mod and package require lang = 'go'",
        ),
        (
            "root='dsp/package.blood'\npackage='.'",
            "go_mod and package require lang = 'go'",
        ),
        (
            "root='dsp/package.blood'\nzig_allocator=true",
            "zig_allocator needs a Zig module",
        ),
    ] {
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
lang='blood'
{extra}
exports=['fn f(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(&["build", "--plan"], why);
    }
    assert!(!p.0.join("target").exists());
}

#[test]
fn blood_rejects_ownership_and_resource_contracts() {
    if !SUPPORTED_HOST {
        return;
    }
    let p = Project::new();
    p.put("app.c", "int main(void) { return 0; }\n");
    p.put("leaf.c", "static uint32_t noop(void) { return 0; }\n");
    put_blood_pkg(&p, "dsp", "dsp", None, "lib.blood", "namespace dsp\n");
    put_blood_pkg(
        &p,
        "entry",
        "entry",
        Some("entry.main"),
        "main.blood",
        "namespace entry\npub fn main() {}\n",
    );

    let cases = [
        "exports=['fn pass_bytes(x:OwnedBytes)->OwnedBytes']",
        "exports=['fn pass_str(x:OwnedString)->OwnedString']",
        "exports=['record Item { v:u32 }','fn pass_vec(x:OwnedVec<Item>)->OwnedVec<Item>']",
        "exports=['resource Handle','fn make()->Own<Handle>']",
        "exports=['resource Handle','fn read(h:Borrow<Handle>)->u32']",
    ];
    for exports in cases {
        // Rejected when exported by a Blood provider.
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
{exports}
[modules.app]
lang='c'
sources=['app.c']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(
            &["build", "--plan"],
            "do not yet support ownership or resource types",
        );

        // Also rejected when imported by a Blood module from a non-Blood provider.
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.leaf]
lang='c'
sources=['leaf.c']
{exports}
[modules.app]
lang='blood'
root='entry/package.blood'
deps=['leaf']
[targets.player]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(
            &["build", "--plan"],
            "do not yet support ownership or resource types",
        );
    }
    assert!(!p.0.join("target").exists());
}

#[test]
fn blood_rejects_required_lto_and_bin_exports() {
    let p = Project::new();
    p.put(
        "leaf.c",
        "static uint32_t bias(uint32_t x) { return x + 1; }\n",
    );
    p.put("app.c", "int main(void) { return 0; }\n");
    p.put("api.forge", "fn f(x:u32)->u32\n");
    put_blood_pkg(
        &p,
        "entry",
        "entry",
        Some("entry.main"),
        "main.blood",
        "namespace entry\npub fn main() {}\n",
    );
    put_blood_pkg(&p, "dsp", "dsp", None, "lib.blood", "namespace dsp\n");

    // Both standalone and mixed Blood bin reject `exports` and `iface`.
    for (deps, contract) in [
        ("deps=[]", "exports=['fn f(x:u32)->u32']"),
        ("deps=[]", "iface='api.forge'"),
        ("deps=['leaf']", "exports=['fn f(x:u32)->u32']"),
        ("deps=['leaf']", "iface='api.forge'"),
    ] {
        p.put(
            "forge.toml",
            &format!(
                r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.leaf]
lang='c'
sources=['leaf.c']
exports=['fn bias(x:u32)->u32']
[modules.app]
lang='blood'
root='entry/package.blood'
{deps}
{contract}
[targets.player]
kind='bin'
entry='app'
"#
            ),
        );
        p.fail(
            &["build", "--plan"],
            "put Blood exports in a library module separate from a standalone bin entry",
        );
    }

    if !SUPPORTED_HOST {
        return;
    }

    // lto = "required" is rejected when a mixed Blood module is present.
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[profile.release]
lto='required'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
exports=['fn f(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    for args in [
        &["build", "--release", "--plan"][..],
        &["build", "--release"],
    ] {
        p.fail(
            args,
            "required Hub LTO is unavailable across Blood staticlib modules",
        );
    }
    p.ok(&["build", "--release", "--no-lto", "--plan"]);
    p.ok(&["build", "--plan"]);
    assert!(!p.0.join("target").exists());
}

#[test]
fn blood_plan_reports_standalone_vs_mixed_linker() {
    let p = Project::new();
    p.put(
        "leaf.c",
        "static uint32_t bias(uint32_t x) { return x + 1; }\n",
    );
    put_blood_pkg(
        &p,
        "solo",
        "solo",
        Some("solo.main"),
        "main.blood",
        "namespace solo\npub fn main() {}\n",
    );
    put_blood_pkg(
        &p,
        "mixed",
        "mixed",
        Some("mixed.main"),
        "main.blood",
        "namespace mixed\npub fn main() {}\n",
    );
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='solo'
[modules.leaf]
lang='c'
sources=['leaf.c']
exports=['fn bias(x:u32)->u32']
[modules.solo_app]
lang='blood'
root='solo/package.blood'
[modules.mixed_app]
lang='blood'
root='mixed/package.blood'
deps=['leaf']
[targets.solo]
kind='bin'
entry='solo_app'
[targets.mixed]
kind='bin'
entry='mixed_app'
"#,
    );

    let solo_plan = text(&p.ok(&["build", "--plan", "--target", "solo"]).stdout);
    assert!(
        solo_plan.contains("solo_app (blood) deps=[] abi=entry")
            && solo_plan.contains("bin solo (system, Blood native link)"),
        "{solo_plan}"
    );

    if SUPPORTED_HOST {
        let mixed_plan = text(&p.ok(&["build", "--plan", "--target", "mixed"]).stdout);
        assert!(
            mixed_plan.contains("mixed_app (blood) deps=[\"leaf\"] abi=entry")
                && mixed_plan.contains("bin mixed (system, native link)"),
            "{mixed_plan}"
        );
    }
    assert!(!p.0.join("target").exists());
}

fn blood_fixture() -> Project {
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
exports=['fn gain(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put(
        "app.c",
        "#include <stdio.h>\nint main(void) { printf(\"%u\\n\", dsp_gain(7)); return 0; }\n",
    );
    put_blood_pkg(
        &p,
        "dsp",
        "dsp",
        None,
        "lib.blood",
        "namespace dsp\npub fn gain(x: u32) -> u32 { x ^ 3u32 }\n",
    );
    p
}

#[test]
fn blood_plan_reports_invalid_local_and_link_only_inputs() {
    if !SUPPORTED_HOST {
        return;
    }
    let p = blood_fixture();
    p.put(
        "dsp/package.blood",
        r#"Package { name: "dsp", deps: [Dep { name: "missing", source: .Path { path: "../missing" } }] }"#,
    );
    p.fail(&["build", "--plan"], "Blood .Path \"../missing\"");
    p.put(
        "dsp/package.blood",
        r#"Package { name: "dsp", deps: [Dep { name: "shared", source: .Path { path: "..\é" } }] }"#,
    );
    p.fail(
        &["build", "--plan"],
        "unsupported escape in Blood manifest string",
    );
    p.put(
        "dsp/package.blood",
        r#"Package { name: "dsp", ffi: Ffi { common: Link { lib_dirs: ["lib"] } } }"#,
    );
    p.fail(
        &["build", "--plan"],
        "Blood staticlib cannot embed `lib_dirs`",
    );
    for (spec, error) in [
        (
            r#"c_sources: ["missing.c"]"#,
            "missing or excluded Blood C source",
        ),
        (
            r#"include_dirs: ["../headers"]"#,
            "must stay inside the package",
        ),
    ] {
        p.put(
            "dsp/package.blood",
            &format!(r#"Package {{ name: "dsp", ffi: Ffi {{ common: Link {{ {spec} }} }} }}"#),
        );
        p.fail(&["build", "--plan"], error);
    }
    assert!(!p.0.join("target").exists());
}

#[cfg(unix)]
#[test]
fn blood_rejects_symlink_inputs_with_their_paths() {
    if !SUPPORTED_HOST {
        return;
    }
    let p = blood_fixture();
    for file in ["dsp/alias.blood", "dsp/package.lock", "dsp/nested"] {
        let path = p.0.canonicalize().unwrap().join(file);
        std::os::unix::fs::symlink("missing", &path).unwrap();
        p.fail(
            &["build", "--plan"],
            &format!("symbolic link: {}", path.display()),
        );
        fs::remove_file(path).unwrap();
    }
    assert!(!p.0.join("target").exists());
}

// ============================================================================
// 2. Live Blood v0.0.28 Hub integration tests
// ============================================================================

#[test]
fn blood_stages_transitive_paths_and_named_workspace_members() {
    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = blood_fixture();
    let dep = r#"Dep { name: "shared", source: .Path { path: "../shared" }, caps: [.Clock] }"#;
    let manifest = format!("Package {{ name: \"dsp\", deps: [{dep}] }}\n");
    p.put("dsp/package.blood", &manifest);
    p.put(
        "dsp/lib.blood",
        "namespace dsp\npub fn gain(x: u32) -> u32 { shared.f(x) }\n",
    );
    put_blood_pkg(
        &p,
        "shared",
        "shared",
        None,
        "lib.blood",
        "namespace shared\npub fn f(x: u32) -> u32 { math.f(x) }\n",
    );
    p.put(
        "shared/package.blood",
        r#"Package { name: "shared", caps: [.Clock], deps: [Dep { name: "math", source: DepSource.Path { path: r"../math" } }] }"#,
    );
    put_blood_pkg(
        &p,
        "math",
        "math",
        None,
        "lib.blood",
        "namespace math\npub fn f(x: u32) -> u32 { x ^ 3u32 }\n",
    );
    let run = blood_ok(&p, &blood, &["hub", "run"]);
    assert_eq!(text(&run.stdout), "4\n");
    let staged = p.dir().join("dev/player/gen/dsp");
    let read = |file: &str| fs::read_to_string(staged.join(file)).unwrap();
    assert!(!read("user/package.blood").contains("../shared"));
    assert_eq!(
        fs::read_to_string(p.0.join("dsp/package.blood")).unwrap(),
        manifest
    );

    // Link flags of unrelated members must not constrain the static library.
    fs::create_dir(p.0.join("tool")).unwrap();
    p.put(
        "tool/package.blood",
        r#"Package { name: "tool", ffi: Ffi { common: Link { libs: ["m"] } } }"#,
    );
    p.put("workspace.blood", r#"Workspace { members: ["*"] }"#);
    p.put(
        "dsp/package.blood",
        r#"Package { name: "dsp", deps: [Dep { name: "shared", caps: [.Clock] }] }"#,
    );
    p.put(
        "math/lib.blood",
        "namespace math\npub fn f(x: u32) -> u32 { x ^ 2u32 }\n",
    );
    let run = blood_ok(&p, &blood, &["hub", "run"]);
    assert_eq!(text(&run.stdout), "5\n");
}

#[test]
fn blood_stages_fetched_dependencies_with_the_root_lock_and_grants() {
    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = blood_fixture();
    // Have Blood produce a real lock and package cache from a local mirror.
    // The transitive .Clock edge requires an explicit grant at the root.
    // Blood requires a local repository URL without spaces.
    let mirror = std::env::temp_dir().join(format!("forge-blood-pkgs-{}", std::process::id()));
    fs::create_dir(&mirror).unwrap();
    let mirror = Project(mirror);
    for name in ["shared", "schedule"] {
        fs::create_dir_all(mirror.0.join("pkg").join(name)).unwrap();
    }
    mirror.put("workspace.blood", r#"Workspace { members: ["pkg/*"] }"#);
    mirror.put(
        "pkg/shared/package.blood",
        r#"Package { name: "shared", caps: [.Clock], deps: [Dep { name: "schedule", caps: [.Clock] }] }"#,
    );
    mirror.put(
        "pkg/shared/lib.blood",
        "namespace shared\npub fn f(x: u32) -> u32 { schedule.f(x) }\n",
    );
    mirror.put(
        "pkg/schedule/package.blood",
        r#"Package { name: "schedule", caps: [.Clock] }"#,
    );
    mirror.put(
        "pkg/schedule/lib.blood",
        "namespace schedule\npub fn f(x: u32) -> u32 { x ^ 1u32 }\n",
    );
    for args in [
        &["init"][..],
        &["add", "pkg", "workspace.blood"],
        &["commit", "-m", "Add packages"],
        &["tag", "v0.0.28"],
    ] {
        let out = Command::new("git")
            .current_dir(&mirror.0)
            .env("GIT_CONFIG_GLOBAL", p.0.join("gitconfig"))
            .args([
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.invalid",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    }
    let packages = |cmd: &mut Command| {
        cmd.env("BLOOD_PKG_OFFICIAL_REPO", &mirror.0)
            .env("BLOOD_PKG_CACHE", p.0.join("packages"))
            .env("BLOOD_PKG_ALLOW_LOCAL", "1");
    };
    let grant = r#"Grant { via: ["shared", "schedule"], source: .Blood, caps: [.Clock] }"#;
    let dep = r#"Dep { name: "shared", source: .Blood, caps: [.Clock] }"#;
    let manifest = format!("Package {{ name: \"dsp\", grants: [{grant}], deps: [{dep}] }}\n");
    p.put("dsp/package.blood", &manifest);
    p.put(
        "dsp/lib.blood",
        "namespace dsp\npub fn gain(x: u32) -> u32 { shared.f(x) }\n",
    );
    let mut lock = Command::new(&blood);
    packages(&mut lock);
    let out = lock
        .current_dir(p.0.join("dsp"))
        .env_remove("BLOOD_OFFLINE")
        .args(["pkg", "lock"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    let lock = fs::read_to_string(p.0.join("dsp/package.lock")).unwrap();
    let run = || {
        let mut cmd = blood_cmd(&p, &blood);
        packages(&mut cmd);
        cmd.env("BLOOD_OFFLINE", "1")
            .args(["hub", "run"])
            .output()
            .unwrap()
    };
    let out = run();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(text(&out.stdout), "6\n");
    let staged = p.dir().join("dev/player/gen/dsp");
    let read = |file: &str| fs::read_to_string(staged.join(file)).unwrap();
    assert_eq!(read("package.lock"), lock);
    assert!(!staged.join("user/package.lock").exists());
    assert!(read("workspace.blood").contains(grant));
    assert!(read("hub_bridge/package.blood").contains("caps: [.Clock]"));
    assert!(!read("user/package.blood").contains("grants:"));
    assert_eq!(
        fs::read_to_string(p.0.join("dsp/package.blood")).unwrap(),
        manifest
    );

    // In a parent workspace the root owns both the lock and the grants.
    p.put(
        "workspace.blood",
        &format!("Workspace {{ members: [\"dsp\"], grants: [{grant}] }}"),
    );
    p.put(
        "dsp/package.blood",
        &format!("Package {{ name: \"dsp\", deps: [{dep}] }}"),
    );
    p.put("package.lock", &format!("// parent\n{lock}"));
    p.put("dsp/package.lock", "invalid member lock");
    let out = run();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(text(&out.stdout), "6\n");
    assert_eq!(read("package.lock"), format!("// parent\n{lock}"));
    assert!(read("workspace.blood").contains(grant));

    p.put("workspace.blood", r#"Workspace { members: ["dsp"] }"#);
    let denied = run();
    assert!(
        !denied.status.success() && text(&denied.stderr).contains("root Grant"),
        "{denied:?}"
    );
}

#[test]
fn blood_stages_native_sources_and_includes_outside_src() {
    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = blood_fixture();
    for dir in ["src", "native", "include", "target", ".blood", ".git"] {
        fs::create_dir_all(p.0.join("dsp").join(dir)).unwrap();
    }
    fs::rename(p.0.join("dsp/lib.blood"), p.0.join("dsp/src/lib.blood")).unwrap();
    p.put(
        "dsp/package.blood",
        r#"Package {
    name: "dsp", src: "src"
    ffi: Ffi {
        symbols: ["twice"]
        common: Link { c_sources: ["native/tw.c"], include_dirs: ["include"] }
    }
}"#,
    );
    p.put(
        "dsp/native/tw.c",
        r#"#include <stdio.h>
#include "tw.h"
unsigned twice(unsigned x) { return x * FACTOR; }
__attribute__((constructor)) static void init(void) { printf("%u,", twice(7)); }
"#,
    );
    p.put("dsp/include/tw.h", "#define FACTOR 2\n");
    for ignored in ["target", ".git", ".blood"] {
        p.put(
            &format!("dsp/{ignored}/ignored.c"),
            "#error unwanted input\n",
        );
    }
    let run = blood_ok(&p, &blood, &["hub", "run"]);
    assert_eq!(text(&run.stdout), "14,4\n");
    let staged = p.dir().join("dev/player/gen/dsp");
    let index: Vec<PathBuf> =
        serde_json::from_slice(&fs::read(staged.join("generated.json")).unwrap()).unwrap();
    for file in ["native/tw.c", "include/tw.h"] {
        let copy = staged.join("user").join(file);
        assert!(index.contains(&copy.canonicalize().unwrap()), "{index:?}");
        assert_eq!(
            fs::read(&copy).unwrap(),
            fs::read(p.0.join("dsp").join(file)).unwrap()
        );
    }
    assert!(!index.iter().any(|file| file.ends_with("ignored.c")));
    p.put("dsp/include/tw.h", "#define FACTOR 3\n");
    let run = blood_ok(&p, &blood, &["hub", "run"]);
    assert_eq!(text(&run.stdout), "21,4\n");
    assert!(
        !text(&run.stderr).contains("Building again without retained results"),
        "{run:?}"
    );
    p.put(
        "dsp/native/tw.c",
        "unsigned twice(unsigned x) { return x + 1; }\n",
    );
    let run = blood_ok(&p, &blood, &["hub", "run"]);
    assert_eq!(text(&run.stdout), "4\n");
}

#[test]
fn blood_provider_called_from_rust_bin_profiles_check_and_caches() {
    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[profile.dev]
lto='off'
[profile.release]
lto='auto'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
iface='api.forge'
[modules.app]
lang='rust'
root='app.rs'
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put(
        "api.forge",
        r#"
record Pair { left:u32, right:u32 }
enum Fault { empty=1, invalid=9 }
variant Shape { none=0, point(Pair)=3, count(u64)=7 }
fn gain(x:u32)->u32
fn scalars(a:u8, b:i8, c:u16, d:i16, e:i32, f:u64, g:i64, h:usize, i:isize, j:f32, k:f64, yes:bool)->f64
fn flip(x:Pair)->Pair
fn echo(x:Shape)->Shape
fn views(s:StrView, b:BytesView, x:Slice<u32>)->usize
fn first(x:Slice<u32>)->Option<u32>
fn read(x:u32)->Result<u32,Fault>
fn lookup(x:u32)->Result<Option<Pair>,Fault>
fn ready(ok:bool)->Result<unit,Fault>
"#,
    );
    put_blood_pkg(
        &p,
        "dsp",
        "dsp",
        None,
        "lib.blood",
        r#"namespace dsp

pub fn gain(x: u32) -> u32 {
    x * 3u32
}

pub fn scalars(
    a: u8,
    b: i8,
    c: u16,
    d: i16,
    e: i32,
    f: u64,
    g: i64,
    h: u64,
    i: i64,
    j: f32,
    k: f64,
    yes: bool,
) -> f64 {
    if !yes {
        return -1.0f64
    }
    let sum = a.to_i64()
        + b.to_i64()
        + c.to_i64()
        + d.to_i64()
        + e.to_i64()
        + f.to_i64()
        + g
        + h.to_i64()
        + i
    sum.to_f64() + j.to_f64() + k
}

pub fn flip(x: hub.exports.Pair) -> hub.exports.Pair {
    hub.exports.Pair { left: x.right, right: x.left }
}

pub fn echo(x: hub.exports.Shape) -> hub.exports.Shape {
    if x.is_none() {
        return hub.exports.Shape.none()
    }
    match x.as_point() {
        .Some(p) => hub.exports.Shape.point(flip(p)),
        .None => match x.as_count() {
            .Some(n) => hub.exports.Shape.count(n + 1u64),
            .None => hub.exports.Shape.none(),
        },
    }
}

pub fn views(s: str, b: [u8], x: [u32]) -> u64 {
    let total: u64 = s.len() + b.len() + x.len()
    if s.len() > 0 {
        total = total + s.byte(0).to_u64()
    }
    if b.len() > 0 {
        total = total + b[0].to_u64()
    }
    if x.len() > 0 {
        total = total + x[0].to_u64()
    }
    total
}

pub fn first(x: [u32]) -> Option<u32> {
    if x.len() == 0 {
        .None
    } else {
        .Some(x[0])
    }
}

pub fn read(x: u32) -> Result<u32, hub.exports.Fault> {
    if x == 0u32 {
        .Err(hub.exports.Fault.empty())
    } else {
        .Ok(x + 1u32)
    }
}

pub fn lookup(x: u32) -> Result<Option<hub.exports.Pair>, hub.exports.Fault> {
    if x == 0u32 {
        .Err(hub.exports.Fault.invalid())
    } else if x == 1u32 {
        .Ok(.None)
    } else {
        .Ok(.Some(hub.exports.Pair { left: 1u32, right: 2u32 }))
    }
}

pub fn ready(ok: bool) -> Result<(), hub.exports.Fault> {
    if ok {
        .Ok(())
    } else {
        .Err(hub.exports.Fault.invalid())
    }
}
"#,
    );
    p.put(
        "app.rs",
        r#"
use crate::dsp::{self, Fault, Pair, Shape};

fn main() {
    let sum = dsp::scalars(1, -2, 300, -400, -50, 1000, -500, 40, -10, 1.5, 2.25, true);
    assert!((sum - 382.75).abs() < 1e-9, "got {sum}");
    assert_eq!(dsp::scalars(1, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, false), -1.0);

    let p = dsp::flip(Pair { left: 1, right: 2 });
    assert_eq!((p.left, p.right), (2, 1));

    assert_eq!(dsp::echo(Shape::none), Shape::none);
    assert_eq!(
        dsp::echo(Shape::point(Pair { left: 10, right: 20 })),
        Shape::point(Pair { left: 20, right: 10 })
    );
    assert_eq!(dsp::echo(Shape::count(41)), Shape::count(42));

    assert_eq!(dsp::views("a", &[2], &[3]), 105);
    assert_eq!(dsp::views("", &[], &[]), 0);

    assert_eq!(dsp::first(&[]), None);
    assert_eq!(dsp::first(&[77, 88]), Some(77));

    assert_eq!(dsp::read(0), Err(Fault::empty));
    assert_eq!(dsp::read(4), Ok(5));

    assert_eq!(dsp::lookup(0), Err(Fault::invalid));
    assert_eq!(dsp::lookup(1), Ok(None));
    assert_eq!(dsp::lookup(2), Ok(Some(Pair { left: 1, right: 2 })));

    assert_eq!(dsp::ready(true), Ok(()));
    assert_eq!(dsp::ready(false), Err(Fault::invalid));

    println!("ok:{}", dsp::gain(7));
}
"#,
    );

    // 1. `forge check` succeeds without linking the binary.
    blood_ok(&p, &blood, &["check"]);
    assert!(!player(&p).exists());

    // 2. Cold dev run compiles Blood provider.
    let cold = blood_ok(&p, &blood, &["run", "--explain-misses"]);
    assert_eq!(text(&cold.stdout), "ok:21\n");
    let cold_log = text(&cold.stderr);
    assert!(
        cold_log.contains("hub compile dsp ") || cold_log.contains("hub local dsp "),
        "{cold_log}"
    );

    // 3. Warm dev run hits `hub local dsp`.
    let warm = blood_ok(&p, &blood, &["run", "--explain-misses"]);
    assert_eq!(text(&warm.stdout), "ok:21\n");
    let warm_log = text(&warm.stderr);
    assert!(
        warm_log.contains("hub local dsp ") && !warm_log.contains("hub compile dsp "),
        "{warm_log}"
    );

    // 4. `clean` + rebuild hits `hub restore dsp` from the shared store.
    blood_ok(&p, &blood, &["clean"]);
    assert!(!p.0.join("target/forge").exists());
    let restored = blood_ok(&p, &blood, &["run", "--explain-misses"]);
    assert_eq!(text(&restored.stdout), "ok:21\n");
    let restore_log = text(&restored.stderr);
    assert!(
        restore_log.contains("hub restore dsp ") && !restore_log.contains("hub compile dsp "),
        "{restore_log}"
    );

    // 5. Release run succeeds as well.
    let rel = blood_ok(&p, &blood, &["run", "--release"]);
    assert_eq!(text(&rel.stdout), "ok:21\n");
}

#[test]
fn blood_mixed_bin_calls_blood_mid_and_rust_leaf() {
    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[profile.dev]
lto='off'
[profile.release]
lto='auto'
[modules.leaf]
lang='rust'
root='leaf.rs'
exports=[
    'record Item { a:u32, b:u32 }',
    'enum Err { zero=2 }',
    'fn combine(x:Item)->Result<u32,Err>',
]
[modules.mid]
lang='blood'
root='mid/package.blood'
deps=['leaf']
exports=['enum Fault { zero=2 }', 'fn compute(x:leaf.Item)->Result<u32,Fault>']
[modules.app]
lang='blood'
root='app/package.blood'
deps=['mid','leaf']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put(
        "leaf.rs",
        r#"
use crate::exports::{Err, Item};
pub fn combine(x: Item) -> Result<u32, Err> {
    if x.a == 0 {
        std::result::Result::Err(Err::zero)
    } else {
        Ok(x.a * 10 + x.b)
    }
}
"#,
    );
    put_blood_pkg(
        &p,
        "mid",
        "mid",
        None,
        "lib.blood",
        r#"namespace mid

pub fn compute(x: hub.leaf.Item) -> Result<u32, hub.exports.Fault> needs { hub.leaf.Service } {
    match hub.leaf.combine(x) {
        .Ok(v) => .Ok(v + 1u32),
        .Err(_) => .Err(hub.exports.Fault.zero()),
    }
}
"#,
    );
    put_blood_pkg(
        &p,
        "app",
        "app",
        Some("app.main"),
        "main.blood",
        r#"namespace app

pub fn main() -> u8 needs { std.sys.Stdio, hub.mid.Service, hub.leaf.Service } {
    let from_mid = match hub.mid.compute(hub.leaf.Item { a: 3u32, b: 5u32 }) {
        .Ok(v) => v,
        .Err(_) => return 91u8,
    }
    match hub.mid.compute(hub.leaf.Item { a: 0u32, b: 5u32 }) {
        .Err(e) => {
            if e != hub.mid.Fault.zero() {
                return 92u8
            }
        },
        .Ok(_) => return 93u8,
    }
    let from_leaf = match hub.leaf.combine(hub.leaf.Item { a: 4u32, b: 2u32 }) {
        .Ok(v) => v,
        .Err(_) => return 94u8,
    }
    if from_mid != 36u32 || from_leaf != 42u32 {
        return 95u8
    }
    try {
        std.sys.Stdio.write_out("mixed=36,42\n")?
    } catch {
        _ => return 96u8,
    }
    7u8
}
"#,
    );

    for args in [&["run"][..], &["run", "--release"]] {
        let out = blood_cmd(&p, &blood).args(args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(7),
            "{args:?}: stderr={}",
            text(&out.stderr)
        );
        assert_eq!(text(&out.stdout), "mixed=36,42\n", "{args:?}");
    }
}

#[test]
fn blood_two_providers_in_bin_and_flattened_staticlib() {
    use object::read::archive::ArchiveFile;

    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[profile.dev]
lto='off'
[profile.release]
lto='auto'
[modules.b1]
lang='blood'
root='b1/package.blood'
exports=['fn add_one(x:u32)->u32']
[modules.b2]
lang='blood'
root='b2/package.blood'
rt_prefix='custom_b2'
exports=['fn mul_two(x:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['b1','b2']
[targets.player]
kind='bin'
entry='app'
[targets.bundle]
kind='staticlib'
public=['b1','b2']
"#,
    );
    put_blood_pkg(
        &p,
        "b1",
        "b1",
        None,
        "lib.blood",
        "namespace b1\npub fn add_one(x: u32) -> u32 { x + 1u32 }\n",
    );
    put_blood_pkg(
        &p,
        "b2",
        "b2",
        None,
        "lib.blood",
        "namespace b2\npub fn mul_two(x: u32) -> u32 { x * 2u32 }\n",
    );
    p.put(
        "app.c",
        r#"
#include <stdio.h>
int main(void) {
    printf("%u\n", b2_mul_two(b1_add_one(20)));
    return 0;
}
"#,
    );

    // 1. Both Blood providers link and run cleanly in one bin target.
    let bin_out = blood_ok(&p, &blood, &["run"]);
    assert_eq!(text(&bin_out.stdout), "42\n");

    // 2. Build flattened Hub staticlib containing both Blood providers.
    blood_ok(&p, &blood, &["build", "--release", "--target", "bundle"]);
    let lib_dir = p.dir().join("release/bundle/lib");
    let archive_path = lib_dir.join("libbundle.a");
    assert!(archive_path.is_file());
    assert!(lib_dir.join("b1.h").is_file());
    assert!(lib_dir.join("b2.h").is_file());

    // Confirm both runtime prefixes exist in the flattened archive.
    let bytes = fs::read(&archive_path).unwrap();
    let archive = ArchiveFile::parse(&*bytes).unwrap();
    let syms: Vec<String> = archive
        .symbols()
        .unwrap()
        .unwrap()
        .filter_map(|s| s.ok())
        .filter_map(|s| std::str::from_utf8(s.name()).ok().map(str::to_owned))
        .map(|s| s.strip_prefix('_').unwrap_or(&s).to_owned())
        .collect();
    assert!(
        syms.iter().any(|s| s == "custom_b2_last_trap_code"),
        "missing custom_b2_last_trap_code in archive"
    );
    assert!(
        syms.iter()
            .any(|s| s.starts_with("fh1_b_b1_") && s.ends_with("_last_trap_code")),
        "missing auto-prefixed fh1_b_b1_*_last_trap_code in archive"
    );

    // 3. Compile and run an external C program against libbundle.a + headers + link.json.
    let plan: serde_json::Value =
        serde_json::from_slice(&fs::read(lib_dir.join("link.json")).unwrap()).unwrap();
    p.put(
        "ext_client.c",
        r#"
#include <stdint.h>
#include <stdio.h>
#include "b1.h"
#include "b2.h"
extern int32_t custom_b2_last_trap_code(void);
int main(void) {
    uint32_t v = b2_mul_two(b1_add_one(20));
    if (custom_b2_last_trap_code() != 0) return 2;
    printf("%u\n", v);
    return 0;
}
"#,
    );
    let exe =
        p.0.join(format!("ext_client{}", std::env::consts::EXE_SUFFIX));
    let compiled = cc()
        .current_dir(&p.0)
        .arg("-I")
        .arg(&lib_dir)
        .arg("ext_client.c")
        .arg(&archive_path)
        .args(
            plan["libraries"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a.as_str().unwrap()),
        )
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(compiled.status.success(), "{compiled:?}");
    let ran = Command::new(&exe).output().unwrap();
    assert!(ran.status.success(), "{ran:?}");
    assert_eq!(text(&ran.stdout), "42\n");
}

#[test]
fn blood_cdylib_release_pic_tls_and_hidden_runtime_symbols() {
    use object::Object;

    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='service'
[profile.release]
lto='auto'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
rt_prefix='dsp_cdy'
exports=['fn gain(x:u32)->u32', 'fn sum(xs:Slice<u32>)->u32']
[targets.service]
kind='cdylib'
public=['dsp']
"#,
    );
    put_blood_pkg(
        &p,
        "dsp",
        "dsp",
        None,
        "lib.blood",
        r#"namespace dsp

pub fn gain(x: u32) -> u32 {
    x * 3u32
}

pub fn sum(xs: [u32]) -> u32 {
    let acc: u32 = 0u32
    let i: u64 = 0u64
    while i < xs.len() {
        acc = acc + xs[i]
        i = i + 1u64
    }
    acc
}
"#,
    );

    blood_ok(&p, &blood, &["build", "--release", "--target", "service"]);
    let lib_dir = p.dir().join("release/service/lib");
    let lib_path = lib_dir.join(if cfg!(target_os = "macos") {
        "libservice.dylib"
    } else {
        "libservice.so"
    });
    assert!(lib_path.is_file(), "missing {}", lib_path.display());
    assert!(lib_dir.join("dsp.h").is_file());

    // Inspect dynamic exports: only public fh1_* symbols are exported; dsp_cdy_* and fh1_blood_* stay hidden.
    let bytes = fs::read(&lib_path).unwrap();
    let obj = object::File::parse(&*bytes).unwrap();
    let exports: Vec<String> = obj
        .exports()
        .unwrap()
        .into_iter()
        .map(|e| {
            let name = String::from_utf8_lossy(e.name());
            name.strip_prefix('_').unwrap_or(&name).to_owned()
        })
        .collect();
    assert!(!exports.is_empty(), "expected public fh1 exports");
    assert!(
        exports.iter().any(|s| s.contains("_m3dsp_f4gain_")),
        "missing gain export: {exports:?}"
    );
    assert!(
        exports.iter().any(|s| s.contains("_m3dsp_f3sum_")),
        "missing sum export: {exports:?}"
    );
    for sym in &exports {
        assert!(
            sym.starts_with("fh1_") && !sym.starts_with("fh1_blood_") && !sym.contains("dsp_cdy_"),
            "leaked non-public symbol from cdylib: {sym} (all exports: {exports:?})"
        );
    }

    // Link and run a small external C harness against the built shared library.
    p.put(
        "client.c",
        r#"
#include <stdio.h>
#include "dsp.h"
int main(void) {
    uint32_t vals[3] = {4, 5, 6};
    printf("%u,%u\n", dsp_gain(7), dsp_sum(vals, 3));
    return 0;
}
"#,
    );
    let client = p.0.join("client");
    let mut link = cc();
    link.current_dir(&p.0)
        .arg("-I")
        .arg(&lib_dir)
        .arg("client.c")
        .arg(&lib_path)
        .arg("-o")
        .arg(&client);
    if cfg!(target_os = "macos") {
        link.args(["-Xlinker", "-rpath", "-Xlinker"]).arg(&lib_dir);
    } else {
        link.arg(format!("-Wl,-rpath,{}", lib_dir.display()));
    }
    let linked = link.output().unwrap();
    assert!(linked.status.success(), "{linked:?}");
    let ran = Command::new(&client)
        .env("DYLD_LIBRARY_PATH", &lib_dir)
        .env("LD_LIBRARY_PATH", &lib_dir)
        .output()
        .unwrap();
    assert!(ran.status.success(), "{ran:?}");
    assert_eq!(text(&ran.stdout), "21,15\n");
}

#[cfg(unix)]
#[test]
fn blood_trap_aborts_caller_without_silent_zero() {
    use std::os::unix::process::ExitStatusExt;

    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.dsp]
lang='blood'
root='dsp/package.blood'
exports=['fn divide(a:u32, b:u32)->u32']
[modules.app]
lang='c'
sources=['app.c']
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    put_blood_pkg(
        &p,
        "dsp",
        "dsp",
        None,
        "lib.blood",
        "namespace dsp\npub fn divide(a: u32, b: u32) -> u32 { a / b }\n",
    );
    p.put(
        "app.c",
        r#"
#include <stdio.h>
int main(int argc, char **argv) {
    (void)argv;
    uint32_t out = dsp_divide(42, argc > 1 ? 0 : 2);
    printf("returned:%u\n", out);
    return 0;
}
"#,
    );

    for (flags, profile) in [(&[][..], "dev"), (&["--release"][..], "release")] {
        let mut build_args = vec!["build"];
        build_args.extend_from_slice(flags);
        blood_ok(&p, &blood, &build_args);
        let bin = p.dir().join(profile).join("player/bin/player");

        let ok_run = Command::new(&bin).output().unwrap();
        assert!(ok_run.status.success(), "{profile}: {ok_run:?}");
        assert_eq!(text(&ok_run.stdout), "returned:21\n", "{profile}");

        let trap_run = Command::new(&bin).arg("trap").output().unwrap();
        assert_eq!(
            trap_run.status.signal(),
            Some(libc::SIGABRT),
            "{profile}: expected SIGABRT on Blood trap, got {trap_run:?}"
        );
        assert!(
            trap_run.stdout.is_empty(),
            "{profile}: caller resumed after Blood trap: {:?}",
            text(&trap_run.stdout)
        );
    }
}

#[test]
fn blood_coexists_with_rust_and_c_under_auto_lto() {
    let Some(blood) = blood_compiler() else {
        return;
    };
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[profile.release]
lto='auto'
[modules.cmod]
lang='c'
sources=['cmod.c']
exports=['fn bias(x:u32)->u32']
[modules.bmod]
lang='blood'
root='bmod/package.blood'
deps=['cmod']
exports=['fn twist(x:u32)->u32']
[modules.rmod]
lang='rust'
root='rmod.rs'
deps=['cmod','bmod']
exports=['fn score(x:u32)->u32']
[modules.app]
lang='rust'
root='app.rs'
deps=['rmod','bmod','cmod']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put(
        "cmod.c",
        "static uint32_t bias(uint32_t x) { return x + 5; }\n",
    );
    put_blood_pkg(
        &p,
        "bmod",
        "bmod",
        None,
        "lib.blood",
        r#"namespace bmod
pub fn twist(x: u32) -> u32 needs { hub.cmod.Service } {
    hub.cmod.bias(x) * 2u32
}
"#,
    );
    p.put(
        "rmod.rs",
        r#"
use crate::{bmod, cmod};
pub fn score(x: u32) -> u32 {
    bmod::twist(x) + cmod::bias(x)
}
"#,
    );
    p.put(
        "app.rs",
        r#"
use crate::{bmod, cmod, rmod};
fn main() {
    // bias(4) = 9, twist(4) = 18, score(4) = 27 -> 27 + 18 + 9 = 54
    println!("{}", rmod::score(4) + bmod::twist(4) + cmod::bias(4));
}
"#,
    );

    let out = blood_ok(&p, &blood, &["run", "--release"]);
    assert_eq!(text(&out.stdout), "54\n");

    let plan: serde_json::Value =
        serde_json::from_slice(&fs::read(p.dir().join("release/player/bin/link.json")).unwrap())
            .unwrap();
    let bodies = plan["bodies"].as_array().unwrap();
    assert!(
        bodies
            .iter()
            .any(|b| b["module"] == "bmod" && b["language"] == "blood" && b["ir"] == false),
        "expected bmod native blood entry in link.json: {bodies:?}"
    );
}
