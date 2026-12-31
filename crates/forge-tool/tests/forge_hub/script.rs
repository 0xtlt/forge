use super::*;

const JS: &str = include_str!("script/client.mjs");
const PHP: &str = include_str!("script/client.php");

fn project(lang: &str, ext: &str, source: &str, zig: bool) -> Project {
    let p = Project::new();
    fs::create_dir(p.0.join("client dir")).unwrap();
    p.put("api.forge", CONTRACT);
    p.put("dsp.rs", RUST);
    p.put("values.c", include_str!("script/values.c"));
    p.put("values.forge", include_str!("script/values.forge"));
    let mut entry = source.to_owned();
    if zig {
        p.put("extra.zig", "pub fn twice(x:u32) u32 { return x *% 2; }");
        entry.push_str("\nimport {twice} from './forge/extra.mjs'; assert.equal(twice(8), 16);\n");
    }
    p.put(&format!("client dir/main.{ext}"), &entry);
    let extra = if zig { ",'extra'" } else { "" };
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
lang='rust'
root='dsp.rs'
iface='api.forge'
[modules.values]
lang='c'
sources=['values.c']
iface='values.forge'
[modules.extra]
lang='zig'
root='extra.zig'
exports=['fn twice(x:u32)->u32']
[modules.app]
lang='{lang}'
root='client dir/main.{ext}'
deps=['dsp','values'{extra}]
[targets.player]
kind='bin'
entry='app'
"#
        ),
    );
    p
}

fn runtime(name: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(name).args(args).output().ok()?;
    out.status.success().then(|| text(&out.stdout))
}

fn has_node(lang: &str) -> bool {
    runtime("node", &["--version"]).is_some_and(|v| {
        let mut parts = v
            .trim_start_matches('v')
            .split('.')
            .filter_map(|s| s.parse::<u32>().ok());
        lang == "js" || parts.next().zip(parts.next()).is_some_and(|v| v >= (22, 6))
    })
}

fn has_php_ffi() -> bool {
    runtime(
        "php",
        &[
            "-d",
            "ffi.enable=true",
            "-r",
            "exit(PHP_VERSION_ID >= 80100 && PHP_INT_SIZE === 8 && extension_loaded('FFI') ? 0 : 1);",
        ],
    )
    .is_some()
}

fn invoke(p: &Project, var: &str, bin: &str, args: &[&str]) -> Output {
    let out = p.command().env(var, bin).args(args).output().unwrap();
    assert!(out.status.success(), "{bin} {args:?}: {out:?}");
    out
}

fn run_clients(p: &Project, var: &str, bin: &str) {
    for mode in ["run", "test"] {
        let out = invoke(p, var, bin, &[mode, "--", "a b", "--flag", "$(touch oops)"]);
        assert_eq!(text(&out.stdout), "a b|--flag|$(touch oops)\n");
        assert!(!p.0.join("oops").exists());
    }
}

fn javascript(lang: &str, ext: &str, source: &str) {
    let p = project(lang, ext, source, lang == "js" && has_zig());
    let plan = p.ok(&["build", "--plan"]);
    assert!(text(&plan.stdout).contains("Node-API v8 addon"));
    assert!(!p.0.join("target").exists());
    let node = has_node(lang);
    if std::env::var_os("CI_NATIVE_CACHE").is_some() {
        assert!(node, "the Hub CI job requires Node.js 22.6+");
    }
    if node {
        invoke(&p, "FORGE_JS_BIN", "node", &["check"]);
        assert!(!p.dir().join("dev/player/bin").exists());
    }
    // Both the native compilation and the bindings are mandatory, even
    // when no JavaScript runtime is available locally.
    let first = invoke(&p, "FORGE_JS_BIN", "missing-js", &["build", "--explain-misses"]);
    assert!(text(&first.stderr).contains("hub link player"));
    let bin = p.dir().join("dev/player/bin");
    for file in ["player.node", "forge/dsp.mjs", "forge/dsp.d.ts", "forge/values.d.mts"] {
        assert!(bin.join(file).is_file(), "{file}");
    }
    let link: serde_json::Value = serde_json::from_slice(&fs::read(bin.join("link.json")).unwrap()).unwrap();
    assert_eq!(link["exports"].as_array().unwrap().len(), 2);
    assert!(link["exports"].to_string().contains("napi_register_module_v1"));
    if node {
        run_clients(&p, "FORGE_JS_BIN", "node");
    }
    if runtime("bun", &["--version"]).is_some() {
        invoke(&p, "FORGE_JS_BIN", "bun", &["check"]);
        run_clients(&p, "FORGE_JS_BIN", "bun");
    } else {
        eprintln!("skipping execution under Bun because bun is unavailable");
    }
    let hit = p.ok(&["build", "--explain-misses"]);
    assert!(text(&hit.stderr).contains("hub local app.contract"), "{hit:?}");
    p.ok(&["clean"]);
    assert!(!bin.exists());
}

#[test]
fn javascript_calls_rust_c_and_zig_from_node_and_bun() {
    javascript("js", "mjs", JS);
}

#[test]
fn typescript_calls_rust_and_c_from_node_and_bun() {
    javascript("ts", "ts", include_str!("script/client.ts"));
}

#[test]
fn php_calls_rust_and_c_through_the_public_ffi_surface() {
    let mut p = project("php", "php", PHP, false);
    // INI metacharacters must survive the CLI auto_prepend_file setting.
    let path = p.0.with_added_extension("client ;$name='#literal'");
    fs::rename(&p.0, &path).unwrap();
    p.0 = path;
    assert!(text(&p.ok(&["check", "--plan"]).stdout).contains("PHP FFI shared library"));
    invoke(&p, "FORGE_PHP_BIN", "missing-php", &["build", "--no-store"]);
    let bin = p.dir().join("dev/player/bin");
    assert!(bin.join(format!("libplayer{}", std::env::consts::DLL_SUFFIX)).is_file());
    for name in ["autoload", "dsp", "values"] {
        assert!(bin.join(format!("forge/{name}.php")).is_file());
    }
    let link: serde_json::Value = serde_json::from_slice(&fs::read(bin.join("link.json")).unwrap()).unwrap();
    assert!(link["exports"].to_string().contains("_check_StrView"));
    assert!(!link["exports"].to_string().contains("napi_"));
    if has_php_ffi() {
        invoke(&p, "FORGE_PHP_BIN", "php", &["check"]);
        run_clients(&p, "FORGE_PHP_BIN", "php");
        p.put("client dir/main.php", "<?php exit(42);");
        let out = p
            .command()
            .args(["test", "--", "x"])
            .env("FORGE_PHP_BIN", "php")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(42));
    } else {
        eprintln!("skipping PHP execution because PHP 8.1+ with FFI is unavailable");
    }
    p.ok(&["clean"]);
    assert!(!bin.exists());
}

fn clients(providers: &str, deps: &str, js: &str, php: &str) -> Project {
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            r#"
[hub]
schema=1
package='demo'
major=1
default='web'
{providers}
[modules.web]
lang='js'
root='entry.mjs'
deps=[{deps}]
[modules.server]
lang='php'
root='entry.php'
deps=[{deps}]
[targets.web]
kind='bin'
entry='web'
[targets.server]
kind='bin'
entry='server'
"#
        ),
    );
    p.put("entry.mjs", js);
    p.put("entry.php", &format!("<?php echo {php}, \"\\n\";"));
    p
}

// Use the very same addon in both JS runtimes after relocating the product.
fn run_products(p: &Project, profile: &str, expected: &str) {
    for name in ["web", "server"] {
        fs::rename(p.dir().join(format!("{profile}/{name}/bin")), p.0.join(name)).unwrap();
    }
    let php = [
        "-d",
        "ffi.enable=true",
        "-d",
        "auto_prepend_file=forge/autoload.php",
        "server.php",
    ];
    for (name, bin, available, args) in [
        ("web", "node", has_node("js"), &["web.mjs"][..]),
        ("web", "bun", runtime("bun", &["--version"]).is_some(), &["web.mjs"][..]),
        ("server", "php", has_php_ffi(), &php[..]),
    ] {
        if available {
            let out = Command::new(bin)
                .args(args)
                .current_dir(p.0.join(name))
                .output()
                .unwrap();
            assert!(out.status.success(), "{bin}: {out:?}");
            assert_eq!(text(&out.stdout), expected, "{bin}");
        }
    }
}

#[test]
fn addon_dynamic_lookup_still_rejects_unresolved_hub_symbols() {
    let p = clients(
        r#"
[modules.dsp]
lang='c'
sources=['dsp.c']
exports=['fn run_it()->unit']
"#,
        "'dsp'",
        "throw new Error('ran');",
        "0",
    );
    p.put(
        "dsp.c",
        "extern void fh1_missing(void);\nstatic void run_it(void){fh1_missing();}",
    );
    for mode in ["check", "build"] {
        p.fail(&[mode], "unresolved Hub import");
        assert!(!p.dir().join("dev/web/bin").exists());
    }
}

// Node-API can succeed without writing an array kind it does not know. An
// optimized addon can then read the kind left on the stack by an earlier
// call. Make both calls from the same depth so they share stack slots.
#[test]
fn optimized_addon_rejects_array_kinds_unknown_to_node_api() {
    let p = clients(
        r#"
[modules.dsp]
lang='c'
sources=['dsp.c']
exports=['fn last(x:Slice<u32>)->Option<u32>']
"#,
        "'dsp'",
        r"import assert from 'node:assert/strict';
import {last} from './forge/dsp.mjs';
const views = [new Uint32Array(4)];
if (globalThis.Float16Array) views.push(new Float16Array(4));
const results = views.map(view => { try { return last(view); } catch (e) { return e.name; } });
assert.deepEqual(results, [0, 'TypeError'].slice(0, views.length));
",
        "0",
    );
    p.put(
        "dsp.c",
        "static bool try_last(const uint32_t *x,size_t n,uint32_t *out){if(!n)return false;*out=x[n-1];return true;}",
    );
    p.ok(&["build", "--release"]);
    let entry = p.dir().join("release/web/bin/web.mjs");
    // Node.js 22 needs a flag to expose Float16Array. Later versions drop it.
    let hidden = runtime("node", &["--version"]).is_some_and(|v| v.starts_with("v22."));
    let flags: &[_] = if hidden { &["--js-float16array"] } else { &[] };
    for (bin, available, flags) in [
        ("node", has_node("js"), flags),
        ("bun", runtime("bun", &["--version"]).is_some(), &[]),
    ] {
        if available {
            let out = Command::new(bin).args(flags).arg(&entry).output().unwrap();
            assert!(out.status.success(), "{bin}: {out:?}");
        }
    }
}

#[test]
fn clients_can_exit_after_calling_go_and_cpp() {
    if runtime("go", &["version"]).is_none() {
        return;
    }
    let p = clients(
        r#"
[modules.codec]
lang='go'
go_mod='codec/go.mod'
package='.'
exports=['fn double_it(x:u32)->u32']
[modules.extra]
lang='cpp'
sources=['extra.cpp']
exports=['fn boost(x:u32)->u32']
"#,
        "'codec','extra'",
        "import {double_it} from './forge/codec.mjs'; import {boost} from './forge/extra.mjs'; console.log(double_it(boost(20)));",
        r"\Forge\codec\double_it(\Forge\extra\boost(20))",
    );
    fs::create_dir(p.0.join("codec")).unwrap();
    p.put("codec/go.mod", "module example.org/codec\n\ngo 1.24\n");
    p.put(
        "codec/lib.go",
        "package codec\nfunc DoubleIt(x uint32) uint32 {return x*2}",
    );
    p.put("extra.cpp", "uint32_t boost(uint32_t x) noexcept {return x+1;}");
    p.ok(&["build", "--all-targets", "--go-mode=cache"]);
    if cfg!(target_os = "linux") {
        for name in ["web", "server"] {
            let link = fs::read_to_string(p.dir().join(format!("dev/{name}/bin/link.json"))).unwrap();
            assert!(link.contains("-Wl,-z,nodelete"));
        }
    }
    run_products(&p, "dev", "42\n");
}

#[test]
fn script_plans_validate_even_explicit_defaults_and_reject_providers() {
    for (lang, ext) in [
        ("js", "js"),
        ("js", "cjs"),
        ("js", "mjs"),
        ("ts", "ts"),
        ("ts", "mts"),
        ("php", "php"),
    ] {
        let p = project(lang, ext, "", false);
        let source = fs::read_to_string(p.0.join("forge.toml")).unwrap();
        p.ok(&["check", "--plan"]);
        p.put("forge.toml", &source.replace(&format!("main.{ext}"), "main.txt"));
        p.fail(&["build", "--plan"], "requires root with extension");
        p.put(
            "forge.toml",
            &source.replace("kind='bin'\nentry='app'", "kind='cdylib'\npublic=['app']"),
        );
        p.fail(&["build", "--plan"], "clients only in Phase 1");
        for field in [
            "exports=[]",
            "iface='api.forge'",
            "sources=[]",
            "header='api.h'",
            "frameworks=[]",
            "go_mod='go.mod'",
            "package='.'",
            "rt_prefix='x'",
            "namespace='x'",
            "zig_allocator=false",
            "standard='c++23'",
            "arc=false",
        ] {
            p.put(
                "forge.toml",
                &source.replace("[modules.app]", &format!("[modules.app]\n{field}")),
            );
            p.fail(
                &["build", "--plan"],
                &format!(
                    "{} is unsupported for JS/TS/PHP clients in Phase 1",
                    field.split('=').next().unwrap()
                ),
            );
        }
        p.put("forge.toml", &source);
        let reserved: &[_] = if lang == "php" {
            &[
                "fn echo()->unit",
                "fn assert()->unit",
                "record Sample { complex:u32 }",
                "variant Item { complex(u32)=1 }",
            ]
        } else {
            &["fn import()->unit"]
        };
        for api in reserved {
            p.put("api.forge", api);
            p.fail(&["build", "--plan"], "reserved");
        }
        p.put("api.forge", "fn data()->OwnedBytes");
        p.fail(&["build", "--plan"], "Phase 1 do not support ownership");
        assert!(!p.0.join("target").exists());
    }
}

#[test]
fn syntax_checks_do_not_execute_clients_or_replace_the_last_build() {
    for (lang, ext, var, bin, source, broken) in [
        ("js", "js", "FORGE_JS_BIN", "node", "throw Error('ran');", "const ="),
        (
            "ts",
            "mts",
            "FORGE_JS_BIN",
            "node",
            "const n: number = 1; throw n;",
            "const n: number = ;",
        ),
        (
            "ts",
            "mts",
            "FORGE_JS_BIN",
            "bun",
            "const n: number = 1; throw n;",
            "const n: number = ;",
        ),
        (
            "php",
            "php",
            "FORGE_PHP_BIN",
            "php",
            "<?php exit(42);",
            "<?php function {",
        ),
    ] {
        let available = match bin {
            "node" => has_node(lang),
            "php" => has_php_ffi(),
            _ => runtime(bin, &["--version"]).is_some(),
        };
        if !available {
            continue;
        }
        let p = project(lang, ext, source, false);
        p.ok(&["build"]);
        let published = p.dir().join(format!("dev/player/bin/player.{ext}"));
        invoke(&p, var, bin, &["check"]);
        p.put(&format!("client dir/main.{ext}"), broken);
        let result = p.command().arg("check").env(var, bin).output().unwrap();
        assert!(!result.status.success(), "{result:?}");
        assert!(
            text(&result.stderr).contains(&format!("client dir/main.{ext}")),
            "{result:?}"
        );
        assert_eq!(fs::read_to_string(published).unwrap(), source);
    }
}

#[test]
fn commonjs_entry_uses_dynamic_import_and_drops_stale_bindings() {
    let source = "import('./forge/dsp.mjs').then(({gain}) => process.exit(gain(7)));";
    let p = project("js", "cjs", source, false);
    p.ok(&["build"]);
    let bin = p.dir().join("dev/player/bin");
    let link = || serde_json::from_slice::<serde_json::Value>(&fs::read(bin.join("link.json")).unwrap()).unwrap();
    let before = link();
    assert!(bin.join("forge/values.mjs").is_file());
    p.put("client dir/main.cjs", &source.replace("gain(7)", "gain(9)"));
    let out = p.ok(&["build", "--explain-misses"]);
    assert!(text(&out.stderr).contains("hub local app.contract"));
    let updated = link();
    assert_ne!(before["client_digest"], updated["client_digest"]);
    assert_ne!(before["key"], updated["key"]);
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &manifest.replace(",'values'", ""));
    p.ok(&["build", "--no-store"]);
    assert!(!bin.join("forge/values.mjs").exists());
    assert!(!bin.join("forge/values.d.ts").exists());
    if has_node("js") {
        let out = p
            .command()
            .env_remove("FORGE_JS_BIN")
            .env("FORGE_NODE_BIN", "node")
            .arg("run")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(27), "{out:?}");
        let out = p
            .command()
            .env("FORGE_JS_BIN", "node")
            .env("FORGE_NODE_BIN", "missing-node")
            .arg("test")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(27), "{out:?}");
    }
}

#[test]
fn required_lto_keeps_runtime_bridges_native_and_private_providers_hidden() {
    if runtime("clang", &["--version"]).is_none() {
        return;
    }
    let p = clients(
        r#"
[profile.release]
lto='required'
[modules.base]
lang='c'
sources=['base.c']
exports=['fn triple(x:u32)->u32']
[modules.dsp]
lang='c'
sources=['dsp.c']
deps=['base']
exports=['fn score(x:u32)->u32']
"#,
        "'dsp'",
        "import {score} from './forge/dsp.mjs'; console.log(score(7));",
        r"\Forge\dsp\score(7)",
    );
    p.put("base.c", "static uint32_t triple(uint32_t x){return x*3;}");
    p.put("dsp.c", "static uint32_t score(uint32_t x){return base_triple(x)+1;}");
    invoke(
        &p,
        "CC",
        "clang",
        &["build", "--release", "--all-targets", "--allocator=forge-hardened"],
    );
    for name in ["web", "server"] {
        let bin = p.dir().join(format!("release/{name}/bin"));
        let link: serde_json::Value = serde_json::from_slice(&fs::read(bin.join("link.json")).unwrap()).unwrap();
        assert_eq!(link["lto"], "fused", "{link}");
        assert_eq!(link["allocator"], "forge-hardened");
        assert!(!link["exports"].to_string().contains("_m4base_"));
        assert!(!bin.join("forge/base.mjs").exists() && !bin.join("forge/base.php").exists());
        if name == "server" {
            assert!(link["exports"].to_string().contains("_m3dsp_"));
        }
    }
    run_products(&p, "release", "22\n");
}

#[test]
fn clients_can_pass_a_private_providers_record_between_facades() {
    let p = clients(
        r#"
[modules.base]
lang='c'
sources=['base.c']
exports=['record Point { x:u32 }', 'fn origin()->Point']
[modules.lib]
lang='c'
sources=['left.c']
deps=['base']
exports=['fn add_one(p:base.Point)->base.Point']
[modules.right]
lang='c'
sources=['right.c']
deps=['base']
exports=['fn twice(p:base.Point)->u32']
"#,
        "'lib','right'",
        "import {add_one} from './forge/lib.mjs'; import {twice} from './forge/right.mjs'; console.log(twice(add_one({x:20})));",
        r"\Forge\right\twice(\Forge\lib\add_one(new \Forge\base\Point(20)))",
    );
    p.put("base.c", "static base_Point origin(void){return (base_Point){0};}");
    p.put("left.c", "static base_Point add_one(base_Point p){p.x++;return p;}");
    p.put("right.c", "static uint32_t twice(base_Point p){return p.x*2;}");
    p.ok(&["build", "--all-targets"]);
    run_products(&p, "dev", "42\n");
}

#[test]
fn clients_call_blood() {
    let Some(compiler) = blood::blood_compiler() else {
        return;
    };
    let p = clients(
        r#"
[modules.dsp]
lang='blood'
root='dsp/package.blood'
exports=['fn twice(x:u32)->u32']
"#,
        "'dsp'",
        "import {twice} from './forge/dsp.mjs'; console.log(twice(21));",
        r"\Forge\dsp\twice(21)",
    );
    blood::put_blood_pkg(
        &p,
        "dsp",
        "dsp",
        None,
        "lib.blood",
        "namespace dsp\npub fn twice(x: u32) -> u32 { x * 2u32 }\n",
    );
    invoke(
        &p,
        "FORGE_BLOOD_BIN",
        compiler.to_str().unwrap(),
        &["build", "--all-targets"],
    );
    run_products(&p, "dev", "42\n");
}

#[cfg(target_os = "macos")]
#[test]
fn clients_call_swift_objective_c_and_objective_cpp() {
    let p = clients(
        r#"
[modules.scale]
lang='swift'
sources=['scale.swift']
exports=['fn twice(x:u32)->u32']
[modules.left]
lang='objc'
sources=['left.m']
exports=['fn inc(x:u32)->u32']
[modules.right]
lang='objcpp'
sources=['right.mm']
exports=['fn dec(x:u32)->u32']
"#,
        "'scale','left','right'",
        "import {twice} from './forge/scale.mjs'; import {inc} from './forge/left.mjs'; import {dec} from './forge/right.mjs'; console.log(twice(inc(dec(21))));",
        r"\Forge\scale\twice(\Forge\left\inc(\Forge\right\dec(21)))",
    );
    p.put("scale.swift", "func twice(_ x: UInt32) -> UInt32 { x &* 2 }");
    p.put("left.m", "static uint32_t inc(uint32_t x){return x+1;}");
    p.put("right.mm", "static uint32_t dec(uint32_t x){return x-1;}");
    p.ok(&["build", "--all-targets"]);
    run_products(&p, "dev", "42\n");
}
