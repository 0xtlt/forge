use super::*;

const PROJECT: &str = r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[targets.player]
kind='bin'
entry='app'
"#;

#[test]
fn independent_frontends_overlap_and_link_in_plan_order() {
    if !has_zig()
        || !Command::new("go")
            .arg("version")
            .output()
            .is_ok_and(|o| o.status.success())
    {
        return;
    }
    let p = Project::new();
    let mut manifest = PROJECT.to_owned();
    let mut names = Vec::new();
    for (name, lang, file, body) in [
        ("alpha", "c", "a.c", "static uint32_t gain(uint32_t x){return x+1;}"),
        (
            "beta",
            "cpp",
            "b.cpp",
            "uint32_t gain(uint32_t x) noexcept {return x+1;}",
        ),
        (
            "gamma",
            "go",
            "g/g.go",
            "package g\nfunc Gain(x uint32) uint32 {return x+1}",
        ),
        ("rho", "rust", "r.rs", "pub fn gain(x:u32)->u32{x+1}"),
        (
            "sigma",
            "swift",
            "s.swift",
            "func gain(_ x: UInt32) -> UInt32 { x &+ 1 }",
        ),
        ("zeta", "zig", "z.zig", "pub fn gain(x:u32) u32 {return x +% 1;}"),
    ] {
        if lang == "swift" && !cfg!(target_os = "macos") {
            continue;
        }
        let source = match lang {
            "rust" | "zig" => format!("root='{file}'"),
            "go" => {
                fs::create_dir(p.0.join("g")).unwrap();
                p.put("g/go.mod", "module example.org/g\n\ngo 1.24\n");
                "go_mod='g/go.mod'\npackage='.'".into()
            }
            _ => format!("sources=['{file}']"),
        };
        names.push(name);
        manifest.push_str(&format!(
            "\n[modules.{name}]\nlang='{lang}'\n{source}\nexports=['fn gain(x:u32)->u32']\n"
        ));
        p.put(file, body);
    }
    p.put(
        "forge.toml",
        &format!("{manifest}\n[modules.app]\nlang='c'\nsources=['app.c']\ndeps={names:?}\n"),
    );
    let call = names.iter().fold("0".to_string(), |v, n| format!("{n}_gain({v})"));
    p.put("app.c", &format!("int main(void){{return {call} != {};}}", names.len()));

    // Require all contract compilers to be live together. A serial loop or
    // narrower pool cannot pass this barrier, regardless of machine speed.
    p.script(
        "cc",
        r#"
for arg do
    case "$arg" in
        */gen/*/contract.c)
            name=$(basename "$(dirname "$arg")")
            touch "started-$name"
            i=0
            while [ "$(ls started-* | wc -l)" -lt "$COUNT" ]; do
                i=$((i+1)); [ "$i" -lt 500 ] || exit 91
                sleep .02
            done
            [ "$name" != alpha ] || sleep .1
            echo "compiled $name" >&2
            ;;
        */app.c)
            obj=$(dirname "$arg")/target/forge
            for file in alpha.o beta.o libfh1_module_rho.rlib zeta.o group.a gamma.relay.contract.o; do
                test -s "$obj"/*/dev/player/obj/"$file" || exit 92
            done
            ;;
    esac
done
exec /usr/bin/cc "$@"
"#,
    );
    // Go parses CC as shell words. Put the wrapper on PATH since the
    // test directory deliberately contains spaces.
    let output = p
        .command()
        .env("CC", "cc")
        .env("PATH", format!("{}:{}", p.0.display(), std::env::var("PATH").unwrap()))
        .env("FORGE_JOBS", "1")
        .env("COUNT", names.len().to_string())
        .args(["run", "-j6", "--explain-misses"])
        .output()
        .unwrap();
    let log = text(&output.stderr);
    assert!(output.status.success(), "{log}");
    let markers: Vec<_> = log.lines().filter_map(|line| line.strip_prefix("compiled ")).collect();
    assert_eq!(markers, names, "{log}");
    let plan = || -> serde_json::Value {
        serde_json::from_slice(&fs::read(p.dir().join("dev/player/bin/link.json")).unwrap()).unwrap()
    };
    let parallel = plan();
    fs::remove_file(p.0.join("cc")).unwrap();
    p.ok(&["run", "-j", "1"]);
    assert_eq!(parallel["objects"], plan()["objects"]);
    assert_eq!(parallel["roots"], plan()["roots"]);
}

#[test]
fn failure_drains_workers_and_does_not_publish_or_start_dependents() {
    let p = Project::new();
    let mut manifest = PROJECT.to_owned();
    for name in ["alpha", "beta", "gamma", "delta"] {
        manifest.push_str(&format!(
            "\n[modules.{name}]\nlang='c'\nsources=['{name}.c']\nexports=['fn gain(x:u32)->u32']\n"
        ));
        p.put(&format!("{name}.c"), "static uint32_t gain(uint32_t x){return x;}");
    }
    p.put(
        "forge.toml",
        &format!("{manifest}\n[modules.app]\nlang='c'\nsources=['app.c']\ndeps=['alpha','beta','gamma','delta']\n"),
    );
    p.put("app.c", "int main(void){return 0;}");
    p.fail(&["build", "-j0"], "invalid Hub job count");
    p.script(
        "cc",
        r#"
case "$*" in
    */alpha/export.c*) sleep .15; echo completed > drained;;
    */beta/export.c*) echo broken >&2; exit 93;;
    */app.c*) touch dependent;;
esac
exec /usr/bin/cc "$@"
"#,
    );
    let out = p.command().env("FORGE_JOBS", "2").arg("build").output().unwrap();
    assert!(!out.status.success());
    let log = text(&out.stderr);
    assert!(
        log.contains("broken") && log.contains("beta: compiler rejected module"),
        "{log}"
    );
    assert!(p.0.join("drained").exists());
    assert!(!p.0.join("dependent").exists() && !player(&p).exists());
    let obj = p.dir().join("dev/player/obj");
    assert!(!obj.join("beta.o").exists() && !obj.join("beta.o.manifest").exists());
    assert!(fs::read_dir(obj).unwrap().all(|e| !e.unwrap().path().is_dir()));
    fs::remove_file(p.0.join("cc")).unwrap();
    p.ok(&["run", "--jobs=2"]);
}

#[test]
fn zig_roots_share_probes_but_keep_their_own_sources() {
    if !has_zig() {
        return;
    }
    let mut p = Project::new();
    // The counting compiler reports $0 as zig_exe. Use the same spelling
    // as the pinned path even when macOS gives us a TMPDIR under /var.
    p.0 = p.0.canonicalize().unwrap();
    let mut manifest = PROJECT.to_owned();
    let roots = ["one", "two", "three", "four", "five", "six", "seven", "eight"];
    for name in roots {
        manifest.push_str(&format!(
            "\n[modules.{name}]\nlang='zig'\nroot='{name}.zig'\nexports=['fn gain(x:u32)->u32']\n"
        ));
        p.put(&format!("{name}.zig"), "pub fn gain(x:u32) u32 {return x +% 1;}");
    }
    p.put(
        "forge.toml",
        &format!("{manifest}\n[modules.app]\nlang='c'\nsources=['app.c']\ndeps={roots:?}\n"),
    );
    let call = roots.iter().fold("0".to_string(), |v, n| format!("{n}_gain({v})"));
    p.put(
        "app.c",
        &format!("#include <stdio.h>\nint main(void){{printf(\"%u\\n\",{call});}}"),
    );
    // A real compiler-rt operation, alongside the ordinary integer roots.
    p.put(
        "three.zig",
        r#"
pub fn gain(x:u32) u32 {
    const wide: f128 = @floatFromInt(x);
    return @intFromFloat(wide + 1);
}"#,
    );
    p.script(
        "count-zig",
        r#"
case " $* " in
    " version ") echo version >> probes;;
    " env ")
        echo env >> probes
        # Keep counting after the frontend pins the reported executable.
        "$REAL_ZIG" env | sed "s|\.zig_exe = .*|.zig_exe = \"$0\",|"
        exit $?;;
    *" --show-builtin "*) echo builtin >> probes;;
esac
exec "$REAL_ZIG" "$@"
"#,
    );
    let run = || {
        let out = p
            .command()
            .env(
                "REAL_ZIG",
                std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into()),
            )
            .env("FORGE_ZIG_BIN", p.0.join("count-zig"))
            .args(["run", "--release", "-j4"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
        text(&out.stdout)
    };
    for (i, increment) in [1, 2, 1].into_iter().enumerate() {
        p.put(
            "two.zig",
            &format!("pub fn gain(x:u32) u32 {{return x +% {increment};}}"),
        );
        assert_eq!(run(), format!("{}\n", 7 + increment));
        let probes = fs::read_to_string(p.0.join("probes")).unwrap();
        for name in ["version", "env", "builtin"] {
            assert_eq!(probes.lines().filter(|l| *l == name).count(), i + 1, "{probes}");
        }
    }
}

#[test]
fn dev_zig_tracks_the_compiler_and_host() {
    if !has_zig() {
        return;
    }
    let p = Project::pair("c", "zig");
    for name in ["first", "second"] {
        p.script(name, r#"
case " $* " in
    " version ") exec "$REAL_ZIG" version;;
    " env ")
        printf '.{\n .zig_exe = "%s",\n .lib_dir = "/same/lib",\n .version = "0.16.0",\n}\n' "$0"
        exit 0;;
    *" --show-builtin "*) echo "// $TEST_HOST";;
    *) basename "$0" >> compiled;;
esac
exec "$REAL_ZIG" "$@"
"#);
    }
    for (selected, host, action) in [
        ("first", "one", "compile"),
        ("second", "one", "compile"),
        ("second", "two", "compile"),
        ("second", "two", "local"),
        ("first", "one", "restore"),
    ] {
        p.put("compiled", "");
        let out = p.command()
            .env("REAL_ZIG", std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into()))
            .env("FORGE_ZIG_BIN", p.0.join(selected))
            .env("TEST_HOST", host)
            .args(["run", "--explain-misses"]).output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert_eq!(text(&out.stdout), "21\n");
        for label in ["compiler-rt", "dsp"] {
            assert!(log.contains(&format!("hub {action} {label} ")), "{log}");
        }
        let expected = if action == "compile" { format!("{selected}\n").repeat(2) } else { String::new() };
        assert_eq!(fs::read_to_string(p.0.join("compiled")).unwrap(), expected);
    }
}
