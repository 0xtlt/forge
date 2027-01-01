//! Standalone host matrix. Zig is mandatory in the Hub CI job.
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const CONTRACT: &str = r#"
record Pair { left:u32, right:u32 }
enum Fault { empty=1, invalid=9 }
fn gain(x:u32)->u32
fn flip(x:Pair)->Pair
fn small(x:i8, yes:bool)->i16
fn views(s:StrView,b:BytesView,x:Slice<u32>)->usize
fn first(x:Slice<u32>)->Option<u32>
fn read(x:u32)->Result<u32,Fault>
fn lookup(x:u32)->Result<Option<Pair>,Fault>
fn ready()->Result<unit,Fault>
"#;

const C: &str = r#"
static uint32_t gain(uint32_t x){return x*3;}
static dsp_Pair flip(dsp_Pair p){return (dsp_Pair){p.right,p.left};}
static int16_t small(int8_t x,bool yes){return yes?x:0;}
static uintptr_t views(const uint8_t *s,size_t n,const uint8_t *b,size_t m,const uint32_t *x,size_t k){
    return n+m+k+(n?s[0]:0)+(m?b[0]:0)+(k?x[0]:0);
}
static bool try_first(const uint32_t *x,size_t n,uint32_t *out){if(!n)return false;*out=x[0];return true;}
static uint32_t read(uint32_t x,uint32_t *out){if(!x)return dsp_Fault_empty;*out=x+1;return 0;}
static uint32_t lookup(uint32_t x,uint8_t *has,dsp_Pair *out){
    if(!x)return dsp_Fault_invalid;*has=x>1;if(*has)*out=(dsp_Pair){1,2};return 0;
}
static uint32_t ready(void){return 0;}
"#;
const RUST: &str = r#"
use crate::exports::{Pair,Fault};
pub fn gain(x:u32)->u32{x*3}
pub fn flip(x:Pair)->Pair{Pair{left:x.right,right:x.left}}
pub fn small(x:i8,yes:bool)->i16{if yes{x as i16}else{0}}
pub fn views(s:&str,b:&[u8],x:&[u32])->usize{
    s.len()+b.len()+x.len()+*s.as_bytes().first().unwrap_or(&0) as usize+
    *b.first().unwrap_or(&0) as usize+*x.first().unwrap_or(&0) as usize
}
pub fn first(x:&[u32])->Option<u32>{x.first().copied()}
pub fn read(x:u32)->Result<u32,Fault>{if x==0{Err(Fault::empty)}else{Ok(x+1)}}
pub fn lookup(x:u32)->Result<Option<Pair>,Fault>{match x{0=>Err(Fault::invalid),1=>Ok(None),_=>Ok(Some(Pair{left:1,right:2}))}}
pub fn ready()->Result<(),Fault>{Ok(())}
"#;
const ZIG: &str = r#"
const api = @import("root");
pub fn gain(x: u32) u32 { return x *% 3; }
pub fn flip(x: api.Pair) api.Pair { return .{.left=x.right,.right=x.left}; }
pub fn small(x: i8, yes: bool) i16 { return if (yes) x else 0; }
pub fn views(s: []const u8,b: []const u8,x: []const u32) usize {
    var total: usize = s.len+b.len+x.len;
    if (s.len>0) total+=s[0];
    if (b.len>0) total+=b[0];
    if (x.len>0) total+=x[0];
    return total;
}
pub fn first(x: []const u32) ?u32 { return if (x.len==0) null else x[0]; }
pub fn read(x: u32) api.FaultError!u32 { if (x==0) return error.empty; return x+1; }
pub fn lookup(x: u32) api.FaultError!?api.Pair { if (x==0) return error.invalid; if (x==1) return null; return .{.left=1,.right=2}; }
pub fn ready() api.FaultError!void {}
"#;
const C_MAIN: &str = r#"
#include <assert.h>
#include <stdio.h>
int main(void){
    dsp_Pair p=dsp_flip((dsp_Pair){1,2});
    assert(p.left==2&&p.right==1&&dsp_small(-128,true)==-128);
    uint32_t x=3,out=88;uint8_t b=2,has=0;
    assert(dsp_views((const uint8_t*)"a",1,&b,1,&x,1)==105);
    assert(dsp_views(NULL,0,NULL,0,NULL,0)==0);
    assert(!dsp_try_first(NULL,0,&out)&&out==88);
    assert(dsp_try_first(&x,1,&out)&&out==3);
    assert(dsp_read(0,&out)==dsp_Fault_empty&&out==3);
    assert(dsp_read(4,&out)==0&&out==5);
    assert(dsp_lookup(2,&has,&p)==0&&has&&p.right==2);
    assert(dsp_lookup(1,&has,&p)==0&&!has);
    assert(dsp_lookup(0,&has,&p)==dsp_Fault_invalid);
    assert(!dsp_ready());
    printf("%u\n",dsp_gain(7));return 0;
}
"#;
const RUST_MAIN: &str = r#"
use crate::dsp::{self,Fault,Pair};
fn main(){
    let p=dsp::flip(Pair{left:1,right:2});
    assert_eq!((p.left,p.right),(2,1));
    assert_eq!(dsp::small(-128,true),-128);
    assert_eq!(dsp::views("a",&[2],&[3]),105);
    assert_eq!(dsp::views("",&[],&[]),0);
    assert_eq!(dsp::first(&[]),None);
    assert_eq!(dsp::first(&[3]),Some(3));
    assert_eq!(dsp::read(0),Err(Fault::empty));
    assert_eq!(dsp::read(4),Ok(5));
    assert_eq!(dsp::lookup(2).unwrap().unwrap().right,2);
    assert_eq!(dsp::lookup(1),Ok(None));
    assert_eq!(dsp::lookup(0),Err(Fault::invalid));
    dsp::ready().unwrap();
    println!("{}",dsp::gain(7));
}
"#;
const ZIG_MAIN: &str = r#"
const dsp = @import("forge/dsp.zig");
const check = @import("std").debug.assert;
pub fn main() void {
    const p = dsp.flip(.{.left=1,.right=2});
    check(p.left==2 and p.right==1);
    check(dsp.small(-128,true)==-128);
    check(dsp.views("a",&.{2},&.{3})==105);
    check(dsp.views("",&.{},&.{})==0);
    check(dsp.first(&.{})==null and dsp.first(&.{3}).?==3);
    check((dsp.read(0) catch |err| @as(u32,if (err==error.empty) 42 else 0))==42);
    check((dsp.read(4) catch unreachable)==5);
    check((dsp.lookup(2) catch unreachable).?.right==2);
    check((dsp.lookup(1) catch unreachable)==null);
    if (dsp.lookup(0)) |_| unreachable else |err| check(err==error.invalid);
    dsp.ready() catch unreachable;
    check(dsp.gain(7)==21);
}
"#;

struct Project(PathBuf);
impl Drop for Project {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap()
    }
}
impl Project {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "forge-hub {}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        // Only the Go overlay is shared across homes. Forge keys and
        // locks compiler installations, including concurrent cold starts.
        #[cfg(unix)]
        if let Some(root) = std::env::var_os("CI_NATIVE_CACHE") {
            let overlays = PathBuf::from(root).join("forge-home/go-overlays");
            fs::create_dir_all(&overlays).unwrap();
            fs::create_dir(dir.join("home")).unwrap();
            std::os::unix::fs::symlink(overlays, dir.join("home/go-overlays")).unwrap();
        }
        Self(dir)
    }
    fn put(&self, file: &str, s: &str) {
        fs::write(self.0.join(file), s).unwrap()
    }
    #[cfg(unix)]
    fn script(&self, name: &str, s: &str) {
        self.put(name, &format!("#!/bin/sh\n{s}\n"));
        fs::set_permissions(self.0.join(name), fs::Permissions::from_mode(0o755)).unwrap()
    }
    fn command(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_forge"));
        c.current_dir(&self.0)
            .env("FORGE_STORE", self.0.join("store"))
            .env("FORGE_HOME", self.0.join("home"))
            .env_remove("FORGE_ALLOCATOR")
            .env_remove("__FORGE_WRAPPER");
        // Compiler caches are content-addressed. Keep the project's
        // Forge store, generated sources and local Zig cache private.
        if let Some(root) = std::env::var_os("CI_NATIVE_CACHE").map(PathBuf::from) {
            c.env("GOCACHE", root.join("gocache"))
                .env("GOMAXPROCS", "2")
                .env("ZIG_GLOBAL_CACHE_DIR", root.join("zig-global"));
            #[cfg(target_os = "macos")]
            c.env("CLANG_MODULE_CACHE_PATH", root.join("clang-modules"));
        }
        #[cfg(unix)]
        if self.0.join("rustc").exists() {
            c.env(
                "PATH",
                format!("{}:{}", self.0.display(), std::env::var("PATH").unwrap()),
            )
            .env("RUSTC", self.0.join("rustc"))
            .env("CARGO", self.0.join("cargo"));
        }
        if self.0.join("cc").exists() {
            c.env("CC", self.0.join("cc"));
        }
        c
    }
    fn ok(&self, args: &[&str]) -> Output {
        let o = self.command().args(args).output().unwrap();
        assert!(o.status.success(), "{args:?}: {}", text(&o.stderr));
        o
    }
    fn fail(&self, args: &[&str], why: &str) {
        let o = self.command().args(args).output().unwrap();
        assert!(!o.status.success() && text(&o.stderr).contains(why), "{o:?}")
    }
    fn pair(client: &str, producer: &str) -> Self {
        let p = Self::new();
        let spec = |l, stem| match l {
            "c" => format!("sources=['{stem}.c']"),
            "zig" => format!("root='{stem}.zig'"),
            _ => format!("root='{stem}.rs'"),
        };
        p.put(
            "forge.toml",
            &format!(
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
lang='{producer}'
{}
iface='api.forge'
[modules.app]
lang='{client}'
{}
deps=['dsp']
[targets.player]
kind='bin'
entry='app'
[targets.signal]
kind='staticlib'
public=['dsp']
"#,
                spec(producer, "lib"),
                spec(client, "app")
            ),
        );
        p.put("api.forge", CONTRACT);
        for (file, src) in [
            ("lib.c", C),
            ("lib.rs", RUST),
            ("lib.zig", ZIG),
            ("app.c", C_MAIN),
            ("app.rs", RUST_MAIN),
            ("app.zig", ZIG_MAIN),
        ] {
            p.put(file, src)
        }
        p
    }
    // Native compiler identity deliberately declines shell scripts. Use a
    // real executable so cache tests exercise lookup and publication.
    #[cfg(unix)]
    fn cc_driver(&self, script: &str) {
        self.script("driver.sh", script);
        self.put(
            "driver.c",
            r#"#include <unistd.h>
int main(int argc, char **argv) {
    argv[0] = "./driver.sh";
    execv(argv[0], argv);
    return 127;
}"#,
        );
        assert!(
            Command::new("cc")
                .current_dir(&self.0)
                .args(["driver.c", "-o", "cc"])
                .status()
                .unwrap()
                .success()
        );
    }
    #[cfg(unix)]
    fn count_compilers(&self, rust: bool) {
        self.cc_driver(
            r#"case " $* " in *" -c "*) echo cc >> counts;; esac
exec /usr/bin/cc "$@""#,
        );
        self.script("cargo", "echo cargo >> counts; exit 93");
        if rust {
            let real = Command::new("sh").args(["-c", "command -v rustc"]).output().unwrap();
            self.script(
                "rustc",
                &format!("echo rustc >> counts\nexec '{}' \"$@\"", text(&real.stdout).trim()),
            )
        } else {
            self.script("rustc", "echo rustc >> counts; exit 94")
        }
    }
}
const APP_ACTION: &str = if cfg!(windows) { "hub uncached app " } else { "hub local app " };

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).replace("\r\n", "\n")
}

fn has_zig() -> bool {
    let zig = std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into());
    if Command::new(zig).arg("version").output().is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound) {
        eprintln!("skipping Zig case because zig is unavailable");
        return false;
    }
    true
}

fn cc() -> Command {
    if let Some(cc) = std::env::var_os("CC") {
        return Command::new(cc);
    }
    #[cfg(windows)]
    for name in ["gcc", "clang"] {
        if Command::new(name).arg("--version").output().is_ok() {
            return Command::new(name);
        }
    }
    Command::new("cc")
}

fn player(p: &Project) -> PathBuf {
    p.dir().join(format!("dev/player/bin/player{}", std::env::consts::EXE_SUFFIX))
}

#[cfg(target_env = "msvc")]
#[test]
fn msvc_rejects_forge_allocators_before_building_c_modules() {
    let p = Project::pair("c", "c");
    for policy in ["forge", "forge-hardened"] {
        p.fail(&["build", "--allocator", policy], "GNU/MinGW toolchain for --allocator");
    }
    assert!(!p.0.join("target/forge/x86_64-pc-windows-msvc").exists());
}

fn matrix(client: &str, provider: &str) {
    if cfg!(target_env = "msvc") && (client == "rust" || provider == "rust") {
        let p = Project::pair(client, provider);
        p.fail(&["build"], "requires the GNU/MinGW toolchain for Rust modules");
        assert!(!p.0.join("target/forge/x86_64-pc-windows-msvc").exists());
        return;
    }
    if (client == "zig" || provider == "zig") && !has_zig() {
        return;
    }
    let p = Project::pair(client, provider);
    #[cfg(unix)]
    if provider == "zig" {
        p.count_compilers(client == "rust")
    }
    let built = p.ok(&["build"]);
    assert!(!text(&built.stderr).contains("retain"), "{built:?}");
    assert!(player(&p).is_file());
    let first = p.ok(&["run", "--explain-misses"]);
    if client != "zig" {
        assert_eq!(text(&first.stdout), "21\n")
    }
    if provider == "zig" {
        #[cfg(unix)]
        let (counts, before) = {
            let counts = p.0.join("counts");
            let before = fs::read_to_string(&counts).unwrap();
            assert!(before.contains("cc") && !before.contains("cargo"));
            assert_eq!(before.contains("rustc"), client == "rust");
            (counts, before)
        };
        p.put("lib.zig", &ZIG.replace("*% 3", "*% 4"));
        let second = p.ok(&["run", "--explain-misses"]);
        let log = text(&second.stderr);
        assert!(
            log.contains("hub compile dsp ") && log.contains(APP_ACTION) && log.contains("hub link player"),
            "{log}"
        );
        #[cfg(unix)]
        assert_eq!(log.matches("hub compile ").count(), 1, "{log}");
        #[cfg(unix)]
        assert_eq!(before, fs::read_to_string(&counts).unwrap());
        assert_eq!(text(&second.stdout), "28\n");
    }
}

#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
#[test]
fn go_entry_shares_one_runtime_between_zig_modules() {
    use object::{Object, ObjectSymbol};

    if !has_zig()
        || !Command::new("go")
            .arg("version")
            .output()
            .is_ok_and(|o| o.status.success())
    {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.z1]
lang='zig'
root='z1.zig'
exports=['fn gain(x:u32)->u32']
[modules.z2]
lang='zig'
root='z2.zig'
exports=['fn gain(x:u32)->u32']
[modules.app]
lang='go'
go_mod='go.mod'
package='.'
deps=['z1','z2']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put("z1.zig", "pub fn gain(x:u32) u32 {return x + 1;}");
    p.put("z2.zig", "pub fn gain(x:u32) u32 {return x + 2;}");
    p.put("go.mod", "module example.org/app\n\ngo 1.24\n");
    p.put(
        "main.go",
        r#"package main
import ("fmt"; "forge.local/hub/z1"; "forge.local/hub/z2")
func main(){fmt.Println(z2.Gain(z1.Gain(39)))}"#,
    );
    for args in [&["run"][..], &["run", "--release"], &["run", "--release", "--no-lto"]] {
        assert_eq!(text(&p.ok(args).stdout), "42\n");
        // ELF coalesces weak definitions, so a successful link alone can hide duplicates.
        let profile = if args.contains(&"--release") { "release" } else { "dev" };
        let dir = p.dir().join(profile).join("player/obj");
        for name in ["z1.o", "z2.o", "compiler-rt.o"] {
            let bytes = fs::read(dir.join(name)).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let defines = obj
                .symbols()
                .any(|s| s.is_definition() && matches!(s.name(), Ok("__stack_chk_fail" | "___stack_chk_fail")));
            assert_eq!(defines, name == "compiler-rt.o", "{profile}/{name}");
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn zig_release_with_libc_and_stack_protection() {
    use object::{Object, ObjectSymbol};

    if !has_zig() {
        return;
    }
    let p = Project::pair("c", "zig");
    p.put("api.forge", "fn gain(x:u32)->u32");
    p.put(
        "app.c",
        "#include <stdio.h>\nint main(void){printf(\"%u\\n\",dsp_gain(7));}",
    );
    p.put(
        "lib.zig",
        r#"extern "c" fn atoi([*:0]const u8) c_int;
pub fn gain(x:u32) u32 {
    if (!@import("builtin").link_libc) @compileError("expected libc");
    const digit = [_:0]u8{'0' +% @as(u8, @truncate(x))};
    return 6 *% @as(u32, @intCast(atoi(&digit)));
}"#,
    );
    for args in [&["run", "--release"][..], &["run", "--release", "--no-lto"]] {
        assert_eq!(text(&p.ok(args).stdout), "42\n");
    }
    // The address-taken array should still get a stack check in Zig's native object.
    let bytes = fs::read(p.dir().join("release/player/obj/dsp.o")).unwrap();
    let obj = object::File::parse(&*bytes).unwrap();
    assert!(
        obj.symbols()
            .any(|s| s.is_undefined() && s.name() == Ok("__stack_chk_fail"))
    );
}

#[test]
fn c_to_zig_without_rust() {
    matrix("c", "zig")
}
#[test]
fn rust_to_zig() {
    matrix("rust", "zig")
}
#[test]
fn zig_to_rust() {
    matrix("zig", "rust")
}
#[test]
fn zig_to_c() {
    matrix("zig", "c")
}
#[test]
fn c_to_rust() {
    matrix("c", "rust")
}
#[test]
fn rust_to_c() {
    matrix("rust", "c")
}

#[test]
fn rebuilds_after_clean_and_runs_without_store() {
    #[cfg(not(target_env = "msvc"))]
    check_clean_rebuild(Project::pair("c", "rust"), 4);
    let p = Project::pair("c", "c");
    // Make the shim's include too recent for timestamp-based publication
    // regardless of the speed of the contract compile.
    #[cfg(unix)]
    fs::File::options().write(true).open(p.0.join("lib.c")).unwrap()
        .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(60)).unwrap();
    check_clean_rebuild(p, 3);
}

fn check_clean_rebuild(p: Project, minimum: usize) {
    let cold = p.ok(&["run", "--explain-misses"]);
    let count = text(&cold.stderr).matches("hub compile ").count();
    assert!(count >= minimum);
    p.ok(&["clean"]);
    assert!(!p.0.join("target/forge").exists());
    let restored = p.ok(&["run", "--explain-misses"]);
    let log = text(&restored.stderr);
    assert_eq!(cold.stdout, restored.stdout);
    #[cfg(unix)]
    {
        assert_eq!(count, log.matches("hub restore ").count(), "{log}");
        assert!(!log.contains("hub compile "));
    }
    #[cfg(windows)]
    assert_eq!(count, log.matches("hub uncached ").count(), "{log}");
    p.ok(&["clean"]);
    fs::remove_dir_all(p.0.join("store")).unwrap();
    let fresh = p.ok(&["test", "--no-store", "--explain-misses"]);
    assert_eq!(cold.stdout, fresh.stdout);
    assert_eq!(count, text(&fresh.stderr).matches("hub compile ").count());
    assert!(!p.0.join("store").exists());
}

#[test]
fn rejects_cycle_before_any_compiler() {
    let p = Project::pair("c", "rust");
    let path = p.0.join("forge.toml");
    p.put(
        "forge.toml",
        &fs::read_to_string(path)
            .unwrap()
            .replace("[modules.dsp]", "[modules.dsp]\ndeps=['app']"),
    );
    p.fail(&["build"], "app -> dsp -> app");
    assert!(!p.0.join("target").exists())
}
#[test]
fn rejects_source_mismatches_before_publication() {
    for (lang, file, src) in [
        ("c", "lib.c", C.replace("uint32_t gain", "int32_t gain")),
        (
            "rust",
            "lib.rs",
            RUST.replace("gain(x:u32)->u32{x*3}", "gain(x:u32)->i32{x as i32}"),
        ),
        (
            "zig",
            "lib.zig",
            ZIG.replace(
                "gain(x: u32) u32 { return x *% 3; }",
                "gain(x: u32) i32 { return @bitCast(x); }",
            ),
        ),
    ] {
        if (lang == "rust" && cfg!(target_env = "msvc")) || (lang == "zig" && !has_zig()) {
            continue;
        }
        let p = Project::pair("c", lang);
        p.put(file, &src);
        p.fail(&["build", "--target", "signal"], "compiler rejected module");
        assert!(!p.dir().join("dev/signal/lib/libsignal.a").exists())
    }
}
impl Project {
    fn dir(&self) -> PathBuf {
        fs::read_dir(self.0.join("target/forge"))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.is_dir())
            .unwrap()
    }
}
#[test]
fn stale_guard_fails_even_without_calls() {
    for (lang, entry, source, artifact) in [
        ("c", "app.c", "int main(void){return 0;}", "app.o"),
        ("rust", "app.rs", "fn main() {}", "libfh1_runtime.a"),
        ("zig", "app.zig", "pub fn main() void {}", "app.o"),
    ] {
        if (lang == "rust" && cfg!(target_env = "msvc")) || (lang == "zig" && !has_zig()) {
            continue;
        }
        let p = Project::pair(lang, "c");
        p.put(entry, source);
        p.put("api.forge", "fn gain(x:u32)->u32");
        p.put("lib.c", "static uint32_t gain(uint32_t x){return x;}");
        p.ok(&["build"]);
        let player = p.dir().join("dev/player");
        let obj = player.join("obj");
        let old = p.0.join(artifact);
        fs::copy(obj.join(artifact), &old).unwrap();
        p.put("api.forge", "fn gain(x:i32)->i32");
        p.put("lib.c", "static int32_t gain(int32_t x){return x;}");
        p.ok(&["build"]);
        let plan: serde_json::Value = serde_json::from_slice(&fs::read(player.join("bin/link.json")).unwrap()).unwrap();
        for strip in [false, true] {
            let mut cc = cc();
            cc.current_dir(&p.0).arg(&old).arg(obj.join("dsp.contract.o"));
            for key in ["roots", "libraries"] {
                for arg in plan[key].as_array().unwrap() {
                    cc.arg(arg.as_str().unwrap());
                }
            }
            if strip {
                cc.arg(if cfg!(target_os = "macos") {
                    "-Wl,-dead_strip"
                } else {
                    "-Wl,--gc-sections"
                });
            }
            let stale = cc.output().unwrap();
            assert!(
                !stale.status.success() && text(&stale.stderr).contains("_contract_h"),
                "{lang}: {stale:?}"
            );
        }
    }
}
#[test]
fn explicit_hub_commands_use_the_same_plan_and_never_fall_through_to_cargo() {
    let p = Project::pair("c", "c");
    let plan = p.ok(&["build", "--plan"]).stdout;
    assert_eq!(p.ok(&["hub", "build", "--plan"]).stdout, plan);
    p.fail(&["hub", "build", "--manifest-path=Cargo.toml"], "cannot combine");
    p.fail(&["hub", "install"], "unknown command");
    p.fail(&["hub", "clean", "--plan"], "does not support --plan");
    fs::rename(p.0.join("forge.toml"), p.0.join("project.toml")).unwrap();
    p.fail(&["hub", "build", "--plan"], "forge.toml");
    for args in [
        &["hub", "build", "--plan", "--forge-manifest", "project.toml"][..],
        &["hub", "--forge-manifest=project.toml", "build", "--plan"],
    ] {
        assert_eq!(p.ok(args).stdout, plan);
    }
    assert!(!p.0.join("target").exists());
    let run = p.ok(&["hub", "run", "--forge-manifest", "project.toml", "--", "--help"]);
    assert_eq!(text(&run.stdout).trim(), "21");
}

#[test]
fn activation_plan_and_diff() {
    let p = Project::pair("c", "c");
    let explicit = p.0.join("explicit.toml");
    fs::rename(p.0.join("forge.toml"), &explicit).unwrap();
    let plan = p.ok(&["build", "--forge-manifest", "explicit.toml", "--plan"]);
    assert!(text(&plan.stdout).contains("dsp (c)"));
    assert!(!p.0.join("target").exists());
    p.fail(
        &[
            "build",
            "--forge-manifest",
            "explicit.toml",
            "--manifest-path=Cargo.toml",
        ],
        "cannot combine",
    );
    p.fail(&["build", "--forge-manifest", "missing.toml"], "missing.toml");
    p.fail(
        &["build", "--forge-manifest", "explicit.toml", "--allocator=auto"],
        "system",
    );
    p.put("new.forge", &format!("{CONTRACT}\nfn extra()->unit"));
    assert!(text(&p.ok(&["iface", "diff", "api.forge", "new.forge"]).stdout).contains("compatible: added"));
    let o = p
        .command()
        .args(["iface", "diff", "new.forge", "api.forge"])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stdout).contains("breaking: removed"));
    p.ok(&["check", "--forge-manifest=explicit.toml", "--all-targets"]);
    assert!(!player(&p).exists());
}
#[test]
fn archives_have_a_linkable_public_surface() {
    for provider in ["c", "rust"] {
        if provider == "rust" && cfg!(target_env = "msvc") {
            Project::pair("c", provider).fail(&["build", "--target", "signal"], "GNU/MinGW");
            continue;
        }
        let p = Project::pair("c", provider);
        p.ok(&["build", "--release", "--target", "signal"]);
        let dir = p.dir().join("release/signal/lib");
        assert!(dir.join("dsp.forge-iface.json").exists());
        let plan: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("link.json")).unwrap()).unwrap();
        let exe = p.0.join(format!("client{}", std::env::consts::EXE_SUFFIX));
        let out = cc()
            .arg("-o")
            .arg(&exe)
            .current_dir(&p.0)
            .arg("-include")
            .arg(dir.join("dsp.h"))
            .arg("app.c")
            .arg(dir.join("libsignal.a"))
            .args(plan["libraries"].as_array().unwrap().iter().map(|arg| arg.as_str().unwrap()))
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        assert_eq!(text(&Command::new(exe).output().unwrap().stdout), "21\n");
    }
}
#[test]
#[cfg_attr(target_env = "msvc", ignore = "Windows Rust modules require GNU/MinGW")]
fn invalid_utf8_is_rejected_before_business_code() {
    let p = Project::pair("c", "rust");
    p.put(
        "app.c",
        r#"int main(void){uint8_t bad[]={0xed,0xa0,0x80};dsp_views(bad,3,NULL,0,NULL,0);return 0;}"#,
    );
    p.ok(&["build"]);
    let status = Command::new(player(&p))
        .current_dir(&p.0)
        .status()
        .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.signal(), Some(libc::SIGABRT));
    }
    #[cfg(windows)]
    assert!(!status.success());
}

#[test]
fn c_body_and_optional_header_are_private_inputs() {
    let p = Project::pair(if cfg!(target_env = "msvc") { "c" } else { "rust" }, "c");
    let source = format!(
        "#if __has_include(\"factor.h\")\n#include \"factor.h\"\n#else\n#define FACTOR 3\n#endif\n{}",
        C.replace("x*3", "x*FACTOR")
    );
    p.put("lib.c", &source);
    assert_eq!(text(&p.ok(&["run"]).stdout), "21\n");
    for (edit, expected) in [("4", "28\n"), ("5", "35\n")] {
        p.put("factor.h", &format!("#define FACTOR {edit}\n"));
        let o = p.ok(&["run", "--explain-misses"]);
        let log = text(&o.stderr);
        assert!(
            log.contains(APP_ACTION) && log.contains("hub compile dsp "),
            "{log}"
        );
        assert_eq!(text(&o.stdout), expected);
    }
    p.put("lib.c", &source.replace("x*FACTOR", "x*FACTOR+1"));
    let o = p.ok(&["run", "--explain-misses"]);
    assert_eq!(text(&o.stdout), "36\n");
    #[cfg(unix)]
    assert_eq!(
        text(&o.stderr).matches("hub compile ").count(),
        1,
        "{}",
        text(&o.stderr)
    );
}

#[test]
#[cfg_attr(target_env = "msvc", ignore = "Windows Rust modules require GNU/MinGW")]
fn inline_contract_and_mixed_graph() {
    if !has_zig() {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        r#"
[hub]
schema=1
package='demo'
major=1
default='player'
[modules.util]
lang='c'
sources=['bias.c']
exports=['fn bias(x:u32)->u32']
[modules.dsp]
lang='zig'
root='gain.zig'
exports=['fn gain(x:u32)->u32']
[modules.core]
lang='rust'
root='score.rs'
deps=['util','dsp']
exports=['fn score(x:u32)->u32']
[modules.app]
lang='rust'
root='app.rs'
deps=['core','dsp']
[targets.player]
kind='bin'
entry='app'
"#,
    );
    p.put("bias.c", "static uint32_t bias(uint32_t x){return x+7;}");
    p.put("gain.zig", "pub fn gain(x:u32) u32 {return x *% 3;}");
    p.put(
        "score.rs",
        "use crate::{dsp,util}; pub fn score(x:u32)->u32{util::bias(dsp::gain(x))}",
    );
    p.put("app.rs",r#"use crate::{core,dsp}; fn main(){let x=std::env::args().count() as u32;println!("{}",dsp::gain(x)+1+core::score(x));}"#);
    assert_eq!(text(&p.ok(&["--forge-manifest", "forge.toml", "run"]).stdout), "14\n");
    assert_eq!(text(&p.ok(&["run", "--", "sample"]).stdout), "20\n");
    p.put("gain.zig", "pub fn gain(x:u32) u32 {return x *% 4;}");
    let out = p.ok(&["run", "--explain-misses"]);
    assert_eq!(text(&out.stdout), "16\n");
    #[cfg(unix)]
    assert_eq!(
        text(&out.stderr).matches("hub compile ").count(),
        1,
        "{}",
        text(&out.stderr)
    );
}

#[test]
fn cargo_routing_ignores_parents_and_unrelated_manifests() {
    let p = Project::pair("rust", "c");
    let child = p.0.join("child");
    fs::create_dir(&child).unwrap();
    let cargo_help = |dir: &std::path::Path, opts: &[&str]| {
        let out = p
            .command()
            .current_dir(dir)
            .arg("build")
            .args(opts)
            .arg("--help")
            .output()
            .unwrap();
        assert!(
            out.status.success() && text(&out.stdout).contains(&format!("cargo{} build", std::env::consts::EXE_SUFFIX)),
            "{out:?}"
        );
    };
    cargo_help(&p.0, &["--manifest-path", "Cargo.toml"]);
    cargo_help(&child, &[]);
    p.put("child/forge.toml", "[other]\nkey=42");
    cargo_help(&child, &[]);
    p.put("child/forge.toml", "[hub]\nschema='invalid'");
    let out = p.command().current_dir(&child).arg("build").output().unwrap();
    assert!(!out.status.success() && text(&out.stderr).contains("forge hub"));
}

#[test]
fn private_c_header_and_multiple_sources() {
    let p = Project::pair("c", "c");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &manifest.replace("sources=['lib.c']", "sources=['lib.c','add.c']\nheader='lib.h'"),
    );
    p.put("api.forge", "fn gain(x:u32)->u32");
    p.put(
        "lib.h",
        "#pragma once\n#include <stdint.h>\nuint32_t gain(uint32_t); uint32_t add(uint32_t);",
    );
    p.put("lib.c", "uint32_t gain(uint32_t x){return add(x);}");
    p.put("add.c", "uint32_t add(uint32_t x){return x+1;}");
    p.put(
        "app.c",
        "#include \"forge/dsp.h\"\nint main(void){return dsp_gain(41)!=42;}",
    );
    p.ok(&["run"]);
    p.put("lib.c", "int32_t gain(uint32_t x){return add(x);}");
    p.fail(&["build"], "compiler rejected module");
    p.put("lib.c", "void unrelated(void){}");
    p.fail(&["build", "--target", "signal"], "missing Hub definition");
}

#[test]
#[cfg_attr(target_env = "msvc", ignore = "Windows Rust modules require GNU/MinGW")]
fn rust_panic_cannot_resume_in_c() {
    let p = Project::pair("c", "rust");
    p.put("api.forge", "fn fail()->unit");
    p.put("lib.rs", r#"pub fn fail(){panic!("unexpected")}"#);
    p.put("app.c", "int main(void){dsp_fail();return 0;}");
    p.ok(&["build"]);
    let out = Command::new(player(&p))
        .current_dir(&p.0)
        .output()
        .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(out.status.signal(), Some(libc::SIGABRT));
    }
    #[cfg(windows)]
    assert!(!out.status.success());
}

#[test]
fn plan_rejects_ambiguous_c_names() {
    let p = Project::pair("c", "c");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("api.forge", "enum E {x_y=1} enum E_x {y=2}");
    p.fail(&["build", "--plan"], "C identifier dsp_E_x_y");
    for item in ["record c {v:u64}", "fn c()->unit"] {
        let manifest = manifest.replace("deps=['dsp']", "deps=['a','a_b']");
        p.put(
            "forge.toml",
            &format!(
                r#"{manifest}
[modules.a]
lang='c'
sources=['lib.c']
exports=['record b_c {{v:u8}}']
[modules.a_b]
lang='c'
sources=['lib.c']
exports=['{item}']
"#
            ),
        );
        p.fail(&["build", "--plan"], "C identifier a_b_c");
    }
    assert!(!p.0.join("target").exists());
}

#[cfg(unix)]
#[test]
fn mid_compile_saves_never_publish_the_old_object() {
    for header in [false, true] {
        let p = Project::pair("c", "c");
        let edit = if header {
            p.put(
                "lib.c",
                &format!(
                    "#if __has_include(\"factor.h\")\n#include \"factor.h\"\n#else\n#define FACTOR 3\n#endif\n{}",
                    C.replace("x*3", "x*FACTOR")
                ),
            );
            "echo '#define FACTOR 4' > factor.h"
        } else {
            p.put("next.c", &C.replace("x*3", "x*4"));
            "mv next.c lib.c"
        };
        p.cc_driver(&format!(
            r#"/usr/bin/cc "$@" || exit $?
case "$*" in *export.c*) if [ ! -f saved ]; then {edit}; touch saved; fi;; esac"#
        ));
        assert_eq!(text(&p.ok(&["run"]).stdout), "21\n");
        assert!(!p.dir().join("dev/player/obj/dsp.o.manifest").exists());
        p.ok(&["clean"]);
        let rebuilt = p.ok(&["run", "--explain-misses"]);
        assert!(text(&rebuilt.stderr).contains("hub compile dsp "));
        assert_eq!(text(&rebuilt.stdout), "28\n");
        assert!(text(&p.ok(&["run", "--explain-misses"]).stderr).contains("hub local dsp "));
    }
}

#[cfg(unix)]
#[test]
fn reverted_provider_edit_during_compilation_is_not_cached() {
    let p = Project::pair("c", "c");
    p.put("edit.c", &C.replace("x*3", "x*4"));
    p.cc_driver(
        r#"set -e
case "$*" in *export.c*)
    if test -f edit.c; then
        cp lib.c original.c
        mv edit.c lib.c
        /usr/bin/cc "$@"
        mv original.c lib.c
        exit 0
    fi;;
esac
exec /usr/bin/cc "$@""#,
    );
    let edited = p.ok(&["run", "--explain-misses"]);
    assert_eq!(text(&edited.stdout), "28\n");
    assert_eq!(fs::read_to_string(p.0.join("lib.c")).unwrap(), C);
    assert!(text(&edited.stderr).contains("hub uncached dsp "));
    assert!(!p.dir().join("dev/player/obj/dsp.o.manifest").exists());
    p.ok(&["clean"]);
    let rebuilt = p.ok(&["run", "--explain-misses"]);
    assert!(text(&rebuilt.stderr).contains("hub compile dsp "));
    assert_eq!(text(&rebuilt.stdout), "21\n");
    assert!(text(&p.ok(&["run", "--explain-misses"]).stderr).contains("hub local dsp "));
}

#[cfg(unix)]
#[test]
fn c_identity_tracks_native_toolchain_selection() {
    let p = Project::pair("c", "c");
    // Select the default toolchain explicitly while keeping the same compiler file.
    for (selection, expected) in [(None, "compile"), (None, "local"), (Some("default"), "compile")] {
        let mut cmd = p.command();
        cmd.env_remove("TOOLCHAINS").env("CC", "/usr/bin/cc");
        if let Some(value) = selection {
            cmd.env("TOOLCHAINS", value);
        }
        let out = cmd.args(["check", "--explain-misses"]).output().unwrap();
        let log = text(&out.stderr);
        assert!(
            out.status.success() && log.contains(&format!("hub {expected} dsp ")),
            "{log}"
        );
    }
}

#[cfg(unix)]
#[test]
fn external_header_path_builtins_allow_c_cache_hits() {
    let p = Project::pair("c", "c");
    let external = Project::new();
    // Like glibc's <assert.h>, this header names its path only in C++.
    external.put(
        "assert.h",
        "#ifdef __cplusplus\n#define ASSERT_FILE __builtin_FILE()\n#endif\n",
    );
    let header = external.0.join("assert.h");
    p.put("app.c", &format!("#include {header:?}\nint main(void){{return 0;}}"));
    p.ok(&["check"]);
    let log = text(&p.ok(&["check", "--explain-misses"]).stderr);
    assert!(log.contains("hub local app "), "{log}");

    external.put("assert.h", r#"__asm__(".data\n.incbin \"table.bin\"\n.text\n");"#);
    p.put("table.bin", "data");
    let log = text(&p.ok(&["check", "--explain-misses"]).stderr);
    assert!(log.contains("hub uncached app "), "{log}");
}

#[test]
fn assembler_inputs_in_sources_and_headers_bypass_cache() {
    for header in [false, true] {
        let p = Project::pair("c", "c");
        p.put("api.forge", "fn gain(x:u32)->u32");
        p.put("app.c", "int main(void){return dsp_gain(1);}");
        let asm = r#"extern const unsigned char table[] __asm__("fh_table");
__asm__(".data\nfh_table:\n.incbin \"table.bin\"\n.text\n");"#;
        let src = if header {
            p.put("table.h", asm);
            "#include \"table.h\""
        } else {
            asm
        };
        p.put(
            "lib.c",
            &format!("{src}\nstatic uint32_t gain(uint32_t x){{return table[0];}}"),
        );
        for byte in [3u8, 4] {
            fs::write(p.0.join("table.bin"), [byte]).unwrap();
            let out = p.command().args(["run", "--explain-misses"]).output().unwrap();
            assert_eq!(out.status.code(), Some(i32::from(byte)), "{}", text(&out.stderr));
            assert!(text(&out.stderr).contains("hub compile dsp "));
        }
        assert!(!p.dir().join("dev/player/obj/dsp.o.manifest").exists());
    }
}

#[test]
fn wrapper_locals_do_not_shadow_api_names() {
    if !has_zig() {
        return;
    }
    let p = Project::pair("zig", "c");
    p.put(
        "api.forge",
        "enum Fault {bad=1}
        fn value()->u32 fn status()->Result<Option<u32>,Fault>
        fn raw()->u32 fn out()->u32 fn has()->u32",
    );
    p.put(
        "lib.c",
        "static uint32_t value(void){return 42;}
        static uint32_t status(uint8_t *p, uint32_t *v){*p=1;*v=value();return 0;}
        static uint32_t raw(void){return 1;}
        static uint32_t out(void){return 2;}
        static uint32_t has(void){return 3;}",
    );
    p.put(
        "app.zig",
        r#"const dsp = @import("forge/dsp.zig");
        pub fn main() void {
            if ((dsp.status() catch unreachable).? != dsp.value()) @trap();
            if (dsp.raw()+dsp.out()!=dsp.has()) @trap();
        }"#,
    );
    p.ok(&["run"]);
}

#[test]
fn removed_dependency_cannot_leave_an_includable_header() {
    let p = Project::pair("c", "c");
    p.put("app.c", "#include \"forge/dsp.h\"\nint main(void){return 0;}");
    p.ok(&["build"]);
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &manifest.replace("deps=['dsp']", "deps=[]"));
    p.fail(&["build"], "forge/dsp.h");
    assert!(!p.dir().join("dev/player/gen/app/forge/dsp.h").exists());
}

#[test]
#[cfg_attr(target_env = "msvc", ignore = "Windows Rust modules require GNU/MinGW")]
fn rust_main_flushes_stdout_without_a_newline() {
    let p = Project::pair("rust", "c");
    p.put("app.rs", r#"fn main() { print!("21"); }"#);
    assert_eq!(p.ok(&["run"]).stdout, b"21");
}

#[test]
#[cfg_attr(target_env = "msvc", ignore = "Windows Rust modules require GNU/MinGW")]
fn runtime_module_preserves_rust_exit_code() {
    let p = Project::pair("rust", "c");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &manifest
            .replace("modules.app", "modules.runtime")
            .replace("entry='app'", "entry='runtime'"),
    );
    p.put(
        "app.rs",
        "fn main()->std::process::ExitCode { std::process::ExitCode::from(73) }",
    );
    let out = p.command().arg("run").output().unwrap();
    assert_eq!(out.status.code(), Some(73), "{out:?}");
}

#[cfg(windows)]
#[test]
fn runner_preserves_windows_exit_codes() {
    let p = Project::pair("c", "c");
    for raw in [256u32, 0xc000_0005, 0xc000_0409] {
        p.put("app.c", &format!("int main(void){{return (int){raw}u;}}"));
        let out = p.command().arg("test").output().unwrap();
        assert_eq!(out.status.code(), Some(raw as i32), "{out:?}");
    }
}

#[cfg(unix)]
#[test]
fn runner_reports_signals() {
    let p = Project::pair("c", "c");
    p.put("app.c", "#include <signal.h>\nint main(void){raise(SIGTERM);return 0;}");
    let out = p.command().arg("test").output().unwrap();
    assert_eq!(out.status.code(), Some(128 + libc::SIGTERM), "{out:?}");
}

#[cfg(unix)]
#[test]
fn zig_runtime_reports_stack_smashing() {
    if !has_zig() {
        return;
    }
    let p = Project::pair("c", "zig");
    // Enter the stack protector's failure path directly. Overwriting an
    // actual canary would depend on the compiler's stack layout.
    p.put("app.c", "extern void __stack_chk_fail(void);\nint main(void){__stack_chk_fail();}");
    for flags in [&[][..], &["--release", "--no-lto"]] {
        p.ok(&[&["build"][..], flags].concat());
        let profile = if flags.is_empty() { "dev" } else { "release" };
        let out = Command::new(p.dir().join(profile).join("player/bin/player")).output().unwrap();
        assert!(!out.status.success());
        let log = text(&out.stderr);
        assert!(log.contains("panic: stack smashing detected\n"), "{profile}: {log}");
    }
}

fn zig_library(zig: &std::ffi::OsStr) -> PathBuf {
    let info = Command::new(zig).arg("env").output().unwrap();
    let env = text(&info.stdout);
    let lib = env
        .lines()
        .find(|line| line.contains(".lib_dir ="))
        .unwrap()
        .split('"')
        .nth(1)
        .unwrap();
    // Zig can print the library relative to the test process's directory.
    fs::canonicalize(lib).unwrap()
}

#[cfg(unix)]
#[test]
fn zig_launcher_flag_edits_take_effect_on_the_next_build() {
    if !has_zig() {
        return;
    }
    let p = Project::pair("c", "zig");
    p.put("lib.zig", &ZIG.replace("x *% 3", r#"if (@import("builtin").single_threaded) x *% 3 else x *% 4"#));
    for (flag, expected) in [("-fsingle-threaded", "21\n"), ("-fno-single-threaded", "28\n"), ("-fsingle-threaded", "21\n")] {
        p.script("launcher", &format!(r#"
if [ "$1" = build-obj ]; then set -- "$@" {flag}; fi
exec "$REAL_ZIG" "$@"
"#));
        let out = p.command()
            .env("FORGE_ZIG_BIN", p.0.join("launcher"))
            .env("REAL_ZIG", std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into()))
            .arg("run").output().unwrap();
        assert!(out.status.success(), "{flag}: {}", text(&out.stderr));
        assert_eq!(text(&out.stdout), expected, "{flag}");
    }
}

#[cfg(unix)]
#[test]
fn zig_launcher_path_finds_a_build_helper() {
    if !has_zig() {
        return;
    }
    let p = Project::pair("c", "zig");
    p.script("launcher", r#"
export PATH="$PWD:$PATH"
if [ "$1" = build-obj ]; then exec zig-helper "$@"; fi
exec "$REAL_ZIG" "$@"
"#);
    p.script("zig-helper", r#"
case " $* " in
    *" --show-builtin "*) ;;
    *" -fcompiler-rt "*) echo runtime >> compiled;;
    *" -fno-compiler-rt "*) echo module >> compiled;;
esac
exec "$REAL_ZIG" "$@"
"#);
    let out = p.command()
        .env("FORGE_ZIG_BIN", p.0.join("launcher"))
        .env("REAL_ZIG", std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into()))
        .args(["run", "--release"]).output().unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(text(&out.stdout), "21\n");
    let compiled = fs::read_to_string(p.0.join("compiled")).unwrap();
    assert!(compiled.contains("runtime") && compiled.contains("module"), "{compiled}");
}

#[cfg(unix)]
#[test]
fn zig_launcher_can_switch_between_installed_versions() {
    let Some(other) = std::env::var_os("FORGE_TEST_ZIG_OTHER") else { return };
    let zig = std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into());
    let p = Project::pair("c", "zig");
    p.put("lib.zig", &ZIG.replace("x *% 3", r#"x +% @as(u32, @intCast(@import("builtin").zig_version.minor))"#));
    p.script("launcher", "exec \"$(cat selection)\" \"$@\"");
    for compiler in [&zig, &other, &zig] {
        let version = Command::new(compiler).arg("version").output().unwrap();
        let minor: u32 = text(&version.stdout).split('.').nth(1).unwrap().parse().unwrap();
        fs::write(p.0.join("selection"), compiler.as_encoded_bytes()).unwrap();
        let out = p.command().env("FORGE_ZIG_BIN", p.0.join("launcher"))
            .args(["run", "--release", "--explain-misses"]).output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success() && log.contains("hub uncached dsp "), "{log}");
        assert_eq!(text(&out.stdout), format!("{}\n", 7 + minor));
    }
}

#[cfg(unix)]
#[test]
fn zig_launcher_keeps_its_library_for_runtime_and_modules() {
    if !has_zig() {
        return;
    }
    let zig = std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into());
    let lib = zig_library(&zig);
    let p = Project::pair("c", "zig");
    p.script("launcher", r#"
export ZIG_LIB_DIR="$LIB"
case " $* " in
    *" --show-builtin "*) ;;
    *" -fcompiler-rt "*) echo runtime >> compiled;;
    *" -fno-compiler-rt "*) echo module >> compiled;;
esac
exec "$REAL_ZIG" "$@"
"#);
    for flags in [&[][..], &["--release", "--no-lto"], &["--release"]] {
        p.put("compiled", "");
        let out = p.command()
            .env("FORGE_ZIG_BIN", p.0.join("launcher"))
            .env("REAL_ZIG", &zig)
            .env("LIB", &lib)
            .args(["run", "--explain-misses"]).args(flags).output().unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success(), "{flags:?}: {log}");
        assert_eq!(text(&out.stdout), "21\n");
        let compiled = fs::read_to_string(p.0.join("compiled")).unwrap();
        assert!(compiled.contains("runtime") && compiled.contains("module"), "{flags:?}: {compiled} {log}");
        assert!(log.contains("hub uncached compiler-rt ") && log.contains("hub uncached dsp "), "{log}");
    }
}

#[test]
fn custom_zig_library_disables_local_and_shared_cache() {
    if !has_zig() {
        return;
    }
    let p = Project::pair("c", "zig");
    let zig = std::env::var_os("FORGE_ZIG_BIN").unwrap_or_else(|| "zig".into());
    let lib = zig_library(&zig);
    for _ in 0..2 {
        let out = p
            .command()
            .env("ZIG_LIB_DIR", &lib)
            .args(["check", "--explain-misses"])
            .output()
            .unwrap();
        let log = text(&out.stderr);
        assert!(out.status.success() && log.contains("hub compile dsp "), "{log}");
        assert!(!p.dir().join("dev/player/obj/dsp.o.manifest").exists());
    }
}

#[cfg(unix)]
#[test]
fn rust_module_saved_during_compilation_is_not_cached() {
    let p = Project::pair("c", "rust");
    p.put(
        "lib.rs",
        &format!("mod factor;\n{}", RUST.replace("x*3", "x*factor::N")),
    );
    p.put("factor.rs", "pub const N:u32=3;");
    let real = Command::new("sh").args(["-c", "command -v rustc"]).output().unwrap();
    p.script("rustc", &format!(r#"'{}' "$@" || exit $?
case "$*" in *--crate-type=rlib*) if [ ! -f saved ]; then echo 'pub const N:u32=4;' > factor.rs; touch saved; fi;; esac"#,text(&real.stdout).trim()));
    assert_eq!(text(&p.ok(&["run"]).stdout), "21\n");
    let rebuilt = p.ok(&["run", "--explain-misses"]);
    assert!(text(&rebuilt.stderr).contains("hub compile dsp "));
    assert_eq!(text(&rebuilt.stdout), "28\n");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[path = "forge_hub/allocator.rs"]
mod allocator;

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[path = "forge_hub/native.rs"]
mod native;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "forge_hub/swift_import.rs"]
mod swift_import;

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
#[path = "forge_hub/clang_lto.rs"]
mod clang_lto;

#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
#[path = "forge_hub/parallel.rs"]
mod parallel;

#[path = "forge_hub/blood.rs"]
mod blood;

#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
#[path = "forge_hub/script.rs"]
mod script;

#[cfg(windows)]
#[test]
fn script_clients_require_a_supported_host() {
    let p = Project::pair("rust", "c");
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put("forge.toml", &manifest.replace("lang='rust'", "lang='js'"));
    p.fail(&["build", "--plan"], "JS/TS/PHP clients require macOS or GNU/Linux");
}
