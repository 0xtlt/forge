use super::*;

pub(super) fn enabled() -> bool {
    cfg!(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))
        && Command::new("go")
            .arg("version")
            .output()
            .is_ok_and(|o| o.status.success())
}

fn source(lang: &str, entry: bool) -> (&'static str, &'static str) {
    match (lang, entry) {
        ("go", true) => (
            "go",
            r#"package main
import d "forge.local/hub/dsp"
func main() {
    x := d.Swap(d.Wide{A:1,B:2,C:3})
    y, ok := d.Echo(d.ItemWide(x)).Wide()
    if !ok || y.A != 3 || y.C != 1 || !d.Echo(d.ItemNone()).IsNone() {panic("variant")}
    if v,ok,e:=d.Pick(nil); v!=0 || ok || e!=d.FaultEmpty || e.(d.Fault).Domain()!="demo/1/dsp" {panic("error")}
    if v,ok,e:=d.Pick([]uint32{0}); v!=0 || ok || e!=nil {panic("absent")}
    if v,ok,e:=d.Pick([]uint32{42}); v!=42 || !ok || e!=nil {panic("present")}
}"#,
        ),
        ("go", false) => (
            "go",
            r#"package provider
import d "forge.local/hub/dsp"
func Swap(x d.Wide) d.Wide { return d.Wide{A:x.C, B:x.B, C:x.A} }
func Echo(x d.Item) d.Item { return x }
func Pick(x d.View[uint32]) (uint32, bool, error) {
    if x.Len()==0 {return 0,false,d.FaultEmpty}
    return x.At(0),x.At(0)!=0,nil
}"#,
        ),
        _ => super::source(lang, entry),
    }
}
pub(super) fn ownership(lang: &str, entry: bool) -> (&'static str, &'static str) {
    match (lang, entry) {
        ("go", true) => (
            "go",
            r#"package main
import d "forge.local/hub/dsp"
func main() {
    if d.DomainAddress()!=d.Domain() {panic("domain")}
    b:=d.MakeBytes()
    alias:=b
    x:=d.PassBytes(b)
    alias.Close()
    if x.Copy()[0]!=42 {panic("bytes")}
    x.Close(); x.Close()
    t:=d.PassText(d.MakeText())
    if t.String()!="A\x00B" {panic("text")}
    t.Close()
    v:=d.PassVec(d.MakeVec())
    if v.Copy()[0].Value!=42 {panic("vec")}
    v.Close()
    m:=d.CreateMeter()
    h:=d.RelayMeter(m)
    m.Close()
    if d.ReadMeter(h)!=42 {panic("borrow")}
    h.Close(); h.Close()
    if _,err:=d.FailAfter(d.NewOwnedBytes(nil,4),d.CreateMeter()); err!=d.FaultInvalid {panic("error")}
    b = d.MakeBytes()
    func() {
        defer func(){ if recover()==nil {panic("accepted closed meter")} }()
        d.FailAfter(b,h)
    }()
    if d.Live()!=1 || b.Copy()[0]!=42 {panic("lost owner on failed move")}
    b.Close()
    if d.Live()!=0 {panic("live")}
}"#,
        ),
        ("go", false) => (
            "go",
            r#"package provider
import d "forge.local/hub/dsp"
func MakeBytes() d.OwnedBytes {return d.NewOwnedBytes([]byte{42},4)}
func PassBytes(x d.OwnedBytes) d.OwnedBytes {return x}
func MakeText() d.OwnedString {return d.NewOwnedString("A\x00B",12)}
func PassText(x d.OwnedString) d.OwnedString {return x}
func MakeVec() d.OwnedAlignedRecordVec {return d.NewOwnedAlignedRecordVec([]d.AlignedRecord{{Value:42}},4)}
func PassVec(x d.OwnedAlignedRecordVec) d.OwnedAlignedRecordVec {return x}
func CreateMeter() d.Meter {return d.NewMeter(uint64(42),nil)}
func RelayMeter(x d.Meter) d.Meter {return x}
func ReadMeter(m d.BorrowMeter) uint64 {return m.Value().(uint64)}
func FailAfter(b d.OwnedBytes,m d.Meter) (d.OwnedBytes,error) {return d.OwnedBytes{},d.FaultInvalid}
func DomainAddress() uint {return d.Domain()}"#,
        ),
        _ => owned::source(lang, entry),
    }
}

fn run(p: &Project, cache: &Project, args: &[&str]) -> Output {
    let o = p
        .command()
        .args(args)
        .env("FORGE_STORE", cache.0.join("store"))
        .env("FORGE_HOME", cache.0.join("home"))
        .env("GOCACHE", cache.0.join("gocache"))
        .env("GOENV", "off")
        .env("GOPROXY", "off")
        .env("GODEBUG", "cgocheck=1")
        .env("GOMAXPROCS", "2")
        .output()
        .unwrap();
    assert!(o.status.success(), "{args:?}: {}", text(&o.stderr));
    o
}

fn direction(client: &str, provider: &str, owners: bool) {
    if !enabled() || (client == "zig" || provider == "zig") && !has_zig() {
        return;
    }
    let p = if owners {
        project(client, provider, owned::API, ownership)
    } else {
        project(client, provider, API, source)
    };
    let out = p.command()
        .arg("run")
        .env("GOENV", "off")
        .env("GOPROXY", "off")
        .env("GODEBUG", "cgocheck=1")
        .env("GOMAXPROCS", "2")
        .output()
        .unwrap();
    assert!(out.status.success(), "{client} -> {provider}: {}", text(&out.stderr));
}

macro_rules! go_pair {
    ($lang:ident) => {
        mod $lang {
            #[test]
            fn from_go() {
                super::direction("go", stringify!($lang), false);
            }
            #[test]
            fn to_go() {
                super::direction(stringify!($lang), "go", false);
            }
            #[test]
            fn owned_from_go() {
                super::direction("go", stringify!($lang), true);
            }
            #[test]
            fn owned_to_go() {
                super::direction(stringify!($lang), "go", true);
            }
        }
    };
}

go_pair!(c);
go_pair!(cpp);
go_pair!(rust);
go_pair!(zig);
#[cfg(target_os = "macos")]
go_pair!(swift);
#[cfg(target_os = "macos")]
go_pair!(objc);
#[cfg(target_os = "macos")]
go_pair!(objcpp);

pub(super) fn put_go(p: &Project, name: &str, src: &str) {
    fs::create_dir_all(p.0.join(name)).unwrap();
    p.put(
        &format!("{name}/go.mod"),
        &format!("module example.org/{name}\n\ngo 1.24\n"),
    );
    p.put(&format!("{name}/lib.go"), src);
}

const BASE: &str =
    "[hub]\nschema=1\npackage='demo'\nmajor=1\ndefault='player'\n[targets.player]\nkind='bin'\nentry='app'\n";

fn edit_project(lang: &str, config: &str) -> Project {
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            "{BASE}
[modules.dsp]
lang='{lang}'
{config}
exports=['fn gain(x:u32)->u32']
[modules.app]
lang='go'
go_mod='g/go.mod'
package='.'
deps=['dsp']"
        ),
    );
    put_go(
        &p,
        "g",
        r#"package main
import ("fmt"; "forge.local/hub/dsp")
func main(){fmt.Println(dsp.Gain(37))}"#,
    );
    p
}

#[test]
fn body_edits_only_relink_the_go_root() {
    if !enabled() {
        return;
    }
    let cache = Project::new();
    for mode in ["cache", "forge"] {
        let args = ["run", "--explain-misses", "--go-mode", mode];
        for (lang, config, file, src) in [
            (
                "c",
                "sources=['g/p.c']",
                "g/p.c",
                "static uint32_t gain(uint32_t x){return x+1;}",
            ),
            ("zig", "root='p.zig'", "p.zig", "pub fn gain(x:u32) u32 {return x+1;}"),
            ("rust", "root='p.rs'", "p.rs", "pub fn gain(x:u32)->u32 {x+1}"),
        ] {
            if lang == "zig" && !has_zig() {
                continue;
            }
            let p = edit_project(lang, config);
            p.put(file, src);
            let before = run(&p, &cache, &args);
            let first = text(&before.stderr);
            assert!(
                first.contains(&format!("go: mode {mode}:")) && !first.contains("code generation is off"),
                "{first}"
            );
            assert_eq!(text(&before.stdout), "38\n");
            let changed = src.replace("+1", "+2");
            p.put(file, &changed);
            let edit = run(&p, &cache, &args);
            let log = text(&edit.stderr);
            eprintln!("{mode} {lang} {log}");
            assert!(
                log.contains("compile 0, asm 0, link 1 ") && !log.contains(", cgo "),
                "{log}"
            );
            assert_eq!(text(&edit.stdout), "39\n");
            if matches!(lang, "c" | "rust") {
                let obj = p.dir().join("dev/player/obj");
                let archives = fs::read_dir(&obj)
                    .unwrap()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|e| e == "a") && !p.ends_with("libfh1_runtime.a"))
                    .collect::<Vec<_>>();
                assert_eq!(archives.len(), if lang == "rust" { 2 } else { 1 }, "{archives:?}");
                for path in archives {
                    fs::write(path, b"stale").unwrap();
                }
                let out = p.command().args(args).output().unwrap();
                assert!(
                    !out.status.success() && text(&out.stderr).contains("corrupt immutable archive"),
                    "{out:?}"
                );
            }
            if lang == "zig" {
                let fresh = edit_project(lang, config);
                fresh.put(file, &changed);
                assert_eq!(
                    run(&fresh, &cache, &["run", "--no-store", "--go-mode", mode]).stdout,
                    edit.stdout
                );
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn swift_go_zig_concurrent_threads_and_growing_stacks() {
    if !enabled() {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            "{BASE}
[modules.maths]
lang='zig'
root='maths.zig'
exports=['fn sum(x:Slice<u32>)->u32']
[modules.report]
lang='go'
go_mod='metrics/go.mod'
package='./report'
deps=['maths']
exports=['fn score(x:u32)->u32']
[modules.app]
lang='swift'
sources=['main.swift']
deps=['report']"
        ),
    );
    p.put(
        "maths.zig",
        "pub fn sum(x:[]const u32) u32 {var s:u32=0; for(x) |v| {s+=v;} return s;}",
    );
    put_go(
        &p,
        "metrics",
        r#"package metrics
import ("runtime"; "forge.local/hub/maths")
func deep(n int, x uint32) uint32 {
    var a [128]uint32
    for j:=range a {a[j]=x+uint32(j)}
    if n==0 {
        if x%13==0 {runtime.GC()}
        return maths.Sum(a[:])
    }
    v:=deep(n-1,x)
    runtime.KeepAlive(&a)
    return v
}
func Score(x uint32) uint32 {
    ch:=make(chan uint32,2)
    for i:=0;i<2;i++ {go func(){ch<-deep(120,x)}()}
    return <-ch + <-ch
}"#,
    );
    fs::create_dir(p.0.join("metrics/report")).unwrap();
    fs::rename(p.0.join("metrics/lib.go"), p.0.join("metrics/report/lib.go")).unwrap();
    p.put(
        "main.swift",
        r#"import Dispatch
DispatchQueue.concurrentPerform(iterations: 500) { i in
    precondition(reportScore(UInt32(i)) == UInt32(256*i + 16256))
}"#,
    );
    for mode in ["cache", "forge"] {
        let out = run(&p, &p, &["build", "--go-mode", mode, "--explain-misses"]);
        assert!(
            !text(&out.stderr).contains("code generation is off"),
            "{}",
            text(&out.stderr)
        );
        let out = Command::new(player(&p))
            .env("GOGC", "10")
            .env("GOMAXPROCS", "4")
            .env("GODEBUG", "cgocheck=1")
            .output()
            .unwrap();
        assert!(out.status.success(), "{mode}: {}", text(&out.stderr))
    }
}

#[test]
fn go_handle_outlives_close_and_panics_do_not_return() {
    use std::os::unix::process::ExitStatusExt;
    if !enabled() {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            "{BASE}
[modules.dsp]
lang='go'
go_mod='g/go.mod'
package='.'
iface='dsp.forge'
[modules.app]
lang='c'
sources=['main.c']
deps=['dsp']
[targets.dynamic]
kind='c-shared'
public=['dsp']"
        ),
    );
    p.put(
        "dsp.forge",
        r#"
resource Meter
fn create_meter()->Own<Meter>
fn hold(m:Borrow<Meter>)->u32
fn started()->bool
fn resume_call()->unit
fn released()->u32
fn fail()->unit
"#,
    );
    put_go(
        &p,
        "g",
        r#"package resources
import ("runtime"; "sync/atomic"; d "forge.local/hub/dsp")
var started atomic.Bool
var resume = make(chan struct{})
var drops atomic.Uint32
func CreateMeter() d.Meter {
    v:=new(uint32)
    *v=42
    return d.NewMeter(v,func(value any){
        if *value.(*uint32)!=42 || d.Live()!=1 {panic("invalid final value")}
        drops.Add(1)
    })
}
func Hold(m d.BorrowMeter) uint32 {
    started.Store(true)
    <-resume
    runtime.GC()
    return *m.Value().(*uint32)
}
func Started() bool {return started.Load()}
func ResumeCall() {close(resume)}
func Released() uint32 {return drops.Load()}
func Fail(){panic("no unwind")}"#,
    );
    p.put(
        "main.c",
        r#"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>
static void *read_value(void *arg) {
    assert(dsp_hold(*(dsp_Meter *)arg)==42);
    return NULL;
}
int main(int argc, char **argv){
    alarm(20);
    if(argc>1){dsp_fail();puts("resumed");return 0;}
    dsp_Meter h=dsp_create_meter(), loan=h;
    pthread_t t;
    assert(!pthread_create(&t,NULL,read_value,&loan));
    while(!dsp_started()) {}
    dsp_Meter_close(&h);
    assert(!h && !dsp_released());
    dsp_resume_call();
    assert(!pthread_join(t,NULL));
    assert(dsp_released()==1 && !fh1_live());
}"#,
    );
    run(&p, &p, &["run"]);
    let child = Command::new(player(&p)).arg("panic").output().unwrap();
    assert!(
        child.stdout.is_empty() && (child.status.signal() == Some(6) || text(&child.stderr).contains("SIGABRT")),
        "{child:?}"
    );
    let diagnostic = text(&child.stderr);
    assert!(
        diagnostic.contains("no unwind") && diagnostic.contains("goroutine "),
        "{diagnostic}"
    );
    run(&p, &p, &["build", "--target", "dynamic"]);
    run_shared_client(&p, "#include \"dsp.h\"\nint main(void){return dsp_released()!=0;}");
}

fn run_shared_client(p: &Project, src: &str) {
    let lib = p.dir().join("dev/dynamic/lib");
    p.put("client.c", src);
    let out = cc()
        .current_dir(&p.0)
        .arg("client.c")
        .arg("-I")
        .arg(&lib)
        .arg("-L")
        .arg(&lib)
        .arg("-ldynamic")
        .arg("-o")
        .arg("client")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(
        Command::new(p.0.join("client"))
            .env("DYLD_LIBRARY_PATH", &lib)
            .env("LD_LIBRARY_PATH", &lib)
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn go_main_calls_c_and_back_with_copied_owners() {
    if !enabled() {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            "{BASE}
[modules.leaf]
lang='go'
go_mod='leaf/go.mod'
package='.'
exports=['fn apply(x:u32)->u32']
[modules.dsp]
lang='c'
sources=['lib.c']
iface='dsp.forge'
deps=['leaf']
[modules.app]
lang='go'
go_mod='g/go.mod'
package='.'
deps=['dsp']"
        ),
    );
    p.put("dsp.forge","resource Meter\nfn create_meter()->Own<Meter>\nfn hold(m:Borrow<Meter>)->u32\nfn started()->bool\nfn resume_call()->unit\n");
    put_go(&p, "leaf", "package leaf\nfunc Apply(x uint32) uint32 {return x+1}");
    put_go(
        &p,
        "g",
        r#"package main
import ("runtime"; "sync"; d "forge.local/hub/dsp")
func main(){
    m:=d.CreateMeter()
    alias:=m
    done:=make(chan uint32)
    go func(){done<-d.Hold(m)}()
    for !d.Started(){runtime.Gosched()}
    var wg sync.WaitGroup
    for i:=0;i<32;i++ {wg.Add(1);go func(){defer wg.Done();alias.Close()}()}
    wg.Wait()
    if d.Live()!=1 {panic("early release")}
    d.ResumeCall()
    if <-done!=42 || d.Live()!=0 {panic("late release")}
}"#,
    );
    p.put(
        "lib.c",
        r#"
#include <stdatomic.h>
#include <unistd.h>
static atomic_bool started_flag, resume_flag;
static uint32_t v=41;
static void release(void *ctx){if(ctx!=&v) abort();}
static dsp_Meter create_meter(void){alarm(20);return dsp_Meter_create(&v,release);}
static bool started(void){return started_flag;}
static void resume_call(void){resume_flag=true;}
static uint32_t hold(dsp_Meter m){
    started_flag=true;
    while(!resume_flag) {}
    return leaf_apply(*(uint32_t *)dsp_Meter_context(m));
}"#,
    );
    run(&p, &p, &["run"]);
    p.put("leaf/go.mod", "module example.org/g\n\ngo 1.24\n");
    p.fail(&["build"], "duplicate or reserved module");
}

#[test]
fn rejects_cross_targets_missing_tools_and_extra_runtimes() {
    let p = edit_project("c", "sources=['p.c']");
    p.put("p.c", "static uint32_t gain(uint32_t x){return x;}");
    if cfg!(target_env = "musl") {
        p.fail(&["build"], "Hub cgo requires macOS or GNU/Linux");
        return;
    }
    let out = p.command().arg("build").env("PATH", &p.0).output().unwrap();
    assert!(
        !out.status.success() && text(&out.stderr).contains("working Go toolchain"),
        "{out:?}"
    );
    if !enabled() {
        return;
    }
    for (name, value, why) in [
        ("GOOS", "windows", "cross-target"),
        ("GOFLAGS", "-buildmode=c-archive", "single Go runtime"),
        ("CGO_LDFLAGS", "-lother", "second Go runtime"),
    ] {
        let out = p.command().arg("build").env(name, value).output().unwrap();
        assert!(!out.status.success() && text(&out.stderr).contains(why), "{out:?}");
    }
    p.put("g/extra.go", "package main\n// #cgo LDFLAGS: -lother\nimport \"C\"\n");
    p.fail(&["check"], "second Go runtime");
}

#[test]
fn go_zig_views_values_and_native_allocations() {
    if !enabled() || !has_zig() {
        return;
    }
    let p = project("go", "zig", owned::API, ownership);
    let values = r#"
record Wide { a:u64, b:u64, c:u64 }
variant Item { none=0, wide(Wide)=7, number(u32)=12 }
fn swap(x:Wide)->Wide
fn echo(x:Item)->Item
fn small(x:i8, yes:bool)->i16
fn views(s:StrView,b:BytesView,x:Slice<u32>)->usize
"#;
    p.put("api.forge", &format!("{}{values}", owned::API));
    let zig = r#"
pub fn swap(x:api.Wide) api.Wide {return .{.a=x.c,.b=x.b,.c=x.a};}
pub fn echo(x:api.Item) api.Item {return x;}
pub fn small(x:i8, yes:bool) i16 {return if(yes) x else 0;}
pub fn views(s:[]const u8, b:[]const u8, x:[]const u32) usize {
    if (s.len+b.len+x.len==0) return 0;
    return s.len+b.len+x.len+s[0]+b[0]+x[0];
}
"#;
    p.put("lib.zig", &format!("{}{zig}", owned::source("zig", false).1));
    p.put(
        "gopkg/module.go",
        &ownership("go", true).1.replace(
            "func main() {",
            r#"func main() {
    if d.Small(-128,true)!=-128 || d.Views("",nil,nil)!=0 || d.Views("a",[]byte{2},[]uint32{3})!=105 {panic("views")}
    xw:=d.Swap(d.Wide{A:1,B:2,C:3})
    if y,ok:=d.Echo(d.ItemWide(xw)).Wide(); !ok || y.A!=3 {panic("wide")}
    vec:=d.PassVec(d.NewOwnedAlignedRecordVec([]d.AlignedRecord{{Value:9}},6))
    if vec.Copy()[0].Value!=9 {panic("copy")}
    vec.Close()
    str:=d.PassText(d.NewOwnedString("héllo",10))
    if str.String()!="héllo" {panic("UTF-8")}
    str.Close()"#,
        ),
    );
    for policy in ["system", "forge", "forge-hardened"] {
        run(&p, &p, &["run", "--allocator", policy]);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn swift_ownership_deployment_targets() {
    let p = project("c", "swift", owned::API, owned::source);
    let config = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    for version in ["11.0", "14.0", "15.0"] {
        p.put(
            "forge.toml",
            &config.replace("[hub]", &format!("[hub]\nminimum_os='{version}'")),
        );
        p.ok(&["run"]);
    }
}

fn constructor_project() -> Project {
    let p = edit_project("c", "sources=['lib.c','init.c']\nheader='lib.h'");
    p.put("lib.h", "uint32_t gain(uint32_t); extern uint32_t registered;");
    p.put(
        "lib.c",
        "uint32_t registered; uint32_t gain(uint32_t x){return registered;}",
    );
    p.put(
        "init.c",
        "__attribute__((constructor)) static void init(void){registered=42;}",
    );
    p
}

#[test]
fn go_entry_keeps_native_constructor() {
    if enabled() {
        let p = constructor_project();
        assert_eq!(text(&p.ok(&["run"]).stdout), "42\n");
    }
}

#[test]
fn go_shared_keeps_native_constructor() {
    if !enabled() {
        return;
    }
    let p = constructor_project();
    let manifest = fs::read_to_string(p.0.join("forge.toml")).unwrap();
    p.put(
        "forge.toml",
        &format!(
            "{manifest}
[modules.bridge]
lang='go'
go_mod='bridge/go.mod'
package='.'
deps=['dsp']
exports=['fn read_value()->u32']
[targets.dynamic]
kind='c-shared'
public=['bridge']"
        ),
    );
    put_go(
        &p,
        "bridge",
        r#"package bridge
import "forge.local/hub/dsp"
func ReadValue() uint32 {return dsp.Gain(0)}"#,
    );
    p.ok(&["build", "--target", "dynamic"]);
    run_shared_client(
        &p,
        "#include \"bridge.h\"\nint main(void){return bridge_read_value()!=42;}",
    );
}

#[cfg(target_os = "macos")]
#[test]
fn go_entry_keeps_objc_category() {
    if !enabled() {
        return;
    }
    let p = edit_project("objc", "sources=['lib.m','extra.m']\nheader='lib.h'");
    p.put(
        "lib.h",
        r#"#import <Foundation/Foundation.h>
@interface HubSample : NSObject
@end
@interface HubSample (Extra)
+ (uint32_t)answer;
@end
uint32_t gain(uint32_t);"#,
    );
    p.put(
        "lib.m",
        "@implementation HubSample\n@end\nuint32_t gain(uint32_t x){return [HubSample answer];}",
    );
    p.put(
        "extra.m",
        "@implementation HubSample (Extra)\n+ (uint32_t)answer {return 42;}\n@end",
    );
    assert_eq!(text(&p.ok(&["run"]).stdout), "42\n");
}

#[test]
fn go_to_go_views_and_borrows() {
    if !enabled() {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            "{BASE}
[modules.dsp]
lang='go'
go_mod='provider/go.mod'
package='.'
exports=['resource Meter','fn create()->Own<Meter>','fn read(m:Borrow<Meter>,x:Slice<u32>)->u32']
[modules.app]
lang='go'
go_mod='app/go.mod'
package='.'
deps=['dsp']"
        ),
    );
    put_go(
        &p,
        "provider",
        r#"package provider
import "forge.local/hub/dsp"
func Create() dsp.Meter {return dsp.NewMeter(uint32(40), nil)}
func Read(m dsp.BorrowMeter, x dsp.View[uint32]) uint32 {
    return m.Value().(uint32) + x.At(0)
}"#,
    );
    put_go(
        &p,
        "app",
        r#"package main
import (
    "example.org/provider"
    "forge.local/hub/dsp"
)
func main(){
    m := provider.Create()
    if dsp.Read(m, []uint32{2})!=42 {panic("owner")}
    dsp.WithMeter(m, func(b dsp.BorrowMeter){
        if dsp.Read(b, []uint32{2})!=42 {panic("forwarded borrow")}
        m.Close()
        if provider.Read(b,dsp.NewView([]uint32{2}))!=42 {panic("read")}
        if dsp.Live()!=1 {panic("early release")}
    })
    if dsp.Live()!=0 {panic("late release")}
}"#,
    );
    p.ok(&["run"]);
}

#[test]
fn go_reexports_types_from_indirect_dependencies() {
    if !enabled() {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            "{BASE}
[modules.dsp]
lang='c'
sources=['dsp.c']
exports=['enum Color {{ red=0, blue=1 }}','variant Item {{ none=0, number(u32)=1 }}','fn echo(x:Item)->Item']
[modules.mid]
lang='c'
sources=['mid.c']
deps=['dsp']
exports=['fn choose(x:dsp.Item,c:dsp.Color)->dsp.Item']
[modules.app]
lang='go'
go_mod='app/go.mod'
package='.'
deps=['mid']"
        ),
    );
    p.put("dsp.c", "static dsp_Item echo(dsp_Item x){return x;}");
    p.put(
        "mid.c",
        "static dsp_Item choose(dsp_Item x, dsp_Color c){if(c!=dsp_Color_red)abort();return dsp_echo(x);}",
    );
    put_go(
        &p,
        "app",
        r#"package main
import "forge.local/hub/mid"
func main() {
    y := mid.Choose(mid.DspItemNumber(42), mid.DspColorRed)
    if n,ok:=y.Number(); !ok || n!=42 {panic("variant")}
    if !mid.Choose(mid.DspItemNone(),mid.DspColorRed).IsNone() {panic("empty")}
    if mid.DspColorBlue.Domain()!="demo/1/dsp" {panic("enum")}
}"#,
    );
    p.ok(&["run"]);
}

#[test]
fn rejected_go_calls_preserve_all_owners() {
    if !enabled() {
        return;
    }
    let p = Project::new();
    p.put(
        "forge.toml",
        &format!(
            "{BASE}
[modules.dsp]
lang='c'
sources=['dsp.c']
exports=['resource Meter','fn pair(a:OwnedBytes,b:OwnedBytes)->unit','fn mixed(a:OwnedBytes,m:Borrow<Meter>)->unit']
[modules.app]
lang='go'
go_mod='app/go.mod'
package='.'
deps=['dsp']"
        ),
    );
    p.put(
        "dsp.c",
        "static void pair(OwnedBytes *a,OwnedBytes *b){abort();}
static void mixed(OwnedBytes *a,dsp_Meter m){abort();}",
    );
    put_go(
        &p,
        "app",
        r#"package main
import "forge.local/hub/dsp"
func reject(f func()) {
    defer func(){if recover()==nil {panic("accepted invalid call")}}()
    f()
}
func main() {
    b := dsp.NewOwnedBytes([]byte{42}, 4)
    reject(func(){dsp.Pair(b,b)})
    reject(func(){dsp.Mixed(b,dsp.Meter{})})
    if dsp.Live()!=1 || b.Copy()[0]!=42 {panic("lost owner")}
    b.Close()
    if dsp.Live()!=0 {panic("leak")}
}"#,
    );
    p.ok(&["run"]);
}

#[test]
fn lone_go_archive_gets_all_cores_with_eight_job_slots() {
    if !enabled() {
        return;
    }
    let p = project("c", "go", API, source);
    p.script(
        "go",
        r#"
if [ "$1" = build ]; then
    printf '%s\n' "$@" > "$GO_ARGS"
fi
PATH=${PATH#*:} exec go "$@"
"#,
    );
    let log = p.0.join("go-args");
    let out = p
        .command()
        .env("PATH", format!("{}:{}", p.0.display(), std::env::var("PATH").unwrap()))
        .env("GO_ARGS", &log)
        .args(["run", "-j8"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    let args = fs::read_to_string(log).unwrap();
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let budget = format!("-p={cores}");
    assert!(args.lines().any(|arg| arg == budget), "{args}");
}
