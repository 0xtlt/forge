//! Objective-C and Objective-C++ through `forge cc` and `forge c++`, against
//! Apple's Clang, Foundation and Objective-C runtime.
#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use object::macho;
use object::read::macho::{MachHeader as _, Section as _, Segment as _};

const FORGE: &str = env!("CARGO_BIN_EXE_forge");
static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

const CLASSES: &str = include_str!("objc/classes.m");
const BLOCKS: &str = include_str!("objc/blocks.m");
const EXCEPTIONS: &str = include_str!("objc/exceptions.m");
const RUNTIME: &str = include_str!("objc/runtime.m");
const MANUAL: &str = include_str!("objc/manual.m");
const HANDOFF: &str = include_str!("objc/handoff.m");
const MIXED: &str = include_str!("objc/mixed.mm");

struct Fixture {
    dir: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// What a command said.
struct Said {
    out: Output,
    text: String,
}

impl Said {
    fn ok(&self) -> &Said {
        assert!(self.out.status.success(), "{}", self.text);
        self
    }

    /// Forge compiled `source`, and said nothing of another compiler.
    fn by_forge(&self, source: &str) -> &Said {
        assert!(self.ok().text.contains(&format!("{source}: compiled by Forge in ")), "{}", self.text);
        assert!(!self.text.contains("fallback") && !self.text.contains("by the C"), "{}", self.text);
        self
    }

    fn says(&self, what: &str) -> &Said {
        assert!(self.ok().text.contains(what), "{what}: {}", self.text);
        self
    }
}

impl Fixture {
    fn new(name: &str) -> Option<Fixture> {
        // (Forge reads the LLVM IR of Clang 15 and newer, which Apple ships
        // since Xcode 14.3.)
        let sdk = Command::new("/usr/bin/xcrun").args(["--sdk", "macosx", "--show-sdk-path"]).output();
        if !sdk.is_ok_and(|o| o.status.success()) {
            eprintln!("no macOS SDK: skipped");
            return None;
        }
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("forge-objc-{}-{id}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for d in ["home", "tmp", "src"] {
            fs::create_dir_all(dir.join(d)).unwrap();
        }
        Some(Fixture { dir: dir.canonicalize().unwrap() })
    }

    fn src(&self, name: &str) -> PathBuf {
        self.dir.join("src").join(name)
    }

    fn write(&self, files: &[(&str, &str)]) -> &Fixture {
        for (name, text) in files {
            fs::create_dir_all(self.src(name).parent().unwrap()).unwrap();
            fs::write(self.src(name), text).unwrap();
        }
        self
    }

    fn command(&self, program: impl AsRef<Path>) -> Command {
        let mut cmd = Command::new(program.as_ref());
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy().into_owned();
            let of_compilers =
                ["FORGE_", "__FORGE_", "CARGO_", "CC", "CXX", "CFLAGS", "LDFLAGS", "MAKE", "SDKROOT", "CPATH", "CPLUS_", "OBJC", "MACOSX_"];
            if of_compilers.iter().any(|p| text.starts_with(p)) {
                cmd.env_remove(name);
            }
        }
        cmd.current_dir(self.dir.join("src"))
            .env("PATH", "/usr/bin:/bin")
            .env("FORGE_HOME", self.dir.join("home"))
            .env("TMPDIR", self.dir.join("tmp"))
            .env("CC", "/usr/bin/clang")
            .env("CXX", "/usr/bin/clang++");
        cmd
    }

    /// `forge cc` or `forge c++`, which must not leave a file behind.
    fn forge(&self, command: &str, args: &[&str]) -> Said {
        self.forge_with(&[], command, args)
    }

    fn forge_with(&self, envs: &[(&str, &Path)], command: &str, args: &[&str]) -> Said {
        // Sources written just now are not stored where times are coarse.
        std::thread::sleep(Duration::from_millis(60));
        let out = self.command(FORGE).arg(command).arg("--forge-explain").args(args).envs(envs.iter().copied()).output().unwrap();
        let left: Vec<_> = fs::read_dir(self.dir.join("tmp")).unwrap().map(|e| e.unwrap().path()).collect();
        assert!(left.is_empty(), "{left:?}");
        Said { text: String::from_utf8_lossy(&out.stderr).into_owned(), out }
    }

    fn tool(&self, program: &str, args: &[&str]) -> String {
        let out = self.command(program).args(args).output().unwrap();
        assert!(out.status.success(), "{program} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    /// What a program prints, and its status.
    fn run(&self, program: &str) -> (String, Option<i32>) {
        let out = self.command(self.src(program)).output().unwrap();
        (String::from_utf8_lossy(&out.stdout).into_owned(), out.status.code())
    }

    /// Compiles `source` with Clang and with Forge, as `<name>.ref.o` and
    /// `<name>.o`: both programs must do the same, which is returned.
    fn as_clang(&self, name: &str, source: &str, flags: &[&str]) -> (String, Option<i32>) {
        let (command, clang) = if source.ends_with(".mm") { ("c++", "/usr/bin/clang++") } else { ("cc", "/usr/bin/clang") };
        let (theirs, ours) = (format!("{name}.ref"), name.to_string());
        let (theirs_o, ours_o) = (format!("{name}.ref.o"), format!("{name}.o"));
        self.tool(clang, &[flags, &["-c", source, "-o", &theirs_o]].concat());
        self.forge(command, &[flags, &["-c", source, "-o", &ours_o]].concat()).by_forge(source);
        let target: &[&str] = if flags.contains(&"x86_64") { &["-arch", "x86_64"] } else { &[] };
        for (object, program) in [(&theirs_o, &theirs), (&ours_o, &ours)] {
            self.tool(clang, &[target, &[object, "-framework", "Foundation", "-o", program]].concat());
        }
        if flags.contains(&"x86_64") && cfg!(target_arch = "aarch64") && !rosetta() {
            return (String::new(), None);
        }
        let expected = self.run(&theirs);
        assert_eq!(self.run(&ours), expected, "{source} {flags:?}");
        expected
    }

    /// What `leaks` says of a program at its end.
    fn assert_no_leaks(&self, program: &str) {
        if std::env::var_os("CI").is_some() {
            // Headless macOS CI runners can hang in `/usr/bin/leaks --atExit`.
            return;
        }
        let out = self.command("/usr/bin/leaks").args(["--atExit", "--", &format!("./{program}")]).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        if !text.contains(" leaks for ") {
            // (It needs to be allowed to look at the program.)
            eprintln!("`leaks` does not work here: {}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        assert!(text.contains(" 0 leaks for 0 total leaked bytes"), "{program}: {text}");
    }

    /// The names of the symbols a file defines, without their `_`.
    fn symbols(&self, file: &str) -> Vec<String> {
        let text = self.tool("/usr/bin/nm", &["-U", file]);
        text.lines().filter_map(|l| l.split(' ').next_back()?.strip_prefix('_')).map(str::to_string).collect()
    }

    /// The instructions of a function of a program.
    fn code(&self, program: &str, function: &str) -> String {
        let text = self.tool("/usr/bin/objdump", &["-d", program]);
        let start = format!("<_{function}>:");
        let body = text.split_once(&start).unwrap_or_else(|| panic!("no {start} in\n{text}")).1;
        body.split("\n\n").next().unwrap().to_string()
    }
}

/// Whether programs for x86-64 run here.
fn rosetta() -> bool {
    Command::new("/usr/bin/arch").args(["-x86_64", "/usr/bin/true"]).output().is_ok_and(|o| o.status.success())
}

/// The sections of an object or a program that the Objective-C runtime reads:
/// segment, name, size, alignment and flags.
fn metadata(file: &Path) -> Vec<(String, String, u64, u32, u32)> {
    let bytes = fs::read(file).unwrap();
    let header = macho::MachHeader64::<object::Endianness>::parse(&*bytes, 0).unwrap();
    let endian = header.endian().unwrap();
    let mut commands = header.load_commands(endian, &*bytes, 0).unwrap();
    let mut found = Vec::new();
    while let Some(command) = commands.next().unwrap() {
        let Some((segment, data)) = command.segment_64().unwrap() else { continue };
        for s in segment.sections(endian, data).unwrap() {
            let name = String::from_utf8_lossy(s.name()).into_owned();
            let segment = String::from_utf8_lossy(s.segment_name()).into_owned();
            if name.starts_with("__objc_") || name == "__cfstring" {
                // (Clang aligns the eight bytes of this one to 1.)
                let align = if name == "__objc_imageinfo" { 0 } else { s.align(endian) };
                found.push((segment, name, s.size(endian), align, s.flags(endian)));
            }
        }
    }
    found.sort();
    found
}

const ARC: [&str; 2] = ["-O2", "-fobjc-arc"];

#[test]
fn classes_are_those_of_clang_and_nothing_leaks() {
    let Some(f) = Fixture::new("classes") else { return };
    f.write(&[("classes.m", CLASSES), ("runtime.m", RUNTIME), ("manual.m", MANUAL)]);
    let (said, status) = f.as_clang("classes", "classes.m", &ARC);
    assert!(said.contains("class Square super Base") && said.ends_with("live 0 deallocs 5\n") && status == Some(0), "{said}");
    let (said, _) = f.as_clang("runtime", "runtime.m", &ARC);
    assert!(said.contains("weak 1\nolléh global é 漢\n"), "{said}");
    let (said, _) = f.as_clang("manual", "manual.m", &["-O2", "-fno-objc-arc"]);
    assert!(said.ends_with("live 0\n"), "{said}");
    for program in ["classes", "runtime", "manual"] {
        f.assert_no_leaks(program);
        // The same metadata, section by section, in the object and in the
        // program, where the linker joins the equal names.
        assert_eq!(metadata(&f.src(&format!("{program}.o"))), metadata(&f.src(&format!("{program}.ref.o"))), "{program}.o");
        assert_eq!(metadata(&f.src(program)), metadata(&f.src(&format!("{program}.ref"))), "{program}");
    }
    assert!(metadata(&f.src("classes")).iter().any(|s| s.1 == "__objc_classlist" && s.2 == 16));
}

#[test]
fn blocks_keep_what_they_capture() {
    let Some(f) = Fixture::new("blocks") else { return };
    f.write(&[("blocks.m", BLOCKS)]);
    for (name, flags) in [("o2", &ARC[..]), ("os", &["-Os", "-fobjc-arc", "-fblocks"]), ("o3", &["-O3", "-fobjc-arc", "-g"])] {
        let (said, status) = f.as_clang(name, "blocks.m", flags);
        assert!(said.starts_with("95 0,1,2,3,4,5,6,7,8,9,\n42\n4950\n") && status == Some(0), "{said}");
        f.assert_no_leaks(name);
    }
}

#[test]
fn exceptions_of_objective_c_and_cxx_find_their_handlers() {
    let Some(f) = Fixture::new("exceptions") else { return };
    f.write(&[("exceptions.m", EXCEPTIONS), ("mixed.mm", MIXED)]);
    let (said, _) = f.as_clang("exceptions", "exceptions.m", &ARC);
    assert!(said.contains("my r2\nfinally 2\nr 2\n") && said.contains("inner finally\nouter any\n9\n"), "{said}");
    assert!(f.tool("/usr/bin/nm", &["-u", "exceptions.o"]).contains("___objc_personality_v0"));
    let (said, _) = f.as_clang("cleanups", "exceptions.m", &["-O2", "-fobjc-arc", "-fobjc-arc-exceptions"]);
    assert!(said.ends_with("dead 9\n"), "{said}");
    let (said, _) = f.as_clang("mixed", "mixed.mm", &["-O2", "-fobjc-arc", "-std=c++17"]);
    assert!(said.contains("std cpp\nf 1\nns objc\nf 2\nint 42\nf 3\nany\nf 4\n") && said.contains("@ns objc\n@fin\ng 2\n"), "{said}");
    f.assert_no_leaks("mixed");
}

/// The runtime returns an object without the autorelease pool only if it finds
/// the two calls next to each other, which each of these does in its own way.
#[test]
fn returned_objects_do_not_wait_for_the_pool() {
    let Some(f) = Fixture::new("handoff") else { return };
    f.write(&[("handoff.m", HANDOFF)]);
    let (old, new) = ("-mmacosx-version-min=12.0", "-mmacosx-version-min=14.0");
    for (name, flags) in [
        ("new", &[new][..]),
        ("old", &[old]),
        ("cleanups", &[new, "-fobjc-arc-exceptions"]),
        ("intel", &["-arch", "x86_64"]),
        ("intel-cleanups", &["-arch", "x86_64", "-fobjc-arc-exceptions"]),
    ] {
        let (said, status) = f.as_clang(name, "handoff.m", &[&ARC[..], flags].concat());
        assert!(status.is_none() || said.contains("alive 0 most 2\n"), "{name}: {said}");
        let text = f.tool("/usr/bin/objdump", &["-dr", "--no-show-raw-insn", &format!("{name}.o")]);
        // Instructions, each followed by the symbol it names.
        let code: Vec<&str> = text.lines().filter(|l| l.contains('\t')).collect();
        let mut seen = 0;
        for (i, line) in code.iter().enumerate() {
            if !line.contains("_RELOC_BRANCH") || !line.contains("utoreleasedReturnValue") {
                continue;
            }
            seen += 1;
            let call = code[..i].iter().rposition(|l| l.contains("_RELOC_BRANCH")).unwrap_or_else(|| panic!("{name}: {line}"));
            let between = &code[call + 1..i - 1];
            let expected = if name.starts_with("intel") {
                Some("movq\t%rax, %rdi")
            } else {
                (!line.contains("_objc_claimAutoreleased")).then_some("mov\tx29, x29")
            };
            let found: Vec<&str> = between.iter().map(|l| l.split_once('\t').unwrap().1).collect();
            assert_eq!(found, Vec::from_iter(expected), "{name}: {}", code[call - 1..=i].join("\n"));
        }
        assert!(seen >= 5, "{name}: {text}");
    }
}

const CLAIM: &str = "#import <Foundation/Foundation.h>
id objc_autoreleaseReturnValue(id);
id objc_unsafeClaimAutoreleasedReturnValue(id);
int phase = 0;
@interface Probe : NSObject
@end
@implementation Probe
- (void)dealloc { printf(\"dealloc %d\\n\", phase); phase += 10; [super dealloc]; }
@end
__attribute__((noinline)) id make(void) { return objc_autoreleaseReturnValue([Probe new]); }
__attribute__((noinline)) void writes(void) { id o = make(); phase = 1; objc_unsafeClaimAutoreleasedReturnValue(o); }
__attribute__((noinline)) int reads(void) { id o = make(); int p = phase; objc_unsafeClaimAutoreleasedReturnValue(o); return p; }
__attribute__((noinline)) int fences(int *p) { id o = make(); *p = 5; __sync_synchronize(); objc_unsafeClaimAutoreleasedReturnValue(o); return *p; }
int main(void) {
  @autoreleasepool { writes(); }
  @autoreleasepool { printf(\"read %d\\n\", reads()); }
  @autoreleasepool { printf(\"fence %d\\n\", fences(&phase)); }
  return 0;
}
";

/// `objc_unsafeClaimAutoreleasedReturnValue` can run `-dealloc`: what a program
/// wrote before this call was written, and what it read was read.
#[test]
fn dealloc_sees_the_memory_of_the_call_that_takes_the_object() {
    let Some(f) = Fixture::new("claim") else { return };
    f.write(&[("claim.m", CLAIM)]);
    for (name, flags) in [("arm", &["-arch", "arm64"][..]), ("intel", &["-arch", "x86_64"])] {
        if name == "arm" && cfg!(target_arch = "x86_64") {
            continue;
        }
        let (said, status) = f.as_clang(name, "claim.m", &[&["-O2", "-fno-objc-arc"], flags].concat());
        assert!(status.is_none() || said == "dealloc 1\nread 11\ndealloc 11\nfence 5\ndealloc 5\n", "{name}: {said}");
    }
}

const COUNTER_H: &str = "#import <Foundation/Foundation.h>
@interface Counter : NSObject
@property (nonatomic) int value;
@property (nonatomic, copy) NSString *name;
- (instancetype)initWithName:(NSString *)name;
- (int)step:(int)by;
@end
@interface NSString (Shout)
- (NSString *)shout;
@end
#ifdef __cplusplus
extern \"C\" {
#endif
int mix_add(int a, int b);
int c_scale(int a);
Counter *make_counter(NSString *name);
int dead_count(void);
#ifdef __cplusplus
}
#endif
";

const COUNTER_M: &str = "#import \"counter.h\"
static int dead;
@implementation Counter { int _steps; }
- (instancetype)initWithName:(NSString *)name { if ((self = [super init])) { _name = [name copy]; } return self; }
- (int)step:(int)by { _steps++; return self.value = mix_add(self.value, c_scale(by)) + _steps; }
- (void)dealloc { dead++; }
@end
@implementation NSString (Shout)
- (NSString *)shout { return [[self uppercaseString] stringByAppendingString:@\"!\"]; }
@end
Counter *make_counter(NSString *name) { return [[Counter alloc] initWithName:name]; }
int mix_add(int a, int b) { return a * 3 + b; }
int dead_count(void) { return dead; }
";

const COUNTER_MAIN: &str = "#import \"counter.h\"
@interface Sub : Counter
@end
@implementation Sub
- (int)step:(int)by { return [super step:by + 1]; }
@end
__attribute__((noinline)) int hot(int n) { int t = 0; for (int i = 0; i < n; i++) t += mix_add(i, c_scale(t)); return t; }
int main(void) {
  @autoreleasepool {
    Counter *c = make_counter(@\"one\");
    int t = hot(9);
    for (int i = 0; i < 5; i++) t += [c step:i];
    Sub *s = [[Sub alloc] initWithName:@\"two\"];
    for (int i = 0; i < 5; i++) t += [s step:mix_add(i, 1)];
    @try { if (t) @throw [NSException exceptionWithName:@\"E\" reason:[c.name shout] userInfo:nil]; }
    @catch (NSException *e) { printf(\"%s %s\\n\", e.name.UTF8String, e.reason.UTF8String); }
    @finally { printf(\"t=%d\\n\", t); }
    printf(\"%d\\n\", NSClassFromString(@\"Sub\") == [s class]);
  }
  printf(\"dead=%d\\n\", dead_count());
  return 0;
}
";

const SCALE_C: &str = "int c_scale(int a) { return a * 5 - 2; }\n";

/// Objective-C, Objective-C++ and C in one whole program, without rustc.
#[test]
fn files_are_optimized_as_one_program() {
    let Some(f) = Fixture::new("lto") else { return };
    f.write(&[("counter.h", COUNTER_H), ("a.m", COUNTER_M), ("b.m", COUNTER_MAIN), ("b.mm", COUNTER_MAIN), ("c.c", SCALE_C)]);
    for (command, clang, main, hot) in [("cc", "/usr/bin/clang", "b.m", "hot"), ("c++", "/usr/bin/clang++", "b.mm", "_Z3hoti")] {
        let args = ["-O2", "-fobjc-arc", "a.m", main, "c.o", "-framework", "Foundation"];
        f.tool("/usr/bin/clang", &["-O2", "-c", "c.c"]);
        f.tool(clang, &[&args[..], &["-o", "reference"]].concat());
        let expected = f.run("reference");
        assert!(expected.0.starts_with("E ONE!\n") && expected.0.ends_with("1\ndead=2\n"), "{expected:?}");
        // Without `-flto`, the calls are there.
        f.forge(command, &[&args[..], &["-o", "plain"]].concat()).by_forge("a.m").by_forge(main);
        assert!(f.code("plain", hot).contains("mix_add") && f.run("plain") == expected);

        f.forge("cc", &["-O2", "-flto", "-c", "c.c"]).ok();
        f.forge(command, &[&["-flto"], &args[..], &["-o", "app"]].concat()).says("link-time optimization: 3 objects as one, ");
        assert_eq!(f.run("app"), expected);
        assert!(!f.code("app", hot).contains("\tbl"), "{}", f.code("app", hot));
        let symbols = f.symbols("app");
        for gone in ["mix_add", "c_scale", "make_counter"] {
            assert!(!symbols.iter().any(|s| s == gone), "{gone}: {symbols:?}");
        }
        // Classes, categories, selectors: everything the runtime finds by its
        // section, though no code names it.
        assert_eq!(metadata(&f.src("app")), metadata(&f.src("reference")));
        f.assert_no_leaks("app");
    }
}

const SHAPE_H: &str = "#import <Foundation/Foundation.h>
@protocol Named <NSObject>
@property (nonatomic, readonly) NSString *name;
@end
@protocol Shape <Named>
- (int)area:(int)scale;
+ (int)sides;
@optional
- (void)draw;
@end
@interface Square : NSObject <Shape>
@end
@interface Unfit : NSObject
@end
Protocol *shape_of_square(void);
int area_of(id<Shape> shape);
int caught(void (^block)(void));
";

const SQUARE_M: &str = "#import \"shape.h\"
@implementation Square
- (NSString *)name { return @\"square\"; }
- (int)area:(int)scale { return 4 * scale; }
+ (int)sides { return 4; }
@end
Protocol *shape_of_square(void) { return @protocol(Shape); }
int area_of(id<Shape> shape) { return [shape conformsToProtocol:@protocol(Shape)] ? [shape area:3] : -1; }
int caught(void (^block)(void)) { @try { block(); } @catch (Unfit *e) { return 1; } @catch (id e) { return 2; } return 0; }
";

const SHAPE_MAIN: &str = "#import \"shape.h\"
#import <objc/runtime.h>
@interface Circle : NSObject <Shape>
@end
@implementation Circle
- (NSString *)name { return @\"circle\"; }
- (int)area:(int)scale { return 3 * scale; }
+ (int)sides { return 0; }
- (void)draw {}
@end
@implementation Unfit
@end
int main(void) {
  @autoreleasepool {
    for (id o in @[[Square new], [Circle new], @\"no shape\"]) {
      BOOL is = [o conformsToProtocol:@protocol(Shape)];
      printf(\"%d %d %d %d\", is, [o conformsToProtocol:@protocol(Named)], [o conformsToProtocol:@protocol(NSCopying)], area_of(o));
      printf(\" %s %d\\n\", is ? [o name].UTF8String : \"-\", [o respondsToSelector:@selector(draw)]);
    }
    Protocol *here = @protocol(Shape), *there = shape_of_square();
    printf(\"same %d %d\\n\", here == there, NSProtocolFromString(@\"Shape\") == there);
    printf(\"inherits %d\\n\", protocol_conformsToProtocol(there, @protocol(Named)));
    struct objc_method_description area = protocol_getMethodDescription(there, @selector(area:), YES, YES);
    struct objc_method_description draw = protocol_getMethodDescription(there, @selector(draw), NO, YES);
    printf(\"%s %s %s\\n\", sel_getName(area.name), area.types, sel_getName(draw.name));
    printf(\"%d\\n\", class_conformsToProtocol([Square class], here) && class_conformsToProtocol([Circle class], there));
    @try { @throw [Unfit new]; } @catch (Unfit *e) { printf(\"unfit\\n\"); }
    printf(\"%d %d %d\\n\", caught(^{ @throw [Unfit new]; }), caught(^{ @throw @\"other\"; }), caught(^{}));
  }
  return 0;
}
";

/// Each file that names a protocol has a copy of it, of which a program keeps
/// one: that of both classes, and the one the runtime registers.
#[test]
fn a_protocol_of_two_files_is_one_protocol_after_the_merge() {
    let Some(f) = Fixture::new("protocol") else { return };
    f.write(&[("shape.h", SHAPE_H), ("square.m", SQUARE_M), ("main.m", SHAPE_MAIN)]);
    for (name, arch) in [("native", &[][..]), ("intel", &["-arch", "x86_64"])] {
        let args = [&["-O2", "-fobjc-arc"], arch, &["square.m", "main.m", "-framework", "Foundation", "-o"]].concat();
        let (theirs, ours) = (format!("{name}.ref"), format!("{name}.lto"));
        f.tool("/usr/bin/clang", &[&args[..], &[&theirs]].concat());
        f.forge("cc", &[&["-flto"], &args[..], &[&ours]].concat()).says("link-time optimization: 2 objects as one, ");
        assert_eq!(metadata(&f.src(&ours)), metadata(&f.src(&theirs)), "{name}");
        if name == "intel" && cfg!(target_arch = "aarch64") && !rosetta() {
            continue;
        }
        let expected = f.run(&theirs);
        assert!(expected.0.starts_with("1 1 0 12 square 0\n1 1 0 9 circle 1\n0 0 1 -1 - 0\nsame 1 1\ninherits 1\narea: i20@0:8i16 draw\n1\nunfit\n1 2 0\n"), "{expected:?}");
        assert_eq!(f.run(&ours), expected, "{name}");
        f.assert_no_leaks(&ours);
    }
}

#[test]
fn a_stored_object_is_used_until_something_it_read_changes() {
    let Some(f) = Fixture::new("store") else { return };
    let item = |n: i32| format!("#import <Foundation/Foundation.h>\n#import \"deeper/more.h\"\nstatic inline int n(void) {{ return {n}; }}\n");
    f.write(&[
        ("item.h", &item(1)),
        ("deeper/more.h", "#define MORE 10\n"),
        ("use.m", "#import \"item.h\"\nint use(void) { @autoreleasepool { return (int)[[NSString stringWithFormat:@\"%d\", n() * MORE] intValue]; } }\n"),
        ("main.m", "int use(void);\nint main(void) { return use(); }\n"),
    ]);
    let args = ["-O2", "-fobjc-arc", "-c", "use.m", "-o", "use.o"];
    let hit = "use.m: object from the cache";
    f.forge("cc", &args).by_forge("use.m");
    let object = fs::read(f.src("use.o")).unwrap();
    fs::remove_file(f.src("use.o")).unwrap();
    f.forge("cc", &args).says(hit);
    assert_eq!(fs::read(f.src("use.o")).unwrap(), object);
    let result = || {
        f.tool("/usr/bin/clang", &["main.m", "use.o", "-framework", "Foundation", "-o", "app"]);
        f.run("app").1
    };
    assert_eq!(result(), Some(10));
    // A header, and one that a header imports.
    f.write(&[("item.h", &item(2))]);
    f.forge("cc", &args).by_forge("use.m");
    assert_eq!(result(), Some(20));
    f.write(&[("deeper/more.h", "#define MORE 11\n")]);
    f.forge("cc", &args).by_forge("use.m");
    assert_eq!(result(), Some(22));
    f.forge("cc", &args).says(hit);
    // Each option that changes the program.
    let other = |more: &[&str]| f.forge("cc", &[&["-O2", "-c", "use.m", "-o", "other.o"], more].concat());
    for flags in [&["-fno-objc-arc"][..], &["-fobjc-arc", "-fobjc-arc-exceptions"], &["-fobjc-arc", "-mmacosx-version-min=12.0"], &["-fobjc-arc", "-fobjc-runtime=macosx-14.0"], &["-fobjc-arc", "-F", "deeper"]] {
        other(flags).by_forge("use.m");
        other(flags).says(hit);
    }
    // The language is one of them.
    f.forge("cc", &["-O2", "-fobjc-arc", "-x", "objective-c++", "-c", "use.m", "-o", "other.o"]).by_forge("use.m");
    assert!(f.symbols("other.o").iter().any(|s| s == "_Z3usev"));
    f.write(&[("item.h", &item(1)), ("deeper/more.h", "#define MORE 10\n")]);
    f.forge("cc", &args).says(hit);
    assert_eq!(result(), Some(10));
}

/// Objective-C++ looks for headers where C++ does (`CPLUS_INCLUDE_PATH`), and
/// before `-idirafter`.
#[test]
fn a_header_that_appears_in_front_of_another_is_used() {
    let Some(f) = Fixture::new("appears") else { return };
    f.write(&[
        ("b/v.h", "#define V 1\n"),
        ("a/other.h", ""),
        ("x.mm", "#import <v.h>\nint main(void) { return V; }\n"),
    ]);
    let a = f.src("a");
    let build = || {
        let said = f.forge_with(&[("CPLUS_INCLUDE_PATH", &a)], "c++", &["-O2", "-idirafter", "b", "-c", "x.mm", "-o", "x.o"]);
        f.tool("/usr/bin/clang++", &["x.o", "-o", "x"]);
        (said, f.run("x").1)
    };
    let (said, v) = build();
    assert_eq!((said.by_forge("x.mm").out.status.code(), v), (Some(0), Some(1)));
    let (said, v) = build();
    assert_eq!((said.says("x.mm: object from the cache").out.status.code(), v), (Some(0), Some(1)));
    f.write(&[("a/v.h", "#define V 2\n")]);
    let (said, v) = build();
    assert_eq!(v, Some(2), "{}", said.text);
    said.by_forge("x.mm");
}

/// A framework of the project: its headers are found by `-F`, and one it has
/// inside by the framework that has it.
#[test]
fn headers_of_frameworks_are_part_of_the_key() {
    let Some(f) = Fixture::new("frameworks") else { return };
    f.write(&[
        ("dir/Outer.framework/Headers/Outer.h", "#import <Inner/Inner.h>\n#define OUTER 3\n"),
        ("dir/Outer.framework/Frameworks/Inner.framework/Headers/Inner.h", "#define INNER 4\n"),
        ("use.m", "#import <Outer/Outer.h>\n#import <Foundation/Foundation.h>\nint main(void) { return INNER * 10 + OUTER; }\n"),
    ]);
    for option in ["-F", "-iframework"] {
        let args = ["-O2", option, "dir", "use.m", "-framework", "Foundation", "-o", "app"];
        f.write(&[("dir/Outer.framework/Frameworks/Inner.framework/Headers/Inner.h", "#define INNER 4\n")]);
        f.forge("cc", &args).by_forge("use.m");
        assert_eq!(f.run("app").1, Some(43));
        f.forge("cc", &args).says("use.m: object from the cache");
        f.write(&[("dir/Outer.framework/Frameworks/Inner.framework/Headers/Inner.h", "#define INNER 5\n")]);
        f.forge("cc", &args).by_forge("use.m");
        assert_eq!(f.run("app").1, Some(53), "{option}");
    }
}

#[test]
fn what_forge_does_not_do_is_the_compiler_s() {
    let Some(f) = Fixture::new("fallback") else { return };
    f.write(&[
        ("main.m", "#import <Foundation/Foundation.h>\nint main(void) { @autoreleasepool { return (int)[@\"four\" length]; } }\n"),
        ("asm.m", "#import <Foundation/Foundation.h>\nint main(void) { int x; __asm__(\".long 0xd503201f\\n\\tmov %w0, #4\" : \"=r\"(x)); return x + (int)[@\"\" length]; }\n"),
        ("wrong.m", "#import <Foundation/Foundation.h>\nint main(void) { return [Missing new] == nil; }\n"),
    ]);
    let build = |source: &str, more: &[&str]| f.forge("cc", &[&["-O2", "-fobjc-arc", source, "-framework", "Foundation", "-o", "app"], more].concat());
    build("main.m", &[]).by_forge("main.m");
    assert_eq!(f.run("app").1, Some(4));
    // An explicit -O0 without debug info or LTO produces a plain object.
    build("main.m", &["-O0"]).by_forge("main.m").says(", 0 of them the IR payload)");
    assert_eq!(f.run("app").1, Some(4));
    // Modules, disabled Forge, and debug builds still go to Clang.
    for (more, why) in [(&["-fmodules", "-fmodules-cache-path=modules"][..], "`-fmodules`"), (&["--forge-mode=off"], ""), (&["-O0", "-g"], "not for Forge: no -O1")] {
        let said = build("main.m", more);
        assert!(said.says(why).text.is_empty() || !said.text.contains("compiled by Forge"), "{}", said.text);
        assert_eq!(f.run("app").1, Some(4), "{more:?}");
    }
    if cfg!(target_arch = "aarch64") {
        build("asm.m", &[]).says("asm.m: fallback (unsupported: inline-asm").says("asm.m: compiled by the C compiler");
        assert_eq!(f.run("app").1, Some(4));
    }
    // Errors are the compiler's own.
    let said = build("wrong.m", &[]);
    assert!(!said.out.status.success() && said.text.contains("wrong.m:2:26: error:"), "{}", said.text);
    // Another runtime has other metadata. (Clang itself fails for most of them
    // on macOS, and would leave a report.)
    f.write(&[("root.m", ROOT), ("root.mm", ROOT)]);
    fn args<'a>(source: &'a str, option: &'a str, object: &'a str) -> [&'a str; 7] {
        ["-O2", "-fno-crash-diagnostics", option, "-c", source, "-o", object]
    }
    for (command, source, clang) in [("cc", "root.m", "/usr/bin/clang"), ("c++", "root.mm", "/usr/bin/clang++")] {
        for runtime in ["gnustep-2.0", "gnustep-1.9", "gcc", "objfw", "macosx-fragile"] {
            let option = format!("-fobjc-runtime={runtime}");
            let said = f.forge(command, &args(source, &option, "other.o"));
            assert!(said.text.contains(&format!("{source}: fallback (Objective-C for another runtime than Apple's: {option})")), "{}", said.text);
            assert!(!said.text.contains("compiled by Forge"), "{}", said.text);
            let theirs = f.command(clang).args(args(source, &option, "other.ref.o")).output().unwrap();
            assert_eq!(said.out.status.success(), theirs.status.success(), "{source} {option}");
            let take = |object| fs::read(f.src(object)).inspect(|_| fs::remove_file(f.src(object)).unwrap()).ok();
            assert!(take("other.o") == take("other.ref.o"), "{source} {option}");
        }
        f.forge(command, &args(source, "-fobjc-runtime=macosx-14.0", "root.o")).by_forge(source);
    }
}

/// A class without Foundation, whose headers are for Apple's runtime alone.
const ROOT: &str = "__attribute__((objc_root_class)) @interface Root { Class isa; }
+ (int)four;
@end
@implementation Root
+ (int)four { return 4; }
@end
int use(void) { return [Root four]; }
";

/// The plugin of this tree: the one `FORGE_BACKEND` names, or the one in the
/// target directory.
fn plugin() -> Option<PathBuf> {
    let named = std::env::var_os("FORGE_BACKEND").map(PathBuf::from);
    let built = || Some(std::env::current_exe().ok()?.ancestors().nth(2)?.join("librustc_codegen_forge.dylib"));
    let found = named.or_else(built).filter(|p| p.is_file());
    if found.is_none() {
        eprintln!("no Forge plugin: skipped");
    }
    found
}

const RUST_OBJC: &str = "#import <Foundation/Foundation.h>
int rust_twice(int v);
int rust_called(int v);
@interface Cart : NSObject
@property (nonatomic, strong) NSMutableArray<NSNumber *> *items;
- (int)total;
@end
static int carts;
@implementation Cart
- (instancetype)init { if ((self = [super init])) { _items = [NSMutableArray new]; carts++; } return self; }
- (void)dealloc { carts--; }
- (int)total { int t = 0; for (NSNumber *n in self.items) t += rust_twice(n.intValue); return t; }
@end
@interface NSNumber (Half)
- (int)half;
@end
@implementation NSNumber (Half)
- (int)half { return self.intValue / 2; }
@end
int objc_mix(int a, int b) { return a * 31 + (b ^ 7); }
void *objc_cart(int n) {
  @autoreleasepool {
    Cart *c = [Cart new];
    for (int i = 0; i < n; i++) [c.items addObject:@(i)];
    return (__bridge_retained void *)c;
  }
}
int objc_total(void *cart) { @autoreleasepool { return [(__bridge Cart *)cart total]; } }
void objc_drop(void *cart) { @autoreleasepool { (void)(__bridge_transfer Cart *)cart; } }
int objc_live(void) { return carts; }
int objc_half(int v) { @autoreleasepool { return [@(v) half]; } }
int objc_catches(int v) {
  @try { if (rust_called(v) > 5) @throw [NSException exceptionWithName:@\"big\" reason:nil userInfo:nil]; return v; }
  @catch (NSException *e) { return -(int)e.name.length; }
}
";

const RUST_BUILD: &str = r#"
use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=cart.m");
    println!("cargo:rerun-if-env-changed=EXPECT_FORGE");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let (object, lib) = (out.join("cart.o"), out.join("libcart.a"));
    let _ = fs::remove_file(&lib);
    assert!(Command::new("cc").args(["-O2", "-fobjc-arc", "-c", "cart.m", "-o"]).arg(&object).status().unwrap().success());
    let forge = fs::read(&object).unwrap().windows(8).any(|w| w == b"\xffFCCIR1\n");
    assert_eq!(forge, env::var("EXPECT_FORGE").unwrap() == "1");
    assert!(Command::new("ar").arg("crs").args([&lib, &object]).status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=cart");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=objc");
}
"#;

const RUST_MAIN: &str = r#"
extern crate cart_sys;
use std::ffi::c_void;
extern "C" {
    fn objc_mix(a: i32, b: i32) -> i32;
    fn objc_cart(n: i32) -> *mut c_void;
    fn objc_total(cart: *mut c_void) -> i32;
    fn objc_drop(cart: *mut c_void);
    fn objc_live() -> i32;
    fn objc_half(v: i32) -> i32;
    fn objc_catches(v: i32) -> i32;
}
#[no_mangle] pub extern "C" fn rust_twice(v: i32) -> i32 { v * 2 + 1 }
#[no_mangle] pub extern "C" fn rust_called(v: i32) -> i32 { v + 1 }
#[no_mangle] #[inline(never)]
pub extern "C" fn rust_caller(a: i32, b: i32) -> i32 { unsafe { objc_mix(a, b) + 1 } }
struct Cart(*mut c_void);
impl Drop for Cart { fn drop(&mut self) { unsafe { objc_drop(self.0) } } }
fn main() {
    let n = std::env::args().count() as i32;
    println!("{}", rust_caller(n, 5));
    {
        let cart = Cart(unsafe { objc_cart(n + 4) });
        println!("{} {}", unsafe { objc_total(cart.0) }, unsafe { objc_live() });
    }
    println!("{} {} {}", unsafe { objc_live() }, unsafe { objc_half(n + 8) }, unsafe { objc_catches(n) });
    println!("{}", unsafe { objc_catches(n + 5) });
}
"#;

const RUST_SAYS: &str = "34\n25 1\n0 4 1\n-3\n";

/// A `-sys` crate whose Objective-C is in the program's module: its helpers
/// are inlined in Rust, Rust's in its methods, and the runtime still finds its
/// classes and categories.
#[test]
fn rust_and_objective_c_are_one_program() {
    let (Some(f), Some(plugin)) = (Fixture::new("rust"), plugin()) else { return };
    f.write(&[
        ("Cargo.toml", "[workspace]\nresolver = \"2\"\nmembers = [\"cart-sys\", \"shop\"]\n[profile.release]\nlto = \"fat\"\n"),
        ("cart-sys/Cargo.toml", "[package]\nname = \"cart-sys\"\nversion = \"0.1.0\"\nedition = \"2021\"\nlinks = \"cart\"\n"),
        ("cart-sys/build.rs", RUST_BUILD),
        ("cart-sys/cart.m", RUST_OBJC),
        ("cart-sys/src/lib.rs", ""),
        ("shop/Cargo.toml", "[package]\nname = \"shop\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncart-sys = { path = \"../cart-sys\" }\n"),
        ("shop/src/main.rs", RUST_MAIN),
    ]);
    let cargo = Path::new(env!("CARGO"));
    let rustc = Some(cargo.with_file_name("rustc")).filter(|p| p.is_file()).unwrap_or("rustc".into());
    let build = |envs: &[(&str, &str)]| {
        std::thread::sleep(Duration::from_millis(60));
        let mut cmd = f.command(FORGE);
        cmd.env_remove("CC").env_remove("CXX").args(["build", "--release", "--offline"]);
        cmd.env("FORGE_BACKEND", &plugin).env("FORGE_CARGO", cargo).env("FORGE_RUSTC", &rustc).env("RUSTC", &rustc);
        cmd.env("CARGO_HOME", f.dir.join("cargo-home")).env("FORGE_TIME", "1").envs(envs.iter().copied());
        let out = cmd.output().unwrap();
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{text}");
        assert_eq!(f.run("target/release/shop"), (RUST_SAYS.into(), Some(0)), "{envs:?}");
        f.assert_no_leaks("target/release/shop");
        text
    };
    let program = "target/release/shop";

    // Clang's object, linked as it is.
    build(&[("FORGE_CC", "cache"), ("EXPECT_FORGE", "0")]);
    assert!(f.code(program, "rust_caller").contains("objc_mix"));
    let expected = metadata(&f.src(program));
    assert!(expected.iter().any(|s| s.1 == "__objc_catlist" && s.2 == 8), "{expected:?}");

    let text = build(&[("FORGE_CC", "forge"), ("EXPECT_FORGE", "1")]);
    assert!(text.lines().any(|l| l.contains(": whole program of ") && l.contains(" from 1 crates, 0 Rust->C calls kept indirect")), "{text}");
    assert!(!f.code(program, "rust_caller").contains("\tbl"), "{}", f.code(program, "rust_caller"));
    assert_eq!(metadata(&f.src(program)), expected);
    let method = f.tool("/usr/bin/objdump", &["-d", program]);
    assert!(!method.contains("<_rust_twice>\n"), "{method}");
}

#[test]
fn arc_elides_only_the_scalar_message_forwarder() {
    let Some(f) = Fixture::new("arc-forward") else { return };
    f.write(&[("arc.m", include_str!("objc/arc_forward.m"))]);
    let (out, status) = f.as_clang("arc", "arc.m", &ARC);
    assert_eq!(status, Some(0));
    assert_eq!(out, "37 19 0\n37 37\n37 19\n37\nlive 0 weak 0\n");
    let text = f.tool("/usr/bin/objdump", &["-dr", "--no-show-raw-insn", "arc.o"]);
    let body = |name| text.split_once(&format!("<_{name}>:")).unwrap().1.split("\n\n").next().unwrap();
    // Older deployment targets use generic dispatch. Let the stock
    // object determine stub availability independently of Forge.
    let reference = f.tool("/usr/bin/objdump", &["-dr", "--no-show-raw-insn", "arc.ref.o"]);
    let reference = reference.split_once("<_forward>:").unwrap().1.split("\n\n").next().unwrap();
    if cfg!(target_arch = "aarch64") && reference.contains("_objc_msgSend$order:") {
        let boolean = body("forwardBool");
        assert!(boolean.contains("_objc_msgSend$test:error:count:other:context:"), "{boolean}");
        assert!(!boolean.contains("_objc_retain") && !boolean.contains("_objc_release"), "{boolean}");
        let safe = body("forward");
        assert!(safe.contains("_objc_msgSend$order:"), "{safe}");
        assert!(!safe.contains("_objc_retain") && !safe.contains("_objc_release"), "{safe}");
        assert!(safe.contains("\tb\t") && !safe.contains("\tbl\t"), "{safe}");
    }
    for name in ["precise", "escaped", "observe", "borrow", "throwing", "consumed"] {
        let guarded = body(name);
        assert!(guarded.contains("_objc_retain") && guarded.contains("_objc_release"), "{name}: {guarded}");
    }
    let (_, status) = f.as_clang("unwind", "arc.m", &["-O2", "-fobjc-arc", "-fobjc-arc-exceptions"]);
    assert_eq!(status, Some(0));
    let unwind = f.tool("/usr/bin/objdump", &["-dr", "--no-show-raw-insn", "unwind.o"]);
    let guarded = unwind.split_once("<_forward>:").unwrap().1.split("\n\n").next().unwrap();
    assert!(guarded.contains("_objc_retain") && guarded.contains("_objc_release"), "{guarded}");
}

#[test]
fn arc_cache_follows_framework_aliases_and_negative_searches() {
    use std::os::unix::fs::symlink;
    let Some(f) = Fixture::new("arc-lookup") else { return };
    f.write(&[
        ("Kit.framework/Versions/A/Headers/value.h", "#define VALUE 11\n"),
        ("Kit.framework/Versions/B/Headers/value.h", "#define VALUE 22\n"),
    ]);
    let current = f.src("Kit.framework/Versions/Current");
    symlink("A", &current).unwrap();
    symlink("Versions/Current/Headers", f.src("Kit.framework/Headers")).unwrap();
    let source = r#"#import <Foundation/Foundation.h>
#import "Kit.framework/Headers/value.h"
#if __has_include("optional.h")
#import "optional.h"
#else
#define ADD 0
#endif
int main(void) { @autoreleasepool { return VALUE + ADD + (int)[@"ok" length]; } }
"#;
    for (driver, compiler, name) in [("cc", "/usr/bin/clang", "test.m"), ("c++", "/usr/bin/clang++", "test.mm")] {
        f.write(&[(name, source)]);
        let build = |status, hit| {
            let said = f.forge(driver, &["--forge-mode=forge", "-O2", "-fobjc-arc", "-c", name, "-o", "test.o"]);
            if hit {
                said.says(&format!("{name}: object from the cache"));
            } else {
                said.by_forge(name);
            }
            f.tool(compiler, &["test.o", "-framework", "Foundation", "-o", "test"]);
            assert_eq!(f.run("test").1, Some(status));
        };
        build(13, false);
        build(13, true);
        let change = |target| {
            symlink(target, f.src("new")).unwrap();
            fs::rename(f.src("new"), &current).unwrap();
        };
        change("B");
        build(24, false);
        f.write(&[("optional.h", "#define ADD 5\n")]);
        build(29, false);
        let header = f.src("Kit.framework/Versions/B/Headers/value.h");
        let timestamp = header.metadata().unwrap().modified().unwrap();
        fs::write(&header, "#define VALUE 33\n").unwrap();
        fs::File::open(&header).unwrap().set_modified(timestamp).unwrap();
        build(40, false);
        fs::remove_file(f.src("optional.h")).unwrap();
        build(35, false);
        change("A");
        build(13, true);
        fs::write(&header, "#define VALUE 22\n").unwrap();
    }
}

#[test]
fn plain_arc_links_match_the_driver_including_repeated_links() {
    let Some(f) = Fixture::new("arc-link") else { return };
    for (driver, compiler, source) in [("cc", "/usr/bin/clang", "use.m"), ("c++", "/usr/bin/clang++", "use.mm")] {
        f.write(&[(source, "#import <Foundation/Foundation.h>\nint main(void) { @autoreleasepool { return (int)[@\"ok\" length]; } }\n")]);
        f.forge(driver, &["--forge-mode=forge", "-O2", "-fobjc-arc", "-c", source, "-o", "use.o"]).by_forge(source);
        let args = ["-O2", "-fobjc-arc", "use.o", "-framework", "Foundation", "-o", "app"];
        f.tool(compiler, &args);
        let reference = fs::read(f.src("app")).unwrap();
        for _ in 0..2 {
            fs::remove_file(f.src("app")).unwrap();
            f.forge(driver, &[&["--forge-mode=forge"][..], &args].concat()).ok();
            assert_eq!(f.run("app").1, Some(2));
            let actual = fs::read(f.src("app")).unwrap();
            assert!(reference == actual, "different executable after {driver} link");
        }
    }
}

#[test]
fn arc_link_does_not_narrow_the_sdk_for_swift_or_autolink_inputs() {
    let Some(f) = Fixture::new("arc-foreign") else { return };
    let compiler = "/usr/bin/clang";
    for code in [
        "int symbol(void) __asm__(\"_$sOtherLibrary\");\nint symbol(void) { return 7; }\nint main(void) { return symbol(); }\n",
        "__asm__(\".linker_option \\\"-framework\\\", \\\"CoreFoundation\\\"\");\nint main(void) { return 7; }\n",
    ] {
        f.write(&[("input.m", code)]);
        f.tool(compiler, &["-O2", "-fobjc-arc", "-c", "input.m", "-o", "input.o"]);
        let args = ["-O2", "-fobjc-arc", "input.o", "-framework", "Foundation", "-o", "app"];
        f.tool(compiler, &args);
        let reference = fs::read(f.src("app")).unwrap();
        fs::remove_file(f.src("app")).unwrap();
        let link = f.forge("cc", &[&["--forge-mode=forge"][..], &args].concat());
        assert!(!link.ok().text.contains("omitted expired"), "{}", link.text);
        assert!(reference == fs::read(f.src("app")).unwrap());
        assert_eq!(f.run("app").1, Some(7));
    }
}

/// A system header is intentionally absent from -MMD. Neither an old
/// symlink target nor an old command-line definition can supply its IR.
#[test]
fn arc_cache_reads_system_headers_even_when_the_depfile_omits_them() {
    use std::os::unix::fs::symlink;
    let Some(f) = Fixture::new("arc-system") else { return };
    let text = "#import <level.h>\nint main(void) { return LEVEL + OPTION + 10 * __has_feature(objc_arc); }\n";
    f.write(&[
        ("old/level.h", "#define LEVEL 1\n"),
        ("new/level.h", "#define LEVEL 2\n"),
    ]);
    for (name, driver, compiler) in [("a.m", "cc", "/usr/bin/clang"), ("a.mm", "c++", "/usr/bin/clang++")] {
        f.write(&[(name, text)]);
        let build = |target, arc, option, status, hit| {
            symlink(target, f.src("next")).unwrap();
            fs::rename(f.src("next"), f.src("system")).unwrap();
            let said = f.forge(driver, &["--forge-mode=forge", "-O2", arc, option, "-isystem", "system", "-c", name, "-o", "a.o"]);
            if hit {
                said.says(&format!("{name}: object from the cache"));
            } else {
                said.by_forge(name).says("exact frontend IR");
            }
            f.tool(compiler, &["a.o", "-framework", "Foundation", "-o", "app"]);
            assert_eq!(f.run("app").1, Some(status));
        };
        build("old", "-fobjc-arc", "-DOPTION=3", 14, false);
        build("new", "-fobjc-arc", "-DOPTION=3", 15, false);
        build("new", "-fobjc-arc", "-DOPTION=6", 18, false);
        build("new", "-fno-objc-arc", "-DOPTION=6", 8, false);
        build("old", "-fobjc-arc", "-DOPTION=3", 14, true);
    }
}

#[test]
fn short_strcmp_stops_at_the_last_mapped_byte() {
    let Some(f) = Fixture::new("strcmp") else { return };
    let predicates = r#"
#include <string.h>
int predicates(const char *p) {
    return (strcmp(p, "X") == 0) + 2 * (strcmp("", p) != 0) + 4 * (strcmp(p, "\xff") == 0);
}
"#;
    f.write(&[("test.m", predicates), ("guard.c", include_str!("objc/strcmp_guard.c"))]);
    for builtin in [true, false] {
        let mut flags = vec!["-O2", "-fobjc-arc", "-c", "test.m", "-o", "test.o"];
        if !builtin {
            flags.push("-fno-builtin-strcmp");
        }
        let said = f.forge("cc", &flags);
        if builtin {
            said.by_forge("test.m");
        } else {
            said.ok();
        }
        let imports = f.tool("/usr/bin/nm", &["-u", "test.o"]);
        assert_eq!(imports.contains("_strcmp"), !builtin, "{imports}");
        f.tool("/usr/bin/clang", &["guard.c", "test.o", "-framework", "Foundation", "-o", "guard"]);
        assert_eq!(f.run("guard"), (String::new(), Some(0)));
    }
}
